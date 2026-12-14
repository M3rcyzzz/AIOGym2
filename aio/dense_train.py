"""Black-box RL trainer (`DenseAPC v2`) for `DenseAPCNet` on Hflash:
  1. Hflash runs 100% under `torch.no_grad()` across all 9 generated scenes and all 18 mechanistic
     training scenes (with optional industrial drift & actuator faults on training mech scenes;
     strict zero-leakage isolation blocking all 20 eval mechanistic scenes & external simulators).
  2. Online DAgger with fault- & drift-aware `PublicMPCTeacher` on ALL told episodes (synth + mech),
     strictly zero teacher imitation on blind episodes before `t < blind_dag_start` (probing phase),
     and post-identification distillation on blind episodes for `t >= blind_dag_start`.
  3. Training-side `SysIDHeads` supervises `DenseAPCNet` tokens + `NeuralPairMemory` (`z_pair`) on
     `sign(K_ij)`, `log|K_eff|`, `dead`, `couple`, `integ`, denoised drift, and `fut4/fut16`.
  4. Training-side Per-CV Decomposed Privileged Twin Critic `Q_i(p_t, a_t)` trained with on-policy
     `TD(lambda)` / off-policy 1-step pessimistic Bellman (`max(Q1, Q2)` + TD3 target smoothing) +
     sustained multi-step CRN counterfactual action pairs delivers calibrated TD3+BC normalized
     dense `dQ/da` gradients anchored by an EMA policy trust region.
  5. Evaluates directly on the audited 720-step `AIOGym Bench` frozen anchors (0 = Hold,
     100 = causal oracle MPC) and supports built-in quiet-hours auto-sleep (`--quiet-hours`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import hflash
from aio.dense_apc import (
    DenseAPCController,
    DenseAPCNet,
    PrivilegedCVCritic,
    SysIDHeads,
    encode_public_obs,
    extract_per_cv_cost,
    extract_privileged_snapshot,
    save_dense_ckpt,
    symexp,
    symlog,
)
from aio.nodiff_env import (
    AsyncBatchPrefetcher,
    NoDiffEnvFactory,
    ReadyBatch,
    assert_zero_leakage,
    parse_size_weights,
)
from aio.train import quiet_sleep_seconds
from aio.frozen_eval import (
    bench_eval_id,
    format_bench_summary_line,
    load_eval_track_detailed,
    preflight_bench_suites,
    require_selectable_bench_preflight,
    resume_best,
    summarize_bench_eval,
    summarize_raw_track_result,
)
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import per_unit_recovery


# ==============================================================================
# 0. Quiet-Hours Helper (Strict `00:00-10:30` CST guard for `guomao`)
# ==============================================================================
def _maybe_trim_cuda_cache(device: Optional[torch.device], *, frac: float = 0.72, force: bool = False) -> bool:
    """Release fragmented PyTorch CUDA cache before WSL2 WDDM spills to PCIe system RAM."""
    if device is None or device.type != "cuda":
        return False
    if force:
        torch.cuda.empty_cache()
        return True
    total = int(torch.cuda.get_device_properties(device).total_memory)
    if total > 0 and torch.cuda.memory_reserved(device) > frac * float(total):
        torch.cuda.empty_cache()
        return True
    return False


def _quiet_margin_sleep_seconds(
    spec: str,
    tz_name: str = "Asia/Shanghai",
    *,
    margin_sec: float = 0.0,
    now: Optional[float] = None,
) -> float:
    """Return seconds to sleep if currently inside quiet hours OR within `margin_sec` of entering them."""
    if not spec:
        return 0.0
    t_now = time.time() if now is None else float(now)
    sec = quiet_sleep_seconds(spec, tz_name=tz_name, now=t_now)
    if sec > 0.0:
        return float(sec)
    if margin_sec > 0.0:
        for frac in (0.5, 1.0):
            dt = float(margin_sec) * frac
            sec_f = quiet_sleep_seconds(spec, tz_name=tz_name, now=t_now + dt)
            if sec_f > 0.0:
                return dt + float(sec_f)
    return 0.0


def _maybe_sleep_quiet_hours(
    spec: str,
    tz_name: str = "Asia/Shanghai",
    device: Optional[torch.device] = None,
    *,
    margin_sec: float = 0.0,
) -> None:
    if not spec:
        return
    sec = _quiet_margin_sleep_seconds(spec, tz_name=tz_name, margin_sec=margin_sec)
    if sec <= 0.0:
        return
    _maybe_trim_cuda_cache(device, force=True)
    m_note = f" (pre-eval margin {margin_sec/60.0:.0f}m)" if margin_sec > 0.0 else ""
    print(f"[QuietHours] Entering quiet window ({spec} {tz_name}){m_note}; sleeping {sec/60.0:.1f} min...", flush=True)
    while True:
        rem = _quiet_margin_sleep_seconds(spec, tz_name=tz_name, margin_sec=margin_sec)
        if rem <= 0.0:
            print(f"[QuietHours] Quiet window ended ({spec} {tz_name}); resuming training!", flush=True)
            return
        time.sleep(min(60.0, rem))


def _compute_unit_tail_weights(ep: dict[str, Any], max_w: float, device: torch.device) -> torch.Tensor:
    """Upweight struggling / tripped tail units (e.g., long-deadtime or high-K_eff blowups) in [1, max_w]."""
    B = int(ep["B"])
    if max_w <= 1.0 or ep.get("mode") == "prbs" or "unit_score" not in ep:
        return torch.ones(B, dtype=torch.float32, device=device)
    u_sc = ep["unit_score"].to(device=device, dtype=torch.float32)
    u_tr = ep.get("unit_trip")
    trip = u_tr.to(device=device, dtype=torch.float32) if u_tr is not None else torch.zeros_like(u_sc)
    w = 1.0 + (40.0 - u_sc).clamp_min(0.0) / 50.0 + 1.5 * trip
    return w.clamp(1.0, float(max_w))


def _sample_replay_episode(
    replay: Sequence[dict[str, Any]],
    priority: float = 0.0,
    rng: Optional[torch.Generator] = None,
) -> dict[str, Any]:
    """Sample a replay episode, optionally prioritizing low-score / tripped non-PRBS batches."""
    n = len(replay)
    if n <= 1 or priority <= 0.0:
        idx = int(torch.randint(0, n, (1,), generator=rng).item())
        return replay[idx]
    weights: list[float] = []
    for ep in replay:
        if ep.get("mode") == "prbs":
            w = 1.0
        else:
            sc = float(ep.get("ep_score_est", 40.0))
            tr = float(ep.get("trip_rate", 0.0))
            hard = min(1.5, max(0.0, (40.0 - sc) / 100.0)) + 1.5 * tr
            w = 1.0 + float(priority) * hard
        weights.append(w)
    wt = torch.tensor(weights, dtype=torch.float32)
    idx = int(torch.multinomial(wt, 1, generator=rng).item())
    return replay[idx]


# ==============================================================================
# 1. Black-Box Rollout + Online DAgger + Sustained CRN-CF Collector (`no_grad`)
def _pess_target(q1: torch.Tensor, q2: torch.Tensor, beta_pess: float = 0.15) -> torch.Tensor:
    """Calibrated soft-pessimistic cost target `mean + beta * |q1 - q2|` (`beta=0.5` == `max(q1, q2)`)."""
    return 0.5 * (q1 + q2) + float(beta_pess) * (q1 - q2).abs()


def _cosine_lr(base_lr: float, it: int, warmup_iters: int, decay_iters: int, min_frac: float) -> float:
    """Smooth post-warmup cosine LR decay with non-zero floor for sustained RL fine-tuning."""
    if decay_iters <= 0 or it <= warmup_iters or min_frac >= 1.0:
        return float(base_lr)
    prog = min(1.0, float(it - warmup_iters) / float(decay_iters))
    cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(base_lr) * (float(min_frac) + (1.0 - float(min_frac)) * cos_w)


# ==============================================================================
@torch.no_grad()
def collect_blackbox_rollout(
    ready: ReadyBatch,
    policy: DenseAPCNet,
    *,
    steps: int = 360,
    device: torch.device,
    amp: bool = True,
    mode: str = "policy",  # "policy" | "teacher_noisy" | "prbs"
    explore_std: float = 0.08,
    blind_probe_std: float = 0.22,
    blind_probe_steps: int = 48,
    noise_block_choices: tuple[int, ...] = (1, 4, 8, 16),
    n_cf_steps: int = 8,
    k_cf: int = 12,
    m_pert: int = 1,
    query_teacher: bool = True,
    rng: Optional[torch.Generator] = None,
) -> dict[str, Any]:
    """Run `steps` of 100% black-box `torch.no_grad()` Hflash rollout, recording Online DAgger
    teacher labels on student states plus sustained multi-step CRN counterfactual branches."""
    batch = ready.batch.to(device)
    B, ncv, nmv = batch.n, batch.ncv, batch.nmv
    unp_dev = ready.unpaired.to(device=device, dtype=torch.bool)
    told_mask = ~unp_dev
    keep_pair = told_mask.to(dtype=batch.dtype)

    if ready.hold_loss is not None:
        hold_scale = ready.hold_loss.to(device=device, dtype=torch.float32).clamp(0.5, 200.0)
    else:
        hold_scale = torch.full((B,), 10.0, device=device, dtype=torch.float32)

    st = hflash.reset(batch)
    prev_yt = st.yt.clone()
    prev_act_pub = torch.zeros(B, nmv, device=device, dtype=torch.float32)
    pol_state = None

    use_teacher = (mode != "prbs") and query_teacher and (ready.teacher is not None)
    teacher = ready.teacher if use_teacher else None
    if teacher is not None:
        teacher.to(device)
        teacher.reset(batch)

    # Fewer & shorter CRN branches on ODE mech plants keeps mech rollouts 3x faster
    n_cf_eff = min(n_cf_steps, 4) if ready.is_mech else n_cf_steps
    k_cf_eff = min(k_cf, 6) if ready.is_mech else k_cf
    m_pert_eff = min(max(1, m_pert), k_cf_eff)

    cf_set: set[int] = set()
    if n_cf_eff > 0 and steps > k_cf_eff + 20:
        cand = torch.randperm(steps - k_cf_eff - 12, generator=rng)[:n_cf_eff] + 8
        cf_set = set(int(x) for x in cand.tolist())

    cv_obs_seq = torch.zeros(B, steps, ncv, 20, dtype=torch.float16, device=device)
    mv_obs_seq = torch.zeros(B, steps, nmv, 8, dtype=torch.float16, device=device)
    pair_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=device)
    cm_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=device)
    mm_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=device)
    act_can_seq = torch.zeros(B, steps, nmv, dtype=torch.float32, device=device)
    teacher_can_seq = torch.zeros(B, steps, nmv, dtype=torch.float32, device=device)
    has_teacher = torch.full((B,), bool(teacher is not None), dtype=torch.bool, device=device)

    p_cv_seq = torch.zeros(B, steps, ncv, 26, dtype=torch.float16, device=device)
    p_mv_seq = torch.zeros(B, steps, nmv, 8, dtype=torch.float16, device=device)
    p_edge_seq = torch.zeros(B, steps, ncv, nmv, 6, dtype=torch.float16, device=device)
    keff_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=device)
    dfast_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=device)
    integ_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=device)
    err_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=device)
    dy_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=device)
    yt_bandf_seq = torch.zeros(B, steps, ncv, dtype=torch.float32, device=device)
    dd_norm_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=device)

    cv_cost_seq = torch.zeros(B, steps, ncv, dtype=torch.float32, device=device)
    mv_cost_seq = torch.zeros(B, steps, dtype=torch.float32, device=device)
    done_seq = torch.zeros(B, steps, dtype=torch.bool, device=device)
    raw_loss_sum = torch.zeros(B, dtype=torch.float32, device=device)
    dead = torch.zeros(B, dtype=torch.bool, device=device)

    nb = int(noise_block_choices[int(torch.randint(0, len(noise_block_choices), (1,), generator=rng).item())])
    eps_blk = torch.zeros(B, nmv, device=device)

    cf_snaps: list[dict[str, Any]] = []
    act_pub_hist = torch.zeros(B, steps, nmv, dtype=torch.float32, device=device)
    s_sign_hist = torch.zeros(B, steps, nmv, dtype=torch.float32, device=device)

    policy.eval()
    for k in range(steps):
        obs_raw = hflash.observe(batch, st, k, units="normalized", unpaired=False)
        if bool(unp_dev.any()):
            obs = dict(obs_raw)
            obs["pairing"] = obs_raw["pairing"] * keep_pair[:, None, None]
            obs["gain_sign"] = obs_raw["gain_sign"] * keep_pair[:, None]
        else:
            obs = obs_raw

        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs(obs, prev_act_pub, device=device, dtype=torch.float32, units="normalized")
        priv = extract_privileged_snapshot(
            batch, st, prev_yt, k, told_mask=told_mask, s_sign=s_sign, device=device
        )

        if k % nb == 0:
            eps_blk = torch.randn(B, nmv, device=device)

        if mode == "prbs":
            if k % max(4, nb) == 0:
                eps_blk = (torch.randint(0, 2, (B, nmv), device=device).float() * 2.0 - 1.0) * (
                    0.15 + 0.40 * torch.rand(B, 1, device=device)
                )
            a_can = eps_blk.clamp(-1.0, 1.0) * mm
        else:
            # Query training-side PublicMPCTeacher on the ACTUAL visited state (Online DAgger!)
            a_t_can: Optional[torch.Tensor] = None
            if teacher is not None:
                a_t_pub = teacher.act(obs_raw, batch=batch, state=st, k=k).to(device=device, dtype=torch.float32)
                a_t_can = (a_t_pub * s_sign) * mm
                teacher_can_seq[:, k] = a_t_can

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu, _, _, _, pol_state = policy.forward_step(cv_f, mv_f, pair, cm, mm, pol_state)
            mu_f = mu.float()

            # Deterministic policy + scheduled multi-scale correlated exploration noise (zero SAC std runaway!)
            sigma_b = torch.where(
                (~told_mask) & (k < blind_probe_steps),
                torch.full((B,), float(blind_probe_std), device=device),
                torch.full((B,), float(explore_std), device=device),
            )
            a_pol_can = (torch.tanh(mu_f) + sigma_b[:, None] * eps_blk).clamp(-1.0, 1.0) * mm

            if mode == "teacher_noisy" and a_t_can is not None:
                a_jit_can = (a_t_can + 0.10 * eps_blk).clamp(-1.0, 1.0) * mm
                a_can = torch.where(told_mask[:, None], a_jit_can, a_pol_can)
            else:
                a_can = a_pol_can

        a_pub = (a_can * s_sign).to(batch.dtype)
        act_pub_hist[:, k] = a_pub.float()
        s_sign_hist[:, k] = s_sign

        if k in cf_set:
            cf_snaps.append(
                {
                    "k": k,
                    "st": st.clone(),
                    "prev_yt": prev_yt.clone(),
                    "a_can": a_can.clone(),
                    "s_sign": s_sign.clone(),
                    "mm": mm.clone(),
                    "alive": (~dead).clone(),
                }
            )

        prev_yt = st.yt.clone()
        st, out = hflash.step(batch, st, a_pub, k)
        prev_act_pub = a_pub.float()

        cv_c, mv_c = extract_per_cv_cost(batch, out, k)
        newly_dead = out.fail | out.trip
        dead = dead | newly_dead
        l_step = out.loss.float().nan_to_num(500.0, 500.0, 500.0)
        raw_loss_sum += torch.where(dead, torch.full_like(l_step, 500.0), l_step)

        cv_obs_seq[:, k] = cv_f.half()
        mv_obs_seq[:, k] = mv_f.half()
        pair_seq[:, k] = pair.half()
        cm_seq[:, k] = cm.half()
        mm_seq[:, k] = mm.half()
        act_can_seq[:, k] = a_can

        p_cv_seq[:, k] = priv["p_cv"].half()
        p_mv_seq[:, k] = priv["p_mv_base"].half()
        p_edge_seq[:, k] = priv["p_edge"].half()
        keff_seq[:, k] = priv["k_eff_raw"].half()
        dfast_seq[:, k] = priv["dead_fast"].half()
        integ_seq[:, k] = priv["integ"].half()
        err_true_seq[:, k] = priv["err_true"].half()
        dy_true_seq[:, k] = priv["dy_true"].half()
        yt_bandf_seq[:, k] = priv["yt_bandf"]
        dd_norm_seq[:, k] = priv["dd_norm"].half()

        cv_cost_seq[:, k] = (cv_c / hold_scale[:, None]).clamp(0.0, 2000.0)
        mv_cost_seq[:, k] = (mv_c / hold_scale).clamp(0.0, 2000.0)
        done_seq[:, k] = dead

    # Execute sustained multi-step CRN counterfactual branches (`m_pert` steps perturbed, `k_cf_eff` steps simulated)
    cf_records: list[dict[str, torch.Tensor]] = []
    for snap in cf_snaps:
        k0 = int(snap["k"])
        st0 = snap["st"]
        a0_can = snap["a_can"]
        s_sgn = snap["s_sign"]
        mm0 = snap["mm"]
        alive0 = snap["alive"]
        if not bool(alive0.any()):
            continue

        # Half batch: single-MV surgical perturbation (isolates pure partial derivative dQ_i/da_j)
        # Other half: multi-MV perturbation (captures MIMO coupling)
        delta = (torch.randint(0, 2, (B, nmv), device=device).float() * 2.0 - 1.0) * (
            0.18 + 0.35 * torch.rand(B, nmv, device=device)
        )
        single_mask = torch.zeros(B, nmv, device=device)
        pick_j = torch.randint(0, nmv, (B,), device=device)
        single_mask.scatter_(1, pick_j[:, None], 1.0)
        use_single = (torch.arange(B, device=device) < (B // 2))[:, None]
        delta = torch.where(use_single, delta * single_mask, delta) * mm0
        a1_can = (a0_can + delta).clamp(-1.0, 1.0) * mm0
        too_small = (a1_can - a0_can).abs() < 0.05
        a1_can = torch.where(too_small, (a0_can - delta).clamp(-1.0, 1.0) * mm0, a1_can)
        eff_delta = a1_can - a0_can  # (B, nmv)

        st_b = st0.clone()
        pyt_b = snap["prev_yt"].clone()
        cf_cv_cost = torch.zeros(B, k_cf_eff, ncv, dtype=torch.float32, device=device)
        cf_mv_cost = torch.zeros(B, k_cf_eff, dtype=torch.float32, device=device)
        cf_done = torch.zeros(B, k_cf_eff, dtype=torch.bool, device=device)
        dead_b = ~alive0
        for m in range(k_cf_eff):
            km = k0 + m
            if m == 0:
                a_pub_m = (a1_can * s_sgn).to(batch.dtype)
            elif m < m_pert_eff:
                # Sustained perturbation through plant low-pass filter
                a_m_can = (act_can_seq[:, km] + eff_delta).clamp(-1.0, 1.0) * mm0
                a_pub_m = (a_m_can * s_sign_hist[:, km]).to(batch.dtype)
            else:
                a_pub_m = act_pub_hist[:, km].to(batch.dtype)
            pyt_b = st_b.yt.clone()
            st_b, out_b = hflash.step(batch, st_b, a_pub_m, km)
            cv_cb, mv_cb = extract_per_cv_cost(batch, out_b, km)
            dead_b = dead_b | out_b.fail | out_b.trip
            cf_cv_cost[:, m] = (cv_cb / hold_scale[:, None]).clamp(0.0, 2000.0)
            cf_mv_cost[:, m] = (mv_cb / hold_scale).clamp(0.0, 2000.0)
            cf_done[:, m] = dead_b

        s_end = s_sign_hist[:, k0 + k_cf_eff] if (k0 + k_cf_eff) < steps else s_sgn
        priv_end_cf = extract_privileged_snapshot(
            batch, st_b, pyt_b, k0 + k_cf_eff, told_mask=told_mask, s_sign=s_end, device=device
        )
        cf_records.append(
            {
                "k0": torch.tensor(k0, dtype=torch.long),
                "a0_can": a0_can.cpu(),
                "a1_can": a1_can.cpu(),
                "cf_cv_cost": cf_cv_cost.cpu(),
                "cf_mv_cost": cf_mv_cost.cpu(),
                "cf_done": cf_done.cpu(),
                "alive": alive0.cpu(),
                "end_p_cv": priv_end_cf["p_cv"].half().cpu(),
                "end_p_mv": priv_end_cf["p_mv_base"].half().cpu(),
                "end_p_edge": priv_end_cf["p_edge"].half().cpu(),
                "end_keff": priv_end_cf["k_eff_raw"].half().cpu(),
                "end_dfast": priv_end_cf["dead_fast"].half().cpu(),
            }
        )

    mean_loss = raw_loss_sum / float(steps)
    score_est = (100.0 * (hold_scale - mean_loss) / hold_scale.clamp_min(1.0)).clamp(-100.0, 110.0)

    # Advantage-gated DAgger weight per unit: 1.0 until student reaches strong mastery, then relaxes cleanly
    if ready.teacher_loss is not None:
        t_loss = ready.teacher_loss.to(device=device, dtype=torch.float32)
        dag_gate = torch.where(mean_loss > 0.95 * t_loss, torch.ones_like(mean_loss), torch.full_like(mean_loss, 0.10))
    else:
        # Smooth relaxation only when student already achieves >=80% Hold reduction with zero trip
        dag_gate = torch.where(
            (~dead) & (score_est >= 82.0),
            torch.full_like(score_est, 0.20),
            torch.ones_like(score_est),
        )

    is_mech_b = (batch.c["mech"] > 0) if "mech" in batch.c else torch.zeros(B, dtype=torch.bool, device=device)
    return {
        "B": B,
        "T": steps,
        "ncv": ncv,
        "nmv": nmv,
        "mode": mode,
        "is_mech": bool(ready.is_mech),
        "told_mask": told_mask.cpu(),
        "has_linear": (~is_mech_b).float().cpu(),
        "has_teacher": has_teacher.cpu(),
        "dag_gate": dag_gate.cpu(),
        "cv_obs": cv_obs_seq.cpu(),
        "mv_obs": mv_obs_seq.cpu(),
        "pair": pair_seq.cpu(),
        "cm": cm_seq.cpu(),
        "mm": mm_seq.cpu(),
        "act_can": act_can_seq.cpu(),
        "teacher_can": teacher_can_seq.cpu(),
        "p_cv": p_cv_seq.cpu(),
        "p_mv": p_mv_seq.cpu(),
        "p_edge": p_edge_seq.cpu(),
        "keff": keff_seq.cpu(),
        "dfast": dfast_seq.cpu(),
        "integ": integ_seq.cpu(),
        "err_true": err_true_seq.cpu(),
        "dy_true": dy_true_seq.cpu(),
        "yt_bandf": yt_bandf_seq.cpu(),
        "dd_norm": dd_norm_seq.cpu(),
        "cv_cost": cv_cost_seq.cpu(),
        "mv_cost": mv_cost_seq.cpu(),
        "done": done_seq.cpu(),
        "cf_records": cf_records,
        "ep_loss": float(mean_loss.mean().item()),
        "ep_score_est": float(score_est.mean().item()),
        "trip_rate": float(dead.float().mean().item()),
        "unit_score": score_est.cpu(),
        "unit_trip": dead.float().cpu(),
    }


# ==============================================================================
# 2. Training Steps: SysID + Pessimistic Bellman/CRN-CF Critic + TD3+BC Actor
# ==============================================================================
def _compute_sysid_loss(
    sysid: SysIDHeads,
    h_cv: torch.Tensor,
    h_mv: torch.Tensor,
    z_pair: torch.Tensor,
    ep: dict[str, Any],
    t0: int,
    t1: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact dense In-Context System-ID supervision over slice `[t0, t1)`."""
    pair_pred, cv_pred = sysid(h_cv, h_mv, z_pair)
    T_tot = ep["T"]

    cm = ep["cm"][:, t0:t1].to(device=device, dtype=torch.float32)
    mm = ep["mm"][:, t0:t1].to(device=device, dtype=torch.float32)
    keff = ep["keff"][:, t0:t1].to(device=device, dtype=torch.float32)
    dd_n = ep["dd_norm"][:, t0:t1].to(device=device, dtype=torch.float32)
    pair_pub = ep["pair"][:, t0:t1].to(device=device, dtype=torch.float32)
    has_lin = ep["has_linear"].to(device=device, dtype=torch.float32)[:, None, None, None]
    told = ep["told_mask"].to(device=device, dtype=torch.bool)

    integ = ep["integ"][:, t0:t1].to(device=device, dtype=torch.float32)
    err_t = ep["err_true"][:, t0:t1].to(device=device, dtype=torch.float32)
    dy_t = ep["dy_true"][:, t0:t1].to(device=device, dtype=torch.float32)
    yt_full = ep["yt_bandf"].to(device=device, dtype=torch.float32)

    t_idx = torch.arange(t0, t1, device=device)
    t4 = (t_idx + 4).clamp_max(T_tot - 1)
    t16 = (t_idx + 16).clamp_max(T_tot - 1)
    m4 = ((t_idx + 4) < T_tot).float()[None, :, None] * cm
    m16 = ((t_idx + 16) < T_tot).float()[None, :, None] * cm
    fut4 = symlog((yt_full[:, t4] - yt_full[:, t0:t1]).clamp(-200.0, 200.0))
    fut16 = symlog((yt_full[:, t16] - yt_full[:, t0:t1]).clamp(-200.0, 200.0))

    cm_sum = cm.sum().clamp_min(1.0)
    l_err = (F.smooth_l1_loss(cv_pred[..., 1], err_t, reduction="none") * cm).sum() / cm_sum
    l_dy = (F.smooth_l1_loss(cv_pred[..., 2], dy_t, reduction="none") * cm).sum() / cm_sum
    l_f4 = (F.smooth_l1_loss(cv_pred[..., 3], fut4, reduction="none") * m4).sum() / m4.sum().clamp_min(1.0)
    l_f16 = (F.smooth_l1_loss(cv_pred[..., 4], fut16, reduction="none") * m16).sum() / m16.sum().clamp_min(1.0)

    lin_cv = cm * ep["has_linear"].to(device=device, dtype=torch.float32)[:, None, None]
    l_integ = (
        F.binary_cross_entropy_with_logits(cv_pred[..., 0], integ, reduction="none") * lin_cv
    ).sum() / lin_cv.sum().clamp_min(1.0)

    pm = cm[:, :, :, None] * mm[:, :, None, :] * has_lin
    disclosed = told[:, None, None, None] & (pair_pub.abs() >= 0.5)
    is_unpub = ~disclosed
    unpub_w = torch.where(is_unpub, torch.full_like(pm, 3.0), torch.ones_like(pm))
    time_w = (t_idx >= 12).float()[None, :, None, None]
    pm_id = pm * time_w

    active_k = (keff.abs() > 0.05).float()
    sgn_tgt = torch.where(active_k > 0.5, torch.sign(keff), torch.zeros_like(keff))
    logk_tgt = torch.log(keff.abs() + 1e-2)

    sgn_pred = torch.tanh(pair_pred[..., 0])
    w_sgn = pm_id * unpub_w * (0.3 + 2.0 * active_k)
    l_sgn = (F.smooth_l1_loss(sgn_pred, sgn_tgt, reduction="none") * w_sgn).sum() / w_sgn.sum().clamp_min(1.0)
    w_k = pm_id * active_k
    l_logk = (F.smooth_l1_loss(pair_pred[..., 1], logk_tgt, reduction="none") * w_k).sum() / w_k.sum().clamp_min(1.0)
    l_dead = (F.smooth_l1_loss(torch.sigmoid(pair_pred[..., 2]), dd_n, reduction="none") * w_k).sum() / w_k.sum().clamp_min(1.0)
    l_coup = (F.binary_cross_entropy_with_logits(pair_pred[..., 3], active_k, reduction="none") * pm_id).sum() / pm_id.sum().clamp_min(1.0)

    total = 1.8 * l_sgn + 0.8 * l_logk + 0.5 * l_dead + 0.4 * l_coup + 0.6 * l_integ + 0.5 * l_err + 0.5 * l_dy + 0.5 * l_f4 + 0.5 * l_f16

    with torch.no_grad():
        strong = (keff.abs() > 0.25) & (pm_id > 0.5)
        unpub_m = strong & is_unpub
        blind_m = strong & (~told[:, None, None, None])
        hit = (sgn_pred * sgn_tgt) > 0
        unpub_acc = float(hit[unpub_m].float().mean().item()) if bool(unpub_m.any()) else float("nan")
        blind_acc = float(hit[blind_m].float().mean().item()) if bool(blind_m.any()) else float("nan")
        keff_mae = float((pair_pred[..., 1] - logk_tgt).abs()[w_k > 0.5].mean().item()) if bool((w_k > 0.5).any()) else float("nan")
        integ_acc = float(((cv_pred[..., 0] > 0) == (integ > 0.5)).float()[lin_cv > 0.5].mean().item()) if bool((lin_cv > 0.5).any()) else float("nan")

    return total, {
        "l_sysid": float(total.item()),
        "unpub_sgn_acc": unpub_acc,
        "blind_sgn_acc": blind_acc,
        "logk_mae": keff_mae,
        "integ_acc": integ_acc,
    }


def _slice_priv(ep: dict[str, Any], idx_b: torch.Tensor, idx_t: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "p_cv": ep["p_cv"][idx_b, idx_t].to(device=device, dtype=torch.float32),
        "p_mv_base": ep["p_mv"][idx_b, idx_t].to(device=device, dtype=torch.float32),
        "p_edge": ep["p_edge"][idx_b, idx_t].to(device=device, dtype=torch.float32),
        "k_eff_raw": ep["keff"][idx_b, idx_t].to(device=device, dtype=torch.float32),
        "dead_fast": ep["dfast"][idx_b, idx_t].to(device=device, dtype=torch.float32),
        "cv_mask": ep["cm"][idx_b, idx_t].to(device=device, dtype=torch.float32),
        "mv_mask": ep["mm"][idx_b, idx_t].to(device=device, dtype=torch.float32),
    }


def _episode_forward_belief(
    policy: DenseAPCNet,
    ep: dict[str, Any],
    device: torch.device,
    amp: bool,
    *,
    b_chunk: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute full-episode `(mu, h_cv, h_mv)` under `no_grad` in VRAM-lean adaptive `b_chunk` slices."""
    B = int(ep["B"])
    T = int(ep.get("T", 0))
    ncv = int(ep.get("ncv", 0))
    eff_chunk = max(1, int(b_chunk))
    if T > 400 and ncv > 24:
        eff_chunk = min(eff_chunk, 2)
    elif T > 400 or ncv > 16:
        eff_chunk = min(eff_chunk, 4)
    mus, hcvs, hmvs = [], [], []
    policy.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        for b0 in range(0, B, eff_chunk):
            b1 = min(b0 + eff_chunk, B)
            cv_obs = ep["cv_obs"][b0:b1].to(device=device, dtype=torch.float32)
            mv_obs = ep["mv_obs"][b0:b1].to(device=device, dtype=torch.float32)
            pair = ep["pair"][b0:b1].to(device=device, dtype=torch.float32)
            cm = ep["cm"][b0:b1].to(device=device, dtype=torch.float32)
            mm = ep["mm"][b0:b1].to(device=device, dtype=torch.float32)
            mu, h_cv, h_mv, _, _, _ = policy.forward_seq(cv_obs, mv_obs, pair, cm, mm)
            mus.append(mu.float())
            hcvs.append(h_cv.float())
            hmvs.append(h_mv.float())
    return torch.cat(mus, dim=0), torch.cat(hcvs, dim=0), torch.cat(hmvs, dim=0)


@torch.no_grad()
def compute_per_cv_targets(
    critic_targ: PrivilegedCVCritic,
    ep: dict[str, Any],
    mu_all: torch.Tensor,
    h_cv_all: torch.Tensor,
    h_mv_all: torch.Tensor,
    *,
    gamma: float,
    lam: float,
    is_fresh_onpolicy: bool,
    target_noise: float = 0.08,
    beta_pess: float = 0.15,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-CV & per-MV soft-pessimistic Bellman targets in `symlog` space.

    - Fresh on-policy (`mode == 'policy'`) episodes use `TD(lam)`.
    - Off-policy (`prbs`, `teacher_noisy`, or older replay) episodes STRICTLY use 1-step Bellman
      (`lam = 0.0`) so off-policy PRBS/teacher trajectories NEVER corrupt `Q^pi`!
    - Uses calibrated soft-pessimistic twin target `_pess_target(Q1, Q2, beta_pess)` to prevent
      unbounded compounding cost inflation under `gamma=0.99` while keeping hard `max` in actor RL.
    """
    B, T, ncv, nmv = ep["B"], ep["T"], ep["ncv"], ep["nmv"]
    mm_all = ep["mm"].to(device=device, dtype=torch.float32)

    noise = (torch.randn_like(mu_all) * float(target_noise)).clamp(-0.15, 0.15)
    a_pol = (torch.tanh(mu_all) + noise).clamp(-1.0, 1.0) * mm_all

    v_cv = torch.zeros(B, T, ncv, dtype=torch.float32, device=device)
    v_mv = torch.zeros(B, T, nmv, dtype=torch.float32, device=device)
    flat_b = torch.arange(B).repeat_interleave(T)
    flat_t = torch.arange(T).repeat(B)
    N_tot = B * T
    bs = 1024
    for s0 in range(0, N_tot, bs):
        s1 = min(s0 + bs, N_tot)
        ib, it = flat_b[s0:s1], flat_t[s0:s1]
        priv = _slice_priv(ep, ib, it, device)
        q1c, q2c, q1m, q2m = critic_targ(priv, h_cv_all[ib, it], h_mv_all[ib, it], a_pol[ib, it])
        v_cv[ib, it] = symexp(_pess_target(q1c, q2c, beta_pess))
        v_mv[ib, it] = symexp(_pess_target(q1m, q2m, beta_pess))

    cv_cost = ep["cv_cost"].to(device=device, dtype=torch.float32)
    mv_cost = ep["mv_cost"].to(device=device, dtype=torch.float32)
    mv_cnt = mm_all.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mv_cost_per = (mv_cost[..., None] / mv_cnt) * mm_all
    done = ep["done"].to(device=device, dtype=torch.float32)

    lam_eff = float(lam) if (is_fresh_onpolicy and ep.get("mode") == "policy") else 0.0

    ret_cv = torch.zeros(B, T, ncv, dtype=torch.float32, device=device)
    ret_mv = torch.zeros(B, T, nmv, dtype=torch.float32, device=device)
    g_next_cv = v_cv[:, T - 1]
    g_next_mv = v_mv[:, T - 1]
    for t in range(T - 1, -1, -1):
        not_done = (1.0 - done[:, t])[:, None]
        if t < T - 1:
            boot_cv = (1.0 - lam_eff) * v_cv[:, t + 1] + lam_eff * g_next_cv
            boot_mv = (1.0 - lam_eff) * v_mv[:, t + 1] + lam_eff * g_next_mv
        else:
            boot_cv = g_next_cv
            boot_mv = g_next_mv
        g_cur_cv = cv_cost[:, t] + gamma * not_done * boot_cv
        g_cur_mv = mv_cost_per[:, t] + gamma * not_done * boot_mv
        g_cur_cv = torch.where(done[:, t : t + 1] > 0.5, cv_cost[:, t] / (1.0 - gamma), g_cur_cv)
        ret_cv[:, t] = g_cur_cv.clamp(0.0, 5e4)
        ret_mv[:, t] = g_cur_mv.clamp(0.0, 5e4)
        g_next_cv = ret_cv[:, t]
        g_next_mv = ret_mv[:, t]

    return symlog(ret_cv), symlog(ret_mv), v_cv, v_mv


def train_critic_step(
    critic: PrivilegedCVCritic,
    critic_targ: PrivilegedCVCritic,
    opt_q: torch.optim.Optimizer,
    ep: dict[str, Any],
    h_cv_all: torch.Tensor,
    h_mv_all: torch.Tensor,
    mu_all: torch.Tensor,
    y_cv_all: torch.Tensor,
    y_mv_all: torch.Tensor,
    v_cv_all: torch.Tensor,
    *,
    gamma: float,
    cf_weight: float,
    batch_states: int,
    beta_pess: float = 0.15,
    device: torch.device,
) -> dict[str, float]:
    """Update Twin Per-CV Privileged Critic on Bellman targets + sustained CRN counterfactual pairs."""
    B, T = ep["B"], ep["T"]
    ib = torch.randint(0, B, (batch_states,))
    it = torch.randint(0, T, (batch_states,))

    priv = _slice_priv(ep, ib, it, device)
    b_cv = h_cv_all[ib, it].detach()
    b_mv = h_mv_all[ib, it].detach()
    a_exec = ep["act_can"][ib, it].to(device=device, dtype=torch.float32)
    y_cv = y_cv_all[ib, it]
    y_mv = y_mv_all[ib, it]
    cm = priv["cv_mask"]
    mm = priv["mv_mask"]

    q1c, q2c, q1m, q2m = critic(priv, b_cv, b_mv, a_exec)
    l_q1 = (F.smooth_l1_loss(q1c, y_cv, beta=0.5, reduction="none") * cm).sum() / cm.sum().clamp_min(1.0)
    l_q2 = (F.smooth_l1_loss(q2c, y_cv, beta=0.5, reduction="none") * cm).sum() / cm.sum().clamp_min(1.0)
    l_m1 = (F.smooth_l1_loss(q1m, y_mv, beta=0.5, reduction="none") * mm).sum() / mm.sum().clamp_min(1.0)
    l_m2 = (F.smooth_l1_loss(q2m, y_mv, beta=0.5, reduction="none") * mm).sum() / mm.sum().clamp_min(1.0)
    loss_td = l_q1 + l_q2 + 0.25 * (l_m1 + l_m2)

    loss_cf = torch.zeros((), device=device)
    cf_sign_match = float("nan")
    cf_recs = ep.get("cf_records") or []
    if cf_weight > 0.0 and len(cf_recs) > 0:
        pick = torch.randperm(len(cf_recs))[: min(4, len(cf_recs))].tolist()
        cf_losses = []
        sign_hits = []
        for pi in pick:
            rec = cf_recs[pi]
            k0 = int(rec["k0"].item())
            k_cf_ep = int(rec["cf_cv_cost"].shape[1])
            k_end = min(k0 + k_cf_ep, T - 1)
            alive = rec["alive"].to(device=device, dtype=torch.bool)
            if not bool(alive.any()):
                continue
            gam_pows = (gamma ** torch.arange(k_cf_ep, device=device, dtype=torch.float32))[None, :, None]
            ib_all = torch.arange(B)
            it_k0 = torch.full((B,), k0, dtype=torch.long)
            priv0 = _slice_priv(ep, ib_all, it_k0, device)
            b_cv0 = h_cv_all[:, k0].detach()
            b_mv0 = h_mv_all[:, k0].detach()
            a0 = rec["a0_can"].to(device=device, dtype=torch.float32)
            a1 = rec["a1_can"].to(device=device, dtype=torch.float32)

            with torch.no_grad():
                c0_k = (ep["cv_cost"][:, k0 : k0 + k_cf_ep].to(device) * gam_pows).sum(dim=1)
                c1_k = (rec["cf_cv_cost"].to(device) * gam_pows).sum(dim=1)
                v0_end = v_cv_all[:, k_end]
                priv_end = {
                    "p_cv": rec["end_p_cv"].to(device=device, dtype=torch.float32),
                    "p_mv_base": rec["end_p_mv"].to(device=device, dtype=torch.float32),
                    "p_edge": rec["end_p_edge"].to(device=device, dtype=torch.float32),
                    "k_eff_raw": rec["end_keff"].to(device=device, dtype=torch.float32),
                    "dead_fast": rec["end_dfast"].to(device=device, dtype=torch.float32),
                    "cv_mask": priv0["cv_mask"],
                    "mv_mask": priv0["mv_mask"],
                }
                a_end = torch.tanh(mu_all[:, k_end]) * priv0["mv_mask"]
                q1e, q2e, _, _ = critic_targ(priv_end, h_cv_all[:, k_end].detach(), h_mv_all[:, k_end].detach(), a_end)
                v1_end = symexp(_pess_target(q1e, q2e, beta_pess))
                done0 = ep["done"][:, k0 + k_cf_ep - 1].to(device=device, dtype=torch.float32)[:, None]
                done1 = rec["cf_done"][:, -1].to(device=device, dtype=torch.float32)[:, None]
                y0_raw = (c0_k + (gamma ** k_cf_ep) * (1.0 - done0) * v0_end).clamp(0.0, 5e4)
                y1_raw = (c1_k + (gamma ** k_cf_ep) * (1.0 - done1) * v1_end).clamp(0.0, 5e4)
                dy_true = symlog(y1_raw) - symlog(y0_raw)

            q1_0, q2_0, _, _ = critic(priv0, b_cv0, b_mv0, a0)
            q1_1, q2_1, _, _ = critic(priv0, b_cv0, b_mv0, a1)
            dq1 = q1_1 - q1_0
            dq2 = q2_1 - q2_0
            w_m = priv0["cv_mask"] * alive[:, None].float()
            w_den = w_m.sum().clamp_min(1.0)
            cf_losses.append(
                (
                    (
                        F.smooth_l1_loss(10.0 * dq1, 10.0 * dy_true, beta=0.5, reduction="none")
                        + F.smooth_l1_loss(10.0 * dq2, 10.0 * dy_true, beta=0.5, reduction="none")
                    )
                    * w_m
                ).sum()
                / w_den
            )
            with torch.no_grad():
                sig = (dy_true.abs() > 0.02) & (w_m > 0.5)
                if bool(sig.any()):
                    dq_avg = 0.5 * (dq1 + dq2)
                    sign_hits.append(((dq_avg * dy_true) > 0)[sig].float())
        if cf_losses:
            loss_cf = torch.stack(cf_losses).mean()
        if sign_hits:
            cf_sign_match = float(torch.cat(sign_hits).mean().item())

    loss = loss_td + cf_weight * loss_cf
    opt_q.zero_grad(set_to_none=True)
    loss.backward()
    q_gn = float(nn.utils.clip_grad_norm_(critic.parameters(), 2.0).item())
    opt_q.step()

    with torch.no_grad():
        pred_m = 0.5 * (q1c + q2c)
        m_act = cm > 0.5
        if bool(m_act.any()):
            yt_a, yp_a = y_cv[m_act], pred_m[m_act]
            var_y = yt_a.var().clamp_min(1e-6)
            q_ev = float((1.0 - (yt_a - yp_a).var() / var_y).clamp(-2.0, 1.0).item())
        else:
            q_ev = float("nan")

    return {
        "l_q_td": float(loss_td.item()),
        "l_q_cf": float(loss_cf.item()),
        "q_ev": q_ev,
        "cf_sgn_match": cf_sign_match,
        "q_gn": q_gn,
    }


def train_actor_and_sysid_step(
    policy: DenseAPCNet,
    policy_ema: DenseAPCNet,
    sysid: SysIDHeads,
    critic: PrivilegedCVCritic,
    opt_pi: torch.optim.Optimizer,
    ep: dict[str, Any],
    *,
    chunk_len: int,
    sysid_coef: float,
    bc_coef: float,
    blind_dag_start: int,
    blind_dag_mult: float,
    q_weight: float,
    tr_coef: float,
    beta_pess: float = 0.15,
    tail_weight_max: float = 1.0,
    amp: bool,
    device: torch.device,
) -> dict[str, float]:
    """Update `DenseAPCNet` + `SysIDHeads` via Online DAgger + SysID + calibrated TD3+BC `dQ/da` + EMA anchor."""
    B, T, _, _ = ep["B"], ep["T"], ep["ncv"], ep["nmv"]
    t0 = int(torch.randint(0, max(1, T - chunk_len + 1), (1,)).item())
    t1 = min(t0 + chunk_len, T)
    L = t1 - t0

    cv_obs = ep["cv_obs"][:, :t1].to(device=device, dtype=torch.float32)
    mv_obs = ep["mv_obs"][:, :t1].to(device=device, dtype=torch.float32)
    pair = ep["pair"][:, :t1].to(device=device, dtype=torch.float32)
    cm_full = ep["cm"][:, :t1].to(device=device, dtype=torch.float32)
    mm_full = ep["mm"][:, :t1].to(device=device, dtype=torch.float32)

    policy.train()
    sysid.train()
    ctx = min(t0, 128)
    s_start = t0 - ctx
    if s_start > 0:
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            _, _, _, _, gru_h0, pair_st0 = policy.forward_seq(
                cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start]
            )
    else:
        gru_h0, pair_st0 = None, None

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        mu_w, hcv_w, hmv_w, zp_w, _, _ = policy.forward_seq(
            cv_obs[:, s_start:t1],
            mv_obs[:, s_start:t1],
            pair[:, s_start:t1],
            cm_full[:, s_start:t1],
            mm_full[:, s_start:t1],
            gru_h0=gru_h0,
            pair_state0=pair_st0,
            t_offset=s_start,
            grad_ckpt=True,
        )

    mu = mu_w[:, ctx:].float()
    h_cv = hcv_w[:, ctx:].float()
    h_mv = hmv_w[:, ctx:].float()
    z_pair = zp_w[:, ctx:].float()
    mm = mm_full[:, t0:t1]
    a_det = torch.tanh(mu) * mm

    # 1. Dense In-Context System-ID loss on Transformer tokens + NeuralPairMemory `z_pair`
    l_sysid, sys_stats = _compute_sysid_loss(sysid, h_cv, h_mv, z_pair, ep, t0, t1, device)
    tail_w = _compute_unit_tail_weights(ep, tail_weight_max, device)

    # 2. Calibrated TD3+BC Dense Per-MV Action-Gradient Loss `dQ/da` + EMA Policy Trust Region
    l_q_raw = torch.zeros((), device=device)
    l_q_term = torch.zeros((), device=device)
    l_tr = torch.zeros((), device=device)
    if q_weight > 0.0:
        for p in critic.parameters():
            p.requires_grad_(False)
        n_all = B * L
        n_sub = min(n_all, 768)
        perm = torch.randperm(n_all, device=device)[:n_sub]
        ib_l = (perm // L).cpu()
        it_l = (perm % L).cpu()
        it_abs = it_l + t0

        priv_s = _slice_priv(ep, ib_l, it_abs, device)
        b_cv_s = h_cv[ib_l.to(device), it_l.to(device)].detach()
        b_mv_s = h_mv[ib_l.to(device), it_l.to(device)].detach()
        a_s = a_det[ib_l.to(device), it_l.to(device)]

        q1c, q2c, q1m, q2m = critic(priv_s, b_cv_s, b_mv_s, a_s)
        # Match Critic's calibrated soft-pessimism so actor isn't over-penalized into timid valve freezing
        q_cv_pess = _pess_target(q1c, q2c, beta_pess)
        q_mv_pess = _pess_target(q1m, q2m, beta_pess)
        prc_m = (priv_s["p_cv"][..., 15] + priv_s["p_cv"][..., 16]).clamp(0.0, 1.0) * priv_s["cv_mask"]
        q_per_ep = (q_cv_pess * prc_m).sum(dim=-1) / prc_m.sum(dim=-1).clamp_min(1.0) + 0.1 * (
            (q_mv_pess * priv_s["mv_mask"]).sum(dim=-1) / priv_s["mv_mask"].sum(dim=-1).clamp_min(1.0)
        )
        tw_s = tail_w[ib_l.to(device)]
        l_q_raw = (q_per_ep * tw_s).sum() / tw_s.sum().clamp_min(1.0)
        # Exact TD3+BC scale normalization (soft-pessimistic Critic keeps Q bounded without clamp distortion)
        q_scale = l_q_raw.detach().abs().clamp_min(1.0)
        l_q_term = float(q_weight) * (l_q_raw / q_scale)
        for p in critic.parameters():
            p.requires_grad_(True)

    if tr_coef > 0.0:
        policy_ema.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            if s_start > 0:
                _, _, _, _, e_h0, e_p0 = policy_ema.forward_seq(
                    cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start]
                )
            else:
                e_h0, e_p0 = None, None
            mu_ema_w, _, _, _, _, _ = policy_ema.forward_seq(
                cv_obs[:, s_start:t1],
                mv_obs[:, s_start:t1],
                pair[:, s_start:t1],
                cm_full[:, s_start:t1],
                mm_full[:, s_start:t1],
                gru_h0=e_h0,
                pair_state0=e_p0,
                t_offset=s_start,
            )
        a_ema = torch.tanh(mu_ema_w[:, ctx:].float()) * mm
        l_tr = ((a_det - a_ema).square() * mm).sum() / mm.sum().clamp_min(1.0)

    # 3. Advantage-Gated Online DAgger (all told steps + post-ID blind steps `t >= blind_dag_start`)
    l_bc = torch.zeros((), device=device)
    if bc_coef > 0.0 and bool(ep["has_teacher"].any()):
        ht = ep["has_teacher"].to(device=device, dtype=torch.float32)[:, None, None]
        told = ep["told_mask"].to(device=device, dtype=torch.bool)[:, None, None]
        dag_g = ep["dag_gate"].to(device=device, dtype=torch.float32)[:, None, None]
        t_idx = torch.arange(t0, t1, device=device)[None, :, None]
        # Blind episodes: strictly ZERO teacher imitation for t < blind_dag_start (probing phase!)
        blind_post_id = (t_idx >= int(blind_dag_start)).float() * float(blind_dag_mult)
        elig_w = torch.where(told, torch.ones_like(mm), blind_post_id.expand_as(mm))
        # Shock/error upweighting prevents timid zero-action collapse on large disturbances & zone violations
        err_mag = ep["err_true"][:, t0:t1].to(device=device, dtype=torch.float32).abs().amax(dim=-1, keepdim=True)
        shock_w = (1.0 + 0.35 * err_mag).clamp(1.0, 3.0)
        t_can = ep["teacher_can"][:, t0:t1].to(device=device, dtype=torch.float32)
        w_bc = ht * dag_g * elig_w * shock_w * tail_w[:, None, None] * mm
        if float(w_bc.sum().item()) > 0.0:
            l_bc = (F.smooth_l1_loss(a_det, t_can, beta=0.10, reduction="none") * w_bc).sum() / w_bc.sum().clamp_min(1.0)

    total_loss = l_q_term + tr_coef * l_tr + sysid_coef * l_sysid + bc_coef * l_bc
    opt_pi.zero_grad(set_to_none=True)
    total_loss.backward()
    pi_gn = float(nn.utils.clip_grad_norm_(list(policy.parameters()) + list(sysid.parameters()), 1.5).item())
    opt_pi.step()

    return {
        **sys_stats,
        "l_q_pi": float(l_q_raw.item()),
        "l_tr": float(l_tr.item()),
        "l_bc": float(l_bc.item()),
        "act_rms": float((a_det.square() * mm).sum().div(mm.sum().clamp_min(1.0)).sqrt().item()),
        "pi_gn": pi_gn,
    }


@torch.no_grad()
def soft_update(src: nn.Module, dst: nn.Module, tau: float) -> None:
    for ps, pd in zip(src.parameters(), dst.parameters()):
        pd.data.mul_(1.0 - tau).add_(ps.data, alpha=tau)


# ==============================================================================
# 3. Exact Frozen Audited 720-Step AIOGym Bench Evaluator
# ==============================================================================
DEFAULT_CANARY_SUITES_720: tuple[tuple[str, int, str], ...] = (
    ("synth-12x5", 64, "synth-12x5_n64_w1_s720.refs.json"),
    ("shift-12x5", 32, "shift-12x5_n32_w1_s720.refs.json"),
    ("fault-12x5", 32, "fault-12x5_n32_w1_s720.refs.json"),
    ("unpaired-12x5", 64, "synth-12x5_n64_w1_s720.refs.json"),
    ("mech-heldout", 14, "mech-heldout_n14_w1_s720.refs.json"),
)

FULL_8TRACK_SUITES_720: tuple[tuple[str, int, str], ...] = (
    ("synth-12x5", 64, "synth-12x5_n64_w1_s720.refs.json"),
    ("synth-24x10", 32, "synth-24x10_n32_w1_s720.refs.json"),
    ("synth-48x20", 16, "synth-48x20_n16_w1_s720.refs.json"),
    ("shift-12x5", 32, "shift-12x5_n32_w1_s720.refs.json"),
    ("fault-12x5", 32, "fault-12x5_n32_w1_s720.refs.json"),
    ("mech-heldout", 14, "mech-heldout_n14_w1_s720.refs.json"),
    ("mech-industrial", 6, "mech-industrial_n6_w1_s720.refs.json"),
    ("unpaired-12x5", 64, "synth-12x5_n64_w1_s720.refs.json"),
)


@torch.no_grad()
def evaluate_aiogym_bench(
    policy: DenseAPCNet,
    refs_dir: Path,
    device: torch.device,
    *,
    suites: tuple[tuple[str, int, str], ...] = DEFAULT_CANARY_SUITES_720,
    steps: int = 720,
    cached_batches: Optional[dict[str, Any]] = None,
    amp: bool = True,
) -> dict[str, dict[str, float]]:
    """Run exact frozen audited AIOGym Bench 0-100 evaluation on GPU (0 = Hold, 100 = causal oracle MPC)."""
    policy.eval()
    _maybe_trim_cuda_cache(device, force=True)
    results: dict[str, dict[str, float]] = {}
    for name, n_units, ref_file in suites:
        track = load_eval_track_detailed(refs_dir, name, n_units, ref_file, steps, cached_batches)
        if not track.runnable or track.batches is None:
            print(f"[eval] Skipping {name} ({ref_file}): {track.reason}. Check the frozen pack and refs.", flush=True)
            continue
        batches_cpu = track.batches
        # Step ODE mechanistic plants on CPU (avoids tiny-kernel CUDA launch overhead), linear suites on GPU
        run_batches = batches_cpu if name.startswith("mech-") else [b.to(device) for b in batches_cpu]
        ctl = DenseAPCController(policy, device=device, amp=amp)
        res = PublicRunner(unpaired=(name == "unpaired-12x5")).run(run_batches, ctl, steps=steps)
        ul = res.unit_losses.detach().cpu().numpy()
        if track.normalizable and track.scale is not None:
            _, unit_sc, _ = per_unit_recovery(ul, track.scale.hold_losses, track.scale.oracle_losses, tau_floor=track.scale.tau_floor)
            mean_sc = float(np.mean(unit_sc))
            results[name] = {
                "status": "scored",
                "score": round(mean_sc, 2),
                "med": round(float(np.median(unit_sc)), 2),
                "loss": round(float(ul.mean()), 2),
                "safe": round(float(res.safe_pct), 1),
                "in_spec_pct": round(float(res.in_spec_pct), 1),
                "action_tv": round(float(res.mean_tv), 4),
            }
            if name == "synth-12x5":
                b0 = run_batches[0]
                P0 = b0.params(torch.zeros(b0.n, dtype=torch.long, device=b0.device), 0)
                t0 = b0.task(torch.zeros(b0.n, dtype=torch.long, device=b0.device), 0)
                K_abs = (
                    P0["K"][:, :, : b0.nmv].abs().float()
                    * b0.c["slew"][:, None, :].float()
                    / t0["scale"][:, :, None].float().clamp_min(1e-6)
                )
                K_eff = (K_abs * b0.c["rowm"][:, :, None].float() * b0.c["mvm"][:, None, :].float()).amax(dim=(1, 2)).cpu().numpy()
                qs = np.quantile(K_eff, [0.0, 0.25, 0.5, 0.75, 1.0])
                for qi in range(4):
                    m = (K_eff >= qs[qi]) & (K_eff <= qs[qi + 1] + (1e-5 if qi == 3 else -1e-9))
                    results[name][f"q{qi}"] = round(float(unit_sc[m].mean()), 1)
        else:
            results[name] = summarize_raw_track_result(res, track)
        del run_batches, ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


# Backwards-compatible alias for unit tests
evaluate_h5_canary = evaluate_aiogym_bench


# ==============================================================================
# 4. Main Training Loop
# ==============================================================================
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DenseAPC v2 Black-Box RL + Online DAgger + NeuralPairMemory Trainer")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--refs-dir", type=str, default="/mnt/d/aiogym2-runs/h5_bench_v2/refs")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-pair", type=int, default=32)
    ap.add_argument("--d-q", type=int, default=192)
    ap.add_argument("--sizes", type=str, default="12x5:1.0", help="Size weights e.g. '12x5:0.65,24x10:0.25,48x20:0.10'")
    ap.add_argument("--batch-12", type=int, default=16)
    ap.add_argument("--batch-24", type=int, default=8)
    ap.add_argument("--batch-48", type=int, default=4)
    ap.add_argument("--mech-prob", type=float, default=0.20)
    ap.add_argument("--mech-batch", type=int, default=4)
    ap.add_argument("--mech-drift-prob", type=float, default=0.50)
    ap.add_argument("--unpaired", type=float, default=0.25)
    ap.add_argument("--faults", type=float, default=0.25)
    ap.add_argument("--stock-p", type=float, default=0.45)
    ap.add_argument("--iz-p", type=float, default=0.55)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--long-steps", type=int, default=720)
    ap.add_argument("--long-rollout-prob", type=float, default=0.30)
    ap.add_argument("--chunk-len", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.80)
    ap.add_argument("--beta-pess", type=float, default=0.15)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--tau-ema", type=float, default=0.02)
    ap.add_argument("--k-cf", type=int, default=12)
    ap.add_argument("--n-cf-steps", type=int, default=8)
    ap.add_argument("--m-pert", type=int, default=2)
    ap.add_argument("--cf-weight", type=float, default=4.0)
    ap.add_argument("--sysid-coef", type=float, default=0.6)
    ap.add_argument("--bc-coef", type=float, default=1.0)
    ap.add_argument("--bc-floor", type=float, default=0.30)
    ap.add_argument("--blind-dag-start", type=int, default=48)
    ap.add_argument("--blind-dag-mult", type=float, default=0.50)
    ap.add_argument("--q-coef", type=float, default=0.15)
    ap.add_argument("--tr-coef", type=float, default=0.50)
    ap.add_argument("--tail-weight-max", type=float, default=3.5)
    ap.add_argument("--replay-priority", type=float, default=1.5)
    ap.add_argument("--q-ev-gate", type=float, default=0.72)
    ap.add_argument("--cf-sgn-gate", type=float, default=0.78)
    ap.add_argument("--warmup-iters", type=int, default=40)
    ap.add_argument("--explore-std", type=float, default=0.08)
    ap.add_argument("--blind-probe-std", type=float, default=0.22)
    ap.add_argument("--q-steps", type=int, default=12)
    ap.add_argument("--pi-steps", type=int, default=8)
    ap.add_argument("--replay-cap", type=int, default=16)
    ap.add_argument("--lr-pi", type=float, default=3e-4)
    ap.add_argument("--lr-q", type=float, default=5e-4)
    ap.add_argument("--lr-min-frac", type=float, default=0.15)
    ap.add_argument("--lr-decay-iters", type=int, default=2000)
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--max-iters", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=25, help="0 disables evaluation and saves last.pt every 25 iterations")
    ap.add_argument("--eval-full", action="store_true", default=False)
    ap.add_argument("--eval-ema", action="store_true", default=False)
    ap.add_argument("--quiet-hours", type=str, default="", help="Optional CST quiet window e.g. '00:00-10:30' for guomao")
    ap.add_argument("--quiet-eval-margin-min", type=float, default=20.0, help="Pre-eval quiet buffer minutes so evals never spill past quiet start")
    ap.add_argument("--reset-iter", action="store_true", default=False, help="Reset iter counter & cosine schedule on warm-start resume")
    ap.add_argument("--reset-best", action="store_true", default=False, help="Reset best_main tracker on resume (e.g. when switching eval suites)")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--prefetch-workers", type=int, default=3)
    ap.add_argument(
        "--allow-unselectable-bench",
        action="store_true",
        default=False,
        help="Continue training for monitoring even if frozen bench inputs cannot produce a complete selectable best.pt.",
    )
    args = ap.parse_args(argv)
    if args.eval_every < 0:
        ap.error("--eval-every must be non-negative")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 7)

    assert_zero_leakage(seed=None)

    policy = DenseAPCNet(d=args.d, n_layers=args.layers, n_heads=args.heads, d_pair=args.d_pair).to(device)
    policy_ema = copy.deepcopy(policy).to(device)
    for p in policy_ema.parameters():
        p.requires_grad_(False)
    sysid = SysIDHeads(d=args.d, d_pair_in=args.d_pair).to(device)
    critic = PrivilegedCVCritic(d_pol=args.d, d_q=args.d_q).to(device)
    critic_targ = copy.deepcopy(critic).to(device)
    for p in critic_targ.parameters():
        p.requires_grad_(False)

    opt_pi = torch.optim.AdamW(list(policy.parameters()) + list(sysid.parameters()), lr=args.lr_pi, weight_decay=1e-2)
    opt_q = torch.optim.AdamW(critic.parameters(), lr=args.lr_q, weight_decay=1e-4)

    eval_suites = FULL_8TRACK_SUITES_720 if args.eval_full else DEFAULT_CANARY_SUITES_720
    eval_cache: dict[str, Any] = {}
    if args.eval_every > 0:
        bench_preflight = preflight_bench_suites(
            Path(args.refs_dir),
            eval_suites,
            steps=720,
            cached_batches=eval_cache,
            verbose=True,
        )
        require_selectable_bench_preflight(
            bench_preflight,
            select_by="bench",
            run_name="DenseAPC v2.2",
            allow_unselectable=bool(args.allow_unselectable_bench),
            dev_hint="--eval-every 0",
        )
    best_main_id = None
    start_iter = 0
    best_main = -1e9
    total_env_steps = 0
    q_ev_ema = 0.0
    cf_sgn_ema = 0.5
    q_grad_active = False
    q_active_iter = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ck["policy"])
        if "policy_ema" in ck:
            policy_ema.load_state_dict(ck["policy_ema"])
        else:
            policy_ema.load_state_dict(ck["policy"])
        if "sysid" in ck:
            sysid.load_state_dict(ck["sysid"])
        if "critic" in ck:
            critic.load_state_dict(ck["critic"])
        if "critic_targ" in ck:
            critic_targ.load_state_dict(ck["critic_targ"])
        else:
            critic_targ.load_state_dict(critic.state_dict())
        if "opt_pi" in ck:
            opt_pi.load_state_dict(ck["opt_pi"])
        if "opt_q" in ck:
            opt_q.load_state_dict(ck["opt_q"])
        meta_r = ck.get("meta") or {}
        start_iter = 0 if args.reset_iter else int(meta_r.get("iter", 0))
        if not args.reset_best and args.eval_every > 0:
            best_main_id = bench_eval_id(Path(args.refs_dir), eval_suites)
            best_main = resume_best(meta_r, "best_main", best_main_id)
        total_env_steps = 0 if args.reset_iter else int(meta_r.get("env_steps", 0))
        q_ev_ema = float(meta_r.get("q_ev_ema", q_ev_ema))
        cf_sgn_ema = float(meta_r.get("cf_sgn_ema", cf_sgn_ema))
        q_grad_active = bool(meta_r.get("q_grad_active", q_grad_active))
        q_active_iter = 0 if args.reset_iter else int(meta_r.get("q_active_iter", q_active_iter))
        print(
            f"[DenseAPC v2.2] Resumed from {args.resume} at iter={start_iter} "
            f"(reset_iter={args.reset_iter} reset_best={args.reset_best}) "
            f"best_main={best_main:+.2f} q_active={q_grad_active}",
            flush=True,
        )

    n_pol = sum(p.numel() for p in policy.parameters())
    n_q = sum(p.numel() for p in critic.parameters())
    print(
        f"[DenseAPC v2.2] device={device} | policy={n_pol/1e6:.2f}M | critic={n_q/1e6:.2f}M | "
        f"sizes={args.sizes} | tail_w={args.tail_weight_max} prio={args.replay_priority} | "
        f"quiet='{args.quiet_hours}' (+{args.quiet_eval_margin_min:.0f}m eval buf) | out={out_dir}",
        flush=True,
    )

    size_weights = parse_size_weights(args.sizes)
    batch_by_size = {(12, 5): args.batch_12, (24, 10): args.batch_24, (48, 20): args.batch_48}

    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=size_weights,
        batch_by_size=batch_by_size,
        mech_prob=args.mech_prob,
        mech_batch=args.mech_batch,
        mech_fams_per_batch=2,
        mech_drift_prob=args.mech_drift_prob,
        unpaired_prob=args.unpaired,
        faults_prob=args.faults,
        stock_p=args.stock_p,
        iz_p=args.iz_p,
        stay_min=1,
        stay_max=1,
        teacher_mode="public_mpc",
        teacher_horizon=48,
        teacher_relin_every=16,
        teacher_relin_delay=3,
        precompute_baselines=True,
        precompute_teacher_baseline=False,
        baseline_steps=256,
        base_seed=args.seed + start_iter * 17,
    )
    prefetch = AsyncBatchPrefetcher(factory, workers=args.prefetch_workers, maxsize=4).start()
    replay: deque[dict[str, Any]] = deque(maxlen=args.replay_cap)
    metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    eval_f = (out_dir / "eval_history.jsonl").open("a", encoding="utf-8")

    t_start = time.time()

    try:
        for it in range(start_iter + 1, start_iter + args.max_iters + 1):
            _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=120.0)

            elapsed_h = (time.time() - t_start) / 3600.0
            if elapsed_h >= args.hours:
                print(f"[DenseAPC v2.2] Reached time budget {args.hours}h at iter {it-1}, stopping cleanly.", flush=True)
                break

            lr_pi_cur = _cosine_lr(args.lr_pi, it, args.warmup_iters, args.lr_decay_iters, args.lr_min_frac)
            lr_q_cur = _cosine_lr(args.lr_q, it, args.warmup_iters, args.lr_decay_iters, max(0.25, args.lr_min_frac))
            for pg in opt_pi.param_groups:
                pg["lr"] = lr_pi_cur
            for pg in opt_q.param_groups:
                pg["lr"] = lr_q_cur

            ready = prefetch.get()
            in_warmup = it <= args.warmup_iters
            u = float(torch.rand(1, generator=rng).item())
            if in_warmup:
                # Warmup: 60% student Online DAgger + 25% lightly noised teacher + 15% PRBS SysID excitation
                if u < 0.25:
                    mode = "teacher_noisy"
                elif u < 0.40:
                    mode = "prbs"
                else:
                    mode = "policy"
                bc_cur = float(args.bc_coef)
            else:
                # Post-warmup: 82% student closed-loop + 8% teacher_noisy anchor + 10% PRBS SysID
                if u < 0.08:
                    mode = "teacher_noisy"
                elif u < 0.18:
                    mode = "prbs"
                else:
                    mode = "policy"
                # Smooth cosine/linear decay to bc_floor (advantage-gated so it never caps above-teacher performance)
                prog = min(1.0, float(it - args.warmup_iters) / 160.0)
                bc_cur = float(args.bc_floor) + (float(args.bc_coef) - float(args.bc_floor)) * (1.0 - prog)

            use_long = (
                not in_warmup
                and mode == "policy"
                and args.long_rollout_prob > 0.0
                and args.long_steps > args.steps
                and float(torch.rand(1, generator=rng).item()) < args.long_rollout_prob
            )
            roll_steps = int(args.long_steps) if use_long else int(args.steps)

            t_r0 = time.time()
            ep = collect_blackbox_rollout(
                ready,
                policy,
                steps=roll_steps,
                device=device,
                amp=args.amp,
                mode=mode,
                explore_std=args.explore_std,
                blind_probe_std=args.blind_probe_std,
                blind_probe_steps=args.blind_dag_start,
                n_cf_steps=args.n_cf_steps,
                k_cf=args.k_cf,
                m_pert=args.m_pert,
                query_teacher=(bc_cur > 0.0),
                rng=rng,
            )
            dt_roll = time.time() - t_r0
            total_env_steps += ep["B"] * ep["T"]
            replay.append(ep)

            t_u0 = time.time()
            q_stats_all: list[dict[str, float]] = []
            pi_stats_all: list[dict[str, float]] = []

            n_q_eps = min(3, len(replay))
            q_per_ep = max(1, args.q_steps // n_q_eps)
            for ei in range(n_q_eps):
                is_newest = ei == 0
                ep_q = replay[-1] if is_newest else _sample_replay_episode(replay, args.replay_priority, rng=rng)
                mu_a, hcv_a, hmv_a = _episode_forward_belief(policy, ep_q, device, args.amp)
                y_cv, y_mv, v_cv, _ = compute_per_cv_targets(
                    critic_targ,
                    ep_q,
                    mu_a,
                    hcv_a,
                    hmv_a,
                    gamma=args.gamma,
                    lam=args.lam,
                    is_fresh_onpolicy=is_newest,
                    beta_pess=args.beta_pess,
                    device=device,
                )
                for _ in range(q_per_ep):
                    qst = train_critic_step(
                        critic,
                        critic_targ,
                        opt_q,
                        ep_q,
                        hcv_a,
                        hmv_a,
                        mu_a,
                        y_cv,
                        y_mv,
                        v_cv,
                        gamma=args.gamma,
                        cf_weight=args.cf_weight,
                        batch_states=1024,
                        beta_pess=args.beta_pess,
                        device=device,
                    )
                    soft_update(critic, critic_targ, args.tau)
                    q_stats_all.append(qst)
                del mu_a, hcv_a, hmv_a, y_cv, y_mv, v_cv

            _ev_vals = [x["q_ev"] for x in q_stats_all if math.isfinite(x["q_ev"])]
            _cf_vals = [x["cf_sgn_match"] for x in q_stats_all if math.isfinite(x["cf_sgn_match"])]
            if _ev_vals:
                q_ev_ema = 0.85 * q_ev_ema + 0.15 * float(np.mean(_ev_vals))
            if _cf_vals:
                cf_sgn_ema = 0.85 * cf_sgn_ema + 0.15 * float(np.mean(_cf_vals))

            # STRICT calibration gate (ZERO blind timeout override!)
            if (
                not q_grad_active
                and it >= args.warmup_iters
                and q_ev_ema >= args.q_ev_gate
                and cf_sgn_ema >= args.cf_sgn_gate
            ):
                q_grad_active = True
                q_active_iter = it
                # Sync EMA anchor to current converged DAgger policy at exact RL transition point!
                policy_ema.load_state_dict(policy.state_dict())
                print(
                    f"[DenseAPC v2] Critic CALIBRATED at iter {it} "
                    f"(q_ev_ema={q_ev_ema:.2f}, cf_sgn_ema={cf_sgn_ema:.2f}) -> activating ramped TD3+BC dQ/da!",
                    flush=True,
                )

            if q_grad_active:
                q_ramp = min(1.0, float(it - q_active_iter + 1) / 30.0)
                q_w_cur = float(args.q_coef) * q_ramp
            else:
                q_w_cur = 0.0

            for ps_i in range(args.pi_steps):
                ep_p = replay[-1] if ps_i == 0 else _sample_replay_episode(replay, args.replay_priority, rng=rng)
                pst = train_actor_and_sysid_step(
                    policy,
                    policy_ema,
                    sysid,
                    critic,
                    opt_pi,
                    ep_p,
                    chunk_len=args.chunk_len,
                    sysid_coef=args.sysid_coef,
                    bc_coef=bc_cur,
                    blind_dag_start=args.blind_dag_start,
                    blind_dag_mult=args.blind_dag_mult,
                    q_weight=q_w_cur,
                    tr_coef=args.tr_coef if (q_grad_active or ep_p["mode"] == "prbs") else 0.0,
                    beta_pess=args.beta_pess,
                    tail_weight_max=args.tail_weight_max,
                    amp=args.amp,
                    device=device,
                )
                pi_stats_all.append(pst)

            soft_update(policy, policy_ema, args.tau_ema)
            if it == args.warmup_iters:
                policy_ema.load_state_dict(policy.state_dict())
            _maybe_trim_cuda_cache(device, frac=0.72)
            dt_upd = time.time() - t_u0

            def _avg(lst: list[dict[str, float]], key: str) -> float:
                vals = [x[key] for x in lst if key in x and math.isfinite(x[key])]
                return float(np.mean(vals)) if vals else float("nan")

            row = {
                "iter": it,
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                "env_steps": total_env_steps,
                "mode": mode,
                "dims": f"{ep['ncv']}x{ep['nmv']}",
                "mech": ep["is_mech"],
                "ep_loss": round(ep["ep_loss"], 3),
                "ep_score_est": round(ep["ep_score_est"], 2),
                "ep_p10": round(float(torch.quantile(ep["unit_score"], 0.10).item()), 1),
                "trip": round(ep["trip_rate"], 3),
                "q_td": round(_avg(q_stats_all, "l_q_td"), 4),
                "q_cf": round(_avg(q_stats_all, "l_q_cf"), 4),
                "q_ev": round(_avg(q_stats_all, "q_ev"), 3),
                "cf_sgn": round(_avg(q_stats_all, "cf_sgn_match"), 3),
                "q_ev_ema": round(q_ev_ema, 3),
                "cf_sgn_ema": round(cf_sgn_ema, 3),
                "l_q_pi": round(_avg(pi_stats_all, "l_q_pi"), 4),
                "l_tr": round(_avg(pi_stats_all, "l_tr"), 4),
                "l_sysid": round(_avg(pi_stats_all, "l_sysid"), 4),
                "l_bc": round(_avg(pi_stats_all, "l_bc"), 4),
                "unpub_sgn": round(_avg(pi_stats_all, "unpub_sgn_acc"), 3),
                "blind_sgn": round(_avg(pi_stats_all, "blind_sgn_acc"), 3),
                "logk_mae": round(_avg(pi_stats_all, "logk_mae"), 3),
                "integ_acc": round(_avg(pi_stats_all, "integ_acc"), 3),
                "rms": round(_avg(pi_stats_all, "act_rms"), 3),
                "q_w": round(q_w_cur, 3),
                "bc_w": round(bc_cur, 3),
                "dt_roll": round(dt_roll, 2),
                "dt_upd": round(dt_upd, 2),
            }
            metrics_f.write(json.dumps(row) + "\n")
            metrics_f.flush()

            if it == start_iter + 1 or it % 5 == 0:
                print(
                    f"[it {it:4d} | {row['elapsed_min']:5.1f}m | {total_env_steps/1e3:6.1f}k | {row['dims']:5s} {mode:13s}] "
                    f"sc~{row['ep_score_est']:+5.1f} trip={row['trip']:.2f} | "
                    f"Q: td={row['q_td']:.3f} ev={row['q_ev_ema']:.2f} cf={row['cf_sgn_ema']:.2f} w={row['q_w']:.2f} | "
                    f"ID: unp={row['unpub_sgn']:.2f} bld={row['blind_sgn']:.2f} km={row['logk_mae']:.2f} ig={row['integ_acc']:.2f} | "
                    f"pi: bc={row['l_bc']:.3f} q={row['l_q_pi']:.2f} tr={row['l_tr']:.4f} rms={row['rms']:.2f} ({dt_roll:.1f}+{dt_upd:.1f}s)",
                    flush=True,
                )

            if args.eval_every == 0:
                if it % 25 == 0 or it == start_iter + args.max_iters:
                    save_dense_ckpt(
                        str(out_dir / "last.pt"), policy, sysid, critic,
                        policy_ema=policy_ema, critic_targ=critic_targ, opt_pi=opt_pi, opt_q=opt_q,
                        meta={"iter": it, "elapsed_min": row["elapsed_min"], "env_steps": total_env_steps},
                    )
            elif it % args.eval_every == 0 or it == args.warmup_iters:
                _maybe_sleep_quiet_hours(
                    args.quiet_hours, device=device, margin_sec=max(0.0, float(args.quiet_eval_margin_min)) * 60.0
                )
                t_e0 = time.time()
                use_ema_eval = bool(args.eval_ema and it > args.warmup_iters)
                eval_pol = policy_ema if use_ema_eval else policy
                ev = evaluate_aiogym_bench(
                    eval_pol, Path(args.refs_dir), device, suites=eval_suites, steps=720, cached_batches=eval_cache, amp=args.amp
                )
                dt_ev = time.time() - t_e0
                ev_meta = summarize_bench_eval(ev, eval_suites)
                ran_full = bool(ev_meta["complete"])
                main_mean_opt = ev_meta["main_mean"]
                current_id = bench_eval_id(Path(args.refs_dir), eval_suites, cached_batches=eval_cache) if ran_full else None
                is_new_best = (
                    ran_full
                    and main_mean_opt is not None
                    and (current_id != best_main_id or float(main_mean_opt) > best_main)
                )
                if is_new_best and main_mean_opt is not None:
                    best_main_id = current_id
                    best_main = float(main_mean_opt)
                ev_row = {
                    "iter": it,
                    "elapsed_min": row["elapsed_min"],
                    "env_steps": total_env_steps,
                    "complete": ran_full,
                    "main_mean": main_mean_opt,
                    "partial_main_mean": ev_meta["partial_main_mean"],
                    "scored_tracks": ev_meta["scored_tracks"],
                    "raw_only_tracks": ev_meta["raw_only_tracks"],
                    "missing_tracks": ev_meta["missing_tracks"],
                    "best_main": round(best_main, 2) if best_main > -1e8 else None,
                    "best_main_id": best_main_id,
                    "eval_source": "policy_ema" if use_ema_eval else "policy",
                    "lr_pi": round(lr_pi_cur, 7),
                    "q_ev_ema": round(q_ev_ema, 4),
                    "cf_sgn_ema": round(cf_sgn_ema, 4),
                    "q_grad_active": bool(q_grad_active),
                    "q_active_iter": int(q_active_iter),
                    "suites": ev,
                }
                eval_f.write(json.dumps(ev_row) + "\n")
                eval_f.flush()
                summary = format_bench_summary_line(ev)
                keff_str = ""
                if "synth-12x5" in ev and "q0" in ev["synth-12x5"]:
                    s0 = ev["synth-12x5"]
                    keff_str = f" | Keff=[{s0['q0']},{s0['q1']},{s0['q2']},{s0['q3']}]"
                src_tag = " EMA" if use_ema_eval else ""
                main_str = (
                    f"{main_mean_opt:+.2f}"
                    if main_mean_opt is not None
                    else (
                        f"MISSING(partial={ev_meta['partial_main_mean']:+.2f})"
                        if ev_meta["partial_main_mean"] is not None
                        else "MISSING"
                    )
                )
                print(
                    f"*** [AIOGym Bench it={it}{src_tag} | {row['elapsed_min']:.1f}m | {dt_ev:.1f}s] "
                    f"main={main_str} | {summary}{keff_str}",
                    flush=True,
                )
                save_dense_ckpt(
                    str(out_dir / "last.pt"),
                    policy,
                    sysid,
                    critic,
                    policy_ema=policy_ema,
                    critic_targ=critic_targ,
                    opt_pi=opt_pi,
                    opt_q=opt_q,
                    meta=ev_row,
                )
                if is_new_best:
                    save_dense_ckpt(
                        str(out_dir / "best.pt"),
                        eval_pol,
                        sysid,
                        critic,
                        policy_ema=policy_ema,
                        critic_targ=critic_targ,
                        opt_pi=opt_pi,
                        opt_q=opt_q,
                        meta=ev_row,
                    )
                    print(f"    -> NEW BEST checkpoint saved (main={best_main:+.2f}, src={ev_row['eval_source']})", flush=True)
    finally:
        prefetch.stop()
        metrics_f.close()
        eval_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
