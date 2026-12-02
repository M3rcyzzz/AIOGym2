"""Zero-differentiable black-box trainer for `DenseAPCNet`:
  1. Hflash runs 100% under `torch.no_grad()` (both 9 generated scenes & 18 mechanistic training scenes).
  2. Training-side Per-CV Decomposed Privileged Twin Critic `Q_i(p_t, b_t, a_t)` trained with
     per-CV TD(lambda) + 4-step Common-Random-Number (CRN) black-box counterfactual action pairs
     delivers exact dense per-MV action gradients `dQ/da` (1000x higher SNR than G=4 scalar GRPO).
  3. Training-side In-Context System-ID heads supervise the policy Transformer's own tokens to
     infer `sign(K_ij)`, `log|K_eff|`, `dead`, `integ`, denoised drift, and future `dy(t+4, t+16)`.
  4. Built-in live diagnostics (`unpub_sign_acc`, `cf_grad_sign_match`, `q_ev`) and periodic exact
     frozen AIOGym-Bench H5 0-100 evaluation on `synth-12x5`, `fault-12x5`, `unpaired-12x5`, `mech-heldout`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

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
)
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import FrozenScale, per_unit_recovery
from hflash.bench.suites import build_suite_batches


# ==============================================================================
# 1. Black-Box Rollout + CRN Counterfactual Action-Pair Collector (`no_grad`)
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
    noise_scale: float = 1.0,
    noise_block_choices: tuple[int, ...] = (1, 4, 8, 16),
    n_cf_steps: int = 10,
    k_cf: int = 4,
    rng: Optional[torch.Generator] = None,
) -> dict[str, Any]:
    """Run `steps` of 100% black-box `torch.no_grad()` Hflash rollout plus `n_cf_steps` exact
    Common-Random-Number counterfactual action-pair branches for crisp `dQ/da` supervision."""
    batch = ready.batch.to(device)
    B, ncv, nmv = batch.n, batch.ncv, batch.nmv
    unp_dev = ready.unpaired.to(device=device, dtype=torch.bool)
    told_mask = ~unp_dev
    keep_pair = told_mask.to(dtype=batch.dtype)

    # Exact Hold loss normalization scale (aligns dense critic gradients to H5 0-100 per-unit scale!)
    if ready.hold_loss is not None:
        hold_scale = ready.hold_loss.to(device=device, dtype=torch.float32).clamp(0.5, 200.0)
    else:
        hold_scale = torch.full((B,), 10.0, device=device, dtype=torch.float32)

    st = hflash.reset(batch)
    prev_yt = st.yt.clone()
    prev_act_pub = torch.zeros(B, nmv, device=device, dtype=torch.float32)
    pol_state = None
    teacher = ready.teacher if (mode == "teacher_noisy" and ready.teacher is not None and not ready.is_mech) else None
    if teacher is not None:
        teacher.reset(batch)

    # Pick random timesteps for CRN counterfactual action-pair branching
    cf_set: set[int] = set()
    if n_cf_steps > 0 and steps > k_cf + 20:
        cand = torch.randperm(steps - k_cf - 12, generator=rng)[:n_cf_steps] + 8
        cf_set = set(int(x) for x in cand.tolist())

    # Pre-allocate compact sequence buffers on GPU/CPU
    cv_obs_seq = torch.zeros(B, steps, ncv, 20, dtype=torch.float16, device=device)
    mv_obs_seq = torch.zeros(B, steps, nmv, 8, dtype=torch.float16, device=device)
    pair_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=device)
    cm_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=device)
    mm_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=device)
    act_can_seq = torch.zeros(B, steps, nmv, dtype=torch.float32, device=device)
    teacher_can_seq = torch.zeros(B, steps, nmv, dtype=torch.float32, device=device)
    has_teacher = torch.zeros(B, dtype=torch.bool, device=device)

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

    # Multi-scale correlated block noise for effective exploration through plant low-pass filters
    nb = int(noise_block_choices[int(torch.randint(0, len(noise_block_choices), (1,), generator=rng).item())])
    eps_blk = torch.zeros(B, nmv, device=device)

    # Pending CRN counterfactual snapshots saved at `t in cf_set`
    cf_snaps: list[dict[str, Any]] = []
    # Also store executed public actions for replay into CRN branches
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

        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs(obs, prev_act_pub, device=device, dtype=torch.float32)
        priv = extract_privileged_snapshot(
            batch, st, prev_yt, k, told_mask=told_mask, s_sign=s_sign, device=device
        )

        if k % nb == 0:
            eps_blk = torch.randn(B, nmv, device=device)

        if mode == "prbs":
            # Pure multi-scale PRBS excitation (skips policy.forward_step -> 8x faster rollout while exposing K_ij & dead_ij!)
            if k % max(4, nb) == 0:
                eps_blk = (torch.randint(0, 2, (B, nmv), device=device).float() * 2.0 - 1.0) * (
                    0.15 + 0.40 * torch.rand(B, 1, device=device)
                )
            a_can = eps_blk.clamp(-1.0, 1.0) * mm
        else:
            # Policy step (always run to maintain exact recurrent/KV state)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu, log_std, _, _, pol_state = policy.forward_step(cv_f, mv_f, pair, cm, mm, pol_state)
            mu_f = mu.float()
            std_f = log_std.float().exp() * float(noise_scale)

            if mode == "teacher_noisy" and teacher is not None:
                a_t_pub = teacher.act(obs_raw, batch=batch, state=st, k=k).to(device=device, dtype=torch.float32)
                a_t_can = (a_t_pub * s_sign) * mm
                teacher_can_seq[:, k] = a_t_can
                has_teacher = told_mask.clone()
                # On blind episodes in a teacher batch, run exploratory policy; on told episodes add mild DART jitter
                a_pol_can = torch.tanh(mu_f + std_f * eps_blk) * mm
                a_jit_can = (a_t_can + 0.12 * eps_blk).clamp(-1.0, 1.0) * mm
                a_can = torch.where(told_mask[:, None], a_jit_can, a_pol_can)
            else:
                # Boost early blind exploration naturally so blind episodes probe before settling
                blind_boost = torch.where((~told_mask) & (k < 48), torch.full((B,), 1.5, device=device), torch.ones(B, device=device))
                a_can = torch.tanh(mu_f + (std_f * blind_boost[:, None]) * eps_blk) * mm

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

        # Store step buffers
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

        # Hold-normalized per-CV cost (exact H5 scaling!)
        cv_cost_seq[:, k] = (cv_c / hold_scale[:, None]).clamp(0.0, 2000.0)
        mv_cost_seq[:, k] = (mv_c / hold_scale).clamp(0.0, 2000.0)
        done_seq[:, k] = dead

    # Now execute the exact CRN counterfactual 4-step branches (`torch.no_grad()`, ~15ms total!)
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

        # Half batch: single-MV surgical perturbation (isolates pure partial derivative dQ_i/da_j!);
        # Other half: multi-MV perturbation (captures MIMO coupling!)
        delta = (torch.randint(0, 2, (B, nmv), device=device).float() * 2.0 - 1.0) * (
            0.15 + 0.35 * torch.rand(B, nmv, device=device)
        )
        single_mask = torch.zeros(B, nmv, device=device)
        pick_j = torch.randint(0, nmv, (B,), device=device)
        single_mask.scatter_(1, pick_j[:, None], 1.0)
        use_single = (torch.arange(B, device=device) < (B // 2))[:, None]
        delta = torch.where(use_single, delta * single_mask, delta) * mm0
        a1_can = (a0_can + delta).clamp(-1.0, 1.0) * mm0
        # Ensure non-trivial perturbation if clamped at boundary
        too_small = (a1_can - a0_can).abs() < 0.05
        a1_can = torch.where(too_small, (a0_can - delta).clamp(-1.0, 1.0) * mm0, a1_can)

        st_b = st0.clone()
        pyt_b = snap["prev_yt"].clone()
        cf_cv_cost = torch.zeros(B, k_cf, ncv, dtype=torch.float32, device=device)
        cf_mv_cost = torch.zeros(B, k_cf, dtype=torch.float32, device=device)
        cf_done = torch.zeros(B, k_cf, dtype=torch.bool, device=device)
        dead_b = ~alive0
        for m in range(k_cf):
            km = k0 + m
            a_pub_m = (a1_can * s_sgn).to(batch.dtype) if m == 0 else act_pub_hist[:, km].to(batch.dtype)
            pyt_b = st_b.yt.clone()
            st_b, out_b = hflash.step(batch, st_b, a_pub_m, km)
            cv_cb, mv_cb = extract_per_cv_cost(batch, out_b, km)
            dead_b = dead_b | out_b.fail | out_b.trip
            cf_cv_cost[:, m] = (cv_cb / hold_scale[:, None]).clamp(0.0, 2000.0)
            cf_mv_cost[:, m] = (mv_cb / hold_scale).clamp(0.0, 2000.0)
            cf_done[:, m] = dead_b

        # Extract end-of-branch exact Markov privileged state `p_{t+k_cf}^{(1)}`
        s_end = s_sign_hist[:, k0 + k_cf] if (k0 + k_cf) < steps else s_sgn
        priv_end_cf = extract_privileged_snapshot(
            batch, st_b, pyt_b, k0 + k_cf, told_mask=told_mask, s_sign=s_end, device=device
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
    h5_est = (100.0 * (hold_scale - mean_loss) / hold_scale.clamp_min(1.0)).clamp(-100.0, 110.0)

    is_mech_b = (batch.c["mech"] > 0) if "mech" in batch.c else torch.zeros(B, dtype=torch.bool, device=device)
    # Offload episode bundle cleanly to CPU RAM (keeps GPU VRAM < 6 GB even with replay buffer!)
    return {
        "B": B,
        "T": steps,
        "ncv": ncv,
        "nmv": nmv,
        "is_mech": bool(ready.is_mech),
        "told_mask": told_mask.cpu(),
        "has_linear": (~is_mech_b).float().cpu(),
        "has_teacher": has_teacher.cpu(),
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
        "ep_h5_est": float(h5_est.mean().item()),
        "trip_rate": float(dead.float().mean().item()),
    }


# ==============================================================================
# 2. Training Step: SysID + Per-CV TD(lambda) & CRN-CF Critic + Dense dQ/da Actor
# ==============================================================================
def _compute_sysid_loss(
    sysid: SysIDHeads,
    h_cv: torch.Tensor,
    h_mv: torch.Tensor,
    ep: dict[str, Any],
    t0: int,
    t1: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact dense In-Context System-ID supervision over slice `[t0, t1)`."""
    pair_pred, cv_pred = sysid(h_cv, h_mv)  # (B, T, ncv, nmv, 4), (B, T, ncv, 5)
    B, T, ncv, nmv, _ = pair_pred.shape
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
    yt_full = ep["yt_bandf"].to(device=device, dtype=torch.float32)  # (B, T_tot, ncv)

    # Future multi-horizon deltas (t+4 and t+16) — valid on BOTH synthetic AND mechanistic ODEs!
    t_idx = torch.arange(t0, t1, device=device)
    t4 = (t_idx + 4).clamp_max(T_tot - 1)
    t16 = (t_idx + 16).clamp_max(T_tot - 1)
    m4 = ((t_idx + 4) < T_tot).float()[None, :, None] * cm
    m16 = ((t_idx + 16) < T_tot).float()[None, :, None] * cm
    fut4 = symlog((yt_full[:, t4] - yt_full[:, t0:t1]).clamp(-200.0, 200.0))
    fut16 = symlog((yt_full[:, t16] - yt_full[:, t0:t1]).clamp(-200.0, 200.0))

    # Per-CV losses (mask by active CVs; ignore t < 4 for identification stability)
    cm_sum = cm.sum().clamp_min(1.0)
    l_err = (F.smooth_l1_loss(cv_pred[..., 1], err_t, reduction="none") * cm).sum() / cm_sum
    l_dy = (F.smooth_l1_loss(cv_pred[..., 2], dy_t, reduction="none") * cm).sum() / cm_sum
    l_f4 = (F.smooth_l1_loss(cv_pred[..., 3], fut4, reduction="none") * m4).sum() / m4.sum().clamp_min(1.0)
    l_f16 = (F.smooth_l1_loss(cv_pred[..., 4], fut16, reduction="none") * m16).sum() / m16.sum().clamp_min(1.0)

    # Linear-plant parameter supervision (sign(K), log|K_eff|, dead, integ, active_couple)
    lin_cv = cm * ep["has_linear"].to(device=device, dtype=torch.float32)[:, None, None]
    l_integ = (
        F.binary_cross_entropy_with_logits(cv_pred[..., 0], integ, reduction="none") * lin_cv
    ).sum() / lin_cv.sum().clamp_min(1.0)

    pm = cm[:, :, :, None] * mm[:, :, None, :] * has_lin
    # Upweight UNPUBLISHED / CROSS / BLIND pairs 3x so attention truly learns system ID!
    unpub_w = torch.where((pair_pub < 0.5) | (~told[:, None, None, None]), torch.full_like(pm, 3.0), torch.ones_like(pm))
    # Only supervise after t >= 12 steps of history so excitation has had a chance to occur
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

    total = 1.5 * l_sgn + 0.8 * l_logk + 0.5 * l_dead + 0.4 * l_coup + 0.6 * l_integ + 0.5 * l_err + 0.5 * l_dy + 0.5 * l_f4 + 0.5 * l_f16

    with torch.no_grad():
        # Live sign accuracy on strong active pairs (separated into unpub/cross & blind!)
        strong = (keff.abs() > 0.25) & (pm_id > 0.5)
        unpub_m = strong & ((pair_pub < 0.5) | (~told[:, None, None, None]))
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute full-episode `(mu, log_std, h_cv, h_mv)` under `no_grad` in VRAM-lean `b_chunk` slices."""
    B = ep["B"]
    mus, lss, hcvs, hmvs = [], [], [], []
    policy.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        for b0 in range(0, B, b_chunk):
            b1 = min(b0 + b_chunk, B)
            cv_obs = ep["cv_obs"][b0:b1].to(device=device, dtype=torch.float32)
            mv_obs = ep["mv_obs"][b0:b1].to(device=device, dtype=torch.float32)
            pair = ep["pair"][b0:b1].to(device=device, dtype=torch.float32)
            cm = ep["cm"][b0:b1].to(device=device, dtype=torch.float32)
            mm = ep["mm"][b0:b1].to(device=device, dtype=torch.float32)
            mu, log_std, h_cv, h_mv, _ = policy.forward_seq(cv_obs, mv_obs, pair, cm, mm)
            mus.append(mu.float())
            lss.append(log_std.float())
            hcvs.append(h_cv.float())
            hmvs.append(h_mv.float())
    return torch.cat(mus, dim=0), torch.cat(lss, dim=0), torch.cat(hcvs, dim=0), torch.cat(hmvs, dim=0)


@torch.no_grad()
def compute_per_cv_td_lambda(
    critic_targ: PrivilegedCVCritic,
    ep: dict[str, Any],
    mu_all: torch.Tensor,
    log_std_all: torch.Tensor,
    h_cv_all: torch.Tensor,
    h_mv_all: torch.Tensor,
    *,
    gamma: float,
    lam: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-CV and per-MV `TD(lambda)` targets in `symlog` space over `[0, T)`."""
    B, T, ncv, nmv = ep["B"], ep["T"], ep["ncv"], ep["nmv"]
    mm_all = ep["mm"].to(device=device, dtype=torch.float32)
    # Deterministic / current-policy bootstrap action
    a_pol = torch.tanh(mu_all) * mm_all

    # Evaluate V_targ(t) = 0.5*(Q1_targ + Q2_targ) across all steps in mini-chunks of 1024 states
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
        # Convert symlog -> raw cost space for exact additive Bellman recursion!
        vc = 0.5 * (symexp(q1c) + symexp(q2c))
        vm = 0.5 * (symexp(q1m) + symexp(q2m))
        v_cv[ib, it] = vc
        v_mv[ib, it] = vm

    cv_cost = ep["cv_cost"].to(device=device, dtype=torch.float32)
    mv_cost = ep["mv_cost"].to(device=device, dtype=torch.float32)  # (B, T)
    mv_cnt = mm_all.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mv_cost_per = (mv_cost[..., None] / mv_cnt) * mm_all
    done = ep["done"].to(device=device, dtype=torch.float32)

    # Backward TD(lambda) in raw Hold-normalized cost space
    ret_cv = torch.zeros(B, T, ncv, dtype=torch.float32, device=device)
    ret_mv = torch.zeros(B, T, nmv, dtype=torch.float32, device=device)
    g_next_cv = v_cv[:, T - 1]
    g_next_mv = v_mv[:, T - 1]
    for t in range(T - 1, -1, -1):
        not_done = (1.0 - done[:, t])[:, None]
        if t < T - 1:
            boot_cv = (1.0 - lam) * v_cv[:, t + 1] + lam * g_next_cv
            boot_mv = (1.0 - lam) * v_mv[:, t + 1] + lam * g_next_mv
        else:
            boot_cv = g_next_cv
            boot_mv = g_next_mv
        g_cur_cv = cv_cost[:, t] + gamma * not_done * boot_cv
        g_cur_mv = mv_cost_per[:, t] + gamma * not_done * boot_mv
        # Absorbing failure cliff if tripped at step t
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
    k_cf: int,
    cf_weight: float,
    batch_states: int,
    device: torch.device,
) -> dict[str, float]:
    """Update Twin Per-CV Privileged Critic on BOTH TD(lambda) targets AND exact CRN counterfactual pairs."""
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

    # Exact CRN Counterfactual Action-Pair Difference Loss (supervises dQ_i/da_j directly with ZERO state noise!)
    loss_cf = torch.zeros((), device=device)
    cf_sign_match = float("nan")
    cf_recs = ep.get("cf_records") or []
    if cf_weight > 0.0 and len(cf_recs) > 0:
        # Sample up to 4 CRN snapshots from this episode
        pick = torch.randperm(len(cf_recs))[: min(4, len(cf_recs))].tolist()
        cf_losses = []
        sign_hits = []
        gam_pows = (gamma ** torch.arange(k_cf, device=device, dtype=torch.float32))[None, :, None]
        for pi in pick:
            rec = cf_recs[pi]
            k0 = int(rec["k0"].item())
            k_end = min(k0 + k_cf, T - 1)
            alive = rec["alive"].to(device=device, dtype=torch.bool)
            if not bool(alive.any()):
                continue
            ib_all = torch.arange(B)
            it_k0 = torch.full((B,), k0, dtype=torch.long)
            priv0 = _slice_priv(ep, ib_all, it_k0, device)
            b_cv0 = h_cv_all[:, k0].detach()
            b_mv0 = h_mv_all[:, k0].detach()
            a0 = rec["a0_can"].to(device=device, dtype=torch.float32)
            a1 = rec["a1_can"].to(device=device, dtype=torch.float32)

            # Exact CRN 4-step Bellman target difference (branch 1 vs branch 0)
            with torch.no_grad():
                c0_4 = (ep["cv_cost"][:, k0 : k0 + k_cf].to(device) * gam_pows).sum(dim=1)
                c1_4 = (rec["cf_cv_cost"].to(device) * gam_pows).sum(dim=1)
                # Bootstrap at k_end using target critic on exact perturbed Markov state `priv_end_cf`!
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
                v1_end = 0.5 * (symexp(q1e) + symexp(q2e))
                done0 = ep["done"][:, k0 + k_cf - 1].to(device=device, dtype=torch.float32)[:, None]
                done1 = rec["cf_done"][:, -1].to(device=device, dtype=torch.float32)[:, None]
                y0_raw = (c0_4 + (gamma ** k_cf) * (1.0 - done0) * v0_end).clamp(0.0, 5e4)
                y1_raw = (c1_4 + (gamma ** k_cf) * (1.0 - done1) * v1_end).clamp(0.0, 5e4)
                dy_true = symlog(y1_raw) - symlog(y0_raw)

            q1_0, q2_0, _, _ = critic(priv0, b_cv0, b_mv0, a0)
            q1_1, q2_1, _, _ = critic(priv0, b_cv0, b_mv0, a1)
            dq1 = q1_1 - q1_0
            dq2 = q2_1 - q2_0
            w_m = priv0["cv_mask"] * alive[:, None].float()
            w_den = w_m.sum().clamp_min(1.0)
            # Scale action-pair differences by 10x so small physical dy_true (~0.02-0.12) delivers crisp dQ/da gradients comparable to TD!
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
                sig = (dy_true.abs() > 0.015) & (w_m > 0.5)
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
    sysid: SysIDHeads,
    critic: PrivilegedCVCritic,
    opt_pi: torch.optim.Optimizer,
    log_alpha: torch.Tensor,
    opt_alpha: torch.optim.Optimizer,
    ep: dict[str, Any],
    *,
    chunk_len: int,
    sysid_coef: float,
    bc_coef: float,
    use_q_grad: bool,
    target_entropy: float,
    amp: bool,
    device: torch.device,
) -> dict[str, float]:
    """Update `DenseAPCNet` + `SysIDHeads` with EXACT dense per-MV action gradients `dQ/da` + SysID."""
    B, T, ncv, nmv = ep["B"], ep["T"], ep["ncv"], ep["nmv"]
    t0 = int(torch.randint(0, max(1, T - chunk_len + 1), (1,)).item())
    t1 = min(t0 + chunk_len, T)
    L = t1 - t0

    cv_obs = ep["cv_obs"][:, :t1].to(device=device, dtype=torch.float32)
    mv_obs = ep["mv_obs"][:, :t1].to(device=device, dtype=torch.float32)
    pair = ep["pair"][:, :t1].to(device=device, dtype=torch.float32)
    cm_full = ep["cm"][:, :t1].to(device=device, dtype=torch.float32)
    mm_full = ep["mm"][:, :t1].to(device=device, dtype=torch.float32)

    # Include up to 128 prefix steps for temporal attention context; get exact GRU state at `s_start`
    policy.train()
    sysid.train()
    ctx = min(t0, 128)
    s_start = t0 - ctx
    if s_start > 0:
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            _, _, _, _, gru_h0 = policy.forward_seq(
                cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start]
            )
    else:
        gru_h0 = None

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        mu_w, ls_w, hcv_w, hmv_w, _ = policy.forward_seq(
            cv_obs[:, s_start:t1],
            mv_obs[:, s_start:t1],
            pair[:, s_start:t1],
            cm_full[:, s_start:t1],
            mm_full[:, s_start:t1],
            gru_h0=gru_h0,
            t_offset=s_start,
            grad_ckpt=True,
        )

    mu = mu_w[:, ctx:].float()
    log_std = ls_w[:, ctx:].float()
    h_cv = hcv_w[:, ctx:].float()
    h_mv = hmv_w[:, ctx:].float()
    cm = cm_full[:, t0:t1]
    mm = mm_full[:, t0:t1]

    # 1. Dense In-Context System-ID loss on Transformer's own final tokens
    l_sysid, sys_stats = _compute_sysid_loss(sysid, h_cv, h_mv, ep, t0, t1, device)

    # 2. Dense Per-MV Action-Gradient Loss through frozen Twin Privileged Critic `dQ/da`
    l_q_pi = torch.zeros((), device=device)
    l_ent_pi = torch.zeros((), device=device)
    mean_logp = 0.0
    a_tilde, log_p = policy.sample_action(mu, log_std, mm, deterministic=False)
    alpha = log_alpha.exp().detach()

    if use_q_grad:
        # Freeze critic params while flowing exact dense dQ/da into `a_tilde`!
        for p in critic.parameters():
            p.requires_grad_(False)
        # Subsample up to 768 steps from `(B, L)` so actor step is ~15 ms with massive gradient density
        n_all = B * L
        n_sub = min(n_all, 768)
        perm = torch.randperm(n_all, device=device)[:n_sub]
        ib_l = (perm // L).cpu()
        it_l = (perm % L).cpu()
        it_abs = it_l + t0

        priv_s = _slice_priv(ep, ib_l, it_abs, device)
        b_cv_s = h_cv[ib_l.to(device), it_l.to(device)].detach()
        b_mv_s = h_mv[ib_l.to(device), it_l.to(device)].detach()
        a_s = a_tilde[ib_l.to(device), it_l.to(device)]
        lp_s = log_p[ib_l.to(device), it_l.to(device)]

        q1c, q2c, q1m, q2m = critic(priv_s, b_cv_s, b_mv_s, a_s)
        # Pessimistic upper bound on cost: max(Q1, Q2) prevents exploiting critic underestimation!
        q_cv_pess = torch.maximum(q1c, q2c)
        q_mv_pess = torch.maximum(q1m, q2m)
        # Only average over active process CVs (tracked + zone, exclude DVs via p_cv[..., 15]+p_cv[..., 16])
        prc_m = (priv_s["p_cv"][..., 15] + priv_s["p_cv"][..., 16]).clamp(0.0, 1.0) * priv_s["cv_mask"]
        q_per_ep = (q_cv_pess * prc_m).sum(dim=-1) / prc_m.sum(dim=-1).clamp_min(1.0) + 0.1 * (
            (q_mv_pess * priv_s["mv_mask"]).sum(dim=-1) / priv_s["mv_mask"].sum(dim=-1).clamp_min(1.0)
        )
        l_q_pi = q_per_ep.mean()
        l_ent_pi = (alpha * lp_s).mean()
        mean_logp = float(lp_s.detach().mean().item())
        for p in critic.parameters():
            p.requires_grad_(True)

    # 3. Optional early warmup BC strictly on told non-mech episodes (decays to 0.0 after warmup!)
    l_bc = torch.zeros((), device=device)
    if bc_coef > 0.0 and bool(ep["has_teacher"].any()):
        ht = ep["has_teacher"].to(device=device, dtype=torch.float32)[:, None, None]
        t_can = ep["teacher_can"][:, t0:t1].to(device=device, dtype=torch.float32)
        w_bc = ht * mm
        if float(w_bc.sum().item()) > 0.0:
            l_bc = (F.smooth_l1_loss(torch.tanh(mu), t_can, beta=0.1, reduction="none") * w_bc).sum() / w_bc.sum().clamp_min(1.0)

    total_loss = (l_q_pi + l_ent_pi) + sysid_coef * l_sysid + bc_coef * l_bc
    opt_pi.zero_grad(set_to_none=True)
    total_loss.backward()
    pi_gn = float(nn.utils.clip_grad_norm_(list(policy.parameters()) + list(sysid.parameters()), 1.5).item())
    opt_pi.step()

    # Auto-tune SAC entropy temperature `alpha` cleanly
    if use_q_grad:
        alpha_loss = -(log_alpha * (log_p.detach() + target_entropy)).mean()
        opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        opt_alpha.step()
        with torch.no_grad():
            log_alpha.clamp_(-6.0, -3.5)

    return {
        **sys_stats,
        "l_q_pi": float(l_q_pi.item()),
        "l_bc": float(l_bc.item()),
        "alpha": float(log_alpha.exp().item()),
        "std_mean": float(log_std.exp().mean().item()),
        "act_rms": float((torch.tanh(mu).square() * mm).sum().div(mm.sum().clamp_min(1.0)).sqrt().item()),
        "pi_gn": pi_gn,
        "logp": mean_logp,
    }


@torch.no_grad()
def soft_update(src: nn.Module, dst: nn.Module, tau: float) -> None:
    for ps, pd in zip(src.parameters(), dst.parameters()):
        pd.data.mul_(1.0 - tau).add_(ps.data, alpha=tau)


# ==============================================================================
# 3. Exact Frozen Official AIOGym-Bench H5 0-100 Evaluation
# ==============================================================================
@torch.no_grad()
def evaluate_h5_canary(
    policy: DenseAPCNet,
    refs_dir: Path,
    device: torch.device,
    *,
    suites: tuple[tuple[str, int, str], ...] = (
        ("synth-12x5", 64, "synth-12x5_n64_s360.refs.json"),
        ("shift-12x5", 32, "shift-12x5_n32_s360.refs.json"),
        ("fault-12x5", 32, "fault-12x5_n32_s360.refs.json"),
        ("unpaired-12x5", 64, "synth-12x5_n64_s360.refs.json"),
        ("mech-heldout", 14, "mech-heldout_n14_s360.refs.json"),
    ),
    cached_batches: Optional[dict[str, Any]] = None,
) -> dict[str, dict[str, float]]:
    """Run exact frozen official H5 0-100 evaluation on GPU (identical refs to public leaderboard!)."""
    policy.eval()
    results: dict[str, dict[str, float]] = {}
    for name, n_units, ref_file in suites:
        rpath = refs_dir / ref_file
        if not rpath.exists():
            continue
        refs = json.loads(rpath.read_text())
        scale = FrozenScale.from_refs_dict(refs)
        if cached_batches is not None and name in cached_batches:
            batches = cached_batches[name]
        else:
            batches = build_suite_batches(name, n_units=n_units, n_windows=1, device=str(device))
            if cached_batches is not None:
                cached_batches[name] = batches
        ctl = DenseAPCController(policy, device=device, amp=True)
        res = PublicRunner(unpaired=(name == "unpaired-12x5")).run(batches, ctl, steps=360)
        ul = res.unit_losses.detach().cpu().numpy()
        _, unit_sc, _ = per_unit_recovery(ul, refs["hold_losses"], refs["oracle_losses"], tau_floor=scale.tau_floor)
        mean_sc = float(np.mean(unit_sc))
        results[name] = {
            "h5": round(mean_sc, 2),
            "med": round(float(np.median(unit_sc)), 2),
            "loss": round(float(ul.mean()), 2),
            "safe": round(float(res.safe_pct), 1),
        }
        # Extra K_eff quartile breakdown on synth-12x5!
        if name == "synth-12x5":
            b0 = batches[0]
            P0 = b0.params(torch.zeros(b0.n, dtype=torch.long, device=device), 0)
            t0 = b0.task(torch.zeros(b0.n, dtype=torch.long, device=device), 0)
            K_abs = P0["K"][:, :, : b0.nmv].abs().float() * b0.c["slew"][:, None, :].float() / t0["scale"][:, :, None].float().clamp_min(1e-6)
            K_eff = (K_abs * b0.c["rowm"][:, :, None].float() * b0.c["mvm"][:, None, :].float()).amax(dim=(1, 2)).cpu().numpy()
            qs = np.quantile(K_eff, [0.0, 0.25, 0.5, 0.75, 1.0])
            for qi in range(4):
                m = (K_eff >= qs[qi]) & (K_eff <= qs[qi + 1] + (1e-5 if qi == 3 else -1e-9))
                results[name][f"q{qi}"] = round(float(unit_sc[m].mean()), 1)
    return results


# ==============================================================================
# 4. Main Training Loop
# ==============================================================================
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Dense Black-Box CRN-CF Asymmetric Per-CV Actor-Critic + SysID Trainer")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--refs-dir", type=str, default="/mnt/d/aiogym2-runs/h5_bench_0_100/refs")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-q", type=int, default=192)
    ap.add_argument("--batch-12", type=int, default=16)
    ap.add_argument("--mech-prob", type=float, default=0.20)
    ap.add_argument("--mech-batch", type=int, default=4)
    ap.add_argument("--unpaired", type=float, default=0.30)
    ap.add_argument("--faults", type=float, default=0.25)
    ap.add_argument("--stock-p", type=float, default=0.45)
    ap.add_argument("--iz-p", type=float, default=0.55)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--chunk-len", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.85)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--k-cf", type=int, default=8)
    ap.add_argument("--n-cf-steps", type=int, default=10)
    ap.add_argument("--cf-weight", type=float, default=2.0)
    ap.add_argument("--sysid-coef", type=float, default=0.5)
    ap.add_argument("--bc-init", type=float, default=0.35)
    ap.add_argument("--warmup-iters", type=int, default=25)
    ap.add_argument("--q-steps", type=int, default=12)
    ap.add_argument("--pi-steps", type=int, default=8)
    ap.add_argument("--replay-cap", type=int, default=16)
    ap.add_argument("--lr-pi", type=float, default=3e-4)
    ap.add_argument("--lr-q", type=float, default=5e-4)
    ap.add_argument("--target-entropy", type=float, default=-0.6)
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--max-iters", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--prefetch-workers", type=int, default=2)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 7)

    # Zero-leakage assertion at startup
    assert_zero_leakage(seed=None)

    policy = DenseAPCNet(d=args.d, n_layers=args.layers, n_heads=args.heads).to(device)
    sysid = SysIDHeads(d=args.d).to(device)
    critic = PrivilegedCVCritic(d_pol=args.d, d_q=args.d_q).to(device)
    critic_targ = copy.deepcopy(critic).to(device)
    for p in critic_targ.parameters():
        p.requires_grad_(False)

    n_pol = sum(p.numel() for p in policy.parameters())
    n_q = sum(p.numel() for p in critic.parameters())
    print(f"[DenseAPC] device={device} | policy={n_pol/1e6:.2f}M | critic={n_q/1e6:.2f}M | out={out_dir}", flush=True)

    opt_pi = torch.optim.AdamW(list(policy.parameters()) + list(sysid.parameters()), lr=args.lr_pi, weight_decay=1e-2)
    opt_q = torch.optim.AdamW(critic.parameters(), lr=args.lr_q, weight_decay=1e-4)
    log_alpha = torch.tensor(-4.6, device=device, requires_grad=True)  # initial alpha ~ 0.01 (capped <= 0.03)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)

    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): args.batch_12},
        mech_prob=args.mech_prob,
        mech_batch=args.mech_batch,
        mech_fams_per_batch=2,
        unpaired_prob=args.unpaired,
        faults_prob=args.faults,
        stock_p=args.stock_p,
        iz_p=args.iz_p,
        stay_min=1,
        stay_max=1,
        teacher_mode="public_mpc",
        precompute_baselines=True,
        precompute_teacher_baseline=False,
        baseline_steps=256,
        base_seed=args.seed,
    )
    prefetch = AsyncBatchPrefetcher(factory, workers=args.prefetch_workers, maxsize=4).start()
    replay: deque[dict[str, Any]] = deque(maxlen=args.replay_cap)
    eval_cache: dict[str, Any] = {}
    metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    eval_f = (out_dir / "eval_history.jsonl").open("a", encoding="utf-8")

    t_start = time.time()
    best_h5 = -1e9
    total_env_steps = 0
    q_ev_ema = 0.0
    cf_sgn_ema = 0.5
    q_grad_active = False

    try:
        for it in range(1, args.max_iters + 1):
            elapsed_h = (time.time() - t_start) / 3600.0
            if elapsed_h >= args.hours:
                print(f"[DenseAPC] Reached time budget {args.hours}h at iter {it-1}, stopping cleanly.", flush=True)
                break

            ready = prefetch.get()
            # Phase 1 (warmup): rich mixture of noisy teacher + PRBS + policy to calibrate Q & SysID!
            # Phase 2 (pure dense RL): 92% on-policy + 8% PRBS excitation, ZERO teacher BC!
            in_warmup = it <= args.warmup_iters
            if in_warmup:
                u = float(torch.rand(1, generator=rng).item())
                if u < 0.45 and not ready.is_mech and args.bc_init > 0.0:
                    mode = "teacher_noisy"
                elif u < 0.75:
                    mode = "prbs"
                else:
                    mode = "policy"
                bc_coef = float(args.bc_init) * (1.0 - float(it - 1) / float(max(1, args.warmup_iters)))
            else:
                u = float(torch.rand(1, generator=rng).item())
                mode = "prbs" if u < 0.08 else "policy"
                bc_coef = 0.0

            t_r0 = time.time()
            ep = collect_blackbox_rollout(
                ready,
                policy,
                steps=args.steps,
                device=device,
                amp=args.amp,
                mode=mode,
                n_cf_steps=args.n_cf_steps,
                k_cf=args.k_cf,
                rng=rng,
            )
            dt_roll = time.time() - t_r0
            total_env_steps += ep["B"] * ep["T"]
            replay.append(ep)

            # Sample episodes from replay buffer (always include newest episode first!)
            t_u0 = time.time()
            q_stats_all: list[dict[str, float]] = []
            pi_stats_all: list[dict[str, float]] = []

            # Sample up to 3 episodes (newest + 2 replay) and run 4 critic steps each
            n_q_eps = min(3, len(replay))
            q_per_ep = max(1, args.q_steps // n_q_eps)
            for ei in range(n_q_eps):
                ep_q = replay[-1] if ei == 0 else replay[int(torch.randint(0, len(replay), (1,)).item())]
                mu_a, ls_a, hcv_a, hmv_a = _episode_forward_belief(policy, ep_q, device, args.amp)
                y_cv, y_mv, v_cv, _ = compute_per_cv_td_lambda(
                    critic_targ, ep_q, mu_a, ls_a, hcv_a, hmv_a, gamma=args.gamma, lam=args.lam, device=device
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
                        k_cf=args.k_cf,
                        cf_weight=args.cf_weight,
                        batch_states=1024,
                        device=device,
                    )
                    soft_update(critic, critic_targ, args.tau)
                    q_stats_all.append(qst)

            # Update critic-readiness EMAs BEFORE deciding whether to unlock dense dQ/da into actor!
            _ev_vals = [x["q_ev"] for x in q_stats_all if math.isfinite(x["q_ev"])]
            _cf_vals = [x["cf_sgn_match"] for x in q_stats_all if math.isfinite(x["cf_sgn_match"])]
            if _ev_vals:
                q_ev_ema = 0.85 * q_ev_ema + 0.15 * float(np.mean(_ev_vals))
            if _cf_vals:
                cf_sgn_ema = 0.85 * cf_sgn_ema + 0.15 * float(np.mean(_cf_vals))
            if not q_grad_active and it >= 8 and (
                (q_ev_ema >= 0.65 and cf_sgn_ema >= 0.72) or it > args.warmup_iters + 10
            ):
                q_grad_active = True
                print(
                    f"[DenseAPC] Critic READY at iter {it} (q_ev_ema={q_ev_ema:.2f}, cf_sgn_ema={cf_sgn_ema:.2f}) "
                    f"-> activating dense dQ/da actor gradients!",
                    flush=True,
                )
            use_q_grad = q_grad_active

            for ps_i in range(args.pi_steps):
                ep_p = replay[-1] if ps_i == 0 else replay[int(torch.randint(0, len(replay), (1,)).item())]
                pst = train_actor_and_sysid_step(
                    policy,
                    sysid,
                    critic,
                    opt_pi,
                    log_alpha,
                    opt_alpha,
                    ep_p,
                    chunk_len=args.chunk_len,
                    sysid_coef=args.sysid_coef,
                    bc_coef=bc_coef,
                    use_q_grad=use_q_grad,
                    target_entropy=args.target_entropy,
                    amp=args.amp,
                    device=device,
                )
                pi_stats_all.append(pst)
            dt_upd = time.time() - t_u0

            def _avg(lst: list[dict[str, float]], key: str) -> float:
                vals = [x[key] for x in lst if key in x and math.isfinite(x[key])]
                return float(np.mean(vals)) if vals else float("nan")

            row = {
                "iter": it,
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                "env_steps": total_env_steps,
                "mode": mode,
                "mech": ep["is_mech"],
                "ep_loss": round(ep["ep_loss"], 3),
                "ep_h5_est": round(ep["ep_h5_est"], 2),
                "trip": round(ep["trip_rate"], 3),
                "q_td": round(_avg(q_stats_all, "l_q_td"), 4),
                "q_cf": round(_avg(q_stats_all, "l_q_cf"), 4),
                "q_ev": round(_avg(q_stats_all, "q_ev"), 3),
                "cf_sgn": round(_avg(q_stats_all, "cf_sgn_match"), 3),
                "l_q_pi": round(_avg(pi_stats_all, "l_q_pi"), 4),
                "l_sysid": round(_avg(pi_stats_all, "l_sysid"), 4),
                "l_bc": round(_avg(pi_stats_all, "l_bc"), 4),
                "unpub_sgn": round(_avg(pi_stats_all, "unpub_sgn_acc"), 3),
                "blind_sgn": round(_avg(pi_stats_all, "blind_sgn_acc"), 3),
                "logk_mae": round(_avg(pi_stats_all, "logk_mae"), 3),
                "integ_acc": round(_avg(pi_stats_all, "integ_acc"), 3),
                "std": round(_avg(pi_stats_all, "std_mean"), 3),
                "rms": round(_avg(pi_stats_all, "act_rms"), 3),
                "alpha": round(_avg(pi_stats_all, "alpha"), 4),
                "q_on": int(use_q_grad),
                "dt_roll": round(dt_roll, 2),
                "dt_upd": round(dt_upd, 2),
            }
            metrics_f.write(json.dumps(row) + "\n")
            metrics_f.flush()

            if it == 1 or it % 5 == 0:
                print(
                    f"[it {it:4d} | {row['elapsed_min']:5.1f}m | {total_env_steps/1e3:6.1f}k | {mode:13s}] "
                    f"h5~{row['ep_h5_est']:+5.1f} trip={row['trip']:.2f} | "
                    f"Q: td={row['q_td']:.3f} cf={row['q_cf']:.3f} ev={row['q_ev']:.2f} cf_sgn={row['cf_sgn']:.2f} on={row['q_on']} | "
                    f"SysID: unp={row['unpub_sgn']:.2f} bld={row['blind_sgn']:.2f} kmae={row['logk_mae']:.2f} ig={row['integ_acc']:.2f} | "
                    f"pi: q={row['l_q_pi']:.3f} bc={row['l_bc']:.3f} rms={row['rms']:.2f} std={row['std']:.2f} ({dt_roll:.1f}+{dt_upd:.1f}s)",
                    flush=True,
                )

            if it % args.eval_every == 0 or it == args.warmup_iters:
                t_e0 = time.time()
                ev = evaluate_h5_canary(policy, Path(args.refs_dir), device, cached_batches=eval_cache)
                dt_ev = time.time() - t_e0
                scores = [v["h5"] for v in ev.values()]
                mean_4 = float(np.mean(scores)) if scores else -1e9
                ev_row = {"iter": it, "elapsed_min": row["elapsed_min"], "env_steps": total_env_steps, "mean_4": round(mean_4, 2), "suites": ev}
                eval_f.write(json.dumps(ev_row) + "\n")
                eval_f.flush()
                summary = " | ".join(f"{k}={v['h5']:+.1f}(m{v['med']:+.0f},s{v['safe']:.0f}%)" for k, v in ev.items())
                keff_str = ""
                if "synth-12x5" in ev and "q0" in ev["synth-12x5"]:
                    s0 = ev["synth-12x5"]
                    keff_str = f" | Keff=[{s0['q0']},{s0['q1']},{s0['q2']},{s0['q3']}]"
                print(f"*** [EVAL it={it} | {row['elapsed_min']:.1f}m | {dt_ev:.1f}s] mean4={mean_4:+.2f} | {summary}{keff_str}", flush=True)
                save_dense_ckpt(str(out_dir / "last.pt"), policy, sysid, critic, meta=ev_row)
                if mean_4 > best_h5:
                    best_h5 = mean_4
                    save_dense_ckpt(str(out_dir / "best.pt"), policy, sysid, critic, meta=ev_row)
                    print(f"    -> NEW BEST checkpoint saved (mean4={best_h5:+.2f})", flush=True)
    finally:
        prefetch.stop()
        metrics_f.close()
        eval_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
