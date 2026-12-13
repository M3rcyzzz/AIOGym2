"""AIO M.2 (`OmniPlan`) Long-Horizon Tail-Masked Counterfactual RL + Deep-Supervised World-Model Trainer.

Run naming follows the project standard `AIO M.<ver>.<params>.<feature>`:
  - `AIO M.2.21M.OmniPlan` (`d=320, layers=8, heads=8, d_pair=32, plan_iters=3`)
  - `AIO M.2.30M.OmniPlan` (`d=384, layers=8, heads=8, d_pair=48, plan_iters=3`)
  - `AIO M.2.36M.OmniPlan` (`d=384, layers=10, heads=8, d_pair=48, plan_iters=3`)
  - `AIO M.2.50M.OmniPlan` (`d=448, layers=10, heads=8, d_pair=64, plan_iters=3`)
  - `AIO M.2.58M.OmniPlan` (`d=448, layers=12, heads=8, d_pair=64, plan_iters=3`)

Key algorithmic upgrades over `dense_v3_train.py`:
  1. Uses `OmniPathologyEnvFactory` (4x2/12x5/24x10/48x20 + 18 MIT `mech-dev` + 2x boosted
     `long_delay_rhp`, `strong_nonlinear`, `multi_fault_stress`, `boundary_park`, high-stock integrating).
  2. `AdaptiveCausalOracleM2` with immediate segment-change relinearization, pathology-aware damping,
     and full-batch `Hold` verification gating (zero poisoned `-100` teacher targets).
  3. Long-horizon (`H_fork = 256 / 192`) Cloned-Tree RL with **Tail Credit-Assignment Masking**
     (`t < H_f - 64` so every updated action sees its full dead-time arrival & RHP recovery!) and
     8 structured counterfactual branches (including RHP-gentle/MV-drop, Safe-Hold, and orthogonal
     active probing on `unpaired` blind units!).
  4. Rich 4-horizon step-response (`[S_4, S_16, S_48, S_128]`), `is_rhp`, `fut4..160`, `is_frozen`,
     and `is_stuck` supervision directly shaping `NeuralPipelineMemoryM2` and `LatentMPCPlannerM2`.
  5. Joint evaluation on frozen 720-step 8-track `AIOGym Bench` + 10-case Classical Integrating /
     Dead-Time / Non-Minimum-Phase Stress Suite.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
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
from aio.dense_train import (
    DEFAULT_CANARY_SUITES_720,
    FULL_8TRACK_SUITES_720,
    _cosine_lr,
    _maybe_sleep_quiet_hours,
    _maybe_trim_cuda_cache,
    soft_update,
)
from aio.dense_v3_train import (
    _cuda_sync_yield,
    _fast_hold_loss,
    _mv_mean_log_prob,
    _sample_replay_v3,
    _set_opt_lr,
    slice_sim_state,
)
from aio.dense_apc import extract_privileged_snapshot, symlog
from aio.dev_val import (
    DEV_VAL_PROTOCOL,
    DEV_VAL_SCORE_MAX,
    DEV_VAL_SPECS,
    DevValCache,
    build_ckpt_controller_factory,
    dev_eval_id,
    dev_val_scoring_spec,
    evaluate_dev_validation,
    policy_identity_from_module,
    rescore_checkpoint_paths,
)
from aio.m2_env import (
    AdaptiveCausalOracleM2,
    AsyncPathologyPrefetcher,
    OmniPathologyEnvFactory,
    evaluate_classical_pathologies_m2,
    extract_fault_targets_m2,
    parse_size_weights_m2,
)
from aio.m2_net import (
    AIOM2Controller,
    AIOM2Net,
    AuxWorldHeadsM2,
    CF_M2,
    CascadedEMACache,
    GaplessPairCache,
    MF_M2,
    PipeRingCache,
    PolicyStateM2,
    clone_expand_policy_state_m2,
    encode_public_obs_m2,
    save_aio_m2_ckpt,
    snapshot_policy_state_m2,
)
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    SurpriseCacheM3,
    clone_expand_policy_state_m3,
    save_aio_m3_ckpt,
    snapshot_policy_state_m3,
)
from aio.nodiff_env import AsyncBatchPrefetcher, ReadyBatch, assert_zero_leakage
from aio.train import MuonAdamW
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
from hflash.core.types import L_FAIL, ProcessBatch


def build_muon_adamw_m2(
    policy: AIOM2Net,
    aux: AuxWorldHeadsM2,
    *,
    lr: float,
    weight_decay: float = 1e-2,
    muon_mom: float = 0.95,
    muon_lr_mult: float = 3.5,
    routing_lr_mult: float = 6.0,
    opt_kind: str = "muon",
) -> torch.optim.Optimizer:
    use_muon = str(opt_kind).lower() == "muon"
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []
    adam_routing: list[nn.Parameter] = []

    routing_keys = (
        "lag_bias",
        "lag_pair_bias",
        "pair_bias",
        "z_edge_bias",
        "z_lag_bias",
        "log_n_scale",
        "decay_logits",
        "cv_gate",
        "att_c2m",
        "att_m2c",
        "pv_att_",
        "pair_axial",
        "z_mv_",
        "z_cv_",
        "mv_gram",
        "gram_",
        "z_gram_bias",
        "pair_mem_mid",
        "pipe_mem",
        "surprise_mod",
        "planner.att_",
        "planner.mu_init",
        "planner.delta_mu",
        "planner.scale_gate",
    )
    non_muon_prefixes = (
        "cv_enc",
        "mv_enc",
        "type_emb",
        "gru",
        "world_pred",
        "planner.mu_",
        "planner.delta_mu",
        "planner.plant_gate",
        "planner.scale_gate",
        "planner.log_std_head",
    )

    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in routing_keys):
            adam_routing.append(p)
        elif use_muon and p.ndim == 2 and not name.startswith(non_muon_prefixes) and min(p.shape) >= 16:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    for _, p in aux.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    groups = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "kind": "muon",
                "lr": lr * muon_lr_mult,
                "lr_mult": muon_lr_mult,
                "weight_decay": weight_decay,
                "momentum": muon_mom,
            }
        )
    if adam_decay:
        groups.append({"params": adam_decay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay})
    if adam_nodecay:
        groups.append({"params": adam_nodecay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0})
    if adam_routing:
        groups.append(
            {
                "params": adam_routing,
                "kind": "adamw",
                "lr": lr * routing_lr_mult,
                "lr_mult": routing_lr_mult,
                "weight_decay": 0.0,
            }
        )
    if not use_muon:
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    return MuonAdamW(groups, lr=lr)


def _is_m3(policy: nn.Module) -> bool:
    return isinstance(policy, AIOM3Net) or hasattr(policy, "surprise_mod")


def _snapshot_policy_state(policy: nn.Module, state: Any, *, dst_device: Optional[torch.device] = None) -> Any:
    if _is_m3(policy):
        return snapshot_policy_state_m3(state, dst_device=dst_device)
    return snapshot_policy_state_m2(state, dst_device=dst_device)


def _clone_expand_policy_state(
    policy: nn.Module,
    state: Any,
    idx_b: torch.Tensor,
    K: int,
    *,
    B_orig: int,
    N: int,
    dst_device: Optional[torch.device] = None,
) -> Any:
    if _is_m3(policy):
        return clone_expand_policy_state_m3(state, idx_b, K, B_orig=B_orig, N=N, dst_device=dst_device)
    return clone_expand_policy_state_m2(state, idx_b, K, B_orig=B_orig, N=N, dst_device=dst_device)


def _warmup_prefix_any(
    policy: nn.Module,
    cv_obs: torch.Tensor,
    mv_obs: torch.Tensor,
    pair: torch.Tensor,
    cm: torch.Tensor,
    mm: torch.Tensor,
) -> tuple[torch.Tensor, CascadedEMACache, GaplessPairCache, PipeRingCache, torch.Tensor, Optional[SurpriseCacheM3]]:
    res = policy.warmup_prefix_state(cv_obs, mv_obs, pair, cm, mm)
    if len(res) == 6:
        return res[0], res[1], res[2], res[3], res[4], res[5]
    return res[0], res[1], res[2], res[3], res[4], None


def _forward_seq_any(
    policy: nn.Module,
    cv_obs: torch.Tensor,
    mv_obs: torch.Tensor,
    pair: torch.Tensor,
    cm: torch.Tensor,
    mm: torch.Tensor,
    *,
    gru_h0: Optional[torch.Tensor] = None,
    ms_ema0: Optional[CascadedEMACache] = None,
    pair0_state0: Optional[GaplessPairCache] = None,
    pipe_state0: Optional[PipeRingCache] = None,
    gram_ema0: Optional[torch.Tensor] = None,
    surprise_state0: Optional[SurpriseCacheM3] = None,
    t_offset: int = 0,
    grad_ckpt: bool = False,
    sync_layers: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], Optional[torch.Tensor]]:
    kw: dict[str, Any] = dict(
        gru_h0=gru_h0,
        ms_ema0=ms_ema0,
        pair0_state0=pair0_state0,
        pipe_state0=pipe_state0,
        gram_ema0=gram_ema0,
        t_offset=t_offset,
        grad_ckpt=grad_ckpt,
        sync_layers=sync_layers,
    )
    if _is_m3(policy):
        kw["surprise_state0"] = surprise_state0
        out = policy.forward_seq(cv_obs, mv_obs, pair, cm, mm, **kw)
        return out[0], out[1], out[2], out[3], out[4], out[5], out[6]
    out = policy.forward_seq(cv_obs, mv_obs, pair, cm, mm, **kw)
    return out[0], out[1], out[2], out[3], out[4], out[5], None


def _make_controller(policy: nn.Module, *, device: torch.device, amp: bool = True) -> Any:
    if _is_m3(policy):
        return AIOM3Controller(policy, device=device, amp=amp)
    return AIOM2Controller(policy, device=device, amp=amp)


def _tier_lookup(ncv: int, tbl: dict[int, int], default: int) -> int:
    """Conservative nearest-upper-tier lookup so arbitrary continuous plant sizes (`8x4`, `16x7`, `32x14`, etc.)
    automatically receive VRAM-safe micro-batch, train-batch, and fork-batch settings."""
    if ncv in tbl:
        return max(1, int(tbl[ncv]))
    for tier in sorted(tbl.keys()):
        if ncv <= tier:
            return max(1, int(tbl[tier]))
    return max(1, int(tbl[max(tbl.keys())])) if tbl else max(1, int(default))


def _bucket_name_m2(ncv: int, is_mech: bool) -> str:
    if is_mech:
        return "mech"
    if ncv <= 8:
        return "small"
    if ncv <= 12:
        return "12x5"
    if ncv <= 24:
        return "mid"
    return "large"


# ==============================================================================
# 1. Base Rollout + Long-Horizon Tail-Masked Structured Counterfactual Tree RL
# ==============================================================================
@torch.no_grad()
def collect_base_and_tree_m2(
    ready: ReadyBatch,
    policy: AIOM2Net,
    *,
    steps: int = 360,
    device: torch.device,
    amp: bool = True,
    mode: str = "policy",  # "policy" | "oracle_noisy" | "prbs"
    blind_probe_steps: int = 40,
    blind_probe_std: float = 0.22,
    base_noise_scale: float = 0.25,
    pair_drop_prob: float = 0.25,
    replan_every: int = 2,
    relinearize_every: int = 16,
    calm_sync_every: int = 16,
    move_suppression: float = 0.90,
    damped_move_suppression: float = 2.80,
    carry_switch_steps: int = 0,
    do_tree: bool = True,
    n_forks: int = 3,
    fork_batch: int = 8,
    fork_k: int = 8,
    fork_horizon: int = 256,
    fork_horizon_48: int = 192,
    tail_mask_steps: int = 64,
    gamma: float = 0.992,
    cuda_sync_every: int = 16,
    wddm_yield_ms: float = 0.0,
    sim_device: str = "auto",
    turbo_oracle_skip_pol: bool = True,
    skip_easy_tree_thresh: float = 88.0,
    rng: Optional[torch.Generator] = None,
) -> dict[str, Any]:
    is_mech = bool(ready.is_mech)
    # GPU-native Triton single-launch DAG VM makes mechanistic ODE/DAE rollouts 100x+ faster directly on CUDA!
    sim_dev = torch.device("cpu") if (sim_device == "cpu") else device
    batch = ready.batch.to(sim_dev)
    step_gm = "adaptive_fast" if is_mech else "fixed"
    B, ncv, nmv = batch.n, batch.ncv, batch.nmv
    N_tok = ncv + nmv

    # Online-forgetting / regime-switch carryover: prefix `switch_k` steps run on rolled unit `batch_pre`
    # and switch live to `batch` at `k == switch_k` WITHOUT resetting neural memory!
    switch_k = int(carry_switch_steps) if (int(carry_switch_steps) > 0 and B >= 2 and not do_tree and steps > int(carry_switch_steps) + 64) else 0
    if switch_k > 0:
        roll_idx = (torch.arange(B, dtype=torch.long) + 1) % B
        batch_pre = batch.select_units(roll_idx.to(sim_dev))
    else:
        batch_pre = None

    unp_sim = ready.unpaired.to(device=sim_dev, dtype=torch.bool)
    told_sim = ~unp_sim
    keep_pair = told_sim.to(dtype=batch.dtype)
    told_dev = told_sim.to(device=device)
    is_mech_b = (batch.c["mech"] > 0) if "mech" in batch.c else torch.zeros(B, dtype=torch.bool, device=sim_dev)

    # Partial pairing-dropout augmentation on a fraction of told episodes (teaches live unpublished ID!)
    ep_pair_keep = torch.ones(B, ncv, nmv, device=sim_dev, dtype=batch.dtype)
    has_pair_drop = False
    if pair_drop_prob > 0.0 and bool(told_sim.any()):
        u_drop = torch.rand(B, generator=rng).to(sim_dev) < float(pair_drop_prob)
        drop_u = told_sim & u_drop
        if bool(drop_u.any()):
            rates = 0.30 + 0.40 * torch.rand(B, 1, 1, generator=rng).to(sim_dev)
            edge_keep = (torch.rand(B, ncv, nmv, generator=rng).to(sim_dev) >= rates).to(dtype=batch.dtype)
            ep_pair_keep = torch.where(drop_u[:, None, None], edge_keep, ep_pair_keep)
            has_pair_drop = True

    eval_steps_main = max(1, steps - switch_k)
    hold_scale = (
        ready.hold_loss.to(device=sim_dev, dtype=torch.float32).clamp(0.5, 200.0)
        if ready.hold_loss is not None
        else _fast_hold_loss(batch, steps=min(eval_steps_main, 256))
    )

    oracle = AdaptiveCausalOracleM2(
        horizon=80,
        replan_every=replan_every,
        relinearize_every=relinearize_every,
        calm_sync_every=calm_sync_every,
        move_suppression=move_suppression,
        damped_move_suppression=damped_move_suppression,
    )
    use_oracle = mode != "prbs"
    cur_batch = batch_pre if (batch_pre is not None) else batch
    oracle.reset(cur_batch)

    st = hflash.reset(cur_batch)
    prev_yt = st.yt.clone()
    prev_act_pub = torch.zeros(B, nmv, device=device, dtype=torch.float32)
    pol_state: Optional[PolicyStateM2] = None

    # Keep rollout buffers on GPU during GPU rollouts to eliminate 12,000+ per-step PCIe D2H sync stalls!
    # Peak GPU buffer size for B=64, T=360, 12x5 is ~140 MB; cap at ~450 MB for large 48x20 batches.
    est_edge_elems = B * steps * ncv * nmv
    buf_dev = device if (device.type == "cuda" and sim_dev.type == "cuda" and est_edge_elems <= 40_000_000) else torch.device("cpu")

    cv_obs_seq = torch.zeros(B, steps, ncv, CF_M2, dtype=torch.float16, device=buf_dev)
    mv_obs_seq = torch.zeros(B, steps, nmv, MF_M2, dtype=torch.float16, device=buf_dev)
    pair_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    cm_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    mm_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=buf_dev)
    oracle_can_seq = torch.zeros(B, steps, nmv, dtype=torch.float32, device=buf_dev)
    oracle_plan_seq = torch.zeros(B, steps, nmv, 5, dtype=torch.float16, device=buf_dev)
    a_exec_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=buf_dev)

    keff_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    sprof_seq = torch.zeros(B, steps, ncv, nmv, 4, dtype=torch.float16, device=buf_dev)
    is_rhp_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    is_frozen_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    is_stuck_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=buf_dev)
    integ_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    err_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    zon_viol_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    log_stiff_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    dy_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    yt_bandf_seq = torch.zeros(B, steps, ncv, dtype=torch.float32, device=buf_dev)
    dd_norm_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    inflight_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    dist_eff_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)

    raw_loss_sum = torch.zeros(B, dtype=torch.float32, device=sim_dev)
    step_losses_buf = torch.zeros(B, steps, dtype=torch.float32, device=buf_dev)
    dead = torch.zeros(B, dtype=torch.bool, device=sim_dev)

    eff_k = min(max(6, fork_k), 8) if is_mech else max(6, fork_k)
    eff_h = min(fork_horizon, 160) if is_mech else (int(fork_horizon_48) if ncv >= 48 else int(fork_horizon))
    eff_fb = min(B, fork_batch if sim_dev.type == "cuda" else max(2, fork_batch // 2)) if is_mech else min(B, fork_batch)

    # Zero-replay PolicyStateM2 crisis grid (at most 4 grid snapshots, offloaded cleanly to CPU if large/WDDM!)
    max_k0 = max(0, steps - eff_h)
    grid_stride = max(64, int(math.ceil(max(1, max_k0) / 3.0 / 32.0)) * 32) if max_k0 > 0 else 64
    fork_steps: set[int] = set()
    if do_tree and mode == "policy" and steps >= 64 and n_forks > 0:
        fork_steps = set(range(0, max_k0 + 1, grid_stride))
        fork_steps.add(0)
    snaps: list[dict[str, Any]] = []
    # Always offload full-batch PolicyStateM2 crisis snapshots to CPU: holding 3-4 copies of
    # B-sized multi-layer KV ring caches on GPU costs 5-12 GB VRAM on 24x10/48x20 rollouts while
    # only `fork_batch` (2-8) units are ever restored back to GPU during Tree-RL branching.
    snap_pol_dev = torch.device("cpu")

    nb = int((1, 4, 8, 16)[int(torch.randint(0, 4, (1,), generator=rng).item())])
    nb_orc = min(nb, 4)
    orc_jit_std = 0.045 / math.sqrt(max(1.0, float(nmv) / 5.0))
    probe_len = min(max(24, 4 * nmv), max(32, blind_probe_steps))
    eps_blk = torch.zeros(B, nmv, device=device)
    eps_orc = torch.zeros(B, nmv, device=device)
    skip_pol_in_oracle = bool(turbo_oracle_skip_pol) and (mode == "oracle_noisy")

    policy.eval()
    t_base0 = time.time()
    for k in range(steps):
        if switch_k > 0 and k == switch_k:
            # Seamless live plant switch WITHOUT resetting pol_state -> teaches online forgetting & rapid re-ID!
            cur_batch = batch
            st = hflash.reset(cur_batch)
            prev_yt = st.yt.clone()
            oracle.reset(cur_batch)
            dead.zero_()
            raw_loss_sum.zero_()

        k_env = (k - switch_k) if (switch_k > 0 and k >= switch_k) else k
        if k in fork_steps:
            snaps.append(
                {
                    "k0": int(k),
                    "st": st.clone(),
                    "pol_st": _snapshot_policy_state(policy, pol_state, dst_device=snap_pol_dev) if (k > 0 and pol_state is not None) else None,
                    "prev_act": prev_act_pub.cpu().clone(),
                    "dead_so_far": dead.clone(),
                }
            )

        obs_raw = hflash.observe(cur_batch, st, k_env, units="normalized", unpaired=False)
        if bool(unp_sim.any()) or has_pair_drop:
            obs = dict(obs_raw)
            obs["pairing"] = obs_raw["pairing"] * keep_pair[:, None, None] * ep_pair_keep
            obs["gain_sign"] = obs_raw["gain_sign"] * keep_pair[:, None]
        else:
            obs = obs_raw

        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs_m2(obs, prev_act_pub, device=device, dtype=torch.float32, units="normalized")
        priv = extract_privileged_snapshot(cur_batch, st, prev_yt, k_env, told_mask=told_dev, s_sign=s_sign, device=device)
        fr_cv, st_mv = extract_fault_targets_m2(cur_batch, st, k_env, device=device)

        if k % nb == 0:
            eps_blk = torch.randn(B, nmv, device=device)
        if k % nb_orc == 0:
            eps_orc = torch.randn(B, nmv, device=device)

        a_o_can: Optional[torch.Tensor] = None
        if use_oracle:
            a_o_can, a_o_plan = oracle.query(cur_batch, st, k_env, s_sign, mm)
            oracle_can_seq[:, k] = a_o_can.to(device=buf_dev)
            oracle_plan_seq[:, k] = a_o_plan.half().to(device=buf_dev)
            a_o_can = a_o_can.to(device=device)
        else:
            oracle.ensure_linearized(cur_batch, st, k_env)

        if mode == "prbs":
            if k % max(4, nb) == 0:
                eps_blk = (torch.randint(0, 2, (B, nmv), device=device).float() * 2.0 - 1.0) * (
                    0.15 + 0.40 * torch.rand(B, 1, device=device)
                )
            a_can = eps_blk.clamp(-1.0, 1.0) * mm
        elif skip_pol_in_oracle and a_o_can is not None:
            # Zero-policy Turbo Oracle rollout (~50x faster!): told units follow size-scaled crisp jittered Oracle;
            # unpaired units run clean orthogonal active probing (k_env < probe_len) then crisp Oracle tracking!
            a_jit = (a_o_can + orc_jit_std * eps_orc).clamp(-1.0, 1.0) * mm
            if bool((~told_dev).any()):
                if k_env < probe_len:
                    slot = (k_env // 4) % nmv
                    sgn_pr = 1.0 if ((k_env // 2) % 2 == 0) else -1.0
                    a_unp = torch.zeros_like(a_jit)
                    a_unp[:, slot] = 0.25 * sgn_pr
                    a_unp = (a_unp + 0.03 * eps_orc).clamp(-1.0, 1.0) * mm
                else:
                    a_unp = (0.85 * a_o_can + (1.6 * orc_jit_std) * eps_orc).clamp(-1.0, 1.0) * mm
                a_can = torch.where(told_dev[:, None], a_jit, a_unp)
            else:
                a_can = a_jit
        else:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu, log_std, _, _, _, pol_state = policy.forward_step(cv_f, mv_f, pair, cm, mm, pol_state)
            mu_f = mu.float()
            std_f = log_std.float().exp()
            blind_early = (~told_dev) & (k_env < blind_probe_steps)
            sigma = torch.where(blind_early[:, None], torch.full_like(std_f, float(blind_probe_std)), std_f * float(base_noise_scale))
            a_pol_can = torch.tanh((mu_f + sigma * eps_blk).clamp(-4.0, 4.0)) * mm
            if mode == "oracle_noisy" and a_o_can is not None:
                a_jit = (a_o_can + orc_jit_std * eps_orc).clamp(-1.0, 1.0) * mm
                a_can = torch.where(told_dev[:, None], a_jit, a_pol_can)
            else:
                a_can = a_pol_can

        a_pub_dev = a_can * s_sign
        prev_yt = st.yt.clone()
        st, out = hflash.step(cur_batch, st, a_pub_dev.to(device=sim_dev, dtype=cur_batch.dtype), k_env, guard_mode=step_gm)
        prev_act_pub = a_pub_dev

        dead = dead | out.fail | out.trip
        l_step = out.loss.float().nan_to_num(L_FAIL, L_FAIL, L_FAIL)
        l_eff = torch.where(dead, torch.full_like(l_step, L_FAIL), l_step)
        if k >= switch_k:
            raw_loss_sum += l_eff
        step_losses_buf[:, k] = l_eff.to(device=buf_dev)

        cv_obs_seq[:, k] = cv_f.half().to(device=buf_dev)
        mv_obs_seq[:, k] = mv_f.half().to(device=buf_dev)
        pair_seq[:, k] = pair.half().to(device=buf_dev)
        cm_seq[:, k] = cm.half().to(device=buf_dev)
        mm_seq[:, k] = mm.half().to(device=buf_dev)
        a_exec_seq[:, k] = a_can.half().to(device=buf_dev)

        sr_t = oracle.extract_step_response_targets(cur_batch, s_sign, mm, k_env)
        if sr_t is not None:
            g_loc, s_pr, rhp_m = sr_t
            keff_seq[:, k] = g_loc.half().to(device=buf_dev)
            sprof_seq[:, k] = s_pr.half().to(device=buf_dev)
            is_rhp_seq[:, k] = rhp_m.half().to(device=buf_dev)
        else:
            keff_seq[:, k] = priv["k_eff_raw"].half().to(device=buf_dev)
        is_frozen_seq[:, k] = fr_cv.half().to(device=buf_dev)
        is_stuck_seq[:, k] = st_mv.half().to(device=buf_dev)
        integ_seq[:, k] = priv["integ"].half().to(device=buf_dev)
        err_true_seq[:, k] = priv["err_true"].half().to(device=buf_dev)
        zon_viol_seq[:, k] = (priv["p_cv"][..., 2] + priv["p_cv"][..., 3]).half().to(device=buf_dev)
        log_stiff_seq[:, k] = priv["p_cv"][..., 13].half().to(device=buf_dev)
        dy_true_seq[:, k] = priv["dy_true"].half().to(device=buf_dev)
        yt_bandf_seq[:, k] = priv["yt_bandf"].to(device=buf_dev)
        dd_norm_seq[:, k] = priv["dd_norm"].half().to(device=buf_dev)
        inflight_seq[:, k] = priv["p_cv"][..., 10].half().to(device=buf_dev)
        dist_eff_seq[:, k] = priv["p_cv"][..., 12].half().to(device=buf_dev)

        if device.type == "cuda" and cuda_sync_every > 0 and ((k + 1) % cuda_sync_every == 0):
            _cuda_sync_yield(device, wddm_yield_ms)

    # Single bulk GPU -> CPU transfer at episode end (zero per-step sync overhead!)
    if buf_dev.type != "cpu":
        cv_obs_seq = cv_obs_seq.cpu()
        mv_obs_seq = mv_obs_seq.cpu()
        pair_seq = pair_seq.cpu()
        cm_seq = cm_seq.cpu()
        mm_seq = mm_seq.cpu()
        oracle_can_seq = oracle_can_seq.cpu()
        oracle_plan_seq = oracle_plan_seq.cpu()
        a_exec_seq = a_exec_seq.cpu()
        keff_seq = keff_seq.cpu()
        sprof_seq = sprof_seq.cpu()
        is_rhp_seq = is_rhp_seq.cpu()
        is_frozen_seq = is_frozen_seq.cpu()
        is_stuck_seq = is_stuck_seq.cpu()
        integ_seq = integ_seq.cpu()
        err_true_seq = err_true_seq.cpu()
        zon_viol_seq = zon_viol_seq.cpu()
        log_stiff_seq = log_stiff_seq.cpu()
        dy_true_seq = dy_true_seq.cpu()
        yt_bandf_seq = yt_bandf_seq.cpu()
        dd_norm_seq = dd_norm_seq.cpu()
        inflight_seq = inflight_seq.cpu()
        dist_eff_seq = dist_eff_seq.cpu()
        step_losses_cpu = step_losses_buf.cpu()
        del step_losses_buf
    else:
        step_losses_cpu = step_losses_buf

    dt_base = time.time() - t_base0
    del pol_state
    if device.type == "cuda":
        _cuda_sync_yield(device, wddm_yield_ms)
        if wddm_yield_ms <= 0.0:
            torch.cuda.empty_cache()

    mean_loss = raw_loss_sum / float(eval_steps_main)
    score_est = (100.0 * (hold_scale - mean_loss) / hold_scale.clamp_min(1.0)).clamp(-100.0, 110.0)
    oracle_gate = torch.ones(B, dtype=torch.float32)
    oracle_verified = torch.zeros(B, dtype=torch.bool)
    if mode == "oracle_noisy":
        # Full-batch poison shield: told units must beat 0.85 * Hold over the main window;
        # unpaired units are judged on POST-PROBE tracking loss (k >= switch_k + probe_len) so
        # intentional early active probing never falsely zeroes out their post-probe Oracle targets!
        hs_cpu = hold_scale.cpu()
        dead_cpu = dead.cpu()
        told_cpu = told_sim.cpu()
        post_start = min(steps - 1, switch_k + probe_len)
        post_loss_cpu = step_losses_cpu[:, post_start:].mean(dim=1)
        ok_told = (~dead_cpu) & (mean_loss.cpu() < 0.85 * hs_cpu)
        ok_unp = (~dead_cpu) & (post_loss_cpu < 0.95 * hs_cpu)
        ok_b = torch.where(told_cpu, ok_told, ok_unp)
        oracle_gate = torch.where(ok_b, oracle_gate, torch.zeros_like(oracle_gate))
        oracle_verified = ok_b

    # Selective Crisis-Only Tree Gate: skip tree forks when ALL units are already >=88 & safe & told!
    if snaps and skip_easy_tree_thresh > 0.0:
        need_rl = ((score_est < float(skip_easy_tree_thresh)) | dead | unp_sim)
        if not bool(need_rl.any()):
            snaps = []

    # Adaptive pre-crisis fork selection
    if len(snaps) > 1:
        snaps_by_k0 = {int(s["k0"]): s for s in snaps}
        avail_nz = sorted(k0 for k0 in snaps_by_k0.keys() if k0 > 0)
        max_grid = avail_nz[-1] if avail_nz else 0
        hs_cpu = hold_scale.cpu().clamp_min(0.5)
        sc_cpu = score_est.cpu()
        bucket_mass: dict[int, float] = {k0: 0.0 for k0 in avail_nz}
        bucket_units: dict[int, list[int]] = {k0: [] for k0 in avail_nz}
        for bi in range(B):
            ls_b = step_losses_cpu[bi]
            tr_idx = (ls_b >= 0.9 * L_FAIL).nonzero().flatten()
            if tr_idx.numel() > 0:
                t_c = int(tr_idx[0].item())
            else:
                r16 = F.avg_pool1d(ls_b[None, None, :], min(16, steps), stride=1)[0, 0]
                bad_idx = (r16 > 1.4 * float(hs_cpu[bi].item())).nonzero().flatten()
                t_c = int(bad_idx[0].item()) if bad_idx.numel() > 0 else int(r16.argmax().item())
            k_pre = min(max_grid, max(0, ((t_c - 24) // grid_stride) * grid_stride))
            if k_pre in bucket_mass:
                w_u = max(1.0, 80.0 - float(sc_cpu[bi].item())) + (60.0 if tr_idx.numel() > 0 else 0.0)
                bucket_mass[k_pre] += w_u
                bucket_units[k_pre].append(bi)
        picked_k0 = [0]
        for kk in sorted(avail_nz, key=lambda kk: (-bucket_mass[kk], kk)):
            if len(picked_k0) >= n_forks:
                break
            if bucket_mass[kk] > 0.0:
                picked_k0.append(kk)
        if len(picked_k0) < n_forks and avail_nz:
            for frac in (0.5, 0.75, 0.33, 0.67):
                if len(picked_k0) >= n_forks:
                    break
                cand_k = avail_nz[min(len(avail_nz) - 1, int(round(frac * (len(avail_nz) - 1))))]
                if cand_k not in picked_k0:
                    picked_k0.append(cand_k)
        snaps = [dict(snaps_by_k0[kk], crisis_units=set(bucket_units.get(kk, ()))) for kk in sorted(picked_k0)]

    # ------------------------------------------------------------------
    # Long-Horizon Structured Counterfactual Cloned-Tree RL Rollouts
    # ------------------------------------------------------------------
    t_tree0 = time.time()
    tree_records: list[dict[str, Any]] = []
    tree_env_steps = 0
    oracle_gap_vals: list[float] = []
    win_rate_vals: list[float] = []

    for snap in snaps:
        k0 = int(snap["k0"])
        H_f = min(eff_h, max(16, steps - k0))
        if H_f < 16:
            continue

        alive_k0 = (~snap["dead_so_far"]).cpu()
        if not bool(alive_k0.any()):
            continue
        crisis_u = snap.get("crisis_units") or set()
        crisis_bonus = torch.tensor([80.0 if ci in crisis_u else 0.0 for ci in range(B)], dtype=torch.float32)
        prio = -score_est.cpu() + 45.0 * unp_sim.cpu().float() + crisis_bonus
        prio = torch.where(alive_k0, prio, torch.full_like(prio, -1e9))
        n_pick = min(eff_fb, int(alive_k0.sum().item()))
        idx_b = torch.topk(prio, k=n_pick).indices.sort().values

        Bf = int(idx_b.numel())
        K = int(eff_k)
        K_pol = K - 1  # g=0..K-2 are policy/counterfactuals; g=K-1 is pure AdaptiveCausalOracleM2
        BK = Bf * K
        rep_idx = idx_b.repeat_interleave(K)

        sub_batch = batch.select_units(rep_idx)
        sub_st = slice_sim_state(snap["st"], rep_idx)
        sub_unp_sim = unp_sim[rep_idx.to(sim_dev)]
        sub_told_sim = ~sub_unp_sim
        sub_keep_pair = sub_told_sim.to(dtype=sub_batch.dtype)
        sub_ep_pair_keep = ep_pair_keep[rep_idx.to(sim_dev)]
        sub_told_dev = sub_told_sim.to(device=device)

        pol_mask_bk = (torch.arange(BK) % K) < K_pol
        pol_idx_bk = pol_mask_bk.nonzero().flatten()
        pol_idx_dev = pol_idx_bk.to(device=device)

        # Zero-replay exact PolicyStateM2 expansion from direct snapshot (eliminates 256..448 serial replay steps!)
        if k0 > 0:
            if snap.get("pol_st") is not None:
                sub_pol_st = _clone_expand_policy_state(
                    policy, snap["pol_st"], idx_b, K_pol, B_orig=B, N=N_tok, dst_device=device
                )
            else:
                st_rec: Any = None
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    for kr in range(k0):
                        _, _, _, _, _, st_rec = policy.forward_step(
                            cv_obs_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            mv_obs_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            pair_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            cm_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            mm_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            st_rec,
                        )
                sub_pol_st = _clone_expand_policy_state(policy, st_rec, torch.arange(Bf, dtype=torch.long), K_pol, B_orig=Bf, N=N_tok, dst_device=device)
                del st_rec
        else:
            sub_pol_st = None
        snap["pol_st"] = None
        prev_act_pol = snap["prev_act"][idx_b].to(device=device).repeat_interleave(K_pol, dim=0).clone()

        # Oracle runs ONLY on hybrid branch (K-2) and pure Oracle branch (K-1) -> 2*Bf units
        orc_mask_bk = (torch.arange(BK) % K) >= (K - 2)
        orc_idx_sim = orc_mask_bk.nonzero().flatten().to(sim_dev)
        orc_batch = sub_batch.select_units(orc_idx_sim)
        orc_ctl = AdaptiveCausalOracleM2(
            horizon=80,
            replan_every=replan_every,
            relinearize_every=relinearize_every,
            calm_sync_every=calm_sync_every,
            move_suppression=move_suppression,
            damped_move_suppression=damped_move_suppression,
        )
        orc_ctl.reset(orc_batch)

        # Structured branch roles (for K=8, K_pol=7):
        #   g=0: det | g=1,2,3: corr Gaussian (blk=1,8,32) | g=4: Gentle-0.4x / MV-Drop
        #   g=5: Safe-Hold | g=6: Hybrid-Oracle (told) OR Ortho-Active-Probe (unpaired, k0=0)
        has_struct = K_pol >= 7
        gentle_g = K_pol - 3 if has_struct else -1
        hold_g = K_pol - 2 if K_pol >= 5 else -1
        hyb_g = K_pol - 1
        n_ppo_br = gentle_g if has_struct else (hold_g if hold_g >= 2 else max(2, K_pol - 1))

        blk_choices = (1, 8, 32, 4, 16)
        br_ids_pol = torch.arange(K_pol, device=device).repeat(Bf)
        br_blk = torch.tensor(
            [1 if g == 0 else blk_choices[(g - 1) % len(blk_choices)] for g in range(K_pol)],
            device=device,
            dtype=torch.long,
        ).repeat(Bf)
        eps_br = torch.randn(Bf * K_pol, nmv, device=device)

        # For g=4 (gentle/drop): half units get 0.40x RHP-gentle damping, half get 1-MV zero-drop reroute
        unit_ids_pol = torch.arange(Bf, device=device).repeat_interleave(K_pol)
        use_mv_drop = (unit_ids_pol % 2 == 1) & (nmv >= 2)
        drop_mv_j = torch.randint(0, nmv, (Bf,), generator=rng).to(device).repeat_interleave(K_pol)

        br_buf_dev = device if (device.type == "cuda" and sim_dev.type == "cuda" and (Bf * K_pol * H_f * ncv * nmv) <= 25_000_000) else torch.device("cpu")
        br_cv = torch.zeros(Bf * K_pol, H_f, ncv, CF_M2, dtype=torch.float16, device=br_buf_dev)
        br_mv = torch.zeros(Bf * K_pol, H_f, nmv, MF_M2, dtype=torch.float16, device=br_buf_dev)
        br_pair = torch.zeros(Bf * K_pol, H_f, ncv, nmv, dtype=torch.float16, device=br_buf_dev)
        br_cm = torch.zeros(Bf * K_pol, H_f, ncv, dtype=torch.float16, device=br_buf_dev)
        br_mm = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float16, device=br_buf_dev)
        br_araw = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32, device=br_buf_dev)
        br_aexec = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32, device=br_buf_dev)
        br_oldlp = torch.zeros(Bf * K_pol, H_f, dtype=torch.float32, device=br_buf_dev)
        br_losses = torch.zeros(BK, H_f, dtype=torch.float32, device=sim_dev)
        br_dead = torch.zeros(BK, dtype=torch.bool, device=sim_dev)

        for t in range(H_f):
            kt = k0 + t
            obs_all_raw = hflash.observe(sub_batch, sub_st, kt, units="normalized", unpaired=False)
            if bool(sub_unp_sim.any()) or has_pair_drop:
                obs_all = dict(obs_all_raw)
                obs_all["pairing"] = obs_all_raw["pairing"] * sub_keep_pair[:, None, None] * sub_ep_pair_keep
                obs_all["gain_sign"] = obs_all_raw["gain_sign"] * sub_keep_pair[:, None]
            else:
                obs_all = obs_all_raw

            obs_pol = {
                kk: (vv[pol_idx_bk.to(vv.device)] if isinstance(vv, torch.Tensor) and vv.ndim > 0 and vv.shape[0] == BK else vv)
                for kk, vv in obs_all.items()
            }
            cv_p, mv_p, pair_p, cm_p, mm_p, s_sgn_p = encode_public_obs_m2(obs_pol, prev_act_pol, device=device, dtype=torch.float32, units="normalized")

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu_p, lstd_p, _, _, _, sub_pol_st = policy.forward_step(cv_p, mv_p, pair_p, cm_p, mm_p, sub_pol_st)
            mu_pf = mu_p.float()
            lstd_pf = lstd_p.float()
            std_pf = lstd_pf.exp()

            refresh = (t % br_blk) == 0
            if bool(refresh.any()):
                eps_br = torch.where(refresh[:, None], torch.randn(Bf * K_pol, nmv, device=device), eps_br)

            is_det = br_ids_pol == 0
            is_gen = (br_ids_pol == gentle_g) if gentle_g >= 0 else torch.zeros_like(is_det)
            is_hld = (br_ids_pol == hold_g) if hold_g >= 0 else torch.zeros_like(is_det)
            is_hyb = br_ids_pol == hyb_g

            blind_probe_m = (~sub_told_dev[pol_idx_dev]) & (kt < blind_probe_steps)
            std_base = torch.where(blind_probe_m[:, None], (std_pf * 1.8).clamp(0.14, 0.45), std_pf)
            std_eff = torch.where((is_det | is_gen | is_hld | is_hyb)[:, None], torch.zeros_like(std_pf), std_base)
            a_raw_p = (mu_pf + std_eff * eps_br).clamp(-4.0, 4.0)
            a_can_p = torch.tanh(a_raw_p) * mm_p

            # Branch g=4: Gentle-0.4x (RHP/delay anti-ringing) OR 1-MV zero-drop (stuck-valve reroute)
            if gentle_g >= 0 and bool(is_gen.any()):
                a_det_now = torch.tanh(mu_pf) * mm_p
                a_g_damp = (0.40 * a_det_now).clamp(-0.995, 0.995)
                mv_ar = torch.arange(nmv, device=device)[None, :]
                a_g_drop = torch.where(mv_ar == drop_mv_j[:, None], torch.zeros_like(a_det_now), a_det_now)
                a_gen_can = torch.where(use_mv_drop[:, None], a_g_drop, a_g_damp) * mm_p
                a_can_p = torch.where(is_gen[:, None], a_gen_can, a_can_p)
                a_raw_p = torch.where(is_gen[:, None], torch.atanh(a_gen_can.clamp(-0.995, 0.995)), a_raw_p)

            # Branch g=5: Realizable Safe-Hold (4-step 0.20x causal probe on k0=0, then clean 0.0)
            if hold_g >= 0 and bool(is_hld.any()):
                if (k0 == 0) and (t < 4):
                    a_hold_can = (0.20 * torch.tanh(mu_pf)).clamp(-0.995, 0.995) * mm_p
                else:
                    a_hold_can = torch.zeros_like(a_can_p)
                a_can_p = torch.where(is_hld[:, None], a_hold_can, a_can_p)
                a_raw_p = torch.where(is_hld[:, None], torch.atanh(a_hold_can.clamp(-0.995, 0.995)), a_raw_p)

            # Query AdaptiveCausalOracleM2 on hybrid (g=6) + pure Oracle (g=7)
            st_orc = slice_sim_state(sub_st, orc_idx_sim)
            gs_orc = obs_all_raw["gain_sign"][orc_idx_sim].to(device=sim_dev, dtype=torch.float32)
            s_orc_raw = torch.where(gs_orc < -0.5, -torch.ones_like(gs_orc), torch.ones_like(gs_orc))
            mm_orc = obs_all_raw["mv_mask"][orc_idx_sim].to(device=sim_dev, dtype=torch.float32)
            a_orc_can, _ = orc_ctl.query(orc_batch, st_orc, kt, s_orc_raw, mm_orc)
            a_orc_pub = (a_orc_can * s_orc_raw).to(device=device, dtype=torch.float32)

            # Branch g=6: Hybrid Oracle blend on told units (t < 32), OR Structured Orthogonal Active Probe
            # on unpaired blind units (k0 == 0, t < min(24, 4*nmv)) -> teaches active dual control to pure NN!
            hyb_pos = is_hyb.nonzero().flatten()
            told_h = sub_told_dev[pol_idx_dev[hyb_pos]][:, None]
            if t < 32:
                a_hyb_orc_can = a_orc_pub[0::2] * s_sgn_p[hyb_pos] * mm_p[hyb_pos]
                a_blend = (0.5 * torch.tanh(mu_pf[hyb_pos]) + 0.5 * a_hyb_orc_can).clamp(-0.995, 0.995) * mm_p[hyb_pos]
                a_can_p = a_can_p.clone()
                a_raw_p = a_raw_p.clone()
                a_can_p[hyb_pos] = torch.where(told_h, a_blend, a_can_p[hyb_pos])
                a_raw_p[hyb_pos] = torch.where(told_h, torch.atanh(a_blend.clamp(-0.995, 0.995)), a_raw_p[hyb_pos])
            if k0 == 0 and t < min(24, 4 * nmv):
                slot = (t // 4) % nmv
                sgn_pr = 1.0 if ((t // 2) % 2 == 0) else -1.0
                a_pr = torch.zeros_like(a_can_p[hyb_pos])
                a_pr[:, slot] = 0.25 * sgn_pr
                a_pr = a_pr * mm_p[hyb_pos]
                a_can_p = a_can_p.clone()
                a_raw_p = a_raw_p.clone()
                a_can_p[hyb_pos] = torch.where(~told_h, a_pr, a_can_p[hyb_pos])
                a_raw_p[hyb_pos] = torch.where(~told_h, torch.atanh(a_pr.clamp(-0.995, 0.995)), a_raw_p[hyb_pos])

            old_lp_p, _ = _mv_mean_log_prob(a_raw_p, mu_pf, lstd_pf, mm_p)
            a_pub_pol = a_can_p * s_sgn_p
            a_pub_full = torch.zeros(BK, nmv, device=device, dtype=torch.float32)
            a_pub_full[pol_idx_dev] = a_pub_pol
            a_pub_full[orc_idx_sim.to(device)[1::2]] = a_orc_pub[1::2]

            sub_st, sub_out = hflash.step(
                sub_batch, sub_st, a_pub_full.to(device=sim_dev, dtype=sub_batch.dtype), kt, guard_mode=step_gm
            )
            prev_act_pol = a_pub_pol

            br_dead = br_dead | sub_out.fail | sub_out.trip
            ls = sub_out.loss.float().nan_to_num(L_FAIL, L_FAIL, L_FAIL)
            br_losses[:, t] = torch.where(br_dead, torch.full_like(ls, L_FAIL), ls)

            br_cv[:, t] = cv_p.half().to(device=br_buf_dev)
            br_mv[:, t] = mv_p.half().to(device=br_buf_dev)
            br_pair[:, t] = pair_p.half().to(device=br_buf_dev)
            br_cm[:, t] = cm_p.half().to(device=br_buf_dev)
            br_mm[:, t] = mm_p.half().to(device=br_buf_dev)
            br_araw[:, t] = a_raw_p.to(device=br_buf_dev)
            br_aexec[:, t] = a_can_p.to(device=br_buf_dev)
            br_oldlp[:, t] = old_lp_p.to(device=br_buf_dev)

            if device.type == "cuda" and cuda_sync_every > 0 and ((t + 1) % cuda_sync_every == 0):
                _cuda_sync_yield(device, wddm_yield_ms)

        if br_buf_dev.type != "cpu":
            br_cv = br_cv.cpu()
            br_mv = br_mv.cpu()
            br_pair = br_pair.cpu()
            br_cm = br_cm.cpu()
            br_mm = br_mm.cpu()
            br_araw = br_araw.cpu()
            br_aexec = br_aexec.cpu()
            br_oldlp = br_oldlp.cpu()

        tree_env_steps += BK * H_f

        L_bk = br_losses.reshape(Bf, K, H_f).cpu()
        G = torch.zeros_like(L_bk)
        g_acc = torch.zeros(Bf, K, dtype=torch.float32)
        for t in range(H_f - 1, -1, -1):
            g_acc = L_bk[:, :, t] + float(gamma) * g_acc
            G[:, :, t] = g_acc

        J_mean = L_bk.mean(dim=-1)
        J_det = J_mean[:, 0]
        J_orc = J_mean[:, K - 1]
        dead_bk = br_dead.reshape(Bf, K).float().cpu()
        trip_det = dead_bk[:, 0]
        trip_orc = dead_bk[:, K - 1]
        hs_f = hold_scale[idx_b.to(sim_dev)].cpu().clamp_min(0.5)

        orc_ok = (J_orc < 0.80 * hs_f) & (trip_orc < 0.5)
        J_ref = torch.where(orc_ok, torch.minimum(J_orc, hs_f), hs_f)
        bench_denom = (hs_f - J_ref).clamp_min(0.5)
        bench_drop = F.relu(J_det - J_ref) / bench_denom
        lose_hold = (J_det > hs_f).float()
        # Tail-risk asymmetric recovery weighting (emphasizes rescuing <0 / tripped units!)
        gap_w = (1.0 + 1.8 * bench_drop + 2.0 * lose_hold + 2.5 * trip_det).clamp(1.0, 6.0)
        oracle_gap_vals.append(float((J_det - J_orc).mean().item()))

        for li, orig_b in enumerate(idx_b.tolist()):
            if not bool(orc_ok[li].item()):
                oracle_gate[orig_b] = 0.0
                oracle_verified[orig_b] = False
            else:
                oracle_verified[orig_b] = True
                if trip_det[li] < 0.5 and float(J_det[li]) <= 1.02 * float(J_orc[li]) + 0.05:
                    oracle_gate[orig_b] = min(float(oracle_gate[orig_b]), 0.05)

        # Tail Credit-Assignment Mask: zero PPO advantages on final `t_tail` steps whose dead-time/RHP
        # arrival lies outside H_f! (eliminates dead-time & RHP truncation bias!)
        eff_tail = min(int(tail_mask_steps), H_f // 3) if H_f >= 96 else 0
        credit_len = H_f - eff_tail
        t_credit_w = torch.ones(H_f, dtype=torch.float32)
        if eff_tail > 0:
            t_credit_w[credit_len:] = 0.20

        adv_full = torch.zeros(Bf, K_pol, H_f, dtype=torch.float32)
        if n_ppo_br >= 3:
            G_st = G[:, 1:n_ppo_br, :]
            g_mu = G_st.mean(dim=1, keepdim=True)
            g_sd = G_st.std(dim=1, keepdim=True).clamp_min(1e-2)
            adv_full[:, 1:n_ppo_br, :] = (-(G_st - g_mu) / g_sd).clamp(-3.0, 3.0)
        else:
            G_ppo = G[:, :n_ppo_br, :]
            g_mu = G_ppo.mean(dim=1, keepdim=True)
            g_sd = G_ppo.std(dim=1, keepdim=True).clamp_min(1e-2)
            adv_full[:, 1:n_ppo_br, :] = (-(G_ppo - g_mu) / g_sd).clamp(-3.0, 3.0)[:, 1:n_ppo_br, :]
        if eff_tail > 0:
            adv_full[:, :, credit_len:] = 0.0

        # Best-of-K realizable branch selection with strict safety/anti-overdamping gates
        J_pol = J_mean[:, :K_pol].clone()
        told_bf = told_sim[idx_b.to(sim_dev)].cpu()
        # Allow g=6 on told units iff orc_ok; on unpaired units ALWAYS allow g=6 (100% realizable ortho probe!)
        hyb_allowed = torch.where(told_bf, orc_ok, torch.ones_like(orc_ok))
        J_pol[:, hyb_g] = torch.where(hyb_allowed, J_pol[:, hyb_g], torch.full_like(J_pol[:, hyb_g], 1e9))
        if gentle_g >= 0:
            fragile_g = (trip_det > 0.5) | (J_det > 0.70 * hs_f)
            J_pol[:, gentle_g] = torch.where(fragile_g, J_pol[:, gentle_g], torch.full_like(J_pol[:, gentle_g], 1e9))
        if hold_g >= 0:
            severe_det = (trip_det > 0.5) | (J_det > 1.25 * hs_f)
            hold_helps = severe_det & (J_pol[:, hold_g] < 0.75 * J_det)
            J_pol[:, hold_g] = torch.where(hold_helps, J_pol[:, hold_g], torch.full_like(J_pol[:, hold_g], 1e9))

        best_g = J_pol.argmin(dim=1)
        ar_bf = torch.arange(Bf)
        J_best = J_pol[ar_bf, best_g]
        trip_best = dead_bk[ar_bf, best_g]
        won = (best_g > 0) & (J_best < J_det - 1e-3)
        saved_trip = won & (trip_det > 0.5) & (trip_best < 0.5)
        rescued_hold = won & (hold_g >= 0) & (best_g == hold_g) & (saved_trip | (J_det > 1.25 * hs_f))
        if bool(rescued_hold.any()):
            adv_full[rescued_hold] = 0.0
        awr_raw = ((J_det - J_best) / (J_det - J_ref).abs().clamp_min(0.5)).clamp(0.20, 2.2) * won.float()
        awr_w = torch.where(saved_trip | rescued_hold, torch.full_like(awr_raw, 2.2), awr_raw)
        win_rate_vals.append(float(won.float().mean().item()))

        tree_records.append(
            {
                "k0": k0,
                "H": H_f,
                "credit_len": credit_len,
                "t_credit_w": t_credit_w,
                "Bf": Bf,
                "K_pol": K_pol,
                "n_ppo_br": n_ppo_br,
                "idx_b": idx_b,
                "cv_obs": br_cv.reshape(Bf, K_pol, H_f, ncv, CF_M2),
                "mv_obs": br_mv.reshape(Bf, K_pol, H_f, nmv, MF_M2),
                "pair": br_pair.reshape(Bf, K_pol, H_f, ncv, nmv),
                "cm": br_cm.reshape(Bf, K_pol, H_f, ncv),
                "mm": br_mm.reshape(Bf, K_pol, H_f, nmv),
                "a_raw": br_araw.reshape(Bf, K_pol, H_f, nmv),
                "a_exec": br_aexec.reshape(Bf, K_pol, H_f, nmv),
                "old_lp": br_oldlp.reshape(Bf, K_pol, H_f),
                "adv": adv_full,
                "best_g": best_g,
                "awr_w": awr_w,
                "gap_w": gap_w,
            }
        )
        del sub_pol_st, sub_batch, sub_st, orc_batch, orc_ctl
        if device.type == "cuda":
            _cuda_sync_yield(device, wddm_yield_ms)
            if wddm_yield_ms <= 0.0:
                torch.cuda.empty_cache()

    dt_tree = time.time() - t_tree0
    return {
        "B": B,
        "T": steps,
        "switch_k": switch_k,
        "ncv": ncv,
        "nmv": nmv,
        "mode": mode,
        "is_mech": is_mech,
        "told_mask": told_sim.cpu(),
        "has_linear": (~is_mech_b).float().cpu(),
        "has_keff": torch.ones(B, dtype=torch.float32),
        "has_oracle": torch.full((B,), bool(use_oracle), dtype=torch.bool),
        "oracle_gate": oracle_gate,
        "oracle_verified": oracle_verified,
        "cv_obs": cv_obs_seq,
        "mv_obs": mv_obs_seq,
        "pair": pair_seq,
        "cm": cm_seq,
        "mm": mm_seq,
        "oracle_can": oracle_can_seq,
        "oracle_plan": oracle_plan_seq,
        "a_exec": a_exec_seq,
        "keff": keff_seq,
        "sprof": sprof_seq,
        "is_rhp": is_rhp_seq,
        "is_frozen": is_frozen_seq,
        "is_stuck": is_stuck_seq,
        "integ": integ_seq,
        "err_true": err_true_seq,
        "zon_viol": zon_viol_seq,
        "log_stiff": log_stiff_seq,
        "dy_true": dy_true_seq,
        "yt_bandf": yt_bandf_seq,
        "dd_norm": dd_norm_seq,
        "in_flight": inflight_seq,
        "dist_eff": dist_eff_seq,
        "tree_records": tree_records,
        "ep_loss": float(mean_loss.mean().item()),
        "ep_score_est": float(score_est.mean().item()),
        "trip_rate": float(dead.float().mean().item()),
        "unit_score": score_est.cpu(),
        "unit_trip": dead.float().cpu(),
        "oracle_gap": float(np.mean(oracle_gap_vals)) if oracle_gap_vals else float("nan"),
        "tree_win_rate": float(np.mean(win_rate_vals)) if win_rate_vals else float("nan"),
        "tree_env_steps": tree_env_steps,
        "dt_base": dt_base,
        "dt_tree": dt_tree,
    }


# ==============================================================================
# 2. World-Model + 4-Horizon Impulse Profile + Deep-Supervised Planner Steps
# ==============================================================================
def _compute_world_and_plan_loss_m2(
    aux: AuxWorldHeadsM2,
    h_cv: torch.Tensor,
    h_mv: torch.Tensor,
    z_pair: torch.Tensor,
    ep: dict[str, Any],
    b_sl: slice | torch.Tensor,
    t0: int,
    t1: int,
    device: torch.device,
    plan_coef: float = 0.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    pair_pred, cv_pred, mv_pred = aux(h_cv, h_mv, z_pair)
    T_tot = ep["T"]

    cm = ep["cm"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    mm = ep["mm"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    keff = ep["keff"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    sprof = ep["sprof"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    is_rhp = ep["is_rhp"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    is_frozen = ep["is_frozen"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    is_stuck = ep["is_stuck"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    dd_n = ep["dd_norm"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    pair_pub = ep["pair"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    has_lin = ep["has_linear"][b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
    told = ep["told_mask"][b_sl].to(device=device, dtype=torch.bool)

    integ = ep["integ"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    err_t = ep["err_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    dy_t = ep["dy_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    infl_t = ep["in_flight"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    dist_t = ep["dist_eff"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    yt_full = ep["yt_bandf"][b_sl].to(device=device, dtype=torch.float32)

    t_idx = torch.arange(t0, t1, device=device)
    cm_sum = cm.sum().clamp_min(1.0)
    l_err = (F.smooth_l1_loss(cv_pred[..., 1], err_t, reduction="none") * cm).sum() / cm_sum
    l_dy = (F.smooth_l1_loss(cv_pred[..., 2], dy_t, reduction="none") * cm).sum() / cm_sum

    # 5 long-horizon future CV trajectory targets covering 4..160 steps (beyond dead_max=128!)
    # Mask out any future horizon crossing a live unit-switch boundary (`t < switch_k <= t + h_off`).
    switch_k = int(ep.get("switch_k", 0))
    fut_losses = []
    for ci, h_off in ((3, 4), (4, 16), (5, 48), (6, 96), (7, 160)):
        tf = (t_idx + h_off).clamp_max(T_tot - 1)
        valid_h = (t_idx + h_off) < T_tot
        if switch_k > 0:
            valid_h = valid_h & ~((t_idx < switch_k) & ((t_idx + h_off) >= switch_k))
        mf = valid_h.float()[None, :, None] * cm
        ft = symlog((yt_full[:, tf] - yt_full[:, t0:t1]).clamp(-200.0, 200.0))
        fut_losses.append((F.smooth_l1_loss(cv_pred[..., ci], ft, reduction="none") * mf).sum() / mf.sum().clamp_min(1.0))

    lin_cv = cm * ep["has_linear"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
    lin_cv_sum = lin_cv.sum().clamp_min(1.0)
    l_integ = (F.binary_cross_entropy_with_logits(cv_pred[..., 0], integ, reduction="none") * lin_cv).sum() / lin_cv_sum
    l_infl = (F.smooth_l1_loss(cv_pred[..., 8], infl_t, reduction="none") * lin_cv).sum() / lin_cv_sum
    l_dist = (F.smooth_l1_loss(cv_pred[..., 9], dist_t, reduction="none") * lin_cv).sum() / lin_cv_sum

    # Sensor freeze / bad / dropout detector (pos_weight=4 for rare fault steps)
    w_fr = cm * (1.0 + 3.0 * is_frozen)
    l_frozen = (F.binary_cross_entropy_with_logits(cv_pred[..., 10], is_frozen, reduction="none") * w_fr).sum() / w_fr.sum().clamp_min(1.0)

    # Valve stick / slew-degrade / stiction detector
    w_st = mm * (1.0 + 3.0 * is_stuck)
    l_stuck = (F.binary_cross_entropy_with_logits(mv_pred[..., 5], is_stuck, reduction="none") * w_st).sum() / w_st.sum().clamp_min(1.0)

    # Edge SysID + 4-Horizon Step-Response Profile [S_4, S_16, S_48, S_128] + RHP Inverse-Response Classifier
    pm_k = cm[:, :, :, None] * mm[:, :, None, :]
    pm_lin = pm_k * has_lin
    zon_v = ep["zon_viol"][b_sl, t0:t1].to(device=device, dtype=torch.float32).clamp(0.0, 3.0)
    log_stiff = ep["log_stiff"][b_sl, t0:t1].to(device=device, dtype=torch.float32).clamp(0.0, 5.5)
    stiff_boost = 1.0 + 0.5 * log_stiff[..., None]
    is_unpub = (pair_pub < 0.5) | (~told[:, None, None, None])
    unpub_w = torch.where(
        is_unpub,
        (5.0 + 2.5 * zon_v[..., None]) * stiff_boost,
        (1.0 + 1.5 * zon_v[..., None]) * (1.0 + 0.25 * log_stiff[..., None]),
    )
    t_rel = torch.where(t_idx >= switch_k, t_idx - switch_k, t_idx) if switch_k > 0 else t_idx
    t_ge_12 = (t_rel >= 12).float()[None, :, None, None]
    pm_id = pm_k * t_ge_12
    pm_lin_id = pm_lin * t_ge_12
    active_k = (keff.abs() > 0.05).float()
    sgn_tgt = torch.where(active_k > 0.5, torch.sign(keff), torch.zeros_like(keff))
    logk_tgt = torch.log(keff.abs() + 1e-2)
    sgn_pred = torch.tanh(pair_pred[..., 0])

    w_sgn = pm_id * unpub_w * (0.3 + 2.0 * active_k)
    l_sgn = (F.smooth_l1_loss(sgn_pred, sgn_tgt, reduction="none") * w_sgn).sum() / w_sgn.sum().clamp_min(1.0)
    w_k = pm_id * active_k * torch.where(is_unpub, 2.5 * stiff_boost, torch.ones_like(stiff_boost))
    l_logk = (F.smooth_l1_loss(pair_pred[..., 1], logk_tgt, reduction="none") * w_k).sum() / w_k.sum().clamp_min(1.0)
    w_dead = pm_lin_id * active_k
    l_dead = (F.smooth_l1_loss(torch.sigmoid(pair_pred[..., 2]), dd_n, reduction="none") * w_dead).sum() / w_dead.sum().clamp_min(1.0)
    w_coup = pm_id * torch.where(is_unpub, 2.0 * stiff_boost, torch.ones_like(stiff_boost))
    l_coup = (F.binary_cross_entropy_with_logits(pair_pred[..., 3], active_k, reduction="none") * w_coup).sum() / w_coup.sum().clamp_min(1.0)

    # 4-horizon dynamic step-response shape [S_4, S_16, S_48, S_128] + RHP zero classifier
    w_sp = (pm_id * (0.25 + 1.5 * active_k) * torch.where(is_unpub, 2.0 * stiff_boost, torch.ones_like(stiff_boost)))[..., None]
    l_sprof = (F.smooth_l1_loss(pair_pred[..., 4:8], sprof, reduction="none") * w_sp).sum() / (w_sp.sum() * 4.0).clamp_min(1.0)
    w_rhp = pm_id * active_k * (1.0 + 4.0 * is_rhp)
    l_rhp = (F.binary_cross_entropy_with_logits(pair_pred[..., 8], is_rhp, reduction="none") * w_rhp).sum() / w_rhp.sum().clamp_min(1.0)

    # 5-horizon receding-horizon Oracle action plan supervision (1, 3, 8, 16, 32)
    l_plan = torch.zeros((), device=device)
    if plan_coef > 0.0 and bool(ep["has_oracle"][b_sl].any()):
        ho = ep["has_oracle"][b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
        og = ep["oracle_gate"][b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
        elig = torch.where(told[:, None, None], torch.ones_like(mm), (t_rel >= 40).float()[None, :, None] * 0.5)[..., None]
        w_pl = (ho * og * elig * mm[..., None]).expand_as(mv_pred[..., :5])
        p_tgt = ep["oracle_plan"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
        if float(w_pl.sum().item()) > 0.0:
            l_plan = (F.smooth_l1_loss(mv_pred[..., :5], p_tgt, beta=0.10, reduction="none") * w_pl).sum() / w_pl.sum().clamp_min(1.0)

    total = (
        2.2 * l_sgn
        + 0.8 * l_logk
        + 0.6 * l_dead
        + 0.4 * l_coup
        + 1.0 * l_sprof
        + 0.7 * l_rhp
        + 0.6 * l_integ
        + 0.4 * l_err
        + 0.4 * l_dy
        + 0.25 * sum(fut_losses)
        + 0.7 * l_infl
        + 0.35 * l_dist
        + 0.6 * l_frozen
        + 0.6 * l_stuck
        + float(plan_coef) * l_plan
    )

    with torch.no_grad():
        strong = (keff.abs() > 0.25) & (pm_id > 0.5)
        unpub_m = strong & ((pair_pub < 0.5) | (~told[:, None, None, None]))
        blind_m = strong & (~told[:, None, None, None])
        hit = (sgn_pred * sgn_tgt) > 0
        unpub_acc = float(hit[unpub_m].float().mean().item()) if bool(unpub_m.any()) else float("nan")
        blind_acc = float(hit[blind_m].float().mean().item()) if bool(blind_m.any()) else float("nan")
        keff_mae = float((pair_pred[..., 1] - logk_tgt).abs()[w_k > 0.5].mean().item()) if bool((w_k > 0.5).any()) else float("nan")
        infl_mae = float((cv_pred[..., 8] - infl_t).abs()[lin_cv > 0.5].mean().item()) if bool((lin_cv > 0.5).any()) else float("nan")

    return total, {
        "l_world": float(total.item()),
        "l_plan": float(l_plan.item()),
        "l_sprof": float(l_sprof.item()),
        "l_rhp": float(l_rhp.item()),
        "unpub_sgn": unpub_acc,
        "blind_sgn": blind_acc,
        "logk_mae": keff_mae,
        "infl_mae": infl_mae,
    }


def _tail_weights_m2(ep: dict[str, Any], b_sl: slice | torch.Tensor, max_w: float, device: torch.device) -> torch.Tensor:
    u_sc = ep["unit_score"][b_sl].to(device=device, dtype=torch.float32)
    if max_w <= 1.0 or ep.get("mode") == "prbs":
        return torch.ones_like(u_sc)
    u_tr = ep["unit_trip"][b_sl].to(device=device, dtype=torch.float32)
    return (1.0 + (50.0 - u_sc).clamp_min(0.0) / 50.0 + 1.5 * u_tr).clamp(1.0, float(max_w))


def train_base_step_m2(
    policy: AIOM2Net,
    policy_ema: AIOM2Net,
    aux: AuxWorldHeadsM2,
    opt: torch.optim.Optimizer,
    ep: dict[str, Any],
    *,
    chunk_len: int,
    micro_batch: int,
    train_batch: Optional[int] = None,
    oracle_coef: float,
    world_coef: float,
    tr_coef: float,
    plan_coef: float = 0.8,
    blind_dag_start: int = 40,
    blind_dag_mult: float = 0.50,
    tail_weight_max: float = 4.0,
    amp: bool = True,
    device: torch.device,
    wddm_yield_ms: float = 0.0,
    sync_layers: bool = False,
) -> dict[str, float]:
    B, T = ep["B"], ep["T"]
    t0 = int(torch.randint(0, max(1, T - chunk_len + 1), (1,)).item())
    t1 = min(t0 + chunk_len, T)
    ctx = min(t0, 128)
    s_start = t0 - ctx

    policy.train()
    aux.train()
    policy_ema.eval()
    opt.zero_grad(set_to_none=True)

    # Decouple large rollout batch B (for max env_steps/s) from lean optimizer step batch size!
    if train_batch is not None and 0 < int(train_batch) < B:
        B_eff = int(train_batch)
        idx_pool = torch.randperm(B)[:B_eff].sort().values
    else:
        B_eff = B
        idx_pool = None

    mb = max(1, min(int(micro_batch), B_eff))
    acc_stats: dict[str, list[float]] = {
        "l_orc": [],
        "l_tr": [],
        "l_world": [],
        "l_plan": [],
        "l_sprof": [],
        "l_rhp": [],
        "unpub_sgn": [],
        "blind_sgn": [],
        "logk_mae": [],
        "infl_mae": [],
        "act_rms": [],
        "std_mean": [],
    }

    for b0 in range(0, B_eff, mb):
        b1 = min(b0 + mb, B_eff)
        b_sl: slice | torch.Tensor = idx_pool[b0:b1] if idx_pool is not None else slice(b0, b1)
        scale_mb = float(b1 - b0) / float(B_eff)

        cv_obs = ep["cv_obs"][b_sl, :t1].to(device=device, dtype=torch.float32)
        mv_obs = ep["mv_obs"][b_sl, :t1].to(device=device, dtype=torch.float32)
        pair = ep["pair"][b_sl, :t1].to(device=device, dtype=torch.float32)
        cm_full = ep["cm"][b_sl, :t1].to(device=device, dtype=torch.float32)
        mm_full = ep["mm"][b_sl, :t1].to(device=device, dtype=torch.float32)

        a_ema = None
        if tr_coef > 0.0:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                if s_start > 0:
                    e_gh0, e_ms0, e_p0, e_pp0, e_gr0, e_su0 = _warmup_prefix_any(
                        policy_ema, cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start]
                    )
                    _cuda_sync_yield(device, wddm_yield_ms)
                else:
                    e_gh0 = e_ms0 = e_p0 = e_pp0 = e_gr0 = e_su0 = None
                mu_e, _, _, _, _, _, _ = _forward_seq_any(
                    policy_ema,
                    cv_obs[:, s_start:t1], mv_obs[:, s_start:t1], pair[:, s_start:t1], cm_full[:, s_start:t1], mm_full[:, s_start:t1],
                    gru_h0=e_gh0, ms_ema0=e_ms0, pair0_state0=e_p0, pipe_state0=e_pp0, gram_ema0=e_gr0, surprise_state0=e_su0,
                    t_offset=s_start, sync_layers=sync_layers,
                )
                a_ema = torch.tanh(mu_e[:, ctx:].float()) * mm_full[:, t0:t1]
                del mu_e, e_gh0, e_ms0, e_p0, e_pp0, e_gr0, e_su0
            _cuda_sync_yield(device, wddm_yield_ms)

        if s_start > 0:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                gh0, ms0, p0, pp0, gr0, su0 = _warmup_prefix_any(
                    policy, cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start]
                )
            _cuda_sync_yield(device, wddm_yield_ms)
        else:
            gh0 = ms0 = p0 = pp0 = gr0 = su0 = None

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            mu_w, lstd_w, hcv_w, hmv_w, zp_w, mus_w, dy0_w = _forward_seq_any(
                policy,
                cv_obs[:, s_start:t1], mv_obs[:, s_start:t1], pair[:, s_start:t1], cm_full[:, s_start:t1], mm_full[:, s_start:t1],
                gru_h0=gh0, ms_ema0=ms0, pair0_state0=p0, pipe_state0=pp0, gram_ema0=gr0, surprise_state0=su0,
                t_offset=s_start, grad_ckpt=True, sync_layers=sync_layers,
            )
        _cuda_sync_yield(device, wddm_yield_ms)

        mu = mu_w[:, ctx:].float()
        lstd = lstd_w[:, ctx:].float()
        h_cv = hcv_w[:, ctx:].float()
        h_mv = hmv_w[:, ctx:].float()
        z_pair = zp_w[:, ctx:].float()
        mm = mm_full[:, t0:t1]
        a_det = torch.tanh(mu) * mm

        l_world, w_stats = _compute_world_and_plan_loss_m2(aux, h_cv, h_mv, z_pair, ep, b_sl, t0, t1, device, plan_coef=plan_coef)

        # M.3 self-supervised public predictive-surprise & pre-calibrated deployable world head losses (100% free public targets!)
        if _is_m3(policy):
            cm_sl = cm_full[:, t0:t1]
            t_idx_m3 = torch.arange(t0, t1, device=device)
            sw_k = int(ep.get("switch_k", 0))
            if dy0_w is not None:
                dy0_sl = dy0_w[:, ctx:].float()
                dy_pub_sl = cv_obs[:, t0:t1, :, 1].float()
                m_s = (t_idx_m3 >= 1) & ((t_idx_m3 != sw_k) if sw_k > 0 else torch.ones_like(t_idx_m3, dtype=torch.bool))
                m_surp = m_s.float()[None, :, None] * cm_sl
                l_surp = (F.smooth_l1_loss(dy0_sl, dy_pub_sl, beta=0.20, reduction="none") * m_surp).sum() / m_surp.sum().clamp_min(1.0)
                l_world = l_world + 0.40 * l_surp
            if "a_exec" in ep and hasattr(policy, "predict_public_world"):
                a_ex_sl = ep["a_exec"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
                w_pred = policy.predict_public_world(h_cv, z_pair, a_ex_sl, cm_sl, mm)
                yt_f = ep["yt_bandf"][b_sl].to(device=device, dtype=torch.float32)
                T_e = ep["T"]
                wp_losses = []
                for hi_w, h_off_w in enumerate((1, 4, 16)):
                    tf_w = (t_idx_m3 + h_off_w).clamp_max(T_e - 1)
                    vh_w = (t_idx_m3 + h_off_w) < T_e
                    if sw_k > 0:
                        vh_w = vh_w & ~((t_idx_m3 < sw_k) & ((t_idx_m3 + h_off_w) >= sw_k))
                    mw_w = vh_w.float()[None, :, None] * cm_sl
                    dy_t_w = (yt_f[:, tf_w] - yt_f[:, t0:t1]).clamp(-20.0, 20.0)
                    wp_losses.append(
                        (F.smooth_l1_loss(w_pred[..., hi_w], dy_t_w, beta=0.20, reduction="none") * mw_w).sum() / mw_w.sum().clamp_min(1.0)
                    )
                l_world = l_world + 0.35 * (sum(wp_losses) / float(len(wp_losses)))

        tail_w = _tail_weights_m2(ep, b_sl, tail_weight_max, device)

        l_orc = torch.zeros((), device=device)
        if oracle_coef > 0.0 and bool(ep["has_oracle"][b_sl].any()):
            ho = ep["has_oracle"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
            told = ep["told_mask"][b_sl].to(device=device, dtype=torch.bool)[:, None, None]
            og = ep["oracle_gate"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
            t_idx = torch.arange(t0, t1, device=device)[None, :, None]
            switch_k_ep = int(ep.get("switch_k", 0))
            t_rel_o = torch.where(t_idx >= switch_k_ep, t_idx - switch_k_ep, t_idx) if switch_k_ep > 0 else t_idx
            blind_post = (t_rel_o >= int(blind_dag_start)).float() * float(blind_dag_mult)
            elig = torch.where(told, torch.ones_like(mm), blind_post.expand_as(mm))
            err_mag = ep["err_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32).abs().amax(dim=-1, keepdim=True)
            zon_mag = ep["zon_viol"][b_sl, t0:t1].to(device=device, dtype=torch.float32).amax(dim=-1, keepdim=True)
            shock_w = (1.0 + 0.35 * err_mag + 1.25 * zon_mag).clamp(1.0, 5.0)
            o_can = ep["oracle_can"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
            ov_b = ep["oracle_verified"][b_sl].to(device=device, dtype=torch.bool)
            tail_orc = torch.where(ov_b, tail_w, tail_w.clamp_max(1.0))
            w_o = ho * og * elig * shock_w * tail_orc[:, None, None] * mm
            if float(w_o.sum().item()) > 0.0:
                w_den = w_o.sum().clamp_min(1.0)
                l_orc = (F.smooth_l1_loss(a_det, o_can, beta=0.08, reduction="none") * w_o).sum() / w_den
                # Deep supervision on intermediate LatentMPCPlannerM2 iterations (grounds every refinement pass!)
                if len(mus_w) > 1:
                    l_mid = torch.zeros((), device=device)
                    for mu_i in mus_w[:-1]:
                        a_i = torch.tanh(mu_i[:, ctx:].float()) * mm
                        l_mid = l_mid + (F.smooth_l1_loss(a_i, o_can, beta=0.10, reduction="none") * w_o).sum() / w_den
                    l_orc = l_orc + 0.15 * (l_mid / float(len(mus_w) - 1))

        l_tr = ((a_det - a_ema).square() * mm).sum() / mm.sum().clamp_min(1.0) if a_ema is not None else torch.zeros((), device=device)
        loss = (oracle_coef * l_orc + world_coef * l_world + tr_coef * l_tr) * scale_mb
        loss.backward()
        _cuda_sync_yield(device, wddm_yield_ms)

        acc_stats["l_orc"].append(float(l_orc.item()))
        acc_stats["l_tr"].append(float(l_tr.item()))
        acc_stats["act_rms"].append(float((a_det.square() * mm).sum().div(mm.sum().clamp_min(1.0)).sqrt().item()))
        acc_stats["std_mean"].append(float((lstd.exp() * mm).sum().div(mm.sum().clamp_min(1.0)).item()))
        for ks, vs in w_stats.items():
            if math.isfinite(vs):
                acc_stats[ks].append(vs)

    gn = float(nn.utils.clip_grad_norm_(list(policy.parameters()) + list(aux.parameters()), 1.5).item())
    opt.step()
    _cuda_sync_yield(device, wddm_yield_ms)
    out = {k: (float(np.mean(v)) if v else float("nan")) for k, v in acc_stats.items()}
    out["gn"] = gn
    return out


def train_tree_rl_step_m2(
    policy: AIOM2Net,
    policy_ema: AIOM2Net,
    opt: torch.optim.Optimizer,
    ep: dict[str, Any],
    rec: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    micro_units: int = 1,
    ppo_coef: float = 0.45,
    awr_coef: float = 0.65,
    kl_coef: float = 0.22,
    target_std: float = 0.15,
    std_anchor_coef: float = 0.06,
    clip_eps: float = 0.20,
    dual_clip_c: float = 3.0,
    snap_old_lp: bool = False,
    max_branch_chunk: Optional[int] = None,
    active_branches_only: bool = True,
    cache_ema: bool = True,
    wddm_yield_ms: float = 0.0,
    sync_layers: bool = False,
    amp: bool = True,
    device: torch.device,
) -> dict[str, float]:
    rec_list = [rec] if isinstance(rec, dict) else list(rec)
    if not rec_list:
        return {"l_ppo": 0.0, "l_awr": 0.0, "l_kl": 0.0, "approx_kl": 0.0, "rl_gn": 0.0}

    policy.train()
    policy_ema.eval()
    opt.zero_grad(set_to_none=True)

    scale_rec = 1.0 / float(len(rec_list))
    target_lstd = math.log(max(0.04, float(target_std)))
    ppo_vals, awr_vals, kl_vals, akl_vals = [], [], [], []

    for r in rec_list:
        k0 = int(r["k0"])
        H_f = int(r["H"])
        credit_len = min(H_f, max(1, int(r["credit_len"])))
        eval_len = credit_len
        t_cw = r["t_credit_w"][:eval_len].to(device=device, dtype=torch.float32)  # (eval_len,)
        Bf = int(r["Bf"])
        K_pol = int(r["K_pol"])
        n_ppo_br = int(r["n_ppo_br"])
        idx_b = r["idx_b"]

        max_ctx = 64 if ep["ncv"] >= 48 else 96
        ctx = min(k0, max_ctx)
        s_start = k0 - ctx

        mu_step = max(1, min(int(micro_units), Bf))
        br_step = (
            max(1, min(int(max_branch_chunk), K_pol))
            if max_branch_chunk is not None
            else (1 if ep["ncv"] >= 48 else (2 if ep["ncv"] >= 24 else 4))
        )
        if snap_old_lp:
            r["old_lp_seq"] = r["old_lp"][:, :, :eval_len].clone()
        ema_cache: Optional[dict[tuple[int, int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]]] = None
        if cache_ema:
            if "_ema_cache" not in r or snap_old_lp:
                r["_ema_cache"] = {}
            ema_cache = r["_ema_cache"]

        for u0 in range(0, Bf, mu_step):
            u1 = min(u0 + mu_step, Bf)
            Bu = u1 - u0
            scale_u = (float(Bu) / float(Bf)) * scale_rec
            orig_idx = idx_b[u0:u1]
            N_tok = ep["ncv"] + ep["nmv"]

            gap_w = r["gap_w"][u0:u1].to(device=device, dtype=torch.float32)
            best_g = r["best_g"][u0:u1].to(device=device, dtype=torch.long)
            awr_w = r["awr_w"][u0:u1].to(device=device, dtype=torch.float32)
            mm_u_all = r["mm"][u0:u1, :, :eval_len].to(device=device, dtype=torch.float32)

            # Active-branch-only RL backward: only run branches with non-zero PPO or AWR gradient (<=4 vs 7 -> ~2x faster!)
            if active_branches_only:
                act_set = set(range(1, n_ppo_br))
                for li in range(Bu):
                    if float(awr_w[li].item()) > 0.0:
                        act_set.add(int(best_g[li].item()))
                if not act_set:
                    act_set.add(0)
                active_gs = sorted(g_i for g_i in act_set if 0 <= g_i < K_pol)
            else:
                active_gs = list(range(K_pol))

            chunks_g: list[list[int]] = [active_gs[i : i + br_step] for i in range(0, len(active_gs), br_step)]
            need_ema_warmup = (s_start > 0) and (
                ema_cache is None or any((u0, u1, tuple(cg)) not in ema_cache for cg in chunks_g)
            )

            if s_start > 0:
                p_cv0 = ep["cv_obs"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_mv0 = ep["mv_obs"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_pr0 = ep["pair"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_cm0 = ep["cm"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_mm0 = ep["mm"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    gh_b, ms_b, p0_b, pp_b, gr_b, su_b = _warmup_prefix_any(policy, p_cv0, p_mv0, p_pr0, p_cm0, p_mm0)
                    _cuda_sync_yield(device, wddm_yield_ms)
                    if need_ema_warmup:
                        e_gh_b, e_ms_b, e_p0_b, e_pp_b, e_gr_b, e_su_b = _warmup_prefix_any(policy_ema, p_cv0, p_mv0, p_pr0, p_cm0, p_mm0)
                        _cuda_sync_yield(device, wddm_yield_ms)
                    else:
                        e_gh_b = e_ms_b = e_p0_b = e_pp_b = e_gr_b = e_su_b = None
            else:
                gh_b = ms_b = p0_b = pp_b = gr_b = su_b = e_gh_b = e_ms_b = e_p0_b = e_pp_b = e_gr_b = e_su_b = None

            if ctx > 0:
                c_cv_u = ep["cv_obs"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_mv_u = ep["mv_obs"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_pr_u = ep["pair"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_cm_u = ep["cm"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_mm_u = ep["mm"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
            else:
                c_cv_u = c_mv_u = c_pr_u = c_cm_u = c_mm_u = None

            ppo_denom = float((gap_w.sum() * max(1, n_ppo_br - 1) * max(1, credit_len)).clamp_min(1.0).item())
            ar_u = torch.arange(Bu, device=device)
            awr_denom = float(((awr_w * gap_w)[:, None, None] * t_cw[None, :, None] * mm_u_all[ar_u, best_g]).sum().clamp_min(1.0).item())
            kl_denom = float(mm_u_all[:, active_gs].sum().clamp_min(1.0).item())

            u_ppo_sum = u_awr_sum = u_kl_sum = u_akl_sum = u_clip_den = 0.0
            for g_list in chunks_g:
                Kg = len(g_list)
                g_key = (u0, u1, tuple(g_list))
                has_cached_ema = (ema_cache is not None) and (g_key in ema_cache)

                if s_start > 0:
                    assert gh_b is not None and ms_b is not None and p0_b is not None and pp_b is not None and gr_b is not None
                    rep_k = torch.arange(Bu, device=device).repeat_interleave(Kg)
                    gh0 = gh_b.reshape(2, Bu, N_tok, policy.d)[:, rep_k].reshape(2, Bu * Kg * N_tok, policy.d).contiguous()
                    ms0 = CascadedEMACache(e1=ms_b.e1[rep_k].contiguous(), e2=ms_b.e2[rep_k].contiguous())
                    p0_0 = dataclasses.replace(p0_b, ema=p0_b.ema[rep_k].contiguous(), km_ring=p0_b.km_ring[rep_k].contiguous(), prev_cv=p0_b.prev_cv[rep_k].contiguous(), prev_mv=p0_b.prev_mv[rep_k].contiguous())
                    pp0 = PipeRingCache(mv_ring=pp_b.mv_ring[rep_k].contiguous(), ptr=pp_b.ptr, filled=pp_b.filled)
                    gr0 = gr_b[rep_k].contiguous()
                    su0 = (
                        SurpriseCacheM3(prev_hcv=su_b.prev_hcv[rep_k].contiguous(), prev_zp=su_b.prev_zp[rep_k].contiguous(), has_prev=su_b.has_prev)
                        if su_b is not None
                        else None
                    )

                    if not has_cached_ema:
                        assert e_gh_b is not None and e_ms_b is not None and e_p0_b is not None and e_pp_b is not None and e_gr_b is not None
                        e_gh0 = e_gh_b.reshape(2, Bu, N_tok, policy.d)[:, rep_k].reshape(2, Bu * Kg * N_tok, policy.d).contiguous()
                        e_ms0 = CascadedEMACache(e1=e_ms_b.e1[rep_k].contiguous(), e2=e_ms_b.e2[rep_k].contiguous())
                        e_p0_0 = dataclasses.replace(e_p0_b, ema=e_p0_b.ema[rep_k].contiguous(), km_ring=e_p0_b.km_ring[rep_k].contiguous(), prev_cv=e_p0_b.prev_cv[rep_k].contiguous(), prev_mv=e_p0_b.prev_mv[rep_k].contiguous())
                        e_pp0 = PipeRingCache(mv_ring=e_pp_b.mv_ring[rep_k].contiguous(), ptr=e_pp_b.ptr, filled=e_pp_b.filled)
                        e_gr0 = e_gr_b[rep_k].contiguous()
                        e_su0 = (
                            SurpriseCacheM3(prev_hcv=e_su_b.prev_hcv[rep_k].contiguous(), prev_zp=e_su_b.prev_zp[rep_k].contiguous(), has_prev=e_su_b.has_prev)
                            if e_su_b is not None
                            else None
                        )
                    else:
                        e_gh0 = e_ms0 = e_p0_0 = e_pp0 = e_gr0 = e_su0 = None
                else:
                    gh0 = ms0 = p0_0 = pp0 = gr0 = su0 = e_gh0 = e_ms0 = e_p0_0 = e_pp0 = e_gr0 = e_su0 = None

                b_cv = r["cv_obs"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32)
                b_mv = r["mv_obs"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32)
                b_pr = r["pair"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32)
                b_cm = r["cm"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32)
                b_mm = mm_u_all[:, g_list]

                if ctx > 0:
                    assert c_cv_u is not None and c_mv_u is not None and c_pr_u is not None and c_cm_u is not None and c_mm_u is not None
                    cv_in = torch.cat((c_cv_u[:, None].expand(-1, Kg, -1, -1, -1), b_cv), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"], CF_M2)
                    mv_in = torch.cat((c_mv_u[:, None].expand(-1, Kg, -1, -1, -1), b_mv), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"], MF_M2)
                    pr_in = torch.cat((c_pr_u[:, None].expand(-1, Kg, -1, -1, -1), b_pr), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"], ep["nmv"])
                    cm_in = torch.cat((c_cm_u[:, None].expand(-1, Kg, -1, -1), b_cm), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"])
                    mm_in = torch.cat((c_mm_u[:, None].expand(-1, Kg, -1, -1), b_mm), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"])
                else:
                    cv_in = b_cv.reshape(Bu * Kg, eval_len, ep["ncv"], CF_M2)
                    mv_in = b_mv.reshape(Bu * Kg, eval_len, ep["nmv"], MF_M2)
                    pr_in = b_pr.reshape(Bu * Kg, eval_len, ep["ncv"], ep["nmv"])
                    cm_in = b_cm.reshape(Bu * Kg, eval_len, ep["ncv"])
                    mm_in = b_mm.reshape(Bu * Kg, eval_len, ep["nmv"])

                if has_cached_ema and ema_cache is not None:
                    mu_ema_c, lstd_ema_c = ema_cache[g_key]
                    mu_ema = mu_ema_c.to(device=device, dtype=torch.float32)
                    lstd_ema = lstd_ema_c.to(device=device, dtype=torch.float32)
                else:
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                        mu_e_all, lstd_e_all, _, _, _, _, _ = _forward_seq_any(
                            policy_ema,
                            cv_in, mv_in, pr_in, cm_in, mm_in,
                            gru_h0=e_gh0, ms_ema0=e_ms0, pair0_state0=e_p0_0, pipe_state0=e_pp0, gram_ema0=e_gr0, surprise_state0=e_su0,
                            t_offset=s_start, sync_layers=sync_layers,
                        )
                        mu_ema = mu_e_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])
                        lstd_ema = lstd_e_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])
                        del mu_e_all, lstd_e_all
                    if ema_cache is not None:
                        ema_cache[g_key] = (mu_ema.half().cpu(), lstd_ema.half().cpu())
                    _cuda_sync_yield(device, wddm_yield_ms)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    mu_all, lstd_all, _, _, _, _, _ = _forward_seq_any(
                        policy,
                        cv_in, mv_in, pr_in, cm_in, mm_in,
                        gru_h0=gh0, ms_ema0=ms0, pair0_state0=p0_0, pipe_state0=pp0, gram_ema0=gr0, surprise_state0=su0,
                        t_offset=s_start, grad_ckpt=True, sync_layers=sync_layers,
                    )
                _cuda_sync_yield(device, wddm_yield_ms)

                mu = mu_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])
                lstd = lstd_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])

                l_ppo = torch.zeros((), device=device)
                ppo_pairs = [(loc_i, g_orig) for loc_i, g_orig in enumerate(g_list) if 1 <= g_orig < n_ppo_br]
                if ppo_coef > 0.0 and ppo_pairs:
                    loc_idx = [p[0] for p in ppo_pairs]
                    orig_gs = [p[1] for p in ppo_pairs]
                    a_raw_s = r["a_raw"][u0:u1, orig_gs, :eval_len].to(device=device, dtype=torch.float32)
                    adv_s = r["adv"][u0:u1, orig_gs, :eval_len].to(device=device, dtype=torch.float32)
                    new_lp, _ = _mv_mean_log_prob(a_raw_s, mu[:, loc_idx], lstd[:, loc_idx], b_mm[:, loc_idx])
                    if snap_old_lp:
                        old_lp_s = new_lp.detach()
                        r["old_lp_seq"][u0:u1, orig_gs] = old_lp_s.cpu()
                    else:
                        old_lp_s = r.get("old_lp_seq", r["old_lp"][:, :, :eval_len])[u0:u1, orig_gs].to(device=device, dtype=torch.float32)
                    log_ratio = (new_lp - old_lp_s).clamp(-2.5, 2.5)
                    ratio = log_ratio.exp()
                    ppo_min = torch.minimum(ratio * adv_s, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_s)
                    ppo_obj = torch.where(adv_s < 0.0, torch.maximum(ppo_min, float(dual_clip_c) * adv_s), ppo_min)
                    l_ppo = -(ppo_obj * gap_w[:, None, None]).sum() / ppo_denom
                    u_akl_sum += float(log_ratio.abs().sum().item())
                    u_clip_den += float(ratio.numel())

                l_awr = torch.zeros((), device=device)
                if awr_coef > 0.0:
                    g_to_loc = {g_orig: loc_i for loc_i, g_orig in enumerate(g_list)}
                    win_u: list[int] = []
                    win_loc: list[int] = []
                    win_orig: list[int] = []
                    for li in range(Bu):
                        bg_i = int(best_g[li].item())
                        if float(awr_w[li].item()) > 0.0 and bg_i in g_to_loc:
                            win_u.append(li)
                            win_loc.append(g_to_loc[bg_i])
                            win_orig.append(bg_i)
                    if win_u:
                        wi = torch.tensor(win_u, device=device, dtype=torch.long)
                        gi = torch.tensor(win_loc, device=device, dtype=torch.long)
                        a_det_win = torch.tanh(mu[wi, gi]) * b_mm[wi, gi]
                        a_tgt_win = r["a_exec"][u0:u1][win_u, win_orig, :eval_len].to(device=device, dtype=torch.float32)
                        w_win = (awr_w[wi] * gap_w[wi])[:, None, None] * t_cw[None, :, None] * b_mm[wi, gi]
                        l_awr = (F.smooth_l1_loss(a_det_win, a_tgt_win, beta=0.08, reduction="none") * w_win).sum() / awr_denom

                kl_u_w = torch.where(awr_w > 1.5, torch.full_like(awr_w, 0.50), torch.ones_like(awr_w))[:, None, None, None]
                kl_j = (torch.tanh(mu) - torch.tanh(mu_ema)).square() + 0.15 * (lstd - lstd_ema).square()
                l_kl = (kl_j * kl_u_w * b_mm).sum() / kl_denom
                l_std = ((lstd - target_lstd).square() * b_mm).sum() / kl_denom

                loss = (ppo_coef * l_ppo + awr_coef * l_awr + kl_coef * l_kl + std_anchor_coef * l_std) * scale_u
                loss.backward()
                _cuda_sync_yield(device, wddm_yield_ms)
                u_ppo_sum += float(l_ppo.item())
                u_awr_sum += float(l_awr.item())
                u_kl_sum += float(l_kl.item())
                del mu_all, lstd_all, mu, lstd, mu_ema, lstd_ema, loss

            ppo_vals.append(u_ppo_sum)
            awr_vals.append(u_awr_sum)
            kl_vals.append(u_kl_sum)
            akl_vals.append(u_akl_sum / max(1.0, u_clip_den))

    gn = float(nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
    opt.step()
    _cuda_sync_yield(device, wddm_yield_ms)
    return {
        "l_ppo": float(np.mean(ppo_vals)) if ppo_vals else 0.0,
        "l_awr": float(np.mean(awr_vals)) if awr_vals else 0.0,
        "l_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
        "approx_kl": float(np.mean(akl_vals)) if akl_vals else 0.0,
        "rl_gn": gn,
    }


# ==============================================================================
# 3. Exact Frozen 720-Step AIOGym Bench + 10-Case Classical Pathology Evaluator
# ==============================================================================
@torch.no_grad()
def evaluate_aiogym_bench_m2(
    policy: AIOM2Net,
    refs_dir: Path,
    device: torch.device,
    *,
    suites: tuple[tuple[str, int, str], ...] = FULL_8TRACK_SUITES_720,
    steps: int = 720,
    cached_batches: Optional[dict[str, Any]] = None,
    amp: bool = True,
    sim_device: str = "auto",
    skip_mech_below_gpu_mean: Optional[float] = None,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    policy.eval()
    _maybe_trim_cuda_cache(device, force=True)
    results: dict[str, dict[str, float]] = {}
    ordered_suites = tuple(s for s in suites if not s[0].startswith("mech-")) + tuple(s for s in suites if s[0].startswith("mech-"))
    gpu_scores_main: list[float] = []
    for name, n_units, ref_file in ordered_suites:
        if name.startswith("mech-") and skip_mech_below_gpu_mean is not None and gpu_scores_main:
            g_mean = float(np.mean(gpu_scores_main))
            if g_mean < float(skip_mech_below_gpu_mean):
                print(
                    f"    [eval] Skipping CPU {name:16s} while GPU mean {g_mean:+.1f} < {float(skip_mech_below_gpu_mean):+.1f}",
                    flush=True,
                )
                continue
        track = load_eval_track_detailed(refs_dir, name, n_units, ref_file, steps, cached_batches)
        if not track.runnable or track.batches is None:
            print(f"[eval] Skipping {name} ({ref_file}): {track.reason}. Check the frozen pack and refs.", flush=True)
            continue
        batches_cpu = track.batches
        t_s0 = time.time()
        run_batches = batches_cpu if (name.startswith("mech-") or sim_device == "cpu") else [b.to(device) for b in batches_cpu]
        ctl = _make_controller(policy, device=device, amp=amp)
        res = PublicRunner(unpaired=(name == "unpaired-12x5")).run(run_batches, ctl, steps=steps)
        ul = res.unit_losses.detach().cpu().numpy()
        if track.normalizable and track.scale is not None:
            _, unit_sc, _ = per_unit_recovery(ul, track.scale.hold_losses, track.scale.oracle_losses, tau_floor=track.scale.tau_floor)
            results[name] = {
                "status": "scored",
                "score": round(float(np.mean(unit_sc)), 2),
                "med": round(float(np.median(unit_sc)), 2),
                "loss": round(float(ul.mean()), 2),
                "safe": round(float(res.safe_pct), 1),
                "in_spec_pct": round(float(res.in_spec_pct), 1),
                "action_tv": round(float(res.mean_tv), 4),
            }
            if (not name.startswith("mech-")) and name != "unpaired-12x5":
                gpu_scores_main.append(results[name]["score"])
            print(f"    [eval] {name:16s} score={results[name]['score']:+6.1f} med={results[name]['med']:+6.1f} safe={results[name]['safe']:5.1f}% ({time.time()-t_s0:.1f}s)", flush=True)
        else:
            raw_sum = summarize_raw_track_result(res, track)
            results[name] = raw_sum
            print(
                f"    [eval] {name:16s} RAW_ONLY loss={raw_sum['loss']:.2f} safe={raw_sum['safe']:5.1f}% "
                f"in_spec={raw_sum['in_spec_pct']:5.1f}% tv={raw_sum['action_tv']:.3f} "
                f"({track.reason}) ({time.time()-t_s0:.1f}s)",
                flush=True,
            )
        del run_batches, ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ctl_cls = _make_controller(policy, device=device, amp=amp)
    classical = evaluate_classical_pathologies_m2(ctl_cls, device)
    return results, classical


def _archive_legacy_best_dev(
    meta: dict[str, Any],
    *,
    current_best_dev_id: str,
    migrated_at_iter: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Preserve historical `best_dev` records for audit whenever the dev scoring protocol changes."""
    history: list[dict[str, Any]] = [
        dict(item) for item in (meta.get("legacy_best_dev_history") or []) if isinstance(item, dict)
    ]
    raw_score = meta.get("best_dev")
    old_id = meta.get("best_dev_id")
    has_finite_score = isinstance(raw_score, (int, float)) and math.isfinite(raw_score) and float(raw_score) > -1e8
    if not has_finite_score:
        return history, False
    mismatched = (old_id != current_best_dev_id) or (float(raw_score) > DEV_VAL_SCORE_MAX + 1e-6)
    if not mismatched:
        return history, False
    entry = {
        "best_dev": round(float(raw_score), 4),
        "best_dev_id": old_id,
        "dev_protocol": meta.get("dev_protocol", "legacy"),
        "dev_val_steps": meta.get("dev_val_steps"),
        "iter": int(meta.get("iter", 0)),
        "migrated_at_iter": int(migrated_at_iter),
    }
    key = (entry["best_dev_id"], entry["best_dev"], entry["iter"])
    seen = {(h.get("best_dev_id"), h.get("best_dev"), h.get("iter")) for h in history}
    if key not in seen:
        history.append(entry)
    return history, True


def _read_last_metrics_phase(out_dir: Path, *, expected_iter: int) -> Optional[str]:
    """Fallback for pre-versioning checkpoints lacking `meta['in_phase2']`: inspect tail of `metrics.jsonl`."""
    mpath = out_dir / "metrics.jsonl"
    if expected_iter <= 0 or not mpath.exists():
        return None
    try:
        with mpath.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().decode("utf-8", errors="ignore").splitlines()
        for raw in reversed(lines):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if isinstance(row, dict) and int(row.get("iter", -1)) == int(expected_iter):
                phase = row.get("phase")
                return str(phase).upper() if phase is not None else None
    except (OSError, ValueError, TypeError):
        return None
    return None


def _resolve_initial_phase2(
    *,
    start_iter: int,
    reset_iter: bool,
    meta: dict[str, Any],
    best_anchor: float,
    phase2_min_iter: int,
    phase2_max_iter: int,
    tree_start_iter: int,
    phase2_score_thresh: float,
    metrics_last_phase: Optional[str] = None,
) -> tuple[bool, Optional[float]]:
    """Determine startup/resume Phase-2 state without letting a dev-scoring migration demote Phase 2."""
    if reset_iter:
        prev_p2 = False
        saved_ema = None
    else:
        prev_p2 = (
            bool(meta.get("in_phase2", False))
            or (str(meta.get("phase", "")).upper() == "P2")
            or (str(metrics_last_phase or "").upper() == "P2")
        )
        raw_ema = meta.get("pol_score_ema")
        saved_ema = float(raw_ema) if isinstance(raw_ema, (int, float)) and math.isfinite(raw_ema) else None

    in_p2 = bool(
        prev_p2
        or (int(start_iter) >= max(int(phase2_max_iter), int(tree_start_iter)))
        or (float(best_anchor) >= float(phase2_score_thresh) and int(start_iter) >= int(phase2_min_iter))
    )
    if saved_ema is not None:
        pol_ema: Optional[float] = saved_ema
    elif float(best_anchor) > -1e8:
        pol_ema = float(best_anchor)
    else:
        pol_ema = None
    return in_p2, pol_ema


def _resume_dev_selection_state(
    meta: dict[str, Any],
    *,
    best_dev_id: str,
    reset_best: bool,
    start_iter: int,
    out_dir: Path,
    select_by: str,
    dev_val_every: int,
    dev_val_steps: int,
    policy_template: nn.Module,
    device: torch.device,
    amp: bool,
    eval_ema: bool,
    sim_device: str,
    dev_val_cache: DevValCache,
    run_name: str,
    rescore_legacy_candidates: bool = True,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    unit_scale: float = 1.0,
    allow_cross_config: bool = True,
    verbose: bool = True,
) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Restore a same-version `best_dev` threshold or cleanly migrate across scoring versions.

    Cross-version scores are archived in `legacy_best_dev_history` and NEVER reused as selection
    thresholds. When legacy candidate checkpoints exist in `out_dir` and `rescore_legacy_candidates`
    is enabled, each unique `(arch, policy_cfg, weights)` candidate is constructed strictly from its
    own checkpoint `policy_cfg` (never copied from `policy_template`, which could silently alter
    non-persistent buffers like `lags`), re-scored on the new protocol, and disk-reload-verified
    from a temporary file before replacing `best_dev.pt` / `best.pt`.
    """
    legacy_history, had_legacy_mismatch = _archive_legacy_best_dev(
        meta,
        current_best_dev_id=best_dev_id,
        migrated_at_iter=start_iter,
    )
    if reset_best:
        return -1e9, legacy_history, []

    best_dev = resume_best(meta, "best_dev", best_dev_id)
    if best_dev > DEV_VAL_SCORE_MAX + 1e-6:
        print(
            f"[{run_name}] Ignoring out-of-range best_dev={best_dev:+.2f} (> {DEV_VAL_SCORE_MAX:.1f}) -> -1e9",
            flush=True,
        )
        best_dev = -1e9

    rescore_rows: list[dict[str, Any]] = []
    if best_dev > -1e8 or not had_legacy_mismatch or not rescore_legacy_candidates or dev_val_every <= 0:
        return best_dev, legacy_history, rescore_rows

    tmpl_arch_family, tmpl_arch, _, tmpl_cfg_sha = policy_identity_from_module(policy_template)

    cand_paths: list[Path] = [out_dir / "best_dev.pt"]
    if select_by == "dev":
        cand_paths.append(out_dir / "best.pt")
    loaded_cands: list[tuple[Path, dict[str, Any], dict[str, Any], Any, dict[str, Any]]] = []
    seen_candidate_keys: set[str] = set()
    for p in cand_paths:
        if not p.exists():
            continue
        try:
            cand_ck = torch.load(str(p), map_location="cpu", weights_only=False)
            cand_meta = dict(cand_ck.get("meta") or {})
            cand_factory, _, cand_receipt = build_ckpt_controller_factory(
                cand_ck,
                device=device,
                amp=amp,
                use_ema=bool(eval_ema),
                strict_ema=False,
                eval_source_hint=cand_meta.get("eval_source"),
                ckpt_label=str(p),
            )
        except Exception as exc:
            print(f"[{run_name}] Skipping legacy candidate {p.name} during dev rescore ({exc})", flush=True)
            continue

        if (not allow_cross_config) and (
            cand_receipt["arch_family"] != tmpl_arch_family
            or cand_receipt["policy_cfg_sha256"] != tmpl_cfg_sha
        ):
            print(
                f"[{run_name}] Rejecting incompatible legacy candidate {p.name} during dev rescore "
                f"(candidate={cand_receipt['arch_family']}:{cand_receipt['policy_cfg_sha256'][:12]} != "
                f"template={tmpl_arch_family}:{tmpl_cfg_sha[:12]}); preserving original file.",
                flush=True,
            )
            rescore_rows.append(
                {
                    "kind": "dev_val_rescore_rejected",
                    "reason": "incompatible_policy_cfg",
                    "model": run_name,
                    "source_ckpt": p.name,
                    "source_iter": int(cand_meta.get("iter", 0)),
                    "iter": int(start_iter),
                    "candidate_arch": cand_receipt["arch"],
                    "candidate_arch_family": cand_receipt["arch_family"],
                    "candidate_policy_cfg_sha256": cand_receipt["policy_cfg_sha256"],
                    "candidate_weight_source": cand_receipt["weight_source"],
                    "candidate_weight_sha256": cand_receipt["weight_sha256"],
                    "template_arch": tmpl_arch,
                    "template_arch_family": tmpl_arch_family,
                    "template_policy_cfg_sha256": tmpl_cfg_sha,
                }
            )
            del cand_factory
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        cand_key = str(cand_receipt["candidate_key"])
        if cand_key in seen_candidate_keys:
            del cand_factory
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        seen_candidate_keys.add(cand_key)
        loaded_cands.append((p, cand_ck, cand_meta, cand_factory, cand_receipt))
    if not loaded_cands:
        return -1e9, legacy_history, rescore_rows

    print(
        f"[{run_name}] Dev scoring protocol changed ({DEV_VAL_PROTOCOL}); re-scoring "
        f"{len(loaded_cands)} unique legacy candidate(s) on the new scale to reconstruct best_dev.",
        flush=True,
    )
    best_cand_ck: Optional[dict[str, Any]] = None
    best_cand_row: Optional[dict[str, Any]] = None
    best_cand_receipt: Optional[dict[str, Any]] = None
    for p, cand_ck, cand_meta, cand_factory, cand_receipt in loaded_cands:
        t0 = time.time()
        dv_res, dev_main = evaluate_dev_validation(
            cand_factory,
            device,
            steps=int(dev_val_steps),
            cache=dev_val_cache,
            specs=specs,
            unit_scale=unit_scale,
            sim_device=sim_device,
            verbose=verbose,
        )
        del cand_factory
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cand_hist, _ = _archive_legacy_best_dev(
            cand_meta,
            current_best_dev_id=best_dev_id,
            migrated_at_iter=start_iter,
        )
        merged_hist = list(legacy_history)
        seen_hist = {(h.get("best_dev_id"), h.get("best_dev"), h.get("iter")) for h in merged_hist}
        for h in cand_hist:
            hk = (h.get("best_dev_id"), h.get("best_dev"), h.get("iter"))
            if hk not in seen_hist:
                seen_hist.add(hk)
                merged_hist.append(h)
        legacy_history = merged_hist

        row = {
            "kind": "dev_val_rescore",
            "model": run_name,
            "source_ckpt": p.name,
            "source_iter": int(cand_meta.get("iter", 0)),
            "iter": int(start_iter),
            "dev_main": round(dev_main, 2),
            "best_dev": round(max(best_dev, dev_main), 2),
            "best_dev_id": best_dev_id,
            "dev_protocol": DEV_VAL_PROTOCOL,
            "dev_scoring": dev_val_scoring_spec(steps=int(dev_val_steps), specs=specs, unit_scale=unit_scale),
            "dev_val_steps": int(dev_val_steps),
            "arch": cand_receipt["arch"],
            "arch_family": cand_receipt["arch_family"],
            "policy_cfg_sha256": cand_receipt["policy_cfg_sha256"],
            "eval_source": cand_receipt["weight_source"],
            "weight_source": cand_receipt["weight_source"],
            "weight_sha256": cand_receipt["weight_sha256"],
            "fallback_from_missing_ema": cand_receipt["fallback_from_missing_ema"],
            "suites": dv_res,
            "dev_audit": copy.deepcopy(dev_val_cache.last_audit),
            "legacy_best_dev_history": legacy_history,
        }
        rescore_rows.append(row)
        print(
            f"*** [DEV-RESCORE {run_name} {p.name} (iter={row['source_iter']}) | {time.time()-t0:.1f}s] "
            f"dev_main={dev_main:+.2f} (legacy={cand_meta.get('best_dev')}, "
            f"src={cand_receipt['weight_source']}, cfg={cand_receipt['policy_cfg_sha256'][:10]})",
            flush=True,
        )
        if dev_main > best_dev:
            best_dev = dev_main
            best_cand_ck = cand_ck
            best_cand_row = row
            best_cand_receipt = cand_receipt

    if best_cand_ck is not None and best_cand_row is not None and best_cand_receipt is not None:
        updated_meta = dict(best_cand_ck.get("meta") or {})
        updated_meta.update(
            {
                "dev_main": best_cand_row["dev_main"],
                "best_dev": round(best_dev, 2),
                "best_dev_id": best_dev_id,
                "dev_protocol": DEV_VAL_PROTOCOL,
                "dev_scoring": best_cand_row["dev_scoring"],
                "dev_val_steps": int(dev_val_steps),
                "arch": best_cand_receipt["arch"],
                "arch_family": best_cand_receipt["arch_family"],
                "policy_cfg_sha256": best_cand_receipt["policy_cfg_sha256"],
                "eval_source": best_cand_receipt["weight_source"],
                "weight_source": best_cand_receipt["weight_source"],
                "weight_sha256": best_cand_receipt["weight_sha256"],
                "suites": best_cand_row["suites"],
                "dev_audit": best_cand_row["dev_audit"],
                "legacy_best_dev_history": legacy_history,
            }
        )
        best_cand_ck["meta"] = updated_meta
        targets = [out_dir / "best_dev.pt"] + ([out_dir / "best.pt"] if select_by == "dev" else [])

        # Write to a temporary path and verify by reloading through the public file rescore path
        # BEFORE replacing the live checkpoint file(s), guaranteeing persisted config + weights + per-unit losses match.
        verify_tmp = targets[0].with_suffix(".pt.rescore.tmp")
        torch.save(best_cand_ck, str(verify_tmp))
        try:
            verify_use_ema = best_cand_receipt["weight_source"] == "policy_ema"
            verify_rep = rescore_checkpoint_paths(
                [verify_tmp],
                device,
                steps=int(dev_val_steps),
                cache=dev_val_cache,
                specs=specs,
                unit_scale=unit_scale,
                sim_device=sim_device,
                amp=amp,
                use_ema=verify_use_ema,
                strict_ema=verify_use_ema,
                verbose=False,
            )
            vc = verify_rep["candidates"][0]
            if (
                vc.get("arch_family") != best_cand_receipt["arch_family"]
                or vc.get("policy_cfg_sha256") != best_cand_receipt["policy_cfg_sha256"]
                or vc.get("weight_source") != best_cand_receipt["weight_source"]
                or vc.get("weight_sha256") != best_cand_receipt["weight_sha256"]
            ):
                raise RuntimeError(
                    "Reload verification receipt mismatch on migrated checkpoint: "
                    f"got {(vc.get('arch_family'), vc.get('policy_cfg_sha256'), vc.get('weight_source'), vc.get('weight_sha256'))} "
                    f"!= expected {(best_cand_receipt['arch_family'], best_cand_receipt['policy_cfg_sha256'], best_cand_receipt['weight_source'], best_cand_receipt['weight_sha256'])}"
                )
            exp_tracks = best_cand_row["dev_audit"]["tracks"]
            got_tracks = vc["audit"]["tracks"]
            for tr_name, tr_exp in exp_tracks.items():
                tr_got = got_tracks[tr_name]
                if tr_got["batch_sha256"] != tr_exp["batch_sha256"]:
                    raise RuntimeError(f"Reload verification batch_sha256 mismatch on track {tr_name}")
                got_losses = tr_got["candidate_losses"]
                exp_losses = tr_exp["candidate_losses"]
                if len(got_losses) != len(exp_losses) or not all(
                    math.isclose(float(g), float(e), rel_tol=1e-5, abs_tol=1e-5)
                    for g, e in zip(got_losses, exp_losses)
                ):
                    raise RuntimeError(
                        f"Reload verification per-unit loss mismatch on track {tr_name}: "
                        f"reloaded={got_losses} vs scored={exp_losses}"
                    )
        except Exception:
            verify_tmp.unlink(missing_ok=True)
            raise

        verify_tmp.replace(targets[0])
        for dst in targets[1:]:
            tmp = dst.with_suffix(".pt.rescore.tmp")
            torch.save(best_cand_ck, str(tmp))
            tmp.replace(dst)
    return best_dev, legacy_history, rescore_rows


# ==============================================================================
# 4. Main Training Loop (`AIO M.2`)
# ==============================================================================
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AIO M.2 OmniPlan Universal APC Trainer")
    ap.add_argument("--name", type=str, default="AIO M.2.36M.OmniPlan")
    ap.add_argument("--arch", type=str, default="m2", choices=["m2", "m3"])
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--refs-dir", type=str, default="/mnt/d/aiogym2-runs/h5_bench_v2/refs")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-pair", type=int, default=48)
    ap.add_argument("--plan-iters", type=int, default=3)
    ap.add_argument("--sizes", type=str, default="4x2:0.08,8x4:0.10,12x5:0.24,16x7:0.12,24x10:0.22,48x20:0.24")
    ap.add_argument("--batch-4", type=int, default=48)
    ap.add_argument("--batch-12", type=int, default=48)
    ap.add_argument("--batch-24", type=int, default=24)
    ap.add_argument("--batch-48", type=int, default=12)
    ap.add_argument("--mb-4", type=int, default=16)
    ap.add_argument("--mb-12", type=int, default=12)
    ap.add_argument("--mb-24", type=int, default=4)
    ap.add_argument("--mb-48", type=int, default=2)
    ap.add_argument("--tb-4", type=int, default=16)
    ap.add_argument("--tb-12", type=int, default=16)
    ap.add_argument("--tb-24", type=int, default=8)
    ap.add_argument("--tb-48", type=int, default=4)
    ap.add_argument("--mech-prob", type=float, default=0.24)
    ap.add_argument("--mech-batch", type=int, default=12)
    ap.add_argument("--mech-sizes", type=str, default="12x5:0.65,24x10:0.20,48x20:0.15")
    ap.add_argument("--mech-drift-prob", type=float, default=0.55)
    ap.add_argument("--unpaired", type=float, default=0.22)
    ap.add_argument("--pair-drop-prob", type=float, default=0.25)
    ap.add_argument("--faults", type=float, default=0.30)
    ap.add_argument("--stock-p", type=float, default=0.35)
    ap.add_argument("--iz-p", type=float, default=0.45)
    ap.add_argument("--carry-prob", type=float, default=0.20)
    ap.add_argument("--carry-steps", type=int, default=48)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--long-steps", type=int, default=720)
    ap.add_argument("--long-rollout-prob", type=float, default=0.65)
    ap.add_argument("--chunk-len", type=int, default=128)
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--relinearize-every", type=int, default=48)
    ap.add_argument("--calm-sync-every", type=int, default=32)
    ap.add_argument("--move-suppression", type=float, default=0.90)
    ap.add_argument("--damped-move-suppression", type=float, default=2.80)
    ap.add_argument("--n-forks", type=int, default=3)
    ap.add_argument("--fork-batch-4", type=int, default=10)
    ap.add_argument("--fork-batch-12", type=int, default=8)
    ap.add_argument("--fork-batch-24", type=int, default=4)
    ap.add_argument("--fork-batch-48", type=int, default=2)
    ap.add_argument("--fork-k", type=int, default=8)
    ap.add_argument("--fork-horizon", type=int, default=224)
    ap.add_argument("--fork-horizon-48", type=int, default=192)
    ap.add_argument("--tail-mask-steps", type=int, default=64)
    ap.add_argument("--tree-start-iter", type=int, default=25)
    ap.add_argument("--tree-every", type=int, default=1)
    ap.add_argument("--cuda-sync-every", type=int, default=8)
    ap.add_argument("--max-branch-chunk", type=int, default=0)
    ap.add_argument("--wddm-yield-ms", type=float, default=0.0)
    ap.add_argument("--sim-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--sync-layers", action="store_true", default=False)
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--oracle-coef", type=float, default=1.0)
    ap.add_argument("--oracle-floor", type=float, default=0.22)
    ap.add_argument("--oracle-decay-iters", type=int, default=500)
    ap.add_argument("--world-coef", type=float, default=0.50)
    ap.add_argument("--plan-coef", type=float, default=0.80)
    ap.add_argument("--tr-coef", type=float, default=0.16)
    ap.add_argument("--ppo-coef", type=float, default=0.45)
    ap.add_argument("--awr-coef", type=float, default=0.65)
    ap.add_argument("--kl-coef", type=float, default=0.22)
    ap.add_argument("--target-std", type=float, default=0.15)
    ap.add_argument("--std-anchor-coef", type=float, default=0.06)
    ap.add_argument("--base-noise-scale", type=float, default=0.25)
    ap.add_argument("--rl-lr-mult", type=float, default=0.45)
    ap.add_argument("--kl-stop", type=float, default=0.05)
    ap.add_argument("--blind-dag-start", type=int, default=40)
    ap.add_argument("--blind-dag-mult", type=float, default=0.50)
    ap.add_argument("--blind-probe-std", type=float, default=0.22)
    ap.add_argument("--tail-weight-max", type=float, default=4.0)
    ap.add_argument("--replay-priority", type=float, default=1.5)
    ap.add_argument("--base-steps", type=int, default=6)
    ap.add_argument("--rl-epochs", type=int, default=2)
    ap.add_argument("--replay-cap", type=int, default=14)
    ap.add_argument("--tau-ema", type=float, default=0.025)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--opt", type=str, default="muon", choices=["muon", "adamw"])
    ap.add_argument("--muon-lr-mult", type=float, default=3.5)
    ap.add_argument("--routing-lr-mult", type=float, default=6.0)
    ap.add_argument("--lr-min-frac", type=float, default=0.10)
    ap.add_argument("--lr-decay-iters", type=int, default=1600)
    ap.add_argument("--warmup-iters", type=int, default=20)
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--max-iters", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--dev-val-every", type=int, default=0, help="Run zero-leakage dev-split validation every N iters (0 disables).")
    ap.add_argument("--dev-val-steps", type=int, default=360, help="Horizon steps per dev-val track.")
    ap.add_argument("--select-by", type=str, default="bench", choices=["bench", "dev"], help="Which split selects best.pt ('dev' prevents adaptive overfitting to frozen AIOGym Bench).")
    ap.add_argument("--eval-full", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-ema", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--quiet-hours", type=str, default="")
    ap.add_argument("--quiet-eval-margin-min", type=float, default=20.0)
    ap.add_argument("--resume-from-ema", action="store_true", default=False)
    ap.add_argument("--reset-iter", action="store_true", default=False)
    ap.add_argument("--reset-best", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=20261301)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--prefetch-workers", type=int, default=3)
    # Two-Phase Turbo Engine (100x effective efficiency: fast high-UTD P1 foundation -> surgical P2 Tree-RL!)
    ap.add_argument("--phase1-base-steps", type=int, default=14)
    ap.add_argument("--phase1-oracle-prob", type=float, default=0.45)
    ap.add_argument("--phase1-prbs-prob", type=float, default=0.15)
    ap.add_argument("--phase2-min-iter", type=int, default=40)
    ap.add_argument("--phase2-max-iter", type=int, default=160)
    ap.add_argument("--phase2-score-thresh", type=float, default=35.0)
    ap.add_argument("--skip-easy-tree-thresh", type=float, default=88.0)
    ap.add_argument("--no-turbo-oracle-skip-pol", dest="turbo_oracle_skip_pol", action="store_false", default=True)
    ap.add_argument("--no-active-branches-only", dest="active_branches_only", action="store_false", default=True)
    ap.add_argument(
        "--no-rescore-legacy-dev",
        dest="rescore_legacy_dev",
        action="store_false",
        default=True,
        help="Disable automatic re-scoring of local best_dev.pt/best.pt when migrating across dev-val scoring versions.",
    )
    ap.add_argument(
        "--allow-unselectable-bench",
        action="store_true",
        default=False,
        help="Continue training for monitoring even if frozen bench inputs cannot produce a complete selectable best.pt.",
    )
    args = ap.parse_args(argv)
    if args.eval_every < 0:
        ap.error("--eval-every must be non-negative")
    if args.select_by == "dev" and (args.dev_val_every <= 0 or args.dev_val_steps <= 0):
        ap.error("--select-by dev requires positive --dev-val-every and --dev-val-steps")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 19)
    assert_zero_leakage(seed=None)

    net_cls = AIOM3Net if str(args.arch).lower() == "m3" else AIOM2Net
    save_fn = save_aio_m3_ckpt if str(args.arch).lower() == "m3" else save_aio_m2_ckpt
    policy = net_cls(
        d=args.d, n_layers=args.layers, n_heads=args.heads, d_pair=args.d_pair, n_plan_iters=args.plan_iters
    ).to(device)
    policy_ema = copy.deepcopy(policy).to(device)
    for p in policy_ema.parameters():
        p.requires_grad_(False)
    aux = AuxWorldHeadsM2(d=args.d, d_pair_in=args.d_pair).to(device)
    opt = build_muon_adamw_m2(
        policy, aux, lr=args.lr, muon_lr_mult=args.muon_lr_mult, routing_lr_mult=args.routing_lr_mult, opt_kind=args.opt
    )

    eval_suites = FULL_8TRACK_SUITES_720 if args.eval_full else DEFAULT_CANARY_SUITES_720
    eval_cache: dict[str, Any] = {}
    bench_preflight: Optional[dict[str, Any]] = None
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
            select_by=str(args.select_by),
            run_name=str(args.name),
            allow_unselectable=bool(args.allow_unselectable_bench),
        )
    best_main_id = None
    dev_device = "cpu" if args.sim_device == "cpu" else device.type
    dev_scoring_cfg = dev_val_scoring_spec(steps=int(args.dev_val_steps), specs=DEV_VAL_SPECS)
    best_dev_id = dev_eval_id(
        steps=int(args.dev_val_steps),
        specs=DEV_VAL_SPECS,
        sim_device=dev_device,
        eval_device=device.type,
        amp=bool(args.amp),
    )
    start_iter = 0
    best_main = -1e9
    best_dev = -1e9
    total_env_steps = 0
    meta_r: dict[str, Any] = {}
    legacy_best_dev_history: list[dict[str, Any]] = []
    dev_val_cache = DevValCache(steps=int(args.dev_val_steps))
    rescore_rows: list[dict[str, Any]] = []
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        pol_src = ck.get("policy_ema", ck["policy"]) if args.resume_from_ema else ck["policy"]
        ema_src = ck.get("policy_ema", ck["policy"])
        policy.load_state_dict(pol_src, strict=True)
        policy_ema.load_state_dict(ema_src, strict=True)
        if "aux" in ck:
            aux.load_state_dict(ck["aux"])
        if "opt" in ck and not args.resume_from_ema:
            saved_mults = [pg.get("lr_mult", 1.0) for pg in opt.param_groups]
            try:
                opt.load_state_dict(ck["opt"])
                for pg, mult in zip(opt.param_groups, saved_mults):
                    pg["lr_mult"] = mult
            except ValueError as exc:
                print(f"[{args.name}] Optimizer group layout changed ({exc}); starting fresh opt state.", flush=True)
        meta_r = dict(ck.get("meta") or {})
        start_iter = 0 if args.reset_iter else int(meta_r.get("iter", 0))
        if not args.reset_best and args.eval_every > 0:
            best_main_id = bench_eval_id(Path(args.refs_dir), eval_suites)
            best_main = resume_best(meta_r, "best_main", best_main_id)
        best_dev, legacy_best_dev_history, rescore_rows = _resume_dev_selection_state(
            meta_r,
            best_dev_id=best_dev_id,
            reset_best=bool(args.reset_best),
            start_iter=start_iter,
            out_dir=out_dir,
            select_by=str(args.select_by),
            dev_val_every=int(args.dev_val_every),
            dev_val_steps=int(args.dev_val_steps),
            policy_template=policy,
            device=device,
            amp=bool(args.amp),
            eval_ema=bool(args.eval_ema),
            sim_device=str(args.sim_device),
            dev_val_cache=dev_val_cache,
            run_name=str(args.name),
            rescore_legacy_candidates=bool(args.rescore_legacy_dev),
            verbose=True,
        )
        total_env_steps = 0 if args.reset_iter else int(meta_r.get("env_steps", 0))
        print(
            f"[{args.name}] Resumed {args.resume} iter={start_iter} best_main={best_main:+.2f} "
            f"best_dev={best_dev:+.2f} ({DEV_VAL_PROTOCOL}) select_by={args.select_by}",
            flush=True,
        )

    n_pol = sum(p.numel() for p in policy.parameters())
    n_aux = sum(p.numel() for p in aux.parameters())
    print(
        f"[{args.name}] device={device} | policy={n_pol/1e6:.2f}M (pure neural, 0 formulas, R={args.plan_iters}) | "
        f"aux={n_aux/1e6:.2f}M | B={args.batch_4}/{args.batch_12}/{args.batch_24}/{args.batch_48} mech={args.mech_batch}({'CPU' if args.sim_device == 'cpu' else str(device).upper()}) | "
        f"tree K={args.fork_k} H={args.fork_horizon}/{args.fork_horizon_48} tail_mask={args.tail_mask_steps} | "
        f"{args.opt} lr={args.lr} | quiet='{args.quiet_hours}' | out={out_dir}",
        flush=True,
    )

    size_weights = parse_size_weights_m2(args.sizes)
    mech_size_weights = parse_size_weights_m2(args.mech_sizes)
    batch_by_size = {(4, 2): args.batch_4, (12, 5): args.batch_12, (24, 10): args.batch_24, (48, 20): args.batch_48}
    mb_by_ncv = {4: args.mb_4, 12: args.mb_12, 24: args.mb_24, 48: args.mb_48}
    tb_by_ncv = {4: args.tb_4, 12: args.tb_12, 24: args.tb_24, 48: args.tb_48}
    fb_by_ncv = {4: args.fork_batch_4, 12: args.fork_batch_12, 24: args.fork_batch_24, 48: args.fork_batch_48}

    factory = OmniPathologyEnvFactory(
        size_weights=size_weights,
        batch_by_size=batch_by_size,
        mech_prob=args.mech_prob,
        mech_batch=args.mech_batch,
        mech_size_weights=mech_size_weights,
        mech_fams_per_batch=3,
        mech_drift_prob=args.mech_drift_prob,
        unpaired_prob=args.unpaired,
        faults_prob=args.faults,
        stock_p=args.stock_p,
        iz_p=args.iz_p,
        base_seed=args.seed + start_iter * 23,
    )
    prefetch = AsyncPathologyPrefetcher(factory, workers=args.prefetch_workers, maxsize=6).start()
    replay: deque[dict[str, Any]] = deque(maxlen=args.replay_cap)
    metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    eval_f = (out_dir / "eval_history.jsonl").open("a", encoding="utf-8")
    for rs_row in rescore_rows:
        eval_f.write(json.dumps(rs_row) + "\n")
    if rescore_rows:
        eval_f.flush()
    t_start = time.time()
    best_anchor = best_dev if args.select_by == "dev" else best_main
    metrics_last_phase = None if args.reset_iter else _read_last_metrics_phase(out_dir, expected_iter=start_iter)
    in_phase2, pol_score_ema = _resolve_initial_phase2(
        start_iter=start_iter,
        reset_iter=bool(args.reset_iter),
        meta=meta_r,
        best_anchor=best_anchor,
        phase2_min_iter=int(args.phase2_min_iter),
        phase2_max_iter=int(args.phase2_max_iter),
        tree_start_iter=int(args.tree_start_iter),
        phase2_score_thresh=float(args.phase2_score_thresh),
        metrics_last_phase=metrics_last_phase,
    )
    bucket_ema: dict[str, float] = {}
    total_grad_steps = 0
    prev_ncv: Optional[int] = None
    trim_frac = 0.58 if args.wddm_yield_ms > 0.0 else 0.75

    try:
        for it in range(start_iter + 1, start_iter + args.max_iters + 1):
            _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=120.0)
            if (time.time() - t_start) / 3600.0 >= args.hours:
                print(f"[{args.name}] Reached budget {args.hours}h at iter {it-1}, stopping cleanly.", flush=True)
                break

            if args.warmup_iters > 0 and it <= args.warmup_iters:
                lr_cur = float(args.lr) * (0.15 + 0.85 * float(it) / float(args.warmup_iters))
            else:
                lr_cur = _cosine_lr(args.lr, it, args.warmup_iters, args.lr_decay_iters, args.lr_min_frac)
            _set_opt_lr(opt, lr_cur)

            # Automatic Phase 1 (Turbo High-UTD Foundation + DAgger) -> Phase 2 (Turbo Surgical Tree-RL) handoff!
            eff_p2_min = max(int(args.phase2_min_iter), int(args.tree_start_iter), int(args.warmup_iters) + 1)
            if not in_phase2:
                score_ready = (pol_score_ema is not None) and (pol_score_ema >= float(args.phase2_score_thresh))
                if (it >= eff_p2_min and score_ready) or (it >= max(eff_p2_min, int(args.phase2_max_iter))):
                    in_phase2 = True
                    policy_ema.load_state_dict(policy.state_dict())
                    print(
                        f"*** [{args.name} it={it}] AUTO-HANDOFF Phase 1 -> Phase 2 (Surgical Tree-RL) "
                        f"| pol_score_ema={pol_score_ema if pol_score_ema is not None else float('nan'):+.1f} | synced policy_ema ***",
                        flush=True,
                    )

            ready = prefetch.get()
            in_warmup = it <= args.warmup_iters
            u = float(torch.rand(1, generator=rng).item())
            if not in_phase2:
                # Phase 1 Turbo: fast zero-policy exact cuFFT Oracle + on-policy DAgger + PRBS (zero premature Tree-RL!)
                p_orc = float(args.phase1_oracle_prob)
                p_prbs = float(args.phase1_prbs_prob)
                mode = "oracle_noisy" if u < p_orc else ("prbs" if u < (p_orc + p_prbs) else "policy")
                orc_w = float(args.oracle_coef)
            else:
                mode = "oracle_noisy" if u < 0.10 else ("prbs" if u < 0.16 else "policy")
                prog = min(1.0, float(max(0, it - eff_p2_min)) / float(max(1, args.oracle_decay_iters)))
                orc_w = float(args.oracle_floor) + (float(args.oracle_coef) - float(args.oracle_floor)) * 0.5 * (
                    1.0 + math.cos(math.pi * prog)
                )

            use_long = (
                in_phase2
                and mode == "policy"
                and args.long_rollout_prob > 0.0
                and args.long_steps > args.steps
                and float(torch.rand(1, generator=rng).item()) < args.long_rollout_prob
            )
            roll_steps = int(args.long_steps) if use_long else int(args.steps)
            do_tree = in_phase2 and mode == "policy" and (it % max(1, args.tree_every) == 0) and args.n_forks > 0
            f_batch = _tier_lookup(ready.batch.ncv, fb_by_ncv, args.fork_batch_12)
            do_carry = (
                (not in_warmup)
                and (not do_tree)
                and (mode in ("policy", "oracle_noisy"))
                and (float(args.carry_prob) > 0.0)
                and (int(args.carry_steps) > 0)
                and (float(torch.rand(1, generator=rng).item()) < float(args.carry_prob))
            )

            ep = collect_base_and_tree_m2(
                ready,
                policy,
                steps=roll_steps,
                device=device,
                amp=args.amp,
                mode=mode,
                blind_probe_steps=args.blind_dag_start,
                blind_probe_std=args.blind_probe_std,
                base_noise_scale=args.base_noise_scale,
                pair_drop_prob=args.pair_drop_prob,
                replan_every=args.replan_every,
                relinearize_every=args.relinearize_every,
                calm_sync_every=args.calm_sync_every,
                move_suppression=args.move_suppression,
                damped_move_suppression=args.damped_move_suppression,
                carry_switch_steps=(int(args.carry_steps) if do_carry else 0),
                do_tree=do_tree,
                n_forks=args.n_forks,
                fork_batch=f_batch,
                fork_k=args.fork_k,
                fork_horizon=args.fork_horizon,
                fork_horizon_48=args.fork_horizon_48,
                tail_mask_steps=args.tail_mask_steps,
                gamma=args.gamma,
                cuda_sync_every=args.cuda_sync_every,
                wddm_yield_ms=args.wddm_yield_ms,
                sim_device=args.sim_device,
                turbo_oracle_skip_pol=args.turbo_oracle_skip_pol,
                skip_easy_tree_thresh=args.skip_easy_tree_thresh,
                rng=rng,
            )
            if mode == "policy":
                sc_now = float(ep["ep_score_est"])
                pol_score_ema = sc_now if pol_score_ema is None else (0.75 * pol_score_ema + 0.25 * sc_now)
                bname = _bucket_name_m2(ep["ncv"], ep["is_mech"])
                bucket_ema[bname] = sc_now if bname not in bucket_ema else (0.75 * bucket_ema[bname] + 0.25 * sc_now)
            iter_steps = ep["B"] * ep["T"] + int(ep["tree_env_steps"])
            total_env_steps += iter_steps
            replay.append(ep)
            if device.type == "cuda" and ep["ncv"] >= 24:
                _maybe_trim_cuda_cache(device, frac=trim_frac)

            t_u0 = time.time()
            rl_stats: list[dict[str, float]] = []
            if ep["tree_records"] and args.rl_epochs > 0:
                _set_opt_lr(opt, lr_cur * float(args.rl_lr_mult))
                for ep_idx in range(args.rl_epochs):
                    st_r = train_tree_rl_step_m2(
                        policy,
                        policy_ema,
                        opt,
                        ep,
                        ep["tree_records"],
                        micro_units=1,
                        ppo_coef=args.ppo_coef,
                        awr_coef=args.awr_coef,
                        kl_coef=args.kl_coef,
                        target_std=args.target_std,
                        std_anchor_coef=args.std_anchor_coef,
                        snap_old_lp=(ep_idx == 0),
                        max_branch_chunk=(args.max_branch_chunk if args.max_branch_chunk > 0 else None),
                        active_branches_only=args.active_branches_only,
                        cache_ema=True,
                        wddm_yield_ms=args.wddm_yield_ms,
                        sync_layers=args.sync_layers,
                        amp=args.amp,
                        device=device,
                    )
                    rl_stats.append(st_r)
                    total_grad_steps += 1
                    if ep_idx > 0 and st_r.get("approx_kl", 0.0) > float(args.kl_stop):
                        break
                for rec_r in ep["tree_records"]:
                    rec_r.pop("_ema_cache", None)
                _set_opt_lr(opt, lr_cur)
                ep["tree_records"] = []

            eff_base_steps = int(args.phase1_base_steps) if (not in_phase2) else int(args.base_steps)
            eff_tr_coef = float(args.tr_coef) if in_phase2 else 0.0
            base_stats: list[dict[str, float]] = []
            for bi in range(eff_base_steps):
                ep_b = replay[-1] if bi == 0 else _sample_replay_v3(replay, args.replay_priority, rng=rng)
                mb = _tier_lookup(ep_b["ncv"], mb_by_ncv, args.mb_12)
                tb = _tier_lookup(ep_b["ncv"], tb_by_ncv, args.tb_12)
                st_b = train_base_step_m2(
                    policy,
                    policy_ema,
                    aux,
                    opt,
                    ep_b,
                    chunk_len=args.chunk_len,
                    micro_batch=mb,
                    train_batch=(tb if tb > 0 else None),
                    oracle_coef=orc_w,
                    world_coef=args.world_coef,
                    tr_coef=eff_tr_coef,
                    plan_coef=args.plan_coef,
                    blind_dag_start=args.blind_dag_start,
                    blind_dag_mult=args.blind_dag_mult,
                    tail_weight_max=args.tail_weight_max,
                    amp=args.amp,
                    device=device,
                    wddm_yield_ms=args.wddm_yield_ms,
                    sync_layers=args.sync_layers,
                )
                base_stats.append(st_b)
                total_grad_steps += 1
                if args.wddm_yield_ms > 0.0:
                    _maybe_trim_cuda_cache(device, frac=0.62)

            soft_update(policy, policy_ema, args.tau_ema if in_phase2 else 0.10)
            if args.warmup_iters > 0 and it == args.warmup_iters:
                policy_ema.load_state_dict(policy.state_dict())
            dim_jump_large = (prev_ncv is not None) and (ep["ncv"] != prev_ncv) and (max(prev_ncv, ep["ncv"]) >= 24)
            _maybe_trim_cuda_cache(
                device,
                frac=trim_frac,
                force=bool(args.wddm_yield_ms > 0.0 and dim_jump_large),
            )
            prev_ncv = int(ep["ncv"])
            dt_upd = time.time() - t_u0

            def _avg(lst: list[dict[str, float]], key: str) -> float:
                vals = [x[key] for x in lst if key in x and math.isfinite(x[key])]
                return float(np.mean(vals)) if vals else float("nan")

            dt_tot = max(1e-3, ep["dt_base"] + ep["dt_tree"] + dt_upd)
            gs_per_min = 60.0 * float(len(base_stats) + len(rl_stats)) / dt_tot
            row = {
                "model": args.name,
                "phase": "P2" if in_phase2 else "P1",
                "iter": it,
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                "env_steps": total_env_steps,
                "grad_steps": total_grad_steps,
                "gs_per_min": round(gs_per_min, 1),
                "steps_per_s": round(iter_steps / dt_tot, 1),
                "mode": mode,
                "dims": f"{ep['ncv']}x{ep['nmv']}",
                "mech": ep["is_mech"],
                "switch_k": int(ep.get("switch_k", 0)),
                "bucket_ema": {bk: round(bv, 1) for bk, bv in sorted(bucket_ema.items())},
                "ep_loss": round(ep["ep_loss"], 3),
                "ep_score_est": round(ep["ep_score_est"], 2),
                "ep_p10": round(float(torch.quantile(ep["unit_score"], 0.10).item()), 1),
                "trip": round(ep["trip_rate"], 3),
                "orc_gap": round(ep["oracle_gap"], 3) if math.isfinite(ep["oracle_gap"]) else None,
                "win_rate": round(ep["tree_win_rate"], 3) if math.isfinite(ep["tree_win_rate"]) else None,
                "l_orc": round(_avg(base_stats, "l_orc"), 4),
                "l_world": round(_avg(base_stats, "l_world"), 4),
                "l_sprof": round(_avg(base_stats, "l_sprof"), 4),
                "l_rhp": round(_avg(base_stats, "l_rhp"), 4),
                "l_ppo": round(_avg(rl_stats, "l_ppo"), 4) if rl_stats else None,
                "l_awr": round(_avg(rl_stats, "l_awr"), 4) if rl_stats else None,
                "l_kl": round(_avg(rl_stats, "l_kl"), 4) if rl_stats else None,
                "unpub_sgn": round(_avg(base_stats, "unpub_sgn"), 3),
                "blind_sgn": round(_avg(base_stats, "blind_sgn"), 3),
                "logk_mae": round(_avg(base_stats, "logk_mae"), 3),
                "infl_mae": round(_avg(base_stats, "infl_mae"), 3),
                "rms": round(_avg(base_stats, "act_rms"), 3),
                "std": round(_avg(base_stats, "std_mean"), 3),
                "orc_w": round(orc_w, 3),
                "lr": round(lr_cur, 7),
                "dt_base": round(ep["dt_base"], 2),
                "dt_tree": round(ep["dt_tree"], 2),
                "dt_upd": round(dt_upd, 2),
                "t_row": round(dt_tot, 2),
            }
            metrics_f.write(json.dumps(row) + "\n")
            metrics_f.flush()

            if it == start_iter + 1 or it % 5 == 0:
                rl_str = (
                    f"RL: ppo={row['l_ppo']:+.3f} awr={row['l_awr']:.3f} win={row['win_rate']:.2f} gap={row['orc_gap']:.2f}"
                    if row["l_ppo"] is not None
                    else f"RL: {row['phase']}"
                )
                print(
                    f"[{args.name} {row['phase']} it {it:4d} | {row['elapsed_min']:5.1f}m | {total_env_steps/1e6:5.2f}M ({row['steps_per_s']:5.0f}/s, {row['gs_per_min']:4.1f}gs/m) | "
                    f"{row['dims']:5s}{'*' if row['mech'] else ' '} {mode:12s}] "
                    f"sc~{row['ep_score_est']:+5.1f}(p10={row['ep_p10']:+5.1f}) tr={row['trip']:.2f} | "
                    f"orc={row['l_orc']:.3f} sp={row['l_sprof']:.3f} rhp={row['l_rhp']:.3f} {rl_str} | "
                    f"ID: unp={row['unpub_sgn']:.2f} bld={row['blind_sgn']:.2f} km={row['logk_mae']:.2f} inf={row['infl_mae']:.2f} | "
                    f"rms={row['rms']:.2f} ({row['dt_base']:.0f}+{row['dt_tree']:.0f}+{row['dt_upd']:.0f}s)",
                    flush=True,
                )

            is_dev_val_iter = (args.dev_val_every > 0) and (it % args.dev_val_every == 0)
            is_eval_iter = (args.eval_every > 0) and ((it % args.eval_every == 0) or (args.warmup_iters > 0 and it == args.warmup_iters))
            if args.save_every > 0 and (it % args.save_every == 0) and not is_eval_iter and not is_dev_val_iter:
                save_fn(
                    str(out_dir / "last.pt"),
                    policy,
                    aux,
                    policy_ema=policy_ema,
                    opt=opt,
                    meta={
                        "model": args.name,
                        "phase": "P2" if in_phase2 else "P1",
                        "in_phase2": bool(in_phase2),
                        "pol_score_ema": round(pol_score_ema, 2) if pol_score_ema is not None else None,
                        "iter": it,
                        "elapsed_min": row["elapsed_min"],
                        "env_steps": total_env_steps,
                        "best_main": round(best_main, 2) if best_main > -1e8 else -1e9,
                        "best_main_id": best_main_id,
                        "best_dev": round(best_dev, 2) if best_dev > -1e8 else -1e9,
                        "best_dev_id": best_dev_id,
                        "dev_protocol": DEV_VAL_PROTOCOL,
                        "dev_scoring": dev_scoring_cfg,
                        "dev_val_steps": args.dev_val_steps,
                        "legacy_best_dev_history": legacy_best_dev_history,
                    },
                )

            if is_dev_val_iter:
                _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=max(180.0, float(args.quiet_eval_margin_min) * 30.0))
                t_dv0 = time.time()
                use_ema_dv = bool(args.eval_ema and it > args.warmup_iters)
                dv_pol = policy_ema if use_ema_dv else policy
                dv_pol.eval()
                dv_res, dev_main = evaluate_dev_validation(
                    lambda: _make_controller(dv_pol, device=device, amp=args.amp),
                    device,
                    steps=int(args.dev_val_steps),
                    cache=dev_val_cache,
                    sim_device=args.sim_device,
                    verbose=True,
                )
                dt_dv = time.time() - t_dv0
                is_new_best_dev = dev_main > best_dev
                if is_new_best_dev:
                    best_dev = dev_main
                dv_row = {
                    "kind": "dev_val",
                    "model": args.name,
                    "phase": "P2" if in_phase2 else "P1",
                    "in_phase2": bool(in_phase2),
                    "pol_score_ema": round(pol_score_ema, 2) if pol_score_ema is not None else None,
                    "iter": it,
                    "elapsed_min": row["elapsed_min"],
                    "env_steps": total_env_steps,
                    "dev_main": round(dev_main, 2),
                    "best_dev": round(best_dev, 2),
                    "best_dev_id": best_dev_id,
                    "dev_protocol": DEV_VAL_PROTOCOL,
                    "dev_scoring": dev_scoring_cfg,
                    "dev_val_steps": args.dev_val_steps,
                    "best_main": round(best_main, 2) if best_main > -1e8 else -1e9,
                    "best_main_id": best_main_id,
                    "eval_source": "policy_ema" if use_ema_dv else "policy",
                    "lr": round(lr_cur, 7),
                    "suites": dv_res,
                    "dev_audit": copy.deepcopy(dev_val_cache.last_audit),
                    "legacy_best_dev_history": legacy_best_dev_history,
                }
                eval_f.write(json.dumps(dv_row) + "\n")
                eval_f.flush()
                dv_sum = " | ".join(f"{k}={v['score']:+.1f}(m{v['med']:+.0f},s{v['safe']:.0f}%)" for k, v in dv_res.items())
                print(
                    f"*** [DEV-VAL {args.name} it={it}{' EMA' if use_ema_dv else ''} | {row['elapsed_min']:.1f}m | {dt_dv:.1f}s] "
                    f"dev_main={dev_main:+.2f} | {dv_sum}",
                    flush=True,
                )
                save_fn(str(out_dir / "last.pt"), policy, aux, policy_ema=policy_ema, opt=opt, meta=dv_row)
                if is_new_best_dev:
                    save_fn(str(out_dir / "best_dev.pt"), dv_pol, aux, policy_ema=policy_ema, opt=opt, meta=dv_row)
                    if args.select_by == "dev":
                        save_fn(str(out_dir / "best.pt"), dv_pol, aux, policy_ema=policy_ema, opt=opt, meta=dv_row)
                        print(f"    -> NEW BEST (dev-selected) {args.name} saved (dev_main={best_dev:+.2f})", flush=True)
                    else:
                        print(f"    -> NEW BEST_DEV {args.name} saved (dev_main={best_dev:+.2f})", flush=True)

            if is_eval_iter:
                _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=max(0.0, float(args.quiet_eval_margin_min)) * 60.0)
                t_e0 = time.time()
                is_warmup_only_eval = (args.warmup_iters > 0 and it == args.warmup_iters) and (it % args.eval_every != 0)
                use_ema_eval = bool(args.eval_ema and it > args.warmup_iters)
                eval_pol = policy_ema if use_ema_eval else policy
                # Warmup-end sanity eval runs fast GPU suites + 10-case classical suite (~2m); in Phase 1, also skip
                # slow CPU stiff-ODE mech-* suites if GPU mean < 0.0 to avoid 40m untrained ODE stalls!
                suites_now = tuple(s for s in eval_suites if not s[0].startswith("mech-")) if is_warmup_only_eval else eval_suites
                ev, classical = evaluate_aiogym_bench_m2(
                    eval_pol,
                    Path(args.refs_dir),
                    device,
                    suites=suites_now,
                    steps=720,
                    cached_batches=eval_cache,
                    amp=args.amp,
                    sim_device=args.sim_device,
                    skip_mech_below_gpu_mean=(0.0 if (not in_phase2 and not is_warmup_only_eval) else None),
                )
                dt_ev = time.time() - t_e0
                ev_meta = summarize_bench_eval(ev, eval_suites, is_partial_suite_subset=is_warmup_only_eval)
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
                    "kind": "bench",
                    "model": args.name,
                    "phase": "P2" if in_phase2 else "P1",
                    "in_phase2": bool(in_phase2),
                    "pol_score_ema": round(pol_score_ema, 2) if pol_score_ema is not None else None,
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
                    "best_dev": round(best_dev, 2) if best_dev > -1e8 else -1e9,
                    "best_dev_id": best_dev_id,
                    "dev_protocol": DEV_VAL_PROTOCOL,
                    "dev_scoring": dev_scoring_cfg,
                    "dev_val_steps": args.dev_val_steps,
                    "eval_source": "policy_ema" if use_ema_eval else "policy",
                    "lr": round(lr_cur, 7),
                    "suites": ev,
                    "classical_pathologies": classical,
                    "legacy_best_dev_history": legacy_best_dev_history,
                }
                eval_f.write(json.dumps(ev_row) + "\n")
                eval_f.flush()
                summary = format_bench_summary_line(ev)
                cls_s = (
                    f"Classical={classical['mean']:+.1f}% "
                    f"(intD20={classical['integ_dead20']:+.0f}, d40={classical['fopdt_d40_t10']:+.0f}, d80={classical['fopdt_d80_t10']:+.0f}, "
                    f"rhp25={classical['rhp_z25_t10']:+.0f}, rhpD16={classical['rhp_z25_d16']:+.0f}, bss={classical['boiler_shrink_swell']:+.0f})"
                )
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
                    f"*** [{args.name} it={it}{' EMA' if use_ema_eval else ''} | {row['elapsed_min']:.1f}m | {dt_ev:.1f}s] "
                    f"main={main_str} | {summary}\n    {cls_s}",
                    flush=True,
                )
                save_fn(str(out_dir / "last.pt"), policy, aux, policy_ema=policy_ema, opt=opt, meta=ev_row)
                if is_new_best and args.select_by == "bench":
                    save_fn(str(out_dir / "best.pt"), eval_pol, aux, policy_ema=policy_ema, opt=opt, meta=ev_row)
                    print(f"    -> NEW BEST {args.name} saved (main={best_main:+.2f})", flush=True)
                elif is_new_best and args.select_by == "dev":
                    print(f"    -> [read-only milestone] new bench main={best_main:+.2f} (best.pt remains dev-selected)", flush=True)
    finally:
        prefetch.stop()
        metrics_f.close()
        eval_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
