"""Zero-differentiable black-box two-stage APC trainer (`aio.nodiff_train`):
  - Stage A (`--mode dagger`): Online DAgger against 100% public-instrument offset-free MPC
    teacher (`PublicMPCTeacher`), 85% student / 15% lightly-noised teacher (`--stay 2..4`),
    shock & persistent-offset weighted Huber loss strictly on told episodes (ZERO teacher
    imitation on blind/unpaired episodes; lightweight `--rel-id-coef` probe only).
  - Stage B (`--mode ppo` | `--mode grpo`): Belief-Aware Asymmetric PPO / GRPO optimizing
    undistorted real H5 hard control cost + real `L_FAIL=500` trip cliff over long-horizon
    (256-720 step) `no_grad` rollouts (`gamma=0.995`), `BeliefPrivCritic V(s_t, b_t)` with
    DeltaNet `k_var`/`rel_feat`/`unpaired` belief summaries, and frozen Stage A KL anchor.

Both stages call `hflash` STRICTLY under `torch.no_grad()`, update `SeqAIO` in parallel
`(B, T)` chunks via `SeqAIO.steps_parallel` (SDPA/FlashAttention + `MuonAdamW`), and plug
directly into Elastic MuLoCo (`DiLoCoClient`), `local_job`, `colab_job`, and `eval_worker`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import hflash
from hflash.core.types import HORIZON
from aio import net as N
from aio import seqnet as SQ
from aio.nodiff_env import (
    AsyncBatchPrefetcher,
    BeliefPrivCritic,
    NoDiffEnvFactory,
    PublicMPCTeacher,
    ReadyBatch,
    SequenceReplayBuffer,
    TrajectoryChunk,
    assert_zero_leakage,
    collect_grpo_group_chunks,
    collect_rollout_chunk,
    has_bc_eligible_episodes,
    move_minibatch,
    parse_size_weights,
    sanitize_train_seed,
    slice_deterministic_subwindows,
    squashed_gaussian_log_prob,
    squashed_gaussian_log_prob_per_mv,
)
from aio.train import (
    DiLoCoClient,
    MuonAdamW,
    _clip_actor_grads as clip_actor_grad,
    atomic_save,
    dumps,
    huber1,
    optimizer as build_actor_optimizer,
    pack_eval_state,
    quiet_sleep_seconds,
    sanitize_paths,
)

RESPONDS: float = 0.05


class EMA:
    """Exponential moving average shadow copy of `SeqAIO` actor weights."""

    def __init__(self, net: SQ.SeqAIO, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(net).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, net: SQ.SeqAIO) -> None:
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        for ps, pn in zip(self.shadow.actor.parameters(), net.actor.parameters()):
            ps.lerp_(pn.detach(), 1.0 - d)


class RunningScale:
    """Scalar running RMS tracker for linear return scaling (zero sigmoid distortion)."""

    def __init__(self, init_scale: float = 15.0, decay: float = 0.98) -> None:
        self.mean_sq = float(init_scale) ** 2
        self.decay = float(decay)
        self.n = 0

    def update(self, x: torch.Tensor) -> float:
        if x.numel() == 0:
            return self.scale
        sq = float(x.detach().float().square().mean().item())
        if math.isfinite(sq) and sq > 0.0:
            # Fast exact online average on first few chunks so critic targets stabilize during --critic-warm
            d = min(self.decay, float(self.n) / float(self.n + 1))
            self.mean_sq = d * self.mean_sq + (1.0 - d) * sq
            self.n += 1
        return self.scale

    def state_dict(self) -> dict[str, Any]:
        return dict(mean_sq=float(self.mean_sq), decay=float(self.decay), n=int(self.n))

    def load_state_dict(self, st: dict[str, Any]) -> None:
        if "mean_sq" in st and math.isfinite(float(st["mean_sq"])) and float(st["mean_sq"]) > 0.0:
            self.mean_sq = float(st["mean_sq"])
        if "n" in st:
            self.n = max(0, int(st["n"]))

    @property
    def scale(self) -> float:
        return max(1.0, math.sqrt(max(1e-6, self.mean_sq)))


def _fused_kw(mod: nn.Module) -> dict[str, Any]:
    try:
        p = next(mod.parameters())
        if p.device.type == "cuda":
            return dict(fused=True)
    except StopIteration:
        pass
    return {}


def _lr_schedule(step: int, total: int, base_lr: float, warmup: int, min_mult: float = 0.1) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total <= warmup:
        return base_lr
    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
    return base_lr * (min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog)))


def _set_opt_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = float(lr) * float(g.get("lr_mult", 1.0))


def _compute_rel_probe_loss(
    rel_probe: nn.Linear,
    rel_feat_seq: torch.Tensor,
    rel_true: torch.Tensor,
    rows_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    link: torch.Tensor,
    told_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unpublished-pair DeltaNet supervision (blind episodes: ALL pairs; told episodes: cross-pairs)."""
    T = rel_feat_seq.shape[1]
    rf = rel_feat_seq[:, T // 2]  # (B, ncv, nmv, rf_dim)
    lg_r = rel_probe(rf)
    pairs = rows_mask[:, :, None] * mv_mask[:, None, :]
    unpaired_f = (~told_mask).float()[:, None, None]
    unpub = pairs * torch.where(unpaired_f > 0.5, torch.ones_like(link), 1.0 - link)

    lv_t = (rel_true.abs() > RESPONDS).to(lg_r.dtype)
    sg_t = (rel_true > 0.0).to(lg_r.dtype)
    bce_l = F.binary_cross_entropy_with_logits(lg_r[..., 0], lv_t, reduction="none")
    bce_s = F.binary_cross_entropy_with_logits(lg_r[..., 1], sg_t, reduction="none")

    m_pos = unpub * lv_t
    m_neg = unpub * (1.0 - lv_t)
    sp = m_pos.sum()
    sn = m_neg.sum()
    hp = (sp > 0).to(lg_r.dtype)
    hn = (sn > 0).to(lg_r.dtype)
    l_live = (hp * (bce_l * m_pos).sum() / sp.clamp_min(1.0) + hn * (bce_l * m_neg).sum() / sn.clamp_min(1.0)) / (hp + hn).clamp_min(1.0)
    l_sgn = (bce_s * m_pos).sum() / sp.clamp_min(1.0)
    loss = l_live + l_sgn
    if lg_r.shape[-1] >= 3:
        loss = loss + 0.5 * (huber1(lg_r[..., 2], rel_true.abs().to(lg_r.dtype)) * m_pos).sum() / sp.clamp_min(1.0)
    has_u = (unpub.sum() > 0).to(lg_r.dtype)
    with torch.no_grad():
        pl = (lg_r[..., 0] > 0).to(lv_t.dtype)
        ps = (lg_r[..., 1] > 0).to(sg_t.dtype)
        acc_live = float(((pl == lv_t) * unpub).sum().item() / max(1.0, float(unpub.sum().item())))
        acc_sgn = float(((ps == sg_t) * m_pos).sum().item() / max(1.0, float(sp.item())))
    return loss * has_u, dict(rel_live_acc=acc_live, rel_sgn_acc=acc_sgn)


@torch.no_grad()
def compute_gae_for_chunk(
    chunk: TrajectoryChunk,
    bootstrap_feats: Optional[dict[str, torch.Tensor]],
    critic: BeliefPrivCritic,
    *,
    device: torch.device,
    gamma: float = 0.995,
    lam: float = 0.95,
    ret_scale: RunningScale,
    eval_batch: int = 256,
) -> dict[str, float]:
    """Evaluate `BeliefPrivCritic V(s_t, b_t)` over a long-horizon rollout chunk and fill GAE advantages/returns."""
    assert chunk.priv_cv is not None and chunk.belief_cv is not None
    B, L = chunk.batch_size, chunk.length
    cm = chunk.rows_mask[:, None, :].expand(B, L, -1).reshape(B * L, -1)
    mm = chunk.mv_mask[:, None, :].expand(B, L, -1).reshape(B * L, -1)

    p_cv = chunk.priv_cv.reshape(B * L, *chunk.priv_cv.shape[2:])
    p_mv = chunk.priv_mv.reshape(B * L, *chunk.priv_mv.shape[2:])
    p_ed = chunk.priv_edge.reshape(B * L, *chunk.priv_edge.shape[2:])
    p_g = chunk.priv_g.reshape(B * L, *chunk.priv_g.shape[2:])
    b_cv = chunk.belief_cv.reshape(B * L, *chunk.belief_cv.shape[2:])
    b_mv = chunk.belief_mv.reshape(B * L, *chunk.belief_mv.shape[2:])
    b_g = chunk.belief_g.reshape(B * L, *chunk.belief_g.shape[2:])

    was_train = critic.training
    critic.eval()
    vals = []
    for i0 in range(0, B * L, max(1, int(eval_batch))):
        i1 = min(B * L, i0 + max(1, int(eval_batch)))
        v = critic(
            p_cv[i0:i1].to(device, dtype=torch.float32),
            p_mv[i0:i1].to(device, dtype=torch.float32),
            p_ed[i0:i1].to(device, dtype=torch.float32),
            cm[i0:i1].to(device, dtype=torch.float32),
            mm[i0:i1].to(device, dtype=torch.float32),
            p_g[i0:i1].to(device, dtype=torch.float32),
            b_cv[i0:i1].to(device, dtype=torch.float32),
            b_mv[i0:i1].to(device, dtype=torch.float32),
            b_g[i0:i1].to(device, dtype=torch.float32),
        )
        vals.append(v.cpu())
    V = torch.cat(vals, dim=0).reshape(B, L)

    if bootstrap_feats is not None:
        v_boot = critic(
            bootstrap_feats["priv_cv"].to(device, dtype=torch.float32),
            bootstrap_feats["priv_mv"].to(device, dtype=torch.float32),
            bootstrap_feats["priv_edge"].to(device, dtype=torch.float32),
            chunk.rows_mask.to(device, dtype=torch.float32),
            chunk.mv_mask.to(device, dtype=torch.float32),
            bootstrap_feats["priv_g"].to(device, dtype=torch.float32),
            bootstrap_feats["belief_cv"].to(device, dtype=torch.float32),
            bootstrap_feats["belief_mv"].to(device, dtype=torch.float32),
            bootstrap_feats["belief_g"].to(device, dtype=torch.float32),
        ).cpu() * bootstrap_feats["alive"].float()
    else:
        v_boot = torch.zeros(B, dtype=torch.float32)

    if was_train:
        critic.train()

    # Compute raw undiscounted/discounted return scale first (linear scaling only, NO sigmoid!).
    # Calibrate RunningScale on surviving trajectories so absorbing L_FAIL=-500/(1-gamma) trips
    # do not inflate the denominator and shrink surviving gradients.
    raw_ret = torch.zeros(B, L, dtype=torch.float32)
    running = torch.zeros(B, dtype=torch.float32)
    for t in reversed(range(L)):
        not_done = (~chunk.done[:, t]).float()
        running = chunk.reward[:, t] + float(gamma) * not_done * running
        raw_ret[:, t] = running
    ever_done = chunk.done.any(dim=1, keepdim=True)
    surv_mask = chunk.step_valid & (~ever_done)
    scale_ret = raw_ret[surv_mask] if bool(surv_mask.any()) else raw_ret[chunk.step_valid]
    valid_ret = raw_ret[chunk.step_valid]
    scale = ret_scale.update(scale_ret) if scale_ret.numel() > 0 else ret_scale.scale

    adv = torch.zeros(B, L, dtype=torch.float32)
    gae = torch.zeros(B, dtype=torch.float32)
    next_v = v_boot
    for t in reversed(range(L)):
        not_done = (~chunk.done[:, t]).float()
        r_scaled = chunk.reward[:, t] / scale
        delta = r_scaled + float(gamma) * next_v * not_done - V[:, t]
        gae = delta + float(gamma) * float(lam) * not_done * gae
        adv[:, t] = torch.where(chunk.step_valid[:, t], gae, torch.zeros_like(gae))
        next_v = V[:, t]

    returns = adv + V
    # Normalize advantages across valid ticks and clamp cleanly so absorbing trip cliffs stay bounded
    v_adv = adv[chunk.step_valid]
    if v_adv.numel() > 1:
        adv_norm = ((adv - v_adv.mean()) / v_adv.std().clamp_min(1e-5)).clamp(-6.0, 6.0)
        adv = torch.where(chunk.step_valid, adv_norm, torch.zeros_like(adv))
    chunk.advantages = adv
    chunk.returns = returns
    return dict(
        ret_scale=scale,
        mean_raw_return=float(valid_ret.mean().item()) if valid_ret.numel() > 0 else 0.0,
        mean_v=float(V[chunk.step_valid].mean().item()) if bool(chunk.step_valid.any()) else 0.0,
    )


@torch.no_grad()
def compute_grpo_group_advantages(
    group_chunks: list[TrajectoryChunk],
    *,
    gamma: float = 0.995,
    ret_scale: RunningScale,
) -> dict[str, float]:
    """Compute exact GRPO group-normalized discounted returns across G rollouts on the SAME plant batch."""
    G = len(group_chunks)
    assert G >= 2, "GRPO requires grpo_group >= 2"
    B, L = group_chunks[0].batch_size, group_chunks[0].length

    raw_rets = []
    valids = []
    for ch in group_chunks:
        rt = torch.zeros(B, L, dtype=torch.float32)
        run = torch.zeros(B, dtype=torch.float32)
        for t in reversed(range(L)):
            not_done = (~ch.done[:, t]).float()
            run = ch.reward[:, t] + float(gamma) * not_done * run
            rt[:, t] = torch.where(ch.step_valid[:, t], run, torch.zeros_like(run))
        raw_rets.append(rt)
        valids.append(ch.step_valid)

    R = torch.stack(raw_rets, dim=0)  # (G, B, L)
    V_mask = torch.stack(valids, dim=0)
    surv_masks = torch.stack([ch.step_valid & (~ch.done.any(dim=1, keepdim=True)) for ch in group_chunks], dim=0)
    scale_vals = R[surv_masks] if bool(surv_masks.any()) else R[V_mask]
    scale = ret_scale.update(scale_vals) if scale_vals.numel() > 0 else ret_scale.scale

    # Group mean & std per (plant b, step t) strictly over ALIVE rollouts (`V_mask`) so
    # post-trip dead 0.0 slots never bias surviving trajectories; relative floor avoids
    # amplifying floating-point jitter on zero-loss calm steps while preserving exact
    # scale invariance across H = 0.16..500 plants without distorting raw control loss!
    vm_f = V_mask.float()
    cnt = vm_f.sum(dim=0, keepdim=True)
    g_mean = (R * vm_f).sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)
    diff_v = torch.where(V_mask, R - g_mean, torch.zeros_like(R))
    g_var = (diff_v * diff_v).sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)
    g_std = g_var.sqrt()
    rel_floor = (1e-2 * (R.abs() * vm_f).sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)).clamp_min(1e-2)
    A = torch.where(
        V_mask & (cnt >= 2.0),
        ((R - g_mean) / (g_std + rel_floor)).clamp(-4.0, 4.0),
        torch.zeros_like(R),
    )

    for gi, ch in enumerate(group_chunks):
        ch.advantages = A[gi]
        ch.returns = torch.where(ch.step_valid, R[gi] / scale, torch.zeros_like(R[gi]))

    return dict(
        ret_scale=scale,
        mean_raw_return=float(R[V_mask].mean().item()) if bool(V_mask.any()) else 0.0,
        grpo_std=float(g_std[cnt >= 2.0].mean().item()) if bool((cnt >= 2.0).any()) else 0.0,
    )


def dagger_update_step(
    net: SQ.SeqAIO,
    opt: torch.optim.Optimizer,
    mb: dict[str, Any],
    *,
    huber_beta: float = 0.15,
    smooth_act: float = 0.0,
    blind_anchor_coef: float = 0.0,
    anchor_rejected: bool = False,
    rel_probe: Optional[nn.Linear] = None,
    rel_popt: Optional[torch.optim.Optimizer] = None,
    rel_id_coef: float = 0.02,
    clip: float = 1.0,
    grad_ckpt: bool = True,
) -> dict[str, float]:
    """Single parallel `(B, T)` Online DAgger update via `SeqAIO.steps_parallel`.

    STRICT INVARIANT: Blind/unpaired episodes (`told_mask == 0`) receive ZERO teacher action
    supervision and contribute ONLY to the lightweight `--rel-id-coef` unpublished-pair probe
    (plus optional `--blind-anchor-coef` anchor to the frozen hot-start actor to prevent forgetting).
    """
    net.train()
    opt.zero_grad(set_to_none=True)
    if rel_popt is not None:
        rel_popt.zero_grad(set_to_none=True)

    mean, _, mask, _, aux = net.steps_parallel(
        mb["obs"],
        mb["prev"],
        mem_in=mb["mem_in"],
        rel0=mb["rel0"],
        ahead=mb["ahead"],
        need_read=False,
        grad_ckpt=grad_ckpt,
        return_aux=True,
    )
    a_pred = torch.tanh(mean) * mask
    told_f = mb["told_mask"].float()[:, None, None]
    tgate_f = mb["teacher_gate"].float()[:, None, None] if mb.get("teacher_gate") is not None else torch.ones_like(told_f)
    valid_f = mb["step_valid"].float()[:, :, None]
    w_el = told_f * tgate_f * valid_f * mask * mb["shock_weight"][:, :, None]
    w_sum = w_el.sum()

    has_told = float(w_sum.item()) > 0.0 and mb["act_teacher"] is not None
    if has_told:
        act_err = F.smooth_l1_loss(a_pred, mb["act_teacher"], beta=float(huber_beta), reduction="none")
        l_act = (act_err * w_el).sum() / w_sum.clamp_min(1.0)
        with torch.no_grad():
            mae_m = told_f * tgate_f * valid_f * mask
            mae = ((a_pred - mb["act_teacher"]).abs() * mae_m).sum() / mae_m.sum().clamp_min(1.0)
            mae_val = float(mae.item())
    else:
        l_act = a_pred.sum() * 0.0
        mae_val = 0.0

    total_loss = l_act

    # Optional anti-chatter smoothness penalty on consecutive told-episode student moves
    l_smooth_val = 0.0
    if smooth_act > 0.0 and has_told and a_pred.shape[1] >= 2:
        da = a_pred[:, 1:] - a_pred[:, :-1]
        sm_m = told_f * valid_f[:, 1:] * valid_f[:, :-1] * mask[:, 1:] * mask[:, :-1]
        sm_den = sm_m.sum()
        if float(sm_den.item()) > 0.0:
            l_sm = (F.smooth_l1_loss(da, torch.zeros_like(da), beta=0.10, reduction="none") * sm_m).sum() / sm_den.clamp_min(1.0)
            total_loss = total_loss + float(smooth_act) * l_sm
            l_smooth_val = float(l_sm.detach().item())

    # Optional anti-forgetting anchor toward frozen hot-start actor on blind episodes
    # (or ALL non-teacher-supervised episodes — blind, drift, and weak-teacher mech — when anchor_rejected=True)
    l_blind_anc_val = 0.0
    has_blind_anc = False
    if blind_anchor_coef > 0.0 and mb.get("ref_mean") is not None:
        anc_ep = (1.0 - told_f * tgate_f) if anchor_rejected else (1.0 - told_f)
        blind_m = anc_ep * valid_f * mask
        bm_den = blind_m.sum()
        if float(bm_den.item()) > 0.0:
            a_ref = torch.tanh(mb["ref_mean"].float()) * mask
            l_ba = (F.smooth_l1_loss(a_pred, a_ref, beta=float(huber_beta), reduction="none") * blind_m).sum() / bm_den.clamp_min(1.0)
            total_loss = total_loss + float(blind_anchor_coef) * l_ba
            l_blind_anc_val = float(l_ba.detach().item())
            has_blind_anc = True

    rel_stats: dict[str, float] = {}
    l_rel_val = 0.0
    if rel_probe is not None and rel_id_coef > 0.0 and aux.get("rel_feat") is not None and mb.get("rel_true") is not None:
        l_rel, rel_stats = _compute_rel_probe_loss(
            rel_probe,
            aux["rel_feat"],
            mb["rel_true"],
            mb["rows_mask"],
            mb["mv_mask"],
            mb["link"],
            mb["told_mask"],
        )
        total_loss = total_loss + float(rel_id_coef) * l_rel
        l_rel_val = float(l_rel.detach().item())

    grad_norm = 0.0
    if total_loss.requires_grad and (has_told or has_blind_anc or l_rel_val > 0.0):
        total_loss.backward()
        grad_norm = float(clip_actor_grad(net, opt, clip))
        if math.isfinite(grad_norm):
            opt.step()
            if rel_probe is not None and rel_popt is not None:
                torch.nn.utils.clip_grad_norm_(rel_probe.parameters(), clip)
                rel_popt.step()

    with torch.no_grad():
        m_act = valid_f * mask
        act_rms = float(((a_pred * a_pred * m_act).sum() / m_act.sum().clamp_min(1.0)).sqrt().item())
        act_sat = float((((a_pred.abs() > 0.95) & (m_act > 0.5)).float().sum() / m_act.sum().clamp_min(1.0)).item())

    out = dict(
        loss_act=float(l_act.detach().item()),
        loss_smooth=l_smooth_val,
        loss_blind_anc=l_blind_anc_val,
        loss_rel=l_rel_val,
        mae=mae_val,
        grad_norm=grad_norm,
        act_rms=act_rms,
        act_sat=act_sat,
        told_frac=float(mb["told_mask"].float().mean().item()),
    )
    out.update(rel_stats)
    return out


def _expand_log_std(
    log_std: torch.Tensor,
    told_mask: Optional[torch.Tensor],
    B: int,
    T: int,
    nmv: int,
    split_std: bool = False,
    dim_scale_std: bool = False,
) -> torch.Tensor:
    """Expand scalar `(1,)`, per-MV `(nmv,)`, or split `(2,)` `[told, blind]` `log_std` to `(B, T, nmv)`.
    When `dim_scale_std=True`, shifts `log_std` by `-0.5 * log(nmv / 5)` for `nmv > 5` so total
    multi-MV Gaussian exploration energy stays invariant across `12x5`, `24x10`, and `48x20`."""
    if split_std and log_std.ndim == 1 and log_std.numel() == 2 and told_mask is not None:
        ls_ep = torch.where(told_mask.bool(), log_std[0], log_std[1])
        out = ls_ep.view(B, 1, 1).expand(B, T, nmv)
    elif log_std.ndim == 1 and log_std.numel() > 1:
        out = log_std.view(1, 1, -1).expand(B, T, nmv)
    else:
        out = log_std.view(1, 1, 1).expand(B, T, nmv)
    if dim_scale_std and nmv > 5:
        out = out - 0.5 * math.log(float(nmv) / 5.0)
    return out


def parse_noise_blocks(spec: str) -> tuple[tuple[int, float], ...]:
    """Parse e.g. '1,4,8' or '1:0.25,4:0.35,8:0.40' into normalized `(block_len, prob)` tuples."""
    items: list[tuple[int, float]] = []
    for part in str(spec).split(","):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            k_s, w_s = p.split(":", 1)
            k, w = int(k_s), float(w_s)
        else:
            k, w = int(p), 1.0
        if k < 1:
            raise ValueError(f"noise block length must be >= 1, got {k}")
        if w > 0.0:
            items.append((k, w))
    if not items:
        return ((1, 1.0),)
    tot = sum(w for _, w in items)
    return tuple((k, w / tot) for k, w in items)


def _block_reduce_mean(
    mean: torch.Tensor,
    valid: torch.Tensor,
    nb: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average `(B, T, nmv)` policy means over alive steps inside each `nb`-step exploration block."""
    B, T, nmv = mean.shape
    M = T // nb
    v_b = valid.view(B, M, nb)
    v_cnt = v_b.sum(dim=2, keepdim=True)
    block_valid = (v_cnt.squeeze(-1) > 0.5).to(mean.dtype)
    w_v = v_b[..., None] / v_cnt[..., None].clamp_min(1.0)
    mean_b = (mean.view(B, M, nb, nmv) * w_v).sum(dim=2)
    return mean_b, block_valid


def rl_update_step(
    net: SQ.SeqAIO,
    log_std: nn.Parameter,
    opt: torch.optim.Optimizer,
    std_opt: torch.optim.Optimizer,
    mb: dict[str, Any],
    *,
    critic: Optional[BeliefPrivCritic] = None,
    copt: Optional[torch.optim.Optimizer] = None,
    rel_probe: Optional[nn.Linear] = None,
    rel_popt: Optional[torch.optim.Optimizer] = None,
    clip_eps: float = 0.20,
    dual_clip_c: float = 3.0,
    ent_coef: float = 1e-3,
    kl_coef: float = 0.02,
    kl_told_only: bool = False,
    split_std: bool = False,
    dim_scale_std: bool = False,
    dagger_aux: float = 0.0,
    smooth_act: float = 0.0,
    huber_beta: float = 0.15,
    rel_id_coef: float = 0.02,
    clip: float = 1.0,
    grad_ckpt: bool = True,
    critic_only: bool = False,
    zero_grad_first: bool = True,
    do_step: bool = True,
    loss_scale: float = 1.0,
) -> dict[str, float]:
    """Single parallel `(B, T)` Belief-Aware Asymmetric PPO / GRPO micro-step via `SeqAIO.steps_parallel`."""
    valid = mb["step_valid"].float()
    v_sum = valid.sum().clamp_min(1.0)
    B, T = mb["step_valid"].shape

    l_pg_val = 0.0
    l_ent_val = 0.0
    l_kl_val = 0.0
    l_dag_val = 0.0
    l_smooth_val = 0.0
    l_rel_val = 0.0
    clip_frac = 0.0
    approx_kl = 0.0
    grad_norm = 0.0
    act_rms = 0.0
    act_sat = 0.0
    rel_stats: dict[str, float] = {}

    if not critic_only:
        net.train()
        if zero_grad_first:
            opt.zero_grad(set_to_none=True)
            std_opt.zero_grad(set_to_none=True)
            if rel_popt is not None:
                rel_popt.zero_grad(set_to_none=True)

        mean, _, mask, _, aux = net.steps_parallel(
            mb["obs"],
            mb["prev"],
            mem_in=mb["mem_in"],
            rel0=mb["rel0"],
            ahead=mb["ahead"],
            need_read=False,
            grad_ckpt=grad_ckpt,
            return_aux=True,
        )
        B, T, nmv = mean.shape
        ls = _expand_log_std(
            log_std, mb.get("told_mask"), B, T, nmv, split_std=split_std, dim_scale_std=dim_scale_std
        )
        nb = max(1, int(mb.get("noise_block", 1)))
        use_blk = (nb > 1) and (T % nb == 0) and (mb.get("act_raw_blk") is not None)
        if use_blk:
            mean_pg, valid_pg = _block_reduce_mean(mean, valid, nb)
            ls_pg = ls[:, ::nb, :]
            mask_pg = mask[:, ::nb, :]
            act_pg = mb["act_raw_blk"]
            adv_pg = mb["advantages"][:, ::nb]
        else:
            mean_pg, valid_pg = mean, valid
            ls_pg, mask_pg = ls, mask
            act_pg = mb["act_raw"]
            adv_pg = mb["advantages"]
        v_pg_sum = valid_pg.sum().clamp_min(1.0)
        new_logp_mv, ent = squashed_gaussian_log_prob_per_mv(mean_pg, ls_pg, act_pg, mask_pg)

        if mb.get("old_logp_mv") is not None:
            # Per-active-MV independent dual-clipped PPO surrogate (exact unbiased policy gradient,
            # invariant to variable action dimensionality nmv in {5, 10, 20}; Ye et al. 2020 dual-clip
            # caps negative-advantage explosion when ratio > dual_clip_c).
            valid_mv = valid_pg[:, :, None] * mask_pg
            vm_sum = valid_mv.sum().clamp_min(1.0)
            log_ratio = (new_logp_mv - mb["old_logp_mv"]).clamp(-2.0, 2.0)
            ratio = log_ratio.exp()
            adv_mv = adv_pg[:, :, None]
            pg1 = ratio * adv_mv
            pg2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv_mv
            pg = torch.minimum(pg1, pg2)
            if float(dual_clip_c) > 1.0:
                pg = torch.where(adv_mv < 0.0, torch.maximum(pg, float(dual_clip_c) * adv_mv), pg)
            l_pg = -(pg * valid_mv).sum() / vm_sum
            kl_mask, kl_den = valid_mv, vm_sum
        else:
            new_logp = new_logp_mv.sum(dim=-1)
            log_ratio = (new_logp - mb["old_logp"]).clamp(-2.0, 2.0)
            ratio = log_ratio.exp()
            adv = adv_pg
            pg1 = ratio * adv
            pg2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
            pg = torch.minimum(pg1, pg2)
            if float(dual_clip_c) > 1.0:
                pg = torch.where(adv < 0.0, torch.maximum(pg, float(dual_clip_c) * adv), pg)
            l_pg = -(pg * valid_pg).sum() / v_pg_sum
            kl_mask, kl_den = valid_pg, v_pg_sum

        l_ent = -(ent * valid_pg).sum() / v_pg_sum
        l_pg_val = float(l_pg.detach().item())
        l_ent_val = float((-l_ent).detach().item())

        # Lightweight anti-forgetting KL anchor to Stage A reference policy mean
        # When `kl_told_only=True`, blind episodes get ZERO KL pull so active probing can emerge freely!
        l_kl = mean.sum() * 0.0
        if kl_coef > 0.0 and mb.get("ref_mean") is not None:
            kl_step = (0.5 * ((mean - mb["ref_mean"]) ** 2) * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
            kl_w = (valid * mb["told_mask"].float()[:, None]) if kl_told_only else valid
            kl_den_s = kl_w.sum()
            if float(kl_den_s.item()) > 0.0:
                l_kl = (kl_step * kl_w).sum() / kl_den_s.clamp_min(1.0)
                l_kl_val = float(l_kl.detach().item())

        # Optional told-only (and advantage-gated) DAgger auxiliary stabilizer
        a_det = torch.tanh(mean) * mask
        l_dag = mean.sum() * 0.0
        if dagger_aux > 0.0 and mb.get("act_teacher") is not None:
            told_f = mb["told_mask"].float()[:, None, None]
            tgate_f = mb["teacher_gate"].float()[:, None, None] if mb.get("teacher_gate") is not None else torch.ones_like(told_f)
            w_el = told_f * tgate_f * valid[:, :, None] * mask * mb["shock_weight"][:, :, None]
            if float(w_el.sum().item()) > 0.0:
                l_dag = (F.smooth_l1_loss(a_det, mb["act_teacher"], beta=float(huber_beta), reduction="none") * w_el).sum() / w_el.sum().clamp_min(1.0)
                l_dag_val = float(l_dag.detach().item())

        # Optional lightweight anti-chatter smoothness on deterministic mean actions (keeps reward undistorted)
        l_sm = mean.sum() * 0.0
        if smooth_act > 0.0 and a_det.shape[1] >= 2:
            da = a_det[:, 1:] - a_det[:, :-1]
            sm_m = valid[:, 1:, None] * valid[:, :-1, None] * mask[:, 1:] * mask[:, :-1]
            if float(sm_m.sum().item()) > 0.0:
                l_sm = (F.smooth_l1_loss(da, torch.zeros_like(da), beta=0.10, reduction="none") * sm_m).sum() / sm_m.sum().clamp_min(1.0)
                l_smooth_val = float(l_sm.detach().item())

        l_rel = mean.sum() * 0.0
        if rel_probe is not None and rel_id_coef > 0.0 and aux.get("rel_feat") is not None and mb.get("rel_true") is not None:
            l_rel, rel_stats = _compute_rel_probe_loss(
                rel_probe,
                aux["rel_feat"],
                mb["rel_true"],
                mb["rows_mask"],
                mb["mv_mask"],
                mb["link"],
                mb["told_mask"],
            )
            l_rel_val = float(l_rel.detach().item())

        total_loss = (
            l_pg
            + float(ent_coef) * l_ent
            + float(kl_coef) * l_kl
            + float(dagger_aux) * l_dag
            + float(smooth_act) * l_sm
            + float(rel_id_coef) * l_rel
        )
        (total_loss * float(loss_scale)).backward()
        if do_step:
            grad_norm = float(clip_actor_grad(net, opt, clip))
            torch.nn.utils.clip_grad_norm_([log_std], clip)
            if math.isfinite(grad_norm):
                opt.step()
                std_opt.step()
                with torch.no_grad():
                    log_std.clamp_(math.log(0.03), math.log(0.50))
                if rel_probe is not None and rel_popt is not None:
                    torch.nn.utils.clip_grad_norm_(rel_probe.parameters(), clip)
                    rel_popt.step()

        with torch.no_grad():
            clip_frac = float((((ratio - 1.0).abs() > float(clip_eps)).float() * kl_mask).sum().item() / float(kl_den.item()))
            approx_kl = float((((ratio - 1.0) - log_ratio) * kl_mask).sum().item() / float(kl_den.item()))
            m_act = valid[:, :, None] * mask
            act_rms = float(((a_det * a_det * m_act).sum() / m_act.sum().clamp_min(1.0)).sqrt().item())
            act_sat = float((((a_det.abs() > 0.95) & (m_act > 0.5)).float().sum() / m_act.sum().clamp_min(1.0)).item())

    # Belief-Aware Asymmetric Critic update V(s_t, b_t)
    v_loss_val = 0.0
    ev_val = 0.0
    if critic is not None and copt is not None and mb.get("priv_cv") is not None and mb.get("returns") is not None:
        critic.train()
        copt.zero_grad(set_to_none=True)
        cm = mb["rows_mask"][:, None, :].expand(B, T, -1)
        mm = mb["mv_mask"][:, None, :].expand(B, T, -1)
        v_pred = critic(
            mb["priv_cv"],
            mb["priv_mv"],
            mb["priv_edge"],
            cm,
            mm,
            mb["priv_g"],
            mb["belief_cv"],
            mb["belief_mv"],
            mb["belief_g"],
        )
        v_err = F.huber_loss(v_pred, mb["returns"], delta=2.0, reduction="none")
        l_v = (v_err * valid).sum() / v_sum
        l_v.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), clip)
        copt.step()
        v_loss_val = float(l_v.detach().item())
        with torch.no_grad():
            v_y = mb["returns"][mb["step_valid"]]
            v_p = v_pred.detach()[mb["step_valid"]]
            if v_y.numel() > 1:
                var_y = float(v_y.var(unbiased=False).item())
                if var_y > 1e-8:
                    ev_val = max(-5.0, min(1.0, 1.0 - float((v_y - v_p).var(unbiased=False).item()) / var_y))

    out = dict(
        loss_pg=l_pg_val,
        loss_v=v_loss_val,
        ev=ev_val,
        loss_kl=l_kl_val,
        loss_dag=l_dag_val,
        loss_smooth=l_smooth_val,
        loss_rel=l_rel_val,
        ent=l_ent_val,
        std=float(log_std.detach().exp()[0].item()) if (split_std and log_std.numel() == 2) else float(log_std.detach().exp().mean().item()),
        clip_frac=clip_frac,
        approx_kl=approx_kl,
        grad_norm=grad_norm,
        act_rms=act_rms,
        act_sat=act_sat,
    )
    if split_std and log_std.numel() == 2:
        out["std_blind"] = float(log_std.detach().exp()[1].item())
    out.update(rel_stats)
    return out


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Zero-differentiable black-box DAgger / Belief-Aware PPO / GRPO trainer.")
    ap.add_argument("--mode", choices=("dagger", "ppo", "grpo"), default="dagger")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory (checkpoints, metrics.jsonl, run.json)")
    ap.add_argument("--init", type=Path, default=None, help="Hot-start checkpoint (e.g. Stage 10 best.pt r510)")
    ap.add_argument("--resume", action="store_true", help="Resume from <out>/last.pt if present")
    ap.add_argument("--seq", type=str, default="d512,l12,h8,m16,g2,q,u,f1,r2", help="SeqAIO spec when creating fresh net")
    ap.add_argument("--w", type=int, default=SQ.W, help="SeqAIO temporal attention window width")
    ap.add_argument("--device", type=str, default="auto", help="'cuda', 'cpu', or 'auto'")
    ap.add_argument("--amp", action="store_true", help="Enable BF16 AMP on CUDA inside SeqAIO.steps_parallel")
    ap.add_argument("--grad-ckpt", action="store_true", default=True, help="Gradient checkpoint Transformer layers")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")

    # Environment & Black-Box Distribution
    ap.add_argument("--mixture", type=str, default="nodiff_curriculum")
    ap.add_argument("--sizes", type=str, default="12x5:0.50,24x10:0.30,48x20:0.20")
    ap.add_argument("--batch-12", type=int, default=32)
    ap.add_argument("--batch-24", type=int, default=16)
    ap.add_argument("--batch-48", type=int, default=8)
    ap.add_argument("--mech-prob", type=float, default=0.25, help="Share of 18 MIT mech-dev mechanistic batches (0.20-0.30)")
    ap.add_argument("--mech-batch", type=int, default=16, help="Batch size for mech-dev batches")
    ap.add_argument("--mech-fams-per-batch", type=int, default=2, help="Distinct MIT mech-dev families sampled per mech batch")
    ap.add_argument("--unpaired", type=float, default=0.22, help="Blind/unpaired episode share (never supervised by teacher)")
    ap.add_argument("--faults", type=float, default=0.10)
    ap.add_argument("--stock-p", type=float, default=None, help="Optional integrating-level probability override across all synthetic families")
    ap.add_argument("--iz-p", type=float, default=None, help="Optional integrating-zone-level probability override across all synthetic families")
    ap.add_argument("--stay-min", type=int, default=2, help="Min consecutive windows per plant (--stay 2..4)")
    ap.add_argument("--stay-max", type=int, default=4, help="Max consecutive windows per plant")
    ap.add_argument("--prefetch-workers", type=int, default=2, help="Background CPU batch/teacher producer threads")
    ap.add_argument("--prefetch-size", type=int, default=6)
    ap.add_argument("--replay-chunks", type=int, default=16, help="Max recent trajectory chunks per size bucket (DAgger)")

    # Teacher (Stage A & optional Stage B aux)
    ap.add_argument("--teacher", choices=("public_mpc", "static", "adaptive"), default="public_mpc")
    ap.add_argument("--teacher-horizon", type=int, default=60)
    ap.add_argument("--teacher-move-supp", type=float, default=1.05)
    ap.add_argument("--teacher-relin", type=int, default=10)
    ap.add_argument("--teacher-relin-delay", type=int, default=4)
    ap.add_argument("--teacher-mix", type=float, default=0.15, help="Stage A teacher-driven rollout fraction (85%% student / 15%% teacher)")
    ap.add_argument("--teacher-noise", type=float, default=0.05, help="Light exploration noise on teacher-driven episodes")
    ap.add_argument("--huber-beta", type=float, default=0.15)
    ap.add_argument("--shock-w", type=float, default=0.20, help="Bounded up-weight per 4-band CV excursion")
    ap.add_argument("--persist-w", type=float, default=0.60, help="Bounded extra weight on persistent steady-state offset steps")
    ap.add_argument("--smooth-act", type=float, default=0.0, help="Anti-chatter smoothness penalty on consecutive told student moves")
    ap.add_argument("--blind-anchor-coef", type=float, default=0.0, help="Anti-forgetting anchor on blind episodes toward frozen --init actor (ZERO teacher peeking)")
    ap.add_argument("--anchor-rejected", action="store_true", help="Extend --blind-anchor-coef to ALL non-teacher-supervised episodes (blind + drift + weak-teacher mech)")
    ap.add_argument("--onpolicy-teacher-gate", action="store_true", help="Stage A clean DART on-teacher-policy BC mode: gates to winning low-sat StaticMPC episodes, tiles full 0..L with cover_start+ahead, and routes drift/blind/rejected episodes to student+anchor")
    ap.add_argument("--dagger-epochs", type=int, default=2, help="Deterministic epochs per chunk when --onpolicy-teacher-gate is set in --mode dagger")
    ap.add_argument("--adv-gate-teacher", action="store_true", help="Precompute Hold+Teacher baselines on CPU and gate DAgger to episodes where teacher beats Hold & student")
    ap.add_argument("--baseline-steps", type=int, default=256, help="Steps used in CPU prefetcher for Hold+Teacher baseline screening")

    # Sequence Parallel Update & Rollout Horizon
    ap.add_argument("--rollout-steps", type=int, default=256, help="no_grad rollout length per chunk (256-720 for Stage B)")
    ap.add_argument("--ahead", type=int, default=32, help="Prefix context steps for steps_parallel")
    ap.add_argument("--win-len", type=int, default=64, help="Active parallel training window T for steps_parallel")
    ap.add_argument("--snap-stride", type=int, default=32, help="Stride between saved DeltaNet rel0 snapshots")
    ap.add_argument("--train-batch", type=int, default=32, help="Parallel minibatch size for 12x5 (auto-scaled for 24x10/48x20)")
    ap.add_argument("--grad-accum", type=int, default=1, help="Accumulate actor PPO/GRPO gradients over N minibatches per optimizer step")
    ap.add_argument("--updates-per-chunk", type=int, default=12, help="Parallel GPU updates per collected chunk (DAgger)")

    # Stage B PPO / GRPO Hyperparameters
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--grpo-group", type=int, default=4, help="Number of rollouts per plant group in --mode grpo")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lam", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--dual-clip-c", type=float, default=3.0, help="Dual-clip PPO cap for negative advantages (<=1 disables)")
    ap.add_argument("--target-kl", type=float, default=0.05, help="Early-stop PPO epochs on a chunk if per-MV approx_kl exceeds this (0 disables)")
    ap.add_argument("--ent-coef", type=float, default=1e-3)
    ap.add_argument("--kl-coef", type=float, default=0.02, help="Anti-forgetting KL weight to reference policy")
    ap.add_argument("--ref-ema", type=float, default=0.0, help="Mirror-descent EMA decay for moving KL reference policy (0 = permanently frozen init; e.g. 0.9995 glides smoothly behind frontier)")
    ap.add_argument("--ref-sync-blend", type=float, default=0.05, help="Blend fraction of Hub-merged weights into ref_net on DiLoCo sync when --ref-ema > 0")
    ap.add_argument("--noise-blocks", type=str, default="1", help="Multi-scale piecewise-constant exploration block lengths, e.g. '1:0.25,4:0.35,8:0.40' (breaks low-pass 1/tau white-noise attenuation on physical plants)")
    ap.add_argument("--kl-told-only", action="store_true", help="Apply KL anchor ONLY on told episodes (lets blind episodes freely learn active probing)")
    ap.add_argument("--reward-mode", choices=("raw", "hold_norm", "h5_score", "h5_log"), default="raw", help="'h5_log' keeps exact linear H5 score derivative up to 4x Hold (s>=-3) + smooth non-saturating log tail; 'h5_score' caps at -1.5*tanh; 'hold_norm' divides loss by max(hold_loss, tau_floor)")
    ap.add_argument("--no-cover-start", dest="cover_start", action="store_false", default=True, help="Disable full-trajectory t=0..win_len cold-start coverage in slice_deterministic_subwindows")
    ap.add_argument("--split-std", action="store_true", help="Use separate learnable exploration log_std for told vs blind episodes")
    ap.add_argument("--dim-scale-std", action="store_true", help="Scale exploration std by sqrt(5/nmv) across 12x5/24x10/48x20 for constant total noise energy")
    ap.add_argument("--blind-init-std", type=float, default=0.10, help="Initial exploration std for blind episodes when --split-std is set")
    ap.add_argument("--dagger-aux", type=float, default=0.12, help="Optional Stage A told-only DAgger auxiliary loss weight in Stage B")
    ap.add_argument("--teacher-bc-prob", type=float, default=0.0, help="Prob of running a pure on-teacher-policy (teacher_mix=1.0, mode=static) clean BC row on synthetic Stage B batches")
    ap.add_argument("--teacher-bc-epochs", type=int, default=1, help="Number of BC epochs over each clean on-policy teacher batch")
    ap.add_argument("--teacher-bc-noise", type=float, default=0.02, help="Small exploration jitter on on-policy teacher rollouts")
    ap.add_argument("--init-std", type=float, default=0.18, help="Initial Gaussian exploration std for Stage B")
    ap.add_argument("--fail-penalty", type=float, default=0.0, help="Optional extra terminal cliff beyond Hflash L_FAIL=500")
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--critic-d", type=int, default=256)
    ap.add_argument("--critic-warm", type=int, default=0, help="Stage B PPO critic-only warmup rows before Actor/MuLoCo updates start")

    # Optimizer, Schedule, Probe, EMA
    ap.add_argument("--opt", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--muon-mom", type=float, default=0.95)
    ap.add_argument("--bias-lr-mult", type=float, default=2.0)
    ap.add_argument("--adamw-lr-mult", type=float, default=1.0, help="LR multiplier on AdamW groups inside MuonAdamW (prevents 1D bias/norm/rel drift vs 2D Muon layers)")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--rel-id-coef", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--total-updates", type=int, default=40000)

    # Budget, Checkpointing, Elastic MuLoCo, Quiet Hours
    ap.add_argument("--rows", type=int, default=10000, help="Outer log rows / iterations to run")
    ap.add_argument("--hours", type=float, default=24.0, help="Wall-clock budget in hours")
    ap.add_argument("--save-every", type=int, default=10, help="Save last.pt every N rows")
    ap.add_argument("--eval-snap-every", type=int, default=20, help="Write eval/rowN.pt snapshot every N rows")
    ap.add_argument("--seed", type=int, default=10_000_000)
    ap.add_argument("--diloco-hub", type=str, default="")
    ap.add_argument("--diloco-h", type=int, default=64)
    ap.add_argument("--diloco-worker", type=str, default="")
    ap.add_argument("--diloco-compress", choices=("int8", "bf16", "fp32"), default="int8")
    ap.add_argument("--diloco-timeout", type=float, default=300.0)
    ap.add_argument("--quiet-hours", type=str, default="")
    ap.add_argument("--quiet-tz", type=str, default="Asia/Shanghai")
    return ap


def _load_or_init_net(a: argparse.Namespace, device: torch.device) -> tuple[SQ.SeqAIO, Optional[dict[str, Any]], bool]:
    """Load resumed checkpoint or hot-start `--init` checkpoint or fresh `SeqAIO`."""
    resumed = False
    ck = None
    last_pt = a.out / "last.pt"
    if a.resume and last_pt.exists():
        ck = N.safe_torch_load(last_pt, map_location="cpu")
        resumed = True
    elif a.init is not None:
        ck = N.safe_torch_load(a.init, map_location="cpu")

    if ck is not None:
        pairs = (ck.get("raw") or ck["model"]).get("pairs")
        if pairs is not None and "seq" in pairs:
            asked, w = SQ.of_buffer(pairs["seq"])
            actor_sd = (ck.get("raw") or ck["model"])["actor"] if resumed else ck["model"]["actor"]
            net = SQ.SeqAIO(asked, w, actor_sd["read.2.weight"].shape[0])
            net.actor.load_state_dict(actor_sd)
            net.unpaired = float(a.unpaired)
            return net.to(device), ck, resumed

    net = SQ.SeqAIO(a.seq, a.w)
    net.unpaired = float(a.unpaired)
    return net.to(device), ck, resumed


def train(argv: Optional[list[str]] = None) -> dict[str, Any]:
    a = _build_parser().parse_args(argv)
    assert_zero_leakage(check_imports=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "eval").mkdir(parents=True, exist_ok=True)

    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)

    # Prevent multi-core OpenMP thread thrashing on small CPU ODE/linear solves and enable TF32 on CUDA
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_num_threads(1)

    net, init_ck, resumed = _load_or_init_net(a, device)
    net.amp = bool(a.amp and device.type == "cuda")
    net.actor.grad_ckpt = bool(a.grad_ckpt)

    # Frozen reference actor: Stage B KL anchor OR Stage A blind-episode anti-forgetting anchor
    ref_net: Optional[SQ.SeqAIO] = None
    if (a.mode in ("ppo", "grpo") and a.kl_coef > 0.0) or (a.mode == "dagger" and a.blind_anchor_coef > 0.0):
        if resumed and a.init is not None and a.init.exists():
            ref_ck = N.safe_torch_load(a.init, map_location="cpu")
            ref_pairs = (ref_ck.get("raw") or ref_ck["model"]).get("pairs")
            if ref_pairs is not None and "seq" in ref_pairs:
                r_asked, r_w = SQ.of_buffer(ref_pairs["seq"])
                r_actor = ref_ck["model"]["actor"]
                ref_net = SQ.SeqAIO(r_asked, r_w, r_actor["read.2.weight"].shape[0]).to(device)
                ref_net.actor.load_state_dict(r_actor)
            else:
                ref_net = copy.deepcopy(net)
        else:
            ref_net = copy.deepcopy(net)
        ref_net.eval()
        for p in ref_net.parameters():
            p.requires_grad_(False)
        ref_net.amp = net.amp

    # EMA shadow copy (saved as `model` in checkpoints for smooth eval/deploy)
    ema = EMA(net, a.ema) if a.ema > 0.0 else None
    if resumed and ema is not None and init_ck is not None and "model" in init_ck and "actor" in init_ck["model"]:
        ema.shadow.actor.load_state_dict(init_ck["model"]["actor"])
        ema.n = int(init_ck.get("ema_n", 0))

    opt = build_actor_optimizer(net, a)
    if float(a.adamw_lr_mult) != 1.0:
        for g in opt.param_groups:
            if g.get("kind") == "adamw":
                g["lr_mult"] = float(g.get("lr_mult", 1.0)) * float(a.adamw_lr_mult)
                g["lr"] = float(g["lr"]) * float(a.adamw_lr_mult)

    # Unpublished-pair DeltaNet linear probe
    rel_probe: Optional[nn.Linear] = None
    rel_popt: Optional[torch.optim.Optimizer] = None
    if a.rel_id_coef > 0.0 and getattr(net.actor, "rel", 0) > 0:
        rel_probe = nn.Linear(SQ.rel_feat_dim(net.actor.rel), 3 if net.actor.rel >= 2 else 2).to(device)
        rel_popt = torch.optim.AdamW(rel_probe.parameters(), lr=3e-3, weight_decay=1e-2, **_fused_kw(rel_probe))
        if init_ck is not None and isinstance(init_ck.get("rel_probe"), dict):
            try:
                rel_probe.load_state_dict(init_ck["rel_probe"])
            except Exception:
                pass
        if resumed and init_ck is not None and isinstance(init_ck.get("rel_popt"), dict):
            try:
                rel_popt.load_state_dict(init_ck["rel_popt"])
            except Exception:
                pass

    # Stage B Belief-Aware Asymmetric Critic & exploration log_std
    critic: Optional[BeliefPrivCritic] = None
    copt: Optional[torch.optim.Optimizer] = None
    log_std: Optional[nn.Parameter] = None
    std_opt: Optional[torch.optim.Optimizer] = None
    if a.mode in ("ppo", "grpo"):
        if a.split_std:
            init_ls = torch.tensor(
                [math.log(max(0.03, float(a.init_std))), math.log(max(0.03, float(a.blind_init_std)))],
                dtype=torch.float32,
                device=device,
            )
        else:
            init_ls = torch.full((1,), math.log(max(0.03, float(a.init_std))), dtype=torch.float32, device=device)
        log_std = nn.Parameter(init_ls)
        if resumed and init_ck is not None and init_ck.get("log_std") is not None:
            saved_ls = init_ck["log_std"].to(device)
            if saved_ls.shape == log_std.shape:
                with torch.no_grad():
                    log_std.copy_(saved_ls)
        std_opt = torch.optim.Adam([log_std], lr=3e-4)
        if a.mode == "ppo":
            critic = BeliefPrivCritic(d=a.critic_d).to(device)
            copt = torch.optim.AdamW(critic.parameters(), lr=a.critic_lr, weight_decay=1e-4, **_fused_kw(critic))
            if resumed and init_ck is not None and isinstance((init_ck.get("model") or {}).get("critic"), dict):
                try:
                    critic.load_state_dict(init_ck["model"]["critic"])
                except Exception:
                    pass
            if resumed and init_ck is not None and isinstance(init_ck.get("copt"), dict):
                try:
                    copt.load_state_dict(init_ck["copt"])
                except Exception:
                    pass

    if resumed and init_ck is not None and isinstance(init_ck.get("opt"), dict):
        try:
            opt.load_state_dict(init_ck["opt"])
        except Exception:
            pass

    # Elastic MuLoCo Hub Client
    diloco: Optional[DiLoCoClient] = None
    if a.diloco_hub:
        dmeta = (init_ck.get("diloco") or {}) if (resumed and init_ck) else {}
        diloco = DiLoCoClient(
            a.diloco_hub,
            a.diloco_h,
            worker=a.diloco_worker,
            compress=a.diloco_compress,
            timeout=a.diloco_timeout,
            round_idx=int(dmeta.get("round", 0)),
            hub_lr=dmeta.get("hub_lr"),
        )
        pull_res = diloco.pull_weights(net, critic=critic, rel_probe=rel_probe)
        if ema is not None and pull_res.get("pulled"):
            ema.shadow.actor.load_state_dict(net.actor.state_dict())
        if ref_net is not None and a.ref_ema > 0.0 and pull_res.get("pulled"):
            ref_net.actor.load_state_dict(net.actor.state_dict())
        print(dumps(dict(diloco_init=pull_res)), flush=True)

    # Counters
    start_row = int(init_ck.get("iter", 0)) if (resumed and init_ck) else 0
    updates = int(init_ck.get("updates", 0)) if (resumed and init_ck) else 0
    samples = int(init_ck.get("samples", 0)) if (resumed and init_ck) else 0
    prev_hours = float(init_ck.get("hours", 0.0)) if (resumed and init_ck) else 0.0
    t_start = time.time()

    def elapsed_hours() -> float:
        return prev_hours + (time.time() - t_start) / 3600.0

    # Write run.json metadata (compatible with train_status.py & site_progress.py)
    run_meta = sanitize_paths(
        dict(
            trainer="nodiff",
            mode=a.mode,
            seq=SQ.said(SQ.spec(SQ.of_buffer(net.pairs.seq)[0])),
            w=net.w,
            mixture=a.mixture,
            mech_prob=a.mech_prob,
            unpaired=a.unpaired,
            faults=a.faults,
            stock_p=a.stock_p,
            iz_p=a.iz_p,
            teacher=a.teacher,
            rollout_steps=a.rollout_steps,
            ahead=a.ahead,
            win_len=a.win_len,
            lr=a.lr,
            opt=a.opt,
            kl_coef=a.kl_coef if a.mode != "dagger" else 0.0,
            ref_ema=float(a.ref_ema) if a.mode != "dagger" else 0.0,
            noise_blocks=str(a.noise_blocks) if a.mode != "dagger" else "1",
            kl_told_only=bool(a.kl_told_only),
            reward_mode=a.reward_mode,
            cover_start=bool(a.cover_start),
            adv_gate_teacher=bool(a.adv_gate_teacher),
            onpolicy_teacher_gate=bool(a.onpolicy_teacher_gate),
            anchor_rejected=bool(a.anchor_rejected),
            split_std=bool(a.split_std),
            dim_scale_std=bool(a.dim_scale_std),
            teacher_bc_prob=float(a.teacher_bc_prob),
            gamma=a.gamma if a.mode != "dagger" else None,
            init=str(a.init) if a.init else None,
            diloco_hub=a.diloco_hub or None,
            diloco_worker=a.diloco_worker or None,
        )
    )
    (a.out / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    # Black-box environment factory + async CPU prefetcher
    size_weights = parse_size_weights(a.sizes)
    noise_blocks = parse_noise_blocks(a.noise_blocks)
    batch_by_size = {(12, 5): a.batch_12, (24, 10): a.batch_24, (48, 20): a.batch_48}
    need_teacher = (a.mode == "dagger") or (a.dagger_aux > 0.0)
    seed_base = sanitize_train_seed(a.seed + start_row * 1009 + (hash(a.diloco_worker) & 0xFFFF))
    precompute_baselines = bool(a.adv_gate_teacher) or bool(a.onpolicy_teacher_gate) or (a.reward_mode in ("hold_norm", "h5_score", "h5_log"))
    factory = NoDiffEnvFactory(
        size_weights=size_weights,
        batch_by_size=batch_by_size,
        mixture=a.mixture,
        mech_prob=a.mech_prob,
        mech_batch=a.mech_batch,
        mech_fams_per_batch=a.mech_fams_per_batch,
        unpaired_prob=a.unpaired,
        faults_prob=a.faults,
        stock_p=a.stock_p,
        iz_p=a.iz_p,
        stay_min=a.stay_min,
        stay_max=a.stay_max,
        teacher_mode=a.teacher if need_teacher else None,
        teacher_horizon=a.teacher_horizon,
        teacher_move_suppression=a.teacher_move_supp,
        teacher_relin_every=a.teacher_relin,
        teacher_relin_delay=a.teacher_relin_delay,
        precompute_baselines=precompute_baselines,
        precompute_teacher_baseline=bool(a.adv_gate_teacher) and need_teacher,
        baseline_steps=a.baseline_steps,
        base_seed=seed_base,
    )
    prefetch = AsyncBatchPrefetcher(factory, workers=a.prefetch_workers, maxsize=a.prefetch_size)
    if a.prefetch_workers > 0:
        prefetch.start()

    replay = SequenceReplayBuffer(max_chunks_per_size=a.replay_chunks)
    ret_scale = RunningScale(init_scale=15.0)
    if resumed and init_ck is not None and isinstance(init_ck.get("ret_scale"), dict):
        ret_scale.load_state_dict(init_ck["ret_scale"])
    sample_rng = torch.Generator(device="cpu").manual_seed(seed_base + 7)
    metrics_path = a.out / "metrics.jsonl"

    def _tb_for_dims(dims: tuple[int, int]) -> int:
        if dims == (48, 20):
            return max(2, a.train_batch // 4)
        if dims == (24, 10):
            return max(4, a.train_batch // 2)
        return max(4, a.train_batch)

    def _save_ckpt(name: str) -> None:
        shown = ema.shadow if ema is not None else net
        model_d: dict[str, Any] = dict(
            actor={k: v.detach().cpu() for k, v in shown.actor.state_dict().items()},
            pairs={k: v.detach().cpu() for k, v in shown.pairs.state_dict().items()},
        )
        if critic is not None:
            model_d["critic"] = {k: v.detach().cpu() for k, v in critic.state_dict().items()}
        payload: dict[str, Any] = dict(
            model=model_d,
            opt=opt.state_dict(),
            iter=cur_row,
            updates=updates,
            samples=samples,
            hours=elapsed_hours(),
            config=dict(run_meta, canonical=True),
        )
        if ema is not None:
            payload["raw"] = dict(
                actor={k: v.detach().cpu() for k, v in net.actor.state_dict().items()},
                pairs={k: v.detach().cpu() for k, v in net.pairs.state_dict().items()},
            )
            payload["ema_n"] = ema.n
        if rel_probe is not None and rel_popt is not None:
            payload["rel_probe"] = {k: v.detach().cpu() for k, v in rel_probe.state_dict().items()}
            payload["rel_popt"] = rel_popt.state_dict()
        if copt is not None:
            payload["copt"] = copt.state_dict()
        if log_std is not None:
            payload["log_std"] = log_std.detach().cpu()
            payload["ret_scale"] = ret_scale.state_dict()
        if diloco is not None:
            payload["diloco"] = diloco.state_meta()
        atomic_save(payload, a.out / f"{name}.pt")

    def _save_eval_snap(row_idx: int) -> None:
        shown = ema.shadow if ema is not None else net
        snap = dict(
            model=dict(
                actor=pack_eval_state(shown.actor.state_dict()),
                pairs={k: v.detach().cpu() for k, v in shown.pairs.state_dict().items()},
            ),
            config=dict(run_meta, canonical=True),
            iter=row_idx,
            hours=elapsed_hours(),
            updates=updates,
            samples=samples,
            eval_snap=True,
        )
        atomic_save(snap, a.out / "eval" / f"row{row_idx}.pt")

    # Active multi-window stay state for Stage A DAgger (carries plant & memory across --stay 2..4!)
    active_ready: Optional[ReadyBatch] = None
    active_stay_left = 0
    active_state = None
    active_h = None
    active_prev = None
    active_h_ref = None
    active_prev_ref = None
    active_k = 0
    cur_row = start_row
    last_log: dict[str, Any] = {}

    try:
        for row_offset in range(1, a.rows + 1):
            if elapsed_hours() >= a.hours:
                break

            # Respect host quiet hours (e.g. guomao 00:00-10:30 Asia/Shanghai)
            if a.quiet_hours:
                wait_s = quiet_sleep_seconds(a.quiet_hours, a.quiet_tz)
                if wait_s > 0.0:
                    print(dumps(dict(quiet_pause=a.quiet_hours, tz=a.quiet_tz, resume_in_s=round(wait_s, 1))), flush=True)
                    _save_ckpt("last")
                    while True:
                        rem = quiet_sleep_seconds(a.quiet_hours, a.quiet_tz)
                        if rem <= 0.0:
                            break
                        time.sleep(min(60.0, rem))
                    if diloco is not None:
                        pull_res = diloco.pull_weights(net, critic=critic, rel_probe=rel_probe)
                        if ema is not None and pull_res.get("pulled"):
                            ema.shadow.actor.load_state_dict(net.actor.state_dict())
                        print(dumps(dict(quiet_resume=pull_res)), flush=True)

            cur_row = start_row + row_offset
            t_row0 = time.time()
            row_updates = 0
            row_env_steps = 0
            row_metrics: dict[str, list[float]] = {}

            def _acc(d: dict[str, Any]) -> None:
                for k_, v_ in d.items():
                    if isinstance(v_, (int, float)) and math.isfinite(float(v_)):
                        row_metrics.setdefault(k_, []).append(float(v_))

            # ------------------------------------------------------------------
            # STAGE A: Online Black-Box DAgger
            # ------------------------------------------------------------------
            if a.mode == "dagger":
                if active_ready is None or active_stay_left <= 0:
                    active_ready = prefetch.get()
                    active_stay_left = active_ready.stay_windows
                    active_state = None
                    active_h = None
                    active_prev = None
                    active_h_ref = None
                    active_prev_ref = None
                    active_k = 0
                elif active_k >= HORIZON:
                    # Cross window boundary cleanly onto next_window when previous chunk ended at HORIZON
                    b_cpu = active_ready.batch.to("cpu") if active_ready.batch.device.type != "cpu" else active_ready.batch
                    b_next = hflash.next_window(b_cpu)
                    active_ready = ReadyBatch(
                        batch=b_next,
                        teacher=active_ready.teacher,
                        dims=active_ready.dims,
                        is_mech=active_ready.is_mech,
                        seed=active_ready.seed,
                        stay_windows=active_ready.stay_windows,
                        unpaired=active_ready.unpaired,
                        hold_loss=active_ready.hold_loss,
                        teacher_loss=active_ready.teacher_loss,
                        teacher_ok=active_ready.teacher_ok,
                        tau_floor=active_ready.tau_floor,
                    )
                    if active_state is not None:
                        st_cpu = active_state.to("cpu") if hasattr(active_state, "to") else active_state
                        active_state = hflash.resume(b_next, st_cpu)
                    if active_ready.teacher is not None:
                        active_ready.teacher.resume(b_next)
                    active_k = 0

                chunk, cinfo = collect_rollout_chunk(
                    net,
                    active_ready,
                    device=device,
                    rollout_steps=a.rollout_steps,
                    snap_stride=a.snap_stride,
                    teacher_mix=a.teacher_mix,
                    teacher_noise=a.teacher_noise,
                    shock_w=a.shock_w,
                    persist_w=a.persist_w,
                    stochastic=False,
                    collect_priv=False,
                    need_teacher=True,
                    need_rel_labels=(rel_probe is not None),
                    reward_mode=a.reward_mode,
                    adv_gate_teacher=bool(a.adv_gate_teacher),
                    onpolicy_teacher_gate=bool(a.onpolicy_teacher_gate),
                    ref_net=(None if a.onpolicy_teacher_gate else ref_net),
                    state_in=active_state,
                    actor_h_in=active_h,
                    actor_prev_in=active_prev,
                    ref_h_in=active_h_ref,
                    ref_prev_in=active_prev_ref,
                    start_k=active_k,
                )
                active_stay_left -= 1
                active_ready = ReadyBatch(
                    batch=cinfo["batch"],
                    teacher=active_ready.teacher,
                    dims=active_ready.dims,
                    is_mech=active_ready.is_mech,
                    seed=active_ready.seed,
                    stay_windows=active_ready.stay_windows,
                    unpaired=active_ready.unpaired,
                    hold_loss=active_ready.hold_loss,
                    teacher_loss=active_ready.teacher_loss,
                    teacher_ok=active_ready.teacher_ok,
                    tau_floor=active_ready.tau_floor,
                )
                active_state = cinfo["state"]
                active_h = cinfo["actor_h"]
                active_prev = cinfo["actor_prev"]
                active_h_ref = cinfo["ref_h"]
                active_prev_ref = cinfo["ref_prev"]
                active_k = cinfo["next_k"]
                # Clear recurrent memory & teacher observer on episodes that tripped during the chunk
                failed_m = cinfo["ever_failed"]
                if bool(failed_m.any()):
                    keep = (~failed_m).to(device=device, dtype=torch.float32)
                    if active_h is not None:
                        active_h = active_h * keep[None, :, None]
                    if active_prev is not None:
                        active_prev = active_prev * keep[:, None]
                    if active_h_ref is not None:
                        active_h_ref = active_h_ref * keep[None, :, None]
                    if active_prev_ref is not None:
                        active_prev_ref = active_prev_ref * keep[:, None]
                    if active_ready.teacher is not None:
                        active_ready.teacher.restart(failed_m)

                row_env_steps += int(cinfo["env_steps"])
                _acc(
                    dict(
                        h5_loss=cinfo["mean_h5_loss"],
                        fail=cinfo["fail_rate"],
                        roll_act_rms=cinfo["act_rms"],
                        roll_act_sat=cinfo["act_sat"],
                        bc_t_rms=cinfo["teacher_act_rms"],
                        bc_t_sat=cinfo["teacher_act_sat"],
                        tgate=cinfo["teacher_gate_frac"],
                        is_mech=1.0 if chunk.is_mech else 0.0,
                    )
                )

                if a.onpolicy_teacher_gate:
                    # Clean full-trajectory (t = 0..L-1) deterministic tiling with exact ahead=w context
                    # and truncation-matched ref_net.steps_parallel anchor on blind/drift/rejected episodes!
                    mbs_cpu = slice_deterministic_subwindows(
                        [chunk],
                        ahead=a.ahead,
                        win_len=a.win_len,
                        batch_size=_tb_for_dims(chunk.dims),
                        rng=sample_rng,
                        cover_start=bool(a.cover_start),
                    )
                    if ref_net is not None and a.blind_anchor_coef > 0.0:
                        ref_net.eval()
                        with torch.no_grad():
                            for mb_c in mbs_cpu:
                                mb_d = move_minibatch(mb_c, device)
                                rmean_p, _, _, _ = ref_net.steps_parallel(
                                    mb_d["obs"],
                                    mb_d["prev"],
                                    mem_in=mb_d["mem_in"],
                                    rel0=mb_d["rel0"],
                                    ahead=mb_d["ahead"],
                                    need_read=False,
                                    grad_ckpt=False,
                                    return_aux=False,
                                )
                                mb_c["ref_mean"] = rmean_p.cpu()
                    for _ in range(max(1, int(a.dagger_epochs))):
                        order = torch.randperm(len(mbs_cpu), generator=sample_rng).tolist() if len(mbs_cpu) > 1 else [0]
                        for mi in order:
                            cur_lr = (
                                diloco.hub_lr
                                if (diloco is not None and diloco.hub_lr is not None)
                                else _lr_schedule(updates, a.total_updates, a.lr, a.warmup)
                            )
                            _set_opt_lr(opt, cur_lr)
                            mb = move_minibatch(mbs_cpu[mi], device)
                            ust = dagger_update_step(
                                net,
                                opt,
                                mb,
                                huber_beta=a.huber_beta,
                                smooth_act=a.smooth_act,
                                blind_anchor_coef=a.blind_anchor_coef,
                                anchor_rejected=bool(a.anchor_rejected),
                                rel_probe=rel_probe,
                                rel_popt=rel_popt,
                                rel_id_coef=a.rel_id_coef,
                                clip=a.clip,
                                grad_ckpt=a.grad_ckpt,
                            )
                            if ema is not None:
                                ema.update(net)
                            updates += 1
                            row_updates += 1
                            _acc(ust)
                else:
                    replay.add(chunk)
                    for _ in range(max(1, int(a.updates_per_chunk))):
                        cur_lr = (
                            diloco.hub_lr
                            if (diloco is not None and diloco.hub_lr is not None)
                            else _lr_schedule(updates, a.total_updates, a.lr, a.warmup)
                        )
                        _set_opt_lr(opt, cur_lr)
                        avail = replay.sizes_ready()
                        # Bias 50% toward just-collected dims so on-policy DAgger stays ultra-fresh
                        pick_dims = chunk.dims if float(torch.rand(1, generator=sample_rng).item()) < 0.5 else avail[int(torch.randint(len(avail), (1,), generator=sample_rng).item())]
                        mb = replay.sample_subwindow(
                            ahead=a.ahead,
                            win_len=a.win_len,
                            batch_size=_tb_for_dims(pick_dims),
                            dims=pick_dims,
                            rng=sample_rng,
                            device=device,
                        )
                        ust = dagger_update_step(
                            net,
                            opt,
                            mb,
                            huber_beta=a.huber_beta,
                            smooth_act=a.smooth_act,
                            blind_anchor_coef=a.blind_anchor_coef,
                            anchor_rejected=bool(a.anchor_rejected),
                            rel_probe=rel_probe,
                            rel_popt=rel_popt,
                            rel_id_coef=a.rel_id_coef,
                            clip=a.clip,
                            grad_ckpt=a.grad_ckpt,
                        )
                        if ema is not None:
                            ema.update(net)
                        updates += 1
                        row_updates += 1
                        _acc(ust)

            # ------------------------------------------------------------------
            # STAGE B: Belief-Aware Asymmetric PPO / GRPO (+ optional clean on-policy StaticMPC BC)
            # ------------------------------------------------------------------
            else:
                assert log_std is not None and std_opt is not None
                ready = prefetch.get()
                critic_only = (
                    a.mode == "ppo"
                    and a.critic_warm > 0
                    and cur_row <= a.critic_warm
                    and not (diloco is not None and diloco.round > 0)
                )
                do_teacher_bc = (
                    a.mode == "ppo"
                    and not critic_only
                    and float(a.teacher_bc_prob) > 0.0
                    and has_bc_eligible_episodes(ready)
                    and float(torch.rand(1, generator=sample_rng).item()) < float(a.teacher_bc_prob)
                )

                if do_teacher_bc:
                    bc_teacher = PublicMPCTeacher(
                        ready.batch,
                        mode="static",
                        horizon=a.teacher_horizon,
                        move_suppression=a.teacher_move_supp,
                        relinearize_every=0,
                    )
                    bc_ready = ReadyBatch(
                        batch=ready.batch,
                        teacher=bc_teacher,
                        dims=ready.dims,
                        is_mech=ready.is_mech,
                        seed=ready.seed,
                        stay_windows=1,
                        unpaired=ready.unpaired,
                        hold_loss=ready.hold_loss,
                        teacher_loss=None,
                        teacher_ok=None,
                        tau_floor=ready.tau_floor,
                    )
                    chunk, cinfo = collect_rollout_chunk(
                        net,
                        bc_ready,
                        device=device,
                        rollout_steps=a.rollout_steps,
                        snap_stride=a.snap_stride,
                        teacher_mix=1.0,
                        teacher_noise=a.teacher_bc_noise,
                        shock_w=a.shock_w,
                        persist_w=a.persist_w,
                        stochastic=False,
                        log_std=None,
                        ref_net=None,
                        collect_priv=False,
                        need_teacher=True,
                        need_rel_labels=(rel_probe is not None),
                        reward_mode=a.reward_mode,
                        onpolicy_teacher_gate=True,
                    )
                    row_env_steps += int(cinfo["env_steps"])
                    _acc(
                        dict(
                            h5_loss=cinfo["mean_h5_loss"],
                            fail=cinfo["fail_rate"],
                            roll_act_rms=cinfo["act_rms"],
                            bc_t_rms=cinfo["teacher_act_rms"],
                            bc_t_sat=cinfo["teacher_act_sat"],
                            tgate=cinfo["teacher_gate_frac"],
                            uscale=cinfo["unit_scale_med"],
                            is_mech=0.0,
                            is_bc=1.0,
                        )
                    )
                    mbs_cpu = slice_deterministic_subwindows(
                        [chunk],
                        ahead=a.ahead,
                        win_len=a.win_len,
                        batch_size=_tb_for_dims(ready.dims),
                        rng=sample_rng,
                        cover_start=bool(a.cover_start),
                    )
                    for _ in range(max(1, int(a.teacher_bc_epochs))):
                        order = torch.randperm(len(mbs_cpu), generator=sample_rng).tolist() if len(mbs_cpu) > 1 else [0]
                        for mi in order:
                            cur_lr = (
                                diloco.hub_lr
                                if (diloco is not None and diloco.hub_lr is not None)
                                else _lr_schedule(updates, a.total_updates, a.lr, a.warmup)
                            )
                            _set_opt_lr(opt, cur_lr)
                            mb = move_minibatch(mbs_cpu[mi], device)
                            ust = dagger_update_step(
                                net,
                                opt,
                                mb,
                                huber_beta=a.huber_beta,
                                smooth_act=a.smooth_act,
                                blind_anchor_coef=0.0,
                                rel_probe=rel_probe,
                                rel_popt=rel_popt,
                                rel_id_coef=a.rel_id_coef,
                                clip=a.clip,
                                grad_ckpt=a.grad_ckpt,
                            )
                            if ema is not None:
                                ema.update(net)
                            updates += 1
                            row_updates += 1
                            _acc(ust)
                else:
                    stage_b_chunks: list[TrajectoryChunk] = []
                    u_nb = float(torch.rand(1, generator=sample_rng).item())
                    cum_nb = 0.0
                    cur_nb = noise_blocks[-1][0]
                    for k_nb, p_nb in noise_blocks:
                        cum_nb += p_nb
                        if u_nb <= cum_nb:
                            cur_nb = k_nb
                            break

                    if a.mode == "ppo":
                        assert critic is not None and copt is not None
                        chunk, cinfo = collect_rollout_chunk(
                            net,
                            ready,
                            device=device,
                            rollout_steps=a.rollout_steps,
                            snap_stride=a.snap_stride,
                            teacher_mix=0.0,
                            shock_w=a.shock_w,
                            persist_w=a.persist_w,
                            stochastic=True,
                            log_std=log_std,
                            ref_net=None,
                            collect_priv=True,
                            need_teacher=(a.dagger_aux > 0.0),
                            need_rel_labels=(rel_probe is not None),
                            fail_penalty=a.fail_penalty,
                            gamma=a.gamma,
                            absorbing_fail=True,
                            reward_mode=a.reward_mode,
                            adv_gate_teacher=bool(a.adv_gate_teacher),
                            split_std=bool(a.split_std),
                            dim_scale_std=bool(a.dim_scale_std),
                            noise_block=cur_nb,
                            clear_rooms_after=True,
                        )
                        gae_stats = compute_gae_for_chunk(
                            chunk,
                            cinfo["bootstrap_feats"],
                            critic,
                            device=device,
                            gamma=a.gamma,
                            lam=a.gae_lam,
                            ret_scale=ret_scale,
                        )
                        stage_b_chunks.append(chunk)
                        row_env_steps += int(cinfo["env_steps"])
                        _acc(
                            dict(
                                h5_loss=cinfo["mean_h5_loss"],
                                fail=cinfo["fail_rate"],
                                roll_act_rms=cinfo["act_rms"],
                                tgate=cinfo["teacher_gate_frac"],
                                uscale=cinfo["unit_scale_med"],
                                noise_block=float(cur_nb),
                                is_mech=1.0 if chunk.is_mech else 0.0,
                                is_bc=0.0,
                                **gae_stats,
                            )
                        )
                    else:
                        # GRPO: G independent rollouts on the EXACT SAME plant batch (and identical noise_block!)
                        # When teacher isn't needed (pure RL), batch all G replicas into one (G*B) pass for ~3-4x speedup.
                        g_cnt = max(2, int(a.grpo_group))
                        need_t_grpo = a.dagger_aux > 0.0 and ready.teacher is not None
                        if not need_t_grpo:
                            group_chunks, ci_grp = collect_grpo_group_chunks(
                                net,
                                ready,
                                group_size=g_cnt,
                                device=device,
                                rollout_steps=a.rollout_steps,
                                snap_stride=a.snap_stride,
                                teacher_mix=0.0,
                                shock_w=a.shock_w,
                                persist_w=a.persist_w,
                                stochastic=True,
                                log_std=log_std,
                                ref_net=None,
                                collect_priv=False,
                                need_teacher=False,
                                need_rel_labels=(rel_probe is not None),
                                fail_penalty=a.fail_penalty,
                                gamma=a.gamma,
                                absorbing_fail=True,
                                reward_mode=a.reward_mode,
                                adv_gate_teacher=bool(a.adv_gate_teacher),
                                split_std=bool(a.split_std),
                                dim_scale_std=bool(a.dim_scale_std),
                                noise_block=cur_nb,
                                clear_rooms_after=True,
                            )
                            row_env_steps += int(ci_grp["env_steps"])
                            _acc(
                                dict(
                                    h5_loss=ci_grp["mean_h5_loss"],
                                    fail=ci_grp["fail_rate"],
                                    roll_act_rms=ci_grp["act_rms"],
                                )
                            )
                        else:
                            group_chunks = []
                            for gi in range(g_cnt):
                                ch_g, ci_g = collect_rollout_chunk(
                                    net,
                                    ready,
                                    device=device,
                                    rollout_steps=a.rollout_steps,
                                    snap_stride=a.snap_stride,
                                    teacher_mix=0.0,
                                    shock_w=a.shock_w,
                                    persist_w=a.persist_w,
                                    stochastic=True,
                                    log_std=log_std,
                                    ref_net=None,
                                    collect_priv=False,
                                    need_teacher=True,
                                    need_rel_labels=(rel_probe is not None),
                                    fail_penalty=a.fail_penalty,
                                    gamma=a.gamma,
                                    absorbing_fail=True,
                                    reward_mode=a.reward_mode,
                                    adv_gate_teacher=bool(a.adv_gate_teacher),
                                    split_std=bool(a.split_std),
                                    dim_scale_std=bool(a.dim_scale_std),
                                    noise_block=cur_nb,
                                    rng_seed=ready.seed + gi * 10007,
                                    clear_rooms_after=True,
                                )
                                group_chunks.append(ch_g)
                                row_env_steps += int(ci_g["env_steps"])
                                _acc(dict(h5_loss=ci_g["mean_h5_loss"], fail=ci_g["fail_rate"], roll_act_rms=ci_g["act_rms"]))
                        grpo_stats = compute_grpo_group_advantages(group_chunks, gamma=a.gamma, ret_scale=ret_scale)
                        _acc(dict(noise_block=float(cur_nb), is_mech=1.0 if ready.is_mech else 0.0, is_bc=0.0, **grpo_stats))
                        stage_b_chunks.extend(group_chunks)

                    mbs_cpu = slice_deterministic_subwindows(
                        stage_b_chunks,
                        ahead=a.ahead,
                        win_len=a.win_len,
                        batch_size=_tb_for_dims(ready.dims),
                        rng=sample_rng,
                        cover_start=bool(a.cover_start),
                    )

                    # Anchor exact per-MV `old_logp_mv`, truncation-free `act_raw = mean_p + std * act_eps`,
                    # and truncation-matched `ref_mean` inside `steps_parallel` ONCE before PPO epochs so:
                    #   1. Epoch-0 importance ratio == 1.0000 and score gradient == eps / std (zero 384-vs-64 drift!)
                    #   2. KL anchor `mean - ref_mean` uses identical `ahead` window (zero integrating-loop bias!)
                    if not critic_only:
                        net.eval()
                        if ref_net is not None:
                            ref_net.eval()
                        with torch.no_grad():
                            for mb_c in mbs_cpu:
                                mb_d = move_minibatch(mb_c, device)
                                mean_p, _, mask_p, _ = net.steps_parallel(
                                    mb_d["obs"],
                                    mb_d["prev"],
                                    mem_in=mb_d["mem_in"],
                                    rel0=mb_d["rel0"],
                                    ahead=mb_d["ahead"],
                                    need_read=False,
                                    grad_ckpt=False,
                                    return_aux=False,
                                )
                                b_p, t_p, nmv_p = mean_p.shape
                                ls_p = _expand_log_std(
                                    log_std.detach(),
                                    mb_d.get("told_mask"),
                                    b_p,
                                    t_p,
                                    nmv_p,
                                    split_std=bool(a.split_std),
                                    dim_scale_std=bool(a.dim_scale_std),
                                )
                                nb_p = max(1, int(mb_d.get("noise_block", 1)))
                                if nb_p > 1 and (t_p % nb_p == 0) and (mb_d.get("act_eps") is not None):
                                    mean_b, _ = _block_reduce_mean(mean_p, mb_d["step_valid"].float(), nb_p)
                                    ls_b = ls_p[:, ::nb_p, :]
                                    mask_b = mask_p[:, ::nb_p, :]
                                    eps_b = mb_d["act_eps"][:, ::nb_p, :]
                                    std_b = ls_b.exp().clamp(0.02, 0.75)
                                    z_anc_b = mean_b + std_b * eps_b
                                    mb_c["act_raw_blk"] = z_anc_b.cpu()
                                    old_lp_mv, _ = squashed_gaussian_log_prob_per_mv(mean_b, ls_b, z_anc_b, mask_b)
                                    mb_c["old_logp_mv"] = old_lp_mv.cpu()
                                else:
                                    if mb_d.get("act_eps") is not None:
                                        std_p = ls_p.exp().clamp(0.02, 0.75)
                                        z_anc = mean_p + std_p * mb_d["act_eps"]
                                        mb_c["act_raw"] = z_anc.cpu()
                                    else:
                                        z_anc = mb_d["act_raw"]
                                    old_lp_mv, _ = squashed_gaussian_log_prob_per_mv(mean_p, ls_p, z_anc, mask_p)
                                    mb_c["old_logp_mv"] = old_lp_mv.cpu()
                                if ref_net is not None and a.kl_coef > 0.0:
                                    rmean_p, _, _, _ = ref_net.steps_parallel(
                                        mb_d["obs"],
                                        mb_d["prev"],
                                        mem_in=mb_d["mem_in"],
                                        rel0=mb_d["rel0"],
                                        ahead=mb_d["ahead"],
                                        need_read=False,
                                        grad_ckpt=False,
                                        return_aux=False,
                                    )
                                    mb_c["ref_mean"] = rmean_p.cpu()

                    kl_tripped = False
                    ga = max(1, int(a.grad_accum))
                    for ep in range(max(1, int(a.ppo_epochs))):
                        if kl_tripped:
                            break
                        order = torch.randperm(len(mbs_cpu), generator=sample_rng).tolist() if len(mbs_cpu) > 1 else [0]
                        n_ord = len(order)
                        ep_kls: list[float] = []
                        for idx_o, mi in enumerate(order):
                            chunk_pos = idx_o % ga
                            chunk_start = idx_o - chunk_pos
                            chunk_len = min(ga, n_ord - chunk_start)
                            is_first_acc = chunk_pos == 0
                            is_last_acc = (chunk_pos + 1) == chunk_len
                            if is_first_acc:
                                cur_lr = (
                                    diloco.hub_lr
                                    if (diloco is not None and diloco.hub_lr is not None)
                                    else _lr_schedule(updates, a.total_updates, a.lr, a.warmup)
                                )
                                _set_opt_lr(opt, cur_lr)
                            mb = move_minibatch(mbs_cpu[mi], device)
                            ust = rl_update_step(
                                net,
                                log_std,
                                opt,
                                std_opt,
                                mb,
                                critic=critic,
                                copt=copt,
                                rel_probe=rel_probe,
                                rel_popt=rel_popt,
                                clip_eps=a.clip_eps,
                                dual_clip_c=a.dual_clip_c,
                                ent_coef=a.ent_coef,
                                kl_coef=a.kl_coef,
                                kl_told_only=bool(a.kl_told_only),
                                split_std=bool(a.split_std),
                                dim_scale_std=bool(a.dim_scale_std),
                                dagger_aux=a.dagger_aux,
                                smooth_act=a.smooth_act,
                                huber_beta=a.huber_beta,
                                rel_id_coef=a.rel_id_coef,
                                clip=a.clip,
                                grad_ckpt=a.grad_ckpt,
                                critic_only=critic_only,
                                zero_grad_first=is_first_acc,
                                do_step=is_last_acc,
                                loss_scale=1.0 / float(chunk_len),
                            )
                            if not critic_only:
                                ep_kls.append(ust["approx_kl"])
                                if is_last_acc:
                                    if ema is not None:
                                        ema.update(net)
                                    if ref_net is not None and a.ref_ema > 0.0:
                                        with torch.no_grad():
                                            ra = 1.0 - float(a.ref_ema)
                                            for pr, p in zip(ref_net.actor.parameters(), net.actor.parameters()):
                                                pr.lerp_(p, ra)
                                    updates += 1
                                    row_updates += 1
                                else:
                                    ust.pop("grad_norm", None)
                            _acc(ust)
                        if not critic_only and a.target_kl > 0.0 and ep_kls:
                            if (sum(ep_kls) / len(ep_kls)) > float(a.target_kl):
                                kl_tripped = True

            samples += row_env_steps

            # Elastic MuLoCo sync at clean row boundary (skip empty actor deltas during --critic-warm)
            diloco_res = None
            if diloco is not None and row_updates > 0:
                diloco.record(row_updates, row_env_steps)
                diloco_res = diloco.maybe_sync(net, critic, rel_probe=rel_probe)
                if diloco_res and diloco_res.get("accepted"):
                    if ema is not None:
                        # Gently align EMA toward Hub-merged global actor to prevent stale drift
                        ema.update(net)
                    if ref_net is not None and a.ref_ema > 0.0 and float(a.ref_sync_blend) > 0.0:
                        # Keep mirror-descent trust region smoothly synchronized behind Hub frontier
                        blend = min(1.0, max(0.0, float(a.ref_sync_blend)))
                        with torch.no_grad():
                            for pr, p in zip(ref_net.actor.parameters(), net.actor.parameters()):
                                pr.lerp_(p, blend)

            row_s = round(time.time() - t_row0, 2)
            cur_lr_val = float(opt.param_groups[0]["lr"])
            rec: dict[str, Any] = dict(
                iter=cur_row,
                mode=a.mode,
                updates=updates,
                samples=samples,
                hours=round(elapsed_hours(), 4),
                t_row=row_s,
                lr=round(cur_lr_val, 8),
            )
            for k_, vs in row_metrics.items():
                rec[k_] = round(sum(vs) / len(vs), 5)
            if diloco_res is not None:
                rec["diloco"] = diloco_res

            line = dumps(rec)
            with metrics_path.open("a", encoding="utf-8") as fp:
                fp.write(line + "\n")
            print(line, flush=True)
            last_log = rec

            if cur_row % max(1, a.save_every) == 0:
                _save_ckpt("last")
            if a.eval_snap_every > 0 and cur_row % a.eval_snap_every == 0:
                _save_eval_snap(cur_row)
    finally:
        prefetch.stop()

    _save_ckpt("last")
    return last_log


def main() -> None:
    train()


if __name__ == "__main__":
    main()
