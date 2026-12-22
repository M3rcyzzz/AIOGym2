"""Self-contained Pure-RL V5 Loss, Tail-Preserving Cost & Advantage Engine (`aio/m4/rl_v5.py`).

Solves the optimization & gradient pathologies of AIO M.4 (`DirectRL`):
  1. **Tail-preserving operating cost** `compute_tail_preserving_cost(raw_op, scale=2.0) = log1p(raw_op / scale)`:
     preserves strong gradient signal across high-cost regimes (`raw_op = 16..100+`) instead of
     `bounded_lex`'s `1 / (1 + x / B)^2` quadratic tail collapse (`25x..676x` gradient squashing).
  2. **Separated RLOO / Privileged-Critic GAE Advantages** `compute_separated_rloo_gae_advantages(...)`:
     - Separates bounded survival/trip advantage (`adv_surv in [-2.0, +2.0]`, NEVER `-1536`!)
       from discounted operational return-to-go (`gamma=0.992`, `tail_mask_steps=64`).
     - Optionally fuses asymmetric `M5PrivilegedCritic` GAE(`gamma=0.992, lambda=0.95`) — 100% pure RL,
       ZERO MPC teacher, critic discarded at deploy.
     - Optional worst-25% CVaR unit upweighting (`cvar_weight`) so hard integrating/faulted plants
       receive real gradient mass instead of drowning under easy units.
     - Per-batch RMS normalization + clipping `[-3.0, +3.0]` keeping `adv_rms ~= 1.0`.
  3. **Dual-Clip PPO + Exact Gaussian KL to EMA Actor + Entropy + AuxSysID Combiner**
     `ppo_dual_clip_ema_kl_loss(...)` and pure on-device `update_ema(ema_model, model, tau=0.02)`.

Pure on-device tensor ops: ZERO `.item()`, `.nonzero()`, or CPU syncs in forward/loss.
"""
from __future__ import annotations

import math
from typing import Optional, Union

import torch
from torch import nn
import torch.nn.functional as F


def compute_tail_preserving_cost(raw_op: torch.Tensor, *, scale: float = 2.0) -> torch.Tensor:
    """Smooth log-compressed operating cost `log1p(raw_op / scale)` preserving tail gradients.

    Unlike `bounded_lex(B) = B * x / (B + x)` whose slope decays quadratically as `(B / (B + x))^2`,
    `log1p(x / scale)` decays only linearly as `1 / (scale + x)`, preserving strong corrective
    gradient signal on high-cost excursions (`raw_op = 16..100+`).
    """
    sc = float(scale)
    if not math.isfinite(sc) or sc <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    return torch.log1p(raw_op.clamp_min(0.0) / sc)


def gaussian_logp(
    action: torch.Tensor,
    mu: torch.Tensor,
    std: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    sum_last_dim: bool = False,
) -> torch.Tensor:
    """Compute per-element (or summed) Gaussian log-probability `log N(action | mu, std^2)`."""
    s = std.float().clamp_min(1e-5)
    diff = (action.float() - mu.float()) / s
    lp = -0.5 * (diff.pow(2) + 2.0 * torch.log(s) + math.log(2.0 * math.pi))
    if mask is not None:
        lp = lp * mask.to(device=lp.device, dtype=lp.dtype)
    if sum_last_dim:
        return lp.sum(dim=-1)
    return lp


def _discounted_rtg(reward: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute exact discounted return-to-go `G_t = sum_{k=t}^{T-1} gamma^{k-t} r_k` for `(N, T)`."""
    n, t_len = reward.shape
    g = float(gamma)
    rtg = torch.empty_like(reward)
    running = reward.new_zeros((n,))
    for ti in range(t_len - 1, -1, -1):
        running = reward[:, ti] + g * running
        rtg[:, ti] = running
    return rtg


def _compute_gae(
    reward: torch.Tensor,
    values: torch.Tensor,
    not_done: torch.Tensor,
    *,
    gamma: float = 0.992,
    gae_lambda: float = 0.95,
    last_value: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact Generalized Advantage Estimation `(gae, value_targets)` for `(N, T)`."""
    n, t_len = reward.shape
    g = float(gamma)
    lam = float(gae_lambda)
    val = values.float()
    nd = not_done.float()
    if val.shape[1] == t_len + 1:
        v_cur = val[:, :-1]
        v_next_seq = val[:, 1:]
    elif val.shape[1] == t_len:
        v_cur = val
        lv = torch.zeros((n, 1), device=val.device, dtype=val.dtype) if last_value is None else last_value.float().reshape(n, 1)
        v_next_seq = torch.cat((val[:, 1:], lv), dim=1)
    else:
        raise ValueError(f"Expected values shape {(n, t_len)} or {(n, t_len + 1)}, got {tuple(val.shape)}")

    gae = torch.empty_like(reward)
    running = reward.new_zeros((n,))
    for ti in range(t_len - 1, -1, -1):
        delta = reward[:, ti] + g * v_next_seq[:, ti] * nd[:, ti] - v_cur[:, ti]
        running = delta + g * lam * nd[:, ti] * running
        gae[:, ti] = running
    value_targets = gae + v_cur
    return gae, value_targets


def compute_separated_rloo_gae_advantages(
    raw_op: torch.Tensor,
    events: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    groups: int = 1,
    started_live: Optional[torch.Tensor] = None,
    values: Optional[torch.Tensor] = None,
    last_value: Optional[torch.Tensor] = None,
    cost_scale: float = 2.0,
    gamma: float = 0.992,
    gae_lambda: float = 0.95,
    gae_mix: float = 1.0,
    tail_mask_steps: int = 64,
    surv_weight: float = 1.5,
    surv_clip: float = 2.0,
    cvar_weight: float = 0.0,
    cvar_frac: float = 0.25,
    adv_clip: float = 3.0,
) -> dict[str, torch.Tensor]:
    """Compute separated operational + bounded-survival advantages (RLOO and/or Privileged-Critic GAE).

    Args:
        raw_op: `(NG, T)` uncompressed live per-tick operating cost (>= 0).
        events: `(NG, T)` binary indicator (`1` on first unplanned trip / numeric failure tick, else `0`).
        active_mask: `(NG, T)` binary mask (`1` while trajectory is live & controllable, else `0`).
        groups: Number of sibling rollout forks `G` per base plant (`NG = B * G`).
        started_live: Optional `(NG,)` binary/bool mask of handover-eligible units (default all 1).
        values: Optional `(NG, T)` or `(NG, T+1)` privileged critic value estimates for GAE.
        last_value: Optional `(NG,)` bootstrap value when `values` has shape `(NG, T)`.
        cost_scale: Scale for `compute_tail_preserving_cost(raw_op, scale=cost_scale)`.
        gamma: Discount factor (`0.992`).
        gae_lambda: GAE trace decay (`0.95`).
        gae_mix: Weight on GAE vs RLOO when BOTH `values is not None` and `groups >= 2`.
        tail_mask_steps: Number of trailing horizon ticks masked out when `T > tail_mask_steps` (`64`).
        surv_weight: Weight on separated survival contrast before clamping to `[-surv_clip, +surv_clip]`.
        surv_clip: Strict hard bound on survival advantage magnitude (`2.0` -> `[-2.0, +2.0]`).
        cvar_weight: Extra weight on worst-`cvar_frac` (25%) units (`0.0` disables CVaR upweighting).
        cvar_frac: Fraction of hardest base units upweighted by `1 + cvar_weight` (`0.25`).
        adv_clip: Final symmetric advantage clip (`3.0` -> `[-3.0, +3.0]`).

    Returns:
        Dict with `adv`, `adv_op`, `adv_surv`, `valid_mask`, `unit_weights`, `adv_rms`, `cost_op`,
        and (when `values is not None`) `value_targets`.
    """
    ng, t_len = raw_op.shape
    dev = raw_op.device
    g = int(groups)
    if g < 1 or (ng % g) != 0:
        raise ValueError(f"Trajectory count {ng} must be divisible by groups={g} >= 1")
    b = ng // g

    act = (active_mask.to(device=dev, dtype=torch.float32) > 0.5).float()
    sl = (
        torch.ones((ng, 1), device=dev, dtype=torch.float32)
        if started_live is None
        else (started_live.to(device=dev, dtype=torch.float32) > 0.5).float().reshape(ng, 1)
    )
    ev = events.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0) * sl

    # Tail horizon mask: exclude last `tail_mask_steps` ticks ONLY when T > tail_mask_steps
    tail_keep = torch.ones((1, t_len), device=dev, dtype=torch.float32)
    tm = int(tail_mask_steps)
    if tm > 0 and t_len > tm:
        tail_keep[:, t_len - tm :] = 0.0
    valid_mask = act * sl * tail_keep

    # 1. Tail-preserving operational cost stream & discounted return-to-go
    cost_op = compute_tail_preserving_cost(raw_op.float(), scale=cost_scale) * act
    reward_op = -cost_op

    adv_rloo: Optional[torch.Tensor] = None
    if g >= 2:
        rtg = _discounted_rtg(reward_op, gamma=gamma)
        rtg_g = rtg.view(b, g, t_len)
        base_op = (rtg_g.sum(dim=1, keepdim=True) - rtg_g) / float(g - 1)
        adv_rloo = (rtg_g - base_op).reshape(ng, t_len) * valid_mask

    adv_gae: Optional[torch.Tensor] = None
    value_targets: Optional[torch.Tensor] = None
    if values is not None:
        # Transition terminates when an unplanned event occurs on tick t or trajectory is already inactive
        not_done = act * (1.0 - ev)
        adv_gae, value_targets = _compute_gae(
            reward_op,
            values,
            not_done,
            gamma=gamma,
            gae_lambda=gae_lambda,
            last_value=last_value,
        )
        adv_gae = adv_gae * valid_mask

    if adv_gae is not None and adv_rloo is not None:
        mix = float(min(max(gae_mix, 0.0), 1.0))
        adv_op_raw = (1.0 - mix) * adv_rloo + mix * adv_gae
    elif adv_gae is not None:
        adv_op_raw = adv_gae
    elif adv_rloo is not None:
        adv_op_raw = adv_rloo
    else:
        # Single-fork fallback without critic: batch-centered discounted return-to-go
        rtg = _discounted_rtg(reward_op, gamma=gamma)
        v_sum = valid_mask.sum().clamp_min(1.0)
        mean_rtg = (rtg * valid_mask).sum() / v_sum
        adv_op_raw = (rtg - mean_rtg) * valid_mask

    # Standardize operational stream cleanly so survival weight is scale-calibrated across horizons
    v_sum = valid_mask.sum().clamp_min(1.0)
    op_rms = torch.sqrt((adv_op_raw.pow(2) * valid_mask).sum() / v_sum + 1e-8)
    adv_op = (adv_op_raw / op_rms) * valid_mask

    # 2. Separated Bounded Survival / Trip Advantage strictly in [-surv_clip, +surv_clip] (default [-2, +2])
    #    Causal future-event indicator: 1 on ticks t <= t_ev, 0 after t_ev or if survived.
    ev_rem = ev.flip(1).cumsum(1).flip(1).clamp(0.0, 1.0)
    surv_stream = 1.0 - ev_rem  # 1 if no future trip, 0 if trip occurs at >= t
    if g >= 2:
        # Sibling episode survival baseline (strictly independent of branch g's actions)
        surv_ep = (1.0 - ev_rem[:, 0]).view(b, g, 1)
        other_surv = (surv_ep.sum(dim=1, keepdim=True) - surv_ep) / float(g - 1)
        adv_surv_raw = (surv_stream.view(b, g, t_len) - other_surv).reshape(ng, t_len) * valid_mask
    else:
        adv_surv_raw = (-ev_rem) * valid_mask
    s_cap = abs(float(surv_clip))
    adv_surv = (float(surv_weight) * adv_surv_raw).clamp(-s_cap, s_cap) * valid_mask

    # 3. Optional Worst-25% CVaR Unit Upweighting (plant-level average across G forks -> unbiased RLOO!)
    cw = float(cvar_weight)
    if cw > 0.0 and b >= 1:
        # Rank base units by total compressed operating cost + trip penalty
        ep_trip = ev_rem[:, 0]
        ep_score = (cost_op.mean(dim=1) + 2.0 * ep_trip).view(b, g).mean(dim=1)  # (B,)
        k_tail = max(1, min(b, int(math.ceil(b * float(cvar_frac)))))
        thresh = torch.topk(ep_score, k=k_tail, largest=True).values[-1]
        is_tail = (ep_score >= thresh).float()
        w_base = 1.0 + cw * is_tail
        w_base = w_base / w_base.mean().clamp_min(1e-6)
        unit_weights = w_base.repeat_interleave(g).unsqueeze(1)  # (NG, 1)
    else:
        unit_weights = torch.ones((ng, 1), device=dev, dtype=torch.float32)

    # 4. Combine, normalize to unit RMS, and symmetrically clip [-adv_clip, +adv_clip]
    combined = (adv_op + adv_surv) * unit_weights * valid_mask
    comb_rms = torch.sqrt((combined.pow(2) * valid_mask).sum() / v_sum + 1e-8)
    clip_v = abs(float(adv_clip))
    adv = (combined / comb_rms).clamp(-clip_v, clip_v) * valid_mask
    adv_rms = torch.sqrt((adv.pow(2) * valid_mask).sum() / v_sum + 1e-8)

    result: dict[str, torch.Tensor] = dict(
        adv=adv,
        adv_op=adv_op,
        adv_surv=adv_surv,
        valid_mask=valid_mask,
        unit_weights=unit_weights,
        adv_rms=adv_rms.detach(),
        cost_op=cost_op,
    )
    if value_targets is not None:
        result["value_targets"] = value_targets
    return result


def ppo_dual_clip_ema_kl_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    mu: torch.Tensor,
    std: torch.Tensor,
    ema_mu: torch.Tensor,
    ema_std: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    kl_mask: Optional[torch.Tensor] = None,
    ppo_denom: Optional[Union[float, torch.Tensor]] = None,
    kl_denom: Optional[Union[float, torch.Tensor]] = None,
    clip_eps: float = 0.15,
    dual_clip: float = 3.0,
    beta_kl: float = 0.05,
    ent_coef: float = 0.005,
    aux_loss: Optional[torch.Tensor] = None,
    aux_coef: float = 0.25,
    value_loss: Optional[torch.Tensor] = None,
    value_coef: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Dual-clip PPO surrogate + exact Gaussian KL to EMA actor + entropy + optional aux/critic losses.

    Supports both per-MV `(NG, T, M)` and per-step `(NG, T)` shapes (broadcasting `adv` / `mask`
    cleanly when `logp` has a trailing MV axis). When `ppo_denom` / `kl_denom` are provided,
    normalizes by full-rollout global active counts so gradient accumulation is 100% invariant to
    arbitrary `(micro_batch, time_chunk)` splits. Zero `.item()` / CPU syncs.
    """
    lp = logp.float()
    olp = old_logp.float().detach()
    a = adv.float().detach()
    while a.ndim < lp.ndim:
        a = a.unsqueeze(-1)
    a = a.expand_as(lp)

    if mask is None:
        w = torch.ones_like(lp)
    else:
        w = mask.to(device=lp.device, dtype=torch.float32)
        while w.ndim < lp.ndim:
            w = w.unsqueeze(-1)
        w = w.expand_as(lp)
    if ppo_denom is not None:
        w_sum = (
            ppo_denom.to(device=lp.device, dtype=torch.float32).clamp_min(1.0)
            if isinstance(ppo_denom, torch.Tensor)
            else lp.new_tensor(max(1.0, float(ppo_denom)))
        )
    else:
        w_sum = w.sum().clamp_min(1.0)

    # 1. Dual-clip PPO surrogate (Ye et al., AAAI 2020)
    log_ratio = (lp - olp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    eps = float(clip_eps)
    surr1 = ratio * a
    surr2 = ratio.clamp(1.0 - eps, 1.0 + eps) * a
    min_surr = torch.minimum(surr1, surr2)
    c_dual = float(dual_clip)
    if c_dual > 1.0:
        surr = torch.where(a < 0.0, torch.maximum(min_surr, c_dual * a), min_surr)
    else:
        surr = min_surr
    policy_loss = -(surr * w).sum() / w_sum

    # 2. Exact closed-form Gaussian KL: KL(N(mu, std^2) || N(ema_mu, ema_std^2))
    mu_f = mu.float()
    std_f = std.float().clamp_min(1e-5)
    ema_mu_f = ema_mu.float().detach()
    ema_std_f = ema_std.float().detach().clamp_min(1e-5)
    kl_elem = (
        torch.log(ema_std_f / std_f)
        + (std_f.pow(2) + (mu_f - ema_mu_f).pow(2)) / (2.0 * ema_std_f.pow(2))
        - 0.5
    )
    eff_kl_mask = mask if kl_mask is None else kl_mask
    if eff_kl_mask is None:
        w_act = torch.ones_like(kl_elem)
    else:
        w_act = eff_kl_mask.to(device=kl_elem.device, dtype=torch.float32)
        while w_act.ndim < kl_elem.ndim:
            w_act = w_act.unsqueeze(-1)
        w_act = w_act.expand_as(kl_elem)
    if kl_denom is not None:
        w_act_sum = (
            kl_denom.to(device=kl_elem.device, dtype=torch.float32).clamp_min(1.0)
            if isinstance(kl_denom, torch.Tensor)
            else kl_elem.new_tensor(max(1.0, float(kl_denom)))
        )
    else:
        w_act_sum = w_act.sum().clamp_min(1.0)
    kl_loss = (kl_elem * w_act).sum() / w_act_sum

    # 3. Gaussian differential entropy bonus
    ent_elem = 0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std_f)
    entropy = (ent_elem * w_act).sum() / w_act_sum

    total_loss = policy_loss + float(beta_kl) * kl_loss - float(ent_coef) * entropy

    out: dict[str, torch.Tensor] = dict(
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        entropy=entropy,
        clip_frac=(((ratio - 1.0).abs() > eps).float() * w).sum().detach() / w_sum.detach(),
        approx_kl=(((ratio - 1.0) - log_ratio) * w).sum().detach() / w_sum.detach(),
        ratio_max=(ratio * (w > 0.5).float()).amax().detach(),
    )

    if aux_loss is not None:
        aux_t = aux_loss.float()
        total_loss = total_loss + float(aux_coef) * aux_t
        out["aux_loss"] = aux_t

    if value_loss is not None:
        val_t = value_loss.float()
        total_loss = total_loss + float(value_coef) * val_t
        out["value_loss"] = val_t

    out["total_loss"] = total_loss
    return out


def critic_huber_loss(
    values: torch.Tensor,
    value_targets: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    denom: Optional[Union[float, torch.Tensor]] = None,
    delta: float = 2.0,
) -> torch.Tensor:
    """Masked smooth Huber value-function regression loss for `M5PrivilegedCritic`."""
    loss_elem = F.huber_loss(values.float(), value_targets.float().detach(), reduction="none", delta=float(delta))
    if mask is None:
        return loss_elem.mean()
    w = mask.to(device=loss_elem.device, dtype=torch.float32)
    if denom is not None:
        d_val = (
            denom.to(device=loss_elem.device, dtype=torch.float32).clamp_min(1.0)
            if isinstance(denom, torch.Tensor)
            else loss_elem.new_tensor(max(1.0, float(denom)))
        )
    else:
        d_val = w.sum().clamp_min(1.0)
    return (loss_elem * w).sum() / d_val


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, tau: float = 0.02) -> None:
    """Pure on-device in-place Exponential Moving Average weight update: `ema <- (1-tau)*ema + tau*model`."""
    t = float(tau)
    if not (0.0 <= t <= 1.0):
        raise ValueError(f"tau must be in [0, 1], got {tau!r}")
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        if p_ema.is_floating_point():
            p_ema.lerp_(p.detach().to(device=p_ema.device, dtype=p_ema.dtype), t)
        else:
            p_ema.copy_(p.detach().to(device=p_ema.device, dtype=p_ema.dtype))
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b.detach().to(device=b_ema.device, dtype=b_ema.dtype))


__all__ = [
    "compute_tail_preserving_cost",
    "gaussian_logp",
    "compute_separated_rloo_gae_advantages",
    "ppo_dual_clip_ema_kl_loss",
    "critic_huber_loss",
    "update_ema",
]
