"""Self-contained Pure-RL V5 Loss, Tail-Preserving Cost & Advantage Engine (`aio/m4/rl_v5.py`).

Solves the optimization & gradient pathologies of AIO M.4 (`DirectRL`) and Issue #576:
  1. **Tail-preserving operating cost** `compute_tail_preserving_cost(raw_op, scale=2.0) = log1p(raw_op / scale)`:
     preserves strong gradient signal across high-cost regimes (`raw_op = 16..100+`) instead of
     `bounded_lex`'s `1 / (1 + x / B)^2` quadratic tail collapse (`25x..676x` gradient squashing).
  2. **Absorbing-State Separated RLOO / Privileged-Critic GAE Advantages**
     `compute_separated_rloo_gae_advantages(...)`:
     - Clean 5-way termination semantics (`started_live == 0`, `event_trip`, `event_fail`,
       live `auth_revoked`, and normal `time_trunc` horizon end).
     - Calibrated absorbing post-event operational cost (`c_fail_abs > c_trip_abs > c_live_ceil`)
       and Bellman-consistent absorbing terminal value `v_dead <= min(-c_abs/(1-gamma), V_live_min)`
       eliminating early-trip suicide rewards even at arbitrary negative critic values (`V = -50, -500`).
     - Pure live operational RMS normalization preventing batch-wide RMS collapse when 1/64 units trips.
     - Supports both `trip_mode="absorbing"` and `trip_mode="absorbing_lex"` (default: strict `#440`
       lexicographic sibling survival dominance `fail < trip < 0 < surviving` on mixed groups).
     - Optional `return_segment_steps > 0` isolating discounted RTG, GAE traces, and survival horizons
       across segment cuts (e.g., 256/512 on 720-step rollouts) while keeping `valid_mask` identical.
     - Bounded survival/trip/fail advantage (`adv_surv in [-surv_clip, +surv_clip]`), optional
       worst-25% CVaR unit upweighting (excluding `started_live == 0`), and order-preserving
       soft-bounded final normalization (`[-adv_clip, +adv_clip]`, `adv_rms ~= 1.0`).
  3. **Dual-Clip PPO + Exact Gaussian KL to EMA Actor + Entropy + AuxSysID Combiner**
     `ppo_dual_clip_ema_kl_loss(...)` and pure on-device `update_ema(ema_model, model, tau=0.02)`.

Pure on-device tensor ops: ZERO `.item()`, `.nonzero()`, `.cpu()`, `.tolist()`, or CPU syncs in forward/loss.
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


def _soft_bound(x: torch.Tensor, limit: float, *, lin_frac: float = 0.75) -> torch.Tensor:
    """Strictly increasing C^1 odd map: exact identity on `[-r, +r]`, rational tail into `(-limit, +limit)`.

    Unlike hard `clamp(-limit, +limit)` or `tanh` (which saturates to float32 `1.0` near `|x| = 10`),
    the rational tail `r + w * u / (w + u)` stays strictly monotonic in float32 across `|x| <= 1e5`,
    preventing ordering ties between early vs late trips or safety trips vs numerical failures while
    guaranteeing `|out| < limit` and exact linearity on `[-lin_frac * limit, +lin_frac * limit]`.
    """
    lim = abs(float(limit))
    if lim <= 0.0:
        return torch.zeros_like(x)
    r = lim * float(min(max(lin_frac, 0.0), 0.99))
    w = max(lim - r, 1e-6)
    ax = x.abs()
    u = (ax - r).clamp_min(0.0)
    mag = torch.where(ax <= r, ax, r + (w * u) / (w + u))
    return torch.sign(x) * mag


def _soft_pos_bound_tensor(x: torch.Tensor, limit: torch.Tensor, *, lin_frac: float = 0.5) -> torch.Tensor:
    """Strictly increasing C^1 map for `x >= 0` into `[0, limit)` with per-element positive tensor `limit`."""
    lim = limit.clamp_min(1e-6)
    lf = float(min(max(lin_frac, 0.0), 0.99))
    r = lim * lf
    w = (lim - r).clamp_min(1e-6)
    xp = x.clamp_min(0.0)
    u = (xp - r).clamp_min(0.0)
    return torch.where(xp <= r, xp, r + (w * u) / (w + u))


def _discounted_rtg(
    reward: torch.Tensor,
    gamma: float,
    *,
    seg_cont_flags: Optional[tuple[float, ...]] = None,
) -> torch.Tensor:
    """Compute exact discounted return-to-go `G_t = sum_{k=t}^{T_seg-1} gamma^{k-t} r_k` for `(N, T)`."""
    n, t_len = reward.shape
    g = float(gamma)
    rtg = torch.empty_like(reward)
    running = reward.new_zeros((n,))
    if seg_cont_flags is None:
        for ti in range(t_len - 1, -1, -1):
            running = reward[:, ti] + g * running
            rtg[:, ti] = running
    else:
        for ti in range(t_len - 1, -1, -1):
            if seg_cont_flags[ti] > 0.5:
                running = reward[:, ti] + g * running
            else:
                running = reward[:, ti]
            rtg[:, ti] = running
    return rtg


def _compute_gae_core(
    reward: torch.Tensor,
    v_cur: torch.Tensor,
    v_next_seq: torch.Tensor,
    not_done_boot: torch.Tensor,
    *,
    gamma: float = 0.992,
    gae_lambda: float = 0.95,
    seg_cont_flags: Optional[tuple[float, ...]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact GAE `(gae, value_targets)` with optional segment-boundary trace resets."""
    n, t_len = reward.shape
    g = float(gamma)
    lam = float(gae_lambda)
    nd = not_done_boot.float()
    gae = torch.empty_like(reward)
    running = reward.new_zeros((n,))
    if seg_cont_flags is None:
        for ti in range(t_len - 1, -1, -1):
            delta = reward[:, ti] + g * v_next_seq[:, ti] * nd[:, ti] - v_cur[:, ti]
            running = delta + g * lam * nd[:, ti] * running
            gae[:, ti] = running
    else:
        for ti in range(t_len - 1, -1, -1):
            delta = reward[:, ti] + g * v_next_seq[:, ti] * nd[:, ti] - v_cur[:, ti]
            if seg_cont_flags[ti] > 0.5:
                running = delta + g * lam * nd[:, ti] * running
            else:
                running = delta
            gae[:, ti] = running
    value_targets = gae + v_cur
    return gae, value_targets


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
    val = values.float()
    if val.shape[1] == t_len + 1:
        v_cur = val[:, :-1]
        v_next_seq = val[:, 1:]
    elif val.shape[1] == t_len:
        v_cur = val
        lv = torch.zeros((n, 1), device=val.device, dtype=val.dtype) if last_value is None else last_value.float().reshape(n, 1)
        v_next_seq = torch.cat((val[:, 1:], lv), dim=1)
    else:
        raise ValueError(f"Expected values shape {(n, t_len)} or {(n, t_len + 1)}, got {tuple(val.shape)}")
    return _compute_gae_core(reward, v_cur, v_next_seq, not_done, gamma=gamma, gae_lambda=gae_lambda)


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
    event_trip: Optional[torch.Tensor] = None,
    event_fail: Optional[torch.Tensor] = None,
    auth_revoked: Optional[torch.Tensor] = None,
    return_segment_steps: int = 0,
    trip_absorb_cost: Optional[float] = None,
    trip_mode: str = "absorbing_lex",
) -> dict[str, torch.Tensor]:
    """Compute separated operational + bounded-survival advantages (RLOO and/or Privileged-Critic GAE).

    Eliminates early-trip suicide rewards via an absorbing failure-state MDP formulation:
      - Clean 5-way termination distinction (`started_live == 0`, `event_trip`, `event_fail`,
        `auth_revoked` while alive, and normal `time_trunc` horizon end).
      - Post-event ticks (`t >= k_ev`) pay a calibrated absorbing per-step cost strictly above the
        sibling group's live operating cost ceiling (`c_fail_abs > c_trip_abs > c_live_ceil`), with
        a Bellman-consistent absorbing terminal value `v_dead <= min(-c_abs/(1-gamma), V_live_min)`
        so dying NEVER escapes future operating cost or negative critic values (`V = -50, -500, ...`).
      - Operational RMS is computed over pure live non-shock operational contrasts so 1/64 tripping
        siblings never collapse the `log1p` operational dynamic range of healthy units.
      - Supports both `trip_mode="absorbing"` (pure absorbing operational floor) and
        `trip_mode="absorbing_lex"` (default: absorbing floor + strict `#440` lexicographic sibling
        dominance `fail < trip < 0 < surviving` on mixed groups).
      - Optional `return_segment_steps > 0` isolates discounted RTG, GAE traces, and survival horizons
        across segment boundaries `t = k * return_segment_steps` while keeping `valid_mask` identical.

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
        surv_weight: Weight on separated survival contrast before bounding to `[-surv_clip, +surv_clip]`.
        surv_clip: Strict hard bound on survival advantage magnitude (`2.0` -> `[-2.0, +2.0]`).
        cvar_weight: Extra weight on worst-`cvar_frac` (25%) live units (`0.0` disables CVaR upweighting).
        cvar_frac: Fraction of hardest live base units upweighted by `1 + cvar_weight` (`0.25`).
        adv_clip: Final symmetric advantage bound (`3.0` -> `[-3.0, +3.0]`).
        event_trip: Optional `(NG, T)` binary mask for avoidable safety trips (`1` on first trip tick).
            If both `event_trip` and `event_fail` are None, `events` is treated as `event_trip`.
        event_fail: Optional `(NG, T)` binary mask for numerical/non-finite/hard failures (strictly worse
            than `event_trip`).
        auth_revoked: Optional `(NG, T)` binary mask of write-authorization revocation ticks while plant
            is still alive (NEVER treated as a trip/failure; zero absorbing cost or survival penalty).
        return_segment_steps: Optional `> 0` segment length (e.g. `256` on `T=720`) isolating return-to-go,
            GAE trace, and survival horizon across `t = k * return_segment_steps` with identical `valid_mask`.
        trip_absorb_cost: Optional explicit per-step absorbing cost floor on post-trip ticks (`None` uses
            adaptive sibling-group ceiling preserving full `log1p` dynamic range).
        trip_mode: `"absorbing_lex"` (default) or `"absorbing"`.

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

    mode = str(trip_mode)
    if mode not in ("absorbing", "absorbing_lex"):
        raise ValueError(f"trip_mode must be 'absorbing' or 'absorbing_lex', got {trip_mode!r}")

    seg_steps = int(return_segment_steps)
    if seg_steps < 0:
        raise ValueError(f"return_segment_steps must be >= 0, got {return_segment_steps!r}")
    if trip_absorb_cost is not None:
        tac_f = float(trip_absorb_cost)
        if not math.isfinite(tac_f) or tac_f <= 0.0:
            raise ValueError(f"trip_absorb_cost must be finite and > 0, got {trip_absorb_cost!r}")
    else:
        tac_f = None

    if seg_steps > 0 and seg_steps < t_len:
        seg_ranges = [(s0, min(t_len, s0 + seg_steps)) for s0 in range(0, t_len, seg_steps)]
        seg_cont_flags: Optional[tuple[float, ...]] = tuple(
            0.0 if (((ti + 1) % seg_steps == 0) and (ti < t_len - 1)) else 1.0
            for ti in range(t_len)
        )
    else:
        seg_ranges = [(0, t_len)]
        seg_cont_flags = None

    # ------------------------------------------------------------------
    # 0. Clean 5-Way Termination & Controllability Masks (ZERO CPU sync)
    # ------------------------------------------------------------------
    sl = (
        torch.ones((ng, 1), device=dev, dtype=torch.float32)
        if started_live is None
        else (started_live.to(device=dev, dtype=torch.float32) > 0.5).float().reshape(ng, 1)
    )
    act_in = (active_mask.to(device=dev, dtype=torch.float32) > 0.5).float() * sl
    auth_rev = (
        torch.zeros((ng, t_len), device=dev, dtype=torch.float32)
        if auth_revoked is None
        else (auth_revoked.to(device=dev, dtype=torch.float32) > 0.5).float() * sl
    )

    ev_legacy = (events.to(device=dev, dtype=torch.float32) > 0.5).float()
    if event_trip is None and event_fail is None:
        ev_trip_raw = ev_legacy
        ev_fail_raw = torch.zeros_like(ev_legacy)
    else:
        ev_fail_raw = (
            torch.zeros_like(ev_legacy)
            if event_fail is None
            else (event_fail.to(device=dev, dtype=torch.float32) > 0.5).float()
        )
        ev_trip_raw = (
            ev_legacy * (1.0 - ev_fail_raw)
            if event_trip is None
            else (event_trip.to(device=dev, dtype=torch.float32) > 0.5).float()
        )
    # Pre-handover dead (`sl==0`) and live write-auth revocation (`auth_rev==1`) NEVER contribute to events
    ev_fail_raw = ev_fail_raw * sl * (1.0 - auth_rev)
    ev_trip_raw = ev_trip_raw * sl * (1.0 - auth_rev) * (1.0 - ev_fail_raw)

    # Strictly first post-handover event tick per trajectory (hard fail wins ties over safety trip)
    ev_any_raw = ((ev_trip_raw > 0.5) | (ev_fail_raw > 0.5)).float()
    prior_ev = (ev_any_raw.cumsum(dim=1) - ev_any_raw) > 0.5
    first_ev_mask = (ev_any_raw > 0.5) & (~prior_ev)
    ev_fail = ((ev_fail_raw > 0.5) & first_ev_mask).float()
    ev_trip = ((ev_trip_raw > 0.5) & first_ev_mask & (ev_fail < 0.5)).float()
    ev_any = (ev_trip + ev_fail).clamp(0.0, 1.0)

    post_ev = (ev_any.cumsum(dim=1) > 0.5).float()       # 1 on t >= k_ev
    after_ev = (post_ev - ev_any).clamp(0.0, 1.0)        # 1 strictly on t > k_ev
    post_trip = (ev_trip.cumsum(dim=1) > 0.5).float()    # 1 on t >= k_ev iff first event is safety trip
    post_fail = (ev_fail.cumsum(dim=1) > 0.5).float()    # 1 on t >= k_ev iff first event is numeric/hard fail

    # Plant alive pre-action mask: stays 1 across live auth_revoked windows, 0 on t > k_ev or started_live==0
    plant_alive = torch.maximum(act_in, auth_rev) * (1.0 - after_ev) * sl
    live_no_ev = plant_alive * (1.0 - post_ev)

    # Tail horizon mask: exclude last `tail_mask_steps` ONLY at episode end (identical across return_segment_steps!)
    tail_keep = torch.ones((1, t_len), device=dev, dtype=torch.float32)
    tm = int(tail_mask_steps)
    if tm > 0 and t_len > tm:
        tail_keep[:, t_len - tm :] = 0.0
    valid_mask = act_in * (1.0 - after_ev) * (1.0 - auth_rev) * sl * tail_keep

    # Segment-scoped future event indicators (1 on t <= k_ev within the same return segment)
    ev_trip_rem = torch.zeros_like(ev_trip)
    ev_fail_rem = torch.zeros_like(ev_fail)
    for s0, s1 in seg_ranges:
        ev_trip_rem[:, s0:s1] = ev_trip[:, s0:s1].flip(1).cumsum(1).flip(1).clamp(0.0, 1.0)
        ev_fail_rem[:, s0:s1] = ev_fail[:, s0:s1].flip(1).cumsum(1).flip(1).clamp(0.0, 1.0)
    ev_any_rem = (ev_trip_rem + ev_fail_rem).clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # 1. Live Tail-Preserving Cost & Calibrated Absorbing Post-Event Cost
    # ------------------------------------------------------------------
    cost_op = compute_tail_preserving_cost(raw_op.float(), scale=cost_scale) * live_no_ev
    trip_floor = math.log1p(50.0 / float(cost_scale))
    fail_floor = math.log1p(500.0 / float(cost_scale))

    c_trip_ng = torch.empty((ng, t_len), device=dev, dtype=torch.float32)
    c_fail_ng = torch.empty((ng, t_len), device=dev, dtype=torch.float32)
    for s0, s1 in seg_ranges:
        seg_len = s1 - s0
        if tac_f is not None:
            c_tr_v = tac_f
            c_fl_v = max(c_tr_v + 1.5, c_tr_v * 1.5)
            c_trip_ng[:, s0:s1] = c_tr_v
            c_fail_ng[:, s0:s1] = c_fl_v
        else:
            live_seg = (cost_op[:, s0:s1] * live_no_ev[:, s0:s1]).view(b, g, seg_len)
            c_ceil = live_seg.amax(dim=(1, 2), keepdim=True)  # (B, 1, 1)
            c_tr = torch.maximum(c_ceil + 1.0, c_ceil.new_full((), trip_floor))
            c_fl = torch.maximum(c_tr + 1.5, c_ceil.new_full((), fail_floor))
            c_trip_ng[:, s0:s1] = c_tr.expand(b, g, seg_len).reshape(ng, seg_len)
            c_fail_ng[:, s0:s1] = c_fl.expand(b, g, seg_len).reshape(ng, seg_len)

    cost_ret = cost_op + post_trip * c_trip_ng + post_fail * c_fail_ng
    reward_ret = -cost_ret

    a_g = plant_alive.view(b, g, t_len)
    alive_cnt_g = a_g.sum(dim=1, keepdim=True)  # (B, 1, T)
    other_alive_g = alive_cnt_g - a_g           # (B, G, T)
    has_other_g = other_alive_g > 0.5
    loo_scale_g = alive_cnt_g / other_alive_g.clamp_min(1.0)

    adv_rloo: Optional[torch.Tensor] = None
    if g >= 2:
        rtg = _discounted_rtg(reward_ret, gamma=gamma, seg_cont_flags=seg_cont_flags)
        rtg_g = rtg.view(b, g, t_len)
        mean_rtg_g = (rtg_g * a_g).sum(dim=1, keepdim=True) / alive_cnt_g.clamp_min(1.0)
        adv_rloo = torch.where(has_other_g, loo_scale_g * (rtg_g - mean_rtg_g), torch.zeros_like(rtg_g)).reshape(ng, t_len) * valid_mask

    adv_gae: Optional[torch.Tensor] = None
    value_targets: Optional[torch.Tensor] = None
    if values is not None:
        val = values.to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0)
        if val.shape[1] == t_len + 1:
            v_cur = val[:, :-1] * sl
            v_next_raw = val[:, 1:] * sl
        elif val.shape[1] == t_len:
            v_cur = val * sl
            lv = (
                torch.zeros((ng, 1), device=dev, dtype=torch.float32)
                if last_value is None
                else last_value.to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).reshape(ng, 1) * sl
            )
            v_next_raw = torch.cat((v_cur[:, 1:], lv), dim=1)
        else:
            raise ValueError(f"Expected values shape {(ng, t_len)} or {(ng, t_len + 1)}, got {tuple(val.shape)}")

        # Bellman-consistent absorbing terminal value `v_dead <= min(-c_abs/(1-gamma), V_live_min)`:
        # eliminates any positive `gamma * V_next - V_cur` windfall at trip ticks for ANY critic value scale!
        eff_one_minus_g = max(1.0 - float(gamma), 1.0 / float(max(t_len, 1)))
        v_dead_seq = torch.zeros((ng, t_len), device=dev, dtype=torch.float32)
        for s0, s1 in seg_ranges:
            seg_len = s1 - s0
            vc_s = v_cur[:, s0:s1]
            vn_s = v_next_raw[:, s0:s1]
            pa_s = plant_alive[:, s0:s1]
            lne_s = live_no_ev[:, s0:s1]
            ev_any_s = ev_any[:, s0:s1]
            c_abs_s = post_trip[:, s0:s1] * c_trip_ng[:, s0:s1] + post_fail[:, s0:s1] * c_fail_ng[:, s0:s1]
            v_dead_inf_s = -c_abs_s / eff_one_minus_g

            big_v = torch.full_like(vc_s, 1e9)
            vc_live = torch.where(pa_s > 0.5, vc_s, big_v)
            vn_live = torch.where(lne_s > 0.5, vn_s, big_v)
            v_min_cand = torch.minimum(vc_live, vn_live).view(b, g, seg_len).amin(dim=(1, 2), keepdim=True)
            has_live_s = pa_s.view(b, g, seg_len).sum(dim=(1, 2), keepdim=True) > 0.5
            v_grp_min = torch.where(has_live_s, v_min_cand, torch.zeros_like(v_min_cand))
            v_grp_min_ng = v_grp_min.expand(b, g, seg_len).reshape(ng, seg_len)

            v_at_ev_s = (vc_s * ev_any_s).sum(dim=1, keepdim=True)
            has_ev_s = ev_any_s.sum(dim=1, keepdim=True) > 0.5
            v_anchor_s = torch.where(has_ev_s, torch.minimum(v_at_ev_s, v_grp_min_ng), v_grp_min_ng)
            v_dead_seq[:, s0:s1] = torch.minimum(v_dead_inf_s, v_anchor_s)

        v_cur_eff = torch.where(after_ev > 0.5, v_dead_seq, v_cur)
        v_next_eff = torch.where(post_ev > 0.5, v_dead_seq, v_next_raw)
        nd_boot = torch.maximum(plant_alive, post_ev) * sl
        gae_raw, vt_raw = _compute_gae_core(
            reward_ret,
            v_cur_eff,
            v_next_eff,
            nd_boot,
            gamma=gamma,
            gae_lambda=gae_lambda,
            seg_cont_flags=seg_cont_flags,
        )
        value_targets = vt_raw * sl

        if g >= 2:
            # Alive-at-t sibling LOO centering removes global/per-plant critic bias (e.g. V=-500)
            # with exact zero policy-gradient bias (siblings j != i are independent of a_i).
            gae_g = gae_raw.view(b, g, t_len)
            mean_gae_g = (gae_g * a_g).sum(dim=1, keepdim=True) / alive_cnt_g.clamp_min(1.0)
            pure_gae_mask = plant_alive * (1.0 - ev_any_rem)
            pure_gae_mean = (gae_raw * pure_gae_mask).sum() / pure_gae_mask.sum().clamp_min(1.0)
            gae_sole = gae_g - pure_gae_mean
            adv_gae = torch.where(has_other_g, loo_scale_g * (gae_g - mean_gae_g), gae_sole).reshape(ng, t_len) * valid_mask
        else:
            n_live_units = sl.sum()
            v_sum_tmp = valid_mask.sum().clamp_min(1.0)
            mean_gae = (gae_raw * valid_mask).sum() / v_sum_tmp
            adv_gae = torch.where(n_live_units > 1.5, gae_raw - mean_gae, gae_raw) * valid_mask

    if adv_gae is not None and adv_rloo is not None:
        mix = float(min(max(gae_mix, 0.0), 1.0))
        adv_op_raw = (1.0 - mix) * adv_rloo + mix * adv_gae
    elif adv_gae is not None:
        adv_op_raw = adv_gae
    elif adv_rloo is not None:
        adv_op_raw = adv_rloo
    else:
        rtg = _discounted_rtg(reward_ret, gamma=gamma, seg_cont_flags=seg_cont_flags)
        v_sum_fb = valid_mask.sum().clamp_min(1.0)
        mean_rtg = (rtg * valid_mask).sum() / v_sum_fb
        adv_op_raw = (rtg - mean_rtg) * valid_mask

    # Standardize operational stream using pure live non-shock operational contrasts so 1/64 tripping
    # siblings never collapse the `log1p` operational dynamic range of healthy units!
    grp_has_future_ev = ((ev_any_rem > 0.5) & (plant_alive > 0.5)).view(b, g, t_len).any(dim=1, keepdim=True)
    grp_has_future_ev_ng = grp_has_future_ev.expand(b, g, t_len).reshape(ng, t_len)
    pure_mask = valid_mask * (~grp_has_future_ev_ng).float()

    v_sum = valid_mask.sum().clamp_min(1.0)
    pure_cnt = pure_mask.sum()
    pure_sq = (adv_op_raw.pow(2) * pure_mask).sum()
    pure_rms = torch.sqrt(pure_sq / pure_cnt.clamp_min(1.0) + 1e-8)
    all_sq = (adv_op_raw.pow(2) * valid_mask).sum()
    all_rms = torch.sqrt(all_sq / v_sum + 1e-8)
    has_pure_signal = (pure_cnt > 0.5) & (pure_sq > 1e-6 * pure_cnt)
    has_any_op_signal = all_sq > 1e-10 * v_sum
    op_rms = torch.where(has_pure_signal, pure_rms, all_rms).clamp_min(1e-4)

    adv_op_lin = torch.where(has_any_op_signal, adv_op_raw / op_rms, torch.zeros_like(adv_op_raw)) * valid_mask
    # Smoothly bound absorbing-shock operational extremes strictly monotonically (zero effect on pure_mask!)
    op_shock_cap = max(min(abs(float(adv_clip)), 3.0), 2.5)
    adv_op = torch.where(
        grp_has_future_ev_ng,
        _soft_bound(adv_op_lin, op_shock_cap, lin_frac=0.5),
        adv_op_lin,
    ) * valid_mask

    # ------------------------------------------------------------------
    # 2. Separated Bounded Survival / Trip / Fail Advantage strictly in [-surv_clip, +surv_clip]
    # ------------------------------------------------------------------
    # Survival tier score within segment: 1.0 (survive), 0.0 (avoidable trip), -0.35 (hard/numeric fail)
    surv_score = 1.0 - ev_trip_rem - 1.35 * ev_fail_rem
    if g >= 2:
        ss_g = surv_score.view(b, g, t_len)
        mean_ss_g = (ss_g * a_g).sum(dim=1, keepdim=True) / alive_cnt_g.clamp_min(1.0)
        adv_surv_raw = torch.where(has_other_g, loo_scale_g * (ss_g - mean_ss_g), torch.zeros_like(ss_g)).reshape(ng, t_len) * valid_mask
    else:
        adv_surv_raw = (-(ev_trip_rem + 1.35 * ev_fail_rem)) * valid_mask
    s_cap = abs(float(surv_clip))
    adv_surv = _soft_bound(float(surv_weight) * adv_surv_raw, s_cap, lin_frac=0.75) * valid_mask

    # ------------------------------------------------------------------
    # 3. Optional Worst-25% CVaR Unit Upweighting (excludes started_live==0, ZERO CPU sync)
    # ------------------------------------------------------------------
    cw = float(cvar_weight)
    if cw > 0.0 and b >= 1:
        ep_trip = ev_trip.sum(dim=1).clamp(0.0, 1.0)
        ep_fail = ev_fail.sum(dim=1).clamp(0.0, 1.0)
        ep_score_traj = cost_ret.mean(dim=1) + 2.0 * ep_trip + 3.0 * ep_fail
        sl_g_u = sl.view(b, g)
        sl_base = sl_g_u.amax(dim=1)  # (B,)
        ep_score = (ep_score_traj.view(b, g) * sl_g_u).sum(dim=1) / sl_g_u.sum(dim=1).clamp_min(1.0)
        ep_score_live = torch.where(sl_base > 0.5, ep_score, torch.full_like(ep_score, -1e9))
        order = torch.argsort(ep_score_live, descending=True)
        n_live_b = sl_base.sum()
        k_tail_t = torch.ceil(n_live_b * float(cvar_frac)).clamp(min=1.0)
        tail_idx = (k_tail_t.long() - 1).clamp(0, b - 1)
        thresh = ep_score_live[order[tail_idx]]
        is_tail = ((ep_score_live >= thresh) & (sl_base > 0.5)).float()
        w_raw = (1.0 + cw * is_tail) * sl_base
        w_mean = w_raw.sum() / n_live_b.clamp_min(1.0)
        w_base = torch.where(sl_base > 0.5, w_raw / w_mean.clamp_min(1e-6), torch.zeros_like(w_raw))
        unit_weights = w_base.repeat_interleave(g).unsqueeze(1) * sl
    else:
        unit_weights = sl.clone()

    # ------------------------------------------------------------------
    # 4. Combine, Normalize to Unit RMS, Smoothly Bound & Apply Optional `#440` Lex Dominance
    # ------------------------------------------------------------------
    combined = (adv_op + adv_surv) * unit_weights * valid_mask
    comb_sq = (combined.pow(2) * valid_mask).sum()
    comb_rms = torch.sqrt(comb_sq / v_sum + 1e-8)
    has_comb_signal = comb_sq > 1e-10 * v_sum
    clip_v = abs(float(adv_clip))
    adv = torch.where(
        has_comb_signal,
        _soft_bound(combined / comb_rms.clamp_min(1e-4), clip_v, lin_frac=0.75),
        torch.zeros_like(combined),
    ) * valid_mask

    if mode == "absorbing_lex" and g >= 2 and clip_v > 0.0:
        adv_g = adv.view(b, g, t_len)
        vm_g = valid_mask.view(b, g, t_len) > 0.5
        ev_tr_g = ev_trip_rem.view(b, g, t_len) > 0.5
        ev_fl_g = ev_fail_rem.view(b, g, t_len) > 0.5
        bad_tr_g = ev_tr_g & vm_g
        bad_fl_g = ev_fl_g & vm_g
        ok_cmp_g = (~ev_tr_g) & (~ev_fl_g) & vm_g

        has_ok = ok_cmp_g.any(dim=1, keepdim=True)
        has_tr = bad_tr_g.any(dim=1, keepdim=True)
        has_fl = bad_fl_g.any(dim=1, keepdim=True)
        is_mixed = has_ok & (has_tr | has_fl)

        big_pos = torch.full_like(adv_g, 1e9)
        big_neg = torch.full_like(adv_g, -1e9)

        # 4a. Ensure surviving siblings on mixed slices leave strictly negative headroom for trips/fails
        min_ok_raw = torch.where(ok_cmp_g, adv_g, big_pos).amin(dim=1, keepdim=True)
        ok_floor = -0.60 * clip_v
        ok_shift = torch.where(is_mixed, torch.relu(ok_floor - min_ok_raw), torch.zeros_like(min_ok_raw))
        adv_g = torch.where(
            ok_cmp_g & is_mixed & (ok_shift > 0.0),
            _soft_bound(adv_g + ok_shift, clip_v, lin_frac=0.85),
            adv_g,
        )
        min_ok = torch.where(ok_cmp_g, adv_g, big_pos).amin(dim=1, keepdim=True)

        # 4b. Avoidable safety trips strictly < 0 AND strictly < min_ok on mixed slices;
        #     reserve `[-clip_v, -0.90 * clip_v]` for hard fails only when fails coexist and lack room below trips.
        m_trip = min(0.25, 0.12 * clip_v)
        m_fail = min(0.05, 0.03 * clip_v)
        trip_floor_lim = 0.90 * clip_v
        trip_ceil = torch.minimum(torch.full_like(min_ok, -m_trip), min_ok - m_trip)
        max_tr = torch.where(bad_tr_g, adv_g, big_neg).amax(dim=1, keepdim=True)
        min_tr_raw = torch.where(bad_tr_g, adv_g, big_pos).amin(dim=1, keepdim=True)
        max_fl_raw = torch.where(bad_fl_g, adv_g, big_neg).amax(dim=1, keepdim=True)
        need_tr_for_fail = has_tr & has_fl & (min_tr_raw <= -trip_floor_lim) & (max_fl_raw > min_tr_raw - m_fail)
        need_tr_adjust = (is_mixed & has_tr & (max_tr > trip_ceil)) | need_tr_for_fail
        trip_shift = torch.where(is_mixed & has_tr, torch.relu(max_tr - trip_ceil), torch.zeros_like(max_tr))
        tr_shifted = adv_g - trip_shift
        tr_ceil_eff = torch.where(is_mixed, trip_ceil, max_tr.clamp(min=-trip_floor_lim + 0.05 * clip_v))
        tr_span = (tr_ceil_eff + trip_floor_lim).clamp_min(0.05 * clip_v)
        tr_mapped = tr_ceil_eff - _soft_pos_bound_tensor(tr_ceil_eff - tr_shifted, tr_span, lin_frac=0.85)
        adv_g = torch.where(bad_tr_g & need_tr_adjust, tr_mapped, adv_g)

        # 4c. Hard / numerical failures strictly < 0, strictly < min_ok (if ok exists), and strictly < min_tr (if trip exists)
        min_tr_adj = torch.where(bad_tr_g, adv_g, big_pos).amin(dim=1, keepdim=True)
        fail_ceil = torch.full_like(min_ok, -m_trip)
        fail_ceil = torch.where(has_ok, torch.minimum(fail_ceil, min_ok - m_trip), fail_ceil)
        fail_ceil = torch.where(has_tr, torch.minimum(fail_ceil, min_tr_adj - m_fail), fail_ceil)
        max_fl = torch.where(bad_fl_g, adv_g, big_neg).amax(dim=1, keepdim=True)
        need_fl_adjust = has_fl & (has_ok | has_tr) & (max_fl > fail_ceil)
        fl_shifted = adv_g - torch.relu(max_fl - fail_ceil)
        fl_span = (fail_ceil + clip_v).clamp_min(0.02 * clip_v)
        fl_mapped = fail_ceil - _soft_pos_bound_tensor(fail_ceil - fl_shifted, fl_span, lin_frac=0.85)
        adv_g = torch.where(bad_fl_g & need_fl_adjust, fl_mapped, adv_g)

        adv = adv_g.reshape(ng, t_len) * valid_mask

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
