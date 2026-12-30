"""Opt-in long-deadtime (`tau_d in [12, 48]`), RHP inverse-response, and closed-loop
incumbent PI/PID-confounded handover training batch generator for hflash.

Addresses two major industrial process-control challenges in one strictly additive,
100% deterministic generator that NEVER touches any frozen benchmark or existing family:
  1. Full dead-time coverage across `tau_d in [12, 48]` ticks (stratified across four
     balanced sub-bands) combining pure FOPDT, SOPDT (real & lightly underdamped), and
     RHP inverse-response dynamics (pronounced initial opposite-sign kick before zero
     crossing and convergence to the true DC gain).
  2. Closed-loop incumbent PI/PID prehistory (`prehistory_ticks`, default 96) across four
     realistic DCS operating regimes:
       - `well_tuned_pi`           : IMC/Lambda-tuned PI rejecting smooth unmeasured loads
       - `sluggish_pi`             : heavily detuned conservative PI with slow reset
       - `detuned_oscillatory_pid` : aggressive PID ignoring dead-time -> closed-loop hunting
       - `step_plus_load_confounded`: incumbent PI/PID under simultaneous load shocks and
                                     sparse operator setpoint steps
     Under closed-loop regulation of smooth unmeasured loads on a long-deadtime plant,
     immediate feedback moves oppose CV excursions before delayed actuation arrives at
     `tau_d`, producing genuine lag-0 causal inversion (`corr(du_t, dy_t)` opposite in sign
     to true `gain_sign`) while preserving exact physical delayed `u -> y` causality at `tau_d`.
  3. Seamless handover into a post-handover `ProcessBatch` (`k = 0` at handover) carrying
     exact continuous in-flight delay pipelines (`SimState.buf`, internal modes, disturbances,
     and continuous periodic phases) followed by sudden reachable load/setpoint shocks.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Union

import torch

from hflash.core.linear_kernel import (
    CURVE_MONOTONE,
    valve_flow,
    valve_flow_deriv,
    valve_flow_inv,
)
from hflash.core.rng import Rng
from hflash.core.step import observe, reset, step
from hflash.core.types import (
    DMAX,
    HORIZON,
    ProcessBatch,
    SimState,
    flatten_fields,
    pack_layout,
)
from hflash.plants.prior import SEG_FIELDS, TASK_FIELDS, derive
from hflash.protocol.obs import permute_action

INCUMBENT_REGIMES: tuple[str, ...] = (
    "well_tuned_pi",
    "sluggish_pi",
    "detuned_oscillatory_pid",
    "step_plus_load_confounded",
)
INCUMBENT_MODES: tuple[str, ...] = ("mixed_pi_pid",) + INCUMBENT_REGIMES
SHOCK_KINDS: tuple[str, ...] = ("load", "setpoint", "both")

DEFAULT_DELAY_RANGE: tuple[int, int] = (12, 48)
DEFAULT_RHP_PROB: float = 0.45
DEFAULT_PREHISTORY_TICKS: int = 96

_F64 = torch.float64
_U_LO: float = 0.05
_U_HI: float = 0.95
_U_SAFE_LO: float = 0.16
_U_SAFE_HI: float = 0.84
_DTS_CHOICES: tuple[float, ...] = (5.0, 10.0, 30.0)


def _mix_seed(seed: int, salt: int) -> int:
    """Deterministic 63-bit SplitMix64 seed derivation (independent of global RNG)."""
    mask = (1 << 64) - 1
    z = (int(seed) + int(salt) + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z = (z ^ (z >> 31)) & mask
    return int(z & ((1 << 63) - 1))


def _pearson_corr_last(x: torch.Tensor, y: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Pearson correlation along dim=1 for `(B, T, M)` tensors, returning `(B, M)`."""
    if x.shape[1] < 2:
        return torch.zeros((x.shape[0], x.shape[2]), dtype=x.dtype, device=x.device)
    xf = x.to(torch.float64)
    yf = y.to(torch.float64)
    xm = xf - xf.mean(dim=1, keepdim=True)
    ym = yf - yf.mean(dim=1, keepdim=True)
    cov = (xm * ym).sum(dim=1)
    vx = (xm * xm).sum(dim=1)
    vy = (ym * ym).sum(dim=1)
    denom = torch.sqrt((vx * vy).clamp_min(0.0))
    valid = denom > eps
    out = torch.where(valid, cov / denom.clamp_min(eps), torch.zeros_like(cov))
    return out.clamp(-1.0, 1.0).to(dtype=x.dtype)


def compute_paired_lag0_correlations(
    u: torch.Tensor,
    y: torch.Tensor,
    gain_sign: torch.Tensor,
    *,
    active_mask: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Measure closed-loop MV-CV lag-0 & level correlations on paired loops `0..n_mv-1`.

    Args:
        u: MV trajectory `(B, T + 1, n_mv)`.
        y: CV trajectory `(B, T + 1, n_cv)` (first `n_mv` channels are paired tracked CVs).
        gain_sign: true paired DC gain sign `(B, n_mv)` in `{-1, +1}`.
        active_mask: optional `(B, n_mv)` bool mask of active paired loops.

    Returns dict with:
        - `corr_du_dy`: lag-0 transition correlation `corr(u[t+1]-u[t], y[t+1]-y[t])` `(B, n_mv)`
        - `corr_du_dy_prev`: immediate reaction correlation `corr(u[t+1]-u[t], y[t]-y[t-1])` `(B, n_mv)`
        - `corr_u_y`: level correlation `corr(u[t], y[t])` `(B, n_mv)`
        - `inverted_loop_mask`: `(corr_du_dy * gain_sign) < 0` on active loops `(B, n_mv)` bool
        - `inverted_unit_mask`: unit mean signed `corr_du_dy * gain_sign < 0` `(B,)` bool
    """
    n_mv = int(u.shape[-1])
    y_pair = y[:, :, :n_mv]
    du = u[:, 1:, :] - u[:, :-1, :]
    dy = y_pair[:, 1:, :] - y_pair[:, :-1, :]

    corr_du_dy = _pearson_corr_last(du, dy)
    if du.shape[1] >= 3:
        corr_du_dy_prev = _pearson_corr_last(du[:, 1:, :], dy[:, :-1, :])
    else:
        corr_du_dy_prev = torch.zeros_like(corr_du_dy)
    corr_u_y = _pearson_corr_last(u[:, 1:, :], y_pair[:, 1:, :])

    gs = gain_sign.to(device=u.device, dtype=corr_du_dy.dtype)
    act = (
        torch.ones_like(corr_du_dy, dtype=torch.bool)
        if active_mask is None
        else active_mask.to(device=u.device, dtype=torch.bool)
    )
    signed = corr_du_dy * gs
    inv_loop = act & (signed < 0.0)
    act_f = act.to(dtype=corr_du_dy.dtype)
    mean_signed = (signed * act_f).sum(dim=-1) / act_f.sum(dim=-1).clamp_min(1.0)
    inv_unit = (act.any(dim=-1)) & (mean_signed < 0.0)
    return {
        "corr_du_dy": corr_du_dy,
        "corr_du_dy_prev": corr_du_dy_prev,
        "corr_u_y": corr_u_y,
        "inverted_loop_mask": inv_loop,
        "inverted_unit_mask": inv_unit,
    }


def _solve_steady_u(
    K_mv: torch.Tensor,
    K_d: torch.Tensor,
    bias_trk: torch.Tensor,
    gam: torch.Tensor,
    tgt_trk: torch.Tensor,
    dlev: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve exact steady-state `(u_ss, ue_ss)` for tracked CVs given `(tgt_trk, dlev)`."""
    load_term = (K_d * dlev[:, None, :]).sum(dim=-1) if K_d.shape[-1] > 0 else torch.zeros_like(tgt_trk)
    rhs = tgt_trk - bias_trk - load_term
    ue = torch.linalg.solve(K_mv, rhs.unsqueeze(-1)).squeeze(-1)
    u = valve_flow_inv(ue.clamp(1e-6, 1.0 - 1e-6), gam)
    return u, ue


def _scale_delta_for_safe_u(
    K_mv: torch.Tensor,
    K_d: torch.Tensor,
    gam: torch.Tensor,
    ue_base: torch.Tensor,
    delta_tgt: torch.Tensor,
    delta_dlev: torch.Tensor,
    *,
    u_lo: float = _U_SAFE_LO,
    u_hi: float = _U_SAFE_HI,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale `(delta_tgt, delta_dlev)` uniformly per episode so exact steady-state `u` stays inside `[u_lo, u_hi]`."""
    load_d = (K_d * delta_dlev[:, None, :]).sum(dim=-1) if K_d.shape[-1] > 0 else torch.zeros_like(delta_tgt)
    rhs_d = delta_tgt - load_d
    delta_ue = torch.linalg.solve(K_mv, rhs_d.unsqueeze(-1)).squeeze(-1)

    mvm_one = torch.ones_like(gam)
    ue_lo = valve_flow(torch.full_like(gam, u_lo), gam, mvm_one)
    ue_hi = valve_flow(torch.full_like(gam, u_hi), gam, mvm_one)

    pos_room = (ue_hi - ue_base).clamp_min(0.0)
    neg_room = (ue_base - ue_lo).clamp_min(0.0)
    lim_pos = torch.where(delta_ue > 1e-9, pos_room / delta_ue.clamp_min(1e-9), torch.ones_like(delta_ue))
    lim_neg = torch.where(delta_ue < -1e-9, neg_room / (-delta_ue).clamp_min(1e-9), torch.ones_like(delta_ue))
    scale = torch.minimum(lim_pos, lim_neg).amin(dim=-1).clamp(0.0, 1.0)

    d_tgt_ok = delta_tgt * scale[:, None]
    d_dlev_ok = delta_dlev * scale[:, None]
    ue_new = ue_base + delta_ue * scale[:, None]
    u_new = valve_flow_inv(ue_new.clamp(1e-6, 1.0 - 1e-6), gam)
    return d_tgt_ok, d_dlev_ok, u_new, ue_new


def _build_task_dict(
    *,
    B: int,
    n_cv: int,
    n_mv: int,
    tgt_trk: torch.Tensor,
    trk: torch.Tensor,
    zon: torch.Tensor,
    dvr: torch.Tensor,
    bandf: torch.Tensor,
    z_lo: torch.Tensor,
    z_hi: torch.Tensor,
    ulo: torch.Tensor,
    uhi: torch.Tensor,
    alo_w: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Assemble one segment's standard HFlash `TASK_FIELDS` dictionary."""
    zero_cv = torch.zeros((B, n_cv), dtype=_F64)
    one_cv = torch.ones((B, n_cv), dtype=_F64)

    tgt_full = zero_cv.clone()
    tgt_full[:, :n_mv] = tgt_trk
    z_mid = 0.5 * (z_lo + z_hi)

    trk_b = trk > 0.5
    zon_b = zon > 0.5
    dvr_b = dvr > 0.5

    plo = torch.where(zon_b, z_lo, torch.where(dvr_b, -one_cv, zero_cv))
    phi = torch.where(zon_b, z_hi, one_cv)
    tgt = torch.where(trk_b, tgt_full, torch.where(zon_b, z_mid, zero_cv))
    scale = torch.where(trk_b, bandf, torch.where(zon_b, (0.5 * (z_hi - z_lo)).clamp_min(1e-3), one_cv))
    cvw = trk.clone()
    lo = torch.where(zon_b, z_lo, -1e6 * one_cv)
    hi = torch.where(zon_b, z_hi, 1e6 * one_cv)
    rtgt = tgt.clone()
    alo = -(alo_w * trk)
    ahi = alo_w * trk

    return {
        "tgt": tgt,
        "plo": plo,
        "phi": phi,
        "scale": scale,
        "cvw": cvw,
        "lo": lo,
        "hi": hi,
        "ulo": ulo.clone(),
        "uhi": uhi.clone(),
        "rtgt": rtgt,
        "alo": alo,
        "ahi": ahi,
        "blo": alo.clone(),
        "bhi": ahi.clone(),
    }


def _pack_segment_dict(
    *,
    K: torch.Tensor,
    p1r: torch.Tensor,
    p1i: torch.Tensor,
    p2r: torch.Tensor,
    p2i: torch.Tensor,
    c0r: torch.Tensor,
    c0i: torch.Tensor,
    c1r: torch.Tensor,
    c1i: torch.Tensor,
    dead: torch.Tensor,
    gam: torch.Tensor,
    fs: torch.Tensor,
    fd: torch.Tensor,
    tlag: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    wc: torch.Tensor,
    bias: torch.Tensor,
    dlev: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        "K": K,
        "p1r": p1r,
        "p1i": p1i,
        "p2r": p2r,
        "p2i": p2i,
        "c0r": c0r,
        "c0i": c0i,
        "c1r": c1r,
        "c1i": c1i,
        "dead": dead,
        "gam": gam,
        "fs": fs,
        "fd": fd,
        "tlag": tlag,
        "wa": wa,
        "wb": wb,
        "wc": wc,
        "bias": bias,
        "dlev": dlev,
    }


@torch.no_grad()
def make_long_delay_pid_handover_batch(
    seed: int,
    n_units: int,
    n_cv: int,
    n_mv: int,
    *,
    delay_range: tuple[int, int] = DEFAULT_DELAY_RANGE,
    rhp_prob: float = DEFAULT_RHP_PROB,
    prehistory_ticks: int = DEFAULT_PREHISTORY_TICKS,
    incumbent_mode: str = "mixed_pi_pid",
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    permute_slots: bool = False,
    post_handover_horizon: int = HORIZON,
) -> tuple[ProcessBatch, SimState, dict[str, Any], dict[str, Any]]:
    """Build a deterministic long-deadtime + RHP + closed-loop incumbent PI/PID handover batch.

    Args:
        seed: Deterministic integer seed (SplitMix64, independent of global RNG state).
        n_units: Batch size `B >= 1`.
        n_cv: Number of CV rows (`n_cv >= n_mv >= 1`).
        n_mv: Number of active manipulated variables (`1 <= n_mv <= n_cv`).
        delay_range: Inclusive `(d_lo, d_hi)` transport dead-time bounds in ticks
            (default `(12, 48)`, must satisfy `0 <= d_lo <= d_hi <= DMAX`).
        rhp_prob: Probability in `[0.0, 1.0]` that each paired loop carries a strong
            right-half-plane (RHP) zero producing an initial opposite-sign inverse kick
            (default `0.45`).
        prehistory_ticks: Number of closed-loop incumbent PI/PID ticks simulated before
            handover (default `96`).
        incumbent_mode: Either `"mixed_pi_pid"` (balanced mix across all 4 regimes) or one
            specific regime in `INCUMBENT_REGIMES`: `"well_tuned_pi"`, `"sluggish_pi"`,
            `"detuned_oscillatory_pid"`, `"step_plus_load_confounded"`.
        device: Target PyTorch device (`"cpu"`, `"cuda"`, etc.).
        dtype: Floating-point precision (`torch.float32` or `torch.float64`).
        permute_slots: Optional public CV/MV slot permutation (default `False` so public and
            canonical channel indices align directly).
        post_handover_horizon: Post-handover episode length in ticks (default `HORIZON = 720`).

    Returns:
        `(batch, state, prehistory_trace, meta)`:
          - `batch`: standard HFlash `ProcessBatch` anchored at `k = 0` = handover tick,
            fully compatible with `hflash.step()`, `hflash.observe()`, `hflash.conform()`,
            `PublicRunner`, and `freeze_pack`/`thaw_pack`, with sudden reachable load and/or
            setpoint shocks firing right after handover (`k in [6, 20]`) and across the horizon.
            Note that `batch` can be executed standalone from a cold `reset(batch)` (e.g.
            `PublicRunner().run(batch, ctl)` or `hflash.conform()`), whereas true post-prehistory
            handover evaluation MUST pass the companion handover state explicitly via
            `PublicRunner().run(batch, ctl, initial_state=state)` (or step directly from
            `state.clone()`) and may optionally feed `prehistory_trace["obs"]` /
            `prehistory_trace["action_public"]` to the controller beforehand; `initial_state`
            restores only the simulator environment while `ctl` continues to receive only public
            `Obs`.
          - `state`: live post-prehistory `SimState` at handover (`k = 0`) preserving the exact
            in-flight MV/disturbance transport buffer (`buf`), modal states (`sr, si`), smooth
            unmeasured disturbances (`ou, d, odr, od`), and sensor measurements from prehistory.
          - `prehistory_trace`: dictionary with prehistory trajectories and explicit coordinate
            conventions (also summarized in `meta["trace_coord_spec"]`):
              - `u` `(B, T_pre + 1, n_mv)`: canonical MV order, normalized shell valve position
                in `[0, 1]`.
              - `y` `(B, T_pre + 1, n_cv)`: canonical CV order, normalized measured CV reading.
              - `y_true` `(B, T_pre + 1, n_cv)`: canonical CV order, normalized noiseless true CV.
              - `target` `(B, T_pre + 1, n_cv)`: canonical CV order, normalized CV target/setpoint.
              - `du` `(B, T_pre, n_mv)`: canonical MV order, normalized per-tick valve delta
                (`u[:, t + 1] - u[:, t]`).
              - `dy` `(B, T_pre, n_cv)`: canonical CV order, normalized per-tick measured CV delta
                (`y[:, t + 1] - y[:, t]`).
              - `action` `(B, T_pre, n_mv)`: backwards-compatible alias of `action_canon`
                (canonical MV order, dimensionless normalized slew fraction in `[-1, 1]`; NOT
                permuted when `permute_slots=True`).
              - `action_canon` `(B, T_pre, n_mv)`: explicit internal canonical MV order,
                dimensionless normalized slew fraction in `[-1, 1]` (identical to `action`).
              - `action_public` `(B, T_pre, n_mv)`: public MV-slot order
                (`permute_action(a_canon, batch.mv_perm)` when `permute_slots=True`),
                dimensionless normalized slew fraction in `[-1, 1]`, aligned 1-to-1 with
                `obs["mv_pos"]`, `obs["mv_slew_nom"]`, `obs["mv_lo"]`, and `obs["mv_hi"]`.
              - `loss` `(B, T_pre)`: per-unit scalar Huber control loss (slot-order invariant).
              - `obs`: dict of stacked `(B, T_pre, ...)` public `Obs` tensors (`OBS_KEYS_V3`) in
                public CV/MV slot order (`row_perm` / `mv_perm` applied when `permute_slots=True`)
                and normalized observation units (`units="normalized"`).
              - `incumbent_regime`: tuple of length `B` naming each unit's incumbent PI/PID regime.
          - `meta`: rich deterministic metadata & diagnostic statistics including exact
            `paired_dead_time`, `is_rhp_pair`, `rhp_beta`, `gain_sign`, incumbent PID gains,
            `post_handover_shock_tick`, `lag0_corr_du_dy`, `causal_inversion_mask`,
            `causal_inversion_rate`, and `trace_coord_spec` (`"canonical_normalized"` vs
            `"public_obs_slot_order"` for each `prehistory_trace` field).
    """
    # ---- 1. Strict input validation
    B = int(n_units)
    ncv = int(n_cv)
    nmv = int(n_mv)
    if B < 1:
        raise ValueError(f"n_units must be >= 1, got {n_units}")
    if nmv < 1 or ncv < nmv:
        raise ValueError(f"Require n_cv >= n_mv >= 1, got n_cv={n_cv}, n_mv={n_mv}")
    if len(delay_range) != 2:
        raise ValueError(f"delay_range must be a 2-tuple (d_lo, d_hi), got {delay_range!r}")
    d_lo, d_hi = int(delay_range[0]), int(delay_range[1])
    if d_lo < 0 or d_hi < d_lo or d_hi > DMAX:
        raise ValueError(f"Invalid delay_range=({d_lo}, {d_hi}); require 0 <= d_lo <= d_hi <= {DMAX}")
    rhp_p = float(rhp_prob)
    if not math.isfinite(rhp_p) or rhp_p < 0.0 or rhp_p > 1.0:
        raise ValueError(f"rhp_prob must be finite in [0.0, 1.0], got {rhp_prob!r}")
    T_pre = int(prehistory_ticks)
    if T_pre < 0:
        raise ValueError(f"prehistory_ticks must be >= 0, got {prehistory_ticks}")
    if incumbent_mode not in INCUMBENT_MODES:
        raise ValueError(f"Unsupported incumbent_mode={incumbent_mode!r}; expected one of {INCUMBENT_MODES}")
    H_post = int(post_handover_horizon)
    if H_post < 32:
        raise ValueError(f"post_handover_horizon must be >= 32, got {post_handover_horizon}")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"dtype must be torch.float32 or torch.float64, got {dtype}")

    dev = torch.device(device)
    base_seed = int(seed)
    r = Rng(_mix_seed(base_seed, 0x1001), device="cpu", dtype=_F64)
    r_reg = Rng(_mix_seed(base_seed, 0x2002), device="cpu", dtype=_F64)
    r_sched = Rng(_mix_seed(base_seed, 0x3003), device="cpu", dtype=_F64)
    r_perm = Rng(_mix_seed(base_seed, 0x4004), device="cpu", dtype=_F64)

    # ---- 2. Role layout & equal-width (nd, nq) disturbance storage
    extra = ncv - nmv
    if extra >= 2:
        nd_active = min(max(1, nmv // 3), extra // 2, 6)
        n_zone = extra - nd_active
    elif extra == 1:
        nd_active = 0
        n_zone = 1
    else:
        nd_active = 0
        n_zone = 0

    n_dist = max(nd_active, min(nmv, 8), 1)
    nd = n_dist
    nq = n_dist
    ndq = nd + nq
    nu = nmv + ndq

    trk = torch.zeros((B, ncv), dtype=_F64)
    zon = torch.zeros((B, ncv), dtype=_F64)
    dvr = torch.zeros((B, ncv), dtype=_F64)
    dvsel = torch.zeros((B, ncv), dtype=torch.long)
    trk[:, :nmv] = 1.0
    if n_zone > 0:
        zon[:, nmv : nmv + n_zone] = 1.0
    if nd_active > 0:
        dvr[:, nmv + n_zone : nmv + n_zone + nd_active] = 1.0
        for d_i in range(nd_active):
            dvsel[:, nmv + n_zone + d_i] = d_i
    prc = trk + zon
    rowm = (prc + dvr).clamp_max(1.0)
    mvm = torch.ones((B, nmv), dtype=_F64)
    dact = torch.zeros((B, ndq), dtype=_F64)
    if nd_active > 0:
        dact[:, :nd_active] = 1.0
    dact[:, nd:] = 1.0
    link = torch.zeros((B, ncv, nmv), dtype=_F64)
    ar_mv = torch.arange(nmv, dtype=torch.long)
    link[:, ar_mv, ar_mv] = 1.0

    # ---- 3. Stratified dead-time matrix across [d_lo, d_hi]
    dead = torch.zeros((B, ncv, nu), dtype=_F64)
    if d_lo == d_hi:
        dd_pair = torch.full((B, nmv), float(d_lo), dtype=_F64)
    else:
        edges = [d_lo + (s * (d_hi - d_lo + 1)) // 4 for s in range(5)]
        lo_s = torch.tensor([edges[s] for s in range(4)], dtype=torch.long)
        hi_s = torch.tensor([max(edges[s], edges[s + 1] - 1) for s in range(4)], dtype=torch.long)
        # Balanced 4-stratum coverage across both units and loops
        unit_off = _mix_seed(base_seed, 0x1111) % 4
        b_idx = torch.arange(B, dtype=torch.long)[:, None]
        m_idx = torch.arange(nmv, dtype=torch.long)[None, :]
        strata = (b_idx + m_idx + unit_off) % 4
        lo_mat = lo_s[strata]
        hi_mat = hi_s[strata]
        u_dd = r.u(B, nmv)
        dd_pair = (lo_mat.to(_F64) + torch.floor(u_dd * (hi_mat - lo_mat + 1).to(_F64))).clamp(
            min=float(d_lo), max=float(d_hi)
        )

    dd_off_mv = r.randint(d_lo, d_hi, B, ncv, nmv).to(_F64)
    dead[:, :, :nmv] = dd_off_mv * prc[:, :, None]
    dead[:, ar_mv, ar_mv] = dd_pair
    # Short disturbance delays: measured DVs in [0, min(3, d_hi)], unmeasured loads at 0 ticks
    if nd > 0:
        dead[:, :, nmv : nmv + nd] = r.randint(0, min(3, d_hi), B, ncv, nd).to(_F64) * prc[:, :, None]
    dead[:, :, nmv + nd :] = 0.0

    # ---- 4. Plant dynamics: FOPDT / SOPDT / RHP inverse-response + strictly diagonally dominant MIMO K
    gain_sign = r.sign(B, nmv)
    k_diag_mag = r.u(B, nmv, lo=0.62, hi=1.38)
    k_diag = gain_sign * k_diag_mag

    K = torch.zeros((B, ncv, nu), dtype=_F64)
    if nmv >= 2:
        p_off = min(0.55, 2.5 / max(nmv - 1, 1))
        off_act = r.bern(p_off, B, nmv, nmv)
        off_act[:, ar_mv, ar_mv] = False
        k_off = r.sign(B, nmv, nmv) * k_diag_mag[:, :, None] * r.u(B, nmv, nmv, lo=0.10, hi=0.28) * off_act.to(_F64)
        # Guarantee strict diagonal dominance: row sum of |K_ij| <= 0.45 * |K_ii|
        off_sum = k_off.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        cap_off = 0.45 * k_diag_mag[:, :, None]
        k_off = torch.where(off_sum > cap_off, k_off * (cap_off / off_sum), k_off)
        K[:, :nmv, :nmv] = k_off
    K[:, ar_mv, ar_mv] = k_diag

    # Zone CV coupling to 1..2 MVs
    if n_zone > 0:
        for z_i in range(n_zone):
            row_i = nmv + z_i
            j0 = (z_i + torch.arange(B, dtype=torch.long)) % nmv
            g0 = r.sign(B) * r.u(B, lo=0.25, hi=0.55)
            K[torch.arange(B), row_i, j0] = g0
            if nmv >= 2:
                j1 = (j0 + 1) % nmv
                g1 = r.sign(B) * r.u(B, lo=0.12, hi=0.30)
                K[torch.arange(B), row_i, j1] = g1

    # Measured DV coupling
    if nd_active > 0:
        dv_mask = r.bern(0.55, B, ncv, nd_active) & (prc[:, :, None] > 0.5)
        K[:, :, nmv : nmv + nd_active] = r.sign(B, ncv, nd_active) * r.u(B, ncv, nd_active, lo=0.12, hi=0.30) * dv_mask.to(_F64)

    # Unmeasured load coupling (every tracked & zone CV gets a strong immediate primary load channel)
    for i in range(nmv):
        q0 = i % nq
        K[:, i, nmv + nd + q0] = r.sign(B) * r.u(B, lo=0.35, hi=0.58)
        if nq >= 2:
            q1 = (q0 + 1) % nq
            K[:, i, nmv + nd + q1] = r.sign(B) * r.u(B, lo=0.10, hi=0.22) * r.bern(0.50, B).to(_F64)
    for z_i in range(n_zone):
        row_i = nmv + z_i
        q0 = row_i % nq
        K[:, row_i, nmv + nd + q0] = r.sign(B) * r.u(B, lo=0.15, hi=0.35)

    # Poles & RHP zeros across all (B, ncv, nu) channels
    tau1_all = r.logu(B, ncv, nu, lo=5.5, hi=20.0)
    alpha_all = r.u(B, ncv, nu, lo=0.25, hi=0.58)
    tau2_all = tau1_all * alpha_all
    p1r = -1.0 / tau1_all
    p2r = -1.0 / tau2_all
    p1i = torch.zeros((B, ncv, nu), dtype=_F64)
    p2i = torch.zeros((B, ncv, nu), dtype=_F64)
    beta = torch.zeros((B, ncv, nu), dtype=_F64)
    first = torch.ones((B, ncv, nu), dtype=_F64)

    # Paired channel dynamics: exact rhp_prob RHP-SOPDT, remaining split 50/50 FOPDT vs SOPDT
    is_rhp_pair = r.bern(rhp_p, B, nmv)
    is_fopdt_pair = (~is_rhp_pair) & r.bern(0.50, B, nmv)
    is_sopdt_pair = (~is_rhp_pair) & (~is_fopdt_pair)
    is_underdamped_pair = is_sopdt_pair & r.bern(0.30, B, nmv)

    tau1_pair = r.logu(B, nmv, lo=6.0, hi=20.0)
    alpha_pair = r.u(B, nmv, lo=0.25, hi=0.52)
    tau2_pair_raw = tau1_pair * alpha_pair
    rhp_gamma = r.u(B, nmv, lo=0.90, hi=2.10)
    rhp_beta_pair = torch.where(is_rhp_pair, tau1_pair * rhp_gamma, torch.zeros_like(tau1_pair))

    zeta_pair = r.u(B, nmv, lo=0.58, hi=0.85)
    wn_pair = 1.0 / tau1_pair
    wd_pair = wn_pair * torch.sqrt((1.0 - zeta_pair * zeta_pair).clamp_min(1e-6))

    p1r_pair = torch.where(is_underdamped_pair, -zeta_pair * wn_pair, -1.0 / tau1_pair)
    p2r_pair = torch.where(is_underdamped_pair, -zeta_pair * wn_pair, -1.0 / tau2_pair_raw)
    p1i_pair = torch.where(is_underdamped_pair, wd_pair, torch.zeros_like(wd_pair))
    p2i_pair = -p1i_pair
    first_pair = is_fopdt_pair.to(_F64)
    plant_order_pair = torch.where(is_fopdt_pair, torch.ones((B, nmv), dtype=torch.long), torch.full((B, nmv), 2, dtype=torch.long))
    tau2_pair_meta = torch.where(
        is_fopdt_pair,
        torch.zeros_like(tau1_pair),
        torch.where(is_underdamped_pair, tau1_pair, tau2_pair_raw),
    )

    p1r[:, ar_mv, ar_mv] = p1r_pair
    p2r[:, ar_mv, ar_mv] = p2r_pair
    p1i[:, ar_mv, ar_mv] = p1i_pair
    p2i[:, ar_mv, ar_mv] = p2i_pair
    beta[:, ar_mv, ar_mv] = rhp_beta_pair
    first[:, ar_mv, ar_mv] = first_pair

    # Off-diagonal MV channels: mix of FOPDT, SOPDT, and RHP (when rhp_prob > 0)
    is_off_mv = torch.zeros((B, ncv, nu), dtype=torch.bool)
    is_off_mv[:, :, :nmv] = prc[:, :, None] > 0.5
    is_off_mv[:, ar_mv, ar_mv] = False
    off_rhp = is_off_mv & r.bern(0.30 * rhp_p, B, ncv, nu)
    off_sopdt = is_off_mv & (~off_rhp) & r.bern(0.45, B, ncv, nu)
    beta = torch.where(off_rhp, tau1_all * r.u(B, ncv, nu, lo=0.80, hi=1.80), beta)
    first = torch.where(off_rhp | off_sopdt, torch.zeros_like(first), first)

    # Disturbance channels: smooth first-order lag tau_load in [5, 11] ticks (smoothly autocorrelated load!)
    tau_load = r.u(B, ncv, ndq, lo=5.0, hi=11.0)
    p1r[:, :, nmv:] = -1.0 / tau_load
    p2r[:, :, nmv:] = -2.0 / tau_load
    p1i[:, :, nmv:] = 0.0
    p2i[:, :, nmv:] = 0.0
    beta[:, :, nmv:] = 0.0
    first[:, :, nmv:] = 1.0

    dyn_tmp = {
        "p1r": p1r,
        "p1i": p1i,
        "p2r": p2r,
        "p2i": p2i,
        "beta": beta,
        "first": first,
    }
    derive(dyn_tmp)
    c0r, c0i, c1r, c1i = dyn_tmp["c0r"], dyn_tmp["c0i"], dyn_tmp["c1r"], dyn_tmp["c1i"]

    # ---- 5. Valve, instrument, and smooth disturbance field parameters
    gam = r.u(B, nmv, lo=0.85, hi=1.25)
    fs = torch.zeros((B, nmv), dtype=_F64)
    fd = torch.zeros((B, nmv), dtype=_F64)
    c_seat = torch.zeros((B, nmv), dtype=_F64)
    aa = r.u(B, nmv, lo=0.0, hi=0.22)
    slew = r.u(B, nmv, lo=0.06, hi=0.12)
    ulo = torch.full((B, nmv), _U_LO, dtype=_F64)
    uhi = torch.full((B, nmv), _U_HI, dtype=_F64)

    bandf = torch.where(trk > 0.5, torch.full((B, ncv), 0.04, dtype=_F64), torch.where(zon > 0.5, torch.full((B, ncv), 0.05, dtype=_F64), torch.ones((B, ncv), dtype=_F64)))
    tlag = torch.ones((B, ncv), dtype=_F64)
    wa = torch.zeros((B, ncv), dtype=_F64)
    wb = torch.full((B, ncv), 0.5, dtype=_F64)
    wc = torch.full((B, ncv), 0.5, dtype=_F64)

    # Exact steady-state bias at u0 = 0.50, dlev = 0.0 -> v0 = 0.50 on all process CVs
    un0 = torch.full((B, nmv), 0.50, dtype=_F64)
    ue0 = valve_flow(un0, gam, mvm)
    dlev0 = torch.zeros((B, ndq), dtype=_F64)
    w0 = torch.cat((ue0, dlev0), dim=1)
    bias = (0.50 - (K * w0[:, None, :]).sum(dim=-1)) * prc

    dt_choices = torch.tensor(_DTS_CHOICES, dtype=_F64)
    dt_vec = dt_choices[r.randint(0, len(_DTS_CHOICES) - 1, B)]

    # Smooth unmeasured input loads (OU + 2-harmonic periodic) + smooth per-CV output drift (od)
    ou_a = r.u(B, ndq, lo=0.95, hi=0.985) * dact
    ou_s = r.u(B, ndq, lo=0.035, hi=0.068) * dact

    n_harm = 2
    t_h0 = r.u(B, ndq, lo=38.0, hi=78.0)
    t_h1 = r.u(B, ndq, lo=82.0, hi=155.0)
    per_w = torch.stack((2.0 * math.pi / t_h0, 2.0 * math.pi / t_h1), dim=-1)
    per_amp = torch.stack(
        (r.u(B, ndq, lo=0.06, hi=0.14), r.u(B, ndq, lo=0.05, hi=0.11)),
        dim=-1,
    ) * dact[:, :, None]
    per_ph_post = r.u(B, ndq, n_harm, lo=0.0, hi=2.0 * math.pi)
    per_ph_pre = torch.remainder(per_ph_post - per_w * float(T_pre), 2.0 * math.pi)

    od_a = r.u(B, ncv, lo=0.94, hi=0.98) * prc
    od_l = r.u(B, ncv, lo=0.72, hi=0.86) * prc
    od_s = r.u(B, ncv, lo=0.020, hi=0.038) * prc

    nw = r.u(B, ncv, lo=0.0008, hi=0.0022) * prc
    as_f = r.u(B, ncv, lo=0.15, hi=0.32) * prc

    # ---- 6. Incumbent controller regime assignment (balanced across all 4 regimes when mixed)
    if incumbent_mode == "mixed_pi_pid":
        reg_off = _mix_seed(base_seed, 0x2222) % len(INCUMBENT_REGIMES)
        regime_id = (torch.arange(B, dtype=torch.long) + reg_off) % len(INCUMBENT_REGIMES)
        if B >= len(INCUMBENT_REGIMES):
            perm_r = torch.argsort(r_reg.u(B))
            regime_id = regime_id[perm_r]
    else:
        regime_id = torch.full((B,), INCUMBENT_REGIMES.index(incumbent_mode), dtype=torch.long)
    regime_names = tuple(INCUMBENT_REGIMES[int(i)] for i in regime_id.tolist())

    # ---- 7. Prehistory & post-handover schedules (100% analytically reachable inside [_U_SAFE_LO, _U_SAFE_HI])
    K_mv = K[:, :nmv, :nmv]
    K_d_trk = K[:, :nmv, nmv:]
    bias_trk = bias[:, :nmv]

    # Prehistory segments (nseg_pre = 3): smooth load steps + optional modest SP step for regime 3
    tgt_pre0 = torch.full((B, nmv), 0.50, dtype=_F64)
    dlev_pre0 = dlev0.clone()

    is_step_reg = (regime_id == 3)  # step_plus_load_confounded
    # Mid-prehistory load shift (seg 1)
    raw_d1 = torch.zeros((B, ndq), dtype=_F64)
    raw_d1[:, nd:] = r_sched.sign(B, nq) * r_sched.u(B, nq, lo=0.18, hi=0.36)
    raw_sp1 = torch.where(
        is_step_reg[:, None],
        r_sched.sign(B, nmv) * r_sched.u(B, nmv, lo=0.06, hi=0.11),
        torch.zeros((B, nmv), dtype=_F64),
    )
    sp1_ok, d1_ok, u_pre1, ue_pre1 = _scale_delta_for_safe_u(
        K_mv, K_d_trk, gam, ue0, raw_sp1, raw_d1, u_lo=0.22, u_hi=0.78
    )
    tgt_pre1 = tgt_pre0 + sp1_ok
    dlev_pre1 = dlev_pre0 + d1_ok

    # Late-prehistory load shift (seg 2): return setpoint cleanly to 0.50, shift unmeasured load
    raw_d2 = torch.zeros((B, ndq), dtype=_F64)
    raw_d2[:, nd:] = -raw_d1[:, nd:] * r_sched.u(B, nq, lo=0.45, hi=1.15)
    raw_sp2 = tgt_pre0 - tgt_pre1  # return cleanly to 0.50 before handover
    sp2_ok, d2_ok, u_ho_ss, ue_ho_ss = _scale_delta_for_safe_u(
        K_mv, K_d_trk, gam, ue_pre1, raw_sp2, raw_d2, u_lo=0.22, u_hi=0.78
    )
    tgt_ho_trk = tgt_pre1 + sp2_ok
    dlev_ho = dlev_pre1 + d2_ok
    u_ho_ss, ue_ho_ss = _solve_steady_u(K_mv, K_d_trk, bias_trk, gam, tgt_ho_trk, dlev_ho)
    w_ho = torch.cat((ue_ho_ss, dlev_ho), dim=1)
    v_ho_ss = ((K * w_ho[:, None, :]).sum(dim=-1) + bias) * prc

    # Post-handover segments (nseg_post = 4): seg 0 = handover, seg 1 = sudden shock at k in [6, 20], segs 2-3 = later shocks
    shock_off = _mix_seed(base_seed, 0x3333) % len(SHOCK_KINDS)
    shock_kind_id = (torch.arange(B, dtype=torch.long) + shock_off) % len(SHOCK_KINDS)
    shock_kind_names = tuple(SHOCK_KINDS[int(i)] for i in shock_kind_id.tolist())

    post_tgts_trk = [tgt_ho_trk]
    post_dlevs = [dlev_ho]
    post_v_all = [v_ho_ss]
    cur_tgt = tgt_ho_trk
    cur_dlev = dlev_ho
    cur_ue = ue_ho_ss

    for s_idx in range(1, 4):
        sk = shock_kind_id if s_idx == 1 else r_sched.randint(0, 2, B)
        want_load = (sk == 0) | (sk == 2)
        want_sp = (sk == 1) | (sk == 2)

        raw_dd = torch.zeros((B, ndq), dtype=_F64)
        # Push away from extreme dlev so shocks remain lively and bounded inside [-0.9, 0.9]
        d_dir = torch.where(cur_dlev[:, nd:] > 0.25, -torch.ones((B, nq), dtype=_F64), torch.where(cur_dlev[:, nd:] < -0.25, torch.ones((B, nq), dtype=_F64), r_sched.sign(B, nq)))
        raw_dd[:, nd:] = torch.where(
            want_load[:, None],
            d_dir * r_sched.u(B, nq, lo=0.28, hi=0.52),
            torch.zeros((B, nq), dtype=_F64),
        )
        # Push tracked setpoints away from boundaries so step magnitude is 3..6 * bandf (0.12..0.24)
        sp_dir = torch.where(cur_tgt > 0.62, -torch.ones((B, nmv), dtype=_F64), torch.where(cur_tgt < 0.38, torch.ones((B, nmv), dtype=_F64), r_sched.sign(B, nmv)))
        raw_dsp = torch.where(
            want_sp[:, None],
            sp_dir * r_sched.u(B, nmv, lo=0.12, hi=0.24),
            torch.zeros((B, nmv), dtype=_F64),
        )
        dsp_ok, dd_ok, _, ue_nxt = _scale_delta_for_safe_u(
            K_mv, K_d_trk, gam, cur_ue, raw_dsp, raw_dd, u_lo=_U_SAFE_LO, u_hi=_U_SAFE_HI
        )
        nxt_tgt = (cur_tgt + dsp_ok).clamp(0.14, 0.86)
        nxt_dlev = (cur_dlev + dd_ok).clamp(-1.1, 1.1)
        _, ue_nxt_exact = _solve_steady_u(K_mv, K_d_trk, bias_trk, gam, nxt_tgt, nxt_dlev)
        w_nxt = torch.cat((ue_nxt_exact, nxt_dlev), dim=1)
        v_nxt = ((K * w_nxt[:, None, :]).sum(dim=-1) + bias) * prc

        post_tgts_trk.append(nxt_tgt)
        post_dlevs.append(nxt_dlev)
        post_v_all.append(v_nxt)
        cur_tgt, cur_dlev, cur_ue = nxt_tgt, nxt_dlev, ue_nxt_exact

    # Zone limits strictly enclose all prehistory & post-handover steady states with realistic margin
    w_pre0 = torch.cat((ue0, dlev_pre0), dim=1)
    v_pre0 = ((K * w_pre0[:, None, :]).sum(dim=-1) + bias) * prc
    w_pre1 = torch.cat((ue_pre1, dlev_pre1), dim=1)
    v_pre1 = ((K * w_pre1[:, None, :]).sum(dim=-1) + bias) * prc
    v_stack = torch.stack([v_pre0, v_pre1] + post_v_all, dim=0)
    z_margin_lo = r_sched.u(B, ncv, lo=0.12, hi=0.22)
    z_margin_hi = r_sched.u(B, ncv, lo=0.12, hi=0.22)
    z_lo = v_stack.amin(dim=0) - z_margin_lo
    z_hi = v_stack.amax(dim=0) + z_margin_hi

    # Scoring allowance width (accounts for smooth unmeasured OU/periodic + od variance)
    alo_w = torch.full((B, ncv), 0.35, dtype=_F64)

    # ---- 8. Optional slot permutation (shared across prehistory & post-handover)
    if permute_slots:
        row_perm: Optional[torch.Tensor] = torch.argsort(r_perm.u(B, ncv), dim=-1)
        mv_perm: Optional[torch.Tensor] = torch.argsort(r_perm.u(B, nmv), dim=-1)
    else:
        row_perm = None
        mv_perm = None

    # ---- 9. Common static dictionary `c` factory
    def _make_c(per_ph: torch.Tensor) -> dict[str, torch.Tensor]:
        to_f = lambda t: t.to(device=dev, dtype=dtype)  # noqa: E731
        return {
            "trk": to_f(trk),
            "zon": to_f(zon),
            "dvr": to_f(dvr),
            "prc": to_f(prc),
            "rowm": to_f(rowm),
            "mvm": to_f(mvm),
            "dact": to_f(dact),
            "link": to_f(link),
            "rst": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "integ": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "tint": torch.full((B, ncv), 20.0, dtype=dtype, device=dev),
            "lam": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "vc": torch.full((B, ncv), 0.5, dtype=dtype, device=dev),
            "nlag": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "bias": to_f(bias),
            "bandf": to_f(bandf),
            "sband": to_f(bandf),
            "aa": to_f(aa),
            "slew": to_f(slew),
            "c_seat": to_f(c_seat),
            "warp": torch.zeros((B,), dtype=dtype, device=dev),
            "jload": torch.zeros((B,), dtype=torch.long, device=dev),
            "uref": torch.full((B,), 0.5, dtype=dtype, device=dev),
            "kap": torch.ones((B,), dtype=dtype, device=dev),
            "dt": to_f(dt_vec),
            "dvsel": dvsel.to(device=dev, dtype=torch.long),
            "curve_kind": torch.full((B, ncv), CURVE_MONOTONE, dtype=torch.long, device=dev),
            "psign": to_f(gain_sign),
            "ou_a": to_f(ou_a),
            "ou_s": to_f(ou_s),
            "per_amp": to_f(per_amp),
            "per_w": to_f(per_w),
            "per_ph": to_f(per_ph),
            "od_a": to_f(od_a),
            "od_s": to_f(od_s),
            "od_l": to_f(od_l),
            "nw": to_f(nw),
            "cn_a": torch.full((B, ncv), 0.9, dtype=dtype, device=dev),
            "cn_s": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "as": to_f(as_f),
            "quant": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "an_T": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "an_ph": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "spike": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "bad": torch.zeros((B, ncv), dtype=dtype, device=dev),
            "mech": torch.zeros((B,), dtype=dtype, device=dev),
            "mrow": torch.zeros((B, ncv), dtype=dtype, device=dev),
        }

    # Pack layout from base segment
    seg_base = _pack_segment_dict(
        K=K, p1r=p1r, p1i=p1i, p2r=p2r, p2i=p2i,
        c0r=c0r, c0i=c0i, c1r=c1r, c1i=c1i, dead=dead,
        gam=gam, fs=fs, fd=fd, tlag=tlag, wa=wa, wb=wb, wc=wc, bias=bias, dlev=dlev_pre0,
    )
    lay, _ = pack_layout(seg_base, SEG_FIELDS)

    # ---- 10. Assemble post-handover ProcessBatch (k = 0 at handover, sudden shock at k in [6, 20])
    post_segs = [dict(seg_base, dlev=dl) for dl in post_dlevs]
    post_tasks = [
        _build_task_dict(
            B=B, n_cv=ncv, n_mv=nmv, tgt_trk=tt,
            trk=trk, zon=zon, dvr=dvr, bandf=bandf,
            z_lo=z_lo, z_hi=z_hi, ulo=ulo, uhi=uhi, alo_w=alo_w,
        )
        for tt in post_tgts_trk
    ]
    tlay, _ = pack_layout(post_tasks[0], TASK_FIELDS)
    P_post = torch.stack([flatten_fields(s, SEG_FIELDS) for s in post_segs], dim=1).to(device=dev, dtype=dtype)
    T_post = torch.stack([flatten_fields(t, TASK_FIELDS) for t in post_tasks], dim=1).to(device=dev, dtype=dtype)

    k1_max = min(20, max(6, H_post // 4))
    k_shock = r_sched.randint(6, k1_max, B)
    k2_lo, k2_hi = min(180, max(k1_max + 20, H_post // 3)), min(280, max(k1_max + 40, H_post // 2))
    k3_lo, k3_hi = min(400, max(k2_hi + 20, (2 * H_post) // 3)), min(520, max(k2_hi + 40, H_post - 40))
    if k2_hi < k2_lo:
        k2_hi = k2_lo
    if k3_hi < k3_lo:
        k3_hi = k3_lo
    k2 = r_sched.randint(k2_lo, k2_hi, B)
    k3 = r_sched.randint(k3_lo, k3_hi, B)

    seg_k_post = torch.stack((torch.zeros(B, dtype=torch.long), k_shock, k2, k3), dim=1).to(dev)
    kinds_post = torch.full((B, 4), -1, dtype=torch.long, device=dev)
    kinds_post[:, 1] = torch.where(shock_kind_id == 0, torch.full((B,), 3, dtype=torch.long), torch.where(shock_kind_id == 1, torch.zeros(B, dtype=torch.long), torch.full((B,), 2, dtype=torch.long))).to(dev)
    kinds_post[:, 2:] = 2
    ramp_post = torch.zeros((B, 4), dtype=dtype, device=dev)
    hold_k_post = seg_k_post.clone()

    start_post = {
        "un": u_ho_ss.to(device=dev, dtype=dtype),
        "u": u_ho_ss.to(device=dev, dtype=dtype),
        "ue": ue_ho_ss.to(device=dev, dtype=dtype),
        "v": v_ho_ss.to(device=dev, dtype=dtype),
        "tgt": post_tasks[0]["tgt"].to(device=dev, dtype=dtype),
        "mx": torch.zeros((B, 1), dtype=dtype, device=dev),
    }

    batch_seed = _mix_seed(base_seed, 0x7007)
    batch = ProcessBatch(
        n=B,
        dims=(ncv, nmv, nd, nq),
        P=P_post,
        lay=lay,
        T=T_post,
        tlay=tlay,
        c=_make_c(per_ph_post),
        start=start_post,
        seg_k=seg_k_post,
        kinds=kinds_post,
        ramp=ramp_post,
        hold_k=hold_k_post,
        k_first=torch.zeros((B,), dtype=torch.long, device=dev),
        settled_k=seg_k_post.clone(),
        tgt_ramp=None,
        s0=0,
        dmax=DMAX,
        seed=batch_seed,
        row_perm=row_perm.to(dev) if row_perm is not None else None,
        mv_perm=mv_perm.to(dev) if mv_perm is not None else None,
        blind=False,
        meta={
            "generator": "long_delay_pid_handover",
            "seed": base_seed,
            "delay_range": [d_lo, d_hi],
            "rhp_prob": rhp_p,
            "prehistory_ticks": T_pre,
            "incumbent_mode": incumbent_mode,
            "continuable": False,
        },
    )

    # ---- 11. Tune per-unit, per-loop incumbent PI/PID gains across the 4 regimes
    dq_du0 = valve_flow_deriv(un0, gam)
    k_loop_dc = k_diag * dq_du0
    g_abs = k_loop_dc.abs().clamp_min(0.20)
    tau_d_f = dd_pair.clamp_min(1.0)
    tau_1_f = tau1_pair.clamp_min(2.0)

    # Regime 0: well_tuned_pi (IMC/Lambda rule scaled to long dead-time)
    tau_c0 = tau_d_f * r_reg.u(B, nmv, lo=0.85, hi=1.45)
    kp0 = (tau_1_f / (tau_c0 + tau_d_f)).clamp(0.20, 0.72) / g_abs * r_reg.u(B, nmv, lo=0.85, hi=1.20)
    ti0 = torch.maximum(tau_1_f, 0.90 * tau_d_f) * r_reg.u(B, nmv, lo=1.00, hi=1.60)
    ki0 = kp0 / ti0.clamp_min(6.0)
    kd0 = torch.zeros((B, nmv), dtype=_F64)

    # Regime 1: sluggish_pi (overly conservative plant PI with very slow reset)
    kp1 = r_reg.u(B, nmv, lo=0.14, hi=0.30) / g_abs
    ti1 = (tau_1_f + tau_d_f) * r_reg.u(B, nmv, lo=2.50, hi=4.50)
    ki1 = kp1 / ti1.clamp_min(15.0)
    kd1 = torch.zeros((B, nmv), dtype=_F64)

    # Regime 2: detuned_oscillatory_pid (aggressive PID ignoring dead-time -> closed-loop hunting)
    kp2 = r_reg.u(B, nmv, lo=0.75, hi=1.35) / g_abs
    ti2 = (tau_d_f * r_reg.u(B, nmv, lo=0.55, hi=0.95)).clamp_min(6.0)
    ki2 = kp2 / ti2
    kd2 = kp2 * r_reg.u(B, nmv, lo=0.50, hi=1.35)

    # Regime 3: step_plus_load_confounded (incumbent PI/PID under simultaneous steps & loads)
    tau_c3 = tau_d_f * r_reg.u(B, nmv, lo=0.80, hi=1.40)
    kp3 = (tau_1_f / (tau_c3 + tau_d_f)).clamp(0.22, 0.75) / g_abs * r_reg.u(B, nmv, lo=0.85, hi=1.20)
    ti3 = torch.maximum(tau_1_f, 0.85 * tau_d_f) * r_reg.u(B, nmv, lo=0.95, hi=1.55)
    ki3 = kp3 / ti3.clamp_min(6.0)
    kd3 = torch.where(r_reg.bern(0.40, B, nmv), kp3 * r_reg.u(B, nmv, lo=0.25, hi=0.70), torch.zeros((B, nmv), dtype=_F64))

    kp_stack = torch.stack((kp0, kp1, kp2, kp3), dim=1)
    ki_stack = torch.stack((ki0, ki1, ki2, ki3), dim=1)
    kd_stack = torch.stack((kd0, kd1, kd2, kd3), dim=1)
    b_ar = torch.arange(B, dtype=torch.long)
    kp = kp_stack[b_ar, regime_id].to(device=dev, dtype=dtype)
    ki = ki_stack[b_ar, regime_id].to(device=dev, dtype=dtype)
    kd = kd_stack[b_ar, regime_id].to(device=dev, dtype=dtype)
    s_loop = gain_sign.to(device=dev, dtype=dtype)
    slew_d = slew.to(device=dev, dtype=dtype)

    # ---- 12. Run closed-loop incumbent PI/PID prehistory rollout on exact same plant physics
    if T_pre == 0:
        st_handover = reset(batch, calm=False, cold_start_prev_u="current")
        obs0 = observe(batch, st_handover, 0, units="normalized")
        u_tr = st_handover.u[:, None, :].clone()
        y_tr = st_handover.y[:, None, :].clone()
        yt_tr = st_handover.yt[:, None, :].clone()
        tgt_tr = st_handover.target[:, None, :].clone()
        du_tr = torch.zeros((B, 0, nmv), dtype=dtype, device=dev)
        dy_tr = torch.zeros((B, 0, ncv), dtype=dtype, device=dev)
        act_tr = torch.zeros((B, 0, nmv), dtype=dtype, device=dev)
        act_pub_tr = torch.zeros((B, 0, nmv), dtype=dtype, device=dev)
        loss_tr = torch.zeros((B, 0), dtype=dtype, device=dev)
        obs_stacked = {k_: v_.unsqueeze(1)[:, :0] for k_, v_ in obs0.items()}
    else:
        pre_segs = [
            dict(seg_base, dlev=dlev_pre0),
            dict(seg_base, dlev=dlev_pre1),
            dict(seg_base, dlev=dlev_ho),
        ]
        pre_tasks = [
            _build_task_dict(
                B=B, n_cv=ncv, n_mv=nmv, tgt_trk=tt,
                trk=trk, zon=zon, dvr=dvr, bandf=bandf,
                z_lo=z_lo, z_hi=z_hi, ulo=ulo, uhi=uhi, alo_w=alo_w,
            )
            for tt in (tgt_pre0, tgt_pre1, tgt_ho_trk)
        ]
        P_pre = torch.stack([flatten_fields(s, SEG_FIELDS) for s in pre_segs], dim=1).to(device=dev, dtype=dtype)
        T_pre_flat = torch.stack([flatten_fields(t, TASK_FIELDS) for t in pre_tasks], dim=1).to(device=dev, dtype=dtype)

        t_pre1 = max(1, T_pre // 4)
        t_pre2 = max(t_pre1 + 1, (3 * T_pre) // 5)
        seg_k_pre = torch.tensor([[0, t_pre1, t_pre2]], dtype=torch.long, device=dev).expand(B, 3).contiguous()
        kinds_pre = torch.tensor([[-1, 3, 3]], dtype=torch.long, device=dev).expand(B, 3).contiguous()
        ramp_pre = torch.tensor([[0.0, 6.0, 6.0]], dtype=dtype, device=dev).expand(B, 3).contiguous()
        hold_k_pre = seg_k_pre.clone()

        start_pre = {
            "un": un0.to(device=dev, dtype=dtype),
            "u": un0.to(device=dev, dtype=dtype),
            "ue": ue0.to(device=dev, dtype=dtype),
            "v": v_pre0.to(device=dev, dtype=dtype),
            "tgt": pre_tasks[0]["tgt"].to(device=dev, dtype=dtype),
            "mx": torch.zeros((B, 1), dtype=dtype, device=dev),
        }
        pre_batch = ProcessBatch(
            n=B,
            dims=(ncv, nmv, nd, nq),
            P=P_pre,
            lay=lay,
            T=T_pre_flat,
            tlay=tlay,
            c=_make_c(per_ph_pre),
            start=start_pre,
            seg_k=seg_k_pre,
            kinds=kinds_pre,
            ramp=ramp_pre,
            hold_k=hold_k_pre,
            k_first=torch.zeros((B,), dtype=torch.long, device=dev),
            settled_k=seg_k_pre.clone(),
            tgt_ramp=None,
            s0=0,
            dmax=DMAX,
            seed=_mix_seed(base_seed, 0x5005),
            row_perm=row_perm.to(dev) if row_perm is not None else None,
            mv_perm=mv_perm.to(dev) if mv_perm is not None else None,
            blind=False,
        )

        st = reset(pre_batch, calm=False, cold_start_prev_u="current")
        u_list: list[torch.Tensor] = [st.u.clone()]
        y_list: list[torch.Tensor] = [st.y.clone()]
        yt_list: list[torch.Tensor] = [st.yt.clone()]
        tgt_list: list[torch.Tensor] = [st.target.clone()]
        act_list: list[torch.Tensor] = []
        act_pub_list: list[torch.Tensor] = []
        loss_list: list[torch.Tensor] = []
        obs_steps: list[dict[str, torch.Tensor]] = []

        y_prev = st.y[:, :nmv].clone()
        e_prev = (st.target[:, :nmv] - y_prev).clone()
        dy_filt = torch.zeros((B, nmv), dtype=dtype, device=dev)
        dy_filt_prev = torch.zeros((B, nmv), dtype=dtype, device=dev)

        for t_k in range(T_pre):
            obs_k = observe(pre_batch, st, t_k, units="normalized")
            obs_steps.append({k_: v_.clone() for k_, v_ in obs_k.items()})

            y_cur = st.y[:, :nmv]
            r_cur = st.target[:, :nmv]
            e_cur = r_cur - y_cur
            dy_raw = y_cur - y_prev
            # Smooth 1-pole filtered measurement derivative for derivative-on-PV velocity PID
            dy_filt = 0.50 * dy_filt + 0.50 * dy_raw
            de_cur = e_cur - e_prev
            d2y = dy_filt - dy_filt_prev

            # Velocity PI/PID: immediate proportional/derivative action reacts against load-driven dy
            du_cmd = s_loop * (kp * de_cur + ki * e_cur - kd * d2y)
            a_canon = (du_cmd / slew_d.clamp_min(1e-6)).clamp(-1.0, 1.0)
            a_pub = permute_action(a_canon, pre_batch.mv_perm) if pre_batch.mv_perm is not None else a_canon

            st, out_k = step(pre_batch, st, a_pub, t_k)
            y_prev = y_cur.clone()
            e_prev = e_cur.clone()
            dy_filt_prev = dy_filt.clone()

            u_list.append(st.u.clone())
            y_list.append(st.y.clone())
            yt_list.append(st.yt.clone())
            tgt_list.append(st.target.clone())
            act_list.append(a_canon.clone())
            act_pub_list.append(a_pub.clone())
            loss_list.append(out_k.loss.clone())

        # Align handover state target & allowances cleanly with post-handover `batch` at k = 0
        seg0 = torch.zeros((B,), dtype=torch.long, device=dev)
        t0_post = batch.task(seg0, 0)
        alo0_post, ahi0_post = batch.allowance_from_task(seg0, t0_post, 0)
        st_handover = st.replace(
            target=t0_post["tgt"].clone(),
            alo=alo0_post[:, None, :].expand(B, batch.dmax + 1, ncv).contiguous(),
            ahi=ahi0_post[:, None, :].expand(B, batch.dmax + 1, ncv).contiguous(),
            lo=t0_post["lo"][:, None, :].expand(B, batch.dmax + 1, ncv).contiguous(),
            hi=t0_post["hi"][:, None, :].expand(B, batch.dmax + 1, ncv).contiguous(),
        )

        u_tr = torch.stack(u_list, dim=1)
        y_tr = torch.stack(y_list, dim=1)
        yt_tr = torch.stack(yt_list, dim=1)
        tgt_tr = torch.stack(tgt_list, dim=1)
        du_tr = u_tr[:, 1:, :] - u_tr[:, :-1, :]
        dy_tr = y_tr[:, 1:, :] - y_tr[:, :-1, :]
        act_tr = torch.stack(act_list, dim=1)
        act_pub_tr = torch.stack(act_pub_list, dim=1)
        loss_tr = torch.stack(loss_list, dim=1)
        obs_keys = tuple(obs_steps[0].keys())
        obs_stacked = {k_: torch.stack([step_o[k_] for step_o in obs_steps], dim=1) for k_ in obs_keys}

    # ---- 13. Measure prehistory lag-0 causal inversion statistics & package trace + meta
    corr_stats = compute_paired_lag0_correlations(u_tr, y_tr, s_loop)
    inv_unit_mask = corr_stats["inverted_unit_mask"]
    inv_loop_mask = corr_stats["inverted_loop_mask"]

    prehistory_trace: dict[str, Any] = {
        "u": u_tr,
        "y": y_tr,
        "y_true": yt_tr,
        "target": tgt_tr,
        "du": du_tr,
        "dy": dy_tr,
        "action": act_tr,
        "action_canon": act_tr.clone(),
        "action_public": act_pub_tr,
        "loss": loss_tr,
        "obs": obs_stacked,
        "incumbent_regime": regime_names,
    }

    meta: dict[str, Any] = {
        "seed": base_seed,
        "n_units": B,
        "n_cv": ncv,
        "n_mv": nmv,
        "dims": (ncv, nmv, nd, nq),
        "delay_range": (d_lo, d_hi),
        "rhp_prob": rhp_p,
        "prehistory_ticks": T_pre,
        "handover_tick": 0,
        "prehistory_end_tick": T_pre,
        "incumbent_mode": incumbent_mode,
        "incumbent_regimes": regime_names,
        "incumbent_regime_id": regime_id.to(dev),
        "incumbent_kp": kp,
        "incumbent_ki": ki,
        "incumbent_kd": kd,
        "paired_dead_time": dd_pair.to(device=dev, dtype=dtype),
        "dead_time_matrix": dead[:, :, :nmv].to(device=dev, dtype=dtype),
        "gain_matrix": K[:, :, :nmv].to(device=dev, dtype=dtype),
        "gain_sign": s_loop,
        "is_rhp_pair": is_rhp_pair.to(dev),
        "is_rhp_unit": is_rhp_pair.any(dim=-1).to(dev),
        "rhp_beta": rhp_beta_pair.to(device=dev, dtype=dtype),
        "plant_order": plant_order_pair.to(dev),
        "tau1": tau1_pair.to(device=dev, dtype=dtype),
        "tau2": tau2_pair_meta.to(device=dev, dtype=dtype),
        "post_handover_shock_tick": k_shock.to(dev),
        "post_handover_shock_kind": shock_kind_names,
        "lag0_corr_du_dy": corr_stats["corr_du_dy"],
        "lag0_corr_du_dy_prev": corr_stats["corr_du_dy_prev"],
        "level_corr_u_y": corr_stats["corr_u_y"],
        "causal_inversion_mask": inv_loop_mask,
        "causal_inversion_unit_mask": inv_unit_mask,
        "causal_inversion_rate": float(inv_unit_mask.float().mean().item()) if B > 0 else 0.0,
        "causal_inversion_loop_rate": float(inv_loop_mask.float().mean().item()) if inv_loop_mask.numel() > 0 else 0.0,
        "trace_coord_spec": {
            "u": "canonical_normalized",
            "y": "canonical_normalized",
            "y_true": "canonical_normalized",
            "target": "canonical_normalized",
            "du": "canonical_normalized",
            "dy": "canonical_normalized",
            "action": "canonical_normalized",
            "action_canon": "canonical_normalized",
            "action_public": "public_obs_slot_order",
            "obs": "public_obs_slot_order",
        },
    }

    return batch, st_handover, prehistory_trace, meta


__all__ = [
    "DEFAULT_DELAY_RANGE",
    "DEFAULT_PREHISTORY_TICKS",
    "DEFAULT_RHP_PROB",
    "INCUMBENT_MODES",
    "INCUMBENT_REGIMES",
    "SHOCK_KINDS",
    "compute_paired_lag0_correlations",
    "make_long_delay_pid_handover_batch",
]
