"""AIO M.2 (`OmniPlan`): Next-generation 100% pure end-to-end neural Universal APC Foundation Architecture.

Constitutional deployment guarantees:
  - `AIOM2Net` + `AIOM2Controller` is ONE standalone pure neural network mapping public `Obs`
    history directly to valve move increments `a_t in [-1, 1]^{nmv}`.
  - ZERO formulas at deploy: no PID, no RLS, no DMC/MPC QP solver, no Kalman/Smith equations,
    no Erlang/DeltaNet equations, and zero privileged inputs or auxiliary heads.
  - Pure neural breakthroughs over M.1 (`DenseAPCNetV3`):
      1. `encode_public_obs_m2` (`24 CV, 12 MV`): 100% public unit-/offset-invariant encoding adding
         slew-unit realized move (`du_slew_can`), actuator slip (`act_slip`), slew-step rail headroom
         (`log_head_lo/hi_slew`), zero-latency sensor flatline (`is_flat`), and published-graph flags.
      2. `CascadedMultiScaleMemoryM2`: exact O(1) 2-stage cascaded learned EMA bank exposing smooth
         noise-free neural state, velocity (`e1 - e2`), and curvature (`u - 2*e1 + e2`) across
         4 learned timescales (3..384 steps) for integrating & sluggish dynamics.
      3. `GaplessLagPairMemoryM2` & `ResidualLagPairMemoryM2`: 15 contiguous gapless causal lag bins
         covering EVERY step `1..128` (zero blind gaps) with causal 1-step innovation differencing
         and dual-timescale learned EMA, capturing dead-time, RHP sign-flip, and valve stick cleanly.
      4. `NeuralPipelineMemoryM2`: pure-neural edge-conditioned temporal convolution over the 15
         gapless MV lag bins `[t-128..t-1]` injected directly into CV representations (pure-neural
         in-flight pipe & RHP inverse-kick cancellation without any hardcoded Smith/DMC equations,
         bit-exact `forward_seq == forward_step` including truncated prefix warmup!).
      5. `LatentMPCPlannerM2`: deployable `R`-iteration pure-neural latent forward-impact &
         edge-attentive constraint-negotiation action refiner (`R=3` rounds at deploy, <0.5ms),
         jointly supervised during training by `AuxWorldHeadsM2` (4-horizon step-response profile
         `[S4, S16, S48, S128]`, `is_rhp`, `fut4..160`, `in_flight`, `is_frozen`, `is_stuck`).
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from aio.dense_apc import (
    MAX_ROPE_POS,
    RMSNorm,
    _to_tensor,
    symlog,
)
from aio.dense_v3 import (
    DEFAULT_LAGS_V3,
    LOG_STD_MAX,
    LOG_STD_MIN,
    AxialPairMixV3,
    LayerCacheV3,
    NeuralMVGramV3,
    PairRefinerV3,
    SpatioTemporalBlockV3,
)
from hflash.protocol.obs import Obs, PublicSpec

CF_M2: int = 24
MF_M2: int = 12
MF_M3: int = 16
SLEW_COORD_CAPPED_V1: str = "capped_v1"
SLEW_COORD_NOMINAL_V2: str = "nominal_v2"
VALID_SLEW_COORD_VERSIONS: tuple[str, ...] = (SLEW_COORD_CAPPED_V1, SLEW_COORD_NOMINAL_V2)

# 15 contiguous gapless causal lag bins spanning EVERY integer lag from 1 to 128 (zero blind gaps!)
DEFAULT_LAG_BINS_M2: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 2),
    (3, 4),
    (5, 6),
    (7, 9),
    (10, 13),
    (14, 18),
    (19, 24),
    (25, 32),
    (33, 42),
    (43, 54),
    (55, 68),
    (69, 84),
    (85, 104),
    (105, 128),
)


def resolve_lag_bins(
    lag_bins: Optional[tuple[tuple[int, int], ...]] = None,
    max_lag: int = 128,
) -> tuple[tuple[int, int], ...]:
    src = DEFAULT_LAG_BINS_M2 if lag_bins is None else tuple((int(a), int(b)) for a, b in lag_bins)
    ml = max(1, int(max_lag))
    out: list[tuple[int, int]] = []
    for lo, hi in src:
        if lo <= ml:
            out.append((max(1, lo), min(ml, hi)))
    if out and ml > out[-1][1] and (lag_bins is None or src == DEFAULT_LAG_BINS_M2):
        cur = out[-1][1] + 1
        step = 32
        while cur <= ml:
            hi_ext = min(ml, cur + step - 1)
            out.append((cur, hi_ext))
            cur = hi_ext + 1
    return tuple(out) if out else ((1, 1),)


def _build_bin_matrix(lag_bins: tuple[tuple[int, int], ...], max_lag: int, mode: str = "mean") -> torch.Tensor:
    """Build `(max_lag, n_bins)` lag-aggregation weight matrix (`lag_idx = lag - 1`)."""
    mat = torch.zeros(max_lag, len(lag_bins), dtype=torch.float32)
    for bi, (lo, hi) in enumerate(lag_bins):
        w = float(hi - lo + 1)
        scale = (1.0 / w) if mode == "mean" else (1.0 / math.sqrt(w))
        mat[lo - 1 : hi, bi] = scale
    return mat


def _aggregate_bins_seq(
    x_pad: torch.Tensor,
    T: int,
    max_lag: int,
    lo_t: torch.Tensor,
    hi_t: torch.Tensor,
    scale_t: torch.Tensor,
) -> torch.Tensor:
    """Exact vectorized prefix-sum aggregation over all contiguous lag bins in O(T * n_bins).

    Args:
        x_pad: `(B, max_lag + T, nmv, D)` tensor where index `max_lag + t` is step `t`.
    Returns:
        `(B, T, nmv, n_bins, D)` float32 tensor matching `_aggregate_bins_step` to <1e-6.
    """
    dev = x_pad.device
    cs = F.pad(x_pad.float().cumsum(dim=1), (0, 0, 0, 0, 1, 0))  # (B, max_lag + T + 1, nmv, D)
    t_ar = torch.arange(T, device=dev, dtype=torch.long)[:, None]  # (T, 1)
    end_idx = max_lag + t_ar - lo_t[None, :] + 1  # (T, n_bins)
    sta_idx = max_lag + t_ar - hi_t[None, :]  # (T, n_bins)
    # Gather via advanced indexing -> (B, T, n_bins, nmv, D) -> permute to (B, T, nmv, n_bins, D)
    sums = cs[:, end_idx] - cs[:, sta_idx]
    return (sums * scale_t[None, None, :, None, None]).permute(0, 1, 3, 2, 4).contiguous()


def _aggregate_bins_step(
    ring: torch.Tensor,
    ptr: Union[int, torch.Tensor],
    filled: Union[int, torch.Tensor],
    max_lag: int,
    ar_lags: torch.Tensor,
    bin_mat: torch.Tensor,
) -> torch.Tensor:
    """Exact O(max_lag) single-step lag-bin aggregation matching `_aggregate_bins_seq` to <1e-6.

    Args:
        ring: `(B, nmv, max_lag + 1, D)` circular buffer (queried BEFORE inserting current step `t`).
    Returns:
        `(B, nmv, n_bins, D)` float32 tensor.
    """
    W_p = max_lag + 1
    slots = torch.remainder(ptr - ar_lags, W_p)  # (max_lag,)
    valid = (ar_lags <= filled).to(dtype=torch.float32)  # (max_lag,)
    hist = ring.index_select(2, slots).float() * valid[None, None, :, None]  # (B, nmv, max_lag, D)
    return torch.einsum("bmld,lk->bmkd", hist, bin_mat).contiguous()


def resolve_mv_unit_slew(
    obs: Mapping[str, Any],
    *,
    use_nominal_slew: bool = True,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single canonical MV unit-slew denominator shared across encoding, training collection, and deploy (#331).

    Returns `(slew_unit, has_trusted_denom)`:
      - `nominal_v2` (`use_nominal_slew=True`) with `mv_slew_nom`: uses `mv_slew_nom`.
      - `capped_v1` (`use_nominal_slew=False`): uses `mv_slew` on open intervals, and falls back to
        `mv_slew_nom` (when present) on pinned single-point intervals (`mv_hi - mv_lo <= 0`).
      - When no finite denominator `> 1e-9` exists, sets `has_trusted_denom=False` and returns a safe
        unit `1.0` denominator so callers mark realized displacements invalid instead of dividing by `1e-9`.
    """
    ref = obs["mv_slew"]
    dev = device if device is not None else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu"))
    slew = _to_tensor(ref, dev, dtype)
    nom_raw = obs.get("mv_slew_nom")
    if nom_raw is not None:
        nom = _to_tensor(nom_raw, dev, dtype)
        if use_nominal_slew:
            raw_den = nom
        else:
            u_lo = _to_tensor(obs["mv_lo"], dev, dtype)
            u_hi = _to_tensor(obs["mv_hi"], dev, dtype)
            raw_den = torch.where((u_hi - u_lo) <= 0.0, nom, slew)
    else:
        raw_den = slew
    trusted = torch.isfinite(raw_den) & (raw_den > 1e-9)
    slew_unit = torch.where(trusted, raw_den, torch.ones_like(raw_den)).clamp_min(1e-9)
    return slew_unit, trusted


# ==============================================================================
# 1. Exact Unit- & Offset-Invariant Public Observation Encoder M.2 (24 CV, 12 MV)
# ==============================================================================
def encode_public_obs_m2(
    obs: Mapping[str, Any],
    prev_act: Optional[torch.Tensor] = None,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    units: Optional[str] = None,
    mv_dim: int = MF_M2,
    use_nominal_slew: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode public `Obs` into canonical direct-acting `(cv_feat (24), mv_feat (12), pairing, cm, mm, s_sign)`.

    100% public `Obs` keys only, 100% unit- & offset-invariant, exact sign-mirror symmetry,
    zero formulas / zero leakage. Exposes:
      - CV (+4): `is_flat` (zero-latency freeze/silent-dropout cue), `has_pub_pair`, `log_n_mv_pub`, `y_in_zone`.
      - MV (+4): `du_slew_can` (realized move in action units), `act_slip = pa_can - du_slew_can`
        (valve slew-degrade / rail / stiction cue), `log_head_lo_slew`, `log_head_hi_slew` (steps to rail).
    """
    ref = obs["cv_value"]
    dev = device if device is not None else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu"))
    g = lambda k: _to_tensor(obs[k], dev, dtype)  # noqa: E731

    y = g("cv_value")
    prev_y = g("cv_prev")
    tgt = g("cv_target")
    prev_tgt = g("cv_prev_target")
    lo = g("cv_lo")
    hi = g("cv_hi")
    band = g("cv_band").clamp_min(1e-12)
    tol = (_to_tensor(obs["cv_tol"], dev, dtype) if "cv_tol" in obs else band).clamp_min(1e-12)
    cv_mask = g("cv_mask")
    is_trk = g("cv_is_tracked")
    is_zon = g("cv_is_zone")
    is_dv = g("cv_is_dv")
    known = g("cv_known")
    age = g("cv_age")
    prio = g("cv_priority")
    dt_obs = g("dt")

    u = g("mv_pos")
    prev_u = g("mv_prev_pos")
    u_lo = g("mv_lo")
    u_hi = g("mv_hi")
    slew = g("mv_slew")
    mv_mask = g("mv_mask")
    pairing = g("pairing")
    gain_sign = g("gain_sign")
    has_pair_sign = ("pair_sign" in obs) and (obs["pair_sign"] is not None)
    pair_sign = g("pair_sign") if has_pair_sign else None

    unbatched = y.ndim == 1
    if unbatched:
        y, prev_y, tgt, prev_tgt = y[None], prev_y[None], tgt[None], prev_tgt[None]
        lo, hi, band, tol = lo[None], hi[None], band[None], tol[None]
        cv_mask, is_trk, is_zon, is_dv = cv_mask[None], is_trk[None], is_zon[None], is_dv[None]
        known, age, prio = known[None], age[None], prio[None]
        u, prev_u, u_lo, u_hi, slew = u[None], prev_u[None], u_lo[None], u_hi[None], slew[None]
        mv_mask, pairing, gain_sign = mv_mask[None], pairing[None], gain_sign[None]
        if pair_sign is not None and pair_sign.ndim == 2:
            pair_sign = pair_sign[None]
        dt_obs = dt_obs.reshape(1)

    dt_b = dt_obs
    while dt_b.ndim < y.ndim - 1:
        dt_b = dt_b.unsqueeze(-1)
    if dt_b.ndim == y.ndim - 1:
        dt_b = dt_b.unsqueeze(-1)
    dt_cv = dt_b.expand_as(y).clamp_min(1e-6)

    # Convert cv_age to decision steps using explicit `units` from PublicSpec whenever supplied
    # (Issue #175: never infer units globally across a batch of independent plants).
    if units is not None:
        u_mode = str(units).strip().lower()
        if u_mode == "normalized":
            age_steps = age
        elif u_mode == "physical":
            age_steps = age / dt_cv
        else:
            raise ValueError(f"Unsupported units={units!r}; expected 'normalized' or 'physical'")
    else:
        mv_act = mv_mask > 0.5
        cv_act = cv_mask > 0.5
        mv_bad = (((u_lo + 1.0).abs() > 1e-3) | ((u_hi - 1.0).abs() > 1e-3)) & mv_act
        if obs.get("mv_slew_nom") is not None:
            nom_chk = g("mv_slew_nom")
            if unbatched and nom_chk.ndim == 1:
                nom_chk = nom_chk[None]
            scaled = ((u_hi + u_lo).abs() <= 1e-5) & (u_hi >= -1e-6) & (u_hi <= 1.0 + 1e-5) & ((nom_chk - 128.0).abs() < 1e-3)
            mv_bad = mv_bad & (~scaled)
        cv_bad = ((band - 1.0).abs() > 1e-3) & cv_act
        is_norm_row = (~mv_bad.any(dim=-1)) & (~cv_bad.any(dim=-1))
        age_steps = torch.where(is_norm_row.unsqueeze(-1), age, age / dt_cv)

    s_sign = torch.where(gain_sign < -0.5, -torch.ones_like(gain_sign), torch.ones_like(gain_sign))
    if pair_sign is not None:
        # Optional signed qualitative prior matrix in physical coordinates ({-1, 0, +1}^{ncv x nmv}):
        # multiply by `s_sign` so canonical coordinates preserve exact MV sign-mirror equivariance
        # even when a single MV pushes one CV positively (+1) and another CV negatively (-1).
        ps_clean = pair_sign.clamp(-1.0, 1.0) * cv_mask[..., :, None] * mv_mask[..., None, :]
        pair_clean = ps_clean * s_sign[..., None, :]
    else:
        ps_clean = None
        pair_clean = pairing * cv_mask[..., :, None] * mv_mask[..., None, :]
    known_b = known > 0.5
    zero_cv = torch.zeros_like(y)
    stiff = (band / tol).clamp(1.0, 200.0)

    err_sc = torch.where(known_b, (y - tgt) / band, zero_cv)
    dy_sc = torch.where(known_b, (y - prev_y) / band, zero_cv)
    err_tol = torch.where(known_b, (y - tgt) / tol, zero_cv)
    dy_tol = torch.where(known_b, (y - prev_y) / tol, zero_cv)
    viol_lo = torch.where(known_b, F.relu(lo - y) / tol, zero_cv)
    viol_hi = torch.where(known_b, F.relu(y - hi) / tol, zero_cv)
    marg_lo = torch.where(known_b, F.relu(y - lo) / tol, zero_cv)
    marg_hi = torch.where(known_b, F.relu(hi - y) / tol, zero_cv)
    lo_rel = (lo - tgt) / band
    hi_rel = (hi - tgt) / band
    dtgt = (tgt - prev_tgt) / band
    log_age = torch.log1p(age_steps.clamp_min(0.0))
    log_dt = torch.log1p(dt_cv.clamp_min(0.0)) / 10.0

    # New M.2 public CV features (100% unit- & offset-invariant)
    is_flat = (((y - prev_y).abs() < 1e-7 * band) & known_b & (age_steps < 0.5)).to(dtype)
    pub_deg = pair_clean.abs().sum(dim=-1)
    has_pub_pair = (pub_deg > 0.5).to(dtype)
    log_n_mv_pub = torch.log1p(pub_deg)
    y_in_zone = ((y >= lo) & (y <= hi) & (is_zon > 0.5) & known_b).to(dtype)

    cv_feat = (
        torch.stack(
            (
                symlog(err_sc),
                symlog(dy_sc),
                symlog(err_tol),
                symlog(dy_tol),
                symlog(viol_lo),
                symlog(viol_hi),
                symlog(marg_lo),
                symlog(marg_hi),
                symlog(lo_rel),
                symlog(hi_rel),
                symlog(dtgt),
                torch.log(stiff),
                is_trk,
                is_zon,
                is_dv,
                symlog(prio),
                known_b.to(dtype),
                log_age,
                log_dt,
                cv_mask,
                is_flat,
                has_pub_pair,
                log_n_mv_pub,
                y_in_zone,
            ),
            dim=-1,
        )
        * cv_mask[..., None]
    )

    width = (u_hi - u_lo).clamp_min(0.0)
    scale_hint = slew
    if obs.get("mv_slew_nom") is not None:
        scale_hint = g("mv_slew_nom")
        if unbatched and scale_hint.ndim == 1:
            scale_hint = scale_hint[None]
    span = torch.maximum(width, (scale_hint / 64.0).clamp_min(1e-9))
    radius = width / span
    # `mv_slew` is max reachable single-step travel within `[u_lo, u_hi]`; `mv_slew_nom` is the
    # nominal action `1.0` step increment (#312, #325, #331). Single canonical denominator rule.
    slew_act_raw, slew_act_ok = resolve_mv_unit_slew(
        obs, use_nominal_slew=bool(use_nominal_slew), device=dev, dtype=dtype
    )
    if unbatched and slew_act_raw.ndim == 1:
        slew_act_raw = slew_act_raw[None]
        slew_act_ok = slew_act_ok[None]
    slew_act = slew_act_raw
    has_prev_slew_nom = (
        bool(use_nominal_slew) and ("mv_prev_slew_nom" in obs) and (obs["mv_prev_slew_nom"] is not None)
    )
    if has_prev_slew_nom:
        psn_raw = g("mv_prev_slew_nom")
        if unbatched and psn_raw.ndim == 1:
            psn_raw = psn_raw[None]
        slew_req = psn_raw.clamp_min(1e-9)
    else:
        slew_req = slew_act
    u_norm = 2.0 * (u - u_lo) / span - radius
    du_norm = 2.0 * (u - prev_u) / span
    slew_norm = 2.0 * torch.minimum(slew, width) / span

    u_can = u_norm * s_sign
    du_can = du_norm * s_sign
    if prev_act is None:
        pa_can = torch.zeros_like(u_can)
    else:
        pa = prev_act.to(device=dev, dtype=dtype)
        if unbatched and pa.ndim == 1:
            pa = pa[None]
        pa_can = pa * s_sign

    head_lo = (radius + u_can).clamp(0.0, 2.0)
    head_hi = (radius - u_can).clamp(0.0, 2.0)
    if ps_clean is not None:
        sign_can = ((gain_sign.abs() > 0.5) | (ps_clean.abs().amax(dim=-2) > 0.5)).to(dtype)
    else:
        sign_can = (gain_sign.abs() > 0.5).to(dtype)

    # New M.2 public MV features in nominal action-unit slew coordinates (exact sign-mirror equivariant!)
    has_du_cmd = bool(use_nominal_slew) and ("mv_du_cmd" in obs) and (obs["mv_du_cmd"] is not None)
    if has_du_cmd:
        du_cmd_raw = g("mv_du_cmd")
        if unbatched and du_cmd_raw.ndim == 1:
            du_cmd_raw = du_cmd_raw[None]
        if ("mv_du_cmd_valid" in obs) and (obs["mv_du_cmd_valid"] is not None):
            cv_cmd = g("mv_du_cmd_valid")
            if unbatched and cv_cmd.ndim == 1:
                cv_cmd = cv_cmd[None]
            cmd_valid = (cv_cmd > 0.5).to(dtype) * mv_mask
        else:
            cmd_valid = mv_mask
        du_slew_can = (du_cmd_raw * s_sign).clamp(-2.0, 2.0) * cmd_valid
        act_slip = (pa_can - du_slew_can).clamp(-2.0, 2.0) * cmd_valid
    else:
        du_slew_can = (((u - prev_u) / slew_req) * s_sign).clamp(-2.0, 2.0)
        act_slip = (pa_can - du_slew_can).clamp(-2.0, 2.0)
    hl_raw = ((u - u_lo) / slew_act).clamp_min(0.0)
    hh_raw = ((u_hi - u) / slew_act).clamp_min(0.0)
    hl_can = torch.where(s_sign < 0.0, hh_raw, hl_raw)
    hh_can = torch.where(s_sign < 0.0, hl_raw, hh_raw)
    log_head_lo_slew = torch.log1p(hl_can)
    log_head_hi_slew = torch.log1p(hh_can)

    mv_cols: list[torch.Tensor] = [
        u_can.clamp(-4.0, 4.0),
        symlog(du_can * 4.0),
        pa_can,
        slew_norm,
        head_lo,
        head_hi,
        sign_can,
        mv_mask,
        du_slew_can,
        act_slip,
        log_head_lo_slew,
        log_head_hi_slew,
    ]
    if int(mv_dim) == MF_M3:
        # Optional inner-loop / actuator realized readback, saturation & confirmation (#275 / #277 / #306):
        # exact unit-/offset-invariant and odd-symmetric under MV coordinate flip!
        has_ach = ("mv_achieved" in obs) and (obs["mv_achieved"] is not None)
        has_ak = ("mv_ach_known" in obs) and (obs["mv_ach_known"] is not None)
        if has_ak:
            ak_raw = g("mv_ach_known")
            if unbatched and ak_raw.ndim == 1:
                ak_raw = ak_raw[None]
            ak_mask = (ak_raw > 0.5).to(dtype) * mv_mask
        else:
            ak_mask = mv_mask if has_ach else torch.zeros_like(mv_mask)
        if has_ach:
            u_ach = g("mv_achieved")
            if unbatched and u_ach.ndim == 1:
                u_ach = u_ach[None]
            u_ach_gap = ((2.0 * (u - u_ach) / span) * s_sign).clamp(-4.0, 4.0) * ak_mask
            u_ach_gap_slew = symlog(((u - u_ach) / slew_act) * s_sign) * ak_mask * slew_act_ok.to(dtype)
        else:
            u_ach_gap = torch.zeros_like(u_can)
            u_ach_gap_slew = torch.zeros_like(u_can)
        has_sat = ("mv_sat" in obs) and (obs["mv_sat"] is not None)
        if has_sat:
            ms_raw = g("mv_sat")
            if unbatched and ms_raw.ndim == 1:
                ms_raw = ms_raw[None]
            mv_sat_can = ms_raw.clamp(-1.0, 1.0) * s_sign * (ak_mask if has_ak else mv_mask)
        else:
            mv_sat_can = torch.zeros_like(u_can)
        has_conf = ("mv_confirmed" in obs) and (obs["mv_confirmed"] is not None)
        if has_conf:
            mc_raw = g("mv_confirmed")
            if unbatched and mc_raw.ndim == 1:
                mc_raw = mc_raw[None]
            mv_conf_can = (mc_raw > 0.5).to(dtype)
        else:
            mv_conf_can = mv_mask.to(dtype)
        mv_cols.extend((u_ach_gap, u_ach_gap_slew, mv_sat_can, mv_conf_can))
    elif int(mv_dim) != MF_M2:
        raise ValueError(f"Unsupported mv_dim={mv_dim!r}; expected {MF_M2} or {MF_M3}")

    mv_feat = torch.stack(mv_cols, dim=-1) * mv_mask[..., None]

    if unbatched:
        return cv_feat[0], mv_feat[0], pair_clean[0], cv_mask[0], mv_mask[0], s_sign[0]
    return cv_feat, mv_feat, pair_clean, cv_mask, mv_mask, s_sign


def flip_mv_feat_m2(mv_feat: torch.Tensor) -> torch.Tensor:
    """Exact sign-reversal involution on canonical 12-D M.2 or 16-D M.3 MV features (#270/#275).

    Transforms an MV token from canonical `+1` orientation to `-1` orientation:
      - Negates signed coordinates `[u_can, symlog(du_can*4), pa_can, du_slew_can, act_slip]` (0,1,2,8,9)
        and (for 16-D M.3) `[u_ach_gap, u_ach_gap_slew, mv_sat_can]` (12,13,14).
      - Swaps lower/upper rail headrooms `(head_lo <-> head_hi)` (4<->5) and
        `(log_head_lo_slew <-> log_head_hi_slew)` (10<->11).
      - Preserves invariant magnitudes `[slew_norm, sign_can, mv_mask]` (3,6,7) and `mv_confirmed` (15).
    """
    cols = [
        -mv_feat[..., 0],
        -mv_feat[..., 1],
        -mv_feat[..., 2],
        mv_feat[..., 3],
        mv_feat[..., 5],
        mv_feat[..., 4],
        mv_feat[..., 6],
        mv_feat[..., 7],
        -mv_feat[..., 8],
        -mv_feat[..., 9],
        mv_feat[..., 11],
        mv_feat[..., 10],
    ]
    if int(mv_feat.shape[-1]) == MF_M3:
        cols.extend((-mv_feat[..., 12], -mv_feat[..., 13], -mv_feat[..., 14], mv_feat[..., 15]))
    return torch.stack(cols, dim=-1)


def encode_public_obs_m2_dual(
    obs: Mapping[str, Any],
    prev_act: Optional[torch.Tensor] = None,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    units: Optional[str] = None,
    mv_dim: int = MF_M2,
    use_nominal_slew: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Encode public `Obs` plus per-MV dual-orientation mask `dual_mv` and `pair_is_signed` (#270).

    `dual_mv` is `True` on active MV columns lacking a 1-D primary `gain_sign` (`|gain_sign| <= 0.5`),
    covering 2-D-only `pair_sign`, partial-unknown, and fully blind commissioning packets without
    relying on any CV-row-order heuristic.
    """
    cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs_m2(
        obs, prev_act, device=device, dtype=dtype, units=units, mv_dim=mv_dim, use_nominal_slew=use_nominal_slew
    )
    dev = mv_f.device
    gs = _to_tensor(obs["gain_sign"], dev, dtype)
    if gs.ndim != mm.ndim:
        gs = gs.reshape_as(mm)
    dual_mv = (gs.abs() <= 0.5) & (mm > 0.5)
    pair_is_signed = ("pair_sign" in obs) and (obs["pair_sign"] is not None)
    return cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, pair_is_signed


def expand_dual_mv_inputs(
    mv_feat: torch.Tensor,
    pairing: torch.Tensor,
    mv_mask: torch.Tensor,
    dual_mv: torch.Tensor,
    *,
    pair_is_signed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand `(mv_feat, pairing, mv_mask)` from `nmv` physical columns to `2 * nmv` orientation slots (#270).

    Slot layout `[0..nmv-1]` holds the `+` orientation (or canonical known-sign orientation),
    and `[nmv..2*nmv-1]` holds the `-` orientation ONLY for active `dual_mv` columns (masked to 0
    for known-sign MVs). Physical MV weights `w_slot` assign `1.0` to known MVs and `0.5 + 0.5`
    to dual-orientation MVs so node counts, attention normalizations, and pooled messages remain
    strictly in physical MV units and exact MV sign-mirroring reduces to swapping `j <-> nmv + j`.
    """
    dual_b = dual_mv.to(device=mv_mask.device, dtype=torch.bool) & (mv_mask > 0.5)
    dual_f = dual_b.to(mv_mask.dtype)
    mm_neg = mv_mask * dual_f
    mv_neg = flip_mv_feat_m2(mv_feat) * mm_neg[..., None]
    pair_neg_base = (-pairing) if pair_is_signed else pairing
    pair_neg = pair_neg_base * mm_neg[..., None, :]

    mv_slot = torch.cat((mv_feat, mv_neg), dim=-2)
    pair_slot = torch.cat((pairing, pair_neg), dim=-1)
    mm_slot = torch.cat((mv_mask, mm_neg), dim=-1)
    w_pos = torch.where(dual_b, 0.5 * mv_mask, mv_mask)
    w_neg = torch.where(dual_b, 0.5 * mv_mask, torch.zeros_like(mv_mask))
    w_slot = torch.cat((w_pos, w_neg), dim=-1)
    return mv_slot, pair_slot, mm_slot, w_slot


def _swap_mv_slots(x: torch.Tensor, canonical_sign: torch.Tensor, axis: int) -> torch.Tensor:
    """Move between current canonical slots `[+can, -can]` and time-invariant physical slots `[+phys, -phys]` (#282).

    Known negative (`canonical_sign < 0`) swaps slot `j <-> nmv + j`, known positive keeps `(j, nmv + j)`,
    and unknown (`canonical_sign == +1`) keeps both dual slots in physical orientation. Self-inverse.
    """
    ax = axis % x.ndim
    m = int(canonical_sign.shape[-1])
    if int(x.shape[ax]) != 2 * m:
        raise ValueError(f"expected two slots per actuator ({2 * m}), got {x.shape[ax]} on axis {ax}")
    a, b = x.split(m, dim=ax)
    lead = canonical_sign.shape[:-1]
    extra_mid = ax - len(lead)
    if extra_mid < 0:
        raise ValueError(f"canonical_sign shape {tuple(canonical_sign.shape)} incompatible with axis {ax}")
    shape = (*lead, *(1,) * extra_mid, m, *(1,) * (x.ndim - 1 - ax))
    inv = (canonical_sign < 0).to(device=x.device).reshape(shape)
    return torch.cat((torch.where(inv, b, a), torch.where(inv, a, b)), dim=ax)


def _physical_slots(
    sign: torch.Tensor,
    mv: torch.Tensor,
    pairs: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _swap_mv_slots(mv, sign, -2),
        _swap_mv_slots(pairs, sign, -1),
        _swap_mv_slots(mask, sign, -1),
        _swap_mv_slots(weights, sign, -1),
    )


def _planner_slots(
    sign: torch.Tensor,
    x: torch.Tensor,
    ncv: int,
    pairs: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s = sign[:, None] if (sign.ndim == 2 and x.ndim == 4) else sign
    return (
        torch.cat((x[..., :ncv, :], _swap_mv_slots(x[..., ncv:, :], s, -2)), dim=-2),
        _swap_mv_slots(pairs, s, -2),
        _swap_mv_slots(mask, sign, -1),
        _swap_mv_slots(weights, sign, -1),
    )


def collapse_dual_mv_tensor(
    x_slot: torch.Tensor,
    dual_mv: torch.Tensor,
    mm_phys: torch.Tensor,
    *,
    mv_dim: int,
    antisymmetric: bool = False,
) -> torch.Tensor:
    """Collapse a `2 * nmv` dual-orientation tensor back to `nmv` physical MVs (even average or odd half-diff)."""
    nmv_p = int(dual_mv.shape[-1])
    x_pos, x_neg = x_slot.narrow(mv_dim, 0, nmv_p), x_slot.narrow(mv_dim, nmv_p, nmv_p)
    comb = (0.5 * (x_pos - x_neg)) if antisymmetric else (0.5 * (x_pos + x_neg))
    d_view = dual_mv.to(device=x_slot.device, dtype=torch.bool)
    m_view = mm_phys.to(device=x_slot.device, dtype=x_slot.dtype)
    # Broadcast dual_mv / mm_phys (..., nmv_p) onto x_pos shape
    if mv_dim < 0:
        mv_dim_pos = x_pos.ndim + mv_dim
    else:
        mv_dim_pos = mv_dim
    while d_view.ndim < x_pos.ndim:
        if d_view.ndim == mv_dim_pos:
            d_view = d_view.unsqueeze(-2)
            m_view = m_view.unsqueeze(-2)
        else:
            d_view = d_view.unsqueeze(-1)
            m_view = m_view.unsqueeze(-1)
    if d_view.shape != x_pos.shape:
        # Align MV axis explicitly when CV axis precedes MV axis (e.g. z_pair: (..., ncv, nmv, d_pair))
        lead_shape = dual_mv.shape[:-1]
        d_shape = list(lead_shape) + [1] * (x_pos.ndim - len(lead_shape))
        d_shape[mv_dim_pos] = nmv_p
        d_view = dual_mv.to(device=x_slot.device, dtype=torch.bool).reshape(*d_shape)
        m_view = mm_phys.to(device=x_slot.device, dtype=x_slot.dtype).reshape(*d_shape)
    return torch.where(d_view, comb, x_pos) * m_view


# ==============================================================================
# 2. Pure-Neural 2-Stage Cascaded Multi-Timescale State/Velocity/Accel Memory
# ==============================================================================
@dataclass
class CascadedEMACache:
    e1: torch.Tensor  # (B, N, d_ms)
    e2: torch.Tensor  # (B, N, d_ms)


class CascadedMultiScaleMemoryM2(nn.Module):
    """Pure-neural 2-stage cascaded learned exponential memory bank (exact O(1) step, zero formulas).

    Computes learned 1st-stage EMA `e1` and 2nd-stage cascaded EMA `e2`, projecting
    `[e1, e1 - e2, u - 2*e1 + e2]` so every CV/MV receives smooth noise-resistant level,
    velocity, and curvature features across 4 learned timescales (3..384 steps).
    """

    def __init__(self, d: int, d_ms: Optional[int] = None) -> None:
        super().__init__()
        self.d = int(d)
        self.d_ms = int(d_ms) if d_ms is not None else max(32, (d // 2) // 4 * 4)
        self.norm = RMSNorm(d)
        self.in_proj = nn.Linear(d, self.d_ms, bias=False)
        self.out_proj = nn.Linear(3 * self.d_ms, d, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(3.0))

        self.decay_logits1 = nn.Parameter(self._init_band_logits((3.0, 12.0, 48.0, 192.0)))
        self.decay_logits2 = nn.Parameter(self._init_band_logits((6.0, 24.0, 96.0, 384.0)))

    def _init_band_logits(self, taus: tuple[float, ...]) -> torch.Tensor:
        init_logits = torch.empty(self.d_ms, dtype=torch.float32)
        chunk = max(1, self.d_ms // len(taus))
        for i, tau in enumerate(taus):
            g = math.exp(-1.0 / tau)
            lo = i * chunk
            hi = self.d_ms if i == len(taus) - 1 else min(self.d_ms, (i + 1) * chunk)
            init_logits[lo:hi] = math.log(g / max(1e-6, 1.0 - g))
        return init_logits

    @staticmethod
    def _scan_chunk(
        u: torch.Tensor,
        gam: torch.Tensor,
        state0: Optional[torch.Tensor],
        ema_block: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, N, C = u.shape
        dev = u.device
        BN = B * N
        one_m_g = 1.0 - gam
        e_c = (
            state0.to(device=dev, dtype=torch.float32).reshape(BN, C).transpose(0, 1).contiguous()
            if state0 is not None
            else torch.zeros(C, BN, device=dev, dtype=torch.float32)
        )
        chunks: list[torch.Tensor] = []
        cached_Lc = -1
        cached_Mt: Optional[torch.Tensor] = None
        cached_P: Optional[torch.Tensor] = None
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                s1 = min(s0 + ema_block, T)
                Lc = s1 - s0
                u_mat = u[:, s0:s1].permute(3, 0, 2, 1).reshape(C, BN, Lc)
                if Lc != cached_Lc:
                    ar = torch.arange(Lc, device=dev, dtype=torch.long)
                    diff = ar[:, None] - ar[None, :]
                    causal = diff >= 0
                    d_cl = diff.clamp_min(0).float()
                    M = (gam[:, None, None] ** d_cl[None, :, :]) * one_m_g[:, None, None]
                    M = M.masked_fill(~causal[None, :, :], 0.0)
                    cached_Mt = M.transpose(1, 2).contiguous()
                    cached_P = (gam[:, None] ** (ar.float() + 1.0)[None, :]).unsqueeze(1)
                    cached_Lc = Lc
                assert cached_Mt is not None and cached_P is not None
                e_mat = torch.bmm(u_mat, cached_Mt) + e_c.unsqueeze(-1) * cached_P
                e_c = e_mat[:, :, -1]
                chunks.append(e_mat.reshape(C, B, N, Lc).permute(1, 3, 2, 0))
        return torch.cat(chunks, dim=1), e_c.transpose(0, 1).reshape(B, N, C).detach()

    def forward_seq(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        *,
        state0: Optional[CascadedEMACache] = None,
        ema_block: int = 128,
        need_output: bool = True,
    ) -> tuple[Optional[torch.Tensor], CascadedEMACache]:
        u = self.in_proj(self.norm(x)).float() * on.float()[..., None]
        g1 = torch.sigmoid(self.decay_logits1.float()).clamp(0.45, 0.9985)
        g2 = torch.sigmoid(self.decay_logits2.float()).clamp(0.45, 0.9990)
        e1_seq, e1_end = self._scan_chunk(u, g1, state0.e1 if state0 is not None else None, ema_block)
        e2_seq, e2_end = self._scan_chunk(e1_seq, g2, state0.e2 if state0 is not None else None, ema_block)
        end = CascadedEMACache(e1=e1_end, e2=e2_end)
        if not need_output:
            return None, end
        feat = torch.cat((e1_seq, e1_seq - e2_seq, u - 2.0 * e1_seq + e2_seq), dim=-1)
        return self.out_proj(feat.to(x.dtype)) * on[..., None], end

    def forward_step(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        state0: Optional[CascadedEMACache],
    ) -> tuple[torch.Tensor, CascadedEMACache]:
        B, _, N, _ = x.shape
        dev, dt = x.device, x.dtype
        u = self.in_proj(self.norm(x[:, 0])).float() * on[:, 0].float()[..., None]
        if state0 is None:
            e1_p = torch.zeros(B, N, self.d_ms, device=dev, dtype=torch.float32)
            e2_p = torch.zeros(B, N, self.d_ms, device=dev, dtype=torch.float32)
        else:
            e1_p = state0.e1.to(device=dev, dtype=torch.float32)
            e2_p = state0.e2.to(device=dev, dtype=torch.float32)
        g1 = torch.sigmoid(self.decay_logits1.float()).clamp(0.45, 0.9985)
        g2 = torch.sigmoid(self.decay_logits2.float()).clamp(0.45, 0.9990)
        e1_n = g1 * e1_p + (1.0 - g1) * u
        e2_n = g2 * e2_p + (1.0 - g2) * e1_n
        feat = torch.cat((e1_n, e1_n - e2_n, u - 2.0 * e1_n + e2_n), dim=-1)
        delta = self.out_proj(feat.to(dt)).unsqueeze(1) * on[..., None]
        return delta, CascadedEMACache(e1=e1_n, e2=e2_n)


# ==============================================================================
# 3. Gapless 15-Bin Causal Pair Memory (Layer 0 + Mid-Network Residual)
# ==============================================================================
@dataclass
class GaplessPairCache:
    ema: torch.Tensor      # (B, ncv, nmv, c_ema) float32
    km_ring: torch.Tensor  # (B, nmv, max_lag + 1, k_p)
    prev_cv: torch.Tensor  # (B, ncv, d)
    prev_mv: torch.Tensor  # (B, nmv, d)
    ptr: int
    filled: int


class GaplessLagPairMemoryM2(nn.Module):
    """Pure-neural gapless 15-bin causal cross-correlation + dual-timescale EMA edge memory.

    Covers EVERY integer lag `1..max_lag` (1..128) with zero blind gaps using exact contiguous
    lag-bin aggregation (`forward_seq == forward_step < 1e-4`), pairing both current tokens and
    causal 1-step innovations `(h, h[t] - h[t-1])`.
    """

    def __init__(
        self,
        d: int = 384,
        d_pair: int = 48,
        lag_bins: Optional[tuple[tuple[int, int], ...]] = None,
        max_lag: int = 128,
        k_per_bin: int = 4,
        *,
        residual_mode: bool = False,
        fast_gamma: float = 0.88,
        slow_gamma: float = 0.985,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.lag_bins = resolve_lag_bins(lag_bins, max_lag=max_lag)
        self.n_bins = len(self.lag_bins)
        self.max_lag = max(hi for _, hi in self.lag_bins)
        self.k_p = int(k_per_bin)
        self.d_raw = self.n_bins * self.k_p
        self.c_ema = 2 * self.d_raw
        self.residual_mode = bool(residual_mode)

        self.qn = RMSNorm(self.d)
        self.qdn = RMSNorm(self.d)
        self.kn = RMSNorm(self.d)
        self.kdn = RMSNorm(self.d)
        # Q projects to (n_bins * k_p) so each lag bin has dedicated query channels;
        # K projects to k_p shared across lag bins so the ring buffer is 15x smaller & gapless!
        self.q_cur = nn.Linear(self.d, self.d_raw, bias=False)
        self.q_dif = nn.Linear(self.d, self.d_raw, bias=False)
        self.k_cur = nn.Linear(self.d, self.k_p, bias=False)
        self.k_dif = nn.Linear(self.d, self.k_p, bias=False)
        self.cv_gate = nn.Linear(self.d, 1)
        nn.init.zeros_(self.cv_gate.weight)
        nn.init.constant_(self.cv_gate.bias, 0.5)

        init_logits = torch.empty(self.c_ema, dtype=torch.float32)
        init_logits[: self.d_raw] = math.log(fast_gamma / (1.0 - fast_gamma))
        init_logits[self.d_raw :] = math.log(slow_gamma / (1.0 - slow_gamma))
        self.decay_logits = nn.Parameter(init_logits)

        in_dim = (self.c_ema + self.d_pair) if self.residual_mode else (self.c_ema + 1)
        self.out_proj = nn.Sequential(
            nn.Linear(in_dim, self.d_pair),
            RMSNorm(self.d_pair),
            nn.SiLU(),
            nn.Linear(self.d_pair, self.d_pair),
        )
        if self.residual_mode:
            nn.init.zeros_(self.out_proj[-1].weight)
            nn.init.zeros_(self.out_proj[-1].bias)
        else:
            nn.init.normal_(self.out_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.out_proj[-1].bias)

            self.cv_sum = nn.Linear(self.d, self.d_pair, bias=False)
            self.mv_sum = nn.Linear(self.d, self.d_pair, bias=False)
            self.att_heads = 4 if (self.d_pair % 4 == 0) else 1
            self.att_c2m_e = nn.Linear(self.d_pair, self.att_heads, bias=False)
            self.att_c2m_cv = nn.Linear(self.d, self.att_heads, bias=False)
            self.att_m2c_e = nn.Linear(self.d_pair, self.att_heads, bias=False)
            self.att_m2c_mv = nn.Linear(self.d, self.att_heads, bias=False)
            nn.init.zeros_(self.att_c2m_e.weight)
            nn.init.zeros_(self.att_c2m_cv.weight)
            nn.init.zeros_(self.att_m2c_e.weight)
            nn.init.zeros_(self.att_m2c_mv.weight)
            self.msg_mv_out = nn.Linear(2 * self.d_pair, self.d, bias=False)
            self.msg_cv_out = nn.Linear(self.d_pair, self.d, bias=False)
            nn.init.normal_(self.msg_mv_out.weight, std=0.02)
            nn.init.normal_(self.msg_cv_out.weight, std=0.02)

        lo_t = torch.tensor([a for a, _ in self.lag_bins], dtype=torch.long)
        hi_t = torch.tensor([b for _, b in self.lag_bins], dtype=torch.long)
        scale_t = torch.tensor([1.0 / float(b - a + 1) for a, b in self.lag_bins], dtype=torch.float32)
        self.register_buffer("_lo_t", lo_t, persistent=False)
        self.register_buffer("_hi_t", hi_t, persistent=False)
        self.register_buffer("_scale_t", scale_t, persistent=False)
        self.register_buffer("_ar_lags", torch.arange(1, self.max_lag + 1, dtype=torch.long), persistent=False)
        self.register_buffer("_bin_mat", _build_bin_matrix(self.lag_bins, self.max_lag, mode="mean"), persistent=False)

    def _gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.45, 0.998)

    def _extract_km_prefix(self, cache: GaplessPairCache) -> torch.Tensor:
        W_p = self.max_lag + 1
        offsets = torch.arange(self.max_lag, 0, -1, device=cache.km_ring.device, dtype=torch.long)
        slots = (cache.ptr - offsets) % W_p
        pref = cache.km_ring.index_select(2, slots).permute(0, 2, 1, 3)  # (B, max_lag, nmv, k_p)
        valid = (offsets <= cache.filled).to(pref.dtype)[None, :, None, None]
        return pref * valid

    def _node_messages(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        *,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.att_heads
        dh_p = self.d_pair // H
        cv_s = self.cv_sum(h_cv) * cm[..., None]
        mv_s = self.mv_sum(h_mv) * mm[..., None]

        e_c2m = self.att_c2m_e(z_pair) + self.att_c2m_cv(h_cv).unsqueeze(-2)
        w_c2m = torch.softmax(e_c2m.float().masked_fill(~(cm > 0.5)[..., :, None, None], -1e4), dim=-3).to(z_pair.dtype) * cm[..., :, None, None]
        zp_w_c2m = (z_pair.reshape(*z_pair.shape[:-1], H, dh_p) * w_c2m.unsqueeze(-1)).reshape_as(z_pair)
        m_cv_to_mv = torch.einsum("...ijd,...id->...jd", zp_w_c2m, cv_s)
        z_mv_mean = zp_w_c2m.sum(dim=-3)
        d_mv = self.msg_mv_out(torch.cat((m_cv_to_mv, z_mv_mean), dim=-1)) * mm[..., None]

        e_m2c = (self.att_m2c_e(z_pair) + self.att_m2c_mv(h_mv).unsqueeze(-3)).float()
        if mv_weight is not None:
            e_m2c = e_m2c + torch.log(mv_weight.float().clamp_min(1e-6))[..., None, :, None]
        w_m2c = torch.softmax(e_m2c.masked_fill(~(mm > 0.5)[..., None, :, None], -1e4), dim=-2).to(z_pair.dtype) * mm[..., None, :, None]
        zp_w_m2c = (z_pair.reshape(*z_pair.shape[:-1], H, dh_p) * w_m2c.unsqueeze(-1)).reshape_as(z_pair)
        m_mv_to_cv = torch.einsum("...ijd,...jd->...id", zp_w_m2c, mv_s)
        d_cv = self.msg_cv_out(m_mv_to_cv) * cm[..., None]
        return d_cv, d_mv

    def forward_seq(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        extra: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        *,
        pair_state0: Optional[GaplessPairCache] = None,
        ema_block: int = 128,
        need_output: bool = True,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], GaplessPairCache]:
        B, T, ncv, _ = h_cv.shape
        nmv = h_mv.shape[2]
        dev, dt = h_cv.device, h_cv.dtype

        if pair_state0 is not None and pair_state0.filled > 0:
            cv_prev = torch.cat((pair_state0.prev_cv[:, None].to(device=dev, dtype=dt), h_cv[:, :-1]), dim=1)
            mv_prev = torch.cat((pair_state0.prev_mv[:, None].to(device=dev, dtype=dt), h_mv[:, :-1]), dim=1)
        else:
            cv_prev = torch.cat((h_cv[:, :1], h_cv[:, :-1]), dim=1)
            mv_prev = torch.cat((h_mv[:, :1], h_mv[:, :-1]), dim=1)
        dh_cv = (h_cv - cv_prev) * cm[..., None]
        dh_mv = (h_mv - mv_prev) * mm[..., None]

        qn_c, dn_c = self.qn(h_cv), self.qdn(dh_cv)
        q = torch.tanh(self.q_cur(qn_c) + self.q_dif(dn_c)).reshape(B, T, ncv, self.n_bins, self.k_p)
        g_cv = torch.sigmoid(self.cv_gate(dn_c if self.residual_mode else qn_c)).reshape(B, T, ncv, 1, 1)
        q_g = (q * g_cv) * cm[..., None, None]

        k = torch.tanh(self.k_cur(self.kn(h_mv)) + self.k_dif(self.kdn(dh_mv))) * mm[..., None]  # (B, T, nmv, k_p)

        if pair_state0 is not None:
            km_pref = self._extract_km_prefix(pair_state0).to(device=dev, dtype=k.dtype)
            e_carry = pair_state0.ema.to(device=dev, dtype=torch.float32)
            prev_filled = pair_state0.filled
        else:
            km_pref = k.new_zeros(B, self.max_lag, nmv, self.k_p)
            e_carry = torch.zeros(B, ncv, nmv, self.c_ema, device=dev, dtype=torch.float32)
            prev_filled = 0

        k_pad = torch.cat((km_pref, k), dim=1)  # (B, max_lag + T, nmv, k_p)
        k_bins = _aggregate_bins_seq(k_pad, T, self.max_lag, self._lo_t, self._hi_t, self._scale_t)  # (B, T, nmv, n_bins, k_p)

        psi = (q_g.float().unsqueeze(3) * k_bins.unsqueeze(2)).reshape(B, T, ncv, nmv, self.d_raw)
        pair_m = (cm[..., :, None] * mm[..., None, :]).float()
        psi = psi * pair_m[..., None]

        gam = self._gammas()
        one_m_g = 1.0 - gam
        D_raw = self.d_raw
        C = self.c_ema
        N_p = B * ncv * nmv

        e_chunks: list[torch.Tensor] = []
        e_c_all = e_carry.reshape(N_p, C).transpose(0, 1).contiguous()
        e_cf = e_c_all[:D_raw]
        e_cs = e_c_all[D_raw:]
        gam_f, gam_s = gam[:D_raw], gam[D_raw:]
        omg_f, omg_s = one_m_g[:D_raw], one_m_g[D_raw:]
        cached_Lc = -1
        Mt_f = Mt_s = Pf = Ps = None
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                s1 = min(s0 + ema_block, T)
                Lc = s1 - s0
                u_mat = psi[:, s0:s1].permute(4, 0, 2, 3, 1).reshape(D_raw, N_p, Lc)
                if Lc != cached_Lc:
                    ar = torch.arange(Lc, device=dev, dtype=torch.long)
                    diff = ar[:, None] - ar[None, :]
                    causal = diff >= 0
                    d_cl = diff.clamp_min(0).float()
                    Mf = ((gam_f[:, None, None] ** d_cl[None, :, :]) * omg_f[:, None, None]).masked_fill(~causal[None, :, :], 0.0)
                    Ms = ((gam_s[:, None, None] ** d_cl[None, :, :]) * omg_s[:, None, None]).masked_fill(~causal[None, :, :], 0.0)
                    Mt_f = Mf.transpose(1, 2).contiguous()
                    Mt_s = Ms.transpose(1, 2).contiguous()
                    Pf = (gam_f[:, None] ** (ar.float() + 1.0)[None, :]).unsqueeze(1)
                    Ps = (gam_s[:, None] ** (ar.float() + 1.0)[None, :]).unsqueeze(1)
                    cached_Lc = Lc
                assert Mt_f is not None and Mt_s is not None and Pf is not None and Ps is not None
                ef_mat = torch.bmm(u_mat, Mt_f) + e_cf.unsqueeze(-1) * Pf
                es_mat = torch.bmm(u_mat, Mt_s) + e_cs.unsqueeze(-1) * Ps
                e_cf = ef_mat[:, :, -1]
                e_cs = es_mat[:, :, -1]
                if need_output:
                    e_cat = torch.cat((ef_mat, es_mat), dim=0)
                    e_chunks.append(e_cat.reshape(C, B, ncv, nmv, Lc).permute(1, 4, 2, 3, 0))

        e_c = torch.cat((e_cf, e_cs), dim=0)
        e_final = e_c.transpose(0, 1).reshape(B, ncv, nmv, C)
        W_p = self.max_lag + 1
        tail = k_pad[:, -self.max_lag :].permute(0, 2, 1, 3).contiguous()
        ring = tail.new_zeros(B, nmv, W_p, self.k_p)
        ring[:, :, : self.max_lag] = tail
        end_cache = GaplessPairCache(
            ema=e_final.detach(),
            km_ring=ring.detach(),
            prev_cv=h_cv[:, -1].detach(),
            prev_mv=h_mv[:, -1].detach(),
            ptr=self.max_lag % W_p,
            filled=min(prev_filled + T, self.max_lag),
        )
        if not need_output:
            return None, None, None, end_cache

        e_seq = torch.cat(e_chunks, dim=1)
        pm = (cm[..., :, None] * mm[..., None, :])[..., None].to(dt)
        if self.residual_mode:
            z_pair = (extra + self.out_proj(torch.cat((e_seq.to(dt), extra), dim=-1))) * pm
            return z_pair, None, None, end_cache

        z_in = torch.cat((e_seq.to(dt), extra.to(dt).unsqueeze(-1)), dim=-1)
        z_pair = self.out_proj(z_in) * pm
        d_cv, d_mv = self._node_messages(h_cv, h_mv, z_pair, cm, mm, mv_weight=mv_weight)
        return z_pair, d_cv, d_mv, end_cache

    def forward_step(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        extra: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        cache: Optional[GaplessPairCache],
        *,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], GaplessPairCache]:
        B, _, ncv, _ = h_cv.shape
        nmv = h_mv.shape[2]
        dev, dt = h_cv.device, h_cv.dtype
        W_p = self.max_lag + 1

        if cache is None:
            cache = GaplessPairCache(
                ema=torch.zeros(B, ncv, nmv, self.c_ema, device=dev, dtype=torch.float32),
                km_ring=h_mv.new_zeros(B, nmv, W_p, self.k_p),
                prev_cv=h_cv.new_zeros(B, ncv, self.d),
                prev_mv=h_mv.new_zeros(B, nmv, self.d),
                ptr=0,
                filled=0,
            )

        if cache.filled > 0:
            dh_cv = (h_cv[:, 0] - cache.prev_cv.to(device=dev, dtype=dt)) * cm[:, 0, :, None]
            dh_mv = (h_mv[:, 0] - cache.prev_mv.to(device=dev, dtype=dt)) * mm[:, 0, :, None]
        else:
            dh_cv = torch.zeros_like(h_cv[:, 0])
            dh_mv = torch.zeros_like(h_mv[:, 0])

        qn_c, dn_c = self.qn(h_cv[:, 0]), self.qdn(dh_cv)
        q = torch.tanh(self.q_cur(qn_c) + self.q_dif(dn_c)).reshape(B, ncv, self.n_bins, self.k_p)
        g_cv = torch.sigmoid(self.cv_gate(dn_c if self.residual_mode else qn_c)).reshape(B, ncv, 1, 1)
        q_g = (q * g_cv) * cm[:, 0, :, None, None]

        k_cur = torch.tanh(self.k_cur(self.kn(h_mv[:, 0])) + self.k_dif(self.kdn(dh_mv))) * mm[:, 0, :, None]

        k_bins = _aggregate_bins_step(cache.km_ring, cache.ptr, cache.filled, self.max_lag, self._ar_lags, self._bin_mat)

        cache.km_ring[:, :, cache.ptr] = k_cur
        cache.prev_cv = h_cv[:, 0].detach()
        cache.prev_mv = h_mv[:, 0].detach()
        cache.ptr = (cache.ptr + 1) % W_p
        cache.filled = min(cache.filled + 1, self.max_lag)

        psi = (q_g.float().unsqueeze(2) * k_bins.unsqueeze(1)).reshape(B, ncv, nmv, self.d_raw)
        pair_m = (cm[:, 0, :, None] * mm[:, 0, None, :]).float()
        psi = psi * pair_m[..., None]

        gam = self._gammas()
        cache.ema = gam * cache.ema + (1.0 - gam) * torch.cat((psi, psi), dim=-1)

        pm = (cm[:, 0, :, None] * mm[:, 0, None, :])[..., None].to(dt)
        if self.residual_mode:
            upd = self.out_proj(torch.cat((cache.ema.to(dt), extra[:, 0]), dim=-1))
            return ((extra[:, 0] + upd) * pm).unsqueeze(1), None, None, cache

        z_in = torch.cat((cache.ema.to(dt), extra[:, 0].to(dt).unsqueeze(-1)), dim=-1)
        z_pair = (self.out_proj(z_in) * pm).unsqueeze(1)
        d_cv, d_mv = self._node_messages(h_cv, h_mv, z_pair, cm, mm, mv_weight=mv_weight)
        return z_pair, d_cv, d_mv, cache


# ==============================================================================
# 4. Pure-Neural In-Flight Pipeline Convolution (`NeuralPipelineMemoryM2`)
# ==============================================================================
@dataclass
class PipeRingCache:
    mv_ring: torch.Tensor  # (B, nmv, max_lag + 1, k_pipe)
    ptr: int
    filled: int


class NeuralPipelineMemoryM2(nn.Module):
    """Pure-neural edge-conditioned multi-lag MV-history convolution into CV hidden states.

    Gives every CV `i` a direct learned prediction of all in-flight MV moves `[t-128..t-1]`
    conditioned on the live identified edge state `z_pair[i, j]` — enabling dead-time anti-windup,
    RHP inverse-response cancellation, and integrating ramp arrest with ZERO hardcoded formulas.
    Because `mv_ring` is driven by Layer-0 MV move embeddings, `warmup_prefix_state` populates the
    exact 128-step pipe history in O(T) with zero Transformer FLOPs (`forward_seq == forward_step < 1e-4`).
    """

    def __init__(
        self,
        d: int = 384,
        d_pair: int = 48,
        lag_bins: Optional[tuple[tuple[int, int], ...]] = None,
        max_lag: int = 128,
        k_pipe: int = 8,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.lag_bins = resolve_lag_bins(lag_bins, max_lag=max_lag)
        self.n_bins = len(self.lag_bins)
        self.max_lag = max(hi for _, hi in self.lag_bins)
        self.k_pipe = int(k_pipe)
        self.d_pipe = self.n_bins * self.k_pipe

        self.mv_norm = RMSNorm(self.d)
        self.mv_proj = nn.Linear(self.d, self.k_pipe, bias=False)

        self.z_norm = RMSNorm(self.d_pair)
        self.edge_kern = nn.Linear(self.d_pair, self.d_pipe, bias=False)
        nn.init.normal_(self.edge_kern.weight, std=0.05)

        self.out_proj = nn.Sequential(
            nn.Linear(self.d_pipe, self.d),
            RMSNorm(self.d),
            nn.SiLU(),
            nn.Linear(self.d, self.d),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

        lo_t = torch.tensor([a for a, _ in self.lag_bins], dtype=torch.long)
        hi_t = torch.tensor([b for _, b in self.lag_bins], dtype=torch.long)
        scale_t = torch.tensor([1.0 / math.sqrt(float(b - a + 1)) for a, b in self.lag_bins], dtype=torch.float32)
        self.register_buffer("_lo_t", lo_t, persistent=False)
        self.register_buffer("_hi_t", hi_t, persistent=False)
        self.register_buffer("_scale_t", scale_t, persistent=False)
        self.register_buffer("_ar_lags", torch.arange(1, self.max_lag + 1, dtype=torch.long), persistent=False)
        self.register_buffer("_bin_mat", _build_bin_matrix(self.lag_bins, self.max_lag, mode="sqrt_sum"), persistent=False)

    def _extract_prefix(self, cache: PipeRingCache) -> torch.Tensor:
        W_p = self.max_lag + 1
        offsets = torch.arange(self.max_lag, 0, -1, device=cache.mv_ring.device, dtype=torch.long)
        slots = (cache.ptr - offsets) % W_p
        pref = cache.mv_ring.index_select(2, slots).permute(0, 2, 1, 3)  # (B, max_lag, nmv, k_pipe)
        valid = (offsets <= cache.filled).to(pref.dtype)[None, :, None, None]
        return pref * valid

    def encode_bins_seq(
        self,
        x_mv_raw: torch.Tensor,
        mm: torch.Tensor,
        *,
        pipe_state0: Optional[PipeRingCache] = None,
        need_bins: bool = True,
    ) -> tuple[Optional[torch.Tensor], PipeRingCache]:
        B, T, nmv, _ = x_mv_raw.shape
        m = torch.tanh(self.mv_proj(self.mv_norm(x_mv_raw))) * mm[..., None]  # (B, T, nmv, k_pipe)
        if pipe_state0 is not None:
            pref = self._extract_prefix(pipe_state0).to(device=m.device, dtype=m.dtype)
            prev_filled = pipe_state0.filled
        else:
            pref = m.new_zeros(B, self.max_lag, nmv, self.k_pipe)
            prev_filled = 0
        m_pad = torch.cat((pref, m), dim=1)
        W_p = self.max_lag + 1
        tail = m_pad[:, -self.max_lag :].permute(0, 2, 1, 3).contiguous()
        ring = tail.new_zeros(B, nmv, W_p, self.k_pipe)
        ring[:, :, : self.max_lag] = tail
        end_cache = PipeRingCache(
            mv_ring=ring.detach(),
            ptr=self.max_lag % W_p,
            filled=min(prev_filled + T, self.max_lag),
        )
        if not need_bins:
            return None, end_cache
        m_bins = _aggregate_bins_seq(m_pad, T, self.max_lag, self._lo_t, self._hi_t, self._scale_t)  # (B, T, nmv, n_bins, k_pipe)
        return m_bins.reshape(B, T, nmv, self.d_pipe), end_cache

    def encode_bins_step(
        self,
        x_mv_raw: torch.Tensor,
        mm: torch.Tensor,
        cache: Optional[PipeRingCache],
    ) -> tuple[torch.Tensor, PipeRingCache]:
        B, _, nmv, _ = x_mv_raw.shape
        W_p = self.max_lag + 1
        if cache is None:
            cache = PipeRingCache(
                mv_ring=x_mv_raw.new_zeros(B, nmv, W_p, self.k_pipe),
                ptr=0,
                filled=0,
            )
        m_cur = torch.tanh(self.mv_proj(self.mv_norm(x_mv_raw[:, 0]))) * mm[:, 0, :, None]
        m_bins = _aggregate_bins_step(cache.mv_ring, cache.ptr, cache.filled, self.max_lag, self._ar_lags, self._bin_mat)
        cache.mv_ring[:, :, cache.ptr] = m_cur
        cache.ptr = (cache.ptr + 1) % W_p
        cache.filled = min(cache.filled + 1, self.max_lag)
        return m_bins.reshape(B, 1, nmv, self.d_pipe), cache

    def inject_cv(
        self,
        z_pair: torch.Tensor,
        m_bins_flat: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        *,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Edge-conditioned temporal convolution `(z_pair, m_bins_flat)` -> `delta_h_cv (B, T, ncv, d)`."""
        dt = z_pair.dtype
        pm = (cm[..., :, None] * mm[..., None, :]).to(dt)[..., None]
        w_kern = self.edge_kern(self.z_norm(z_pair)).to(dt) * pm  # (B, T, ncv, nmv, d_pipe)
        m_in = m_bins_flat.to(dt) if mv_weight is None else (m_bins_flat.to(dt) * mv_weight.to(dt)[..., None])
        pipe_raw = torch.einsum("btijd,btjd->btid", w_kern, m_in)
        return self.out_proj(symlog(pipe_raw.float()).to(dt)) * cm[..., None]


# ==============================================================================
# 5. Deployable Pure-Neural Iterative Latent MPC Planner (`LatentMPCPlannerM2`)
# ==============================================================================
class LatentMPCPlannerM2(nn.Module):
    """Deployable `R`-iteration pure-neural forward-impact + constraint-negotiation action refiner.

    Runs inside `AIOM2Net` at both training and deployment (<0.5ms, zero formulas, zero simulator):
      - Iteration `r`: takes proposed action `a^{(r)} = tanh(mu^{(r)})`, propagates its impact
        across `z_pair` to predict updated future CV states `h_cv^{(r+1)}`, pools edge-attentive
        constraint feedback + plant-wide max/mean CV alarm back to MVs, and refines `mu^{(r+1)}`.
    """

    def __init__(self, d: int = 384, d_pair: int = 48, n_iters: int = 3) -> None:
        super().__init__()
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.n_iters = max(1, int(n_iters))
        self.att_heads = 4 if (self.d_pair % 4 == 0) else 1

        self.mu_init = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        nn.init.normal_(self.mu_init[-1].weight, std=0.02)
        nn.init.zeros_(self.mu_init[-1].bias)

        self.mv_norm1 = nn.ModuleList([RMSNorm(d) for _ in range(self.n_iters)])
        self.cv_norm1 = nn.ModuleList([RMSNorm(d) for _ in range(self.n_iters)])
        self.cv_norm2 = nn.ModuleList([RMSNorm(d) for _ in range(self.n_iters)])
        self.mv_norm2 = nn.ModuleList([RMSNorm(d) for _ in range(self.n_iters)])

        self.act_enc = nn.ModuleList(
            [nn.Sequential(nn.Linear(d + 1, d_pair), nn.SiLU(), nn.Linear(d_pair, d_pair)) for _ in range(self.n_iters)]
        )
        self.edge_fwd = nn.ModuleList([nn.Linear(d_pair, d_pair, bias=False) for _ in range(self.n_iters)])
        self.cv_fwd = nn.ModuleList(
            [nn.Sequential(nn.Linear(d + d_pair, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d)) for _ in range(self.n_iters)]
        )
        self.cv_val = nn.ModuleList([nn.Linear(d, d_pair, bias=False) for _ in range(self.n_iters)])
        self.att_e = nn.ModuleList([nn.Linear(d_pair, self.att_heads, bias=False) for _ in range(self.n_iters)])
        self.att_c = nn.ModuleList([nn.Linear(d, self.att_heads, bias=False) for _ in range(self.n_iters)])
        self.alarm_proj = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * d, d_pair), nn.SiLU(), nn.Linear(d_pair, d_pair)) for _ in range(self.n_iters)]
        )
        self.mv_ref = nn.ModuleList(
            [nn.Sequential(nn.Linear(d + 2 * d_pair + 1, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d)) for _ in range(self.n_iters)]
        )
        self.delta_mu = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1)) for _ in range(self.n_iters)]
        )

        for r in range(self.n_iters):
            nn.init.normal_(self.cv_fwd[r][-1].weight, std=0.02)
            nn.init.zeros_(self.cv_fwd[r][-1].bias)
            nn.init.normal_(self.mv_ref[r][-1].weight, std=0.02)
            nn.init.zeros_(self.mv_ref[r][-1].bias)
            nn.init.zeros_(self.att_e[r].weight)
            nn.init.zeros_(self.att_c[r].weight)
            nn.init.zeros_(self.delta_mu[r][-1].weight)
            nn.init.zeros_(self.delta_mu[r][-1].bias)

        # Dual precision + local/plant-wide safety amplitude brake + exploration log_std
        self.mu_fine = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.mu_gate = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.plant_gate = nn.Sequential(nn.Linear(2 * d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.log_std_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        for head in (self.mu_fine, self.mu_gate, self.plant_gate):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        nn.init.zeros_(self.log_std_head[-1].weight)
        nn.init.constant_(self.log_std_head[-1].bias, -2.1)

    def _plant_pool(self, h_cv: torch.Tensor, cv_mask: torch.Tensor) -> torch.Tensor:
        cm_ok = (cv_mask > 0.5)[..., None]
        has_cv = (cv_mask.sum(dim=-1, keepdim=True) > 0.5).to(h_cv.dtype)
        cv_max = h_cv.masked_fill(~cm_ok, -1e4).amax(dim=-2) * has_cv
        cv_mean = (h_cv * cv_mask[..., None]).sum(dim=-2) / cv_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.cat((cv_max, cv_mean), dim=-1)  # (..., 2*d)

    @staticmethod
    def _reconcile_dual_mu(
        mu: torch.Tensor,
        dual_mv: Optional[torch.Tensor],
        mv_mask: torch.Tensor,
    ) -> torch.Tensor:
        if dual_mv is None:
            return mu
        nmv_p = int(dual_mv.shape[-1])
        d_b = dual_mv.to(device=mu.device, dtype=torch.bool)
        mu_p, mu_n = mu[..., :nmv_p], mu[..., nmv_p:]
        mu_anti = 0.5 * (mu_p - mu_n)
        out_p = torch.where(d_b, mu_anti, mu_p)
        out_n = torch.where(d_b, -mu_anti, torch.zeros_like(mu_n))
        return torch.cat((out_p, out_n), dim=-1) * mv_mask

    @staticmethod
    def _collapse_dual_outputs(
        mu_slot: torch.Tensor,
        log_std_slot: torch.Tensor,
        h_mv: torch.Tensor,
        mus: list[torch.Tensor],
        dual_mv: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        nmv_p = int(dual_mv.shape[-1])
        mm_phys = mv_mask[..., :nmv_p]
        d_b = dual_mv.to(device=mu_slot.device, dtype=torch.bool)
        mu_phys = torch.where(d_b, 0.5 * (mu_slot[..., :nmv_p] - mu_slot[..., nmv_p:]), mu_slot[..., :nmv_p]) * mm_phys
        ls_raw = torch.where(d_b, 0.5 * (log_std_slot[..., :nmv_p] + log_std_slot[..., nmv_p:]), log_std_slot[..., :nmv_p])
        ls_phys = ls_raw * mm_phys + (-2.1) * (1.0 - mm_phys)
        h_mv_phys = h_mv[..., :nmv_p, :] * mm_phys[..., None]
        mus_phys = [
            torch.where(d_b, 0.5 * (m_i[..., :nmv_p] - m_i[..., nmv_p:]), m_i[..., :nmv_p]) * mm_phys
            for m_i in mus
        ]
        return mu_phys, ls_phys, h_mv_phys, mus_phys

    def forward(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        mv_weight: Optional[torch.Tensor] = None,
        dual_mv: Optional[torch.Tensor] = None,
        collapse_dual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        # Shapes: h_cv (..., ncv, d), h_mv (..., M_slots, d), z_pair (..., ncv, M_slots, d_pair)
        H = self.att_heads
        dh_p = self.d_pair // H
        w_m = mv_mask if mv_weight is None else mv_weight
        pm = (cv_mask[..., :, None] * mv_mask[..., None, :])[..., None].to(z_pair.dtype)
        cm_ok = (cv_mask > 0.5)[..., :, None, None]

        mu = self.mu_init(h_mv)[..., 0] * mv_mask
        mus: list[torch.Tensor] = [mu]

        for r in range(self.n_iters):
            mu_eff = self._reconcile_dual_mu(mu, dual_mv, mv_mask)
            a_r = torch.tanh(mu_eff) * mv_mask  # (..., M_slots)
            # 1. Pure-neural forward impact: MV proposed move -> CV latent future state
            mv_n1 = self.mv_norm1[r](h_mv)
            mv_act = self.act_enc[r](torch.cat((mv_n1, a_r[..., None]), dim=-1)) * mv_mask[..., None]
            ew = torch.tanh(self.edge_fwd[r](z_pair)) * pm
            mv_act_w = mv_act.float() if mv_weight is None else (mv_act.float() * w_m.float()[..., None])
            imp_cv = symlog(torch.einsum("...ijd,...jd->...id", ew.float(), mv_act_w)).to(h_cv.dtype)
            h_cv = h_cv + self.cv_fwd[r](torch.cat((self.cv_norm1[r](h_cv), imp_cv), dim=-1)) * cv_mask[..., None]

            # 2. Edge-attentive constraint feedback + plant-wide alarm -> MV action refinement
            cv_n2 = self.cv_norm2[r](h_cv)
            cv_v = self.cv_val[r](cv_n2) * cv_mask[..., None]
            e_c2m = self.att_e[r](z_pair) + self.att_c[r](cv_n2).unsqueeze(-2)
            w_c2m = torch.softmax(e_c2m.float().masked_fill(~cm_ok, -1e4), dim=-3).to(z_pair.dtype) * cv_mask[..., :, None, None]
            zp_w = (z_pair.reshape(*z_pair.shape[:-1], H, dh_p) * w_c2m.unsqueeze(-1)).reshape_as(z_pair)
            fb_mv = torch.einsum("...ijd,...id->...jd", zp_w, cv_v)

            alarm = self.alarm_proj[r](self._plant_pool(h_cv, cv_mask)).unsqueeze(-2).expand(*h_mv.shape[:-1], self.d_pair)
            mv_in = torch.cat((self.mv_norm2[r](h_mv), fb_mv, alarm, a_r[..., None]), dim=-1)
            h_mv = h_mv + self.mv_ref[r](mv_in) * mv_mask[..., None]
            mu = (mu + self.delta_mu[r](h_mv)[..., 0]) * mv_mask
            mus.append(mu)

        p_logit = self.plant_gate(self._plant_pool(h_cv, cv_mask))  # (..., 1)
        # Floor safety brake at 0.25x (allows 4x braking on RHP/boiler while preventing zero-gradient collapse!)
        damp = 0.25 + 1.75 * torch.sigmoid(self.mu_gate(h_mv)[..., 0] + p_logit)
        mu_final = damp * (mu + 0.15 * torch.tanh(self.mu_fine(h_mv)[..., 0])) * mv_mask
        log_std = self.log_std_head(h_mv)[..., 0].clamp(LOG_STD_MIN, LOG_STD_MAX) * mv_mask + (-2.1) * (1.0 - mv_mask)
        if dual_mv is not None and collapse_dual:
            mu_final, log_std, h_mv, mus = self._collapse_dual_outputs(
                mu_final, log_std, h_mv, mus, dual_mv, mv_mask
            )
        return mu_final, log_std, h_cv, h_mv, mus

    def _forward_seq_single(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        return self.forward(h_cv, h_mv, z_pair, cv_mask, mv_mask, mv_weight=None, dual_mv=None)

    def _forward_seq_dual(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        mv_weight: torch.Tensor,
        dual_mv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        return self.forward(h_cv, h_mv, z_pair, cv_mask, mv_mask, mv_weight=mv_weight, dual_mv=dual_mv)

    def _forward_step_single(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        return self.forward(h_cv, h_mv, z_pair, cv_mask, mv_mask, mv_weight=None, dual_mv=None)

    def _forward_step_dual(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        mv_weight: torch.Tensor,
        dual_mv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        return self.forward(h_cv, h_mv, z_pair, cv_mask, mv_mask, mv_weight=mv_weight, dual_mv=dual_mv)


# ==============================================================================
# 6. Exact Recurrent State & Cloned-Tree Expansion (`PolicyStateM2`)
# ==============================================================================
@dataclass
class PolicyStateM2:
    gru_h: torch.Tensor                  # (2, B*N, d)
    ms_ema: CascadedEMACache             # (e1, e2)
    pair0: Optional[GaplessPairCache]
    pair_mid: Optional[GaplessPairCache]
    pipe: Optional[PipeRingCache]
    gram_ema: Optional[torch.Tensor]     # (B, nmv, nmv, c_gram)
    layers: list[LayerCacheV3]
    step: int
    slot_sign: Optional[torch.Tensor] = None  # (B, nmv_phys) canonical sign used while in 1x fast path (#282)
    last_on: Optional[torch.Tensor] = None    # (B, ncv + nmv_phys) active node mask from 1x fast path (#282)


def snapshot_policy_state_m2(
    state: Optional[PolicyStateM2],
    *,
    dst_device: Optional[torch.device] = None,
) -> Optional[PolicyStateM2]:
    """Deep-clone `PolicyStateM2` (optionally offloaded to CPU) for zero-replay exact fork branching."""
    if state is None:
        return None
    tgt_dev = state.gru_h.device if dst_device is None else dst_device
    cross_dev = state.gru_h.device != tgt_dev

    def _cp(t: torch.Tensor) -> torch.Tensor:
        out = t.detach().to(device=tgt_dev)
        return out if cross_dev else out.clone()

    def _cp_gp(gp: Optional[GaplessPairCache]) -> Optional[GaplessPairCache]:
        if gp is None:
            return None
        return GaplessPairCache(
            ema=_cp(gp.ema),
            km_ring=_cp(gp.km_ring),
            prev_cv=_cp(gp.prev_cv),
            prev_mv=_cp(gp.prev_mv),
            ptr=gp.ptr,
            filled=gp.filled,
        )

    layers_cp: list[LayerCacheV3] = []
    for lc in state.layers:
        layers_cp.append(
            LayerCacheV3(
                k_ring=_cp(lc.k_ring),
                v_ring=_cp(lc.v_ring),
                k_lag_ring=_cp(lc.k_lag_ring),
                v_lag_ring=_cp(lc.v_lag_ring),
                ptr=lc.ptr,
                filled=lc.filled,
                lag_ptr=lc.lag_ptr,
                w_lag_ring=_cp(lc.w_lag_ring) if lc.w_lag_ring is not None else None,
            )
        )
        if cross_dev and state.gru_h.device.type == "cuda":
            torch.cuda.current_stream(state.gru_h.device).synchronize()
    return PolicyStateM2(
        gru_h=_cp(state.gru_h),
        ms_ema=CascadedEMACache(e1=_cp(state.ms_ema.e1), e2=_cp(state.ms_ema.e2)),
        pair0=_cp_gp(state.pair0),
        pair_mid=_cp_gp(state.pair_mid),
        pipe=(
            PipeRingCache(mv_ring=_cp(state.pipe.mv_ring), ptr=state.pipe.ptr, filled=state.pipe.filled)
            if state.pipe is not None
            else None
        ),
        gram_ema=_cp(state.gram_ema) if state.gram_ema is not None else None,
        layers=layers_cp,
        step=state.step,
        slot_sign=_cp(state.slot_sign) if state.slot_sign is not None else None,
        last_on=_cp(state.last_on) if state.last_on is not None else None,
    )


def clone_expand_policy_state_m2(
    state: Optional[PolicyStateM2],
    idx_b: torch.Tensor,
    K: int,
    *,
    B_orig: int,
    N: int,
    dst_device: Optional[torch.device] = None,
) -> Optional[PolicyStateM2]:
    """Slice `idx_b` units from `PolicyStateM2` and expand each into `K` independent clones."""
    if state is None:
        return None
    src_dev = state.gru_h.device
    tgt_dev = src_dev if dst_device is None else dst_device
    cross_dev = src_dev != tgt_dev
    idx = idx_b.to(device=src_dev, dtype=torch.long)
    K_int = int(K)
    Bu = int(idx.numel())
    B_new = Bu * K_int

    def _mv(t: torch.Tensor, batch_dim: int = 0) -> torch.Tensor:
        t_dst = t.to(device=tgt_dev).contiguous()
        return t_dst.repeat_interleave(K_int, dim=batch_dim).contiguous() if K_int > 1 else t_dst.clone()

    def _clone_gp(gp: Optional[GaplessPairCache]) -> Optional[GaplessPairCache]:
        if gp is None:
            return None
        return GaplessPairCache(
            ema=_mv(gp.ema[idx]),
            km_ring=_mv(gp.km_ring[idx]),
            prev_cv=_mv(gp.prev_cv[idx]),
            prev_mv=_mv(gp.prev_mv[idx]),
            ptr=gp.ptr,
            filled=gp.filled,
        )

    N_st = int(state.ms_ema.e1.shape[1])
    nl, _, d = state.gru_h.shape
    gh = _mv(state.gru_h.reshape(nl, B_orig, N_st, d)[:, idx], batch_dim=1).reshape(nl, B_new * N_st, d).contiguous()
    ms = CascadedEMACache(e1=_mv(state.ms_ema.e1[idx]), e2=_mv(state.ms_ema.e2[idx]))
    p0 = _clone_gp(state.pair0)
    pmid = _clone_gp(state.pair_mid)
    pipe = (
        PipeRingCache(mv_ring=_mv(state.pipe.mv_ring[idx]), ptr=state.pipe.ptr, filled=state.pipe.filled)
        if state.pipe is not None
        else None
    )
    gram = _mv(state.gram_ema[idx]) if state.gram_ema is not None else None

    layers_new: list[LayerCacheV3] = []
    for lc in state.layers:
        _, H, W, dh = lc.k_ring.shape
        kr = _mv(lc.k_ring.reshape(B_orig, N_st, H, W, dh)[idx]).reshape(B_new * N_st, H, W, dh).contiguous()
        vr = _mv(lc.v_ring.reshape(B_orig, N_st, H, W, dh)[idx]).reshape(B_new * N_st, H, W, dh).contiguous()
        klr = _mv(lc.k_lag_ring[idx])
        vlr = _mv(lc.v_lag_ring[idx])
        wlr = _mv(lc.w_lag_ring[idx]) if lc.w_lag_ring is not None else None
        if cross_dev:
            if tgt_dev.type == "cuda":
                torch.cuda.current_stream(tgt_dev).synchronize()
            elif src_dev.type == "cuda":
                torch.cuda.current_stream(src_dev).synchronize()
        layers_new.append(
            LayerCacheV3(
                k_ring=kr,
                v_ring=vr,
                k_lag_ring=klr,
                v_lag_ring=vlr,
                ptr=lc.ptr,
                filled=lc.filled,
                lag_ptr=lc.lag_ptr,
                w_lag_ring=wlr,
            )
        )

    return PolicyStateM2(
        gru_h=gh,
        ms_ema=ms,
        pair0=p0,
        pair_mid=pmid,
        pipe=pipe,
        gram_ema=gram,
        layers=layers_new,
        step=state.step,
        slot_sign=_mv(state.slot_sign[idx]) if state.slot_sign is not None else None,
        last_on=_mv(state.last_on[idx]) if state.last_on is not None else None,
    )


def _pad_and_place_mv_slots(
    t: torch.Tensor,
    nmv: int,
    axis: int,
    slot_sign: Optional[torch.Tensor],
) -> torch.Tensor:
    ax = axis % t.ndim
    pad_spec = [0] * (2 * (t.ndim - 1 - ax)) + [0, nmv]
    t2 = F.pad(t, tuple(pad_spec))
    if slot_sign is not None:
        t2 = _swap_mv_slots(t2, slot_sign, ax)
    return t2


def _expand_gapless_pair_to_dual(
    gp: Optional[GaplessPairCache],
    nmv: int,
    *,
    slot_sign: Optional[torch.Tensor] = None,
) -> Optional[GaplessPairCache]:
    if gp is None or gp.ema.shape[2] == 2 * nmv:
        return gp
    return GaplessPairCache(
        ema=_pad_and_place_mv_slots(gp.ema, nmv, 2, slot_sign),
        km_ring=_pad_and_place_mv_slots(gp.km_ring, nmv, 1, slot_sign),
        prev_cv=gp.prev_cv,
        prev_mv=_pad_and_place_mv_slots(gp.prev_mv, nmv, 1, slot_sign),
        ptr=gp.ptr,
        filled=gp.filled,
    )


def _expand_layer_cache_to_dual(
    lc: Optional[LayerCacheV3],
    B: int,
    ncv: int,
    nmv: int,
    *,
    slot_sign: Optional[torch.Tensor] = None,
    on_mask: Optional[torch.Tensor] = None,
) -> Optional[LayerCacheV3]:
    if lc is None:
        return None
    N_old = ncv + nmv
    N_new = ncv + 2 * nmv
    if lc.k_lag_ring.shape[3] == N_new:
        return lc
    _, H, W, dh = lc.k_ring.shape
    kr_4 = lc.k_ring.reshape(B, N_old, H, W, dh)
    vr_4 = lc.v_ring.reshape(B, N_old, H, W, dh)
    kr = torch.cat((kr_4[:, :ncv], _pad_and_place_mv_slots(kr_4[:, ncv:], nmv, 1, slot_sign)), dim=1).reshape(B * N_new, H, W, dh).contiguous()
    vr = torch.cat((vr_4[:, :ncv], _pad_and_place_mv_slots(vr_4[:, ncv:], nmv, 1, slot_sign)), dim=1).reshape(B * N_new, H, W, dh).contiguous()
    klr = torch.cat((lc.k_lag_ring[:, :, :, :ncv], _pad_and_place_mv_slots(lc.k_lag_ring[:, :, :, ncv:], nmv, 3, slot_sign)), dim=3)
    vlr = torch.cat((lc.v_lag_ring[:, :, :, :ncv], _pad_and_place_mv_slots(lc.v_lag_ring[:, :, :, ncv:], nmv, 3, slot_sign)), dim=3)
    W_lag = int(lc.k_lag_ring.shape[2])
    if lc.w_lag_ring is not None:
        w_src = lc.w_lag_ring
    elif on_mask is not None:
        w_src = on_mask.to(device=lc.k_lag_ring.device, dtype=torch.float32)[:, None, :].expand(B, W_lag, N_old).contiguous()
    else:
        w_src = torch.ones(B, W_lag, N_old, device=lc.k_lag_ring.device, dtype=torch.float32)
    wlr = torch.cat((w_src[:, :, :ncv], _pad_and_place_mv_slots(w_src[:, :, ncv:], nmv, 2, slot_sign)), dim=2)
    return LayerCacheV3(
        k_ring=kr,
        v_ring=vr,
        k_lag_ring=klr,
        v_lag_ring=vlr,
        ptr=lc.ptr,
        filled=lc.filled,
        lag_ptr=lc.lag_ptr,
        w_lag_ring=wlr,
    )


def _expand_gru_h_to_dual(
    gru_h: torch.Tensor,
    B: int,
    ncv: int,
    nmv: int,
    *,
    slot_sign: Optional[torch.Tensor] = None,
    gru: Optional[nn.GRU] = None,
    step: int = 0,
) -> torch.Tensor:
    nl, _, d = gru_h.shape
    N_old = ncv + nmv
    N_new = ncv + 2 * nmv
    gh = gru_h.reshape(nl, B, N_old, d)
    gh_cv = gh[:, :, :ncv, :]
    gh_mv = gh[:, :, ncv:, :]
    if gru is not None and step > 0:
        with torch.no_grad(), torch.amp.autocast(device_type=gru_h.device.type, enabled=False):
            _, hz = gru(gru_h.new_zeros(1, int(step), d, dtype=torch.float32), None)
        h_inactive = hz.to(device=gru_h.device, dtype=gru_h.dtype)[:, :, None, :].expand(nl, B, nmv, d).contiguous()
    else:
        h_inactive = torch.zeros_like(gh_mv)
    if slot_sign is not None:
        inv = (slot_sign < 0).to(device=gru_h.device)[None, :, :, None]
        s_pos = torch.where(inv, h_inactive, gh_mv)
        s_neg = torch.where(inv, gh_mv, h_inactive)
        gh_mv_2 = torch.cat((s_pos, s_neg), dim=2)
    else:
        gh_mv_2 = torch.cat((gh_mv, h_inactive), dim=2)
    return torch.cat((gh_cv, gh_mv_2), dim=2).reshape(nl, B * N_new, d).contiguous()


def _expand_policy_state_m2_to_dual(
    state: PolicyStateM2,
    B: int,
    ncv: int,
    nmv: int,
    *,
    slot_sign: Optional[torch.Tensor] = None,
    gru: Optional[nn.GRU] = None,
) -> PolicyStateM2:
    N_new = ncv + 2 * nmv
    if state.ms_ema.e1.shape[1] == N_new:
        return state
    ss = state.slot_sign if slot_sign is None else slot_sign
    gh = _expand_gru_h_to_dual(state.gru_h, B, ncv, nmv, slot_sign=ss, gru=gru, step=state.step)
    ms = CascadedEMACache(
        e1=torch.cat((state.ms_ema.e1[:, :ncv], _pad_and_place_mv_slots(state.ms_ema.e1[:, ncv:], nmv, 1, ss)), dim=1),
        e2=torch.cat((state.ms_ema.e2[:, :ncv], _pad_and_place_mv_slots(state.ms_ema.e2[:, ncv:], nmv, 1, ss)), dim=1),
    )
    pipe = (
        PipeRingCache(mv_ring=_pad_and_place_mv_slots(state.pipe.mv_ring, nmv, 1, ss), ptr=state.pipe.ptr, filled=state.pipe.filled)
        if state.pipe is not None
        else None
    )
    if state.gram_ema is not None:
        gram = _pad_and_place_mv_slots(_pad_and_place_mv_slots(state.gram_ema, nmv, 1, ss), nmv, 2, ss)
    else:
        gram = None
    layers_new = [
        _expand_layer_cache_to_dual(lc, B, ncv, nmv, slot_sign=ss, on_mask=state.last_on)
        for lc in state.layers
    ]
    return PolicyStateM2(
        gru_h=gh,
        ms_ema=ms,
        pair0=_expand_gapless_pair_to_dual(state.pair0, nmv, slot_sign=ss),
        pair_mid=_expand_gapless_pair_to_dual(state.pair_mid, nmv, slot_sign=ss),
        pipe=pipe,
        gram_ema=gram,
        layers=[lc for lc in layers_new if lc is not None],
        step=state.step,
        slot_sign=None,
        last_on=None,
    )


def parse_grad_ckpt_mode(grad_ckpt: bool | int | str) -> tuple[int, bool]:
    """Parse selective gradient-checkpointing mode -> `(block_stride, ckpt_mid)`.

    - `False` / `0` / `'off'` / `'none'` / `'false'` -> `(0, False)` (no checkpointing)
    - `'light'` / `3` -> `(3, False)` (checkpoint every 3rd block, skip mid-stage ckpt)
    - `'half'` / `2` -> `(2, False)` (checkpoint every 2nd block, skip mid-stage ckpt)
    - `True` / `1` / `'full'` / `'true'` -> `(1, True)` (checkpoint every block + mid-stage)
    """
    if isinstance(grad_ckpt, bool):
        return (1, True) if grad_ckpt else (0, False)
    if isinstance(grad_ckpt, int):
        if grad_ckpt <= 0:
            return (0, False)
        if grad_ckpt == 1:
            return (1, True)
        return (int(grad_ckpt), False)
    s = str(grad_ckpt).strip().lower()
    if s in ("", "0", "off", "none", "false", "no"):
        return (0, False)
    if s in ("1", "full", "all", "true", "yes"):
        return (1, True)
    if s in ("2", "half"):
        return (2, False)
    if s in ("3", "light", "third"):
        return (3, False)
    if s.isdigit():
        k = int(s)
        return (0, False) if k <= 0 else ((1, True) if k == 1 else (k, False))
    raise ValueError(f"Unsupported grad_ckpt mode {grad_ckpt!r}; expected off|light|half|full or bool/int")


# ==============================================================================
# 7. Standalone Pure-Neural Universal APC Foundation Model (`AIOM2Net`)
# ==============================================================================
class AIOM2Net(nn.Module):
    """AIO M.2 (`OmniPlan`) standalone pure-neural Universal APC policy (zero formulas at deploy).

    Canonical named configurations (following `AIO M.<ver>.<params>.<feature>`):
      - `AIO M.2.28M.OmniPlan`: `d=384, n_layers=10, n_heads=8, d_pair=48, n_plan_iters=3` (RTX 4090 16GB)
      - `AIO M.2.52M.OmniPlan`: `d=448, n_layers=12, n_heads=8, d_pair=64, n_plan_iters=3` (RTX 5090 24GB)
    """

    def __init__(
        self,
        d: int = 384,
        n_layers: int = 10,
        n_heads: int = 8,
        d_pair: int = 48,
        n_plan_iters: int = 3,
        window: int = 256,
        lags: tuple[int, ...] = DEFAULT_LAGS_V3,
        lag_bins: Optional[tuple[tuple[int, int], ...]] = None,
        max_lag: Optional[int] = None,
        slew_coord_version: str = SLEW_COORD_NOMINAL_V2,
    ) -> None:
        super().__init__()
        scv = str(slew_coord_version).strip().lower()
        if scv not in VALID_SLEW_COORD_VERSIONS:
            raise ValueError(
                f"Unsupported slew_coord_version={slew_coord_version!r}; expected one of {VALID_SLEW_COORD_VERSIONS}"
            )
        self.d = int(d)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_pair = int(d_pair)
        self.n_plan_iters = int(n_plan_iters)
        self.window = int(window)
        self.lags = tuple(int(x) for x in lags)
        eff_max_lag = int(max_lag) if max_lag is not None else max(self.lags)
        self.lag_bins = resolve_lag_bins(lag_bins, max_lag=eff_max_lag)
        self.max_lag = max(hi for _, hi in self.lag_bins)
        self.slew_coord_version: str = scv

        self.stage1 = max(1, self.n_layers // 3)
        self.stage2 = max(self.stage1 + 1, (2 * self.n_layers) // 3) if self.n_layers >= 4 else -1

        self.cv_enc = nn.Sequential(nn.Linear(CF_M2, d), nn.SiLU(), nn.Linear(d, d))
        self.mv_enc = nn.Sequential(nn.Linear(MF_M2, d), nn.SiLU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)

        # Dual infinite-horizon pure-neural memory: 2-layer GRU + 2-stage cascaded velocity/accel EMA
        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02)
        self.ms_mem = CascadedMultiScaleMemoryM2(d)

        # Multi-stage gapless 15-bin pair memory + MV-Gram + Pairformer axial + in-flight pipeline conv
        self.pair_mem0 = GaplessLagPairMemoryM2(
            d=d, d_pair=d_pair, lag_bins=self.lag_bins, max_lag=self.max_lag, residual_mode=False, fast_gamma=0.88, slow_gamma=0.985
        )
        self.mv_gram = NeuralMVGramV3(d=d, d_gram=16, k_gram=8)
        self.pair_axial0 = AxialPairMixV3(d_pair=d_pair, d_gram=16)

        self.pair_refiner0 = PairRefinerV3(d=d, d_pair=d_pair)
        self.pair_mem_mid = GaplessLagPairMemoryM2(
            d=d, d_pair=d_pair, lag_bins=self.lag_bins, max_lag=self.max_lag, residual_mode=True, fast_gamma=0.86, slow_gamma=0.975
        )
        self.pair_axial1 = AxialPairMixV3(d_pair=d_pair, d_gram=16)
        self.pipe_mem = NeuralPipelineMemoryM2(d=d, d_pair=d_pair, lag_bins=self.lag_bins, max_lag=self.max_lag, k_pipe=8)

        self.pair_refiner1 = PairRefinerV3(d=d, d_pair=d_pair) if self.stage2 > 0 else None
        self.pair_axial2 = AxialPairMixV3(d_pair=d_pair, d_gram=16) if self.stage2 > 0 else None

        self.blocks = nn.ModuleList(
            [SpatioTemporalBlockV3(d, n_heads, d_pair=d_pair, d_gram=16, window=window, lags=self.lags) for _ in range(self.n_layers)]
        )
        self.final_norm = RMSNorm(d)
        self.planner = LatentMPCPlannerM2(d=d, d_pair=d_pair, n_iters=self.n_plan_iters)
        self._step_compiled_active: bool = False
        self._step_use_cudagraph: bool = False
        self._seq_planner_fn: Optional[Any] = None
        self._step_planner_fn: Optional[Any] = None
        self._seq_planner_single_fn: Optional[Any] = None
        self._seq_planner_dual_fn: Optional[Any] = None
        self._step_planner_single_fn: Optional[Any] = None
        self._step_planner_dual_fn: Optional[Any] = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "AIOM2Net":
        saved = (
            self._step_compiled_active,
            self._step_use_cudagraph,
            self._seq_planner_fn,
            self._step_planner_fn,
            self._seq_planner_single_fn,
            self._seq_planner_dual_fn,
            self._step_planner_single_fn,
            self._step_planner_dual_fn,
        )
        self._step_compiled_active = False
        self._step_use_cudagraph = False
        self._seq_planner_fn = None
        self._step_planner_fn = None
        self._seq_planner_single_fn = None
        self._seq_planner_dual_fn = None
        self._step_planner_single_fn = None
        self._step_planner_dual_fn = None
        try:
            cls = self.__class__
            dup = cls.__new__(cls)
            memo[id(self)] = dup
            for k, v in self.__dict__.items():
                setattr(dup, k, copy.deepcopy(v, memo))
            dup._step_compiled_active = False
            dup._step_use_cudagraph = False
            dup._seq_planner_fn = None
            dup._step_planner_fn = None
            dup._seq_planner_single_fn = None
            dup._seq_planner_dual_fn = None
            dup._step_planner_single_fn = None
            dup._step_planner_dual_fn = None
            try:
                dup.gru.flatten_parameters()
            except Exception:
                pass
            return dup
        finally:
            (
                self._step_compiled_active,
                self._step_use_cudagraph,
                self._seq_planner_fn,
                self._step_planner_fn,
                self._seq_planner_single_fn,
                self._seq_planner_dual_fn,
                self._step_planner_single_fn,
                self._step_planner_dual_fn,
            ) = saved

    def compile_modules(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        seq_mode: str = "default",
        step_mode: str = "default",
        backend: str = "inductor",
    ) -> "AIOM2Net":
        """Attach `torch.compile` hooks to heavy submodules without altering `state_dict()` keys."""
        if seq or step:
            try:
                import torch._dynamo as _dynamo

                _dynamo.config.cache_size_limit = max(int(_dynamo.config.cache_size_limit), 128)
                if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
                    _dynamo.config.accumulated_cache_size_limit = max(
                        int(_dynamo.config.accumulated_cache_size_limit), 512
                    )
            except Exception:
                pass
            try:
                import torch.fx.experimental._config as _fx_cfg

                _fx_cfg.use_duck_shape = False
            except Exception:
                pass
            try:
                import torch._inductor.config as _ind_cfg

                if hasattr(_ind_cfg, "triton") and hasattr(_ind_cfg.triton, "mix_order_reduction"):
                    _ind_cfg.triton.mix_order_reduction = False
            except Exception:
                pass
        for blk in self.blocks:
            blk.set_compile_hooks(seq=seq, step=step, seq_mode=seq_mode, step_mode=step_mode, backend=backend)
        self._step_compiled_active = bool(step)
        self._step_use_cudagraph = bool(step) and (str(step_mode) in ("reduce-overhead", "max-autotune")) and (str(backend) == "inductor")
        seq_kw: dict[str, Any] = {"dynamic": True, "backend": str(backend)}
        if str(backend) == "inductor":
            seq_kw["mode"] = str(seq_mode)
        self._seq_planner_single_fn = (
            torch.compile(self.planner._forward_seq_single, **seq_kw) if seq else None
        )
        self._seq_planner_dual_fn = (
            torch.compile(self.planner._forward_seq_dual, **seq_kw) if seq else None
        )
        self._seq_planner_fn = self._seq_planner_dual_fn
        step_dyn = str(step_mode) == "default"
        step_kw: dict[str, Any] = {"dynamic": step_dyn, "backend": str(backend)}
        if str(backend) == "inductor":
            step_kw["mode"] = str(step_mode)
        self._step_planner_single_fn = (
            torch.compile(self.planner._forward_step_single, **step_kw) if step else None
        )
        self._step_planner_dual_fn = (
            torch.compile(self.planner._forward_step_dual, **step_kw) if step else None
        )
        self._step_planner_fn = self._step_planner_dual_fn
        return self

    def clear_compiled_modules(self) -> None:
        self.compile_modules(seq=False, step=False)

    def warmup_compiled_modules(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        device: Optional[torch.device] = None,
        amp: bool = True,
    ) -> float:
        """Synchronously pre-warm compiled `seq`/`step` graphs on the main thread with zero side effects."""
        import time as _time

        t0 = _time.perf_counter()
        dev = device if device is not None else next(self.parameters()).device
        use_amp = bool(amp) and dev.type == "cuda"
        was_training = self.training
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
        try:
            if step and self._step_compiled_active:
                self.eval()
                for B_w, ncv_w, nmv_w, dual_w in ((6, 12, 5, False), (10, 8, 4, False), (6, 8, 4, True)):
                    cv = torch.zeros(B_w, ncv_w, CF_M2, device=dev)
                    mv = torch.zeros(B_w, nmv_w, MF_M2, device=dev)
                    pr = torch.zeros(B_w, ncv_w, nmv_w, device=dev)
                    cm = torch.ones(B_w, ncv_w, device=dev)
                    mm = torch.ones(B_w, nmv_w, device=dev)
                    dl = torch.ones(B_w, nmv_w, dtype=torch.bool, device=dev) if dual_w else None
                    st = None
                    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        for _ in range(2):
                            _, _, _, _, _, st = self.forward_step(
                                cv, mv, pr, cm, mm, st, dual_mv=dl, known_no_dual=(not dual_w)
                            )
                    del cv, mv, pr, cm, mm, dl, st
            if seq and (self._seq_planner_fn is not None or any(b._seq_compiled is not None for b in self.blocks)):
                self.train()
                for B_w, T_w, ncv_w, nmv_w, dual_w, gc_w in (
                    (3, 128, 12, 5, False, "half"),
                    (5, 128, 8, 4, False, "full"),
                    (8, 256, 12, 5, False, "off"),
                    (6, 256, 8, 4, False, "full"),
                    (3, 128, 8, 4, True, "half"),
                    (6, 256, 8, 4, True, "half"),
                ):
                    self.zero_grad(set_to_none=True)
                    cv = torch.zeros(B_w, T_w, ncv_w, CF_M2, device=dev)
                    mv = torch.zeros(B_w, T_w, nmv_w, MF_M2, device=dev)
                    pr = torch.zeros(B_w, T_w, ncv_w, nmv_w, device=dev)
                    cm = torch.ones(B_w, T_w, ncv_w, device=dev)
                    mm = torch.ones(B_w, T_w, nmv_w, device=dev)
                    dl = torch.ones(B_w, T_w, nmv_w, dtype=torch.bool, device=dev) if dual_w else None
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        mu, ls, hcv, hmv, zp, mus = self.forward_seq(
                            cv, mv, pr, cm, mm, t_offset=0, grad_ckpt=gc_w, dual_mv=dl, force_dual=dual_w
                        )
                        loss = (
                            mu.float().sum()
                            + ls.float().sum()
                            + hcv.float().sum()
                            + hmv.float().sum()
                            + zp.float().sum()
                            + sum(m.float().sum() for m in mus)
                        ) * 0.0
                    loss.backward()
                    self.zero_grad(set_to_none=True)
                    del cv, mv, pr, cm, mm, dl, mu, ls, hcv, hmv, zp, mus, loss
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()
        finally:
            self.zero_grad(set_to_none=True)
            self.train(was_training)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None and dev.type == "cuda":
                torch.cuda.set_rng_state(cuda_rng, dev)
        return _time.perf_counter() - t0

    @staticmethod
    def _build_pair_sym(pairing: torch.Tensor) -> torch.Tensor:
        lead = pairing.shape[:-2]
        ncv, nmv = pairing.shape[-2], pairing.shape[-1]
        N = ncv + nmv
        # Structural connectivity magnitude: both +1 and -1 coupled edges attend equally in
        # SpatioTemporalBlockV3's scalar pair_bias / lag_pair_bias, while exact signed values
        # flow into z_pair through GaplessLagPairMemoryM2.
        p_mag = pairing.abs()
        ps = pairing.new_zeros(*lead, N, N)
        ps[..., :ncv, ncv:] = p_mag
        ps[..., ncv:, :ncv] = p_mag.transpose(-1, -2)
        return ps

    def _embed(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc = (self.cv_enc(cv_feat) + self.type_emb[0]) * cv_mask[..., None]
        hm = (self.mv_enc(mv_feat) + self.type_emb[1]) * mv_mask[..., None]
        x = torch.cat((hc, hm), dim=-2)
        on = torch.cat((cv_mask, mv_mask), dim=-1)
        return x, on, hm

    @torch.no_grad()
    def warmup_prefix_state(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        ms_ema0: Optional[CascadedEMACache] = None,
        pair0_state0: Optional[GaplessPairCache] = None,
        pipe_state0: Optional[PipeRingCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        chunk_len: int = 128,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        sync_chunks: bool = False,
    ) -> tuple[torch.Tensor, CascadedEMACache, GaplessPairCache, PipeRingCache, torch.Tensor]:
        """Compute exact Layer-0 recurrent prefix states `(gru_hn, ms_end, pair0_end, pipe_end, gram_end)`
        in chunks, skipping all Transformer blocks (~20x lower FLOPs/VRAM on 720-step prefixes)."""
        B, T, ncv, _ = cv_feat.shape
        nmv_phys = mv_feat.shape[2]
        if canonical_sign is not None and dual_mv is None:
            raise ValueError("pass dual_mv alongside canonical_sign")
        if dual_mv is None:
            use_dual = False
        elif bool(force_dual) or (pipe_state0 is not None and int(pipe_state0.mv_ring.shape[1]) == 2 * nmv_phys):
            use_dual = True
        elif bool(dual_mv.any().item()):
            use_dual = True
        else:
            use_dual = (
                canonical_sign is not None
                and T > 1
                and bool((canonical_sign[:, 1:] * canonical_sign[:, :-1] < 0).any().item())
            )
        if use_dual:
            assert dual_mv is not None
            mv_feat, pairing, mv_mask, mv_weight = expand_dual_mv_inputs(
                mv_feat, pairing, mv_mask, dual_mv, pair_is_signed=pair_is_signed
            )
            if canonical_sign is not None:
                mv_feat, pairing, mv_mask, mv_weight = _physical_slots(
                    canonical_sign, mv_feat, pairing, mv_mask, mv_weight
                )
        else:
            mv_weight = None
        nmv = mv_feat.shape[2]
        N = ncv + nmv
        assert T > 0
        gh = gru_h0
        ms = ms_ema0
        p0 = pair0_state0
        pp = pipe_state0
        gr = gram_ema0
        step_c = max(1, int(chunk_len))
        for s0 in range(0, T, step_c):
            s1 = min(s0 + step_c, T)
            Lc = s1 - s0
            x, on, hm_raw = self._embed(
                cv_feat[:, s0:s1], mv_feat[:, s0:s1], cv_mask[:, s0:s1], mv_mask[:, s0:s1]
            )
            _, pp = self.pipe_mem.encode_bins_seq(hm_raw, mv_mask[:, s0:s1], pipe_state0=pp, need_bins=False)
            xg = self.gru_norm(x).transpose(1, 2).reshape(B * N, Lc, self.d)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                g_out, gh = self.gru(xg.float(), gh.float() if gh is not None else None)
            g_out = g_out.to(x.dtype).reshape(B, N, Lc, self.d).transpose(1, 2)
            ms_delta, ms = self.ms_mem.forward_seq(x, on, state0=ms)
            assert ms_delta is not None
            x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]
            _, _, _, p0 = self.pair_mem0.forward_seq(
                x[:, :, :ncv], x[:, :, ncv:], pairing[:, s0:s1], cv_mask[:, s0:s1], mv_mask[:, s0:s1],
                pair_state0=p0, need_output=False,
                mv_weight=(mv_weight[:, s0:s1] if mv_weight is not None else None),
            )
            _, gr = self.mv_gram.forward_seq(x[:, :, ncv:], mv_mask[:, s0:s1], state0=gr, need_output=False)
            if sync_chunks and x.device.type == "cuda":
                torch.cuda.synchronize(x.device)
        assert gh is not None and ms is not None and p0 is not None and pp is not None and gr is not None
        return gh, ms, p0, pp, gr

    def _forward_seq_backbone(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        ms_ema0: Optional[CascadedEMACache] = None,
        pair0_state0: Optional[GaplessPairCache] = None,
        pair_mid_state0: Optional[GaplessPairCache] = None,
        pipe_state0: Optional[PipeRingCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        t_offset: int = 0,
        grad_ckpt: bool | int | str = False,
        sync_layers: bool = False,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        bool,
        torch.Tensor,
        int,
        bool,
    ]:
        """Run M.2 backbone up to canonical `[+can, -can]` planner slots (shared by `forward_seq` & pre-collapse)."""
        B, T, ncv, _ = cv_feat.shape
        nmv_phys = mv_feat.shape[2]
        mm_phys = mv_mask
        if canonical_sign is not None and dual_mv is None:
            raise ValueError("pass dual_mv alongside canonical_sign")
        if dual_mv is None:
            use_dual = False
        elif bool(force_dual) or (pipe_state0 is not None and int(pipe_state0.mv_ring.shape[1]) == 2 * nmv_phys):
            use_dual = True
        elif bool(dual_mv.any().item()):
            use_dual = True
        else:
            use_dual = (
                canonical_sign is not None
                and T > 1
                and bool((canonical_sign[:, 1:] * canonical_sign[:, :-1] < 0).any().item())
            )
        if use_dual:
            assert dual_mv is not None
            dual_b = dual_mv.to(device=mv_mask.device, dtype=torch.bool) & (mv_mask > 0.5)
            mv_feat, pairing, mv_mask, mv_weight = expand_dual_mv_inputs(
                mv_feat, pairing, mv_mask, dual_b, pair_is_signed=pair_is_signed
            )
            if canonical_sign is not None:
                mv_feat, pairing, mv_mask, mv_weight = _physical_slots(
                    canonical_sign, mv_feat, pairing, mv_mask, mv_weight
                )
            on_weight: Optional[torch.Tensor] = torch.cat((cv_mask, mv_weight), dim=-1)
        else:
            dual_b = None
            mv_weight = None
            on_weight = None
        nmv = mv_feat.shape[2]
        N = ncv + nmv
        x, on, hm_raw = self._embed(cv_feat, mv_feat, cv_mask, mv_mask)

        # Gapless 15-bin MV pipe history from clean Layer-0 MV move embeddings (bit-exact with prefix warmup!)
        m_bins_flat, _ = self.pipe_mem.encode_bins_seq(hm_raw, mv_mask, pipe_state0=pipe_state0, need_bins=True)
        assert m_bins_flat is not None

        xg = self.gru_norm(x).transpose(1, 2).reshape(B * N, T, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, _ = self.gru(xg.float(), gru_h0.float() if gru_h0 is not None else None)
        g_out = g_out.to(x.dtype).reshape(B, N, T, self.d).transpose(1, 2)
        ms_delta, _ = self.ms_mem.forward_seq(x, on, state0=ms_ema0)
        assert ms_delta is not None
        x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]

        ckpt_stride, ckpt_mid = parse_grad_ckpt_mode(grad_ckpt) if torch.is_grad_enabled() else (0, False)

        def _state_has_grad(obj: Any) -> bool:
            if obj is None:
                return False
            if torch.is_tensor(obj):
                return bool(obj.requires_grad)
            if isinstance(obj, (tuple, list)):
                return any(_state_has_grad(v) for v in obj)
            if hasattr(obj, "__dict__"):
                return any(_state_has_grad(v) for v in obj.__dict__.values())
            return False

        if ckpt_mid and not _state_has_grad(pair0_state0):
            z_pair, d_cv, d_mv = torch.utils.checkpoint.checkpoint(
                lambda hc_, hm_, pr_, cm_, mm_, s0_=pair0_state0, mw_=mv_weight: self.pair_mem0.forward_seq(
                    hc_, hm_, pr_, cm_, mm_, pair_state0=s0_, mv_weight=mw_
                )[:3],
                x[:, :, :ncv], x[:, :, ncv:], pairing, cv_mask, mv_mask, use_reentrant=False,
            )
        else:
            z_pair, d_cv, d_mv, _ = self.pair_mem0.forward_seq(
                x[:, :, :ncv], x[:, :, ncv:], pairing, cv_mask, mv_mask,
                pair_state0=pair0_state0, mv_weight=mv_weight,
            )
        assert z_pair is not None and d_cv is not None and d_mv is not None
        z_gram, _ = self.mv_gram.forward_seq(x[:, :, ncv:], mv_mask, state0=gram_ema0)
        if ckpt_mid:
            z_pair = torch.utils.checkpoint.checkpoint(
                lambda zp_, cm_, mm_, zg_, mw_=mv_weight: self.pair_axial0(
                    zp_, cm_, mm_, z_gram=zg_, mv_weight=mw_
                ),
                z_pair, cv_mask, mv_mask, z_gram, use_reentrant=False,
            )
        else:
            z_pair = self.pair_axial0(z_pair, cv_mask, mv_mask, z_gram=z_gram, mv_weight=mv_weight)
        x = x + torch.cat((d_cv, d_mv), dim=2)

        pair_sym = self._build_pair_sym(pairing)
        for li, blk in enumerate(self.blocks):
            if li == self.stage1:
                if ckpt_mid:
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda hc_, hm_, zp_, cm_, mm_: self.pair_refiner0(hc_, hm_, zp_, cm_, mm_),
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    z_pair = self.pair_refiner0(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask)
                if ckpt_mid and not _state_has_grad(pair_mid_state0):
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda hc_, hm_, zp_, cm_, mm_, s0_=pair_mid_state0: self.pair_mem_mid.forward_seq(
                            hc_, hm_, zp_, cm_, mm_, pair_state0=s0_
                        )[0],
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    z_pair_m, _, _, _ = self.pair_mem_mid.forward_seq(
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, pair_state0=pair_mid_state0
                    )
                    assert z_pair_m is not None
                    z_pair = z_pair_m
                if ckpt_mid:
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda zp_, cm_, mm_, zg_, mw_=mv_weight: self.pair_axial1(
                            zp_, cm_, mm_, z_gram=zg_, mv_weight=mw_
                        ),
                        z_pair, cv_mask, mv_mask, z_gram, use_reentrant=False,
                    )
                else:
                    z_pair = self.pair_axial1(z_pair, cv_mask, mv_mask, z_gram=z_gram, mv_weight=mv_weight)
                if ckpt_mid:
                    d_pipe = torch.utils.checkpoint.checkpoint(
                        lambda zp_, mb_, cm_, mm_, mw_=mv_weight: self.pipe_mem.inject_cv(zp_, mb_, cm_, mm_, mv_weight=mw_),
                        z_pair, m_bins_flat, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    d_pipe = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask, mv_mask, mv_weight=mv_weight)
                x = torch.cat((x[:, :, :ncv] + d_pipe, x[:, :, ncv:]), dim=2)

            if li == self.stage2 and self.pair_refiner1 is not None and self.pair_axial2 is not None:
                if ckpt_mid:
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda hc_, hm_, zp_, cm_, mm_: self.pair_refiner1(hc_, hm_, zp_, cm_, mm_),
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
                    )
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda zp_, cm_, mm_, zg_, mw_=mv_weight: self.pair_axial2(
                            zp_, cm_, mm_, z_gram=zg_, mv_weight=mw_
                        ),
                        z_pair, cv_mask, mv_mask, z_gram, use_reentrant=False,
                    )
                else:
                    z_pair = self.pair_refiner1(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask)
                    z_pair = self.pair_axial2(z_pair, cv_mask, mv_mask, z_gram=z_gram, mv_weight=mv_weight)
                if ckpt_mid:
                    d_pipe2 = torch.utils.checkpoint.checkpoint(
                        lambda zp_, mb_, cm_, mm_, mw_=mv_weight: self.pipe_mem.inject_cv(zp_, mb_, cm_, mm_, mv_weight=mw_),
                        z_pair, m_bins_flat, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    d_pipe2 = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask, mv_mask, mv_weight=mv_weight)
                x = torch.cat((x[:, :, :ncv] + d_pipe2, x[:, :, ncv:]), dim=2)

            if ckpt_stride > 0 and (li % ckpt_stride == 0):
                x = torch.utils.checkpoint.checkpoint(
                    lambda x_, on_, ps_, zp_, zg_, b_=blk, ow_=on_weight: b_.forward_seq(
                        x_, on_, ps_, zp_, ncv, z_gram=zg_, t_offset=t_offset, on_weight=ow_
                    ),
                    x, on, pair_sym, z_pair, z_gram, use_reentrant=False,
                )
            else:
                x = blk.forward_seq(x, on, pair_sym, z_pair, ncv, z_gram=z_gram, t_offset=t_offset, on_weight=on_weight)
            if sync_layers and x.device.type == "cuda" and (li % 2 == 1):
                torch.cuda.synchronize(x.device)
                if x.requires_grad:
                    x.register_hook(lambda g: (torch.cuda.synchronize(g.device), g)[1])

        x = self.final_norm(x) * on[..., None]
        if use_dual and canonical_sign is not None:
            assert mv_weight is not None
            x, z_pair, mv_mask, mv_weight = _planner_slots(
                canonical_sign, x, ncv, z_pair, mv_mask, mv_weight
            )
        return x, z_pair, cv_mask, mv_mask, mv_weight, dual_b, use_dual, mm_phys, ncv, ckpt_mid

    def forward_seq(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        ms_ema0: Optional[CascadedEMACache] = None,
        pair0_state0: Optional[GaplessPairCache] = None,
        pair_mid_state0: Optional[GaplessPairCache] = None,
        pipe_state0: Optional[PipeRingCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        t_offset: int = 0,
        grad_ckpt: bool | int | str = False,
        sync_layers: bool = False,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Full sequence forward -> `(mu, log_std, h_cv, h_mv, z_pair, mus_iter)`."""
        nmv_phys = mv_feat.shape[2]
        x, z_pair, cv_mask, mv_mask, mv_weight, dual_b, _, mm_phys, ncv, ckpt_mid = self._forward_seq_backbone(
            cv_feat, mv_feat, pairing, cv_mask, mv_mask,
            gru_h0=gru_h0, ms_ema0=ms_ema0, pair0_state0=pair0_state0,
            pair_mid_state0=pair_mid_state0, pipe_state0=pipe_state0, gram_ema0=gram_ema0,
            t_offset=t_offset, grad_ckpt=grad_ckpt, sync_layers=sync_layers,
            dual_mv=dual_mv, pair_is_signed=pair_is_signed,
            canonical_sign=canonical_sign, force_dual=force_dual,
        )
        B_q, T_q = int(x.shape[0]), int(x.shape[1])
        can_comp_p = (B_q >= 2) and (T_q >= 2) and (ncv >= 2) and (nmv_phys >= 2)
        if ckpt_mid:
            planner_fn = self._seq_planner_fn if (can_comp_p and self._seq_planner_fn is not None and self._seq_planner_dual_fn is None) else self.planner
            def _run_planner_ckpt(
                hc_: torch.Tensor, hm_: torch.Tensor, zp_: torch.Tensor, cm_: torch.Tensor, mm_: torch.Tensor
            ) -> tuple[torch.Tensor, ...]:
                mu_, ls_, hcv_, hmv_, mus_ = planner_fn(
                    hc_, hm_, zp_, cm_, mm_, mv_weight=mv_weight, dual_mv=dual_b
                )
                return (mu_, ls_, hcv_, hmv_, *mus_)

            plan_out = torch.utils.checkpoint.checkpoint(
                _run_planner_ckpt,
                x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
            )
            mu, log_std, h_cv, h_mv = plan_out[0], plan_out[1], plan_out[2], plan_out[3]
            mus = list(plan_out[4:])
        elif can_comp_p and dual_b is not None and mv_weight is not None and self._seq_planner_dual_fn is not None:
            mu, log_std, h_cv, h_mv, mus = self._seq_planner_dual_fn(
                x[:, :, :ncv].contiguous(), x[:, :, ncv:].contiguous(), z_pair.contiguous(),
                cv_mask.contiguous(), mv_mask.contiguous(), mv_weight.contiguous(), dual_b.contiguous(),
            )
        elif can_comp_p and dual_b is None and mv_weight is None and self._seq_planner_single_fn is not None:
            mu, log_std, h_cv, h_mv, mus = self._seq_planner_single_fn(
                x[:, :, :ncv].contiguous(), x[:, :, ncv:].contiguous(), z_pair.contiguous(),
                cv_mask.contiguous(), mv_mask.contiguous(),
            )
        else:
            planner_fn = self._seq_planner_fn if (can_comp_p and self._seq_planner_fn is not None and self._seq_planner_dual_fn is None) else self.planner
            mu, log_std, h_cv, h_mv, mus = planner_fn(
                x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask,
                mv_weight=mv_weight, dual_mv=dual_b,
            )
        z_pair_out = (
            z_pair[..., :nmv_phys, :] * (cv_mask[..., :, None] * mm_phys[..., None, :])[..., None]
            if dual_b is not None
            else z_pair
        )
        return mu, log_std, h_cv, h_mv, z_pair_out, mus

    def forward_seq_pre_collapse(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        ms_ema0: Optional[CascadedEMACache] = None,
        pair0_state0: Optional[GaplessPairCache] = None,
        pair_mid_state0: Optional[GaplessPairCache] = None,
        pipe_state0: Optional[PipeRingCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        t_offset: int = 0,
        grad_ckpt: bool | int | str = False,
        sync_layers: bool = False,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
    ) -> dict[str, Any]:
        """Sequence forward stopping right BEFORE `_collapse_dual_outputs` in canonical `[+can, -can]` slots."""
        x, z_pair, cv_mask, mv_mask_slot, mv_weight_slot, dual_b, use_dual, mm_phys, ncv, ckpt_mid = self._forward_seq_backbone(
            cv_feat, mv_feat, pairing, cv_mask, mv_mask,
            gru_h0=gru_h0, ms_ema0=ms_ema0, pair0_state0=pair0_state0,
            pair_mid_state0=pair_mid_state0, pipe_state0=pipe_state0, gram_ema0=gram_ema0,
            t_offset=t_offset, grad_ckpt=grad_ckpt, sync_layers=sync_layers,
            dual_mv=dual_mv, pair_is_signed=pair_is_signed,
            canonical_sign=canonical_sign, force_dual=force_dual,
        )
        if ckpt_mid:
            def _run_planner_pre_ckpt(
                hc_: torch.Tensor, hm_: torch.Tensor, zp_: torch.Tensor, cm_: torch.Tensor, mm_: torch.Tensor
            ) -> tuple[torch.Tensor, ...]:
                mu_, ls_, hcv_, hmv_, mus_ = self.planner(
                    hc_, hm_, zp_, cm_, mm_, mv_weight=mv_weight_slot, dual_mv=dual_b, collapse_dual=False
                )
                return (mu_, ls_, hcv_, hmv_, *mus_)

            plan_out = torch.utils.checkpoint.checkpoint(
                _run_planner_pre_ckpt,
                x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask_slot, use_reentrant=False,
            )
            mu_slot, ls_slot, h_cv, h_mv_slot = plan_out[0], plan_out[1], plan_out[2], plan_out[3]
            mus_slot = list(plan_out[4:])
        else:
            mu_slot, ls_slot, h_cv, h_mv_slot, mus_slot = self.planner(
                x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask_slot,
                mv_weight=mv_weight_slot, dual_mv=dual_b, collapse_dual=False,
            )
        return {
            "mu_slot": mu_slot,
            "log_std_slot": ls_slot,
            "h_cv": h_cv,
            "h_mv_slot": h_mv_slot,
            "z_pair_slot": z_pair,
            "mus_slot": mus_slot,
            "mv_mask_slot": mv_mask_slot,
            "mv_weight_slot": mv_weight_slot,
            "dual_b": dual_b,
            "use_dual": bool(use_dual),
            "mm_phys": mm_phys,
        }

    def _forward_step_backbone(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state: Optional[PolicyStateM2] = None,
        *,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        known_no_dual: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        bool,
        torch.Tensor,
        int,
        PolicyStateM2,
    ]:
        """Run M.2 single-step backbone up to canonical `[+can, -can]` planner slots."""
        B, ncv, _ = cv_feat.shape
        nmv_phys = mv_feat.shape[1]
        mm_phys = mv_mask
        state_is_dual = (
            state is not None
            and state.pipe is not None
            and int(state.pipe.mv_ring.shape[1]) == 2 * nmv_phys
        )
        if canonical_sign is not None and dual_mv is None:
            raise ValueError("pass dual_mv alongside canonical_sign")
        if bool(force_dual) or state_is_dual:
            want_dual = True
        elif bool(known_no_dual) or dual_mv is None:
            want_dual = False
        elif bool(dual_mv.any().item()):
            want_dual = True
        else:
            want_dual = (
                state is not None
                and state.slot_sign is not None
                and canonical_sign is not None
                and bool((canonical_sign * state.slot_sign.to(device=canonical_sign.device) < 0).any().item())
            )
        if want_dual:
            if dual_mv is None:
                dual_b = torch.zeros(B, nmv_phys, device=mv_mask.device, dtype=torch.bool)
            else:
                dual_b = dual_mv.to(device=mv_mask.device, dtype=torch.bool) & (mv_mask > 0.5)
            if state is not None and not state_is_dual:
                state = _expand_policy_state_m2_to_dual(
                    state, B, ncv, nmv_phys, slot_sign=state.slot_sign, gru=self.gru
                )
            mv_feat, pairing, mv_mask, mv_weight = expand_dual_mv_inputs(
                mv_feat, pairing, mv_mask, dual_b, pair_is_signed=pair_is_signed
            )
            if canonical_sign is not None:
                mv_feat, pairing, mv_mask, mv_weight = _physical_slots(
                    canonical_sign, mv_feat, pairing, mv_mask, mv_weight
                )
            on_weight: Optional[torch.Tensor] = torch.cat((cv_mask[:, None], mv_weight[:, None]), dim=-1)
            mw_step: Optional[torch.Tensor] = mv_weight[:, None]
        else:
            dual_b = None
            mv_weight = None
            on_weight = None
            mw_step = None
        nmv = mv_feat.shape[1]
        N = ncv + nmv
        x, on, hm_raw = self._embed(cv_feat[:, None], mv_feat[:, None], cv_mask[:, None], mv_mask[:, None])

        if state is None:
            gru_h0 = x.new_zeros(2, B * N, self.d, dtype=torch.float32)
            ms0: Optional[CascadedEMACache] = None
            p0_c: Optional[GaplessPairCache] = None
            pmid_c: Optional[GaplessPairCache] = None
            pipe_c: Optional[PipeRingCache] = None
            gram0: Optional[torch.Tensor] = None
            layer_caches: list[Optional[LayerCacheV3]] = [None] * self.n_layers
            step = 0
        else:
            gru_h0 = state.gru_h
            ms0 = state.ms_ema
            p0_c = state.pair0
            pmid_c = state.pair_mid
            pipe_c = state.pipe
            gram0 = state.gram_ema
            layer_caches = list(state.layers)
            step = state.step

        m_bins_flat, pipe_next = self.pipe_mem.encode_bins_step(hm_raw, mv_mask[:, None], pipe_c)

        xg = self.gru_norm(x).reshape(B * N, 1, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, gru_hn = self.gru(xg.float(), gru_h0.float())
        g_out = g_out.to(x.dtype).reshape(B, 1, N, self.d)
        ms_delta, ms_next = self.ms_mem.forward_step(x, on, ms0)
        x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]

        z_pair, d_cv, d_mv, p0_next = self.pair_mem0.forward_step(
            x[:, :, :ncv], x[:, :, ncv:], pairing[:, None], cv_mask[:, None], mv_mask[:, None], p0_c,
            mv_weight=mw_step,
        )
        assert d_cv is not None and d_mv is not None
        z_gram, gram_next = self.mv_gram.forward_step(x[:, :, ncv:], mv_mask[:, None], gram0)
        z_pair = self.pair_axial0(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram, mv_weight=mw_step)
        x = x + torch.cat((d_cv, d_mv), dim=2)

        pair_sym = self._build_pair_sym(pairing[:, None])
        shared_step_meta: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if self._step_compiled_active:
            if self._step_use_cudagraph and x.device.type == "cuda" and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            lc0 = layer_caches[0]
            ptr0 = lc0.ptr if lc0 is not None else 0
            lptr0 = lc0.lag_ptr if lc0 is not None else 0
            W_lag0 = self.lags[-1] + 1
            filled0 = min((lc0.filled if lc0 is not None else 0) + 1, max(self.window, W_lag0))
            if all(
                (lc is None and lc0 is None)
                or (lc is not None and lc0 is not None and lc.ptr == ptr0 and lc.lag_ptr == lptr0 and lc.filled == lc0.filled)
                for lc in layer_caches
            ):
                s_cl = step if step < MAX_ROPE_POS else (step % MAX_ROPE_POS)
                m4 = torch.tensor([s_cl, ptr0, lptr0, filled0], device=x.device, dtype=torch.long)
                shared_step_meta = (m4[0:1], m4[1:2], m4[2:3], m4[3:4])
        new_caches: list[LayerCacheV3] = []
        pmid_next: Optional[GaplessPairCache] = pmid_c
        for li, (blk, lc) in enumerate(zip(self.blocks, layer_caches)):
            if li == self.stage1:
                z_pair = self.pair_refiner0(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None])
                z_pair, _, _, pmid_next = self.pair_mem_mid.forward_step(
                    x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None], pmid_c
                )
                z_pair = self.pair_axial1(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram, mv_weight=mw_step)
                d_pipe = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask[:, None], mv_mask[:, None], mv_weight=mw_step)
                x = torch.cat((x[:, :, :ncv] + d_pipe, x[:, :, ncv:]), dim=2)
            if li == self.stage2 and self.pair_refiner1 is not None and self.pair_axial2 is not None:
                z_pair = self.pair_refiner1(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None])
                z_pair = self.pair_axial2(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram, mv_weight=mw_step)
                d_pipe2 = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask[:, None], mv_mask[:, None], mv_weight=mw_step)
                x = torch.cat((x[:, :, :ncv] + d_pipe2, x[:, :, ncv:]), dim=2)
            x, nlc = blk.forward_step(
                x, on, pair_sym, z_pair, ncv, lc, step, z_gram=z_gram, on_weight=on_weight, step_meta=shared_step_meta
            )
            new_caches.append(nlc)

        x = self.final_norm(x) * on[..., None]
        if want_dual and canonical_sign is not None:
            assert mv_weight is not None
            x, z_pair, mv_mask, mv_weight = _planner_slots(
                canonical_sign, x, ncv, z_pair, mv_mask, mv_weight
            )
        next_state = PolicyStateM2(
            gru_h=gru_hn,
            ms_ema=ms_next,
            pair0=p0_next,
            pair_mid=pmid_next,
            pipe=pipe_next,
            gram_ema=gram_next,
            layers=new_caches,
            step=step + 1,
            slot_sign=(canonical_sign.detach().clone() if (not want_dual and canonical_sign is not None) else None),
            last_on=(on[:, 0].detach().clone() if not want_dual else None),
        )
        return x, z_pair, cv_mask, mv_mask, mv_weight, dual_b, want_dual, mm_phys, ncv, next_state

    def forward_step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state: Optional[PolicyStateM2] = None,
        *,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        known_no_dual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PolicyStateM2]:
        """Exact O(W) single-step forward -> `(mu, log_std, h_cv, h_mv, z_pair, new_state)`."""
        nmv_phys = mv_feat.shape[1]
        x, z_pair, cv_mask, mv_mask, mv_weight, dual_b, _, mm_phys, ncv, next_state = self._forward_step_backbone(
            cv_feat, mv_feat, pairing, cv_mask, mv_mask, state,
            dual_mv=dual_mv, pair_is_signed=pair_is_signed,
            canonical_sign=canonical_sign, force_dual=force_dual, known_no_dual=known_no_dual,
        )
        B_s = int(x.shape[0])
        can_comp_p = (B_s >= 2) and (ncv >= 2) and (nmv_phys >= 2)
        if can_comp_p and dual_b is not None and mv_weight is not None and self._step_planner_dual_fn is not None:
            mu, log_std, h_cv, h_mv, _ = self._step_planner_dual_fn(
                x[:, 0, :ncv].contiguous(), x[:, 0, ncv:].contiguous(), z_pair[:, 0].contiguous(),
                cv_mask.contiguous(), mv_mask.contiguous(), mv_weight.contiguous(), dual_b.contiguous(),
            )
        elif can_comp_p and dual_b is None and mv_weight is None and self._step_planner_single_fn is not None:
            mu, log_std, h_cv, h_mv, _ = self._step_planner_single_fn(
                x[:, 0, :ncv].contiguous(), x[:, 0, ncv:].contiguous(), z_pair[:, 0].contiguous(),
                cv_mask.contiguous(), mv_mask.contiguous(),
            )
        else:
            planner_fn = self._step_planner_fn if (can_comp_p and self._step_planner_fn is not None and self._step_planner_dual_fn is None) else self.planner
            mu, log_std, h_cv, h_mv, _ = planner_fn(
                x[:, 0, :ncv], x[:, 0, ncv:], z_pair[:, 0], cv_mask, mv_mask,
                mv_weight=mv_weight, dual_mv=dual_b,
            )
        z_pair_out = (
            z_pair[:, 0, :, :nmv_phys, :] * (cv_mask[..., :, None] * mm_phys[..., None, :])[..., None]
            if dual_b is not None
            else z_pair[:, 0]
        )
        return mu, log_std, h_cv, h_mv, z_pair_out, next_state

    def forward_step_pre_collapse(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state: Optional[PolicyStateM2] = None,
        *,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        known_no_dual: bool = False,
    ) -> tuple[dict[str, Any], PolicyStateM2]:
        """Single-step forward stopping right BEFORE `_collapse_dual_outputs` in canonical `[+can, -can]` slots."""
        x, z_pair, cv_mask, mv_mask_slot, mv_weight_slot, dual_b, want_dual, mm_phys, ncv, next_state = (
            self._forward_step_backbone(
                cv_feat, mv_feat, pairing, cv_mask, mv_mask, state,
                dual_mv=dual_mv, pair_is_signed=pair_is_signed,
                canonical_sign=canonical_sign, force_dual=force_dual, known_no_dual=known_no_dual,
            )
        )
        mu_slot, ls_slot, h_cv, h_mv_slot, mus_slot = self.planner(
            x[:, 0, :ncv], x[:, 0, ncv:], z_pair[:, 0], cv_mask, mv_mask_slot,
            mv_weight=mv_weight_slot, dual_mv=dual_b, collapse_dual=False,
        )
        return (
            {
                "mu_slot": mu_slot,
                "log_std_slot": ls_slot,
                "h_cv": h_cv,
                "h_mv_slot": h_mv_slot,
                "z_pair_slot": z_pair[:, 0],
                "mus_slot": mus_slot,
                "mv_mask_slot": mv_mask_slot,
                "mv_weight_slot": mv_weight_slot,
                "dual_b": dual_b,
                "use_dual": bool(want_dual),
                "mm_phys": mm_phys,
            },
            next_state,
        )

    def config(self) -> dict[str, Any]:
        return {
            "d": self.d,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_pair": self.d_pair,
            "n_plan_iters": self.n_plan_iters,
            "window": self.window,
            "lags": list(self.lags),
            "lag_bins": [list(b) for b in self.lag_bins],
            "max_lag": self.max_lag,
            "slew_coord_version": self.slew_coord_version,
        }


# ==============================================================================
# 8. Standalone Zero-Leakage Deployment Controller (`AIOM2Controller`)
# ==============================================================================
class NonFiniteObservationError(ValueError):
    """Raised BEFORE stateful forward pass when an active observation field or output is non-finite (#386)."""

    def __init__(
        self,
        message: str,
        *,
        offending_fields: Sequence[str] = (),
        bad_batch_indices: Sequence[int] = (),
    ) -> None:
        super().__init__(message)
        self.offending_fields: tuple[str, ...] = tuple(str(x) for x in offending_fields)
        self.bad_batch_indices: tuple[int, ...] = tuple(int(i) for i in bad_batch_indices)


def _diagnose_nonfinite_obs(
    obs: Mapping[str, Any],
    cm: torch.Tensor,
    mm: torch.Tensor,
    cv_f: torch.Tensor,
    mv_f: torch.Tensor,
    pair: torch.Tensor,
    s_sign: torch.Tensor,
    dual_mv: Optional[torch.Tensor] = None,
) -> tuple[list[str], list[int]]:
    """Identify offending raw observation fields & batch indices when encoded active tensors are non-finite."""
    B = int(cm.shape[0])
    cm_b = cm > 0.5
    mm_b = mm > 0.5
    offending: list[str] = []
    bad_batches: set[int] = set()

    def _as_2d(val: Any, expect_n: int) -> Optional[torch.Tensor]:
        if val is None:
            return None
        t = torch.as_tensor(val, dtype=torch.float32)
        if t.ndim == 0:
            t = t.reshape(1, 1).expand(B, expect_n)
        elif t.ndim == 1:
            if int(t.shape[0]) == expect_n:
                t = t[None].expand(B, expect_n)
            elif int(t.shape[0]) == B:
                t = t[:, None].expand(B, expect_n)
            else:
                return None
        elif t.ndim == 2 and int(t.shape[0]) == B and int(t.shape[1]) == expect_n:
            pass
        else:
            return None
        return t

    ncv, nmv = int(cm.shape[1]), int(mm.shape[1])
    kn_t = _as_2d(obs.get("cv_known"), ncv)
    kn_b = (kn_t > 0.5) if kn_t is not None else torch.ones((B, ncv), dtype=torch.bool)
    kn_fin = torch.isfinite(kn_t) if kn_t is not None else torch.ones((B, ncv), dtype=torch.bool)
    cm_cpu = cm_b.detach().cpu()
    mm_cpu = mm_b.detach().cpu()

    if kn_t is not None:
        bad_kn = (~kn_fin) & cm_cpu
        if bool(bad_kn.any().item()):
            for b_idx, c_idx in bad_kn.nonzero(as_tuple=False).tolist():
                bad_batches.add(int(b_idx))
                offending.append(f"cv_known[{c_idx}]" if B == 1 else f"batch[{b_idx}].cv_known[{c_idx}]")

    for k in ("cv_value", "cv_prev"):
        t = _as_2d(obs.get(k), ncv)
        if t is None:
            continue
        # Only active & known CVs enter (y - tgt) and (y - prev_y)
        bad = (~torch.isfinite(t)) & cm_cpu & kn_b & kn_fin
        if bool(bad.any().item()):
            for b_idx, c_idx in bad.nonzero(as_tuple=False).tolist():
                bad_batches.add(int(b_idx))
                tag = f"{k}[{c_idx}] (cv_known=1)"
                offending.append(tag if B == 1 else f"batch[{b_idx}].{tag}")

    for k in ("cv_target", "cv_prev_target", "cv_lo", "cv_hi", "cv_band", "cv_tol", "cv_age", "cv_priority"):
        t = _as_2d(obs.get(k), ncv)
        if t is None:
            continue
        bad = (~torch.isfinite(t)) & cm_cpu
        if bool(bad.any().item()):
            for b_idx, c_idx in bad.nonzero(as_tuple=False).tolist():
                bad_batches.add(int(b_idx))
                offending.append(f"{k}[{c_idx}]" if B == 1 else f"batch[{b_idx}].{k}[{c_idx}]")

    for k in ("mv_pos", "mv_prev_pos", "mv_lo", "mv_hi", "mv_slew", "gain_sign"):
        t = _as_2d(obs.get(k), nmv)
        if t is None:
            continue
        bad = (~torch.isfinite(t)) & mm_cpu
        if bool(bad.any().item()):
            for b_idx, m_idx in bad.nonzero(as_tuple=False).tolist():
                bad_batches.add(int(b_idx))
                offending.append(f"{k}[{m_idx}]" if B == 1 else f"batch[{b_idx}].{k}[{m_idx}]")

    dt_raw = obs.get("dt")
    if dt_raw is not None:
        dt_t = torch.as_tensor(dt_raw, dtype=torch.float32).reshape(-1)
        if not bool(torch.isfinite(dt_t).all().item()):
            offending.append("dt")
            for bi in range(B):
                if bi < dt_t.numel() and not bool(torch.isfinite(dt_t[bi]).item()):
                    bad_batches.add(bi)
                elif dt_t.numel() == 1:
                    bad_batches.add(bi)

    # Catch any remaining non-finite active encoded tensor entries
    cv_bad = ((~torch.isfinite(cv_f)).any(dim=-1) & cm_b).detach().cpu()
    mv_bad = ((~torch.isfinite(mv_f)).any(dim=-1) & mm_b).detach().cpu()
    pair_mask = cm_b[:, :, None] & mm_b[:, None, :]
    pair_bad = ((~torch.isfinite(pair)) & pair_mask).detach().cpu()
    sign_bad = ((~torch.isfinite(s_sign)) & mm_b).detach().cpu()
    for b_idx in range(B):
        if (
            bool(cv_bad[b_idx].any().item())
            or bool(mv_bad[b_idx].any().item())
            or bool(pair_bad[b_idx].any().item())
            or bool(sign_bad[b_idx].any().item())
            or (dual_mv is not None and bool(((~torch.isfinite(dual_mv[b_idx])) & mm_b[b_idx]).any().item()))
        ):
            bad_batches.add(int(b_idx))
    if not offending:
        if bool(cv_bad.any().item()):
            offending.append("encoded_cv_feat")
        if bool(mv_bad.any().item()):
            offending.append("encoded_mv_feat")
        if bool(pair_bad.any().item()):
            offending.append("pairing")
        if bool(sign_bad.any().item()):
            offending.append("gain_sign")
        if dual_mv is not None and not bool(torch.isfinite(dual_mv).all().item()):
            offending.append("dual_mv")
    return offending, sorted(bad_batches)


def check_encoded_obs_finite(
    obs: Mapping[str, Any],
    cv_f: torch.Tensor,
    mv_f: torch.Tensor,
    pair: torch.Tensor,
    cm: torch.Tensor,
    mm: torch.Tensor,
    s_sign: torch.Tensor,
    dual_mv: Optional[torch.Tensor] = None,
    *,
    ignore_prev_act_cols: bool = False,
) -> None:
    """Raise `NonFiniteObservationError` BEFORE mutating recurrent state if any active feature is non-finite (#386)."""
    cm_b = cm > 0.5
    mm_b = mm > 0.5
    pair_m = cm_b[:, :, None] & mm_b[:, None, :]
    if ignore_prev_act_cols and int(mv_f.shape[-1]) >= 10:
        # When an earlier forward pass with corrupted weights emitted NaN prev_act (strict_output_finite=False,
        # e.g. #278 NaN-checkpoint eligibility audit), still validate all obs-derived MV features while skipping
        # only columns 2 (pa_can) and 9 (act_slip) that depend on internal prev_act.
        obs_mv_cols = [c for c in range(int(mv_f.shape[-1])) if c not in (2, 9)]
        mv_chk = mv_f[..., obs_mv_cols]
    else:
        mv_chk = mv_f
    ok = (
        bool((torch.isfinite(cv_f) | (~cm_b[:, :, None])).all().item())
        and bool((torch.isfinite(mv_chk) | (~mm_b[:, :, None])).all().item())
        and bool((torch.isfinite(pair) | (~pair_m)).all().item())
        and bool((torch.isfinite(s_sign) | (~mm_b)).all().item())
        and (dual_mv is None or bool((torch.isfinite(dual_mv) | (~mm_b)).all().item()))
    )
    if ok:
        return
    offending, bad_batches = _diagnose_nonfinite_obs(obs, cm, mm, cv_f, mv_chk, pair, s_sign, dual_mv)
    raise NonFiniteObservationError(
        "Refused non-finite active observation before stateful forward pass "
        f"(session state preserved); offending fields: {', '.join(offending)}",
        offending_fields=offending,
        bad_batch_indices=bad_batches,
    )


class AIOM2Controller:
    """Zero-leakage public controller wrapper for `AIOM2Net` (deterministic `tanh(mu)` at deploy)."""

    def __init__(
        self,
        net: AIOM2Net,
        device: Optional[torch.device] = None,
        amp: bool = True,
        *,
        max_batch: Optional[int] = None,
        sync_every: int = 16,
        physical_slots: bool = False,
        strict_finite: Optional[bool] = None,
        strict_output_finite: bool = False,
    ) -> None:
        self.net = net
        self.device = device if device is not None else next(net.parameters()).device
        self.amp = bool(amp) and self.device.type == "cuda"
        self.max_batch = max_batch
        self.sync_every = max(0, int(sync_every))
        self.physical_slots = bool(physical_slots)
        # Default True on CPU deployment/tests to prevent NaN-input state poisoning (#386);
        # False by default on CUDA to avoid GPU-CPU syncs in high-throughput bench rollouts
        # (CUDA live services may pass strict_finite=True explicitly).
        self.strict_finite: bool = (self.device.type != "cuda") if strict_finite is None else bool(strict_finite)
        # Optional output guard (kept False by default so dev-val checkpoint audits like #278 can
        # observe NaN weights and mark checkpoints ineligible; SafeControllerSession always blocks
        # non-finite actions before equipment delivery).
        self.strict_output_finite: bool = bool(strict_output_finite)
        self._state: Optional[PolicyStateM2] = None
        self._states: list[Optional[PolicyStateM2]] = []
        self._prev_act: Optional[torch.Tensor] = None
        self._step_cnt: int = 0
        self._units: Optional[str] = None

    def reset(self, spec: Optional[PublicSpec] = None) -> None:
        self._state = None
        self._states = []
        self._prev_act = None
        self._step_cnt = 0
        self._units = getattr(spec, "units", None) if spec is not None else None

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        ref = obs["cv_value"]
        out_dev = ref.device if isinstance(ref, torch.Tensor) else self.device
        eff_units = self._units
        if eff_units is None and isinstance(obs, Mapping) and obs.get("units") in ("physical", "normalized"):
            eff_units = str(obs["units"])
        use_nom = getattr(self.net, "slew_coord_version", SLEW_COORD_CAPPED_V1) == SLEW_COORD_NOMINAL_V2
        cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, pair_is_signed = encode_public_obs_m2_dual(
            obs, self._prev_act, device=self.device, dtype=torch.float32, units=eff_units,
            use_nominal_slew=use_nom,
        )
        unbatched = cv_f.ndim == 2
        if unbatched:
            cv_f, mv_f, pair, cm, mm, s_sign, dual_mv = (
                cv_f[None], mv_f[None], pair[None], cm[None], mm[None], s_sign[None], dual_mv[None]
            )
        if self.strict_finite:
            prev_bad = self._prev_act is not None and not bool(torch.isfinite(self._prev_act).all().item())
            check_encoded_obs_finite(
                obs, cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, ignore_prev_act_cols=prev_bad
            )

        B, ncv = int(cv_f.shape[0]), int(cv_f.shape[1])
        if self.max_batch is not None:
            eff_max_b = max(1, int(self.max_batch))
        elif self.device.type == "cuda":
            eff_max_b = 16 if ncv >= 40 else (32 if ncv >= 20 else 64)
        else:
            eff_max_b = B

        next_state = self._state
        next_states = self._states
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            if B <= eff_max_b:
                mu, _, _, _, _, next_state = self.net.forward_step(
                    cv_f, mv_f, pair, cm, mm, self._state,
                    dual_mv=dual_mv, pair_is_signed=pair_is_signed,
                    canonical_sign=s_sign, force_dual=self.physical_slots,
                )
            else:
                n_chunks = (B + eff_max_b - 1) // eff_max_b
                cur_states = self._states if len(self._states) == n_chunks else [None] * n_chunks
                next_states = [None] * n_chunks
                mus = []
                for ci in range(n_chunks):
                    b0 = ci * eff_max_b
                    b1 = min(b0 + eff_max_b, B)
                    mu_c, _, _, _, _, st_c = self.net.forward_step(
                        cv_f[b0:b1], mv_f[b0:b1], pair[b0:b1], cm[b0:b1], mm[b0:b1], cur_states[ci],
                        dual_mv=dual_mv[b0:b1], pair_is_signed=pair_is_signed,
                        canonical_sign=s_sign[b0:b1], force_dual=self.physical_slots,
                    )
                    next_states[ci] = st_c
                    mus.append(mu_c)
                mu = torch.cat(mus, dim=0)

        a_can = torch.tanh(mu.float()) * mm
        a_pub = a_can * s_sign
        if self.strict_output_finite and not bool(torch.isfinite(a_pub).all().item()):
            raise NonFiniteObservationError(
                "Blocked non-finite controller output before committing session state or sending to actuator",
                offending_fields=("controller_output",),
            )
        if B <= eff_max_b:
            self._state = next_state
        else:
            self._states = next_states
        self._step_cnt += 1
        if self.device.type == "cuda" and self.sync_every > 0 and (self._step_cnt % self.sync_every == 0):
            torch.cuda.synchronize(self.device)
        res = a_pub[0] if unbatched else a_pub
        self._prev_act = res.detach().clone()
        return res.to(out_dev) if res.device != out_dev else res.clone()


# ==============================================================================
# 9. Training-Side ONLY Rich World-Model & 4-Horizon Impulse-Response Heads
# ==============================================================================
class AuxWorldHeadsM2(nn.Module):
    """Training-side ONLY supervision heads (100% discarded at deployment):
      - Pair SysID + Dynamic Impulse Profile (9):
        `[sign_tanh, log_keff, dead_norm, couple_logit, S_4, S_16, S_48, S_128, is_rhp_logit]`
      - CV World-Model / Latent Smith-Predictor + Fault Detector (11):
        `[integ_logit, err_true, dy_true, fut4, fut16, fut48, fut96, fut160, in_flight_eff, dist_eff, is_frozen_logit]`
      - MV Multi-Step Plan + Valve Stick Detector (6):
        `[a_fut_1, a_fut_3, a_fut_8, a_fut_16, a_fut_32, is_stuck_logit]`
    """

    def __init__(self, d: int = 384, d_pair_in: int = 48, d_pair: int = 64) -> None:
        super().__init__()
        self.q_cv = nn.Linear(d, d_pair)
        self.k_mv = nn.Linear(d, d_pair)
        self.pair_mlp = nn.Sequential(nn.Linear(3 * d_pair + d_pair_in, d_pair), nn.SiLU(), nn.Linear(d_pair, 9))
        self.cv_mlp = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 11))
        self.mv_mlp = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 6))

    def forward(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qc = self.q_cv(h_cv)
        km = self.k_mv(h_mv)
        ncv, nmv = qc.shape[-2], km.shape[-2]
        qe = qc.unsqueeze(-2).expand(*qc.shape[:-1], nmv, qc.shape[-1])
        ke = km.unsqueeze(-3).expand(*km.shape[:-2], ncv, nmv, km.shape[-1])
        pair_out = self.pair_mlp(torch.cat((qe, ke, qe * ke, z_pair), dim=-1))
        cv_out = self.cv_mlp(h_cv)
        mv_raw = self.mv_mlp(h_mv)
        mv_out = torch.cat((torch.tanh(mv_raw[..., :5]), mv_raw[..., 5:6]), dim=-1)
        return pair_out, cv_out, mv_out


def _clean_state_dict_m2(sd: Mapping[str, Any]) -> dict[str, Any]:
    return {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in sd.items()}


def save_aio_m2_ckpt(
    path: str,
    policy: AIOM2Net,
    aux: Optional[AuxWorldHeadsM2] = None,
    *,
    policy_ema: Optional[AIOM2Net] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    meta: Optional[dict[str, Any]] = None,
    resume_state: Optional[dict[str, Any]] = None,
) -> None:
    payload: dict[str, Any] = {
        "arch": "aio_m2_omniplan",
        "policy_cfg": policy.config(),
        "policy": _clean_state_dict_m2(policy.state_dict()),
        "meta": meta or {},
    }
    if policy_ema is not None:
        payload["policy_ema"] = _clean_state_dict_m2(policy_ema.state_dict())
    if aux is not None:
        payload["aux"] = _clean_state_dict_m2(aux.state_dict())
    if opt is not None:
        payload["opt"] = opt.state_dict()
    if resume_state is not None:
        payload["resume_state"] = resume_state
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_aio_m2_policy(path: str, device: torch.device | str = "cpu") -> tuple[AIOM2Net, dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["policy_cfg"])
    if "lag_bins" in cfg and cfg["lag_bins"] is not None:
        cfg["lag_bins"] = tuple((int(a), int(b)) for a, b in cfg["lag_bins"])
    if "lags" in cfg and cfg["lags"] is not None:
        cfg["lags"] = tuple(int(x) for x in cfg["lags"])
    if not cfg.get("slew_coord_version"):
        cfg["slew_coord_version"] = SLEW_COORD_CAPPED_V1
    net = AIOM2Net(**cfg).to(device)
    net.load_state_dict(_clean_state_dict_m2(ck["policy"]), strict=True)
    net.eval()
    return net, ck


__all__ = [
    "AIOM2Controller",
    "AIOM2Net",
    "AuxWorldHeadsM2",
    "CF_M2",
    "CascadedEMACache",
    "CascadedMultiScaleMemoryM2",
    "DEFAULT_LAG_BINS_M2",
    "GaplessLagPairMemoryM2",
    "GaplessPairCache",
    "LatentMPCPlannerM2",
    "MF_M2",
    "MF_M3",
    "NeuralPipelineMemoryM2",
    "NonFiniteObservationError",
    "PipeRingCache",
    "PolicyStateM2",
    "SLEW_COORD_CAPPED_V1",
    "SLEW_COORD_NOMINAL_V2",
    "VALID_SLEW_COORD_VERSIONS",
    "check_encoded_obs_finite",
    "clone_expand_policy_state_m2",
    "collapse_dual_mv_tensor",
    "encode_public_obs_m2",
    "encode_public_obs_m2_dual",
    "expand_dual_mv_inputs",
    "flip_mv_feat_m2",
    "load_aio_m2_policy",
    "resolve_lag_bins",
    "save_aio_m2_ckpt",
    "snapshot_policy_state_m2",
]
