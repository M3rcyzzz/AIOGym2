"""Pure end-to-end neural APC architecture (`DenseAPCNet` v2 with `NeuralPairMemory`) plus
training-side privileged modules (`SysIDHeads`, `PrivilegedCVCritic`) for black-box RL on Hflash.

Deployment guarantee:
  - `DenseAPCNet` is ONE standalone pretrained neural network mapping public `Obs` history
    directly to MV move increments `a_t in [-1, 1]^{nmv}` via `DenseAPCController`.
  - Zero PID, zero RLS, zero MPC solver, zero hardcoded Erlang/DeltaNet equations, and zero
    privileged inputs or auxiliary heads exist at deployment.
  - `NeuralPairMemory` is a pure neural multi-lag bilinear cross-correlation + learned
    multi-timescale EMA edge representation `z_pair[i, j]` (100% permutation-equivariant and
    plant-size-agnostic across 12x5, 24x10, 48x20, and external industrial plants).
  - All system-ID heads (`SysIDHeads`) and per-CV decomposed privileged critics
    (`PrivilegedCVCritic`) are strictly training-side only and discarded on export.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hflash.core.linear_kernel import HUBER, huber
from hflash.core.types import ProcessBatch, SimState, StepOut
from hflash.protocol.obs import Obs, PublicSpec

CF_V2 = 20
MF_V2 = 8
PRIV_CV = 26
PRIV_MV = 12
PRIV_EDGE = 6
DEFAULT_LAGS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 96, 128)
DEFAULT_PAIR_LAGS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_ROPE_POS: int = 4096


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs().clamp_max(20.0))


def _to_tensor(val: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(val), device=device, dtype=dtype)


# ==============================================================================
# 1. Exact Unit- & Offset-Invariant Public Observation Encoder (20 CV, 8 MV)
# ==============================================================================
def encode_public_obs(
    obs: Mapping[str, Any],
    prev_act: Optional[torch.Tensor] = None,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    units: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode public `Obs` into canonical direct-acting `(cv_feat, mv_feat, pairing, cv_mask, mv_mask, s_sign)`.

    Supports unbatched `(ncv,)`, batched `(B, ncv)`, or sequence `(B, T, ncv)`.
    - Known negative gain signs (`gain_sign < 0`) are mirrored into the direct-acting frame (`s_sign = -1`).
    - Unknown / blind gain signs (`gain_sign == 0`) keep `s_sign = +1` and `sign_can = 0.0` identically
      in both training and evaluation.
    - Zone-CV tolerance stiffness (`cv_band / cv_tol`, 17x-143x) is explicitly exposed in public
      dimensionless units, eliminating zone stiffness blindness while remaining 100% unit-invariant.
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

    unbatched = y.ndim == 1
    if unbatched:
        y, prev_y, tgt, prev_tgt = y[None], prev_y[None], tgt[None], prev_tgt[None]
        lo, hi, band, tol = lo[None], hi[None], band[None], tol[None]
        cv_mask, is_trk, is_zon, is_dv = cv_mask[None], is_trk[None], is_zon[None], is_dv[None]
        known, age, prio = known[None], age[None], prio[None]
        u, prev_u, u_lo, u_hi, slew = u[None], prev_u[None], u_lo[None], u_hi[None], slew[None]
        mv_mask, pairing, gain_sign = mv_mask[None], pairing[None], gain_sign[None]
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
        cv_bad = ((band - 1.0).abs() > 1e-3) & cv_act
        is_norm_row = (~mv_bad.any(dim=-1)) & (~cv_bad.any(dim=-1))
        age_steps = torch.where(is_norm_row.unsqueeze(-1), age, age / dt_cv)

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
            ),
            dim=-1,
        )
        * cv_mask[..., None]
    )

    # Canonical direct-acting MV encoding (exact mirror for gain_sign < 0; 0 stays 0 for blind)
    s_sign = torch.where(gain_sign < -0.5, -torch.ones_like(gain_sign), torch.ones_like(gain_sign))
    span = (u_hi - u_lo).clamp_min(1e-9)
    u_norm = 2.0 * (u - u_lo) / span - 1.0
    du_norm = 2.0 * (u - prev_u) / span
    slew_norm = 2.0 * torch.minimum(slew, span) / span

    u_can = u_norm * s_sign
    du_can = du_norm * s_sign
    if prev_act is None:
        pa_can = torch.zeros_like(u_can)
    else:
        pa = prev_act.to(device=dev, dtype=dtype)
        if unbatched and pa.ndim == 1:
            pa = pa[None]
        pa_can = pa * s_sign

    head_lo = (1.0 + u_can).clamp(0.0, 2.0)
    head_hi = (1.0 - u_can).clamp(0.0, 2.0)
    sign_can = (gain_sign.abs() > 0.5).to(dtype)

    mv_feat = (
        torch.stack(
            (
                u_can,
                symlog(du_can * 4.0),
                pa_can,
                slew_norm,
                head_lo,
                head_hi,
                sign_can,
                mv_mask,
            ),
            dim=-1,
        )
        * mv_mask[..., None]
    )
    pair_clean = pairing * cv_mask[..., :, None] * mv_mask[..., None, :]

    if unbatched:
        return cv_feat[0], mv_feat[0], pair_clean[0], cv_mask[0], mv_mask[0], s_sign[0]
    return cv_feat, mv_feat, pair_clean, cv_mask, mv_mask, s_sign


# ==============================================================================
# 2. Pure Neural Pair-Memory + Spatio-Temporal Backbone (`DenseAPCNet` v2)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _build_rope_tables(dh: int, max_pos: int = MAX_ROPE_POS) -> tuple[torch.Tensor, torch.Tensor]:
    half = dh // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(0, max_pos, dtype=torch.float32)
    ang = pos.unsqueeze(-1) * inv.unsqueeze(0)
    return ang.cos(), ang.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    while cos.ndim < x1.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


@dataclass
class PairCache:
    ema: torch.Tensor  # (B, ncv, nmv, 2 * D_raw) float32
    km_ring: torch.Tensor  # (B, nmv, W_p, L_p, k_p)
    ptr: int
    filled: int


@dataclass
class LayerCache:
    k_ring: torch.Tensor  # (B*N, H, W, dh)
    v_ring: torch.Tensor  # (B*N, H, W, dh)
    k_lag_ring: torch.Tensor  # (B, H, W, N, dh)
    v_lag_ring: torch.Tensor  # (B, H, W, N, dh)
    ptr: int
    filled: int


@dataclass
class PolicyState:
    gru_h: torch.Tensor  # (1, B*N, d)
    pair: Optional[PairCache]
    layers: list[LayerCache]
    step: int


class NeuralPairMemory(nn.Module):
    """Pure neural multi-lag causal cross-correlation + learned multi-timescale EMA edge state.

    Gives every `(CV_i, MV_j)` pair an explicit, permutation-equivariant, size-agnostic memory
    `z_pair[i, j] in R^{d_pair}` spanning lags `1..128` (zero hardcoded RLS/DeltaNet math!).
    `forward_seq` (exact chunked cuBLAS GEMM) and `forward_step` (O(1) ring step) match to <1e-4.
    """

    def __init__(
        self,
        d: int = 256,
        d_pair: int = 32,
        pair_lags: tuple[int, ...] = DEFAULT_PAIR_LAGS,
        k_per_lag: int = 4,
    ) -> None:
        super().__init__()
        self.d = d
        self.d_pair = d_pair
        self.pair_lags = tuple(sorted(set(int(x) for x in pair_lags if int(x) >= 1)))
        self.n_lags = len(self.pair_lags)
        self.max_lag = max(self.pair_lags)
        self.k_p = int(k_per_lag)
        self.d_raw = self.n_lags * self.k_p
        self.c_ema = 2 * self.d_raw

        self.qn = RMSNorm(d)
        self.kn = RMSNorm(d)
        self.q_proj = nn.Linear(d, self.d_raw, bias=False)
        self.k_proj = nn.Linear(d, self.d_raw, bias=False)
        # Pure neural CV excitation/outlier gate (learns automatically to gate out load spikes/bad sensors)
        self.cv_gate = nn.Linear(d, 1)
        nn.init.zeros_(self.cv_gate.weight)
        nn.init.constant_(self.cv_gate.bias, 0.5)

        # Learned 2-timescale decay rates: fast (~0.90, drift tracking) + slow (~0.990, steady blind SysID)
        init_logits = torch.empty(self.c_ema, dtype=torch.float32)
        init_logits[: self.d_raw] = math.log(0.90 / 0.10)
        init_logits[self.d_raw :] = math.log(0.990 / 0.010)
        self.decay_logits = nn.Parameter(init_logits)

        self.out_proj = nn.Sequential(
            nn.Linear(self.c_ema + 1, d_pair),
            RMSNorm(d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, d_pair),
        )
        nn.init.normal_(self.out_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.out_proj[-1].bias)

        # Lightweight low-rank pair-to-node message so MV/CV tokens see live identified couplings immediately
        self.cv_sum = nn.Linear(d, d_pair, bias=False)
        self.mv_sum = nn.Linear(d, d_pair, bias=False)
        self.msg_mv_out = nn.Linear(2 * d_pair, d, bias=False)
        self.msg_cv_out = nn.Linear(d_pair, d, bias=False)
        nn.init.normal_(self.msg_mv_out.weight, std=0.02)
        nn.init.normal_(self.msg_cv_out.weight, std=0.02)

        self.register_buffer("_lag_t", torch.tensor(self.pair_lags, dtype=torch.long), persistent=False)
        self.register_buffer("_lag_ar", torch.arange(self.n_lags, dtype=torch.long), persistent=False)

    def _gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.50, 0.998)

    def _extract_km_prefix(self, cache: PairCache) -> torch.Tensor:
        """Extract chronological last `max_lag` entries from `cache.km_ring` -> `(B, max_lag, nmv, L_p, k_p)`."""
        W_p = self.max_lag + 1
        offsets = torch.arange(self.max_lag, 0, -1, device=cache.km_ring.device, dtype=torch.long)
        slots = (cache.ptr - offsets) % W_p
        # km_ring: (B, nmv, W_p, L_p, k_p) -> select slots -> (B, max_lag, nmv, L_p, k_p)
        pref = cache.km_ring.index_select(2, slots).permute(0, 2, 1, 3, 4)
        valid = (offsets <= cache.filled).to(pref.dtype)[None, :, None, None, None]
        return pref * valid

    def _pack_cache_from_seq(
        self,
        e_final: torch.Tensor,
        k_pad: torch.Tensor,
        prev_filled: int,
        T: int,
    ) -> PairCache:
        """Pack exact `PairCache` at the end of a sequence so chunked continuation matches `forward_step`."""
        B, _, nmv, L_p, k_p = k_pad.shape
        W_p = self.max_lag + 1
        # Chronological last `max_lag` entries sit at k_pad[:, -max_lag:]
        tail = k_pad[:, -self.max_lag :].permute(0, 2, 1, 3, 4).contiguous()  # (B, nmv, max_lag, L_p, k_p)
        ring = tail.new_zeros(B, nmv, W_p, L_p, k_p)
        ring[:, :, : self.max_lag] = tail
        return PairCache(
            ema=e_final.detach(),
            km_ring=ring.detach(),
            ptr=self.max_lag % W_p,
            filled=min(prev_filled + T, self.max_lag),
        )

    def _node_messages(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h_cv: (..., ncv, d), h_mv: (..., nmv, d), z_pair: (..., ncv, nmv, d_pair)
        cv_s = self.cv_sum(h_cv) * cm[..., None]
        mv_s = self.mv_sum(h_mv) * mm[..., None]
        ncv_cnt = cm.sum(dim=-1, keepdim=True).clamp_min(1.0)[..., None]  # (..., 1, 1)
        nmv_cnt = mm.sum(dim=-1, keepdim=True).clamp_min(1.0)[..., None]

        # MV j aggregates pair-weighted CV summaries + mean pair state across active CVs
        m_cv_to_mv = torch.einsum("...ijd,...id->...jd", z_pair, cv_s) / ncv_cnt
        z_mv_mean = (z_pair * cm[..., :, None, None]).sum(dim=-3) / ncv_cnt
        d_mv = self.msg_mv_out(torch.cat((m_cv_to_mv, z_mv_mean), dim=-1)) * mm[..., None]

        # CV i aggregates pair-weighted MV summaries across active MVs
        m_mv_to_cv = torch.einsum("...ijd,...jd->...id", z_pair, mv_s) / nmv_cnt
        d_cv = self.msg_cv_out(m_mv_to_cv) * cm[..., None]
        return d_cv, d_mv

    def forward_seq(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        pair_pub: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        *,
        pair_state0: Optional[PairCache] = None,
        ema_block: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, PairCache]:
        """Exact parallel `(B, T)` pair-memory forward returning `(z_pair, d_cv, d_mv, end_cache)`."""
        B, T, ncv, _ = h_cv.shape
        nmv = h_mv.shape[2]
        dev = h_cv.device
        dt = h_cv.dtype

        qn_c = self.qn(h_cv)
        q = torch.tanh(self.q_proj(qn_c)).reshape(B, T, ncv, self.n_lags, self.k_p)
        g_cv = torch.sigmoid(self.cv_gate(qn_c)).reshape(B, T, ncv, 1, 1)
        q_g = (q * g_cv) * cm[..., None, None]

        k = torch.tanh(self.k_proj(self.kn(h_mv))).reshape(B, T, nmv, self.n_lags, self.k_p) * mm[..., None, None]

        if pair_state0 is not None:
            km_pref = self._extract_km_prefix(pair_state0).to(device=dev, dtype=k.dtype)
            e_carry = pair_state0.ema.to(device=dev, dtype=torch.float32)
            prev_filled = pair_state0.filled
        else:
            km_pref = k.new_zeros(B, self.max_lag, nmv, self.n_lags, self.k_p)
            e_carry = torch.zeros(B, ncv, nmv, self.c_ema, device=dev, dtype=torch.float32)
            prev_filled = 0

        k_pad = torch.cat((km_pref, k), dim=1)  # (B, T + max_lag, nmv, L_p, k_p)
        t_idx = torch.arange(T, device=dev, dtype=torch.long)[:, None] + self.max_lag - self._lag_t[None, :]  # (T, L_p)
        k_pad_t = k_pad.permute(0, 3, 1, 2, 4)  # (B, L_p, T + max_lag, nmv, k_p)
        idx_exp = t_idx.transpose(0, 1)[None, :, :, None, None].expand(B, self.n_lags, T, nmv, self.k_p)
        k_lag = torch.gather(k_pad_t, 2, idx_exp).permute(0, 2, 3, 1, 4)  # (B, T, nmv, L_p, k_p)

        # Pairwise lag outer-product feature psi: (B, T, ncv, nmv, D_raw)
        psi = (q_g.unsqueeze(3) * k_lag.unsqueeze(2)).reshape(B, T, ncv, nmv, self.d_raw).float()
        pair_m = (cm[..., :, None] * mm[..., None, :]).float()
        psi = psi * pair_m[..., None]

        # Exact multi-timescale causal EMA in FP32 via chunked batched cuBLAS GEMM
        gam = self._gammas()  # (C,) float32
        one_m_g = 1.0 - gam
        C = self.c_ema
        N_p = B * ncv * nmv

        e_chunks: list[torch.Tensor] = []
        e_c = e_carry.reshape(N_p, C).transpose(0, 1).contiguous()  # (C, N_p)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                s1 = min(s0 + ema_block, T)
                Lc = s1 - s0
                u_s = psi[:, s0:s1]  # (B, Lc, ncv, nmv, D_raw)
                u_2 = torch.cat((u_s, u_s), dim=-1)  # (B, Lc, ncv, nmv, C)
                # (C, N_p, Lc)
                u_mat = u_2.permute(4, 0, 2, 3, 1).reshape(C, N_p, Lc)

                ar = torch.arange(Lc, device=dev, dtype=torch.long)
                diff = ar[:, None] - ar[None, :]  # (Lc, Lc), >=0 on lower triangle
                causal = diff >= 0
                d_clamped = diff.clamp_min(0).float()
                # M[c, t, s] = (1 - gam[c]) * gam[c]^(t - s) for t >= s else 0
                M = (gam[:, None, None] ** d_clamped[None, :, :]) * one_m_g[:, None, None]
                M = M.masked_fill(~causal[None, :, :], 0.0)
                P_car = gam[:, None] ** (ar.float() + 1.0)[None, :]  # (C, Lc)

                # e_mat[c, p, t] = sum_{s<=t} u_mat[c, p, s] * M[c, t, s] + e_c[c, p] * P_car[c, t]
                e_mat = torch.bmm(u_mat, M.transpose(1, 2)) + e_c.unsqueeze(-1) * P_car.unsqueeze(1)
                e_c = e_mat[:, :, -1]
                e_chunks.append(e_mat.reshape(C, B, ncv, nmv, Lc).permute(1, 4, 2, 3, 0))

        e_seq = torch.cat(e_chunks, dim=1)  # (B, T, ncv, nmv, C) float32
        e_final = e_c.transpose(0, 1).reshape(B, ncv, nmv, C)
        end_cache = self._pack_cache_from_seq(e_final, k_pad, prev_filled, T)

        z_in = torch.cat((e_seq.to(dt), pair_pub.to(dt).unsqueeze(-1)), dim=-1)
        z_pair = self.out_proj(z_in) * (cm[..., :, None] * mm[..., None, :])[..., None]
        d_cv, d_mv = self._node_messages(h_cv, h_mv, z_pair, cm, mm)
        return z_pair, d_cv, d_mv, end_cache

    def forward_step(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        pair_pub: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        cache: Optional[PairCache],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, PairCache]:
        """Exact O(1) single-step pair-memory forward (`h_cv: (B, 1, ncv, d)`), bit-compatible with `forward_seq`."""
        B, _, ncv, _ = h_cv.shape
        nmv = h_mv.shape[2]
        dev = h_cv.device
        dt = h_cv.dtype
        W_p = self.max_lag + 1

        if cache is None:
            cache = PairCache(
                ema=torch.zeros(B, ncv, nmv, self.c_ema, device=dev, dtype=torch.float32),
                km_ring=h_mv.new_zeros(B, nmv, W_p, self.n_lags, self.k_p),
                ptr=0,
                filled=0,
            )

        qn_c = self.qn(h_cv[:, 0])
        q = torch.tanh(self.q_proj(qn_c)).reshape(B, ncv, self.n_lags, self.k_p)
        g_cv = torch.sigmoid(self.cv_gate(qn_c)).reshape(B, ncv, 1, 1)
        q_g = (q * g_cv) * cm[:, 0, :, None, None]

        k_cur = torch.tanh(self.k_proj(self.kn(h_mv[:, 0]))).reshape(B, nmv, self.n_lags, self.k_p) * mm[:, 0, :, None, None]

        # Gather valid past k lags purely on GPU (zero CPU->GPU sync!)
        ptr = cache.ptr
        slots = (ptr - self._lag_t) % W_p  # (L_p,)
        valid = (self._lag_t <= cache.filled).to(k_cur.dtype)  # (L_p,)
        # km_ring: (B, nmv, W_p, L_p, k_p) -> gather (slot_l, l) for each lag l -> (B, nmv, L_p, k_p)
        k_lag = cache.km_ring[:, :, slots, self._lag_ar, :] * valid[None, None, :, None]

        # Store current k into ring AFTER reading past lags
        cache.km_ring[:, :, ptr] = k_cur
        cache.ptr = (ptr + 1) % W_p
        cache.filled = min(cache.filled + 1, self.max_lag)

        psi = (q_g.unsqueeze(2) * k_lag.unsqueeze(1)).reshape(B, ncv, nmv, self.d_raw).float()
        pair_m = (cm[:, 0, :, None] * mm[:, 0, None, :]).float()
        psi = psi * pair_m[..., None]

        gam = self._gammas()
        u_step = torch.cat((psi, psi), dim=-1)
        cache.ema = gam * cache.ema + (1.0 - gam) * u_step

        z_in = torch.cat((cache.ema.to(dt), pair_pub[:, 0].to(dt).unsqueeze(-1)), dim=-1)
        z_pair_0 = self.out_proj(z_in) * (cm[:, 0, :, None] * mm[:, 0, None, :])[..., None]
        z_pair = z_pair_0.unsqueeze(1)
        d_cv, d_mv = self._node_messages(h_cv, h_mv, z_pair, cm, mm)
        return z_pair, d_cv, d_mv, cache


class SpatioTemporalBlock(nn.Module):
    """One pure neural block: Causal Time Attn (w=256) -> Multi-Lag Cross-Channel Attn (1..128) ->
    Pair-Memory-Guided Same-Step Spatial Attn -> SwiGLU FFN."""

    def __init__(
        self,
        d: int,
        n_heads: int,
        d_pair: int = 32,
        window: int = 256,
        lags: tuple[int, ...] = DEFAULT_LAGS,
    ) -> None:
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.h = n_heads
        self.dh = d // n_heads
        self.d_pair = d_pair
        self.window = window
        self.lags = tuple(lags)

        # 1. Per-token causal temporal attention (w=256)
        self.n_t = RMSNorm(d)
        self.qkv_t = nn.Linear(d, 3 * d, bias=False)
        self.qn_t = RMSNorm(self.dh)
        self.kn_t = RMSNorm(self.dh)
        self.out_t = nn.Linear(d, d, bias=False)

        # 2. Multi-lag cross-channel attention (lags 1..128)
        self.n_l = RMSNorm(d)
        self.q_l = nn.Linear(d, d, bias=False)
        self.kv_l = nn.Linear(d, 2 * d, bias=False)
        self.qn_l = RMSNorm(self.dh)
        self.kn_l = RMSNorm(self.dh)
        self.lag_bias = nn.Parameter(torch.zeros(n_heads, len(self.lags)))
        self.lag_pair_bias = nn.Parameter(torch.zeros(n_heads, len(self.lags)))
        self.out_l = nn.Linear(d, d, bias=False)

        # 3. Same-step spatial all-channel attention (guided by live `z_pair` + `pair_pub`)
        self.n_s = RMSNorm(d)
        self.qkv_s = nn.Linear(d, 3 * d, bias=False)
        self.qn_s = RMSNorm(self.dh)
        self.kn_s = RMSNorm(self.dh)
        self.pair_bias = nn.Parameter(torch.zeros(n_heads))
        self.z_edge_bias = nn.Linear(d_pair, n_heads, bias=False)
        nn.init.normal_(self.z_edge_bias.weight, std=0.02)
        self.out_s = nn.Linear(d, d, bias=False)

        # 4. SwiGLU FFN
        self.n_f = RMSNorm(d)
        ff = int(round(d * 8 / 3 / 32) * 32)
        self.w12 = nn.Linear(d, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

        for lin in (self.out_t, self.out_l, self.out_s, self.w3):
            nn.init.normal_(lin.weight, std=0.02 / math.sqrt(6.0))

        # Pre-registered GPU buffers eliminate ALL CPU->GPU syncs inside `forward_step`!
        cos_t, sin_t = _build_rope_tables(self.dh, MAX_ROPE_POS)
        self.register_buffer("_rope_cos", cos_t, persistent=False)
        self.register_buffer("_rope_sin", sin_t, persistent=False)
        self.register_buffer("_lag_t", torch.tensor(self.lags, dtype=torch.long), persistent=False)

    def _spatial_and_ffn(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        ncv: int,
    ) -> torch.Tensor:
        # x: (B, T, N, d), z_pair: (B, T, ncv, nmv, d_pair)
        B, T, N, d = x.shape
        h, dh = self.h, self.dh
        bt = B * T
        q, k, v = self.qkv_s(self.n_s(x)).reshape(bt, N, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn_s(q), self.kn_s(k)

        on_k = (on.reshape(bt, N) > 0.5)[:, None, None, :]  # (bt, 1, 1, N)
        bias = pair_sym.reshape(bt, 1, N, N).to(q.dtype) * self.pair_bias.to(q.dtype)[None, :, None, None]

        # Inject dynamic NeuralPairMemory edge bias symmetrically on CV<->MV blocks
        zb = self.z_edge_bias(z_pair).to(q.dtype).reshape(bt, ncv, N - ncv, h).permute(0, 3, 1, 2)  # (bt, h, ncv, nmv)
        bias = bias.clone()
        bias[:, :, :ncv, ncv:] = bias[:, :, :ncv, ncv:] + zb
        bias[:, :, ncv:, :ncv] = bias[:, :, ncv:, :ncv] + zb.transpose(-1, -2)

        bias = bias.masked_fill(~on_k, -1e4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = y.transpose(1, 2).reshape(B, T, N, d)
        x = x + self.out_s(y) * on[..., None]

        u, g = self.w12(self.n_f(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u) * on[..., None]
        return x

    def forward_seq(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        ncv: int,
        *,
        t_offset: int = 0,
    ) -> torch.Tensor:
        """Full sequence forward `(B, T, N, d)` with exact causal temporal + lag-1..128 + pair-guided spatial attn."""
        B, T, N, d = x.shape
        h, dh = self.h, self.dh

        # 1. Per-token causal temporal attention
        xt = self.n_t(x).transpose(1, 2).reshape(B * N, T, d)
        q, k, v = self.qkv_t(xt).reshape(B * N, T, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn_t(q), self.kn_t(k)
        cos = self._rope_cos[t_offset : t_offset + T].to(q.dtype)
        sin = self._rope_sin[t_offset : t_offset + T].to(q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

        if T <= self.window:
            yt = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            ti = torch.arange(T, device=x.device)
            diff = ti[:, None] - ti[None, :]
            cmask = (diff >= 0) & (diff < self.window)
            yt = F.scaled_dot_product_attention(q, k, v, attn_mask=cmask)
        yt = yt.transpose(1, 2).reshape(B, N, T, d).transpose(1, 2)
        x = x + self.out_t(yt) * on[..., None]

        # 2. Multi-lag cross-channel attention (lags 1..128)
        xl = self.n_l(x)
        ql = self.qn_l(self.q_l(xl).reshape(B, T, N, h, dh)).permute(0, 1, 3, 2, 4)
        kl, vl = self.kv_l(xl).reshape(B, T, N, 2, h, dh).permute(3, 0, 1, 4, 2, 5).unbind(0)
        kl = self.kn_l(kl)

        L = len(self.lags)
        max_lag = self.lags[-1]
        kl_pad = F.pad(kl, (0, 0, 0, 0, 0, 0, max_lag, 0))
        vl_pad = F.pad(vl, (0, 0, 0, 0, 0, 0, max_lag, 0))
        on_pad = F.pad(on, (0, 0, max_lag, 0))

        t_idx = torch.arange(T, device=x.device)[:, None] + max_lag - self._lag_t[None, :]
        kl_g = kl_pad[:, t_idx].permute(0, 1, 3, 2, 4, 5).reshape(B * T, h, L * N, dh)
        vl_g = vl_pad[:, t_idx].permute(0, 1, 3, 2, 4, 5).reshape(B * T, h, L * N, dh)
        on_g = (on_pad[:, t_idx] > 0.5).reshape(B * T, 1, 1, L * N)

        ql_bt = ql.reshape(B * T, h, N, dh)
        dt_q = ql_bt.dtype
        lb = self.lag_bias.to(dt_q)[None, :, None, :, None]
        pb = pair_sym.to(dt_q).reshape(B * T, 1, N, 1, N) * self.lag_pair_bias.to(dt_q)[None, :, None, :, None]
        abias = (lb + pb).reshape(B * T, h, N, L * N)
        has_any = on_g.any(dim=-1, keepdim=True)
        safe_mask = on_g | (~has_any)
        abias = abias.masked_fill(~safe_mask, -1e4)
        yl = F.scaled_dot_product_attention(ql_bt, kl_g, vl_g, attn_mask=abias)
        yl = yl.transpose(1, 2).reshape(B, T, N, d)
        yl = yl * has_any.reshape(B, T, 1, 1).to(yl.dtype)
        x = x + self.out_l(yl) * on[..., None]

        return self._spatial_and_ffn(x, on, pair_sym, z_pair, ncv)

    def forward_step(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        ncv: int,
        cache: Optional[LayerCache],
        step: int,
    ) -> tuple[torch.Tensor, LayerCache]:
        """Exact O(W) single-step cached forward with ZERO CPU->GPU syncs."""
        B, _, N, d = x.shape
        h, dh, W = self.h, self.dh, self.window

        # 1. Per-token causal temporal attention with ring KV cache (zero H2D sync RoPE lookup)
        xt = self.n_t(x).reshape(B * N, 1, d)
        q, k, v = self.qkv_t(xt).reshape(B * N, 1, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn_t(q), self.kn_t(k)

        if cache is None:
            cache = LayerCache(
                k_ring=torch.zeros(B * N, h, W, dh, device=x.device, dtype=q.dtype),
                v_ring=torch.zeros(B * N, h, W, dh, device=x.device, dtype=q.dtype),
                k_lag_ring=torch.zeros(B, h, W, N, dh, device=x.device, dtype=q.dtype),
                v_lag_ring=torch.zeros(B, h, W, N, dh, device=x.device, dtype=q.dtype),
                ptr=0,
                filled=0,
            )
        s_clamped = step if step < MAX_ROPE_POS else (step % MAX_ROPE_POS)
        cos = self._rope_cos[s_clamped : s_clamped + 1].to(q.dtype)
        sin = self._rope_sin[s_clamped : s_clamped + 1].to(q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

        ptr = cache.ptr
        cache.k_ring[:, :, ptr] = k[:, :, 0]
        cache.v_ring[:, :, ptr] = v[:, :, 0]
        filled = min(cache.filled + 1, W)

        if filled < W:
            k_att = cache.k_ring[:, :, :filled]
            v_att = cache.v_ring[:, :, :filled]
        else:
            k_att = cache.k_ring
            v_att = cache.v_ring
        yt = F.scaled_dot_product_attention(q, k_att, v_att)
        yt = yt.transpose(1, 2).reshape(B, N, 1, d).transpose(1, 2)
        x = x + self.out_t(yt) * on[..., None]

        # 2. Multi-lag cross-channel attention using ring buffer (100% GPU indexing)
        xl = self.n_l(x)
        ql = self.qn_l(self.q_l(xl).reshape(B, 1, N, h, dh)).permute(0, 1, 3, 2, 4)[:, 0]
        kl, vl = self.kv_l(xl).reshape(B, 1, N, 2, h, dh).permute(3, 0, 1, 4, 2, 5).unbind(0)
        kl = self.kn_l(kl)[:, 0]
        vl = vl[:, 0]

        L = len(self.lags)
        if filled > self.lags[0]:
            idx_t = (ptr - self._lag_t) % W
            ok_t = self._lag_t < filled
            kl_g = cache.k_lag_ring.index_select(2, idx_t).reshape(B, h, L * N, dh)
            vl_g = cache.v_lag_ring.index_select(2, idx_t).reshape(B, h, L * N, dh)
            on_l = (on[:, 0] > 0.5)[:, None, None, :]
            valid_g = (ok_t[None, None, :, None] & on_l.unsqueeze(2)).reshape(B, 1, 1, L * N)
            dt_q = ql.dtype
            lb = self.lag_bias.to(dt_q)[None, :, None, :, None].expand(B, h, N, L, N)
            pb = pair_sym[:, 0, None, :, None, :].to(dt_q) * self.lag_pair_bias.to(dt_q)[None, :, None, :, None]
            abias = (lb + pb).reshape(B, h, N, L * N).masked_fill(~valid_g, -1e4)
            yl = F.scaled_dot_product_attention(ql, kl_g, vl_g, attn_mask=abias)
            yl = yl.transpose(1, 2).reshape(B, 1, N, d)
            x = x + self.out_l(yl) * on[..., None]

        cache.k_lag_ring[:, :, ptr] = kl
        cache.v_lag_ring[:, :, ptr] = vl
        cache.ptr = (ptr + 1) % W
        cache.filled = filled

        x = self._spatial_and_ffn(x, on, pair_sym, z_pair, ncv)
        return x, cache


class DenseAPCNet(nn.Module):
    """Standalone pure end-to-end neural APC policy (~9.2M params at d=256, L=6).

    Combines a per-token learned GRU (infinite horizon for slow integrating levels),
    a pure neural multi-lag `NeuralPairMemory` (`z_pair[i, j]` across lags 1..128), and
    6 layers of Causal Temporal (w=256) + Multi-Lag (1..128) + Pair-Guided Spatial Transformer blocks.
    """

    def __init__(
        self,
        d: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_pair: int = 32,
        window: int = 256,
        lags: tuple[int, ...] = DEFAULT_LAGS,
        pair_lags: Optional[tuple[int, ...]] = None,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_pair = d_pair
        self.window = window
        self.lags = tuple(lags)
        self.pair_lags = tuple(pair_lags) if pair_lags is not None else tuple(
            x for x in DEFAULT_PAIR_LAGS if x <= max(self.lags)
        )
        if not self.pair_lags:
            self.pair_lags = self.lags

        self.cv_enc = nn.Sequential(nn.Linear(CF_V2, d), nn.SiLU(), nn.Linear(d, d))
        self.mv_enc = nn.Sequential(nn.Linear(MF_V2, d), nn.SiLU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)

        # Pure learned per-token GRU front-end (infinite horizon memory)
        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02)

        # Pure neural multi-lag pairwise correlation memory (zero hardcoded RLS equations!)
        self.pair_mem = NeuralPairMemory(d=d, d_pair=d_pair, pair_lags=self.pair_lags)

        self.blocks = nn.ModuleList(
            [
                SpatioTemporalBlock(d, n_heads, d_pair=d_pair, window=window, lags=self.lags)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d)

        # Direct deterministic policy head (a = tanh(mu) * mv_mask)
        self.mu_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.mu_head[-1].weight)
        nn.init.zeros_(self.mu_head[-1].bias)

    @staticmethod
    def _build_pair_sym(pairing: torch.Tensor) -> torch.Tensor:
        lead = pairing.shape[:-2]
        ncv, nmv = pairing.shape[-2], pairing.shape[-1]
        N = ncv + nmv
        ps = pairing.new_zeros(*lead, N, N)
        ps[..., :ncv, ncv:] = pairing
        ps[..., ncv:, :ncv] = pairing.transpose(-1, -2)
        return ps

    def _embed(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hc = self.cv_enc(cv_feat) + self.type_emb[0]
        hm = self.mv_enc(mv_feat) + self.type_emb[1]
        x = torch.cat((hc, hm), dim=-2)
        on = torch.cat((cv_mask, mv_mask), dim=-1)
        return x * on[..., None], on

    def forward_seq(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        pair_state0: Optional[PairCache] = None,
        t_offset: int = 0,
        grad_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PairCache]:
        """Full sequence forward `(B, T, ...)` -> `(mu, h_cv, h_mv, z_pair, gru_hn, pair_end)`."""
        B, T, ncv, _ = cv_feat.shape
        nmv = mv_feat.shape[2]
        N = ncv + nmv
        x, on = self._embed(cv_feat, mv_feat, cv_mask, mv_mask)

        # Per-token GRU across time (float32 safe under AMP)
        xg = self.gru_norm(x).transpose(1, 2).reshape(B * N, T, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, gru_hn = self.gru(xg.float(), gru_h0.float() if gru_h0 is not None else None)
        g_out = g_out.to(x.dtype).reshape(B, N, T, self.d).transpose(1, 2)
        x = x + self.gru_out(g_out) * on[..., None]

        # Pure neural multi-lag pair memory + immediate pair-to-node message
        z_pair, d_cv, d_mv, pair_end = self.pair_mem.forward_seq(
            x[:, :, :ncv], x[:, :, ncv:], pairing, cv_mask, mv_mask, pair_state0=pair_state0
        )
        x = x + torch.cat((d_cv, d_mv), dim=2)

        pair_sym = self._build_pair_sym(pairing)
        use_ckpt = bool(grad_ckpt) and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    lambda x_, on_, ps_, zp_: blk.forward_seq(x_, on_, ps_, zp_, ncv, t_offset=t_offset),
                    x,
                    on,
                    pair_sym,
                    z_pair,
                    use_reentrant=False,
                )
            else:
                x = blk.forward_seq(x, on, pair_sym, z_pair, ncv, t_offset=t_offset)

        x = self.final_norm(x) * on[..., None]
        h_cv = x[:, :, :ncv]
        h_mv = x[:, :, ncv:]
        mu = self.mu_head(h_mv)[..., 0] * mv_mask
        return mu, h_cv, h_mv, z_pair, gru_hn, pair_end

    def forward_step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state: Optional[PolicyState] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PolicyState]:
        """Exact O(W) single-step rollout forward `(B, ncv, ...)` -> `(mu, h_cv, h_mv, z_pair, new_state)`."""
        B, ncv, _ = cv_feat.shape
        nmv = mv_feat.shape[1]
        N = ncv + nmv
        x, on = self._embed(cv_feat[:, None], mv_feat[:, None], cv_mask[:, None], mv_mask[:, None])

        if state is None:
            gru_h0 = x.new_zeros(1, B * N, self.d, dtype=torch.float32)
            pair_cache: Optional[PairCache] = None
            layer_caches: list[Optional[LayerCache]] = [None] * self.n_layers
            step = 0
        else:
            gru_h0 = state.gru_h
            pair_cache = state.pair
            layer_caches = list(state.layers)
            step = state.step

        xg = self.gru_norm(x).reshape(B * N, 1, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, gru_hn = self.gru(xg.float(), gru_h0.float())
        g_out = g_out.to(x.dtype).reshape(B, 1, N, self.d)
        x = x + self.gru_out(g_out) * on[..., None]

        z_pair, d_cv, d_mv, pair_next = self.pair_mem.forward_step(
            x[:, :, :ncv], x[:, :, ncv:], pairing[:, None], cv_mask[:, None], mv_mask[:, None], pair_cache
        )
        x = x + torch.cat((d_cv, d_mv), dim=2)

        pair_sym = self._build_pair_sym(pairing[:, None])
        new_caches: list[LayerCache] = []
        for blk, lc in zip(self.blocks, layer_caches):
            x, nlc = blk.forward_step(x, on, pair_sym, z_pair, ncv, lc, step)
            new_caches.append(nlc)

        x = self.final_norm(x) * on[..., None]
        h_cv = x[:, 0, :ncv]
        h_mv = x[:, 0, ncv:]
        mu = self.mu_head(h_mv)[..., 0] * mv_mask
        return (
            mu,
            h_cv,
            h_mv,
            z_pair[:, 0],
            PolicyState(gru_h=gru_hn, pair=pair_next, layers=new_caches, step=step + 1),
        )

    def config(self) -> dict[str, Any]:
        return {
            "d": self.d,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_pair": self.d_pair,
            "window": self.window,
            "lags": list(self.lags),
            "pair_lags": list(self.pair_lags),
        }


# ==============================================================================
# 3. Standalone Deployment Controller (compatible with `hflash.bench.runner`)
# ==============================================================================
class DenseAPCController:
    """Zero-leakage public controller wrapper for `DenseAPCNet` (runs on `PublicRunner` / AIOGym Bench)."""

    def __init__(
        self,
        net: DenseAPCNet,
        device: Optional[torch.device] = None,
        amp: bool = True,
        *,
        max_batch: Optional[int] = None,
        sync_every: int = 16,
    ) -> None:
        self.net = net
        self.device = device if device is not None else next(net.parameters()).device
        self.amp = bool(amp) and self.device.type == "cuda"
        self.max_batch = max_batch
        self.sync_every = max(0, int(sync_every))
        self._state: Optional[PolicyState] = None
        self._states: list[Optional[PolicyState]] = []
        self._prev_act: Optional[torch.Tensor] = None
        self._step_cnt: int = 0
        self._units: Optional[str] = None

    def reset(self, spec: PublicSpec) -> None:
        self._state = None
        self._states = []
        self._prev_act = None
        self._step_cnt = 0
        self._units = getattr(spec, "units", None)

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        ref = obs["cv_value"]
        out_dev = ref.device if isinstance(ref, torch.Tensor) else self.device
        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs(
            obs, self._prev_act, device=self.device, dtype=torch.float32, units=self._units
        )
        unbatched = cv_f.ndim == 2
        if unbatched:
            cv_f, mv_f, pair, cm, mm, s_sign = (
                cv_f[None],
                mv_f[None],
                pair[None],
                cm[None],
                mm[None],
                s_sign[None],
            )
        B, ncv = int(cv_f.shape[0]), int(cv_f.shape[1])
        if self.max_batch is not None:
            eff_max_b = max(1, int(self.max_batch))
        elif self.device.type == "cuda":
            eff_max_b = 4 if ncv >= 40 else (8 if ncv >= 20 else 16)
        else:
            eff_max_b = B

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            if B <= eff_max_b:
                mu, _, _, _, self._state = self.net.forward_step(cv_f, mv_f, pair, cm, mm, self._state)
            else:
                n_chunks = (B + eff_max_b - 1) // eff_max_b
                if len(self._states) != n_chunks:
                    self._states = [None] * n_chunks
                mus = []
                for ci in range(n_chunks):
                    b0 = ci * eff_max_b
                    b1 = min(b0 + eff_max_b, B)
                    mu_c, _, _, _, st_c = self.net.forward_step(
                        cv_f[b0:b1], mv_f[b0:b1], pair[b0:b1], cm[b0:b1], mm[b0:b1], self._states[ci]
                    )
                    self._states[ci] = st_c
                    mus.append(mu_c)
                mu = torch.cat(mus, dim=0)
        self._step_cnt += 1
        if self.device.type == "cuda" and self.sync_every > 0 and (self._step_cnt % self.sync_every == 0):
            torch.cuda.synchronize(self.device)
        a_can = torch.tanh(mu.float()) * mm
        a_pub = a_can * s_sign
        res = a_pub[0] if unbatched else a_pub
        self._prev_act = res.detach().clone()
        return res.to(out_dev) if res.device != out_dev else res.clone()


# ==============================================================================
# 4. Training-Side ONLY: In-Context System-ID Auxiliary Heads
# ==============================================================================
class SysIDHeads(nn.Module):
    """Supervises the policy Transformer's tokens + `NeuralPairMemory` (`z_pair`) to infer plant
    gains, signs, dead-time, integrators, denoised drift, and multi-horizon dynamics from public
    history alone. Discarded completely at deployment."""

    def __init__(self, d: int = 256, d_pair_in: int = 32, d_pair: int = 64) -> None:
        super().__init__()
        self.q_cv = nn.Linear(d, d_pair)
        self.k_mv = nn.Linear(d, d_pair)
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * d_pair + d_pair_in, d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, 4),  # [sign_tanh, log_keff, dead_norm, couple_logit]
        )
        self.cv_mlp = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 5),  # [integ_logit, err_true, dy_true, fut_4, fut_16]
        )

    def forward(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qc = self.q_cv(h_cv)
        km = self.k_mv(h_mv)
        ncv, nmv = qc.shape[-2], km.shape[-2]
        qe = qc.unsqueeze(-2).expand(*qc.shape[:-1], nmv, qc.shape[-1])
        ke = km.unsqueeze(-3).expand(*km.shape[:-2], ncv, nmv, km.shape[-1])
        pf = torch.cat((qe, ke, qe * ke, z_pair), dim=-1)
        pair_out = self.pair_mlp(pf)
        cv_out = self.cv_mlp(h_cv)
        return pair_out, cv_out


# ==============================================================================
# 5. Training-Side ONLY: Per-CV Decomposed Privileged Twin Critic `Q_i(p_t, b_t, a_t)`
# ==============================================================================
class _PrivCriticBranch(nn.Module):
    """Single branch of the Per-CV Decomposed Privileged Critic.

    Receives exact training-side Markov physics `(p_cv, p_mv, p_edge)`, live action `a_prop`,
    and student belief `(b_cv, b_mv)` STRICTLY on blind (`told == 0`) states — so on told states
    `Q(p_t, a_t)` is 100% Markov with zero branch-0 belief corruption in CRN counterfactuals.
    """

    def __init__(self, d_pol: int = 256, d_q: int = 192, n_heads: int = 6, n_layers: int = 3) -> None:
        super().__init__()
        if d_q <= 0 or n_heads <= 0 or d_q % n_heads:
            raise ValueError(f"Critic width d_q={d_q} must be positive and divisible by n_heads={n_heads}")
        self.d_q = d_q
        self.h = n_heads
        self.dh = d_q // n_heads

        self.cv_in = nn.Sequential(nn.Linear(PRIV_CV + 5 + 64, d_q), nn.LayerNorm(d_q), nn.SiLU(), nn.Linear(d_q, d_q))
        self.mv_in = nn.Sequential(nn.Linear(PRIV_MV + 64, d_q), nn.LayerNorm(d_q), nn.SiLU(), nn.Linear(d_q, d_q))
        self.b_cv_proj = nn.Linear(d_pol, 64)
        self.b_mv_proj = nn.Linear(d_pol, 64)
        self.edge_bias = nn.Sequential(nn.Linear(PRIV_EDGE, 32), nn.SiLU(), nn.Linear(32, n_heads))

        self.norms1 = nn.ModuleList([nn.LayerNorm(d_q) for _ in range(n_layers)])
        self.qkvs = nn.ModuleList([nn.Linear(d_q, 3 * d_q, bias=False) for _ in range(n_layers)])
        self.outs = nn.ModuleList([nn.Linear(d_q, d_q) for _ in range(n_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_q) for _ in range(n_layers)])
        self.ffns = nn.ModuleList(
            [nn.Sequential(nn.Linear(d_q, 2 * d_q), nn.SiLU(), nn.Linear(2 * d_q, d_q)) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_q)
        self.cv_q_head = nn.Sequential(nn.Linear(d_q, d_q // 2), nn.SiLU(), nn.Linear(d_q // 2, 1))
        self.mv_q_head = nn.Sequential(nn.Linear(d_q, d_q // 2), nn.SiLU(), nn.Linear(d_q // 2, 1))

    def forward(
        self,
        p_cv: torch.Tensor,
        p_mv_base: torch.Tensor,
        p_edge: torch.Tensor,
        k_eff_raw: torch.Tensor,
        dead_fast_mask: torch.Tensor,
        b_cv: torch.Tensor,
        b_mv: torch.Tensor,
        a_prop: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, ncv, _ = p_cv.shape
        nmv = p_mv_base.shape[1]
        N = ncv + nmv

        a_m = a_prop * mv_mask
        dy_all = (k_eff_raw * a_m[:, None, :]).sum(dim=-1)
        dy_fast = (k_eff_raw * dead_fast_mask * a_m[:, None, :]).sum(dim=-1)
        err_now = symexp(p_cv[..., 0])
        vlo_now = symexp(p_cv[..., 2])
        vhi_now = symexp(p_cv[..., 3])
        act_cv_proj = torch.stack(
            (
                symlog(dy_all),
                symlog(dy_fast),
                symlog(err_now + dy_all),
                symlog(vlo_now - dy_all),
                symlog(vhi_now + dy_all),
            ),
            dim=-1,
        )

        u_cmd = p_mv_base[..., 0]
        slew_n = p_mv_base[..., 3]
        u_next = (u_cmd + slew_n * a_m).clamp(-1.0, 1.0)
        p_mv_full = torch.cat(
            (p_mv_base, a_m[..., None], (a_m * a_m)[..., None], a_m.abs()[..., None], u_next[..., None]),
            dim=-1,
        )

        # Mask student belief strictly to blind states (`p_cv[..., 24]` is `told_row * rowm`)
        told_any = (p_cv[..., 24].amax(dim=-1, keepdim=True) > 0.5).float()  # (B, 1)
        blind_w = (1.0 - told_any)[..., None]  # (B, 1, 1)
        b_cv_m = self.b_cv_proj(b_cv) * blind_w
        b_mv_m = self.b_mv_proj(b_mv) * blind_w

        hc = self.cv_in(torch.cat((p_cv, act_cv_proj, b_cv_m), dim=-1)) * cv_mask[..., None]
        hm = self.mv_in(torch.cat((p_mv_full, b_mv_m), dim=-1)) * mv_mask[..., None]
        x = torch.cat((hc, hm), dim=1)
        on = torch.cat((cv_mask, mv_mask), dim=1)

        eb_cm = self.edge_bias(p_edge).permute(0, 3, 1, 2)
        eb = x.new_zeros(B, self.h, N, N)
        eb[:, :, :ncv, ncv:] = eb_cm
        eb[:, :, ncv:, :ncv] = eb_cm.transpose(-1, -2)
        eb = eb.masked_fill(~(on > 0.5)[:, None, None, :], -1e4)

        for n1, qkv, out, n2, ffn in zip(self.norms1, self.qkvs, self.outs, self.norms2, self.ffns):
            q, k, v = qkv(n1(x)).reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4).unbind(0)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=eb.to(q.dtype))
            x = x + out(y.transpose(1, 2).reshape(B, N, self.d_q)) * on[..., None]
            x = x + ffn(n2(x)) * on[..., None]

        x = self.final_norm(x)
        q_cv = F.softplus(self.cv_q_head(x[:, :ncv])[..., 0]) * cv_mask
        q_mv = F.softplus(self.mv_q_head(x[:, ncv:])[..., 0]) * mv_mask
        return q_cv, q_mv


class PrivilegedCVCritic(nn.Module):
    """Twin Per-CV Decomposed Privileged Critic `(Q1, Q2)` — strictly training-side only."""

    def __init__(self, d_pol: int = 256, d_q: int = 192, n_heads: int = 6, n_layers: int = 3) -> None:
        super().__init__()
        self.q1 = _PrivCriticBranch(d_pol=d_pol, d_q=d_q, n_heads=n_heads, n_layers=n_layers)
        self.q2 = _PrivCriticBranch(d_pol=d_pol, d_q=d_q, n_heads=n_heads, n_layers=n_layers)

    def forward(
        self,
        priv: Mapping[str, torch.Tensor],
        b_cv: torch.Tensor,
        b_mv: torch.Tensor,
        a_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        args = (
            priv["p_cv"],
            priv["p_mv_base"],
            priv["p_edge"],
            priv["k_eff_raw"],
            priv["dead_fast"],
            b_cv,
            b_mv,
            a_prop,
            priv["cv_mask"],
            priv["mv_mask"],
        )
        q1_cv, q1_mv = self.q1(*args)
        q2_cv, q2_mv = self.q2(*args)
        return q1_cv, q2_cv, q1_mv, q2_mv


# ==============================================================================
# 6. Training-Side Privileged Feature & Exact Per-CV Cost Extraction
# ==============================================================================
@torch.no_grad()
def extract_per_cv_cost(batch: ProcessBatch, out: StepOut, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-CV Huber step loss `(B, ncv)` and per-MV move cost `(B,)` matching `hflash.step`."""
    c = batch.c
    t = batch.task(batch.seg_at(k), k)
    rst = c["rst"] > 0
    huber_d = HUBER + torch.where(rst, torch.zeros_like(out.alo), torch.maximum(-out.alo, out.ahi))
    cv_cost = (t["cvw"] * huber(out.erc, huber_d) + 10.0 * huber(out.viol)).float()
    n_row = (c["trk"] + c["zon"]).sum(dim=-1).clamp_min(1.0).float()
    stopped = out.fail | out.trip
    if bool(stopped.any()):
        prc = (c["trk"] + c["zon"]).clamp_max(1.0).float()
        cv_cost = torch.where(stopped[:, None], 500.0 * prc, cv_cost)
    if batch.row_perm is not None:
        rp = batch.row_perm.to(device=cv_cost.device, dtype=torch.long)
        cv_cost = cv_cost.index_select(1, rp) if rp.ndim == 1 else torch.gather(cv_cost, 1, rp)
    return cv_cost, (out.move.float() * n_row)


@torch.no_grad()
def extract_privileged_snapshot(
    batch: ProcessBatch,
    st: SimState,
    prev_yt: torch.Tensor,
    k: int,
    *,
    told_mask: torch.Tensor,
    s_sign: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Extract exact training-side Markov privileged tensors (canonical MV frame matching `s_sign`)."""
    c = batch.c
    seg = batch.seg_at(k)
    P = batch.params(seg, k)
    t = batch.task(seg, k)
    n, ncv, nmv = batch.n, batch.ncv, batch.nmv
    is_mech = ((c["mech"] > 0) if "mech" in c else torch.zeros(n, dtype=torch.bool, device=device)).to(device=device)

    rowm = (c["rowm"] * (1.0 - c["dvr"]) if batch.blind else c["rowm"]).float().to(device)
    trk = c["trk"].float().to(device)
    zon = c["zon"].float().to(device)
    dvr = c["dvr"].float().to(device)
    prc = (trk + zon).clamp_max(1.0)
    mvm = c["mvm"].float().to(device)
    bandf = c["bandf"].float().to(device).clamp_min(1e-6)
    scale = t["scale"].float().to(device).clamp_min(1e-6)
    stiff = (scale / bandf).clamp(1.0, 200.0)
    integ = (c["integ"] > 0).float().to(device)
    cvw = t["cvw"].float().to(device)

    yt = st.yt.float().to(device)
    pyt = prev_yt.float().to(device)
    v_int = st.v.float().to(device)
    l1 = st.l1.float().to(device)
    l2 = st.l2.float().to(device)
    ref = st.rhist[:, 0].float().to(device) if st.rhist.ndim == 3 else t["tgt"].float().to(device)
    tgt = t["tgt"].float().to(device)
    lo = t["lo"].float().to(device)
    hi = t["hi"].float().to(device)

    err_ref_b = (yt - ref) / bandf * trk
    err_tgt_b = (yt - tgt) / bandf * trk
    vlo_b = F.relu(lo - yt) / bandf * zon
    vhi_b = F.relu(yt - hi) / bandf * zon
    mlo_b = F.relu(yt - lo) / bandf * zon
    mhi_b = F.relu(hi - yt) / bandf * zon
    dy_true_b = (yt - pyt) / bandf * rowm

    u_lo = t["ulo"].float().to(device)
    u_hi = t["uhi"].float().to(device)
    span = (u_hi - u_lo).clamp_min(1e-6)
    slew = c["slew"].float().to(device)
    slew_n = 2.0 * torch.minimum(slew, span) / span

    s_dev = s_sign.to(device=device, dtype=torch.float32)
    if batch.mv_perm is not None:
        from hflash.protocol.obs import unpermute_action

        s_dev = unpermute_action(s_dev, batch.mv_perm.to(device=device, dtype=torch.long))
    u_cmd_can = (2.0 * (st.u.float().to(device) - u_lo) / span - 1.0) * s_dev
    u_act_can = (2.0 * (st.ua.float().to(device) - u_lo) / span - 1.0) * s_dev
    xv_can = (2.0 * (st.xv.float().to(device) - u_lo) / span - 1.0) * s_dev
    head_lo = (1.0 + u_cmd_can).clamp(0.0, 2.0)
    head_hi = (1.0 - u_cmd_can).clamp(0.0, 2.0)
    stuck = ((st.u - st.xv).abs().float().to(device) / slew.clamp_min(1e-6)).clamp(0.0, 5.0)

    p_mv_base = (
        torch.stack(
            (u_cmd_can, u_act_can, xv_can, slew_n, head_lo, head_hi, stuck, mvm),
            dim=-1,
        )
        * mvm[..., None]
    )

    lin_mask = (~is_mech).float()[:, None, None]
    K_mv = P["K"][:, :, :nmv].float().to(device) * lin_mask
    k_eff_raw = (K_mv * s_dev[:, None, :] * slew[:, None, :] / bandf[:, :, None]).clamp(-150.0, 150.0)
    k_eff_raw = k_eff_raw * prc[:, :, None] * mvm[:, None, :]

    dd_mv = st.dead_steps[:, :, :nmv].float().to(device) * lin_mask
    dead_fast = (dd_mv <= 8.0).float() * lin_mask
    p1r = P["p1r"][:, :, :nmv].float().to(device).clamp_max(-1e-3)
    tau_mv = (-1.0 / p1r).clamp(0.5, 128.0) * lin_mask

    buf_mv = st.buf[:, :, :nmv].float().to(device)
    d_len = buf_mv.shape[1]
    dd_idx = dd_mv.round().clamp(0, d_len - 1).long()
    b_exp = buf_mv.transpose(1, 2)[:, None, :, :].expand(n, ncv, nmv, d_len)
    buf_exit = torch.gather(b_exp, 3, dd_idx[..., None])[..., 0]
    mode_mv = (
        0.5
        * (st.sr[:, :, :nmv, 0] + st.sr[:, :, :nmv, 1] - st.si[:, :, :nmv, 0] - st.si[:, :, :nmv, 1])
        .float()
        .to(device)
    )
    pipe_mis = ((buf_exit - mode_mv) * lin_mask).clamp(-5.0, 5.0)

    u_now_phys = buf_mv[:, 0]
    in_flight_eff = (K_mv * (u_now_phys[:, None, :] - buf_exit) / bandf[:, :, None]).sum(dim=-1)
    total_u_eff = (K_mv * (u_now_phys[:, None, :] - mode_mv) / bandf[:, :, None]).sum(dim=-1)

    if st.d.shape[1] > 0:
        d_true = st.d.float().to(device)
        K_d = P["K"][:, :, nmv : nmv + d_true.shape[1]].float().to(device) * lin_mask
        dist_eff = (K_d * d_true[:, None, :] / bandf[:, :, None]).sum(dim=-1)
    else:
        dist_eff = torch.zeros(n, ncv, dtype=torch.float32, device=device)

    pair_pub = c["link"].float().to(device) * prc[:, :, None] * mvm[:, None, :]
    p_edge = (
        torch.stack(
            (
                symlog(k_eff_raw),
                torch.log(k_eff_raw.abs() + 1e-2) * lin_mask,
                dd_mv / 128.0,
                tau_mv / 64.0,
                symlog(pipe_mis * 4.0),
                pair_pub,
            ),
            dim=-1,
        )
        * rowm[:, :, None, None]
        * mvm[:, None, :, None]
    )

    mx_f = st.mx.float().to(device)
    mx_rms = symlog(mx_f.square().mean(dim=-1).clamp_min(1e-12).sqrt())[:, None].expand(n, ncv)
    mx_mean = symlog(mx_f.mean(dim=-1))[:, None].expand(n, ncv)
    phi_row = (st.phi.float().to(device) - 1.0)[:, None].expand(n, ncv)
    max_dd = (dd_mv * mvm[:, None, :]).amax(dim=-1) / 128.0
    mech_row = is_mech.float()[:, None].expand(n, ncv)
    told_row = told_mask.float().to(device)[:, None].expand(n, ncv)

    p_cv = (
        torch.stack(
            (
                symlog(err_ref_b),
                symlog(err_tgt_b),
                symlog(vlo_b),
                symlog(vhi_b),
                symlog(mlo_b),
                symlog(mhi_b),
                symlog(dy_true_b),
                symlog((v_int - 0.5) / bandf * prc),
                symlog((l1 - v_int) / bandf * prc),
                symlog((l2 - l1) / bandf * prc),
                symlog(in_flight_eff),
                symlog(total_u_eff),
                symlog(dist_eff),
                torch.log(stiff),
                integ,
                trk,
                zon,
                dvr,
                symlog(cvw),
                max_dd,
                symlog(phi_row),
                mech_row,
                mx_rms,
                mx_mean,
                told_row,
                rowm,
            ),
            dim=-1,
        )
        * rowm[..., None]
    )

    if batch.row_perm is not None:
        rp = batch.row_perm.to(device=device, dtype=torch.long)
        if rp.ndim == 1:
            p_cv = p_cv.index_select(1, rp)
            p_edge = p_edge.index_select(1, rp)
            k_eff_raw = k_eff_raw.index_select(1, rp)
            dead_fast = dead_fast.index_select(1, rp)
            rowm = rowm.index_select(1, rp)
            integ = integ.index_select(1, rp)
            err_ref_b = err_ref_b.index_select(1, rp)
            dy_true_b = dy_true_b.index_select(1, rp)
            yt = yt.index_select(1, rp)
            bandf = bandf.index_select(1, rp)
        else:
            p_cv = torch.gather(p_cv, 1, rp[..., None].expand(-1, -1, p_cv.shape[-1]))
            p_edge = torch.gather(p_edge, 1, rp[:, :, None, None].expand(-1, -1, nmv, p_edge.shape[-1]))
            k_eff_raw = torch.gather(k_eff_raw, 1, rp[:, :, None].expand(-1, -1, nmv))
            dead_fast = torch.gather(dead_fast, 1, rp[:, :, None].expand(-1, -1, nmv))
            rowm = torch.gather(rowm, 1, rp)
            integ = torch.gather(integ, 1, rp)
            err_ref_b = torch.gather(err_ref_b, 1, rp)
            dy_true_b = torch.gather(dy_true_b, 1, rp)
            yt = torch.gather(yt, 1, rp)
            bandf = torch.gather(bandf, 1, rp)
    if batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=device, dtype=torch.long)
        if mp.ndim == 1:
            p_mv_base = p_mv_base.index_select(1, mp)
            p_edge = p_edge.index_select(2, mp)
            k_eff_raw = k_eff_raw.index_select(2, mp)
            dead_fast = dead_fast.index_select(2, mp)
            mvm = mvm.index_select(1, mp)
        else:
            p_mv_base = torch.gather(p_mv_base, 1, mp[..., None].expand(-1, -1, p_mv_base.shape[-1]))
            p_edge = torch.gather(p_edge, 2, mp[:, None, :, None].expand(-1, ncv, -1, p_edge.shape[-1]))
            k_eff_raw = torch.gather(k_eff_raw, 2, mp[:, None, :].expand(-1, ncv, -1))
            dead_fast = torch.gather(dead_fast, 2, mp[:, None, :].expand(-1, ncv, -1))
            mvm = torch.gather(mvm, 1, mp)

    return {
        "p_cv": p_cv,
        "p_mv_base": p_mv_base,
        "p_edge": p_edge,
        "k_eff_raw": k_eff_raw,
        "dead_fast": dead_fast,
        "cv_mask": rowm,
        "mv_mask": mvm,
        "has_linear": (~is_mech).float(),
        "integ": integ,
        "err_true": symlog(err_ref_b),
        "dy_true": symlog(dy_true_b),
        "yt_bandf": yt / bandf,
        "dd_norm": (p_edge[..., 2]).clamp(0.0, 1.0),
    }


def save_dense_ckpt(
    path: str,
    policy: DenseAPCNet,
    sysid: Optional[SysIDHeads] = None,
    critic: Optional[PrivilegedCVCritic] = None,
    *,
    policy_ema: Optional[DenseAPCNet] = None,
    critic_targ: Optional[PrivilegedCVCritic] = None,
    opt_pi: Optional[torch.optim.Optimizer] = None,
    opt_q: Optional[torch.optim.Optimizer] = None,
    meta: Optional[dict[str, Any]] = None,
) -> None:
    payload: dict[str, Any] = {
        "arch": "dense_apc_v2",
        "policy_cfg": policy.config(),
        "policy": policy.state_dict(),
        "meta": meta or {},
    }
    if policy_ema is not None:
        payload["policy_ema"] = policy_ema.state_dict()
    if sysid is not None:
        payload["sysid"] = sysid.state_dict()
    if critic is not None:
        payload["critic"] = critic.state_dict()
    if critic_targ is not None:
        payload["critic_targ"] = critic_targ.state_dict()
    if opt_pi is not None:
        payload["opt_pi"] = opt_pi.state_dict()
    if opt_q is not None:
        payload["opt_q"] = opt_q.state_dict()
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    import os

    os.replace(tmp, path)


def load_dense_policy(path: str, device: torch.device | str = "cpu") -> tuple[DenseAPCNet, dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = DenseAPCNet(**ck["policy_cfg"]).to(device)
    net.load_state_dict(ck["policy"])
    net.eval()
    return net, ck
