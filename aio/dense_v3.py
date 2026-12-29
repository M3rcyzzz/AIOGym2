"""DenseAPC v3: 100% pure end-to-end neural APC architecture (`DenseAPCNetV3`) + training-side
auxiliary world-model / multi-step plan heads (`AuxWorldHeadsV3`) for high-throughput black-box RL.

Constitutional deployment guarantees:
  - `DenseAPCNetV3` + `DenseAPCControllerV3` is ONE standalone pure neural network mapping public
    `Obs` history directly to valve move increments `a_t in [-1, 1]^{nmv}`.
  - ZERO formulas at deploy: no PID, no RLS, no DMC/MPC solver, no Kalman/Smith equations,
    no Erlang/DeltaNet closed-form equations, and no privileged inputs or auxiliary heads.
  - Pure neural upgrades over v2:
      1. `LearnedMultiScaleMemory`: learned 4-timescale causal exponential bank + 2-layer residual GRU
         for simultaneous fast transient precision and infinite-horizon integrating-level memory.
      2. `NeuralPairMemoryV3` (12 dense log-spaced lags `1..128`) + mid-network `PairRefinerV3`
         updating 2D coupling states from deep temporal-aware representations.
      3. `SpatioTemporalBlockV3`: learned Log-N attention temperature (eliminating `1/N` softmax
         dilution from `12x5` to `48x20`) + Pairformer-style pair-gated cross-channel value injection.
      4. Dual-scale precision policy head (`mu_coarse + 0.15 * tanh(mu_fine)`) + learned `log_std`
         exploration head (deterministic `tanh(mu)` at deployment).
      5. Exact `PolicyStateV3` cloning & `K`-branch GPU expansion for parallel cloned-tree RL.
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
    CF_V2,
    MAX_ROPE_POS,
    MF_V2,
    PairCache,
    RMSNorm,
    _apply_rope,
    _build_rope_tables,
    encode_public_obs,
    extract_per_cv_cost,
    extract_privileged_snapshot,
    symlog,
)
from hflash.protocol.obs import Obs, PublicSpec

DEFAULT_LAGS_V3: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
DEFAULT_PAIR_LAGS_V3: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
LOG_STD_MIN: float = -4.0
LOG_STD_MAX: float = -1.20


# ==============================================================================
# 1. Pure Neural Multi-Timescale Causal Memory (`forward_seq` == `forward_step`)
# ==============================================================================
class LearnedMultiScaleMemory(nn.Module):
    """Pure learned per-channel multi-timescale causal exponential memory bank (zero fixed physics)."""

    def __init__(self, d: int, d_ms: Optional[int] = None) -> None:
        super().__init__()
        self.d = int(d)
        self.d_ms = int(d_ms) if d_ms is not None else max(32, (d // 2) // 4 * 4)
        self.norm = RMSNorm(d)
        self.in_proj = nn.Linear(d, self.d_ms, bias=False)
        self.out_proj = nn.Linear(self.d_ms, d, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

        # Initialize 4 learned timescale bands spanning fast (~4), med (~24), slow (~128), ultra-slow (~512)
        taus = (4.0, 24.0, 128.0, 512.0)
        init_logits = torch.empty(self.d_ms, dtype=torch.float32)
        chunk = max(1, self.d_ms // len(taus))
        for i, tau in enumerate(taus):
            g = math.exp(-1.0 / tau)
            lo = i * chunk
            hi = self.d_ms if i == len(taus) - 1 else min(self.d_ms, (i + 1) * chunk)
            init_logits[lo:hi] = math.log(g / max(1e-6, 1.0 - g))
        self.decay_logits = nn.Parameter(init_logits)

    def _gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.50, 0.9985)

    def forward_seq(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        *,
        state0: Optional[torch.Tensor] = None,
        ema_block: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact parallel `(B, T, N, d)` -> `(delta_x, end_ema (B, N, d_ms))`."""
        B, T, N, _ = x.shape
        dev, dt = x.device, x.dtype
        u = self.in_proj(self.norm(x)).float() * on.float()[..., None]  # (B, T, N, C)
        C = self.d_ms
        BN = B * N
        e_c = (
            state0.to(device=dev, dtype=torch.float32).reshape(BN, C).transpose(0, 1).contiguous()
            if state0 is not None
            else torch.zeros(C, BN, device=dev, dtype=torch.float32)
        )
        gam = self._gammas()
        one_m_g = 1.0 - gam

        chunks: list[torch.Tensor] = []
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                s1 = min(s0 + ema_block, T)
                Lc = s1 - s0
                u_mat = u[:, s0:s1].permute(3, 0, 2, 1).reshape(C, BN, Lc)
                ar = torch.arange(Lc, device=dev, dtype=torch.long)
                diff = ar[:, None] - ar[None, :]
                causal = diff >= 0
                d_cl = diff.clamp_min(0).float()
                M = (gam[:, None, None] ** d_cl[None, :, :]) * one_m_g[:, None, None]
                M = M.masked_fill(~causal[None, :, :], 0.0)
                P_car = gam[:, None] ** (ar.float() + 1.0)[None, :]
                e_mat = torch.bmm(u_mat, M.transpose(1, 2)) + e_c.unsqueeze(-1) * P_car.unsqueeze(1)
                e_c = e_mat[:, :, -1]
                chunks.append(e_mat.reshape(C, B, N, Lc).permute(1, 3, 2, 0))

        e_seq = torch.cat(chunks, dim=1)  # (B, T, N, C)
        end_ema = e_c.transpose(0, 1).reshape(B, N, C).detach()
        delta = self.out_proj(e_seq.to(dt)) * on[..., None]
        return delta, end_ema

    def forward_step(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        state0: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(1) single-step `(B, 1, N, d)` -> `(delta_x, next_ema (B, N, d_ms))`."""
        B, _, N, _ = x.shape
        dev, dt = x.device, x.dtype
        u = self.in_proj(self.norm(x[:, 0])).float() * on[:, 0].float()[..., None]
        ema = (
            state0.to(device=dev, dtype=torch.float32)
            if state0 is not None
            else torch.zeros(B, N, self.d_ms, device=dev, dtype=torch.float32)
        )
        gam = self._gammas()
        ema_next = gam * ema + (1.0 - gam) * u
        delta = self.out_proj(ema_next.to(dt)).unsqueeze(1) * on[..., None]
        return delta, ema_next


# ==============================================================================
# 2. Dense-Lag Pure Neural Pair Memory + Mid-Network Pair Refiner
# ==============================================================================
class NeuralPairMemoryV3(nn.Module):
    """Pure neural 12-lag causal cross-correlation + 2-timescale learned EMA edge memory."""

    def __init__(
        self,
        d: int = 320,
        d_pair: int = 32,
        pair_lags: tuple[int, ...] = DEFAULT_PAIR_LAGS_V3,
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
        self.cv_gate = nn.Linear(d, 1)
        nn.init.zeros_(self.cv_gate.weight)
        nn.init.constant_(self.cv_gate.bias, 0.5)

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

        self.cv_sum = nn.Linear(d, d_pair, bias=False)
        self.mv_sum = nn.Linear(d, d_pair, bias=False)
        self.att_heads = 4 if (d_pair % 4 == 0) else 1
        self.att_c2m_e = nn.Linear(d_pair, self.att_heads, bias=False)
        self.att_c2m_cv = nn.Linear(d, self.att_heads, bias=False)
        self.att_m2c_e = nn.Linear(d_pair, self.att_heads, bias=False)
        self.att_m2c_mv = nn.Linear(d, self.att_heads, bias=False)
        nn.init.zeros_(self.att_c2m_e.weight)
        nn.init.zeros_(self.att_c2m_cv.weight)
        nn.init.zeros_(self.att_m2c_e.weight)
        nn.init.zeros_(self.att_m2c_mv.weight)
        self.msg_mv_out = nn.Linear(2 * d_pair, d, bias=False)
        self.msg_cv_out = nn.Linear(d_pair, d, bias=False)
        nn.init.normal_(self.msg_mv_out.weight, std=0.02)
        nn.init.normal_(self.msg_cv_out.weight, std=0.02)

        self.register_buffer("_lag_t", torch.tensor(self.pair_lags, dtype=torch.long), persistent=False)
        self.register_buffer("_lag_ar", torch.arange(self.n_lags, dtype=torch.long), persistent=False)

    def _gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.50, 0.998)

    def _extract_km_prefix(self, cache: PairCache) -> torch.Tensor:
        W_p = self.max_lag + 1
        offsets = torch.arange(self.max_lag, 0, -1, device=cache.km_ring.device, dtype=torch.long)
        slots = (cache.ptr - offsets) % W_p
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
        B, _, nmv, L_p, k_p = k_pad.shape
        W_p = self.max_lag + 1
        tail = k_pad[:, -self.max_lag :].permute(0, 2, 1, 3, 4).contiguous()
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
        H = self.att_heads
        dh_p = self.d_pair // H
        cv_s = self.cv_sum(h_cv) * cm[..., None]
        mv_s = self.mv_sum(h_mv) * mm[..., None]

        # Multi-head learned edge-attentive pooling (zero-init -> exact 1/N mean at step 0,
        # immediately sharpens to O(1) sparse CV<->MV routing with zero 1/N dilution on 24x10 & 48x20!)
        e_c2m = self.att_c2m_e(z_pair) + self.att_c2m_cv(h_cv).unsqueeze(-2)
        cm_ok = (cm > 0.5)[..., :, None, None]
        w_c2m = torch.softmax(e_c2m.float().masked_fill(~cm_ok, -1e4), dim=-3).to(z_pair.dtype) * cm[..., :, None, None]
        zp_w_c2m = (z_pair.reshape(*z_pair.shape[:-1], H, dh_p) * w_c2m.unsqueeze(-1)).reshape_as(z_pair)
        m_cv_to_mv = torch.einsum("...ijd,...id->...jd", zp_w_c2m, cv_s)
        z_mv_mean = zp_w_c2m.sum(dim=-3)
        d_mv = self.msg_mv_out(torch.cat((m_cv_to_mv, z_mv_mean), dim=-1)) * mm[..., None]

        e_m2c = self.att_m2c_e(z_pair) + self.att_m2c_mv(h_mv).unsqueeze(-3)
        mm_ok = (mm > 0.5)[..., None, :, None]
        w_m2c = torch.softmax(e_m2c.float().masked_fill(~mm_ok, -1e4), dim=-2).to(z_pair.dtype) * mm[..., None, :, None]
        zp_w_m2c = (z_pair.reshape(*z_pair.shape[:-1], H, dh_p) * w_m2c.unsqueeze(-1)).reshape_as(z_pair)
        m_mv_to_cv = torch.einsum("...ijd,...jd->...id", zp_w_m2c, mv_s)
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
        need_output: bool = True,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], PairCache]:
        B, T, ncv, _ = h_cv.shape
        nmv = h_mv.shape[2]
        dev, dt = h_cv.device, h_cv.dtype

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

        k_pad = torch.cat((km_pref, k), dim=1)
        t_idx = torch.arange(T, device=dev, dtype=torch.long)[:, None] + self.max_lag - self._lag_t[None, :]
        k_pad_t = k_pad.permute(0, 3, 1, 2, 4)
        idx_exp = t_idx.transpose(0, 1)[None, :, :, None, None].expand(B, self.n_lags, T, nmv, self.k_p)
        k_lag = torch.gather(k_pad_t, 2, idx_exp).permute(0, 2, 3, 1, 4)

        psi = (q_g.unsqueeze(3) * k_lag.unsqueeze(2)).reshape(B, T, ncv, nmv, self.d_raw).float()
        pair_m = (cm[..., :, None] * mm[..., None, :]).float()
        psi = psi * pair_m[..., None]

        gam = self._gammas()
        one_m_g = 1.0 - gam
        C = self.c_ema
        N_p = B * ncv * nmv

        e_chunks: list[torch.Tensor] = []
        e_c = e_carry.reshape(N_p, C).transpose(0, 1).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                s1 = min(s0 + ema_block, T)
                Lc = s1 - s0
                u_s = psi[:, s0:s1]
                u_2 = torch.cat((u_s, u_s), dim=-1)
                u_mat = u_2.permute(4, 0, 2, 3, 1).reshape(C, N_p, Lc)
                ar = torch.arange(Lc, device=dev, dtype=torch.long)
                diff = ar[:, None] - ar[None, :]
                causal = diff >= 0
                d_cl = diff.clamp_min(0).float()
                M = (gam[:, None, None] ** d_cl[None, :, :]) * one_m_g[:, None, None]
                M = M.masked_fill(~causal[None, :, :], 0.0)
                P_car = gam[:, None] ** (ar.float() + 1.0)[None, :]
                e_mat = torch.bmm(u_mat, M.transpose(1, 2)) + e_c.unsqueeze(-1) * P_car.unsqueeze(1)
                e_c = e_mat[:, :, -1]
                if need_output:
                    e_chunks.append(e_mat.reshape(C, B, ncv, nmv, Lc).permute(1, 4, 2, 3, 0))

        e_final = e_c.transpose(0, 1).reshape(B, ncv, nmv, C)
        end_cache = self._pack_cache_from_seq(e_final, k_pad, prev_filled, T)
        if not need_output:
            return None, None, None, end_cache

        e_seq = torch.cat(e_chunks, dim=1)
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
        B, _, ncv, _ = h_cv.shape
        nmv = h_mv.shape[2]
        dev, dt = h_cv.device, h_cv.dtype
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

        ptr = cache.ptr
        slots = (ptr - self._lag_t) % W_p
        valid = (self._lag_t <= cache.filled).to(k_cur.dtype)
        k_lag = cache.km_ring[:, :, slots, self._lag_ar, :] * valid[None, None, :, None]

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
        z_pair = (self.out_proj(z_in) * (cm[:, 0, :, None] * mm[:, 0, None, :])[..., None]).unsqueeze(1)
        d_cv, d_mv = self._node_messages(h_cv, h_mv, z_pair, cm, mm)
        return z_pair, d_cv, d_mv, cache


@dataclass
class MidPairCache:
    """Recurrent state for mid-network innovation-differenced `ResidualPairMemoryV3`."""

    ema: torch.Tensor      # (B, ncv, nmv, c_ema)
    km_ring: torch.Tensor  # (B, nmv, max_lag + 1, n_lags, k_p)
    prev_cv: torch.Tensor  # (B, ncv, d)
    prev_mv: torch.Tensor  # (B, nmv, d)
    ptr: int
    filled: int


class ResidualPairMemoryV3(nn.Module):
    """Mid-network pure-neural innovation-differenced 12-lag causal pair memory.

    Operates AFTER early SpatioTemporal blocks (`li == refine_at`) where published MVs and
    low-frequency trends have already been contextualized, and explicitly pairs current tokens
    with their causal 1-step innovations (`h[t] - h[t-1]`, zero-init residual into `z_pair`).
    100% pure neural (zero physics/RLS/Gram-inv formulas), exact `forward_seq == forward_step < 1e-4`.
    """

    def __init__(
        self,
        d: int = 320,
        d_pair: int = 32,
        pair_lags: tuple[int, ...] = DEFAULT_PAIR_LAGS_V3,
        k_per_lag: int = 4,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.pair_lags = tuple(sorted(set(int(x) for x in pair_lags if int(x) >= 1)))
        self.n_lags = len(self.pair_lags)
        self.max_lag = max(self.pair_lags)
        self.k_p = int(k_per_lag)
        self.d_raw = self.n_lags * self.k_p
        self.c_ema = 2 * self.d_raw

        self.qn = RMSNorm(self.d)
        self.qdn = RMSNorm(self.d)
        self.kn = RMSNorm(self.d)
        self.kdn = RMSNorm(self.d)
        self.q_cur = nn.Linear(self.d, self.d_raw, bias=False)
        self.q_dif = nn.Linear(self.d, self.d_raw, bias=False)
        self.k_cur = nn.Linear(self.d, self.d_raw, bias=False)
        self.k_dif = nn.Linear(self.d, self.d_raw, bias=False)
        self.cv_gate = nn.Linear(self.d, 1)
        nn.init.zeros_(self.cv_gate.weight)
        nn.init.constant_(self.cv_gate.bias, 0.5)

        # Faster dual timescales (0.88 / 0.975 -> tau ~ 8 / 40 steps) so mid-network residual ID
        # converges cleanly inside 96..128-step truncated contexts AND tracks mid-episode gain drift!
        init_logits = torch.empty(self.c_ema, dtype=torch.float32)
        init_logits[: self.d_raw] = math.log(0.88 / 0.12)
        init_logits[self.d_raw :] = math.log(0.975 / 0.025)
        self.decay_logits = nn.Parameter(init_logits)

        self.out_proj = nn.Sequential(
            nn.Linear(self.c_ema + self.d_pair, self.d_pair),
            RMSNorm(self.d_pair),
            nn.SiLU(),
            nn.Linear(self.d_pair, self.d_pair),
        )
        # Zero-init output -> bit-exact warm-start identity at step 0 with full step-1 gradient into out_proj[-1]!
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

        self.register_buffer("_lag_t", torch.tensor(self.pair_lags, dtype=torch.long), persistent=False)
        self.register_buffer("_lag_ar", torch.arange(self.n_lags, dtype=torch.long), persistent=False)

    def _gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.50, 0.995)

    def _extract_km_prefix(self, cache: MidPairCache) -> torch.Tensor:
        W_p = self.max_lag + 1
        offsets = torch.arange(self.max_lag, 0, -1, device=cache.km_ring.device, dtype=torch.long)
        slots = (cache.ptr - offsets) % W_p
        pref = cache.km_ring.index_select(2, slots).permute(0, 2, 1, 3, 4)
        valid = (offsets <= cache.filled).to(pref.dtype)[None, :, None, None, None]
        return pref * valid

    def forward_seq(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        *,
        pair_state0: Optional[MidPairCache] = None,
        ema_block: int = 128,
    ) -> tuple[torch.Tensor, MidPairCache]:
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

        qn_c = self.qn(h_cv)
        dn_c = self.qdn(dh_cv)
        q = torch.tanh(self.q_cur(qn_c) + self.q_dif(dn_c)).reshape(B, T, ncv, self.n_lags, self.k_p)
        g_cv = torch.sigmoid(self.cv_gate(dn_c)).reshape(B, T, ncv, 1, 1)
        q_g = (q * g_cv) * cm[..., None, None]

        kn_m = self.kn(h_mv)
        dm_m = self.kdn(dh_mv)
        k = torch.tanh(self.k_cur(kn_m) + self.k_dif(dm_m)).reshape(B, T, nmv, self.n_lags, self.k_p) * mm[..., None, None]

        if pair_state0 is not None:
            km_pref = self._extract_km_prefix(pair_state0).to(device=dev, dtype=k.dtype)
            e_carry = pair_state0.ema.to(device=dev, dtype=torch.float32)
            prev_filled = pair_state0.filled
        else:
            km_pref = k.new_zeros(B, self.max_lag, nmv, self.n_lags, self.k_p)
            e_carry = torch.zeros(B, ncv, nmv, self.c_ema, device=dev, dtype=torch.float32)
            prev_filled = 0

        k_pad = torch.cat((km_pref, k), dim=1)
        t_idx = torch.arange(T, device=dev, dtype=torch.long)[:, None] + self.max_lag - self._lag_t[None, :]
        k_pad_t = k_pad.permute(0, 3, 1, 2, 4)
        idx_exp = t_idx.transpose(0, 1)[None, :, :, None, None].expand(B, self.n_lags, T, nmv, self.k_p)
        k_lag = torch.gather(k_pad_t, 2, idx_exp).permute(0, 2, 3, 1, 4)

        psi = (q_g.unsqueeze(3) * k_lag.unsqueeze(2)).reshape(B, T, ncv, nmv, self.d_raw).float()
        pair_m = (cm[..., :, None] * mm[..., None, :]).float()
        psi = psi * pair_m[..., None]

        gam = self._gammas()
        one_m_g = 1.0 - gam
        C = self.c_ema
        N_p = B * ncv * nmv

        e_chunks: list[torch.Tensor] = []
        e_c = e_carry.reshape(N_p, C).transpose(0, 1).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                s1 = min(s0 + ema_block, T)
                Lc = s1 - s0
                u_s = psi[:, s0:s1]
                u_2 = torch.cat((u_s, u_s), dim=-1)
                u_mat = u_2.permute(4, 0, 2, 3, 1).reshape(C, N_p, Lc)
                ar = torch.arange(Lc, device=dev, dtype=torch.long)
                diff = ar[:, None] - ar[None, :]
                causal = diff >= 0
                d_cl = diff.clamp_min(0).float()
                M = (gam[:, None, None] ** d_cl[None, :, :]) * one_m_g[:, None, None]
                M = M.masked_fill(~causal[None, :, :], 0.0)
                P_car = gam[:, None] ** (ar.float() + 1.0)[None, :]
                e_mat = torch.bmm(u_mat, M.transpose(1, 2)) + e_c.unsqueeze(-1) * P_car.unsqueeze(1)
                e_c = e_mat[:, :, -1]
                e_chunks.append(e_mat.reshape(C, B, ncv, nmv, Lc).permute(1, 4, 2, 3, 0))

        e_final = e_c.transpose(0, 1).reshape(B, ncv, nmv, C)
        W_p = self.max_lag + 1
        tail = k_pad[:, -self.max_lag :].permute(0, 2, 1, 3, 4).contiguous()
        ring = tail.new_zeros(B, nmv, W_p, self.n_lags, self.k_p)
        ring[:, :, : self.max_lag] = tail
        end_cache = MidPairCache(
            ema=e_final.detach(),
            km_ring=ring.detach(),
            prev_cv=h_cv[:, -1].detach(),
            prev_mv=h_mv[:, -1].detach(),
            ptr=self.max_lag % W_p,
            filled=min(prev_filled + T, self.max_lag),
        )

        e_seq = torch.cat(e_chunks, dim=1)
        pm = (cm[..., :, None] * mm[..., None, :])[..., None].to(dt)
        upd = self.out_proj(torch.cat((e_seq.to(dt), z_pair), dim=-1))
        return (z_pair + upd) * pm, end_cache

    def forward_step(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        cache: Optional[MidPairCache],
    ) -> tuple[torch.Tensor, MidPairCache]:
        B, _, ncv, _ = h_cv.shape
        nmv = h_mv.shape[2]
        dev, dt = h_cv.device, h_cv.dtype
        W_p = self.max_lag + 1

        if cache is None:
            cache = MidPairCache(
                ema=torch.zeros(B, ncv, nmv, self.c_ema, device=dev, dtype=torch.float32),
                km_ring=h_mv.new_zeros(B, nmv, W_p, self.n_lags, self.k_p),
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

        qn_c = self.qn(h_cv[:, 0])
        dn_c = self.qdn(dh_cv)
        q = torch.tanh(self.q_cur(qn_c) + self.q_dif(dn_c)).reshape(B, ncv, self.n_lags, self.k_p)
        g_cv = torch.sigmoid(self.cv_gate(dn_c)).reshape(B, ncv, 1, 1)
        q_g = (q * g_cv) * cm[:, 0, :, None, None]

        kn_m = self.kn(h_mv[:, 0])
        dm_m = self.kdn(dh_mv)
        k_cur = torch.tanh(self.k_cur(kn_m) + self.k_dif(dm_m)).reshape(B, nmv, self.n_lags, self.k_p) * mm[:, 0, :, None, None]

        ptr = cache.ptr
        slots = (ptr - self._lag_t) % W_p
        valid = (self._lag_t <= cache.filled).to(k_cur.dtype)
        k_lag = cache.km_ring[:, :, slots, self._lag_ar, :] * valid[None, None, :, None]

        cache.km_ring[:, :, ptr] = k_cur
        cache.prev_cv = h_cv[:, 0].detach()
        cache.prev_mv = h_mv[:, 0].detach()
        cache.ptr = (ptr + 1) % W_p
        cache.filled = min(cache.filled + 1, self.max_lag)

        psi = (q_g.unsqueeze(2) * k_lag.unsqueeze(1)).reshape(B, ncv, nmv, self.d_raw).float()
        pair_m = (cm[:, 0, :, None] * mm[:, 0, None, :]).float()
        psi = psi * pair_m[..., None]

        gam = self._gammas()
        u_step = torch.cat((psi, psi), dim=-1)
        cache.ema = gam * cache.ema + (1.0 - gam) * u_step

        pm = (cm[:, 0, :, None] * mm[:, 0, None, :])[..., None].to(dt)
        upd = self.out_proj(torch.cat((cache.ema.to(dt), z_pair[:, 0]), dim=-1))
        return ((z_pair[:, 0] + upd) * pm).unsqueeze(1), cache


class PairRefinerV3(nn.Module):
    """Mid-network pure neural outer-product update refining 2D `z_pair` from deep temporal tokens."""

    def __init__(self, d: int, d_pair: int) -> None:
        super().__init__()
        self.nc = RMSNorm(d)
        self.nm = RMSNorm(d)
        self.qc = nn.Linear(d, d_pair, bias=False)
        self.km = nn.Linear(d, d_pair, bias=False)
        self.delta = nn.Sequential(
            nn.Linear(4 * d_pair, d_pair),
            RMSNorm(d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, d_pair),
        )
        self.gate = nn.Linear(4 * d_pair, d_pair)
        nn.init.normal_(self.delta[-1].weight, std=0.02)
        nn.init.zeros_(self.delta[-1].bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
    ) -> torch.Tensor:
        q = self.qc(self.nc(h_cv))  # (B, T, ncv, dp)
        k = self.km(self.nm(h_mv))  # (B, T, nmv, dp)
        ncv, nmv = q.shape[-2], k.shape[-2]
        qe = q.unsqueeze(-2).expand(*q.shape[:-1], nmv, q.shape[-1])
        ke = k.unsqueeze(-3).expand(*k.shape[:-2], ncv, nmv, k.shape[-1])
        feat = torch.cat((qe, ke, qe * ke, z_pair), dim=-1)
        upd = torch.sigmoid(self.gate(feat)) * self.delta(feat)
        pm = (cm[..., :, None] * mm[..., None, :])[..., None]
        return (z_pair + upd) * pm


class NeuralMVGramV3(nn.Module):
    """Pure-neural multi-timescale causal `MV x MV` co-movement memory (`z_gram`).

    Tracks which MVs move together in closed loop (`20x20` on 48x20 -> tiny O(nmv^2) cost)
    so downstream pure-neural `AxialPairMixV3` and `SpatioTemporalBlockV3` can de-correlate
    simultaneous multi-MV excitation on large MIMO plants without any hardcoded RLS/Gram formulas.
    `forward_seq` (exact chunked bmm) and `forward_step` (O(1) EMA) match to <1e-4.
    """

    def __init__(self, d: int = 320, d_gram: int = 16, k_gram: int = 8) -> None:
        super().__init__()
        self.d = int(d)
        self.d_gram = int(d_gram)
        self.k_gram = int(k_gram)
        self.c_ema = 2 * self.k_gram

        self.norm = RMSNorm(self.d)
        self.u_proj = nn.Linear(self.d, self.k_gram, bias=False)
        init_logits = torch.empty(self.c_ema, dtype=torch.float32)
        init_logits[: self.k_gram] = math.log(0.90 / 0.10)
        init_logits[self.k_gram :] = math.log(0.990 / 0.010)
        self.decay_logits = nn.Parameter(init_logits)

        self.out_proj = nn.Sequential(
            nn.Linear(self.c_ema, self.d_gram),
            RMSNorm(self.d_gram),
            nn.SiLU(),
            nn.Linear(self.d_gram, self.d_gram),
        )
        nn.init.normal_(self.out_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.out_proj[-1].bias)

    def _gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.50, 0.998)

    def forward_seq(
        self,
        h_mv: torch.Tensor,
        mm: torch.Tensor,
        *,
        state0: Optional[torch.Tensor] = None,
        ema_block: int = 128,
        need_output: bool = True,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        B, T, nmv, _ = h_mv.shape
        dev, dt = h_mv.device, h_mv.dtype
        C = self.c_ema

        u = torch.tanh(self.u_proj(self.norm(h_mv))) * mm[..., None]  # (B, T, nmv, k_gram)
        mm_pair = (mm[..., :, None] * mm[..., None, :]).float()
        phi = (u.unsqueeze(-2) * u.unsqueeze(-3)).float() * mm_pair[..., None]

        if state0 is None:
            e_carry = torch.zeros(B, nmv, nmv, C, device=dev, dtype=torch.float32)
        else:
            e_carry = state0.to(device=dev, dtype=torch.float32)

        gam = self._gammas()
        one_m_g = 1.0 - gam
        N_g = B * nmv * nmv
        e_chunks: list[torch.Tensor] = []
        e_c = e_carry.reshape(N_g, C).transpose(0, 1).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                s1 = min(s0 + ema_block, T)
                Lc = s1 - s0
                u_s = phi[:, s0:s1]
                u_2 = torch.cat((u_s, u_s), dim=-1)
                u_mat = u_2.permute(4, 0, 2, 3, 1).reshape(C, N_g, Lc)
                ar = torch.arange(Lc, device=dev, dtype=torch.long)
                diff = ar[:, None] - ar[None, :]
                causal = diff >= 0
                d_cl = diff.clamp_min(0).float()
                M = (gam[:, None, None] ** d_cl[None, :, :]) * one_m_g[:, None, None]
                M = M.masked_fill(~causal[None, :, :], 0.0)
                P_car = gam[:, None] ** (ar.float() + 1.0)[None, :]
                e_mat = torch.bmm(u_mat, M.transpose(1, 2)) + e_c.unsqueeze(-1) * P_car.unsqueeze(1)
                e_c = e_mat[:, :, -1]
                if need_output:
                    e_chunks.append(e_mat.reshape(C, B, nmv, nmv, Lc).permute(1, 4, 2, 3, 0))

        e_final = e_c.transpose(0, 1).reshape(B, nmv, nmv, C).detach()
        if not need_output:
            return None, e_final
        e_seq = torch.cat(e_chunks, dim=1)
        z_gram = self.out_proj(e_seq.to(dt)) * mm_pair.to(dt)[..., None]
        return z_gram, e_final

    def forward_step(
        self,
        h_mv: torch.Tensor,
        mm: torch.Tensor,
        state: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, nmv, _ = h_mv.shape
        dev, dt = h_mv.device, h_mv.dtype
        if state is None:
            ema = torch.zeros(B, nmv, nmv, self.c_ema, device=dev, dtype=torch.float32)
        else:
            ema = state.to(device=dev, dtype=torch.float32)
        u = torch.tanh(self.u_proj(self.norm(h_mv[:, 0]))) * mm[:, 0, :, None]
        mm_pair = (mm[:, 0, :, None] * mm[:, 0, None, :]).float()
        phi = (u.unsqueeze(-2) * u.unsqueeze(-3)).float() * mm_pair[..., None]
        gam = self._gammas()
        u_step = torch.cat((phi, phi), dim=-1)
        ema_next = gam * ema + (1.0 - gam) * u_step
        z_gram = (self.out_proj(ema_next.to(dt)) * mm_pair.to(dt)[..., None]).unsqueeze(1)
        return z_gram, ema_next


class AxialPairMixV3(nn.Module):
    """Size-invariant pure-neural Pairformer axial row/column + MV-Gram edge mixer.

    Lets edge `(i, j)` exchange context with all other MVs driving CV `i` (row competition),
    all other CVs affected by MV `j` (column cross-coupling), and co-moving MV partners `l`
    weighted by `z_gram[j, l]` via multi-head attention pooling and zero-init residual MLPs,
    preserving exact warm-start identity at step 0 while decoupling strong MIMO interactions.
    """

    def __init__(self, d_pair: int, d_gram: int = 16) -> None:
        super().__init__()
        self.d_pair = int(d_pair)
        self.d_gram = int(d_gram)
        self.att_heads = 4 if (self.d_pair % 4 == 0) else 1
        self.norm = RMSNorm(self.d_pair)
        self.row_val = nn.Linear(self.d_pair, self.d_pair, bias=False)
        self.col_val = nn.Linear(self.d_pair, self.d_pair, bias=False)
        self.row_att = nn.Linear(self.d_pair, self.att_heads, bias=False)
        self.col_att = nn.Linear(self.d_pair, self.att_heads, bias=False)
        nn.init.normal_(self.row_att.weight, std=0.02)
        nn.init.normal_(self.col_att.weight, std=0.02)
        self.mlp_in = nn.Linear(5 * self.d_pair, 2 * self.d_pair)
        self.mlp_out = nn.Linear(2 * self.d_pair, self.d_pair)
        nn.init.zeros_(self.mlp_out.weight)
        nn.init.zeros_(self.mlp_out.bias)

        # Pure-neural MV-Gram de-correlation branch (zero-init output -> exact identity at warm-start!)
        self.gram_att = nn.Linear(self.d_gram, self.att_heads, bias=False)
        self.gram_val = nn.Linear(self.d_pair, self.d_pair, bias=False)
        nn.init.normal_(self.gram_att.weight, std=0.05)
        self.gram_in = nn.Linear(3 * self.d_pair, 2 * self.d_pair)
        self.gram_out = nn.Linear(2 * self.d_pair, self.d_pair)
        nn.init.zeros_(self.gram_out.weight)
        nn.init.zeros_(self.gram_out.bias)

    def forward(
        self,
        z_pair: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        z_gram: Optional[torch.Tensor] = None,
        *,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # z_pair: (..., ncv, nmv, dp); cm: (..., ncv); mm: (..., nmv); z_gram: (..., nmv, nmv, dg)
        ncv, nmv, dp = z_pair.shape[-3], z_pair.shape[-2], z_pair.shape[-1]
        H = self.att_heads
        dh_p = dp // H
        pm = (cm[..., :, None] * mm[..., None, :])[..., None]
        zn = self.norm(z_pair) * pm

        # Row context across MVs for each CV i (weighted by physical MV mass `mv_weight` when dual-expanded)
        mm_ok = (mm > 0.5)[..., None, :, None]
        log_w_mv = (
            torch.log(mv_weight.float().clamp_min(1e-6))[..., None, :, None]
            if mv_weight is not None
            else None
        )
        e_row = self.row_att(zn).float()
        if log_w_mv is not None:
            e_row = e_row + log_w_mv
        w_row = torch.softmax(e_row.masked_fill(~mm_ok, -1e4), dim=-2).to(zn.dtype) * mm[..., None, :, None]
        v_row = self.row_val(zn).reshape(*zn.shape[:-1], H, dh_p)
        ctx_row = (v_row * w_row.unsqueeze(-1)).sum(dim=-3).reshape(*zn.shape[:-2], dp)
        ctx_row_e = ctx_row.unsqueeze(-2).expand(*zn.shape[:-2], nmv, dp)

        # Column context across CVs for each MV j
        cm_ok = (cm > 0.5)[..., :, None, None]
        e_col = self.col_att(zn)
        w_col = torch.softmax(e_col.float().masked_fill(~cm_ok, -1e4), dim=-3).to(zn.dtype) * cm[..., :, None, None]
        v_col = self.col_val(zn).reshape(*zn.shape[:-1], H, dh_p)
        ctx_col = (v_col * w_col.unsqueeze(-1)).sum(dim=-4).reshape(*zn.shape[:-3], nmv, dp)
        ctx_col_e = ctx_col.unsqueeze(-3).expand(*zn.shape[:-3], ncv, nmv, dp)

        feat = torch.cat((zn, ctx_row_e, ctx_col_e, zn * ctx_row_e, zn * ctx_col_e), dim=-1)
        upd = self.mlp_out(F.silu(self.mlp_in(feat)))

        if z_gram is not None:
            e_g = self.gram_att(z_gram).float()  # (..., nmv_j, nmv_l, H)
            if log_w_mv is not None:
                e_g = e_g + log_w_mv
            w_g = torch.softmax(e_g.masked_fill(~mm_ok, -1e4), dim=-2).to(zn.dtype) * mm[..., None, :, None]
            v_g = self.gram_val(zn).reshape(*zn.shape[:-1], H, dh_p)  # (..., ncv, nmv_l, H, dh_p)
            ctx_g = torch.einsum("...ilhd,...jlh->...ijhd", v_g, w_g).reshape(*zn.shape[:-1], dp)
            upd = upd + self.gram_out(F.silu(self.gram_in(torch.cat((zn, ctx_g, zn * ctx_g), dim=-1))))
        return (z_pair + upd) * pm


# ==============================================================================
# 3. Size-Invariant Pair-Guided Spatio-Temporal Block (`SpatioTemporalBlockV3`)
# ==============================================================================
@dataclass
class LayerCacheV3:
    k_ring: torch.Tensor      # (B*N, H, W, dh)
    v_ring: torch.Tensor      # (B*N, H, W, dh)
    k_lag_ring: torch.Tensor  # (B, H, W_lag, N, dh)
    v_lag_ring: torch.Tensor  # (B, H, W_lag, N, dh)
    ptr: int
    filled: int
    lag_ptr: int = 0
    w_lag_ring: Optional[torch.Tensor] = None  # (B, W_lag, N) optional physical node weights for dual-MV parity


@dataclass
class PolicyStateV3:
    gru_h: torch.Tensor             # (2, B*N, d)
    ms_ema: torch.Tensor            # (B, N, d_ms)
    pair: Optional[PairCache]
    layers: list[LayerCacheV3]
    step: int
    gram_ema: Optional[torch.Tensor] = None  # (B, nmv, nmv, c_gram)
    pair_mid: Optional[MidPairCache] = None


def clone_expand_policy_state(
    state: Optional[PolicyStateV3],
    idx_b: torch.Tensor,
    K: int,
    *,
    B_orig: int,
    N: int,
    dst_device: Optional[torch.device] = None,
) -> Optional[PolicyStateV3]:
    """Slice `idx_b` units from `PolicyStateV3` and expand each into `K` independent clones.

    Transfers ONLY the unique `len(idx_b)` units across CPU<->CUDA (per-layer synced to keep
    Windows WSL2 WDDM DMA queues shallow) and performs `K`-fold expansion on `dst_device`.
    """
    if state is None:
        return None
    src_dev = state.gru_h.device
    tgt_dev = src_dev if dst_device is None else dst_device
    cross_dev = src_dev != tgt_dev
    idx = idx_b.to(device=src_dev, dtype=torch.long)
    K_int = int(K)
    Bu = int(idx.numel())
    B_new = Bu * K_int

    def _move_and_expand(t: torch.Tensor, batch_dim: int = 0) -> torch.Tensor:
        t_dst = t.to(device=tgt_dev).contiguous()
        if K_int > 1:
            t_dst = t_dst.repeat_interleave(K_int, dim=batch_dim).contiguous()
        else:
            t_dst = t_dst.clone()
        return t_dst

    # gru_h: (n_layers, B_orig * N, d)
    nl, _, d = state.gru_h.shape
    gh_u = state.gru_h.reshape(nl, B_orig, N, d)[:, idx]
    gh = _move_and_expand(gh_u, batch_dim=1).reshape(nl, B_new * N, d).contiguous()
    ms = _move_and_expand(state.ms_ema[idx], batch_dim=0)

    pair_new: Optional[PairCache] = None
    if state.pair is not None:
        pair_new = PairCache(
            ema=_move_and_expand(state.pair.ema[idx], batch_dim=0),
            km_ring=_move_and_expand(state.pair.km_ring[idx], batch_dim=0),
            ptr=state.pair.ptr,
            filled=state.pair.filled,
        )

    layers_new: list[LayerCacheV3] = []
    for lc in state.layers:
        _, H, W, dh = lc.k_ring.shape
        kr = _move_and_expand(lc.k_ring.reshape(B_orig, N, H, W, dh)[idx], batch_dim=0).reshape(B_new * N, H, W, dh).contiguous()
        vr = _move_and_expand(lc.v_ring.reshape(B_orig, N, H, W, dh)[idx], batch_dim=0).reshape(B_new * N, H, W, dh).contiguous()
        klr = _move_and_expand(lc.k_lag_ring[idx], batch_dim=0)
        vlr = _move_and_expand(lc.v_lag_ring[idx], batch_dim=0)
        wlr = _move_and_expand(lc.w_lag_ring[idx], batch_dim=0) if lc.w_lag_ring is not None else None
        if cross_dev:
            if tgt_dev.type == "cuda":
                torch.cuda.synchronize(tgt_dev)
            elif src_dev.type == "cuda":
                torch.cuda.synchronize(src_dev)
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

    gram_new: Optional[torch.Tensor] = None
    if state.gram_ema is not None:
        gram_new = _move_and_expand(state.gram_ema[idx], batch_dim=0)

    pair_mid_new: Optional[MidPairCache] = None
    if state.pair_mid is not None:
        pair_mid_new = MidPairCache(
            ema=_move_and_expand(state.pair_mid.ema[idx], batch_dim=0),
            km_ring=_move_and_expand(state.pair_mid.km_ring[idx], batch_dim=0),
            prev_cv=_move_and_expand(state.pair_mid.prev_cv[idx], batch_dim=0),
            prev_mv=_move_and_expand(state.pair_mid.prev_mv[idx], batch_dim=0),
            ptr=state.pair_mid.ptr,
            filled=state.pair_mid.filled,
        )

    return PolicyStateV3(
        gru_h=gh,
        ms_ema=ms,
        pair=pair_new,
        layers=layers_new,
        step=state.step,
        gram_ema=gram_new,
        pair_mid=pair_mid_new,
    )


class SpatioTemporalBlockV3(nn.Module):
    """Size-invariant pure-neural block:
      1. Causal Temporal Attention (w=256, RoPE, QK-Norm)
      2. Multi-Lag Cross-Channel Attention (12 lags 1..128) with learned Log-N temperature
      3. Pair-Guided Spatial Attention with learned Log-N temperature + Pairformer value injection
      4. SwiGLU FFN
    """

    def __init__(
        self,
        d: int,
        n_heads: int,
        d_pair: int = 32,
        d_gram: int = 16,
        window: int = 256,
        lags: tuple[int, ...] = DEFAULT_LAGS_V3,
    ) -> None:
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.h = n_heads
        self.dh = d // n_heads
        self.d_pair = d_pair
        self.d_gram = int(d_gram)
        self.window = window
        self.lags = tuple(lags)

        # 1. Temporal attention
        self.n_t = RMSNorm(d)
        self.qkv_t = nn.Linear(d, 3 * d, bias=False)
        self.qn_t = RMSNorm(self.dh)
        self.kn_t = RMSNorm(self.dh)
        self.out_t = nn.Linear(d, d, bias=False)

        # 2. Multi-lag cross-channel attention (12 dense lags + learned Log-N scaling)
        self.n_l = RMSNorm(d)
        self.q_l = nn.Linear(d, d, bias=False)
        self.kv_l = nn.Linear(d, 2 * d, bias=False)
        self.qn_l = RMSNorm(self.dh)
        self.kn_l = RMSNorm(self.dh)
        self.lag_bias = nn.Parameter(torch.zeros(n_heads, len(self.lags)))
        self.lag_pair_bias = nn.Parameter(torch.zeros(n_heads, len(self.lags)))
        self.z_lag_bias = nn.Linear(d_pair, n_heads * len(self.lags), bias=False)
        nn.init.zeros_(self.z_lag_bias.weight)
        self.log_n_scale_l = nn.Parameter(torch.full((n_heads,), 0.15))
        self.out_l = nn.Linear(d, d, bias=False)

        # 3. Spatial attention (learned Log-N scaling + z_pair bias + Pairformer cross-value injection)
        self.n_s = RMSNorm(d)
        self.qkv_s = nn.Linear(d, 3 * d, bias=False)
        self.qn_s = RMSNorm(self.dh)
        self.kn_s = RMSNorm(self.dh)
        self.pair_bias = nn.Parameter(torch.zeros(n_heads))
        self.log_n_scale_s = nn.Parameter(torch.full((n_heads,), 0.15))
        self.z_edge_bias = nn.Linear(d_pair, n_heads, bias=False)
        nn.init.normal_(self.z_edge_bias.weight, std=0.02)
        # Pure-neural 2-hop MV<->MV & CV<->CV shared-neighbor spatial attention bias
        # (asymmetric normal_ q x zero_ k -> exact 0.0 at warm-start with non-zero step-1 grad!)
        self.z_mv_q = nn.Linear(d_pair, n_heads, bias=False)
        self.z_mv_k = nn.Linear(d_pair, n_heads, bias=False)
        self.z_cv_q = nn.Linear(d_pair, n_heads, bias=False)
        self.z_cv_k = nn.Linear(d_pair, n_heads, bias=False)
        nn.init.normal_(self.z_mv_q.weight, std=0.05)
        nn.init.zeros_(self.z_mv_k.weight)
        nn.init.normal_(self.z_cv_q.weight, std=0.05)
        nn.init.zeros_(self.z_cv_k.weight)
        self.z_gram_bias = nn.Linear(self.d_gram, n_heads, bias=False)
        nn.init.zeros_(self.z_gram_bias.weight)
        self.out_s = nn.Linear(d, d, bias=False)

        # Pair-gated CV<->MV residual value injection with size-invariant edge-attentive pooling
        self.pv_att_heads = 4 if (d_pair % 4 == 0) else 1
        self.pv_cv_in = nn.Linear(d, d_pair, bias=False)
        self.pv_mv_in = nn.Linear(d, d_pair, bias=False)
        self.pv_edge_w = nn.Linear(d_pair, d_pair, bias=False)
        self.pv_att_c2m_e = nn.Linear(d_pair, self.pv_att_heads, bias=False)
        self.pv_att_c2m_cv = nn.Linear(d, self.pv_att_heads, bias=False)
        self.pv_att_m2c_e = nn.Linear(d_pair, self.pv_att_heads, bias=False)
        self.pv_att_m2c_mv = nn.Linear(d, self.pv_att_heads, bias=False)
        nn.init.zeros_(self.pv_att_c2m_e.weight)
        nn.init.zeros_(self.pv_att_c2m_cv.weight)
        nn.init.zeros_(self.pv_att_m2c_e.weight)
        nn.init.zeros_(self.pv_att_m2c_mv.weight)
        self.pv_cv_out = nn.Linear(d_pair, d, bias=False)
        self.pv_mv_out = nn.Linear(d_pair, d, bias=False)
        nn.init.normal_(self.pv_cv_out.weight, std=0.02 / math.sqrt(6.0))
        nn.init.normal_(self.pv_mv_out.weight, std=0.02 / math.sqrt(6.0))

        # 4. SwiGLU FFN
        self.n_f = RMSNorm(d)
        ff = int(round(d * 8 / 3 / 32) * 32)
        self.w12 = nn.Linear(d, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

        for lin in (self.out_t, self.out_l, self.out_s, self.w3):
            nn.init.normal_(lin.weight, std=0.02 / math.sqrt(8.0))

        cos_t, sin_t = _build_rope_tables(self.dh, MAX_ROPE_POS)
        self.register_buffer("_rope_cos", cos_t, persistent=False)
        self.register_buffer("_rope_sin", sin_t, persistent=False)
        self.register_buffer("_lag_t", torch.tensor(self.lags, dtype=torch.long), persistent=False)
        self.register_buffer("_w_ar", torch.arange(self.window, dtype=torch.long), persistent=False)
        self._seq_compiled: Optional[Any] = None
        self._step_compiled: Optional[Any] = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "SpatioTemporalBlockV3":
        saved = (self._seq_compiled, self._step_compiled)
        self._seq_compiled = None
        self._step_compiled = None
        try:
            cls = self.__class__
            dup = cls.__new__(cls)
            memo[id(self)] = dup
            for k, v in self.__dict__.items():
                setattr(dup, k, copy.deepcopy(v, memo))
            dup._seq_compiled = None
            dup._step_compiled = None
            return dup
        finally:
            self._seq_compiled, self._step_compiled = saved

    def set_compile_hooks(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        seq_mode: str = "default",
        step_mode: str = "default",
        seq_dynamic: bool = True,
        step_dynamic: Optional[bool] = None,
        backend: str = "inductor",
    ) -> None:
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
        if seq:
            seq_kw: dict[str, Any] = {"dynamic": bool(seq_dynamic), "backend": str(backend)}
            if str(backend) == "inductor":
                seq_kw["mode"] = str(seq_mode)
            self._seq_compiled = torch.compile(
                self._forward_seq_core,
                **seq_kw,
            )
        else:
            self._seq_compiled = None
        if step:
            sd = (str(step_mode) == "default") if step_dynamic is None else bool(step_dynamic)
            step_kw: dict[str, Any] = {"dynamic": sd, "backend": str(backend)}
            if str(backend) == "inductor":
                step_kw["mode"] = str(step_mode)
            self._step_compiled = torch.compile(
                self._forward_step_static,
                **step_kw,
            )
        else:
            self._step_compiled = None

    def _log_n_mult(self, on: torch.Tensor, alpha: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # on: (B, T, N) -> returns (B * T, h, 1, 1)
        n_act = on.float().sum(dim=-1).clamp_min(2.0)  # (B, T)
        log_r = torch.log(n_act / 16.0).reshape(-1, 1, 1, 1)  # (BT, 1, 1, 1)
        return (1.0 + alpha.float()[None, :, None, None] * log_r).clamp(0.5, 2.5).to(dtype)

    def _spatial_and_ffn(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        ncv: int,
        z_gram: Optional[torch.Tensor] = None,
        on_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, N, d = x.shape
        h, dh = self.h, self.dh
        bt = B * T
        on_w = on if on_weight is None else on_weight
        xn = self.n_s(x)
        q, k, v = self.qkv_s(xn).reshape(bt, N, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn_s(q), self.kn_s(k)
        q = q * self._log_n_mult(on_w, self.log_n_scale_s, q.dtype)

        on_k = (on.reshape(bt, N) > 0.5)[:, None, None, :]
        bias = pair_sym.reshape(bt, 1, N, N).to(q.dtype) * self.pair_bias.to(q.dtype)[None, :, None, None]

        cm = on[:, :, :ncv]
        mm = on[:, :, ncv:]
        w_mv = on_w[:, :, ncv:]
        nmv = N - ncv
        z_bt = z_pair.reshape(bt, ncv, nmv, self.d_pair)
        pm_bt = (cm[..., :, None] * mm[..., None, :]).reshape(bt, ncv, nmv, 1).to(q.dtype)
        zb = self.z_edge_bias(z_bt).to(q.dtype).permute(0, 3, 1, 2)
        bias = bias.clone()
        bias[:, :, :ncv, ncv:] = bias[:, :, :ncv, ncv:] + zb
        bias[:, :, ncv:, :ncv] = bias[:, :, ncv:, :ncv] + zb.transpose(-1, -2)

        # 2-hop MV<->MV and CV<->CV shared-neighbor coupling bias (size-invariant via physical active counts)
        n_cv_s = cm.float().sum(dim=-1).clamp_min(1.0).sqrt().reshape(bt, 1, 1, 1).to(q.dtype)
        n_mv_s = w_mv.float().sum(dim=-1).clamp_min(1.0).sqrt().reshape(bt, 1, 1, 1).to(q.dtype)
        zmq = self.z_mv_q(z_bt).to(q.dtype) * pm_bt
        zmk = self.z_mv_k(z_bt).to(q.dtype) * pm_bt
        b_mm_r = torch.einsum("bikh,bilh->bhkl", zmq, zmk) / n_cv_s
        b_mm = 4.0 * torch.tanh(0.125 * (b_mm_r + b_mm_r.transpose(-1, -2)))
        zcq = self.z_cv_q(z_bt).to(q.dtype) * pm_bt
        zck = self.z_cv_k(z_bt).to(q.dtype) * pm_bt
        zcq_w = zcq * w_mv.reshape(bt, 1, nmv, 1).to(q.dtype)
        b_cc_r = torch.einsum("bikh,bjkh->bhij", zcq_w, zck) / n_mv_s
        b_cc = 4.0 * torch.tanh(0.125 * (b_cc_r + b_cc_r.transpose(-1, -2)))
        bias[:, :, :ncv, :ncv] = bias[:, :, :ncv, :ncv] + b_cc
        bias[:, :, ncv:, ncv:] = bias[:, :, ncv:, ncv:] + b_mm
        if z_gram is not None:
            mm_p = (mm[..., :, None] * mm[..., None, :]).reshape(bt, 1, nmv, nmv).to(q.dtype)
            zg_b = self.z_gram_bias(z_gram.reshape(bt, nmv, nmv, self.d_gram)).to(q.dtype).permute(0, 3, 1, 2) * mm_p
            bias[:, :, ncv:, ncv:] = bias[:, :, ncv:, ncv:] + zg_b
        log_on_k = torch.log(on_w.float().clamp_min(1e-6)).reshape(bt, 1, 1, N).to(bias.dtype)
        bias = bias + log_on_k
        bias = bias.masked_fill(~on_k, -1e4).contiguous()

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = y.transpose(1, 2).reshape(B, T, N, d)

        # Pairformer-style pair-gated cross-channel value injection with size-invariant edge attention
        Hp = self.pv_att_heads
        dh_p = self.d_pair // Hp
        xn_cv = xn[:, :, :ncv]
        xn_mv = xn[:, :, ncv:]
        cv_v = self.pv_cv_in(xn_cv) * cm[..., None]
        mv_v = self.pv_mv_in(xn_mv) * mm[..., None]
        ew = torch.tanh(self.pv_edge_w(z_pair)) * (cm[..., :, None] * mm[..., None, :])[..., None]
        ew_h = ew.reshape(B, T, ncv, N - ncv, Hp, dh_p)
        e_c2m = self.pv_att_c2m_e(z_pair) + self.pv_att_c2m_cv(xn_cv).unsqueeze(-2)
        w_c2m = torch.softmax(e_c2m.float().masked_fill(~(cm > 0.5)[..., :, None, None], -1e4), dim=-3).to(ew.dtype) * cm[..., :, None, None]
        e_m2c = (self.pv_att_m2c_e(z_pair) + self.pv_att_m2c_mv(xn_mv).unsqueeze(-3)).float()
        e_m2c = e_m2c + torch.log(w_mv.float().clamp_min(1e-6))[..., None, :, None]
        w_m2c = torch.softmax(e_m2c.masked_fill(~(mm > 0.5)[..., None, :, None], -1e4), dim=-2).to(ew.dtype) * mm[..., None, :, None]
        d_mv = self.pv_mv_out(torch.einsum("btijd,btid->btjd", (ew_h * w_c2m.unsqueeze(-1)).reshape_as(ew), cv_v)) * mm[..., None]
        d_cv = self.pv_cv_out(torch.einsum("btijd,btjd->btid", (ew_h * w_m2c.unsqueeze(-1)).reshape_as(ew), mv_v)) * cm[..., None]

        x = x + (self.out_s(y) + torch.cat((d_cv, d_mv), dim=2)) * on[..., None]

        u, g = self.w12(self.n_f(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u) * on[..., None]
        return x

    def _forward_seq_core(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        cos_base: torch.Tensor,
        sin_base: torch.Tensor,
        z_gram: Optional[torch.Tensor] = None,
        on_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, N, d = x.shape
        ncv = z_pair.shape[2]
        h, dh = self.h, self.dh
        on_w = on if on_weight is None else on_weight

        # 1. Temporal attention
        xt = self.n_t(x).transpose(1, 2).reshape(B * N, T, d)
        q, k, v = self.qkv_t(xt).reshape(B * N, T, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn_t(q), self.kn_t(k)
        cos = cos_base.to(q.dtype)
        sin = sin_base.to(q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

        # Branchless windowed-causal SDPA mask (identical to `is_causal=True` when `T <= window`,
        # avoiding `2 <= T <= window` TorchDynamo recompiles across `T = 192..288`).
        ti = torch.arange(T, device=x.device)
        diff = ti[:, None] - ti[None, :]
        cmask = (diff >= 0) & (diff < self.window)
        yt = F.scaled_dot_product_attention(q, k, v, attn_mask=cmask)
        yt = yt.transpose(1, 2).reshape(B, N, T, d).transpose(1, 2)
        x = x + self.out_t(yt) * on[..., None]

        # 2. Multi-lag cross-channel attention with Log-N scaling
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

        ql_bt = ql.reshape(B * T, h, N, dh) * self._log_n_mult(on_w, self.log_n_scale_l, ql.dtype)
        dt_q = ql_bt.dtype
        lb = self.lag_bias.to(dt_q)[None, :, None, :, None]
        pb = pair_sym.to(dt_q).reshape(B * T, 1, N, 1, N) * self.lag_pair_bias.to(dt_q)[None, :, None, :, None]
        abias_5d = lb + pb
        zlb = self.z_lag_bias(z_pair).to(dt_q).reshape(B * T, ncv, N - ncv, h, L).permute(0, 3, 1, 4, 2)
        abias_5d[:, :, :ncv, :, ncv:] = abias_5d[:, :, :ncv, :, ncv:] + zlb
        abias_5d[:, :, ncv:, :, :ncv] = abias_5d[:, :, ncv:, :, :ncv] + zlb.permute(0, 1, 4, 3, 2)
        abias = abias_5d.reshape(B * T, h, N, L * N)
        on_w_pad = F.pad(on_w, (0, 0, max_lag, 0))
        log_w_g = torch.log(on_w_pad[:, t_idx].float().clamp_min(1e-6)).reshape(B * T, 1, 1, L * N).to(dt_q)
        abias = abias + log_w_g
        has_any = on_g.any(dim=-1, keepdim=True)
        safe_mask = on_g | (~has_any)
        abias = abias.masked_fill(~safe_mask, -1e4).contiguous()
        yl = F.scaled_dot_product_attention(ql_bt, kl_g, vl_g, attn_mask=abias)
        yl = yl.transpose(1, 2).reshape(B, T, N, d)
        yl = yl * has_any.reshape(B, T, 1, 1).to(yl.dtype)
        x = x + self.out_l(yl) * on[..., None]

        return self._spatial_and_ffn(x, on, pair_sym, z_pair, ncv, z_gram=z_gram, on_weight=on_w)

    def forward_seq(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        ncv: int,
        *,
        z_gram: Optional[torch.Tensor] = None,
        t_offset: int = 0,
        on_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, N, _ = x.shape
        cos_base = self._rope_cos[t_offset : t_offset + T]
        sin_base = self._rope_sin[t_offset : t_offset + T]
        on_w = on.clone() if on_weight is None else on_weight
        can_comp = (self._seq_compiled is not None) and (B >= 2) and (T >= 2) and (ncv >= 2) and ((N - ncv) >= 2)
        if can_comp:
            assert self._seq_compiled is not None
            return self._seq_compiled(
                x.contiguous(),
                on.contiguous(),
                pair_sym.contiguous(),
                z_pair.contiguous(),
                cos_base,
                sin_base,
                z_gram.contiguous() if z_gram is not None else None,
                on_w.contiguous(),
            )
        return self._forward_seq_core(x, on, pair_sym, z_pair, cos_base, sin_base, z_gram, on_w)

    def _forward_step_static(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        k_lag_ring: torch.Tensor,
        v_lag_ring: torch.Tensor,
        s_t: torch.Tensor,
        ptr_t: torch.Tensor,
        lptr_t: torch.Tensor,
        filled_t: torch.Tensor,
        z_gram: Optional[torch.Tensor] = None,
        on_weight: Optional[torch.Tensor] = None,
        w_lag_ring: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Static-shape, branchless, zero-Python-int step core for `torch.compile` / CUDA Graphs."""
        B, _, N, d = x.shape
        ncv = z_pair.shape[2]
        h, dh, W = self.h, self.dh, self.window
        W_lag = self.lags[-1] + 1
        on_w = on if on_weight is None else on_weight

        # 1. Temporal attention with static-shape ring KV cache
        xt = self.n_t(x).reshape(B * N, 1, d)
        q, k, v = self.qkv_t(xt).reshape(B * N, 1, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn_t(q), self.kn_t(k)

        cos = self._rope_cos.index_select(0, s_t).to(q.dtype)
        sin = self._rope_sin.index_select(0, s_t).to(q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

        k_ring.index_copy_(2, ptr_t, k.to(k_ring.dtype))
        v_ring.index_copy_(2, ptr_t, v.to(v_ring.dtype))

        t_mask = (self._w_ar < filled_t).view(1, 1, 1, W)
        yt = F.scaled_dot_product_attention(q, k_ring.to(q.dtype), v_ring.to(q.dtype), attn_mask=t_mask)
        yt = yt.transpose(1, 2).reshape(B, N, 1, d).transpose(1, 2)
        x = x + self.out_t(yt) * on[..., None]

        # 2. Multi-lag cross-channel attention with Log-N scaling (branchless static shape; bit-exact at step=0)
        xl = self.n_l(x)
        ql = self.qn_l(self.q_l(xl).reshape(B, 1, N, h, dh)).permute(0, 1, 3, 2, 4)[:, 0]
        ql = ql * self._log_n_mult(on_w, self.log_n_scale_l, ql.dtype)
        kl, vl = self.kv_l(xl).reshape(B, 1, N, 2, h, dh).permute(3, 0, 1, 4, 2, 5).unbind(0)
        kl = self.kn_l(kl)[:, 0]
        vl = vl[:, 0]

        L = len(self.lags)
        idx_t = torch.remainder(lptr_t - self._lag_t, W_lag)
        ok_t = self._lag_t < filled_t
        kl_g = k_lag_ring.index_select(2, idx_t).reshape(B, h, L * N, dh).to(ql.dtype)
        vl_g = v_lag_ring.index_select(2, idx_t).reshape(B, h, L * N, dh).to(ql.dtype)
        if w_lag_ring is not None:
            w_hist = w_lag_ring.index_select(1, idx_t)
            valid_g = (ok_t[None, :, None] & (w_hist > 0.0)).reshape(B, 1, 1, L * N)
        else:
            on_l = on[:, 0] > 0.5
            w_hist = None
            valid_g = (ok_t[None, :, None] & on_l[:, None, :]).reshape(B, 1, 1, L * N)
        has_any = valid_g.any(dim=-1, keepdim=True)
        safe_g = valid_g | (~has_any)
        dt_q = ql.dtype
        lb = self.lag_bias.to(dt_q)[None, :, None, :, None].expand(B, h, N, L, N)
        pb = pair_sym[:, 0, None, :, None, :].to(dt_q) * self.lag_pair_bias.to(dt_q)[None, :, None, :, None]
        abias_5d = lb + pb
        zlb = self.z_lag_bias(z_pair[:, 0]).to(dt_q).reshape(B, ncv, N - ncv, h, L).permute(0, 3, 1, 4, 2)
        abias_5d[:, :, :ncv, :, ncv:] = abias_5d[:, :, :ncv, :, ncv:] + zlb
        abias_5d[:, :, ncv:, :, :ncv] = abias_5d[:, :, ncv:, :, :ncv] + zlb.permute(0, 1, 4, 3, 2)
        abias = abias_5d.reshape(B, h, N, L * N)
        if w_hist is not None:
            log_w_g = torch.log(w_hist.float().clamp_min(1e-6)).reshape(B, 1, 1, L * N).to(dt_q)
            abias = abias + log_w_g
        abias = abias.masked_fill(~safe_g, -1e4).contiguous()
        yl = F.scaled_dot_product_attention(ql, kl_g, vl_g, attn_mask=abias)
        yl = yl.transpose(1, 2).reshape(B, 1, N, d)
        yl = yl * has_any.reshape(B, 1, 1, 1).to(yl.dtype)
        x = x + self.out_l(yl) * on[..., None]

        k_lag_ring.index_copy_(2, lptr_t, kl.unsqueeze(2).to(k_lag_ring.dtype))
        v_lag_ring.index_copy_(2, lptr_t, vl.unsqueeze(2).to(v_lag_ring.dtype))
        if w_lag_ring is not None:
            w_lag_ring.index_copy_(1, lptr_t, on_w[:, 0:1].float())

        return self._spatial_and_ffn(x, on, pair_sym, z_pair, ncv, z_gram=z_gram, on_weight=on_w)

    def forward_step(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        pair_sym: torch.Tensor,
        z_pair: torch.Tensor,
        ncv: int,
        cache: Optional[LayerCacheV3],
        step: int,
        z_gram: Optional[torch.Tensor] = None,
        on_weight: Optional[torch.Tensor] = None,
        step_meta: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, LayerCacheV3]:
        B, _, N, d = x.shape
        h, dh, W = self.h, self.dh, self.window
        W_lag = self.lags[-1] + 1
        on_w = on.clone() if (on_weight is None and (self._step_compiled is not None or step_meta is not None)) else (on if on_weight is None else on_weight)

        if self._step_compiled is not None or step_meta is not None:
            ring_dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype
            )
            if cache is None:
                cache = LayerCacheV3(
                    k_ring=torch.zeros(B * N, h, W, dh, device=x.device, dtype=ring_dtype),
                    v_ring=torch.zeros(B * N, h, W, dh, device=x.device, dtype=ring_dtype),
                    k_lag_ring=torch.zeros(B, h, W_lag, N, dh, device=x.device, dtype=ring_dtype),
                    v_lag_ring=torch.zeros(B, h, W_lag, N, dh, device=x.device, dtype=ring_dtype),
                    ptr=0,
                    filled=0,
                    lag_ptr=0,
                    w_lag_ring=torch.zeros(B, W_lag, N, device=x.device, dtype=torch.float32),
                )
            elif cache.w_lag_ring is None:
                cache.w_lag_ring = on[:, 0:1].float().expand(B, W_lag, N).contiguous()
            s_clamped = step if step < MAX_ROPE_POS else (step % MAX_ROPE_POS)
            ptr = cache.ptr
            lptr = cache.lag_ptr
            filled = min(cache.filled + 1, max(W, W_lag))
            if step_meta is not None:
                s_t, ptr_t, lptr_t, filled_t = step_meta
            else:
                meta4 = torch.tensor([s_clamped, ptr, lptr, filled], device=x.device, dtype=torch.long)
                s_t, ptr_t, lptr_t, filled_t = meta4[0:1], meta4[1:2], meta4[2:3], meta4[3:4]
            can_comp = (self._step_compiled is not None) and (B >= 2) and (ncv >= 2) and ((N - ncv) >= 2)
            step_fn = self._step_compiled if can_comp else self._forward_step_static
            if can_comp:
                x = step_fn(
                    x.contiguous(),
                    on.contiguous(),
                    pair_sym.contiguous(),
                    z_pair.contiguous(),
                    cache.k_ring,
                    cache.v_ring,
                    cache.k_lag_ring,
                    cache.v_lag_ring,
                    s_t,
                    ptr_t,
                    lptr_t,
                    filled_t,
                    z_gram.contiguous() if z_gram is not None else None,
                    on_w.contiguous(),
                    cache.w_lag_ring,
                )
            else:
                x = step_fn(
                    x,
                    on,
                    pair_sym,
                    z_pair,
                    cache.k_ring,
                    cache.v_ring,
                    cache.k_lag_ring,
                    cache.v_lag_ring,
                    s_t,
                    ptr_t,
                    lptr_t,
                    filled_t,
                    z_gram,
                    on_w,
                    cache.w_lag_ring,
                )
            cache.ptr = (ptr + 1) % W
            cache.lag_ptr = (lptr + 1) % W_lag
            cache.filled = filled
            return x, cache

        # 1. Temporal attention with ring KV cache (eager fast path)
        xt = self.n_t(x).reshape(B * N, 1, d)
        q, k, v = self.qkv_t(xt).reshape(B * N, 1, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn_t(q), self.kn_t(k)

        if cache is None:
            cache = LayerCacheV3(
                k_ring=torch.zeros(B * N, h, W, dh, device=x.device, dtype=q.dtype),
                v_ring=torch.zeros(B * N, h, W, dh, device=x.device, dtype=q.dtype),
                k_lag_ring=torch.zeros(B, h, W_lag, N, dh, device=x.device, dtype=q.dtype),
                v_lag_ring=torch.zeros(B, h, W_lag, N, dh, device=x.device, dtype=q.dtype),
                ptr=0,
                filled=0,
                lag_ptr=0,
                w_lag_ring=(
                    torch.zeros(B, W_lag, N, device=x.device, dtype=torch.float32)
                    if on_weight is not None
                    else None
                ),
            )
        elif on_weight is not None and cache.w_lag_ring is None:
            cache.w_lag_ring = torch.ones(B, W_lag, N, device=x.device, dtype=torch.float32)
        s_clamped = step if step < MAX_ROPE_POS else (step % MAX_ROPE_POS)
        cos = self._rope_cos[s_clamped : s_clamped + 1].to(q.dtype)
        sin = self._rope_sin[s_clamped : s_clamped + 1].to(q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

        ptr = cache.ptr
        cache.k_ring[:, :, ptr] = k[:, :, 0]
        cache.v_ring[:, :, ptr] = v[:, :, 0]
        # Temporal ring has capacity W while multi-lag ring has capacity W_lag = max(lags) + 1.
        # Keep `filled` counting up to max(W, W_lag) so short-window configs (`W <= max(lags)`)
        # still expose all valid lags (`lag < filled`) while temporal attention uses `filled < W`.
        filled = min(cache.filled + 1, max(W, W_lag))

        if filled < W:
            k_att = cache.k_ring[:, :, :filled]
            v_att = cache.v_ring[:, :, :filled]
        else:
            k_att = cache.k_ring
            v_att = cache.v_ring
        yt = F.scaled_dot_product_attention(q, k_att, v_att)
        yt = yt.transpose(1, 2).reshape(B, N, 1, d).transpose(1, 2)
        x = x + self.out_t(yt) * on[..., None]

        # 2. Multi-lag cross-channel attention with Log-N scaling
        xl = self.n_l(x)
        ql = self.qn_l(self.q_l(xl).reshape(B, 1, N, h, dh)).permute(0, 1, 3, 2, 4)[:, 0]
        ql = ql * self._log_n_mult(on_w, self.log_n_scale_l, ql.dtype)
        kl, vl = self.kv_l(xl).reshape(B, 1, N, 2, h, dh).permute(3, 0, 1, 4, 2, 5).unbind(0)
        kl = self.kn_l(kl)[:, 0]
        vl = vl[:, 0]

        L = len(self.lags)
        lptr = cache.lag_ptr
        if filled > self.lags[0]:
            idx_t = (lptr - self._lag_t) % W_lag
            ok_t = self._lag_t < filled
            kl_g = cache.k_lag_ring.index_select(2, idx_t).reshape(B, h, L * N, dh)
            vl_g = cache.v_lag_ring.index_select(2, idx_t).reshape(B, h, L * N, dh)
            if cache.w_lag_ring is not None:
                w_hist = cache.w_lag_ring.index_select(1, idx_t)  # (B, L, N)
                valid_g = (ok_t[None, :, None] & (w_hist > 0.0)).reshape(B, 1, 1, L * N)
            else:
                on_l = on[:, 0] > 0.5  # (B, N)
                w_hist = None
                valid_g = (ok_t[None, :, None] & on_l[:, None, :]).reshape(B, 1, 1, L * N)
            has_any = valid_g.any(dim=-1, keepdim=True)
            safe_g = valid_g | (~has_any)
            dt_q = ql.dtype
            lb = self.lag_bias.to(dt_q)[None, :, None, :, None].expand(B, h, N, L, N)
            pb = pair_sym[:, 0, None, :, None, :].to(dt_q) * self.lag_pair_bias.to(dt_q)[None, :, None, :, None]
            abias_5d = lb + pb
            zlb = self.z_lag_bias(z_pair[:, 0]).to(dt_q).reshape(B, ncv, N - ncv, h, L).permute(0, 3, 1, 4, 2)
            abias_5d[:, :, :ncv, :, ncv:] = abias_5d[:, :, :ncv, :, ncv:] + zlb
            abias_5d[:, :, ncv:, :, :ncv] = abias_5d[:, :, ncv:, :, :ncv] + zlb.permute(0, 1, 4, 3, 2)
            abias = abias_5d.reshape(B, h, N, L * N)
            if w_hist is not None:
                log_w_g = torch.log(w_hist.float().clamp_min(1e-6)).reshape(B, 1, 1, L * N).to(dt_q)
                abias = abias + log_w_g
            abias = abias.masked_fill(~safe_g, -1e4)
            yl = F.scaled_dot_product_attention(ql, kl_g, vl_g, attn_mask=abias)
            yl = yl.transpose(1, 2).reshape(B, 1, N, d)
            yl = yl * has_any.reshape(B, 1, 1, 1).to(yl.dtype)
            x = x + self.out_l(yl) * on[..., None]

        cache.k_lag_ring[:, :, lptr] = kl
        cache.v_lag_ring[:, :, lptr] = vl
        if cache.w_lag_ring is not None:
            cache.w_lag_ring[:, lptr] = on_w[:, 0].float()
        cache.ptr = (ptr + 1) % W
        cache.lag_ptr = (lptr + 1) % W_lag
        cache.filled = filled

        x = self._spatial_and_ffn(x, on, pair_sym, z_pair, ncv, z_gram=z_gram, on_weight=on_weight)
        return x, cache


# ==============================================================================
# 4. Standalone Pure-Neural Policy (`DenseAPCNetV3`)
# ==============================================================================
class DenseAPCNetV3(nn.Module):
    """Standalone pure end-to-end neural APC policy (zero formulas at deploy).

    Scaling configs:
      - ~18M (`d=320, n_layers=8, n_heads=8, d_pair=32`) — RTX 4090 16GB 24x7
      - ~48M (`d=448, n_layers=10, n_heads=8, d_pair=48`) — RTX 5090 24GB
    """

    def __init__(
        self,
        d: int = 320,
        n_layers: int = 8,
        n_heads: int = 8,
        d_pair: int = 32,
        window: int = 256,
        lags: tuple[int, ...] = DEFAULT_LAGS_V3,
        pair_lags: Optional[tuple[int, ...]] = None,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_pair = int(d_pair)
        self.window = int(window)
        self.lags = tuple(lags)
        self.pair_lags = (
            tuple(pair_lags)
            if pair_lags is not None
            else tuple(x for x in DEFAULT_PAIR_LAGS_V3 if x <= max(self.lags))
        )
        if not self.pair_lags:
            self.pair_lags = self.lags
        self.refine_at = max(1, self.n_layers // 2)

        self.cv_enc = nn.Sequential(nn.Linear(CF_V2, d), nn.SiLU(), nn.Linear(d, d))
        self.mv_enc = nn.Sequential(nn.Linear(MF_V2, d), nn.SiLU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)

        # Dual pure-neural infinite-horizon memory: 2-layer residual GRU + learned 4-timescale EMA bank
        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02)
        self.ms_mem = LearnedMultiScaleMemory(d)

        # 12-lag pure neural pair memory + MV-MV co-movement Gram memory + 2-stage Pairformer axial edge decoupling
        # + mid-network innovation-differenced residual pair memory (`pair_mem_mid`)
        self.pair_mem = NeuralPairMemoryV3(d=d, d_pair=d_pair, pair_lags=self.pair_lags)
        self.mv_gram = NeuralMVGramV3(d=d, d_gram=16, k_gram=8)
        self.pair_axial0 = AxialPairMixV3(d_pair=d_pair, d_gram=16)
        self.pair_refiner = PairRefinerV3(d=d, d_pair=d_pair)
        self.pair_mem_mid = ResidualPairMemoryV3(d=d, d_pair=d_pair, pair_lags=self.pair_lags)
        self.pair_axial1 = AxialPairMixV3(d_pair=d_pair, d_gram=16)

        self.blocks = nn.ModuleList(
            [
                SpatioTemporalBlockV3(d, n_heads, d_pair=d_pair, d_gram=16, window=window, lags=self.lags)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d)

        # Dual-scale precision policy mean + pure-neural local/plant-wide amplitude gates + learned exploration std
        self.mu_coarse = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.mu_fine = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.mu_gate = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.plant_gate = nn.Sequential(nn.Linear(2 * d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.log_std_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.mu_coarse[-1].weight)
        nn.init.zeros_(self.mu_coarse[-1].bias)
        nn.init.zeros_(self.mu_fine[-1].weight)
        nn.init.zeros_(self.mu_fine[-1].bias)
        nn.init.zeros_(self.mu_gate[-1].weight)
        nn.init.zeros_(self.mu_gate[-1].bias)
        nn.init.zeros_(self.plant_gate[-1].weight)
        nn.init.zeros_(self.plant_gate[-1].bias)
        nn.init.zeros_(self.log_std_head[-1].weight)
        nn.init.constant_(self.log_std_head[-1].bias, -2.2)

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

    def _readout(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Size-invariant plant-wide CV alarm pool (max + mean over active CVs, zero 1/N dilution!)
        cm_ok = (cv_mask > 0.5)[..., None]
        has_cv = (cv_mask.sum(dim=-1, keepdim=True) > 0.5).to(h_cv.dtype)
        cv_max = h_cv.masked_fill(~cm_ok, -1e4).amax(dim=-2) * has_cv
        cv_mean = (h_cv * cv_mask[..., None]).sum(dim=-2) / cv_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_logit = self.plant_gate(torch.cat((cv_max, cv_mean), dim=-1))  # (..., 1)
        damp = 2.0 * torch.sigmoid(self.mu_gate(h_mv)[..., 0] + p_logit)
        mu = damp * (self.mu_coarse(h_mv)[..., 0] + 0.15 * torch.tanh(self.mu_fine(h_mv)[..., 0])) * mv_mask
        log_std = self.log_std_head(h_mv)[..., 0].clamp(LOG_STD_MIN, LOG_STD_MAX) * mv_mask + (-2.2) * (1.0 - mv_mask)
        return mu, log_std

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
        ms_ema0: Optional[torch.Tensor] = None,
        pair_state0: Optional[PairCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        chunk_len: int = 128,
        return_gram: bool = False,
    ) -> tuple[Any, ...]:
        """Compute ONLY exact recurrent prefix states `(gru_hn, ms_end, pair_end[, gram_end])` in chunks,
        skipping all Transformer blocks & pair projections (~20x lower FLOPs/VRAM on 720-step prefixes).
        """
        B, T, ncv, _ = cv_feat.shape
        nmv = mv_feat.shape[2]
        N = ncv + nmv
        assert T > 0, "warmup_prefix_state requires T > 0"
        gh = gru_h0
        ms = ms_ema0
        ps = pair_state0
        gr = gram_ema0
        step_c = max(1, int(chunk_len))
        for s0 in range(0, T, step_c):
            s1 = min(s0 + step_c, T)
            Lc = s1 - s0
            x, on = self._embed(
                cv_feat[:, s0:s1], mv_feat[:, s0:s1], cv_mask[:, s0:s1], mv_mask[:, s0:s1]
            )
            xg = self.gru_norm(x).transpose(1, 2).reshape(B * N, Lc, self.d)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                g_out, gh = self.gru(xg.float(), gh.float() if gh is not None else None)
            g_out = g_out.to(x.dtype).reshape(B, N, Lc, self.d).transpose(1, 2)
            ms_delta, ms = self.ms_mem.forward_seq(x, on, state0=ms)
            x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]
            _, _, _, ps = self.pair_mem.forward_seq(
                x[:, :, :ncv],
                x[:, :, ncv:],
                pairing[:, s0:s1],
                cv_mask[:, s0:s1],
                mv_mask[:, s0:s1],
                pair_state0=ps,
                need_output=False,
            )
            _, gr = self.mv_gram.forward_seq(
                x[:, :, ncv:],
                mv_mask[:, s0:s1],
                state0=gr,
                need_output=False,
            )
            if x.device.type == "cuda":
                torch.cuda.synchronize(x.device)
        assert gh is not None and ms is not None and ps is not None and gr is not None
        if return_gram:
            return gh, ms, ps, gr
        return gh, ms, ps

    def forward_seq(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        ms_ema0: Optional[torch.Tensor] = None,
        pair_state0: Optional[PairCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        t_offset: int = 0,
        grad_ckpt: bool = False,
        sync_layers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PairCache]:
        """Full sequence forward -> `(mu, log_std, h_cv, h_mv, z_pair, gru_hn, ms_end, pair_end)`."""
        B, T, ncv, _ = cv_feat.shape
        nmv = mv_feat.shape[2]
        N = ncv + nmv
        x, on = self._embed(cv_feat, mv_feat, cv_mask, mv_mask)

        # 2-layer per-token GRU + learned 4-timescale causal exponential bank
        xg = self.gru_norm(x).transpose(1, 2).reshape(B * N, T, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, gru_hn = self.gru(xg.float(), gru_h0.float() if gru_h0 is not None else None)
        g_out = g_out.to(x.dtype).reshape(B, N, T, self.d).transpose(1, 2)
        ms_delta, ms_end = self.ms_mem.forward_seq(x, on, state0=ms_ema0)
        x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]

        # 12-lag pure neural pair memory + MV-MV co-movement Gram memory + early axial edge decoupling
        z_pair, d_cv, d_mv, pair_end = self.pair_mem.forward_seq(
            x[:, :, :ncv], x[:, :, ncv:], pairing, cv_mask, mv_mask, pair_state0=pair_state0
        )
        z_gram, _ = self.mv_gram.forward_seq(x[:, :, ncv:], mv_mask, state0=gram_ema0)
        z_pair = self.pair_axial0(z_pair, cv_mask, mv_mask, z_gram=z_gram)
        x = x + torch.cat((d_cv, d_mv), dim=2)

        pair_sym = self._build_pair_sym(pairing)
        use_ckpt = bool(grad_ckpt) and torch.is_grad_enabled()
        for li, blk in enumerate(self.blocks):
            if li == self.refine_at:
                z_pair = self.pair_refiner(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask)
                if use_ckpt:
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda hc_, hm_, zp_, cm_, mm_: self.pair_mem_mid.forward_seq(
                            hc_, hm_, zp_, cm_, mm_
                        )[0],
                        x[:, :, :ncv],
                        x[:, :, ncv:],
                        z_pair,
                        cv_mask,
                        mv_mask,
                        use_reentrant=False,
                    )
                else:
                    z_pair, _ = self.pair_mem_mid.forward_seq(
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask
                    )
                z_pair = self.pair_axial1(z_pair, cv_mask, mv_mask, z_gram=z_gram)
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    lambda x_, on_, ps_, zp_, zg_, b_=blk: b_.forward_seq(
                        x_, on_, ps_, zp_, ncv, z_gram=zg_, t_offset=t_offset
                    ),
                    x,
                    on,
                    pair_sym,
                    z_pair,
                    z_gram,
                    use_reentrant=False,
                )
            else:
                x = blk.forward_seq(x, on, pair_sym, z_pair, ncv, z_gram=z_gram, t_offset=t_offset)
            if sync_layers and x.device.type == "cuda" and (li % 2 == 1):
                torch.cuda.synchronize(x.device)
                if x.requires_grad:
                    x.register_hook(lambda g: (torch.cuda.synchronize(g.device), g)[1])

        x = self.final_norm(x) * on[..., None]
        h_cv = x[:, :, :ncv]
        h_mv = x[:, :, ncv:]
        mu, log_std = self._readout(h_cv, h_mv, cv_mask, mv_mask)
        return mu, log_std, h_cv, h_mv, z_pair, gru_hn, ms_end, pair_end

    def forward_step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state: Optional[PolicyStateV3] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PolicyStateV3]:
        """Exact O(W) single-step forward -> `(mu, log_std, h_cv, h_mv, z_pair, new_state)`."""
        B, ncv, _ = cv_feat.shape
        nmv = mv_feat.shape[1]
        N = ncv + nmv
        x, on = self._embed(cv_feat[:, None], mv_feat[:, None], cv_mask[:, None], mv_mask[:, None])

        if state is None:
            gru_h0 = x.new_zeros(2, B * N, self.d, dtype=torch.float32)
            ms_ema0: Optional[torch.Tensor] = None
            pair_cache: Optional[PairCache] = None
            gram_ema0: Optional[torch.Tensor] = None
            pair_mid_cache: Optional[MidPairCache] = None
            layer_caches: list[Optional[LayerCacheV3]] = [None] * self.n_layers
            step = 0
        else:
            gru_h0 = state.gru_h
            ms_ema0 = state.ms_ema
            pair_cache = state.pair
            gram_ema0 = state.gram_ema
            pair_mid_cache = state.pair_mid
            layer_caches = list(state.layers)
            step = state.step

        xg = self.gru_norm(x).reshape(B * N, 1, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, gru_hn = self.gru(xg.float(), gru_h0.float())
        g_out = g_out.to(x.dtype).reshape(B, 1, N, self.d)
        ms_delta, ms_next = self.ms_mem.forward_step(x, on, ms_ema0)
        x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]

        z_pair, d_cv, d_mv, pair_next = self.pair_mem.forward_step(
            x[:, :, :ncv], x[:, :, ncv:], pairing[:, None], cv_mask[:, None], mv_mask[:, None], pair_cache
        )
        z_gram, gram_next = self.mv_gram.forward_step(x[:, :, ncv:], mv_mask[:, None], gram_ema0)
        z_pair = self.pair_axial0(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram)
        x = x + torch.cat((d_cv, d_mv), dim=2)

        pair_sym = self._build_pair_sym(pairing[:, None])
        new_caches: list[LayerCacheV3] = []
        pair_mid_next: Optional[MidPairCache] = pair_mid_cache
        for li, (blk, lc) in enumerate(zip(self.blocks, layer_caches)):
            if li == self.refine_at:
                z_pair = self.pair_refiner(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None])
                z_pair, pair_mid_next = self.pair_mem_mid.forward_step(
                    x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None], pair_mid_cache
                )
                z_pair = self.pair_axial1(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram)
            x, nlc = blk.forward_step(x, on, pair_sym, z_pair, ncv, lc, step, z_gram=z_gram)
            new_caches.append(nlc)

        x = self.final_norm(x) * on[..., None]
        h_cv = x[:, 0, :ncv]
        h_mv = x[:, 0, ncv:]
        mu, log_std = self._readout(h_cv, h_mv, cv_mask, mv_mask)
        return (
            mu,
            log_std,
            h_cv,
            h_mv,
            z_pair[:, 0],
            PolicyStateV3(
                gru_h=gru_hn,
                ms_ema=ms_next,
                pair=pair_next,
                layers=new_caches,
                step=step + 1,
                gram_ema=gram_next,
                pair_mid=pair_mid_next,
            ),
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
# 5. Standalone Zero-Leakage Deployment Controller (`DenseAPCControllerV3`)
# ==============================================================================
class DenseAPCControllerV3:
    """Zero-leakage public controller wrapper for `DenseAPCNetV3` (deterministic `tanh(mu)` at deploy)."""

    def __init__(
        self,
        net: DenseAPCNetV3,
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
        self._state: Optional[PolicyStateV3] = None
        self._states: list[Optional[PolicyStateV3]] = []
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
                mu, _, _, _, _, self._state = self.net.forward_step(cv_f, mv_f, pair, cm, mm, self._state)
            else:
                n_chunks = (B + eff_max_b - 1) // eff_max_b
                if len(self._states) != n_chunks:
                    self._states = [None] * n_chunks
                mus = []
                for ci in range(n_chunks):
                    b0 = ci * eff_max_b
                    b1 = min(b0 + eff_max_b, B)
                    mu_c, _, _, _, _, st_c = self.net.forward_step(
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
# 6. Training-Side ONLY: World-Model, Latent Smith-Predictor & Multi-Step Plan Heads
# ==============================================================================
class AuxWorldHeadsV3(nn.Module):
    """Training-side ONLY representation supervision (100% discarded at deployment):
      - Pair SysID: `[sign_tanh, log_keff, dead_norm, couple_logit]`
      - CV World-Model / Latent Smith Predictor:
        `[integ_logit, err_true, dy_true, fut4, fut16, fut32, fut64, in_flight_eff, dist_eff]`
      - MV Multi-Step Plan Predictor: `[a_fut_1, a_fut_3, a_fut_8, a_fut_16]`
    """

    def __init__(self, d: int = 320, d_pair_in: int = 32, d_pair: int = 64) -> None:
        super().__init__()
        self.q_cv = nn.Linear(d, d_pair)
        self.k_mv = nn.Linear(d, d_pair)
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * d_pair + d_pair_in, d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, 4),
        )
        self.cv_mlp = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 9),
        )
        self.plan_mlp = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )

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
        plan_out = torch.tanh(self.plan_mlp(h_mv))
        return pair_out, cv_out, plan_out


def save_dense_v3_ckpt(
    path: str,
    policy: DenseAPCNetV3,
    aux: Optional[AuxWorldHeadsV3] = None,
    *,
    policy_ema: Optional[DenseAPCNetV3] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    meta: Optional[dict[str, Any]] = None,
) -> None:
    payload: dict[str, Any] = {
        "arch": "dense_apc_v3",
        "policy_cfg": policy.config(),
        "policy": policy.state_dict(),
        "meta": meta or {},
    }
    if policy_ema is not None:
        payload["policy_ema"] = policy_ema.state_dict()
    if aux is not None:
        payload["aux"] = aux.state_dict()
    if opt is not None:
        payload["opt"] = opt.state_dict()
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_dense_v3_policy(path: str, device: torch.device | str = "cpu") -> tuple[DenseAPCNetV3, dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = DenseAPCNetV3(**ck["policy_cfg"]).to(device)
    missing, unexpected = net.load_state_dict(ck["policy"], strict=False)
    allowed_new = (
        "att_c2m",
        "att_m2c",
        "pv_att_",
        "z_lag_bias",
        "mu_gate",
        "pair_axial",
        "z_mv_",
        "z_cv_",
        "mv_gram",
        "gram_",
        "z_gram_bias",
        "plant_gate",
        "pair_mem_mid",
    )
    if unexpected or any(not any(tag in k for tag in allowed_new) for k in missing):
        raise RuntimeError(f"Incompatible DenseAPCNetV3 checkpoint: missing={missing} unexpected={unexpected}")
    net.eval()
    return net, ck


__all__ = [
    "AuxWorldHeadsV3",
    "AxialPairMixV3",
    "DEFAULT_LAGS_V3",
    "DEFAULT_PAIR_LAGS_V3",
    "DenseAPCControllerV3",
    "DenseAPCNetV3",
    "LayerCacheV3",
    "LearnedMultiScaleMemory",
    "LOG_STD_MAX",
    "LOG_STD_MIN",
    "MidPairCache",
    "NeuralMVGramV3",
    "NeuralPairMemoryV3",
    "PairRefinerV3",
    "PolicyStateV3",
    "ResidualPairMemoryV3",
    "SpatioTemporalBlockV3",
    "clone_expand_policy_state",
    "encode_public_obs",
    "extract_per_cv_cost",
    "extract_privileged_snapshot",
    "load_dense_v3_policy",
    "save_dense_v3_ckpt",
    "symlog",
]
