"""AIO M.6.4 Zero-Init Warm-Startable Coordination Modules (`latent_coord_v2`).

Implements Swarm O's Upgrade 2 as four clean, composable, 100% pure-neural,
zero-init warm-startable PyTorch primitives (+ recurrent state dataclass):

  1. `CascadedMSVelocityEMA` (+ `CascadedMSState`):
     Lightweight `d_ms = d_ch // 4` 2-stage cascaded exponential moving average over CV/MV
     node streams (`tau = 3, 12, 48, 192` & cascaded `6, 24, 96, 384`) exposing explicit
     first/second temporal differences (`s_fast - s_med`, `s_med - s_slow`, curvature) with
     exact `forward_seq == step` parity (`< 1e-5` FP32), zero `.item()` syncs, and exact
     Step-0 zero-init identity (`out_proj.weight = 0, bias = 0`).
  2. `TwoHopSharedNeighborBias` (+ `TwoHopBiasOutput`):
     Symmetric, scale-invariant 2-hop shared-neighbor attention biases `CV<->CV` and `MV<->MV`
     projected from masked edge representations `e_cm (..., N_cv, Ms, d_edge)` via low-rank
     bilinear einsum over active shared neighbors with zero-init final head projection
     (exact `0.0` at Step 0, exact permutation & sign/mirror equivariance).
  3. `MidEdgeRefiner`:
     Compact single-layer residual edge refinement for `L // 2` taking `(h_cv, h_mv, e_cm)`
     with a zero-init output gate (`e_out == e_cm` bit-for-bit at Step 0) and exact
     permutation & MV+edge odd sign equivariance.
  4. `TwoIterLatentReadout`:
     Weight-tied 2-iteration forward-impact latent coordination readout taking
     `(h_cv, h_mv, e_cm, a_init, cv_mask, mv_mask)` -> `a_out = a_init + delta_a`.
     Each iteration projects tentative actions across selective `softmax_sink`-weighted
     `e_cm` (`w_m2c`) into degree-normalized predicted CV impact, pools per-MV edge-weighted
     neighborhood peak-alarm & mean CV urgency strictly over each MV's selective `softmax_sink`
     `w_c2m` neighbors (zero global cross-loop broadcast), propagates edge-attentive feedback
     back to MVs, and outputs a zero-init residual action correction with exact CV/MV
     permutation equivariance, exact odd MV+edge sign equivariance, and exact block-diagonal
     loop-count invariance (`N=1` to `N=48`).

Constitutional guarantees:
  - 100% pure-neural zero-formula deploy compliant (zero PID/RLS/MPC/QP equations).
  - Zero forbidden deploy key fragments (`aux`, `critic`, `oracle`, `privileged`, `sysid`).
  - Zero `.item()` GPU-CPU synchronizations in hot paths.
  - BF16 autocast & FP32 safe (recurrences, pooling, and reductions run in FP32).
  - Exact Step-0 warm-start identity (`max_diff == 0.0`) with non-zero finite Step-1 grads.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from aio.dense_apc import RMSNorm, symlog

DEFAULT_TAUS_FAST: tuple[float, ...] = (3.0, 12.0, 48.0, 192.0)
DEFAULT_TAUS_SLOW: tuple[float, ...] = (6.0, 24.0, 96.0, 384.0)
_SOFTMAX_SINK_INIT_NULL: float = -2.5


# ==============================================================================
# 1. Lightweight 2-Stage Cascaded Multi-Scale Velocity/Curvature EMA
# ==============================================================================
@dataclass
class CascadedMSState:
    """Recurrent FP32 state for `CascadedMSVelocityEMA`."""

    e1: torch.Tensor  # (B, N, d_ms) float32
    e2: torch.Tensor  # (B, N, d_ms) float32

    def detach(self) -> "CascadedMSState":
        return CascadedMSState(e1=self.e1.detach(), e2=self.e2.detach())

    def clone(self) -> "CascadedMSState":
        return CascadedMSState(e1=self.e1.clone(), e2=self.e2.clone())

    def reset_rows(self, mask: torch.Tensor) -> "CascadedMSState":
        """Zero state for batch rows where `mask` is True / > 0.5 (zero `.item()` sync)."""
        rm = (mask.to(device=self.e1.device) > 0.5) if mask.dtype != torch.bool else mask.to(device=self.e1.device)
        rm = rm.reshape(-1, 1, 1)
        return CascadedMSState(
            e1=torch.where(rm, torch.zeros_like(self.e1), self.e1),
            e2=torch.where(rm, torch.zeros_like(self.e2), self.e2),
        )

    def clone_expand(self, repeats: int) -> "CascadedMSState":
        k = int(repeats)
        return CascadedMSState(
            e1=self.e1.repeat_interleave(k, dim=0).contiguous(),
            e2=self.e2.repeat_interleave(k, dim=0).contiguous(),
        )

    def select(self, idx: torch.Tensor) -> "CascadedMSState":
        i = idx.to(device=self.e1.device, dtype=torch.long)
        return CascadedMSState(e1=self.e1[i].contiguous(), e2=self.e2[i].contiguous())


def _chunked_ema_scan(
    u: torch.Tensor,
    gam: torch.Tensor,
    state0: Optional[torch.Tensor],
    ema_block: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked causal EMA scan via batched GEMM (FP32, zero `.item()` sync)."""
    B, T, N, C = u.shape
    dev = u.device
    bn = B * N
    one_m_g = 1.0 - gam
    e_c = (
        state0.to(device=dev, dtype=torch.float32).reshape(bn, C).transpose(0, 1).contiguous()
        if state0 is not None
        else torch.zeros(C, bn, device=dev, dtype=torch.float32)
    )
    chunks: list[torch.Tensor] = []
    cached_lc = -1
    cached_mt: Optional[torch.Tensor] = None
    cached_p: Optional[torch.Tensor] = None
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        for s0 in range(0, T, ema_block):
            s1 = min(s0 + ema_block, T)
            lc = s1 - s0
            u_mat = u[:, s0:s1].permute(3, 0, 2, 1).reshape(C, bn, lc)
            if lc != cached_lc:
                ar = torch.arange(lc, device=dev, dtype=torch.long)
                diff = ar[:, None] - ar[None, :]
                causal = diff >= 0
                d_cl = diff.clamp_min(0).float()
                m_mat = (gam[:, None, None] ** d_cl[None, :, :]) * one_m_g[:, None, None]
                m_mat = m_mat.masked_fill(~causal[None, :, :], 0.0)
                cached_mt = m_mat.transpose(1, 2).contiguous()
                cached_p = (gam[:, None] ** (ar.float() + 1.0)[None, :]).unsqueeze(1)
                cached_lc = lc
            assert cached_mt is not None and cached_p is not None
            e_mat = torch.bmm(u_mat, cached_mt) + e_c.unsqueeze(-1) * cached_p
            e_c = e_mat[:, :, -1]
            chunks.append(e_mat.reshape(C, B, N, lc).permute(1, 3, 2, 0))
    return torch.cat(chunks, dim=1), e_c.transpose(0, 1).reshape(B, N, C)


def _parallel_gated_ema_scan(
    u: torch.Tensor,
    gam: torch.Tensor,
    keep: torch.Tensor,
    state0: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) associative scan for `e_t = (gam * keep_t) * e_{t-1} + (1 - gam) * u_t`.

    Runs in FP32 with zero `.item()` syncs, matching sequential `step()` with arbitrary
    per-tick episode resets to `< 1e-6`.
    """
    B, T, N, C = u.shape
    dev = u.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        a = gam.view(1, 1, 1, C) * keep.view(B, T, 1, 1)  # (B, T, 1, C)
        b = (1.0 - gam).view(1, 1, 1, C) * u              # (B, T, N, C)
        offset = 1
        while offset < T:
            a_hi = a[:, offset:]
            a = torch.cat((a[:, :offset], a_hi * a[:, :-offset]), dim=1)
            b = torch.cat((b[:, :offset], a_hi * b[:, :-offset] + b[:, offset:]), dim=1)
            offset <<= 1
        if state0 is not None:
            out = a * state0.to(device=dev, dtype=torch.float32).unsqueeze(1) + b
        else:
            out = b
        return out, out[:, -1]


class CascadedMSVelocityEMA(nn.Module):
    """Lightweight `d_ms = d_ch // 4` 2-stage cascaded multi-scale EMA over node streams.

    Computes 1st-stage EMA `s_med = e1` (`tau = 3, 12, 48, 192`) and cascaded 2nd-stage EMA
    `s_slow = e2` (`tau = 6, 24, 96, 384`) over instantaneous projection `s_fast = u`, then
    projects `[s_med, s_med - s_slow, (s_fast - s_med) - (s_med - s_slow)]` through a
    zero-initialized output projection (`out_proj.weight = 0, bias = 0`) so `x + delta == x`
    bit-for-bit at Step 0.
    """

    def __init__(
        self,
        d_ch: int,
        *,
        d_ms: Optional[int] = None,
        taus_fast: tuple[float, ...] = DEFAULT_TAUS_FAST,
        taus_slow: tuple[float, ...] = DEFAULT_TAUS_SLOW,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        n_bands = max(1, len(taus_fast))
        default_ms = max(n_bands * 4, ((self.d_ch // 4) // n_bands) * n_bands)
        self.d_ms = int(d_ms) if d_ms is not None else default_ms
        self.taus_fast = tuple(float(t) for t in taus_fast)
        self.taus_slow = tuple(float(t) for t in taus_slow)

        self.norm = RMSNorm(self.d_ch)
        self.in_proj = nn.Linear(self.d_ch, self.d_ms, bias=False)
        self.out_proj = nn.Linear(3 * self.d_ms, self.d_ch, bias=True)
        nn.init.normal_(self.in_proj.weight, std=1.0 / math.sqrt(float(self.d_ch)))
        # Exact Step-0 zero-init warm-start identity: `x + delta == x` bit-for-bit (`0.0`).
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.decay_logits1 = nn.Parameter(self._init_band_logits(self.taus_fast))
        self.decay_logits2 = nn.Parameter(self._init_band_logits(self.taus_slow))

    def _init_band_logits(self, taus: tuple[float, ...]) -> torch.Tensor:
        logits = torch.empty(self.d_ms, dtype=torch.float32)
        chunk = max(1, self.d_ms // len(taus))
        for i, tau in enumerate(taus):
            g = math.exp(-1.0 / max(1e-3, float(tau)))
            lo = i * chunk
            hi = self.d_ms if i == len(taus) - 1 else min(self.d_ms, (i + 1) * chunk)
            logits[lo:hi] = math.log(g / max(1e-6, 1.0 - g))
        return logits

    def _gammas(self) -> tuple[torch.Tensor, torch.Tensor]:
        g1 = torch.sigmoid(self.decay_logits1.float()).clamp(0.45, 0.9985)
        g2 = torch.sigmoid(self.decay_logits2.float()).clamp(0.45, 0.9990)
        return g1, g2

    def init_state(
        self,
        batch_size: int,
        n_nodes: int,
        device: Union[str, torch.device],
        dtype: torch.dtype = torch.float32,
    ) -> CascadedMSState:
        dev = torch.device(device)
        return CascadedMSState(
            e1=torch.zeros(int(batch_size), int(n_nodes), self.d_ms, device=dev, dtype=dtype),
            e2=torch.zeros(int(batch_size), int(n_nodes), self.d_ms, device=dev, dtype=dtype),
        )

    def _project_features(
        self,
        s_fast: torch.Tensor,
        s_med: torch.Tensor,
        s_slow: torch.Tensor,
        mask: Optional[torch.Tensor],
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        d1_fast_med = s_fast - s_med
        d1_med_slow = s_med - s_slow
        d2_curv = d1_fast_med - d1_med_slow  # u - 2*e1 + e2
        feat = torch.cat((s_med, d1_med_slow, d2_curv), dim=-1).to(out_dtype)
        delta = self.out_proj(feat)
        if mask is not None:
            delta = delta * mask.to(device=delta.device, dtype=out_dtype)[..., None]
        return delta

    def forward_seq(
        self,
        x: torch.Tensor,
        state: Optional[CascadedMSState] = None,
        mask: Optional[torch.Tensor] = None,
        *,
        reset: Optional[torch.Tensor] = None,
        ema_block: int = 128,
    ) -> tuple[torch.Tensor, CascadedMSState]:
        """Vectorized sequence forward over `x: (B, T, N, d_ch)`.

        Args:
            x: Node stream `(B, T, N, d_ch)`.
            state: Optional initial `CascadedMSState` `(B, N, d_ms)`.
            mask: Optional active-node mask `(B, T, N)` or `(B, N)`.
            reset: Optional per-step episode reset mask `(B, T)` (True / >0.5 zeroes carry
                before incorporating step `t`).
            ema_block: Chunk length for GEMM scan when `reset is None`.

        Returns:
            `(delta, next_state)` where `delta` has shape `(B, T, N, d_ch)` (`0.0` at Step 0).
        """
        B, T, N, _ = x.shape
        dev, dt = x.device, x.dtype
        if mask is not None:
            m = mask.to(device=dev, dtype=torch.float32)
            if m.ndim == 2:
                m = m[:, None, :].expand(B, T, N)
        else:
            m = None

        u = self.in_proj(self.norm(x)).float()
        if m is not None:
            u = u * m[..., None]

        g1, g2 = self._gammas()
        e1_0 = state.e1 if state is not None else None
        e2_0 = state.e2 if state is not None else None
        if reset is not None:
            r_b = (reset.to(device=dev) > 0.5) if reset.dtype != torch.bool else reset.to(device=dev)
            keep = (~r_b).to(torch.float32)
            e1_seq, e1_end = _parallel_gated_ema_scan(u, g1, keep, e1_0)
            e2_seq, e2_end = _parallel_gated_ema_scan(e1_seq, g2, keep, e2_0)
        else:
            e1_seq, e1_end = _chunked_ema_scan(u, g1, e1_0, ema_block=int(ema_block))
            e2_seq, e2_end = _chunked_ema_scan(e1_seq, g2, e2_0, ema_block=int(ema_block))

        delta = self._project_features(u, e1_seq, e2_seq, m, dt)
        return delta, CascadedMSState(e1=e1_end, e2=e2_end)

    def step(
        self,
        x: torch.Tensor,
        state: Optional[CascadedMSState] = None,
        mask: Optional[torch.Tensor] = None,
        *,
        reset: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, CascadedMSState]:
        """Single-tick O(1) recurrent step matching `forward_seq` to `< 1e-5` FP32.

        Accepts `x` of shape `(B, N, d_ch)` (native M.6 step shape) or `(B, 1, N, d_ch)`
        and preserves the input rank in the returned `delta`.
        """
        squeeze_t = x.ndim == 3
        if squeeze_t:
            x_step = x
        elif x.ndim == 4 and x.shape[1] == 1:
            x_step = x[:, 0]
        else:
            raise ValueError(f"Expected x of shape (B, N, d_ch) or (B, 1, N, d_ch), got {tuple(x.shape)}")

        B, N, _ = x_step.shape
        dev, dt = x_step.device, x_step.dtype
        if mask is not None:
            m = mask[:, 0] if (mask.ndim == 3 and mask.shape[1] == 1) else mask
            m = m.to(device=dev, dtype=torch.float32)
        else:
            m = None

        u = self.in_proj(self.norm(x_step)).float()
        if m is not None:
            u = u * m[..., None]

        if state is None:
            e1_p = torch.zeros(B, N, self.d_ms, device=dev, dtype=torch.float32)
            e2_p = torch.zeros(B, N, self.d_ms, device=dev, dtype=torch.float32)
        else:
            e1_p = state.e1.to(device=dev, dtype=torch.float32)
            e2_p = state.e2.to(device=dev, dtype=torch.float32)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if reset is not None:
                r = reset.reshape(B)
                r_b = (r.to(device=dev) > 0.5) if r.dtype != torch.bool else r.to(device=dev)
                keep = (~r_b).to(torch.float32).view(B, 1, 1)
                e1_p = e1_p * keep
                e2_p = e2_p * keep
            g1, g2 = self._gammas()
            e1_n = g1 * e1_p + (1.0 - g1) * u
            e2_n = g2 * e2_p + (1.0 - g2) * e1_n

        delta = self._project_features(u, e1_n, e2_n, m, dt)
        if not squeeze_t:
            delta = delta.unsqueeze(1)
        return delta, CascadedMSState(e1=e1_n, e2=e2_n)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[CascadedMSState] = None,
        mask: Optional[torch.Tensor] = None,
        *,
        reset: Optional[torch.Tensor] = None,
        ema_block: int = 128,
    ) -> tuple[torch.Tensor, CascadedMSState]:
        if x.ndim == 4:
            return self.forward_seq(x, state=state, mask=mask, reset=reset, ema_block=ema_block)
        if x.ndim == 3:
            return self.step(x, state=state, mask=mask, reset=reset)
        raise ValueError(f"Expected 3D (B, N, d_ch) or 4D (B, T, N, d_ch) input, got shape {tuple(x.shape)}")


# ==============================================================================
# 2. Symmetric Scale-Invariant 2-Hop Shared-Neighbor Attention Bias
# ==============================================================================
class TwoHopBiasOutput(NamedTuple):
    """Symmetric 2-hop attention biases: `b_cc (..., N_cv, N_cv, H)` & `b_mm (..., Ms, Ms, H)`."""

    b_cc: torch.Tensor
    b_mm: torch.Tensor


class TwoHopSharedNeighborBias(nn.Module):
    """Symmetric scale-invariant 2-hop shared-neighbor attention biases from `e_cm`.

    Computes low-rank projections `z_mv, z_cv = proj(RMSNorm(e_cm))` masked by `cv_mask`/`mv_mask`,
    contracts over active shared neighbors normalized by `1 / sqrt(N_active)`, and projects to
    `n_heads` via zero-initialized heads bounded by `max_bias * tanh(. / max_bias)`:
      - Exact `0.0` for both `b_cc` and `b_mm` at Step 0 (100% warm-startable).
      - Exact symmetry: `b_cc == b_cc^T`, `b_mm == b_mm^T`.
      - Exact CV/MV permutation equivariance, dual-slot mirror equivariance, and global sign
        invariance (`e_cm -> -e_cm`).
      - Padded slots contribute exact `0.0` and receive exact `0.0` bias.
    """

    def __init__(
        self,
        d_edge: int,
        n_heads: int,
        *,
        rank: Optional[int] = None,
        max_bias: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_edge = int(d_edge)
        self.n_heads = int(n_heads)
        self.rank = int(rank) if rank is not None else min(32, max(8, self.d_edge // 8))
        self.max_bias = float(max_bias)

        self.norm_edge = RMSNorm(self.d_edge)
        self.proj_mv = nn.Linear(self.d_edge, self.rank, bias=False)
        self.proj_cv = nn.Linear(self.d_edge, self.rank, bias=False)
        nn.init.normal_(self.proj_mv.weight, std=1.0 / math.sqrt(float(self.d_edge)))
        nn.init.normal_(self.proj_cv.weight, std=1.0 / math.sqrt(float(self.d_edge)))

        # Zero-init final head projections -> exact 0.0 at Step 0, non-zero Step-0/Step-1 grads.
        self.head_mm = nn.Linear(self.rank, self.n_heads, bias=False)
        self.head_cc = nn.Linear(self.rank, self.n_heads, bias=False)
        nn.init.zeros_(self.head_mm.weight)
        nn.init.zeros_(self.head_cc.weight)

    def forward_from_proj(
        self,
        z_mv_raw: torch.Tensor,
        z_cv_raw: torch.Tensor,
        cv_mask: Optional[torch.Tensor] = None,
        mv_mask: Optional[torch.Tensor] = None,
        *,
        mv_weight: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        heads_first: bool = True,
    ) -> TwoHopBiasOutput:
        """Compute `(b_cc, b_mm)` directly from pre-projected `(z_mv_raw, z_cv_raw)` via Gram BMM.

        Avoids intermediate `(..., Ms, Ms, r)` permutes and redundant symmetrization passes (`Z @ Z^T`
        is identically symmetric). When `heads_first=True`, emits attention-native `(..., H, C, C)`
        and `(..., H, Ms, Ms)` layouts directly without trailing permutes.
        """
        *lead, n_cv, n_mv, r = z_mv_raw.shape
        dev = z_mv_raw.device
        dt = z_mv_raw.dtype if out_dtype is None else out_dtype
        n_lead = 1
        for d_l in lead:
            n_lead *= int(d_l)
        cm = (
            torch.ones((n_lead, n_cv), device=dev, dtype=torch.float32)
            if cv_mask is None
            else cv_mask.to(device=dev, dtype=torch.float32).reshape(n_lead, n_cv)
        )
        mm = (
            torch.ones((n_lead, n_mv), device=dev, dtype=torch.float32)
            if mv_mask is None
            else mv_mask.to(device=dev, dtype=torch.float32).reshape(n_lead, n_mv)
        )
        wm = mm if mv_weight is None else (mv_weight.to(device=dev, dtype=torch.float32).reshape(n_lead, n_mv) * mm)
        edge_m = (cm[:, :, None] * mm[:, None, :])[..., None]  # (n_lead, C, Ms, 1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            z_mv = z_mv_raw.float().reshape(n_lead, n_cv, n_mv, r) * edge_m
            z_cv = z_cv_raw.float().reshape(n_lead, n_cv, n_mv, r) * edge_m
            rank_scale = math.sqrt(float(self.rank))
            H = self.n_heads

            z_mv_n = z_mv * (z_mv.square().sum(dim=(-3, -1), keepdim=True).add(1e-12).rsqrt() * rank_scale)
            z_mv_t = z_mv_n.permute(0, 3, 2, 1).reshape(n_lead * r, n_mv, n_cv)
            s_mm = torch.bmm(z_mv_t, z_mv_t.transpose(1, 2)).reshape(n_lead, r, n_mv * n_mv)
            raw_mm = torch.matmul(self.head_mm.weight.float(), s_mm).reshape(n_lead, H, n_mv, n_mv)

            z_cv_sw = z_cv * wm.clamp_min(0.0).sqrt()[:, None, :, None]
            z_cv_n = z_cv_sw * (z_cv_sw.square().sum(dim=(-2, -1), keepdim=True).add(1e-12).rsqrt() * rank_scale)
            z_cv_t = z_cv_n.permute(0, 3, 1, 2).reshape(n_lead * r, n_cv, n_mv)
            s_cc = torch.bmm(z_cv_t, z_cv_t.transpose(1, 2)).reshape(n_lead, r, n_cv * n_cv)
            raw_cc = torch.matmul(self.head_cc.weight.float(), s_cc).reshape(n_lead, H, n_cv, n_cv)

            mb = self.max_bias
            b_mm_h = (mb * torch.tanh(raw_mm / mb)) * (mm[:, None, :, None] * mm[:, None, None, :])
            b_cc_h = (mb * torch.tanh(raw_cc / mb)) * (cm[:, None, :, None] * cm[:, None, None, :])

            if heads_first:
                b_cc_o = b_cc_h.reshape(*lead, H, n_cv, n_cv)
                b_mm_o = b_mm_h.reshape(*lead, H, n_mv, n_mv)
            else:
                b_cc_o = b_cc_h.permute(0, 2, 3, 1).reshape(*lead, n_cv, n_cv, H)
                b_mm_o = b_mm_h.permute(0, 2, 3, 1).reshape(*lead, n_mv, n_mv, H)

        return TwoHopBiasOutput(b_cc=b_cc_o.to(dt), b_mm=b_mm_o.to(dt))

    def forward(
        self,
        e_cm: torch.Tensor,
        cv_mask: Optional[torch.Tensor] = None,
        mv_mask: Optional[torch.Tensor] = None,
        *,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> TwoHopBiasOutput:
        """Compute `(b_cc, b_mm)` with shapes `(..., N_cv, N_cv, H)` and `(..., Ms, Ms, H)`."""
        en = self.norm_edge(e_cm)
        w_both = torch.cat((self.proj_mv.weight, self.proj_cv.weight), dim=0)
        z_both = F.linear(en, w_both)
        z_mv, z_cv = z_both.split((self.rank, self.rank), dim=-1)
        return self.forward_from_proj(
            z_mv, z_cv, cv_mask, mv_mask, mv_weight=mv_weight, out_dtype=e_cm.dtype, heads_first=False
        )


# ==============================================================================
# 3. Mid-Network Residual Edge Refiner (`L // 2`) with Zero-Init Output Gate
# ==============================================================================
class MidEdgeRefiner(nn.Module):
    """Compact single-layer residual edge refinement for `L // 2` with zero-init output gate.

    Updates `e_cm` from contextualized mid-network node states `(h_cv, h_mv)` via:
        e_out = e_cm + tanh(gate_even(q_c, k_m^2, e^2)) * delta_odd(k_m, q_c * k_m, e) * pm

    Guarantees:
      - Exact Step-0 identity (`e_out == e_cm` bit-for-bit) via zero-initialized `gate_proj`.
      - Non-zero finite Step-1 gradients into every internal weight (FP32 & BF16).
      - Exact CV/MV permutation equivariance, dual-slot mirror equivariance, padded-slot
        zero invariance, and exact odd MV+edge sign equivariance:
        `MidEdgeRefiner(h_cv, -h_mv, -e_cm) == -MidEdgeRefiner(h_cv, h_mv, e_cm)`.
    """

    def __init__(self, d_ch: int, d_edge: int) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.d_edge = int(d_edge)

        self.nc = RMSNorm(self.d_ch)
        self.nm = RMSNorm(self.d_ch)
        self.ne = RMSNorm(self.d_edge)
        self.qc = nn.Linear(self.d_ch, self.d_edge, bias=False)
        self.km = nn.Linear(self.d_ch, self.d_edge, bias=False)
        nn.init.normal_(self.qc.weight, std=1.0 / math.sqrt(float(self.d_ch)))
        nn.init.normal_(self.km.weight, std=1.0 / math.sqrt(float(self.d_ch)))

        # Strictly odd edge-residual branch (`bias=False` + `tanh`).
        self.delta_in = nn.Linear(3 * self.d_edge, self.d_edge, bias=False)
        self.delta_norm = RMSNorm(self.d_edge)
        self.delta_out = nn.Linear(self.d_edge, self.d_edge, bias=False)
        nn.init.normal_(self.delta_in.weight, std=1.0 / math.sqrt(float(3 * self.d_edge)))
        nn.init.normal_(self.delta_out.weight, std=0.25 / math.sqrt(float(self.d_edge)))

        # Strictly even output gate, zero-initialized so `tanh(gate) == 0.0` at Step 0.
        self.gate_proj = nn.Linear(3 * self.d_edge, self.d_edge, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        e_cm: torch.Tensor,
        cv_mask: Optional[torch.Tensor] = None,
        mv_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Refine `e_cm (..., N_cv, Ms, d_edge)` -> `e_out (..., N_cv, Ms, d_edge)`."""
        *lead, n_cv, n_mv, _ = e_cm.shape
        dev, dt = e_cm.device, e_cm.dtype
        cm = (
            torch.ones((*lead, n_cv), device=dev, dtype=dt)
            if cv_mask is None
            else cv_mask.to(device=dev, dtype=dt)
        )
        mm = (
            torch.ones((*lead, n_mv), device=dev, dtype=dt)
            if mv_mask is None
            else mv_mask.to(device=dev, dtype=dt)
        )
        pm = (cm[..., :, None] * mm[..., None, :])[..., None]  # (..., N_cv, Ms, 1)

        qe = self.qc(self.nc(h_cv)) * cm[..., None]            # (..., N_cv, d_edge) [EVEN]
        ke = self.km(self.nm(h_mv)) * mm[..., None]            # (..., Ms, d_edge)   [ODD]
        en = self.ne(e_cm) * pm                                # (..., N_cv, Ms, d_edge) [ODD]

        # Exact linear factorization: project node-only terms BEFORE (C, Ms) broadcast,
        # cutting edge GEMM FLOPs 2.0x and eliminating two giant (..., C, Ms, 3*d_edge) cats.
        de = self.d_edge
        wd0, wd12 = self.delta_in.weight[:, :de], self.delta_in.weight[:, de:]
        ke_d = F.linear(ke, wd0).unsqueeze(-3)                                  # (..., 1, Ms, de)
        qk_en = torch.cat((qe.unsqueeze(-2) * ke.unsqueeze(-3), en), dim=-1)    # (..., C, Ms, 2*de)
        delta_h = ke_d + F.linear(qk_en, wd12)
        delta = self.delta_out(torch.tanh(self.delta_norm(delta_h)))

        wg0, wg1, wg2 = self.gate_proj.weight.split(de, dim=1)
        ke_sq_node = symlog(ke.float().square()).to(dt)                         # (..., Ms, de)
        en_sq = symlog(en.float().square()).to(dt)                              # (..., C, Ms, de)
        gate_h = (
            F.linear(qe, wg0).unsqueeze(-2)
            + F.linear(ke_sq_node, wg1).unsqueeze(-3)
            + F.linear(en_sq, wg2, self.gate_proj.bias)
        )
        gate = torch.tanh(gate_h)

        return e_cm + (gate * delta) * pm


# ==============================================================================
# 4. Weight-Tied 2-Iteration Forward-Impact Latent Coordination Readout
# ==============================================================================
class TwoIterLatentReadout(nn.Module):
    """Weight-tied 2-iteration forward-impact latent coordination readout (loop-count invariant).

    Takes `(h_cv, h_mv, e_cm, a_init, cv_mask, mv_mask)` and refines `a_out = a_init + delta_a`.
    In each tied iteration:
      1. Projects tentative action `tanh(a)` + MV state across selective `softmax_sink`-weighted
         `e_cm` (`w_m2c`, degree-normalized & dual-slot invariant) into predicted CV impact `imp_cv`.
      2. Computes selective `softmax_sink` CV -> MV attention `w_c2m` (learned `null_c2m` +
         `log(n_eff)` margin, matching `DeepCoupledGraphBlock`) and pools per-MV edge-weighted
         neighborhood **peak-alarm** & **mean** CV urgency strictly over each MV's attended CVs
         (zero global cross-loop broadcast across disconnected components!).
      3. Propagates per-MV alarm-modulated edge-attentive CV feedback back onto MVs (using an
         exact distributive contraction with zero 5D tensor materialization) and applies
         alarm-gated ODD MV refinement.
      4. Emits a residual action correction via a zero-initialized final linear projection
         (`delta_a_head.weight = 0`, `bias=False`).

    Symmetries & warm-start guarantees:
      - Exact Step-0 identity: `a_out == a_init` bit-for-bit (`max_diff == 0.0`).
      - Non-zero finite Step-1 gradients into every internal weight (FP32 & BF16).
      - Exact CV & MV permutation equivariance and dual-slot mirror / compact `Ms=M` parity.
      - Exact odd MV+edge sign equivariance (globally and for any arbitrary subset of MVs):
        `readout(h_cv, -h_mv, -e_cm, -a_init) == -readout(h_cv, h_mv, e_cm, a_init)`.
      - Exact padded-slot zero invariance and exact block-diagonal loop-count invariance (`N=1..48`).
    """

    def __init__(
        self,
        d_ch: int,
        d_edge: int,
        *,
        n_iters: int = 2,
        d_ro: Optional[int] = None,
        d_edge_ro: Optional[int] = None,
        n_att_heads: int = 4,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.d_edge = int(d_edge)
        self.n_iters = max(1, int(n_iters))
        self.d_ro = int(d_ro) if d_ro is not None else min(256, self.d_ch)
        self.d_edge_ro = int(d_edge_ro) if d_edge_ro is not None else min(128, self.d_edge)
        self.n_att_heads = int(n_att_heads) if (self.d_edge_ro % int(n_att_heads) == 0) else 1
        self.dh_e = self.d_edge_ro // self.n_att_heads
        self.att_rank = min(16, max(4, self.d_edge_ro // 4))

        # Input compression (run once before weight-tied loop)
        self.cv_in_norm = RMSNorm(self.d_ch)
        self.cv_in = nn.Linear(self.d_ch, self.d_ro, bias=False)
        self.mv_in_norm = RMSNorm(self.d_ch)
        self.mv_in = nn.Linear(self.d_ch, self.d_ro, bias=False)
        self.edge_norm = RMSNorm(self.d_edge)
        self.edge_fwd = nn.Linear(self.d_edge, self.d_edge_ro, bias=False)
        self.edge_bwd = nn.Linear(self.d_edge, self.d_edge_ro, bias=False)
        # Even edge attention feature branch (`symlog(att_e_in(en)^2)`) + selective softmax_sink nulls
        self.att_e_in = nn.Linear(self.d_edge, self.att_rank, bias=False)
        self.att_e_out = nn.Linear(self.att_rank, self.n_att_heads, bias=False)
        self.att_e_m2c = nn.Linear(self.att_rank, self.n_att_heads, bias=False)
        self.null_c2m = nn.Parameter(torch.full((self.n_att_heads,), _SOFTMAX_SINK_INIT_NULL, dtype=torch.float32))
        self.null_m2c = nn.Parameter(torch.full((self.n_att_heads,), _SOFTMAX_SINK_INIT_NULL, dtype=torch.float32))

        # Weight-tied Step A: MV tentative action -> CV predicted latent impact (EVEN)
        self.mv_norm1 = RMSNorm(self.d_ro)
        self.act_enc = nn.Linear(self.d_ro + 1, self.d_edge_ro, bias=False)
        self.cv_norm1 = RMSNorm(self.d_ro)
        self.cv_fwd = nn.Sequential(
            nn.Linear(self.d_ro + self.d_edge_ro, self.d_ro),
            RMSNorm(self.d_ro),
            nn.SiLU(),
            nn.Linear(self.d_ro, self.d_ro),
        )

        # Weight-tied Step B: selective softmax_sink c2m + per-MV edge-weighted neighborhood alarm
        self.cv_norm2 = RMSNorm(self.d_ro)
        self.cv_val = nn.Linear(self.d_ro, self.d_edge_ro, bias=True)
        self.att_c = nn.Linear(self.d_ro, self.n_att_heads, bias=False)
        self.cv_alarm_proj = nn.Linear(self.d_ro, 1, bias=False)
        self.alarm_proj = nn.Sequential(
            nn.Linear(2 * self.d_ro, self.d_edge_ro),
            nn.SiLU(),
            nn.Linear(self.d_edge_ro, self.d_edge_ro),
        )
        self.alarm_cv_mod = nn.Linear(self.d_edge_ro, 2 * self.d_edge_ro, bias=True)

        # Weight-tied Step C: alarm-gated ODD MV refinement + zero-init action residual head
        self.mv_norm2 = RMSNorm(self.d_ro)
        self.mv_ref_in = nn.Linear(self.d_ro + self.d_edge_ro + 1, self.d_ro, bias=False)
        self.mv_ref_norm = RMSNorm(self.d_ro)
        self.alarm_mv_gate = nn.Linear(self.d_edge_ro, self.d_ro, bias=True)
        self.mv_ref_out = nn.Linear(self.d_ro, self.d_ro, bias=False)
        self.delta_a_head = nn.Linear(self.d_ro, 1, bias=False)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.cv_in.weight, std=1.0 / math.sqrt(float(self.d_ch)))
        nn.init.normal_(self.mv_in.weight, std=1.0 / math.sqrt(float(self.d_ch)))
        nn.init.normal_(self.edge_fwd.weight, std=1.0 / math.sqrt(float(self.d_edge)))
        nn.init.normal_(self.edge_bwd.weight, std=1.0 / math.sqrt(float(self.d_edge)))
        nn.init.normal_(self.att_e_in.weight, std=1.0 / math.sqrt(float(self.d_edge)))
        nn.init.normal_(self.att_e_out.weight, std=0.05)
        nn.init.normal_(self.att_e_m2c.weight, std=0.05)
        nn.init.normal_(self.act_enc.weight, std=1.0 / math.sqrt(float(self.d_ro + 1)))
        nn.init.normal_(self.cv_fwd[-1].weight, std=0.2 / math.sqrt(float(self.d_ro)))
        nn.init.zeros_(self.cv_fwd[-1].bias)
        nn.init.normal_(self.att_c.weight, std=0.05 / math.sqrt(float(self.d_ro)))
        nn.init.normal_(self.cv_alarm_proj.weight, std=0.05 / math.sqrt(float(self.d_ro)))
        nn.init.normal_(self.alarm_cv_mod.weight, std=0.05)
        nn.init.zeros_(self.alarm_cv_mod.bias)
        nn.init.normal_(self.alarm_mv_gate.weight, std=0.05)
        nn.init.zeros_(self.alarm_mv_gate.bias)
        nn.init.normal_(self.mv_ref_out.weight, std=0.2 / math.sqrt(float(self.d_ro)))
        # Exact Step-0 zero-init identity (`a_out == a_init` bit-for-bit).
        nn.init.zeros_(self.delta_a_head.weight)

    @staticmethod
    def _reconcile_dual_action(
        a: torch.Tensor,
        dual_mv: Optional[torch.Tensor],
        mm_f: torch.Tensor,
    ) -> torch.Tensor:
        if dual_mv is None:
            return a * mm_f
        n_phys = int(dual_mv.shape[-1])
        d_b = dual_mv.to(device=a.device, dtype=torch.bool)
        a_p, a_n = a[..., :n_phys], a[..., n_phys:]
        a_anti = 0.5 * (a_p - a_n)
        out_p = torch.where(d_b, a_anti, a_p)
        out_n = torch.where(d_b, -a_anti, torch.zeros_like(a_n))
        return torch.cat((out_p, out_n), dim=-1) * mm_f

    def forward(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        e_cm: torch.Tensor,
        a_init: torch.Tensor,
        cv_mask: Optional[torch.Tensor] = None,
        mv_mask: Optional[torch.Tensor] = None,
        *,
        mv_weight: Optional[torch.Tensor] = None,
        dual_mv: Optional[torch.Tensor] = None,
        edge_gate_logit: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Refine `a_init` via `n_iters` weight-tied loop-count-invariant coordination iterations."""
        *lead, n_cv, n_mv, _ = e_cm.shape
        dev, dt = h_cv.device, h_cv.dtype

        squeeze_out = a_init.ndim == h_mv.ndim - 1
        if squeeze_out:
            a_init_1d = a_init
        elif a_init.ndim == h_mv.ndim and a_init.shape[-1] == 1:
            a_init_1d = a_init[..., 0]
        else:
            raise ValueError(
                f"Expected a_init shape (*lead, Ms) or (*lead, Ms, 1) matching h_mv {tuple(h_mv.shape)}, "
                f"got {tuple(a_init.shape)}"
            )

        cm_f = (
            torch.ones((*lead, n_cv), device=dev, dtype=torch.float32)
            if cv_mask is None
            else cv_mask.to(device=dev, dtype=torch.float32)
        )
        mm_f = (
            torch.ones((*lead, n_mv), device=dev, dtype=torch.float32)
            if mv_mask is None
            else mv_mask.to(device=dev, dtype=torch.float32)
        )
        wm_f = mm_f if mv_weight is None else (mv_weight.to(device=dev, dtype=torch.float32) * mm_f)

        cm_dt = cm_f.to(dt)
        mm_dt = mm_f.to(dt)
        edge_m_f = cm_f[..., :, None] * mm_f[..., None, :]            # (*lead, C, Ms)
        edge_m_dt = edge_m_f[..., None].to(dt)
        # Structurally absent edges (`e_cm == 0`, e.g. disconnected block-diagonal components) are
        # excluded from both attention logits and effective neighbor count `n_eff` (strictly EVEN).
        e_present_b = (edge_m_f > 0.5) & (e_cm.float().square().sum(dim=-1) > 0.0)
        e_act_f = e_present_b.to(torch.float32)                       # (*lead, C, Ms)

        # Pre-loop node & edge projections
        z_cv = self.cv_in(self.cv_in_norm(h_cv)) * cm_dt[..., None]
        z_mv = self.mv_in(self.mv_in_norm(h_mv)) * mm_dt[..., None]
        en = self.edge_norm(e_cm) * edge_m_dt
        ew_fwd_f = (torch.tanh(self.edge_fwd(en)) * edge_m_dt).float()  # (*lead, C, Ms, d_edge_ro) [ODD]
        ew_bwd_f = (torch.tanh(self.edge_bwd(en)) * edge_m_dt).float()  # (*lead, C, Ms, d_edge_ro) [ODD]

        e_att_sq = symlog(self.att_e_in(en).float().square()).to(dt)
        e_att_c2m = self.att_e_out(e_att_sq).float()                    # (*lead, C, Ms, H) [EVEN]
        e_att_m2c = self.att_e_m2c(e_att_sq).float()                    # (*lead, C, Ms, H) [EVEN]
        if edge_gate_logit is not None:
            eg_f = edge_gate_logit.float().unsqueeze(-1)
            e_att_c2m = e_att_c2m + eg_f
            e_att_m2c = e_att_m2c + eg_f

        H, dh_e = self.n_att_heads, self.dh_e
        lead_ones = (1,) * len(lead)

        # Selective `softmax_sink` m2c weights (degree-normalized, dual-slot & loop-count invariant!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            log_c_eff = e_act_f.sum(dim=-2, keepdim=True).clamp_min(1.0).log()[..., None]  # (*lead, 1, Ms, 1)
            log_m_eff = (
                (e_act_f * wm_f[..., None, :]).sum(dim=-1, keepdim=True).clamp_min(1.0).log()[..., None]
            )  # (*lead, C, 1, 1)
            log_wm = torch.log(wm_f.clamp_min(1e-6))[..., None, :, None]                   # (*lead, 1, Ms, 1)
            inv_m2c_b = (~e_present_b) | (wm_f[..., None, :] <= 0.0)

            null_m2c_v = self.null_m2c.float().view(*lead_ones, 1, 1, H)
            sink_m2c = (null_m2c_v + log_m_eff).expand(*lead, n_cv, 1, H)
            logits_m2c = (e_att_m2c + log_wm).masked_fill(inv_m2c_b[..., None], -1e9)
            w_m2c = (
                torch.softmax(torch.cat((logits_m2c, sink_m2c), dim=-2), dim=-2)[..., :-1, :]
                * e_act_f[..., None]
            )
            ew_fwd_w = (
                ew_fwd_f.reshape(*lead, n_cv, n_mv, H, dh_e) * w_m2c.unsqueeze(-1)
            ).reshape(*lead, n_cv, n_mv, self.d_edge_ro)

            null_c2m_v = self.null_c2m.float().view(*lead_ones, 1, 1, H)
            sink_c2m = (null_c2m_v + log_c_eff).expand(*lead, 1, n_mv, H)

        a_base_f = a_init_1d.float() * mm_f
        delta_a_f = torch.zeros_like(a_base_f)

        for _ in range(self.n_iters):
            a_cur_f = self._reconcile_dual_action(a_base_f + delta_a_f, dual_mv, mm_f)
            a_prop_dt = torch.tanh(a_cur_f).to(dt) * mm_dt

            # 1. Degree-normalized forward impact: MV tentative move -> predicted CV latent impact
            mv_n1 = self.mv_norm1(z_mv)
            mv_act = torch.tanh(self.act_enc(torch.cat((mv_n1, a_prop_dt[..., None]), dim=-1))) * mm_dt[..., None]
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                imp_cv = symlog(torch.einsum("...ijd,...jd->...id", ew_fwd_w, mv_act.float())).to(dt)
            z_cv = (z_cv + self.cv_fwd(torch.cat((self.cv_norm1(z_cv), imp_cv), dim=-1))) * cm_dt[..., None]

            # 2. Selective `softmax_sink` CV -> MV attention + per-MV edge-weighted neighborhood pooling
            cv_n2 = self.cv_norm2(z_cv) * cm_dt[..., None]
            att_c_out = self.att_c(cv_n2).float().unsqueeze(-2)
            cv_urg_raw = self.cv_alarm_proj(cv_n2)[..., 0].float()
            cv_v_base = self.cv_val(cv_n2) * cm_dt[..., None]

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                logits_c2m = (e_att_c2m + att_c_out).masked_fill(~e_present_b[..., None], -1e9)
                w_c2m = (
                    torch.softmax(torch.cat((logits_c2m, sink_c2m), dim=-3), dim=-3)[..., :-1, :, :]
                    * e_act_f[..., None]
                )

                # Edge-weighted per-MV neighborhood pooling (ZERO global cross-loop broadcast!)
                w_pool = w_c2m.mean(dim=-1)                                      # (*lead, C, Ms)
                w_sink_mv = (1.0 - w_pool.sum(dim=-2, keepdim=True)).clamp_min(0.0)
                cv_rms = z_cv.float().square().mean(dim=-1).add(1e-6).sqrt()
                cv_urg = (cv_urg_raw + torch.log1p(cv_rms)).clamp(-6.0, 6.0) * cm_f
                w_peak_num = w_pool * torch.exp(cv_urg[..., :, None])
                w_peak = w_peak_num / (w_peak_num.sum(dim=-2, keepdim=True) + w_sink_mv + 1e-8)

                cv_n2_f = cv_n2.float()
                mv_ctx_peak = torch.einsum("...ij,...id->...jd", w_peak, cv_n2_f)
                mv_ctx_mean = torch.einsum("...ij,...id->...jd", w_pool, cv_n2_f)
                mv_ctx = torch.cat((mv_ctx_peak, mv_ctx_mean), dim=-1).to(dt)    # (*lead, Ms, 2 * d_ro)

            alarm = self.alarm_proj(mv_ctx) * mm_dt[..., None]                   # (*lead, Ms, d_edge_ro) [EVEN]
            cv_gate, cv_shift = self.alarm_cv_mod(alarm).chunk(2, dim=-1)

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                ew_bwd_w = (
                    ew_bwd_f.reshape(*lead, n_cv, n_mv, H, dh_e) * w_c2m.unsqueeze(-1)
                ).reshape(*lead, n_cv, n_mv, self.d_edge_ro)
                fb_raw = torch.einsum("...ijd,...id->...jd", ew_bwd_w, cv_v_base.float())
                ew_bwd_sum = ew_bwd_w.sum(dim=-3)
                fb_mv = (
                    fb_raw * (1.0 + torch.tanh(cv_gate.float()))
                    + ew_bwd_sum * cv_shift.float()
                ).to(dt) * mm_dt[..., None]

            # 3. Alarm-gated ODD MV refinement + zero-init residual action update
            mv_n2 = self.mv_norm2(z_mv)
            mv_hid = torch.tanh(self.mv_ref_norm(self.mv_ref_in(torch.cat((mv_n2, fb_mv, a_prop_dt[..., None]), dim=-1))))
            mv_hid = mv_hid * (1.0 + torch.tanh(self.alarm_mv_gate(alarm)))
            z_mv = (z_mv + self.mv_ref_out(mv_hid)) * mm_dt[..., None]

            da_r = self.delta_a_head(z_mv)[..., 0].float() * mm_f
            delta_a_f = delta_a_f + da_r

        a_out_1d = a_init_1d + delta_a_f.to(a_init_1d.dtype)
        return a_out_1d if squeeze_out else a_out_1d.unsqueeze(-1)


# ==============================================================================
# 5. Parameter Budget Summary Helper
# ==============================================================================
def latent_coord_v2_param_breakdown(
    d_ch: int = 1536,
    d_edge: int = 320,
    n_heads: int = 16,
    *,
    n_twohop_layers: int = 8,
    n_iters: int = 2,
) -> dict[str, int]:
    """Return exact parameter counts for Swarm O's Upgrade 2 modules via zero-memory `meta` device."""
    with torch.device("meta"):
        ms = CascadedMSVelocityEMA(d_ch)
        twohop = TwoHopSharedNeighborBias(d_edge, n_heads)
        mid_ref = MidEdgeRefiner(d_ch, d_edge)
        readout = TwoIterLatentReadout(d_ch, d_edge, n_iters=n_iters)

    n_ms = sum(p.numel() for p in ms.parameters())
    n_twohop_1 = sum(p.numel() for p in twohop.parameters())
    n_twohop_all = n_twohop_1 * max(1, int(n_twohop_layers))
    n_mid = sum(p.numel() for p in mid_ref.parameters())
    n_ro = sum(p.numel() for p in readout.parameters())
    return {
        "cascaded_ms": n_ms,
        "two_hop_per_layer": n_twohop_1,
        "two_hop_total": n_twohop_all,
        "mid_edge_refiner": n_mid,
        "two_iter_readout": n_ro,
        "total_single_twohop": n_ms + n_twohop_1 + n_mid + n_ro,
        "total_all_layers": n_ms + n_twohop_all + n_mid + n_ro,
    }


__all__ = [
    "CascadedMSState",
    "CascadedMSVelocityEMA",
    "DEFAULT_TAUS_FAST",
    "DEFAULT_TAUS_SLOW",
    "MidEdgeRefiner",
    "TwoHopBiasOutput",
    "TwoHopSharedNeighborBias",
    "TwoIterLatentReadout",
    "latent_coord_v2_param_breakdown",
]
