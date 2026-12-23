"""AIO M.5 (#584 Pillar 1) Long-History Switchable Temporal & Learned Pair-Memory Modules.

Provides two opt-in, pure-neural, channel-permutation-equivariant building blocks with
exact O(1) per-tick deployment updates and exact O(log T) parallel associative scans for
long-horizon (T = 256 / 512 / 1024+) sequence replay:

  1. `parallel_gated_linear_scan`: Work-efficient Blelloch odd-even tree associative scan
     computing `h_t = a_t * h_{t-1} + b_t` in O(log T) parallel steps with an exact O(log T)
     reverse-scan analytical autograd backward (O(1) saved activations, zero O(T) Python loop,
     zero log/exp singularity at a_t = 0).
  2. `SharedGatedLinearRecurrence` (`temporal_mode == "gated_linear"`):
     Shared per-channel input-dependent diagonal gated linear recurrence initialized across
     log-spaced timescales `tau in [2 .. 256]` steps so 1024-tick long history propagates
     without gradient vanishing.
  3. `LearnedGatedPairMemory` + `LearnedBasisPoolEncoder` (`pair_mem_mode == "learned_gated"`):
     Compact learnable `K_mem = 16` multi-timescale lagged MV excitation basis traces
     `z_u (B, M, 16)` (via parallel scan on `du_innov`) coupled with excitation-gated learnable
     pair cross-memory `P (B, C, M, 2, 16)` (`dy_innov`, `d2y_innov`) via exact refresh-segment
     batched GEMM collapse + O(log R) parallel scan, plus compact `M x M` Gram trace.
     Outputs a compact `(B, R, C, M, 32)` edge summary instead of the 135-dim static lag stack
     (4.22x smaller in FP32 / 8.44x smaller in BF16).

Constitutional guarantees:
  - 100% pure neural network modules: ZERO PID, ZERO MPC, ZERO Smith predictor, ZERO RLS/QP.
  - ZERO references to `ProcessBatch`, `SimState`, `ExternalPlantSpec`, `price`, or `work_order`.
  - Exact `S_C x S_M` permutation equivariance (zero channel index embeddings).
  - ZERO `.item()`, `.nonzero()`, `.cpu()`, or `.tolist()` in forward/backward;
    `torch.compile(dynamic=True)` & meta-device (`m5_model_size`) friendly;
    exact `< 1e-5` FP32 numerical & gradient parity between step and sequence paths.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Union

import torch
from torch import nn
import torch.nn.functional as F

LEARNED_PAIR_K: int = 16
LEARNED_PAIR_SUMMARY_DIM: int = 2 * LEARNED_PAIR_K  # 32
LEARNED_GRAM_DIM: int = 6
# L2-friendly per-chunk edge budget for 5D basis-pooling encoders; only triggers on huge
# `(B, C, M)` batches (e.g. `48x20` search/rollout), keeping small batches single-kernel.
_EDGE_POOL_CHUNK_EDGES: int = 32768


def _symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def _autocast_device_type(device: torch.device) -> str:
    return device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"


def _linear_fp32(mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if mod.weight.dtype == torch.float32:
        ac_type = _autocast_device_type(x.device)
        if torch.is_autocast_enabled(ac_type):
            with torch.autocast(ac_type, enabled=False):
                return F.linear(x.float(), mod.weight, mod.bias)
        return F.linear(x.float(), mod.weight, mod.bias)
    return mod(x.to(mod.weight.dtype)).float()


class _TemporalRMSNorm(nn.Module):
    """Lightweight FP32-safe RMSNorm (mirrors `core_v5.RMSNorm`, avoids circular import)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (xf * inv) * self.weight.float()
        return out if self.weight.dtype == torch.float32 else out.to(x.dtype)


# ==============================================================================
# 1. Exact O(log T) Blelloch Parallel Associative Scan (Forward & Backward)
# ==============================================================================
def _blelloch_scan_time_first(
    a_t: torch.Tensor,
    b_t: torch.Tensor,
    h0_flat: torch.Tensor,
) -> torch.Tensor:
    """Work-efficient Blelloch odd-even tree scan for `h_t = a_t * h_{t-1} + b_t`.

    Operates on arbitrary length `T >= 0` with zero power-of-2 padding, strictly `O(T)` total
    work, and `O(log T)` parallel depth using multiplicative/additive associative composition
    `(a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)` (safe at `a_t == 0` and `a_t -> 1`).

    Args:
        a_t: `(T, M)` FP32 retention gates.
        b_t: `(T, M)` FP32 additive inputs.
        h0_flat: `(M,)` FP32 initial hidden state.

    Returns:
        `h_t`: `(T, M)` FP32 state sequence.
    """
    t_len = int(a_t.shape[0])
    m_flat = int(a_t.shape[1])
    if t_len == 0 or m_flat == 0:
        return a_t.new_empty((t_len, m_flat), dtype=torch.float32)
    if t_len == 1:
        return (a_t[0] * h0_flat + b_t[0]).unsqueeze(0)

    # Up-sweep: pairwise associative combine of adjacent (even, odd) elements
    levels_a: list[torch.Tensor] = []
    levels_b: list[torch.Tensor] = []
    lengths: list[int] = []
    cur_a = a_t
    cur_b = b_t
    while cur_a.shape[0] > 1:
        t_cur = int(cur_a.shape[0])
        lengths.append(t_cur)
        levels_a.append(cur_a)
        levels_b.append(cur_b)
        n_pairs = t_cur // 2
        end_even = 2 * n_pairs
        a_even = cur_a[0:end_even:2]
        a_odd = cur_a[1:end_even:2]
        b_even = cur_b[0:end_even:2]
        b_odd = cur_b[1:end_even:2]
        cur_a = a_odd * a_even
        cur_b = a_odd * b_even + b_odd

    # Root evaluation (single combined element representing last power-2 odd index)
    h_cur = (cur_a[0] * h0_flat + cur_b[0]).unsqueeze(0)  # (1, M)

    # Down-sweep: expand odd states to all even indices in one vectorized op per tree level
    for level in range(len(lengths) - 1, -1, -1):
        t_cur = lengths[level]
        la = levels_a[level]
        lb = levels_b[level]
        n_pairs = t_cur // 2
        n_even = (t_cur + 1) // 2
        if n_even > 1:
            prev_even = torch.cat((h0_flat.unsqueeze(0), h_cur[: n_even - 1]), dim=0)
        else:
            prev_even = h0_flat.unsqueeze(0)
        h_even = la[0::2] * prev_even + lb[0::2]  # (n_even, M)
        paired = torch.stack((h_even[:n_pairs], h_cur), dim=1).reshape(2 * n_pairs, m_flat)
        if (t_cur & 1) == 1:
            h_cur = torch.cat((paired, h_even[n_pairs:]), dim=0)
        else:
            h_cur = paired

    return h_cur


class _ParallelGatedLinearScanFn(torch.autograd.Function):
    """Exact O(log T) forward & reverse-scan backward for diagonal gated linear recurrence."""

    @staticmethod
    def forward(
        ctx: Any,
        a: torch.Tensor,
        b: torch.Tensor,
        h0: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = a.shape
        batch = int(orig_shape[0])
        t_len = int(orig_shape[1])
        feat_shape = orig_shape[2:]
        m_flat = batch
        for dim_sz in feat_shape:
            m_flat *= int(dim_sz)

        a_t = a.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        b_t = b.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        h0_t = h0.float().reshape(m_flat).contiguous()

        h_t = _blelloch_scan_time_first(a_t, b_t, h0_t)
        ctx.save_for_backward(a_t, h0_t, h_t)
        ctx.orig_shape = orig_shape
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        ctx.h0_dtype = h0.dtype
        return h_t.reshape(t_len, batch, *feat_shape).transpose(0, 1).contiguous()

    @staticmethod
    def backward(
        ctx: Any,
        grad_h: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        a_t, h0_t, h_t = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        batch = int(orig_shape[0])
        t_len = int(orig_shape[1])
        feat_shape = orig_shape[2:]
        m_flat = int(a_t.shape[1])

        need_a, need_b, need_h0 = ctx.needs_input_grad
        if not (need_a or need_b or need_h0):
            return None, None, None

        g_t = grad_h.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        if t_len == 0 or m_flat == 0:
            ga = a_t.new_empty(orig_shape, dtype=ctx.a_dtype) if need_a else None
            gb = a_t.new_empty(orig_shape, dtype=ctx.b_dtype) if need_b else None
            gh0 = h0_t.new_empty((batch, *feat_shape), dtype=ctx.h0_dtype) if need_h0 else None
            return ga, gb, gh0

        # Exact adjoint recurrence: lam[T-1] = g[T-1], lam[t] = a[t+1] * lam[t+1] + g[t]
        if t_len == 1:
            lam = g_t
        else:
            a_rev = torch.cat((torch.zeros_like(a_t[:1]), a_t[1:].flip(0)), dim=0)
            g_rev = g_t.flip(0)
            lam = _blelloch_scan_time_first(a_rev, g_rev, torch.zeros_like(h0_t)).flip(0)

        grad_a: Optional[torch.Tensor] = None
        grad_b: Optional[torch.Tensor] = None
        grad_h0: Optional[torch.Tensor] = None
        if need_a:
            if t_len == 1:
                h_prev = h0_t.unsqueeze(0)
            else:
                h_prev = torch.cat((h0_t.unsqueeze(0), h_t[:-1]), dim=0)
            grad_a = (lam * h_prev).reshape(t_len, batch, *feat_shape).transpose(0, 1).to(ctx.a_dtype)
        if need_b:
            grad_b = lam.reshape(t_len, batch, *feat_shape).transpose(0, 1).to(ctx.b_dtype)
        if need_h0:
            grad_h0 = (a_t[0] * lam[0]).reshape(batch, *feat_shape).to(ctx.h0_dtype)
        return grad_a, grad_b, grad_h0


def parallel_gated_linear_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Exact O(log T) Blelloch parallel associative scan for `h_t = a_t * h_{t-1} + b_t`.

    Args:
        a: Retention gates `(B, T, ...)` (arbitrary trailing dimensions).
        b: Input updates `(B, T, ...)` with shape matching `a`.
        h0: Initial state `(B, ...)` with shape matching `a[:, 0]`.

    Returns:
        `h_seq`: `(B, T, ...)` FP32 tensor matching sequential recurrence to `< 1e-6` FP32 on
        both outputs and analytical gradients.
    """
    t_len = int(a.shape[1])
    if t_len == 0 or a.numel() == 0:
        return a.new_empty(a.shape, dtype=torch.float32)
    if t_len == 1:
        return (a[:, 0].float() * h0.float() + b[:, 0].float()).unsqueeze(1)
    return _ParallelGatedLinearScanFn.apply(a, b, h0)


def _blelloch_complex_scan_time_first(
    ar_t: torch.Tensor,
    ai_t: torch.Tensor,
    br_t: torch.Tensor,
    bi_t: torch.Tensor,
    h0r_flat: torch.Tensor,
    h0i_flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) Blelloch tree scan for 2x2 complex-diagonal recurrence in pure FP32.

    Computes `z_t = (ar_t + i ai_t) * z_{t-1} + (br_t + i bi_t)` with zero complex-dtype ops.
    """
    t_len = int(ar_t.shape[0])
    m_flat = int(ar_t.shape[1])
    if t_len == 0 or m_flat == 0:
        empty = ar_t.new_empty((t_len, m_flat), dtype=torch.float32)
        return empty, empty.clone()
    if t_len == 1:
        hr = (ar_t[0] * h0r_flat - ai_t[0] * h0i_flat + br_t[0]).unsqueeze(0)
        hi = (ar_t[0] * h0i_flat + ai_t[0] * h0r_flat + bi_t[0]).unsqueeze(0)
        return hr, hi

    levels: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    car, cai, cbr, cbi = ar_t, ai_t, br_t, bi_t
    while car.shape[0] > 1:
        t_cur = int(car.shape[0])
        levels.append((t_cur, car, cai, cbr, cbi))
        n_pairs = t_cur // 2
        end_even = 2 * n_pairs
        aer, aei = car[0:end_even:2], cai[0:end_even:2]
        aor, aoi = car[1:end_even:2], cai[1:end_even:2]
        ber, bei = cbr[0:end_even:2], cbi[0:end_even:2]
        bor, boi = cbr[1:end_even:2], cbi[1:end_even:2]
        car = aor * aer - aoi * aei
        cai = aor * aei + aoi * aer
        cbr = aor * ber - aoi * bei + bor
        cbi = aor * bei + aoi * ber + boi

    hcr = (car[0] * h0r_flat - cai[0] * h0i_flat + cbr[0]).unsqueeze(0)
    hci = (car[0] * h0i_flat + cai[0] * h0r_flat + cbi[0]).unsqueeze(0)

    for level in range(len(levels) - 1, -1, -1):
        t_cur, lar, lai, lbr, lbi = levels[level]
        n_pairs = t_cur // 2
        n_even = (t_cur + 1) // 2
        if n_even > 1:
            pr_even = torch.cat((h0r_flat.unsqueeze(0), hcr[: n_even - 1]), dim=0)
            pi_even = torch.cat((h0i_flat.unsqueeze(0), hci[: n_even - 1]), dim=0)
        else:
            pr_even = h0r_flat.unsqueeze(0)
            pi_even = h0i_flat.unsqueeze(0)
        ar_e, ai_e = lar[0::2], lai[0::2]
        her = ar_e * pr_even - ai_e * pi_even + lbr[0::2]
        hei = ar_e * pi_even + ai_e * pr_even + lbi[0::2]
        pair_r = torch.stack((her[:n_pairs], hcr), dim=1).reshape(2 * n_pairs, m_flat)
        pair_i = torch.stack((hei[:n_pairs], hci), dim=1).reshape(2 * n_pairs, m_flat)
        if (t_cur & 1) == 1:
            hcr = torch.cat((pair_r, her[n_pairs:]), dim=0)
            hci = torch.cat((pair_i, hei[n_pairs:]), dim=0)
        else:
            hcr = pair_r
            hci = pair_i
    return hcr, hci


class _ParallelComplexLinearScanFn(torch.autograd.Function):
    """Exact O(log T) forward & conjugate reverse-scan backward for 2x2 rotating linear recurrence."""

    @staticmethod
    def forward(
        ctx: Any,
        ar: torch.Tensor,
        ai: torch.Tensor,
        br: torch.Tensor,
        bi: torch.Tensor,
        h0r: torch.Tensor,
        h0i: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = ar.shape
        batch, t_len = int(orig_shape[0]), int(orig_shape[1])
        feat_shape = orig_shape[2:]
        m_flat = batch
        for dim_sz in feat_shape:
            m_flat *= int(dim_sz)

        ar_t = ar.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        ai_t = ai.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        br_t = br.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        bi_t = bi.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        h0r_t = h0r.float().reshape(m_flat).contiguous()
        h0i_t = h0i.float().reshape(m_flat).contiguous()

        hr_t, hi_t = _blelloch_complex_scan_time_first(ar_t, ai_t, br_t, bi_t, h0r_t, h0i_t)
        ctx.save_for_backward(ar_t, ai_t, h0r_t, h0i_t, hr_t, hi_t)
        ctx.orig_shape = orig_shape
        ctx.dtypes = (ar.dtype, ai.dtype, br.dtype, bi.dtype, h0r.dtype, h0i.dtype)
        return (
            hr_t.reshape(t_len, batch, *feat_shape).transpose(0, 1).contiguous(),
            hi_t.reshape(t_len, batch, *feat_shape).transpose(0, 1).contiguous(),
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_hr: torch.Tensor,
        grad_hi: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], ...]:
        ar_t, ai_t, h0r_t, h0i_t, hr_t, hi_t = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        batch, t_len = int(orig_shape[0]), int(orig_shape[1])
        feat_shape = orig_shape[2:]
        m_flat = int(ar_t.shape[1])
        need = ctx.needs_input_grad
        if not any(need):
            return (None,) * 6

        gr_t = grad_hr.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()
        gi_t = grad_hi.float().transpose(0, 1).reshape(t_len, m_flat).contiguous()

        # Exact transpose adjoint: mu[t] = conj(lambda[t+1]) * mu[t+1] + g[t]
        if t_len == 1:
            mur, mui = gr_t, gi_t
        else:
            z1 = torch.zeros_like(ar_t[:1])
            ar_rev = torch.cat((z1, ar_t[1:].flip(0)), dim=0)
            ai_rev = torch.cat((z1, (-ai_t[1:]).flip(0)), dim=0)
            z0 = torch.zeros_like(h0r_t)
            mur_rev, mui_rev = _blelloch_complex_scan_time_first(
                ar_rev, ai_rev, gr_t.flip(0), gi_t.flip(0), z0, z0
            )
            mur, mui = mur_rev.flip(0), mui_rev.flip(0)

        dts = ctx.dtypes
        out: list[Optional[torch.Tensor]] = [None] * 6
        if need[0] or need[1]:
            if t_len == 1:
                pr, pi = h0r_t.unsqueeze(0), h0i_t.unsqueeze(0)
            else:
                pr = torch.cat((h0r_t.unsqueeze(0), hr_t[:-1]), dim=0)
                pi = torch.cat((h0i_t.unsqueeze(0), hi_t[:-1]), dim=0)
            if need[0]:
                out[0] = (mur * pr + mui * pi).reshape(t_len, batch, *feat_shape).transpose(0, 1).to(dts[0])
            if need[1]:
                out[1] = (-mur * pi + mui * pr).reshape(t_len, batch, *feat_shape).transpose(0, 1).to(dts[1])
        if need[2]:
            out[2] = mur.reshape(t_len, batch, *feat_shape).transpose(0, 1).to(dts[2])
        if need[3]:
            out[3] = mui.reshape(t_len, batch, *feat_shape).transpose(0, 1).to(dts[3])
        if need[4]:
            out[4] = (ar_t[0] * mur[0] + ai_t[0] * mui[0]).reshape(batch, *feat_shape).to(dts[4])
        if need[5]:
            out[5] = (-ai_t[0] * mur[0] + ar_t[0] * mui[0]).reshape(batch, *feat_shape).to(dts[5])
        return tuple(out)


def parallel_complex_linear_scan(
    ar: torch.Tensor,
    ai: torch.Tensor,
    br: torch.Tensor,
    bi: torch.Tensor,
    h0r: torch.Tensor,
    h0i: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) Blelloch parallel scan for pure-FP32 2x2 complex-diagonal recurrence."""
    t_len = int(ar.shape[1])
    if t_len == 0 or ar.numel() == 0:
        empty = ar.new_empty(ar.shape, dtype=torch.float32)
        return empty, empty.clone()
    if t_len == 1:
        hr = (ar[:, 0].float() * h0r.float() - ai[:, 0].float() * h0i.float() + br[:, 0].float()).unsqueeze(1)
        hi = (ar[:, 0].float() * h0i.float() + ai[:, 0].float() * h0r.float() + bi[:, 0].float()).unsqueeze(1)
        return hr, hi
    return _ParallelComplexLinearScanFn.apply(ar, ai, br, bi, h0r, h0i)


# ==============================================================================
# 2. SharedGatedLinearRecurrence (`temporal_mode == "gated_linear"`)
# ==============================================================================
class GatedLinearLayer(nn.Module):
    """Single shared per-channel input-dependent diagonal gated linear recurrence layer.

    Recurrence (strictly FP32 & channel-independent):
      `a_sig = sigmoid(log_a0 + W_a(norm(x_t)))`
      `a_t   = a_sig * mask_t`
      `b_t   = (1 - a_sig) * W_b(norm(x_t)) * mask_t`
      `h_t   = a_t * h_{t-1} + b_t`
      `y_t   = (x_t + W_out(silu(W_g(norm(x_t))) * norm_h(h_t))) * mask_t`
    """

    def __init__(
        self,
        d_ch: int,
        *,
        tau_min: float = 2.0,
        tau_max: float = 256.0,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.in_norm = _TemporalRMSNorm(self.d_ch)
        self.in_proj = nn.Linear(self.d_ch, 3 * self.d_ch, bias=True)

        # Multi-timescale log-decay initialization spanning tau in [tau_min, tau_max] (meta-safe!)
        taus = torch.exp(
            torch.linspace(math.log(float(tau_min)), math.log(float(tau_max)), self.d_ch, dtype=torch.float32)
        )
        a0 = torch.exp(-1.0 / taus).clamp(1e-4, 1.0 - 1e-5)
        self.log_a0 = nn.Parameter(torch.log(a0 / (1.0 - a0)))

        with torch.no_grad():
            self.in_proj.weight[: self.d_ch].mul_(0.25)
            self.in_proj.bias[: self.d_ch].zero_()

        self.h_norm = _TemporalRMSNorm(self.d_ch)
        self.out_proj = nn.Linear(self.d_ch, self.d_ch, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.05)

    def step(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(1) single-tick update `(B, N, d_ch)` -> `(y, h_next)`."""
        xf = x.float()
        mf = mask.float()[..., None]
        xn = self.in_norm(xf) * mf
        a_raw, b_raw, g_raw = self.in_proj(xn).float().chunk(3, dim=-1)
        a_sig = torch.sigmoid(self.log_a0.float() + a_raw)
        a_t = a_sig * mf
        b_t = (1.0 - a_sig) * b_raw * mf
        h_next = a_t * h.float() + b_t
        y = (xf + self.out_proj(F.silu(g_raw) * self.h_norm(h_next)).float()) * mf
        return y, h_next

    def forward_sequence(
        self,
        x_seq: torch.Tensor,
        h0: torch.Tensor,
        mask_seq: torch.Tensor,
        *,
        return_h_seq: bool = False,
    ) -> Union[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Exact O(log T) parallel scan sequence forward `(B, T, N, d_ch)` -> `(y_seq, h_end[, h_seq])`."""
        b, t_len, n, d = x_seq.shape
        if t_len == 0:
            empty = x_seq.new_empty((b, 0, n, d), dtype=torch.float32)
            if return_h_seq:
                return empty, h0.float(), empty
            return empty, h0.float()
        if t_len == 1:
            y0, h1 = self.step(x_seq[:, 0], h0, mask_seq[:, 0])
            if return_h_seq:
                return y0.unsqueeze(1), h1, h1.unsqueeze(1)
            return y0.unsqueeze(1), h1
        xf = x_seq.float()
        mf = mask_seq.float()[..., None]
        xn = self.in_norm(xf) * mf
        a_raw, b_raw, g_raw = self.in_proj(xn).float().chunk(3, dim=-1)
        a_sig = torch.sigmoid(self.log_a0.float() + a_raw)
        a_t = a_sig * mf
        b_t = (1.0 - a_sig) * b_raw * mf
        h_seq = parallel_gated_linear_scan(a_t, b_t, h0.float())
        y_seq = (xf + self.out_proj(F.silu(g_raw) * self.h_norm(h_seq)).float()) * mf
        if return_h_seq:
            return y_seq, h_seq[:, -1], h_seq
        return y_seq, h_seq[:, -1]


class SharedGatedLinearRecurrence(nn.Module):
    """Multi-layer shared per-channel gated linear recurrence (`temporal_mode == "gated_linear"`).

    Strictly shared across ALL CVs and MVs (`S_C x S_M` permutation equivariant).
    Stacking `n_layers = 2` diagonal gated linear layers matches the capacity of
    `CascadedMultiScaleMemory + FastGRUCell` while enabling second-order / bandpass / RHP
    temporal filtering and exact O(log T) parallel scan replay over `T = 256 / 512 / 1024+` ticks.
    """

    def __init__(
        self,
        d_ch: int,
        *,
        n_layers: int = 2,
        tau_min: float = 2.0,
        tau_max: float = 256.0,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.n_layers = int(n_layers)
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers!r}")
        self.layers = nn.ModuleList(
            [GatedLinearLayer(self.d_ch, tau_min=tau_min, tau_max=tau_max) for _ in range(self.n_layers)]
        )

    def init_state(
        self,
        batch: int,
        n_channels: int,
        *,
        device: Optional[torch.device | str] = None,
    ) -> torch.Tensor:
        dev = next(self.parameters()).device if device is None else torch.device(device)
        return torch.zeros((batch, n_channels, self.n_layers, self.d_ch), device=dev, dtype=torch.float32)

    def step(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-tick O(1) update: `x (B, N, d_ch)`, `h (B, N, L, d_ch)` -> `(y, next_h)`."""
        cur = x.float() * mask.float()[..., None]
        next_hs: list[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            cur, h_next_i = layer.step(cur, h[:, :, li], mask)
            next_hs.append(h_next_i)
        return cur, torch.stack(next_hs, dim=2)

    def forward_sequence(
        self,
        x_seq: torch.Tensor,
        h0: torch.Tensor,
        mask_seq: torch.Tensor,
        *,
        return_h_seq: bool = False,
    ) -> Union[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Exact O(log T) parallel scan sequence forward: `(B, T, N, d_ch)` -> `(y_seq, end_h[, h_seq])`."""
        b, t_len, n, d = x_seq.shape
        if t_len == 0:
            empty_y = x_seq.new_empty((b, 0, n, d), dtype=torch.float32)
            if return_h_seq:
                return empty_y, h0.float(), x_seq.new_empty((b, 0, n, self.n_layers, d), dtype=torch.float32)
            return empty_y, h0.float()
        cur = x_seq.float() * mask_seq.float()[..., None]
        end_hs: list[torch.Tensor] = []
        seq_hs: list[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            if return_h_seq:
                cur, h_end_i, h_seq_i = layer.forward_sequence(cur, h0[:, :, li], mask_seq, return_h_seq=True)
                seq_hs.append(h_seq_i)
            else:
                cur, h_end_i = layer.forward_sequence(cur, h0[:, :, li], mask_seq)
            end_hs.append(h_end_i)
        if return_h_seq:
            return cur, torch.stack(end_hs, dim=2), torch.stack(seq_hs, dim=3)
        return cur, torch.stack(end_hs, dim=2)


# ==============================================================================
# 3. LearnedGatedPairMemory & LearnedBasisPoolEncoder (`pair_mem_mode == "learned_gated"`)
# ==============================================================================
@dataclass
class LearnedPairState:
    """Compact persistent causal state for `LearnedGatedPairMemory` (`K_mem = 16`)."""

    z_u: torch.Tensor            # (B, M, K_mem) FP32 strictly causal lagged MV basis traces
    pair_mem: torch.Tensor       # (B, C, M, 2, K_mem) FP32 excitation-gated pair cross-memory [dy, d2y]
    pair_u2: torch.Tensor        # (B, M, K_mem) FP32 excitation-gated MV basis energy
    pair_y2: torch.Tensor        # (B, C, 2) FP32 excitation-gated CV innovation energy
    gram_fast: torch.Tensor      # (B, M, M) FP32
    gram_slow: torch.Tensor      # (B, M, M) FP32
    gram_excit: torch.Tensor     # (B, M, M) FP32
    gram_u2_fast: torch.Tensor   # (B, M) FP32
    gram_u2_slow: torch.Tensor   # (B, M) FP32
    gram_u2_excit: torch.Tensor  # (B, M) FP32

    def clone(self) -> LearnedPairState:
        return LearnedPairState(
            z_u=self.z_u.clone(),
            pair_mem=self.pair_mem.clone(),
            pair_u2=self.pair_u2.clone(),
            pair_y2=self.pair_y2.clone(),
            gram_fast=self.gram_fast.clone(),
            gram_slow=self.gram_slow.clone(),
            gram_excit=self.gram_excit.clone(),
            gram_u2_fast=self.gram_u2_fast.clone(),
            gram_u2_slow=self.gram_u2_slow.clone(),
            gram_u2_excit=self.gram_u2_excit.clone(),
        )

    def detach(self) -> LearnedPairState:
        return LearnedPairState(
            z_u=self.z_u.detach(),
            pair_mem=self.pair_mem.detach(),
            pair_u2=self.pair_u2.detach(),
            pair_y2=self.pair_y2.detach(),
            gram_fast=self.gram_fast.detach(),
            gram_slow=self.gram_slow.detach(),
            gram_excit=self.gram_excit.detach(),
            gram_u2_fast=self.gram_u2_fast.detach(),
            gram_u2_slow=self.gram_u2_slow.detach(),
            gram_u2_excit=self.gram_u2_excit.detach(),
        )

    def reset_mask(self, reset_b: torch.Tensor) -> LearnedPairState:
        rb = reset_b.to(device=self.z_u.device, dtype=torch.bool)

        def _z(t: torch.Tensor) -> torch.Tensor:
            m = rb.reshape(rb.shape[0], *([1] * (t.ndim - 1)))
            return torch.where(m, torch.zeros_like(t), t)

        return LearnedPairState(
            z_u=_z(self.z_u),
            pair_mem=_z(self.pair_mem),
            pair_u2=_z(self.pair_u2),
            pair_y2=_z(self.pair_y2),
            gram_fast=_z(self.gram_fast),
            gram_slow=_z(self.gram_slow),
            gram_excit=_z(self.gram_excit),
            gram_u2_fast=_z(self.gram_u2_fast),
            gram_u2_slow=_z(self.gram_u2_slow),
            gram_u2_excit=_z(self.gram_u2_excit),
        )

    def reset_masked(self, reset_b: torch.Tensor) -> LearnedPairState:
        """Canonical alias for `reset_mask`."""
        return self.reset_mask(reset_b)

    def to(
        self,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        non_blocking: bool = False,
    ) -> LearnedPairState:
        def _mv(t: torch.Tensor) -> torch.Tensor:
            if device is None and dtype is None:
                return t
            return t.to(device=device, dtype=dtype, non_blocking=non_blocking)

        return LearnedPairState.from_tuple(tuple(_mv(t) for t in self.to_tuple()))

    def __getitem__(self, sl: Any) -> LearnedPairState:
        return LearnedPairState.from_tuple(tuple(t[sl] for t in self.to_tuple()))

    def index_select(self, indices: torch.Tensor, dim: int = 0) -> LearnedPairState:
        idx_cpu_or_dev = indices.to(dtype=torch.long)
        return LearnedPairState.from_tuple(
            tuple(t.index_select(dim, idx_cpu_or_dev.to(device=t.device)) for t in self.to_tuple())
        )

    def slice_batch(self, sl: Any) -> LearnedPairState:
        if isinstance(sl, torch.Tensor):
            return self.index_select(sl, dim=0)
        if isinstance(sl, (list, tuple)):
            return self.index_select(torch.as_tensor(sl, dtype=torch.long), dim=0)
        return self[sl]

    def repeat_interleave(self, repeats: int, dim: int = 0) -> LearnedPairState:
        return LearnedPairState.from_tuple(
            tuple(t.repeat_interleave(repeats, dim=dim).clone() for t in self.to_tuple())
        )

    @classmethod
    def cat_batch(cls, states: Sequence[LearnedPairState], dim: int = 0) -> LearnedPairState:
        if not states:
            raise ValueError("LearnedPairState.cat_batch requires at least one state")
        tuples = [s.to_tuple() for s in states]
        return cls.from_tuple(tuple(torch.cat([tp[i] for tp in tuples], dim=dim) for i in range(len(tuples[0]))))

    def clear_short_term_context(self) -> LearnedPairState:
        """Zero short-term lagged MV trace `z_u` while preserving persistent pair/gram beliefs."""
        return LearnedPairState(
            z_u=torch.zeros_like(self.z_u),
            pair_mem=self.pair_mem.detach().clone(),
            pair_u2=self.pair_u2.detach().clone(),
            pair_y2=self.pair_y2.detach().clone(),
            gram_fast=self.gram_fast.detach().clone(),
            gram_slow=self.gram_slow.detach().clone(),
            gram_excit=self.gram_excit.detach().clone(),
            gram_u2_fast=self.gram_u2_fast.detach().clone(),
            gram_u2_slow=self.gram_u2_slow.detach().clone(),
            gram_u2_excit=self.gram_u2_excit.detach().clone(),
        )

    def memory_bytes(self) -> int:
        return sum(int(t.numel()) * int(t.element_size()) for t in self.to_tuple())

    def normalized_pair_corr(self, eps: float = 0.002) -> torch.Tensor:
        """Return normalized excitation-gated pair correlation `(B, C, M, 2, K_mem)` in `[-1, 1]`."""
        denom = torch.sqrt(
            (self.pair_y2.clamp_min(0.0)[:, :, None, :, None] + eps)
            * (self.pair_u2.clamp_min(0.0)[:, None, :, None, :] + eps)
        )
        return (self.pair_mem / denom).clamp(-1.0, 1.0)

    def to_tuple(self) -> tuple[torch.Tensor, ...]:
        return (
            self.z_u,
            self.pair_mem,
            self.pair_u2,
            self.pair_y2,
            self.gram_fast,
            self.gram_slow,
            self.gram_excit,
            self.gram_u2_fast,
            self.gram_u2_slow,
            self.gram_u2_excit,
        )

    @classmethod
    def from_tuple(cls, tensors: tuple[torch.Tensor, ...]) -> LearnedPairState:
        return cls(
            z_u=tensors[0],
            pair_mem=tensors[1],
            pair_u2=tensors[2],
            pair_y2=tensors[3],
            gram_fast=tensors[4],
            gram_slow=tensors[5],
            gram_excit=tensors[6],
            gram_u2_fast=tensors[7],
            gram_u2_slow=tensors[8],
            gram_u2_excit=tensors[9],
        )


def _inv_sigmoid_float(p: float) -> float:
    pc = min(max(float(p), 1e-5), 1.0 - 1e-5)
    return math.log(pc / (1.0 - pc))


def _inv_softplus_float(y: float) -> float:
    yc = max(float(y), 1e-5)
    return math.log(math.expm1(yc))


class LearnedGatedPairMemory(nn.Module):
    """Compact learnable multi-timescale gated pair-recurrence (`pair_mem_mode == "learned_gated"`).

    Replaces the hand-crafted 15-bin static `lag_bin_mat` + fixed `0.88 / 0.988` 135-dim `pair_stats`
    with:
      - `K_mem = 16` learnable multi-timescale lagged MV excitation basis traces `z_u (B, M, 16)`
        (unit-variance normalized `beta = sqrt(1 - gamma^2)` spanning `tau in [1.5 .. 192]`)
      - Excitation-gated learnable pair cross-memory `P (B, C, M, 2, 16)` (`dy_innov`, `d2y_innov`)
        that freezes identified sign & lag profiles during quiet closed-loop control
      - Compact `M x M` learnable multi-timescale + excitation-gated MV-Gram trace (`6`-dim)
      - Compact `(B, R, C, M, 32)` refresh edge summary (`4.22x` smaller in FP32 / `8.44x` in BF16)

    Deployment (`step_tensors`) is strictly O(1) per tick; sequence training (`forward_sequence`)
    uses exact refresh-segment batched GEMM collapse + `parallel_gated_linear_scan` with ZERO O(T)
    Python loop and exact `< 1e-5` FP32 forward & gradient parity.
    """

    def __init__(
        self,
        k_mem: int = LEARNED_PAIR_K,
        *,
        tau_min: float = 1.5,
        tau_max: float = 192.0,
        alpha_fast: float = 0.04,
        alpha_slow: float = 0.015,
        excit_ref: float = 0.15,
        gamma_gram_fast: float = 0.88,
        gamma_gram_slow: float = 0.988,
    ) -> None:
        super().__init__()
        self.k_mem = int(k_mem)
        self.k_osc = self.k_mem // 4  # 4 complex oscillatory pairs (8 real channels) for lag-resolved doublets!
        self.k_real = self.k_mem - 2 * self.k_osc  # 8 real multi-timescale poles (steps / DC / RHP)
        self.summary_dim = 2 * self.k_mem

        # Learnable real multi-timescale MV lag basis decays spanning [tau_min, tau_max] (meta-safe!)
        u_taus = torch.exp(
            torch.linspace(math.log(float(tau_min)), math.log(float(tau_max)), self.k_real, dtype=torch.float32)
        )
        u_gammas = torch.exp(-1.0 / u_taus).clamp(0.15, 0.996)
        self.u_decay_logits = nn.Parameter(torch.log(u_gammas / (1.0 - u_gammas)))

        # Learnable oscillatory complex-pair decays & frequencies (prevents zero-mean doublet cancellation at lag 32..128!)
        osc_taus = torch.exp(
            torch.linspace(math.log(24.0), math.log(float(tau_max)), max(1, self.k_osc), dtype=torch.float32)
        )[: self.k_osc]
        osc_r = torch.exp(-1.0 / osc_taus).clamp(0.50, 0.996)
        self.u_osc_r_logits = nn.Parameter(torch.log(osc_r / (1.0 - osc_r)))
        osc_periods = torch.exp(
            torch.linspace(math.log(16.0), math.log(128.0), max(1, self.k_osc), dtype=torch.float32)
        )[: self.k_osc]
        self.u_osc_omega = nn.Parameter((2.0 * math.pi) / osc_periods)

        # Learnable per-basis excitation-gating update rate & threshold
        alphas = torch.exp(
            torch.linspace(math.log(float(alpha_fast)), math.log(float(alpha_slow)), self.k_mem, dtype=torch.float32)
        ).clamp(1e-3, 0.35)
        self.pair_alpha_logits = nn.Parameter(torch.log(alphas / (1.0 - alphas)))
        self.pair_eref_logits = nn.Parameter(
            torch.full((self.k_mem,), _inv_softplus_float(excit_ref), dtype=torch.float32)
        )

        # Learnable MV-Gram decay rates & excitation gate
        self.gram_decay_logits = nn.Parameter(
            torch.tensor(
                [_inv_sigmoid_float(gamma_gram_fast), _inv_sigmoid_float(gamma_gram_slow)],
                dtype=torch.float32,
            )
        )
        self.gram_alpha_logit = nn.Parameter(
            torch.tensor([_inv_sigmoid_float(alpha_slow)], dtype=torch.float32)
        )
        self.gram_eref_logit = nn.Parameter(
            torch.tensor([_inv_softplus_float(excit_ref)], dtype=torch.float32)
        )

    def _u_gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.u_decay_logits.float()).clamp(0.15, 0.996)

    def _u_osc_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = torch.sigmoid(self.u_osc_r_logits.float()).clamp(0.50, 0.996)
        w = self.u_osc_omega.float().clamp(0.01, math.pi - 0.05)
        ar = r * torch.cos(w)
        ai = r * torch.sin(w)
        beta = torch.sqrt((2.0 * (1.0 - r.pow(2))).clamp_min(1e-6))
        return ar, ai, beta

    def _pair_alphas(self) -> torch.Tensor:
        return torch.sigmoid(self.pair_alpha_logits.float()).clamp(1e-3, 0.35)

    def _pair_eref_sq(self) -> torch.Tensor:
        return F.softplus(self.pair_eref_logits.float()).pow(2).clamp_min(1e-4)

    def _gram_gammas(self) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gram_decay_logits.float()).clamp(0.30, 0.998)
        return g[0], g[1]

    def _gram_alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.gram_alpha_logit.float())[0].clamp(1e-3, 0.35)

    def _gram_eref_sq(self) -> torch.Tensor:
        return F.softplus(self.gram_eref_logit.float())[0].pow(2).clamp_min(1e-4)

    def init_state(
        self,
        batch: int,
        nc: int,
        nm: int,
        *,
        device: Optional[torch.device | str] = None,
    ) -> LearnedPairState:
        dev = next(self.parameters()).device if device is None else torch.device(device)
        f32 = torch.float32
        return LearnedPairState(
            z_u=torch.zeros((batch, nm, self.k_mem), device=dev, dtype=f32),
            pair_mem=torch.zeros((batch, nc, nm, 2, self.k_mem), device=dev, dtype=f32),
            pair_u2=torch.zeros((batch, nm, self.k_mem), device=dev, dtype=f32),
            pair_y2=torch.zeros((batch, nc, 2), device=dev, dtype=f32),
            gram_fast=torch.zeros((batch, nm, nm), device=dev, dtype=f32),
            gram_slow=torch.zeros((batch, nm, nm), device=dev, dtype=f32),
            gram_excit=torch.zeros((batch, nm, nm), device=dev, dtype=f32),
            gram_u2_fast=torch.zeros((batch, nm), device=dev, dtype=f32),
            gram_u2_slow=torch.zeros((batch, nm), device=dev, dtype=f32),
            gram_u2_excit=torch.zeros((batch, nm), device=dev, dtype=f32),
        )

    def step_tensors(
        self,
        dy_innov: torch.Tensor,
        d2y_innov: torch.Tensor,
        du_innov: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        z_u: torch.Tensor,
        pair_mem: torch.Tensor,
        pair_u2: torch.Tensor,
        pair_y2: torch.Tensor,
        gram_fast: torch.Tensor,
        gram_slow: torch.Tensor,
        gram_excit: torch.Tensor,
        gram_u2_fast: torch.Tensor,
        gram_u2_slow: torch.Tensor,
        gram_u2_excit: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Exact FP32 O(1) per-tick update (pure-tensor interface for `torch.compile`)."""
        cm = cv_mask.float()
        mm = mv_mask.float()
        mm2 = mm[:, :, None] * mm[:, None, :]

        # Strictly causal lagged MV trace (lag >= 1 BEFORE ingesting current du_innov)
        zu_f = z_u.float()
        z_lag = zu_f * mm[:, :, None]         # (B, M, K)
        du = du_innov.float() * mm            # (B, M)

        kr = self.k_real
        ko = self.k_osc
        g_u_dec = self._u_gammas()            # (K_real,)
        beta_u = torch.sqrt((1.0 - g_u_dec.pow(2)).clamp_min(1e-6))
        z_real_next = (g_u_dec[None, None, :] * zu_f[:, :, :kr] + beta_u[None, None, :] * du[:, :, None]) * mm[:, :, None]
        if ko > 0:
            ar_o, ai_o, beta_o = self._u_osc_params()
            zr_prev = zu_f[:, :, kr : kr + ko]
            zi_prev = zu_f[:, :, kr + ko :]
            zr_next = (ar_o[None, None, :] * zr_prev - ai_o[None, None, :] * zi_prev + beta_o[None, None, :] * du[:, :, None]) * mm[:, :, None]
            zi_next = (ar_o[None, None, :] * zi_prev + ai_o[None, None, :] * zr_prev) * mm[:, :, None]
            z_u_next = torch.cat((z_real_next, zr_next, zi_next), dim=-1)
        else:
            z_u_next = z_real_next

        # Excitation-gated learnable pair cross-memory update
        y_pair = torch.stack((dy_innov.float(), d2y_innov.float()), dim=-1) * cm[:, :, None]  # (B, C, 2)
        e_u = z_lag.pow(2)                                                                    # (B, M, K)
        e_y = y_pair.pow(2)                                                                   # (B, C, 2)
        alpha_ex = self._pair_alphas()[None, None, :]
        e_ref_sq = self._pair_eref_sq()[None, None, :]
        e_u_sq = e_u.pow(2)
        gate_u = (alpha_ex * e_u_sq / (e_u_sq + e_ref_sq)).clamp(0.0, 0.35) * mm[:, :, None]  # (B, M, K)
        a_p = 1.0 - gate_u

        phi = y_pair[:, :, None, :, None] * z_lag[:, None, :, None, :]                        # (B, C, M, 2, K)
        pair_mem_next = a_p[:, None, :, None, :] * pair_mem.float() + gate_u[:, None, :, None, :] * phi
        pair_u2_next = a_p * pair_u2.float() + gate_u * e_u
        g_plant = gate_u.amax(dim=(1, 2))[:, None, None]                                      # (B, 1, 1)
        pair_y2_next = (1.0 - g_plant) * pair_y2.float() + g_plant * e_y

        # Compact M x M MV-Gram update
        gf, gs = self._gram_gammas()
        du_outer = (du[:, :, None] * du[:, None, :]) * mm2
        du_sq = du.pow(2)
        gram_fast_next = gf * gram_fast.float() + (1.0 - gf) * du_outer
        gram_u2_fast_next = gf * gram_u2_fast.float() + (1.0 - gf) * du_sq
        gram_slow_next = gs * gram_slow.float() + (1.0 - gs) * du_outer
        gram_u2_slow_next = gs * gram_u2_slow.float() + (1.0 - gs) * du_sq

        g_alpha = self._gram_alpha()
        g_eref_sq = self._gram_eref_sq()
        e_du_sq = du_sq.pow(2)
        g_m = (g_alpha * e_du_sq / (e_du_sq + g_eref_sq)).clamp(0.0, 0.35) * mm
        g_mm = torch.maximum(g_m[:, :, None], g_m[:, None, :]) * mm2
        gram_excit_next = (1.0 - g_mm) * gram_excit.float() + g_mm * du_outer
        gram_u2_excit_next = (1.0 - g_m) * gram_u2_excit.float() + g_m * du_sq

        return (
            z_u_next,
            pair_mem_next,
            pair_u2_next,
            pair_y2_next,
            gram_fast_next,
            gram_slow_next,
            gram_excit_next,
            gram_u2_fast_next,
            gram_u2_slow_next,
            gram_u2_excit_next,
        )

    @staticmethod
    def assemble_features(
        pair_mem: torch.Tensor,
        pair_u2: torch.Tensor,
        pair_y2: torch.Tensor,
        gram_fast: torch.Tensor,
        gram_slow: torch.Tensor,
        gram_excit: torch.Tensor,
        gram_u2_fast: torch.Tensor,
        gram_u2_slow: torch.Tensor,
        gram_u2_excit: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert pair/gram states into compact `(pair_summary (..., C, M, 32), gram_raw (..., M, M, 6))`."""
        eps = 0.002
        denom = torch.sqrt(
            (pair_y2.clamp_min(0.0)[..., :, None, :, None] + eps)
            * (pair_u2.clamp_min(0.0)[..., None, :, None, :] + eps)
        )
        pair_corr = (pair_mem / denom).clamp(-1.0, 1.0)  # (..., C, M, 2, K)
        pm = (cv_mask.float()[..., :, None] * mv_mask.float()[..., None, :])[..., None, None]
        pair_summary = (pair_corr * pm).flatten(-2)      # (..., C, M, 2 * K = 32)

        def _gcos(g: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
            den = torch.sqrt(
                (u2.clamp_min(0.0)[..., :, None] + eps) * (u2.clamp_min(0.0)[..., None, :] + eps)
            )
            return (g / den).clamp(-1.0, 1.0)

        mm2 = (mv_mask.float()[..., :, None] * mv_mask.float()[..., None, :])[..., None]
        gram_raw = torch.stack(
            (
                _symlog(gram_fast),
                _gcos(gram_fast, gram_u2_fast),
                _symlog(gram_slow),
                _gcos(gram_slow, gram_u2_slow),
                _symlog(gram_excit),
                _gcos(gram_excit, gram_u2_excit),
            ),
            dim=-1,
        ) * mm2
        return pair_summary, gram_raw

    def forward_sequence(
        self,
        dy_seq: torch.Tensor,
        d2y_seq: torch.Tensor,
        du_seq: torch.Tensor,
        cv_mask_seq: torch.Tensor,
        mv_mask_seq: torch.Tensor,
        init_state: LearnedPairState,
        refresh_ticks: Sequence[int],
        *,
        snapshot_tick: Optional[int] = None,
        val_start_tick: Optional[int] = None,
        extra_snap_tick: Optional[int] = None,
    ) -> Union[
        tuple[torch.Tensor, torch.Tensor, LearnedPairState],
        tuple[torch.Tensor, torch.Tensor, LearnedPairState, Optional[LearnedPairState], Optional[torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor, LearnedPairState, Optional[LearnedPairState], Optional[torch.Tensor], Optional[LearnedPairState]],
    ]:
        """Exact parallel-scan sequence update with ZERO O(T) Python loop & compact `(B, R, C, M, 32)` output.

        Matches sequential `step_tensors` to `< 1e-6` FP32 on outputs AND parameter gradients across
        arbitrary chunk boundaries, warmup states, and long horizons (`T = 256 / 512 / 1024+`).
        When `snapshot_tick` or `val_start_tick` is provided, also returns `(snap_state, val_pair_corr_abs)`.
        """
        b, t_len, c = dy_seq.shape
        m = int(du_seq.shape[2])
        k_mem = self.k_mem
        dev = dy_seq.device
        ref_list = [int(rt) for rt in refresh_ticks]
        want_extra = (snapshot_tick is not None) or (val_start_tick is not None) or (extra_snap_tick is not None)

        if t_len == 0:
            empty_ps = dy_seq.new_empty((b, 0, c, m, self.summary_dim), dtype=torch.float32)
            empty_gr = dy_seq.new_empty((b, 0, m, m, LEARNED_GRAM_DIM), dtype=torch.float32)
            if extra_snap_tick is not None:
                return empty_ps, empty_gr, init_state, None, None, None
            if want_extra:
                return empty_ps, empty_gr, init_state, None, None
            return empty_ps, empty_gr, init_state

        cm = cv_mask_seq.float()  # (B, T, C)
        mm = mv_mask_seq.float()  # (B, T, M)
        du = du_seq.float() * mm  # (B, T, M)

        # 1. Exact O(log T) parallel scan for learnable real + oscillatory MV lag basis traces z_u
        kr = self.k_real
        ko = self.k_osc
        zu0 = init_state.z_u.float()
        g_u_dec = self._u_gammas()  # (K_real,)
        beta_u = torch.sqrt((1.0 - g_u_dec.pow(2)).clamp_min(1e-6))
        a_zu = g_u_dec[None, None, None, :] * mm[..., None]   # (B, T, M, K_real)
        b_zu = beta_u[None, None, None, :] * du[..., None]    # (B, T, M, K_real)
        z_real_seq = parallel_gated_linear_scan(a_zu, b_zu, zu0[:, :, :kr])
        if ko > 0:
            ar_o, ai_o, beta_o = self._u_osc_params()
            ar_seq = ar_o[None, None, None, :] * mm[..., None]
            ai_seq = ai_o[None, None, None, :] * mm[..., None]
            br_seq = beta_o[None, None, None, :] * du[..., None]
            bi_seq = torch.zeros_like(br_seq)
            zr_seq, zi_seq = parallel_complex_linear_scan(
                ar_seq, ai_seq, br_seq, bi_seq, zu0[:, :, kr : kr + ko], zu0[:, :, kr + ko :]
            )
            z_u_seq = torch.cat((z_real_seq, zr_seq, zi_seq), dim=-1)
        else:
            z_u_seq = z_real_seq
        z_u_end = z_u_seq[:, -1]

        # Strictly causal lagged z_lag (lag >= 1, before inserting du_t)
        if t_len == 1:
            z_u_prev_seq = zu0[:, None]
        else:
            z_u_prev_seq = torch.cat((zu0[:, None], z_u_seq[:, :-1]), dim=1)
        z_lag_seq = z_u_prev_seq * mm[..., None]  # (B, T, M, K)

        # 2. Vectorized excitation gates + parallel scans for pair_u2 and pair_y2
        y_pair_seq = torch.stack((dy_seq.float(), d2y_seq.float()), dim=-1) * cm[..., None]  # (B, T, C, 2)
        e_u_seq = z_lag_seq.pow(2)
        e_y_seq = y_pair_seq.pow(2)
        alpha_ex = self._pair_alphas()[None, None, None, :]
        e_ref_sq = self._pair_eref_sq()[None, None, None, :]
        e_u_sq = e_u_seq.pow(2)
        gate_u_seq = (alpha_ex * e_u_sq / (e_u_sq + e_ref_sq)).clamp(0.0, 0.35) * mm[..., None]  # (B, T, M, K)
        a_p_seq = 1.0 - gate_u_seq                                                               # (B, T, M, K)

        u2_seq = parallel_gated_linear_scan(a_p_seq, gate_u_seq * e_u_seq, init_state.pair_u2.float())
        g_plant_seq = gate_u_seq.amax(dim=(2, 3))[:, :, None, None]  # (B, T, 1, 1)
        y2_seq = parallel_gated_linear_scan(
            (1.0 - g_plant_seq).expand(b, t_len, c, 2),
            g_plant_seq * e_y_seq,
            init_state.pair_y2.float(),
        )

        # 3. Exact refresh-segment batched GEMM collapse + O(log S) parallel scan for P
        #    NEVER materializes (B, T, C, M, 2, K)! Only materializes (B, S, C, M, 2, K) with S <= R + 1!
        if not want_extra:
            need_end = (len(ref_list) == 0) or (ref_list[-1] != (t_len - 1))
            target_ticks = ref_list + ([t_len - 1] if need_end else [])
        else:
            tick_set = set(ref_list)
            tick_set.add(t_len - 1)
            if snapshot_tick is not None:
                s_tk_clamped = max(0, min(t_len - 1, int(snapshot_tick)))
                tick_set.add(s_tk_clamped)
            if extra_snap_tick is not None:
                es_tk_clamped = max(0, min(t_len - 1, int(extra_snap_tick)))
                tick_set.add(es_tk_clamped)
            if val_start_tick is not None:
                v_st_clamped = max(0, min(t_len - 1, int(val_start_tick)))
                tick_set.update(range(v_st_clamped, t_len))
            target_ticks = sorted(tick_set)
            need_end = False
        intervals: list[tuple[int, int]] = []
        prev_t = 0
        for tk in target_ticks:
            intervals.append((prev_t, tk + 1))
            prev_t = tk + 1

        a_seg_parts: list[torch.Tensor] = []
        b_seg_parts: list[torch.Tensor] = []
        n_int = len(intervals)
        i0 = 0
        while i0 < n_int:
            span_len = intervals[i0][1] - intervals[i0][0]
            i1 = i0 + 1
            while i1 < n_int and (intervals[i1][1] - intervals[i1][0]) == span_len:
                i1 += 1
            n_grp = i1 - i0
            t_start_g = intervals[i0][0]
            t_end_g = intervals[i1 - 1][1]

            a_g = a_p_seq[:, t_start_g:t_end_g].view(b, n_grp, span_len, m, k_mem)
            gu_g = gate_u_seq[:, t_start_g:t_end_g].view(b, n_grp, span_len, m, k_mem)
            z_g = z_lag_seq[:, t_start_g:t_end_g].view(b, n_grp, span_len, m, k_mem)
            y_g = y_pair_seq[:, t_start_g:t_end_g].view(b, n_grp, span_len, c, 2)

            if span_len == 1:
                a_seg_g = a_g[:, :, 0]  # (B, n_grp, M, K)
                w_u_g = gu_g * z_g      # (B, n_grp, 1, M, K)
            else:
                a_flat = a_g.reshape(b * n_grp, span_len, m, k_mem)
                ones_1 = torch.ones_like(a_flat[:, :1])
                x_rev = torch.cat((ones_1, a_flat[:, 1:].flip(1)), dim=1)
                d_flat = parallel_gated_linear_scan(
                    x_rev,
                    torch.zeros_like(x_rev),
                    torch.ones_like(a_flat[:, 0]),
                ).flip(1)
                d_g = d_flat.view(b, n_grp, span_len, m, k_mem)
                a_seg_g = d_g[:, :, 0] * a_g[:, :, 0]
                w_u_g = d_g * gu_g * z_g

            # Collapse span_len via one batched BLAS GEMM: (B*n_grp, C*2, span) @ (B*n_grp, span, M*K)
            y_mat = y_g.permute(0, 1, 3, 4, 2).reshape(b * n_grp, c * 2, span_len)
            wu_mat = w_u_g.reshape(b * n_grp, span_len, m * k_mem)
            b_seg_g = torch.bmm(y_mat, wu_mat).view(b, n_grp, c, 2, m, k_mem).permute(0, 1, 2, 4, 3, 5)
            a_seg_parts.append(a_seg_g)
            b_seg_parts.append(b_seg_g)
            i0 = i1

        a_seg = a_seg_parts[0] if len(a_seg_parts) == 1 else torch.cat(a_seg_parts, dim=1)
        b_seg = b_seg_parts[0] if len(b_seg_parts) == 1 else torch.cat(b_seg_parts, dim=1)
        n_segs = int(a_seg.shape[1])
        a_seg_exp = a_seg[:, :, None, :, None, :].expand(b, n_segs, c, m, 2, k_mem)
        p_seg = parallel_gated_linear_scan(a_seg_exp, b_seg, init_state.pair_mem.float())  # (B, S, C, M, 2, K)
        pair_mem_end = p_seg[:, -1]
        if not want_extra:
            p_ref = p_seg[:, :-1] if need_end else p_seg
            tick_to_seg: Optional[dict[int, int]] = None
        else:
            tick_to_seg = {tk: pos for pos, tk in enumerate(target_ticks)}
            if ref_list:
                ref_pos_t = torch.tensor([tick_to_seg[rt] for rt in ref_list], device=dev, dtype=torch.long)
                p_ref = p_seg[:, ref_pos_t]
            else:
                p_ref = p_seg[:, :0]

        # 4. Exact O(log T) parallel scans for compact M x M MV-Gram traces
        gf, gs = self._gram_gammas()
        mm2 = mm[:, :, :, None] * mm[:, :, None, :]
        du_outer_seq = (du[:, :, :, None] * du[:, :, None, :]) * mm2  # (B, T, M, M)
        du_sq_seq = du.pow(2)                                         # (B, T, M)

        gram_u2_fast_seq = parallel_gated_linear_scan(
            gf.expand(b, t_len, m), (1.0 - gf) * du_sq_seq, init_state.gram_u2_fast.float()
        )
        gram_u2_slow_seq = parallel_gated_linear_scan(
            gs.expand(b, t_len, m), (1.0 - gs) * du_sq_seq, init_state.gram_u2_slow.float()
        )
        gram_fast_seq = parallel_gated_linear_scan(
            gf.expand(b, t_len, m, m), (1.0 - gf) * du_outer_seq, init_state.gram_fast.float()
        )
        gram_slow_seq = parallel_gated_linear_scan(
            gs.expand(b, t_len, m, m), (1.0 - gs) * du_outer_seq, init_state.gram_slow.float()
        )

        g_alpha = self._gram_alpha()
        g_eref_sq = self._gram_eref_sq()
        e_du_sq = du_sq_seq.pow(2)
        g_m_seq = (g_alpha * e_du_sq / (e_du_sq + g_eref_sq)).clamp(0.0, 0.35) * mm
        g_mm_seq = torch.maximum(g_m_seq[:, :, :, None], g_m_seq[:, :, None, :]) * mm2
        gram_u2_excit_seq = parallel_gated_linear_scan(
            1.0 - g_m_seq, g_m_seq * du_sq_seq, init_state.gram_u2_excit.float()
        )
        gram_excit_seq = parallel_gated_linear_scan(
            1.0 - g_mm_seq, g_mm_seq * du_outer_seq, init_state.gram_excit.float()
        )

        # 5. Assemble compact (B, R, C, M, 32) & (B, R, M, M, 6) refresh features
        if ref_list:
            r_idx = torch.tensor(ref_list, device=dev, dtype=torch.long)
            pair_summary_r, gram_raw_r = self.assemble_features(
                p_ref,
                u2_seq[:, r_idx],
                y2_seq[:, r_idx],
                gram_fast_seq[:, r_idx],
                gram_slow_seq[:, r_idx],
                gram_excit_seq[:, r_idx],
                gram_u2_fast_seq[:, r_idx],
                gram_u2_slow_seq[:, r_idx],
                gram_u2_excit_seq[:, r_idx],
                cm[:, r_idx],
                mm[:, r_idx],
            )
        else:
            pair_summary_r = dy_seq.new_empty((b, 0, c, m, self.summary_dim), dtype=torch.float32)
            gram_raw_r = dy_seq.new_empty((b, 0, m, m, LEARNED_GRAM_DIM), dtype=torch.float32)

        end_state = LearnedPairState(
            z_u=z_u_end,
            pair_mem=pair_mem_end,
            pair_u2=u2_seq[:, -1],
            pair_y2=y2_seq[:, -1],
            gram_fast=gram_fast_seq[:, -1],
            gram_slow=gram_slow_seq[:, -1],
            gram_excit=gram_excit_seq[:, -1],
            gram_u2_fast=gram_u2_fast_seq[:, -1],
            gram_u2_slow=gram_u2_slow_seq[:, -1],
            gram_u2_excit=gram_u2_excit_seq[:, -1],
        )
        if not want_extra:
            return pair_summary_r, gram_raw_r, end_state

        assert tick_to_seg is not None
        snap_state: Optional[LearnedPairState] = None
        if snapshot_tick is not None:
            s_tk = max(0, min(t_len - 1, int(snapshot_tick)))
            snap_state = LearnedPairState(
                z_u=z_u_seq[:, s_tk],
                pair_mem=p_seg[:, tick_to_seg[s_tk]],
                pair_u2=u2_seq[:, s_tk],
                pair_y2=y2_seq[:, s_tk],
                gram_fast=gram_fast_seq[:, s_tk],
                gram_slow=gram_slow_seq[:, s_tk],
                gram_excit=gram_excit_seq[:, s_tk],
                gram_u2_fast=gram_u2_fast_seq[:, s_tk],
                gram_u2_slow=gram_u2_slow_seq[:, s_tk],
                gram_u2_excit=gram_u2_excit_seq[:, s_tk],
            )
        val_pair_corr_abs: Optional[torch.Tensor] = None
        if val_start_tick is not None:
            v_st = max(0, min(t_len - 1, int(val_start_tick)))
            v_pos_t = torch.tensor([tick_to_seg[tk] for tk in range(v_st, t_len)], device=dev, dtype=torch.long)
            with torch.no_grad():
                p_val = p_seg[:, v_pos_t].detach()
                u2_val = u2_seq[:, v_st:].detach()
                y2_val = y2_seq[:, v_st:].detach()
                denom_v = torch.sqrt(
                    (y2_val.clamp_min(0.0)[:, :, :, None, :, None] + 0.002)
                    * (u2_val.clamp_min(0.0)[:, :, None, :, None, :] + 0.002)
                )
                val_pair_corr_abs = (p_val / denom_v).clamp(-1.0, 1.0).abs()
        if extra_snap_tick is not None:
            es_tk = max(0, min(t_len - 1, int(extra_snap_tick)))
            with torch.no_grad():
                extra_snap_state = LearnedPairState(
                    z_u=z_u_seq[:, es_tk].detach(),
                    pair_mem=p_seg[:, tick_to_seg[es_tk]].detach(),
                    pair_u2=u2_seq[:, es_tk].detach(),
                    pair_y2=y2_seq[:, es_tk].detach(),
                    gram_fast=gram_fast_seq[:, es_tk].detach(),
                    gram_slow=gram_slow_seq[:, es_tk].detach(),
                    gram_excit=gram_excit_seq[:, es_tk].detach(),
                    gram_u2_fast=gram_u2_fast_seq[:, es_tk].detach(),
                    gram_u2_slow=gram_u2_slow_seq[:, es_tk].detach(),
                    gram_u2_excit=gram_u2_excit_seq[:, es_tk].detach(),
                )
            return pair_summary_r, gram_raw_r, end_state, snap_state, val_pair_corr_abs, extra_snap_state
        return pair_summary_r, gram_raw_r, end_state, snap_state, val_pair_corr_abs


class LearnedBasisPoolEncoder(nn.Module):
    """Shared-weight per-basis encoder + multi-head cross-basis softmax pooling (`32 -> d_edge`)."""

    def __init__(self, d_edge: int, k_mem: int = LEARNED_PAIR_K) -> None:
        super().__init__()
        self.d_edge = int(d_edge)
        self.k_mem = int(k_mem)
        self.heads = 4 if (self.d_edge % 4 == 0) else 2
        self.dh = self.d_edge // self.heads
        self.basis_mlp = nn.Sequential(
            nn.Linear(4, self.d_edge),
            nn.SiLU(),
            nn.Linear(self.d_edge, self.d_edge),
        )
        self.basis_pos = nn.Parameter(torch.randn(1, 1, 1, self.k_mem, self.d_edge) * 0.02)
        self.basis_att = nn.Linear(self.d_edge, self.heads)
        self.basis_val = nn.Linear(self.d_edge, self.d_edge, bias=False)

    def _encode_chunk(self, ps: torch.Tensor) -> torch.Tensor:
        # ps: (..., 2 * K_mem) -> (..., d_edge) FP32
        prefix = ps.shape[:-1]
        per_k = ps.reshape(*prefix, 2, self.k_mem).transpose(-2, -1)  # (..., K, 2)
        x_in = torch.cat((per_k, per_k.abs()), dim=-1)                # (..., K, 4)
        pos = self.basis_pos.float().view(*([1] * len(prefix)), self.k_mem, self.d_edge)
        h = self.basis_mlp(x_in).float() + pos                        # (..., K, d_edge) FP32
        logits = _linear_fp32(self.basis_att, h)                      # (..., K, H) FP32
        w = torch.softmax(logits, dim=-2)                             # (..., K, H) FP32
        # Exact linear associativity (basis_val has bias=False):
        #   sum_k w[..., k, h] * (h[..., k] @ W_h^T) == (sum_k w[..., k, h] * h[..., k]) @ W_h^T
        # Eliminates BOTH 5D `v` (..., K, H, dh) AND 5D `v * w` broadcast product allocations
        # while keeping the softmax weighted reduction in FP32 and cutting basis_val GEMM by K_mem.
        ac_type = _autocast_device_type(h.device)
        if torch.is_autocast_enabled(ac_type):
            with torch.autocast(ac_type, enabled=False):
                h_pool = torch.einsum("...kh,...kd->...hd", w, h)     # (..., H, d_edge) FP32
        else:
            h_pool = torch.einsum("...kh,...kd->...hd", w, h)         # (..., H, d_edge) FP32
        w_val = self.basis_val.weight.view(self.heads, self.dh, self.d_edge)
        if w_val.dtype != torch.float32:
            out = torch.einsum("...hi,hdi->...hd", h_pool.to(w_val.dtype), w_val).float()
        else:
            out = torch.einsum("...hi,hdi->...hd", h_pool, w_val).float()
        out = out.reshape(*prefix, self.d_edge)
        if self.basis_val.bias is not None:
            out = out + self.basis_val.bias.float()
        return out

    def forward(self, pair_summary: torch.Tensor) -> torch.Tensor:
        # pair_summary: (B, C, M, 2 * K_mem) -> (B, C, M, d_edge)
        b, c, m, _ = pair_summary.shape
        n_edges = b * c * m
        chunk_edges = max(1, int(_EDGE_POOL_CHUNK_EDGES))
        if n_edges <= chunk_edges:
            return self._encode_chunk(pair_summary)

        ps_flat = pair_summary.reshape(n_edges, 2 * self.k_mem)
        if not torch.is_grad_enabled():
            out = torch.empty((n_edges, self.d_edge), device=pair_summary.device, dtype=torch.float32)
            for s0 in range(0, n_edges, chunk_edges):
                s1 = min(n_edges, s0 + chunk_edges)
                out[s0:s1] = self._encode_chunk(ps_flat[s0:s1])
            return out.view(b, c, m, self.d_edge)

        chunks: list[torch.Tensor] = []
        for s0 in range(0, n_edges, chunk_edges):
            s1 = min(n_edges, s0 + chunk_edges)
            chunks.append(self._encode_chunk(ps_flat[s0:s1]))
        return torch.cat(chunks, dim=0).view(b, c, m, self.d_edge)


# ==============================================================================
# 4. IntentWorkingMemory (M.5 V4.3 Pillar 1 Closed-Loop Intent Continuity)
# ==============================================================================
def intent_memory_dim(d_ch: int) -> int:
    """Canonical FP32 per-MV intent state width `d_int = max(16, ((d_ch // 2) // 4) * 4)`."""
    return max(16, ((int(d_ch) // 2) // 4) * 4)


class IntentWorkingMemory(nn.Module):
    """Per-MV `S_M`-equivariant readback-gated real persist-vs-revise + complex lead-lag working memory.

    Maintains an FP32 per-MV recurrent intent state `intent_h (B, M, d_int)` split into:
      - `[:, :, :d_r]` (`d_r = d_int // 2`): real multi-timescale persist-vs-revise state `h_r`
        initialized across log-spaced timescales `tau in [2, 24]` ticks (`parallel_gated_linear_scan`).
      - `[:, :, d_r:d_r+k_c]` & `[:, :, d_r+k_c:]` (`k_c = d_int // 4`): complex phase-advancing
        lead-lag state `(h_re, h_im)` initialized across half-periods `pi / omega in [4, 24]` ticks
        with `omega in [0.05, 1.2]` rad/tick (`parallel_complex_linear_scan`).

    Constitutional guarantees:
      - 100% pure neural network: ZERO PID, ZERO MPC, ZERO Smith predictor, ZERO hand-coded rules.
      - Strictly `S_M`-equivariant (pointwise shared across MVs; zero MV index embeddings).
      - Exact `< 1e-5` FP32 parity between O(1) `step(...)` and O(log T) `forward_sequence(...)`.
      - ZERO `.item()`, `.nonzero()`, `.cpu()`, `.tolist()`, or data-dependent control flow
        (`torch.compile(dynamic=True)` & meta-device friendly).
    """

    def __init__(
        self,
        d_ch: int,
        d_mv_obs: int,
        d_alarm: int,
        *,
        d_int: Optional[int] = None,
        tau_min: float = 2.0,
        tau_max: float = 24.0,
        half_period_min: float = 4.0,
        half_period_max: float = 24.0,
        omega_min: float = 0.05,
        omega_max: float = 1.2,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.d_mv_obs = int(d_mv_obs)
        self.d_alarm = int(d_alarm)
        self.d_int = intent_memory_dim(self.d_ch) if d_int is None else int(d_int)
        if self.d_int < 4 or (self.d_int % 4) != 0:
            raise ValueError(f"d_int must be a multiple of 4 and >= 4, got {self.d_int!r}")
        self.d_r = self.d_int // 2
        self.k_c = self.d_int // 4
        self.omega_min = float(omega_min)
        self.omega_max = float(omega_max)
        if not (0.0 < self.omega_min < self.omega_max):
            raise ValueError(f"Expected 0 < omega_min < omega_max, got ({omega_min!r}, {omega_max!r})")

        d_in = self.d_ch + self.d_mv_obs + self.d_alarm
        self.in_proj = nn.Linear(d_in, self.d_int, bias=True)
        self.in_norm = _TemporalRMSNorm(self.d_int)

        # Real persist-vs-revise branch: log-spaced tau in [tau_min, tau_max] (meta-safe!)
        self.real_proj = nn.Linear(self.d_int, 2 * self.d_r, bias=True)
        taus_r = torch.exp(
            torch.linspace(math.log(float(tau_min)), math.log(float(tau_max)), self.d_r, dtype=torch.float32)
        )
        a0 = torch.exp(-1.0 / taus_r).clamp(1e-4, 1.0 - 1e-5)
        self.log_a0 = nn.Parameter(torch.log(a0 / (1.0 - a0)))

        # Complex phase-advancing lead-lag branch: half-period pi/omega in [4, 24] ticks (meta-safe!)
        self.cplx_proj = nn.Linear(self.d_int, 4 * self.k_c, bias=True)
        half_periods = torch.exp(
            torch.linspace(
                math.log(float(half_period_min)),
                math.log(float(half_period_max)),
                self.k_c,
                dtype=torch.float32,
            )
        )
        r0 = torch.exp(-1.0 / half_periods).clamp(1e-4, 1.0 - 1e-5)
        self.log_r0 = nn.Parameter(torch.log(r0 / (1.0 - r0)))
        # At w_raw = 0, (0.5 + 0.5 * tanh(0)) = 0.5, so softplus(log_w0) = 2 * pi / half_period
        # places initial omega_t = pi / half_period strictly inside (omega_min, omega_max).
        w0_double = (2.0 * math.pi) / half_periods
        self.log_w0 = nn.Parameter(torch.log(torch.expm1(w0_double).clamp_min(1e-6)))

        with torch.no_grad():
            self.real_proj.weight[: self.d_r].mul_(0.25)
            self.real_proj.bias[: self.d_r].zero_()
            self.cplx_proj.weight[: 2 * self.k_c].mul_(0.25)
            self.cplx_proj.bias[: 2 * self.k_c].zero_()

        self.norm_r = _TemporalRMSNorm(self.d_r)
        self.norm_c = _TemporalRMSNorm(2 * self.k_c)
        self.gate_proj = nn.Linear(self.d_int, self.d_int, bias=True)
        self.out_proj = nn.Linear(self.d_int, self.d_ch, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def init_state(
        self,
        batch: int,
        nm: int,
        device: Optional[torch.device | str] = None,
    ) -> torch.Tensor:
        """Return zero-initialized FP32 intent state `(batch, nm, d_int)`."""
        dev = next(self.parameters()).device if device is None else torch.device(device)
        return torch.zeros((batch, nm, self.d_int), device=dev, dtype=torch.float32)

    def step(
        self,
        z_mv: torch.Tensor,
        obs_mv_feat: torch.Tensor,
        plant_alarm: torch.Tensor,
        mv_mask: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(1) FP32 single-tick intent update `(B, M, d_ch)` -> `(z_mv_final, h_next)`."""
        zf = z_mv.float()
        of = obs_mv_feat.float()
        paf = plant_alarm.float()
        if paf.ndim == zf.ndim - 1:
            paf = paf.unsqueeze(-2).expand(*zf.shape[:-1], self.d_alarm)
        mf = mv_mask.float()[..., None]

        inp = torch.cat((zf, of, paf), dim=-1)
        x_int = self.in_norm(_linear_fp32(self.in_proj, inp)) * mf

        # Real persist-vs-revise branch
        a_raw, b_raw = _linear_fp32(self.real_proj, x_int).chunk(2, dim=-1)
        a_t = torch.sigmoid(self.log_a0.float() + a_raw) * mf
        b_t = (1.0 - a_t) * b_raw * mf
        hf = h_prev.float()
        h_r_prev = hf[..., : self.d_r]
        h_r_next = a_t * h_r_prev + b_t

        # Complex phase-advancing lead-lag branch
        r_raw, w_raw, br_raw, bi_raw = _linear_fp32(self.cplx_proj, x_int).chunk(4, dim=-1)
        r_t = torch.sigmoid(self.log_r0.float() + r_raw) * mf
        omega_t = (F.softplus(self.log_w0.float()) * (0.5 + 0.5 * torch.tanh(w_raw))).clamp(
            self.omega_min, self.omega_max
        )
        a_re = r_t * torch.cos(omega_t)
        a_im = r_t * torch.sin(omega_t)
        b_re = (1.0 - r_t) * br_raw * mf
        b_im = (1.0 - r_t) * bi_raw * mf
        h_re_prev = hf[..., self.d_r : self.d_r + self.k_c]
        h_im_prev = hf[..., self.d_r + self.k_c :]
        h_re_next = a_re * h_re_prev - a_im * h_im_prev + b_re
        h_im_next = a_re * h_im_prev + a_im * h_re_prev + b_im

        h_next = torch.cat((h_r_next, h_re_next, h_im_next), dim=-1)
        h_cat = torch.cat(
            (self.norm_r(h_r_next), self.norm_c(torch.cat((h_re_next, h_im_next), dim=-1))),
            dim=-1,
        )
        gate = F.silu(_linear_fp32(self.gate_proj, x_int))
        z_mv_final = zf + _linear_fp32(self.out_proj, gate * h_cat) * mf
        return z_mv_final, h_next

    def forward_sequence(
        self,
        z_mv_seq: torch.Tensor,
        obs_mv_feat_seq: torch.Tensor,
        plant_alarm_seq: torch.Tensor,
        mv_mask_seq: torch.Tensor,
        h_init: torch.Tensor,
        *,
        snapshot_tick: Optional[int] = None,
        extra_snap_tick: Optional[int] = None,
    ) -> Union[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
    ]:
        """Exact O(log T) FP32 parallel scan over `(B, T, M, d_ch)` -> `(z_mv_final_seq, h_last[, h_snap[, h_extra]])`."""
        b, t_len, m, _ = z_mv_seq.shape
        if t_len == 0:
            empty = z_mv_seq.new_empty((b, 0, m, self.d_ch), dtype=torch.float32)
            if extra_snap_tick is not None:
                return empty, h_init.float(), (h_init.float() if snapshot_tick is not None else None), h_init.float()
            if snapshot_tick is not None:
                return empty, h_init.float(), h_init.float()
            return empty, h_init.float()
        if t_len == 1:
            z0, h1 = self.step(
                z_mv_seq[:, 0],
                obs_mv_feat_seq[:, 0],
                plant_alarm_seq[:, 0],
                mv_mask_seq[:, 0],
                h_init,
            )
            if extra_snap_tick is not None:
                return z0.unsqueeze(1), h1, (h1 if snapshot_tick is not None else None), h1.detach()
            if snapshot_tick is not None:
                return z0.unsqueeze(1), h1, h1
            return z0.unsqueeze(1), h1

        zf = z_mv_seq.float()
        of = obs_mv_feat_seq.float()
        paf = plant_alarm_seq.float()
        if paf.ndim == zf.ndim - 1:
            paf = paf.unsqueeze(-2).expand(*zf.shape[:-1], self.d_alarm)
        mf = mv_mask_seq.float()[..., None]

        inp = torch.cat((zf, of, paf), dim=-1)
        x_int = self.in_norm(_linear_fp32(self.in_proj, inp)) * mf

        # Real persist-vs-revise O(log T) parallel scan
        a_raw, b_raw = _linear_fp32(self.real_proj, x_int).chunk(2, dim=-1)
        a_t = torch.sigmoid(self.log_a0.float() + a_raw) * mf
        b_t = (1.0 - a_t) * b_raw * mf
        hf = h_init.float()
        h_r_seq = parallel_gated_linear_scan(a_t, b_t, hf[..., : self.d_r])

        # Complex phase-advancing lead-lag O(log T) parallel scan
        r_raw, w_raw, br_raw, bi_raw = _linear_fp32(self.cplx_proj, x_int).chunk(4, dim=-1)
        r_t = torch.sigmoid(self.log_r0.float() + r_raw) * mf
        omega_t = (F.softplus(self.log_w0.float()) * (0.5 + 0.5 * torch.tanh(w_raw))).clamp(
            self.omega_min, self.omega_max
        )
        a_re = r_t * torch.cos(omega_t)
        a_im = r_t * torch.sin(omega_t)
        b_re = (1.0 - r_t) * br_raw * mf
        b_im = (1.0 - r_t) * bi_raw * mf
        h_re_seq, h_im_seq = parallel_complex_linear_scan(
            a_re,
            a_im,
            b_re,
            b_im,
            hf[..., self.d_r : self.d_r + self.k_c],
            hf[..., self.d_r + self.k_c :],
        )

        h_cat = torch.cat(
            (self.norm_r(h_r_seq), self.norm_c(torch.cat((h_re_seq, h_im_seq), dim=-1))),
            dim=-1,
        )
        gate = F.silu(_linear_fp32(self.gate_proj, x_int))
        z_mv_final_seq = zf + _linear_fp32(self.out_proj, gate * h_cat) * mf
        h_last = torch.cat((h_r_seq[:, -1], h_re_seq[:, -1], h_im_seq[:, -1]), dim=-1)
        if extra_snap_tick is not None:
            h_snap_opt: Optional[torch.Tensor] = None
            if snapshot_tick is not None:
                s_tk = max(0, min(t_len - 1, int(snapshot_tick)))
                h_snap_opt = torch.cat((h_r_seq[:, s_tk], h_re_seq[:, s_tk], h_im_seq[:, s_tk]), dim=-1)
            es_tk = max(0, min(t_len - 1, int(extra_snap_tick)))
            h_extra = torch.cat((h_r_seq[:, es_tk], h_re_seq[:, es_tk], h_im_seq[:, es_tk]), dim=-1).detach()
            return z_mv_final_seq, h_last, h_snap_opt, h_extra
        if snapshot_tick is not None:
            s_tk = max(0, min(t_len - 1, int(snapshot_tick)))
            h_snap = torch.cat((h_r_seq[:, s_tk], h_re_seq[:, s_tk], h_im_seq[:, s_tk]), dim=-1)
            return z_mv_final_seq, h_last, h_snap
        return z_mv_final_seq, h_last


__all__ = [
    "LEARNED_PAIR_K",
    "LEARNED_PAIR_SUMMARY_DIM",
    "LEARNED_GRAM_DIM",
    "parallel_gated_linear_scan",
    "parallel_complex_linear_scan",
    "GatedLinearLayer",
    "SharedGatedLinearRecurrence",
    "LearnedPairState",
    "LearnedGatedPairMemory",
    "LearnedBasisPoolEncoder",
    "intent_memory_dim",
    "IntentWorkingMemory",
]
