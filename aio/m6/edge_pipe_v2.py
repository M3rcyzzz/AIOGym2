"""AIO M.6.4 / M.7 `BiCausalNormEdgePipe`: Energy-Preserving, Haar-Dipole, Bidirectional,
Excitation-Gated Running Cosine-Normalized Edge Memory & In-Flight Pipeline.

Pure-neural first-principles upgrade over `GaplessEdgePipeM6` addressing four structural
long-deadtime & closed-loop identification bottlenecks:
  1. Energy-preserving `1/sqrt(w)` multi-scale gapless forward lag banks (`u -> y`, lags `1..128`)
     with exact confidence-shrunk streaming cosine normalization
     `(W / (W + w_prior)) * N / sqrt(S_q * S_k + eps^2)`, eliminating both `6x-14x` `1/width`
     attenuation at `tau_d = 24, 36, 48, 64` and finite-sample tail-bin variance spikes.
  2. Orthogonal 2-phase Haar dipoles on all wide bins (`width >= 4`) forming an exact orthonormal
     lag basis (`B^T B = I`), capturing RHP inverse-response sign flips inside wide bins without
     `79.5%-96.2%` bin-mean self-cancellation.
  3. Short-lag reverse causal ring (`y -> u`, lags `0..4`) with identical running cosine
     normalization, exposing closed-loop incumbent PID feedback so downstream layers cleanly
     separate plant causal gain (`u -> y` at `tau_d`) from feedback inversion (`y -> u` at `0..2`).
  4. Excitation-gated slow-memory retention (`lambda_eff = 1 - (1 - gamma_slow) * g_exc`) with
     lag-aligned excitation propagation and `confirm_mask` gating, retaining `>99%` of prior
     identification belief across `450+` quiet ticks instead of `0.985^450 = 0.14%`.

Constitutional & engineering guarantees:
  - 100% pure dense PyTorch ops; ZERO formulas, ZERO privileged inputs, ZERO `.item()` syncs.
  - Exact `forward_seq == step` bit-parity (`< 1e-5` in FP32) including chunked continuation,
    ring wraparound, and per-row resets.
  - Exact per-channel `Z_2^C x Z_2^Ms` mirror/sign equivariance (`e_cm = [e_odd, e_even]`,
    `delta_h_cv` odd in CV and even in MV) and `S_C x S_Ms` permutation equivariance.
  - Compatible with FP32 & BF16 and arbitrary `(C, Ms)` shapes (`compact_ms` `Ms=M` and `Ms=2*M`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
import math
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from aio.dense_apc import RMSNorm, symlog
from aio.m2_net import DEFAULT_LAG_BINS_M2, resolve_lag_bins

if TYPE_CHECKING:
    from aio.m6.model import M6Config

_SOFTMAX_SINK_INIT_NULL: float = -2.5
_SOFTMAX_SINK_INIT_PRIOR: float = 1.5
_SOFTMAX_SINK_PRIOR_MIN: float = -2.0
_SOFTMAX_SINK_PRIOR_MAX: float = 2.5
VALID_EDGE_PRIOR_MODES: tuple[str, ...] = ("soft_or", "additive")
DEFAULT_REV_LAGS: tuple[int, ...] = (0, 1, 2, 3, 4)
# Quiet-safe Lyapunov norm floors for zero-centered innovation and strictly-odd streams.
# Bounds small-signal gain at steady state (1/0.05 = 20x vs 1/1e-3 = 1,000x; cos_eps 1e-2 vs 1e-5)
# while preserving active-signal (||x|| ~ 1) RMSNorm within 0.13% and exact Z_2 odd/even equivariance.
DEFAULT_INNOV_NORM_FLOOR: float = 0.05
DEFAULT_ODD_NORM_FLOOR: float = 0.05
DEFAULT_COS_EPS: float = 1e-2


def apply_edge_prior_logit(
    z_raw: torch.Tensor,
    sel_prior: torch.Tensor,
    hp_f: torch.Tensor,
    edge_gate_mode: str,
    edge_prior_mode: str = "soft_or",
) -> torch.Tensor:
    """Apply prior bias to raw selective edge logits.

    Under `softmax_sink` with `edge_prior_mode == "soft_or"`, uses a saturating soft-OR prior floor
    `z = z_raw + hp * softplus(z_floor - z_raw)` with `z_floor = clamp(sel_prior, -2.0, 2.5)`:
      - Before identification (`z_raw ~ -3.5`), priored edges lift cleanly to `z ~ z_floor` (`+1.5`).
      - After identification (`z_raw >= +2.0`), `softplus(z_floor - z_raw) -> 0`, eliminating the
        unbounded `exp(+5.5) = 252x` prior-edge softmax monopoly on partial-prior MIMO plants.
    Legacy `sigmoid_sq` and legacy `edge_prior_mode == "additive"` checkpoints retain exact
    additive `z_raw + sel_prior * hp` for bit-exact historical reproduction.
    """
    if edge_gate_mode == "softmax_sink" and edge_prior_mode == "soft_or":
        z_floor = sel_prior.float().clamp(_SOFTMAX_SINK_PRIOR_MIN, _SOFTMAX_SINK_PRIOR_MAX)
        return z_raw + hp_f * F.softplus(z_floor - z_raw)
    return z_raw + sel_prior.float() * hp_f


def set_policy_edge_prior_mode(policy: nn.Module, edge_prior_mode: str) -> None:
    """Update `edge_prior_mode` across `policy.cfg`, edge pipes, and graph blocks in-place."""
    mode = str(edge_prior_mode).strip()
    if mode not in VALID_EDGE_PRIOR_MODES:
        raise ValueError(f"Unsupported edge_prior_mode={edge_prior_mode!r}; expected one of {VALID_EDGE_PRIOR_MODES}")
    cfg = getattr(policy, "cfg", None)
    if cfg is not None and hasattr(cfg, "edge_prior_mode"):
        policy.cfg = dc_replace(cfg, edge_prior_mode=mode)
    ep = getattr(policy, "edge_pipe", None)
    if ep is not None and hasattr(ep, "edge_prior_mode"):
        ep.edge_prior_mode = mode
    ep_bridge = getattr(policy, "edge_pipe_bridge", None)
    if ep_bridge is not None and hasattr(ep_bridge, "core") and hasattr(ep_bridge.core, "edge_prior_mode"):
        ep_bridge.core.edge_prior_mode = mode
    for blk in getattr(policy, "blocks", ()):
        if hasattr(blk, "edge_prior_mode"):
            blk.edge_prior_mode = mode


def migrate_legacy_softor_sel_priors(
    policy: nn.Module,
    *,
    src_prior_mode: Optional[str] = None,
    init_floor: float = _SOFTMAX_SINK_INIT_PRIOR,
) -> int:
    """Migrate legacy unbounded `sel_prior` params into the interior Soft-OR floor (`1.5`) on `--init-from`.

    Runs ONLY when `policy` uses `softmax_sink` + `soft_or` AND the loaded checkpoint either used
    legacy `additive` priors or contains any `sel_prior > 2.5` (where `clamp(-2.0, 2.5)` would
    otherwise pin `sel_prior` at the upper clamp boundary with zero gradient). Never called on
    normal `--resume` of a `soft_or` checkpoint so learned interior `sel_prior` values are preserved.
    """
    cfg = getattr(policy, "cfg", None)
    if cfg is None or not bool(getattr(cfg, "selective_graph", False)):
        return 0
    if str(getattr(cfg, "edge_gate_mode", "")) != "softmax_sink":
        return 0
    if str(getattr(cfg, "edge_prior_mode", "soft_or")) != "soft_or":
        return 0

    sel_params: list[nn.Parameter] = []
    ep = getattr(policy, "edge_pipe", None)
    if ep is not None and getattr(ep, "pipe_sel_prior", None) is not None:
        sel_params.append(ep.pipe_sel_prior)
    ep_bridge = getattr(policy, "edge_pipe_bridge", None)
    if ep_bridge is not None and hasattr(ep_bridge, "core") and getattr(ep_bridge.core, "pipe_sel_prior", None) is not None:
        sel_params.append(ep_bridge.core.pipe_sel_prior)
    for blk in getattr(policy, "blocks", ()):
        if getattr(blk, "sel_prior_c2m", None) is not None:
            sel_params.append(blk.sel_prior_c2m)
        if getattr(blk, "sel_prior_m2c", None) is not None:
            sel_params.append(blk.sel_prior_m2c)

    if not sel_params:
        return 0

    is_legacy = (src_prior_mode == "additive") or any(
        bool(p.detach().float().max() > _SOFTMAX_SINK_PRIOR_MAX) for p in sel_params
    )
    if not is_legacy:
        return 0

    with torch.no_grad():
        for p in sel_params:
            p.fill_(float(init_floor))
    return len(sel_params)


def _smooth_abs(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Strictly even, C-infinity smooth approximation to `|x|` with exact `0` at `x = 0`."""
    xf = x.float()
    return (torch.sqrt(xf.square() + (eps * eps)) - eps).to(x.dtype)


def _odd_silu(x: torch.Tensor) -> torch.Tensor:
    """Strictly odd, C-infinity smooth, non-saturating activation `x * sigmoid(smooth_abs(x))`."""
    return (x.float() * torch.sigmoid(_smooth_abs(x.float()))).to(x.dtype)


def build_haar_lag_basis(
    lag_bins: tuple[tuple[int, int], ...],
    max_lag: int,
    *,
    haar_min_width: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Build exact orthonormal `(max_lag, n_fwd_taps)` box (`1/sqrt(w)`) + 2-phase Haar basis.

    Returns:
        basis: `(max_lag, n_fwd_taps)` float32 orthonormal matrix (`basis.T @ basis == I`).
        exc_basis: `(max_lag, n_fwd_taps)` float32 non-negative box-mean weights (`colsum == 1`)
            aligning each box tap and its paired Haar dipole with the lagged MV excitation in its bin.
        haar_bin_indices: tuple of bin indices (`width >= haar_min_width`) carrying a Haar dipole.
    """
    n_bins = len(lag_bins)
    haar_indices = tuple(i for i, (lo, hi) in enumerate(lag_bins) if (hi - lo + 1) >= int(haar_min_width))
    n_taps = n_bins + len(haar_indices)
    basis = torch.zeros(max_lag, n_taps, dtype=torch.float32)
    exc_basis = torch.zeros(max_lag, n_taps, dtype=torch.float32)

    for bi, (lo, hi) in enumerate(lag_bins):
        w = float(hi - lo + 1)
        basis[lo - 1 : hi, bi] = 1.0 / math.sqrt(w)
        exc_basis[lo - 1 : hi, bi] = 1.0 / w

    for hi_col, bi in enumerate(haar_indices):
        lo, hi = lag_bins[bi]
        w = hi - lo + 1
        w1 = w // 2
        w2 = w - w1
        col = n_bins + hi_col
        basis[lo - 1 : lo - 1 + w1, col] = math.sqrt(float(w2) / float(w * w1))
        basis[lo - 1 + w1 : hi, col] = -math.sqrt(float(w1) / float(w * w2))
        exc_basis[lo - 1 : hi, col] = 1.0 / float(w)

    return basis, exc_basis, haar_indices


def _causal_gated_scan_core(
    decay: torch.Tensor,
    inp: torch.Tensor,
    state0: torch.Tensor,
    *,
    strict_pos_decay: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) parallel associative scan for `z[t] = decay[t] * z[t-1] + inp[t]` (FP32).

    Preserves broadcast dimensions on `decay` (e.g. `(B, T, 1, Ms, n_taps, 1)` against `inp`
    `(B, T, C, Ms, n_taps, K)`) without materializing expanded decay tensors. When
    `strict_pos_decay=True` (guaranteed `decay >= 0.45` in `BiCausalNormEdgePipe`) and `decay`
    broadcasts across `C > 1` with `T <= 64`, uses an exact FP64-constructed lower-triangular
    transition matrix + single `torch.bmm` (`2.5x` faster, `-35%` VRAM, `< 2e-6` FP32 parity).
    """
    T = int(inp.shape[1])
    a = decay.float()
    b = inp.float()
    s0 = state0.float()
    if T == 1:
        z0 = a[:, 0] * s0 + b[:, 0]
        return z0[:, None], z0
    if (
        strict_pos_decay
        and T <= 64
        and b.ndim == 6
        and a.ndim == 6
        and int(a.shape[2]) == 1
        and int(a.shape[5]) == 1
        and int(b.shape[2]) > 1
    ):
        B_s, _, C_s, Ms_s, nt_s, K_s = b.shape
        G = B_s * Ms_s * nt_s
        dev = b.device
        a64 = a.squeeze(5).squeeze(2).permute(0, 2, 3, 1).reshape(G, T).double()
        log_p = torch.cumsum(torch.log(a64.clamp_min(1e-12)), dim=1)
        causal = torch.tril(torch.ones((T, T), device=dev, dtype=torch.bool))
        diff = log_p[:, :, None] - log_p[:, None, :]
        M_mat = torch.where(
            causal, torch.exp(torch.where(causal, diff, torch.zeros_like(diff))), torch.zeros_like(diff)
        ).float()
        pow_s0 = torch.exp(log_p).float()
        b_g = b.permute(0, 3, 4, 2, 5, 1).reshape(G, C_s * K_s, T)
        s0_g = s0.permute(0, 2, 3, 1, 4).reshape(G, C_s * K_s)
        out_g = torch.bmm(b_g, M_mat.transpose(1, 2)) + s0_g.unsqueeze(-1) * pow_s0.unsqueeze(1)
        out = out_g.reshape(B_s, Ms_s, nt_s, C_s, K_s, T).permute(0, 5, 3, 1, 2, 4)
        return out, out[:, -1]
    b0 = a[:, 0] * s0 + b[:, 0]
    b = torch.cat((b0[:, None], b[:, 1:]), dim=1)
    stride = 1
    while stride < T:
        b_new = a[:, stride:] * b[:, :-stride] + b[:, stride:]
        a_new = a[:, stride:] * a[:, :-stride]
        b = torch.cat((b[:, :stride], b_new), dim=1)
        a = torch.cat((a[:, :stride], a_new), dim=1)
        stride <<= 1
    return b, b[:, -1]


def _causal_gated_scan(
    decay: torch.Tensor,
    inp: torch.Tensor,
    state0: torch.Tensor,
    *,
    grad_ckpt: bool = False,
    block_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) parallel associative scan with optional time-blocked activation checkpointing."""
    if not (grad_ckpt and torch.is_grad_enabled()):
        return _causal_gated_scan_core(decay, inp, state0)
    T = int(inp.shape[1])
    blk = max(1, int(block_size))
    if T <= blk:
        return torch.utils.checkpoint.checkpoint(
            _causal_gated_scan_core, decay, inp, state0, use_reentrant=False
        )
    chunks: list[torch.Tensor] = []
    carry = state0.float()
    for s0 in range(0, T, blk):
        s1 = min(s0 + blk, T)
        seq_c, carry = torch.utils.checkpoint.checkpoint(
            _causal_gated_scan_core,
            decay[:, s0:s1],
            inp[:, s0:s1],
            carry,
            use_reentrant=False,
        )
        chunks.append(seq_c)
    return torch.cat(chunks, dim=1), carry


def _const_ema_seq_core(
    inp: torch.Tensor,
    state0: torch.Tensor,
    gamma: torch.Tensor,
    ema_block: Optional[int] = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked parallel EMA for `z[t] = gamma * z[t-1] + (1 - gamma) * inp[t]` (FP32).

    Args:
        inp: `(B, T, *spatial, n_taps, K)` or `(B, T, *spatial, n_taps)` float32 tensor.
        state0: matching initial state without the `T` dim.
        gamma: `(n_taps,)` decay vector in `(0, 1)`.
        ema_block: chunk length, or `None` for single-shot dynamic-`T` BMM (zero `ema_block` guard in `torch.compile`).
    """
    has_k = inp.ndim == state0.ndim + 1 and inp.shape[-1] != gamma.shape[0]
    if inp.ndim == 4 and state0.ndim == 3:
        inp_5 = inp.unsqueeze(-1)
        st_4 = state0.unsqueeze(-1)
        squeeze_k = True
    elif inp.ndim == 5 and state0.ndim == 4 and not has_k:
        inp_5 = inp.unsqueeze(-1)
        st_4 = state0.unsqueeze(-1)
        squeeze_k = True
    else:
        inp_5 = inp
        st_4 = state0
        squeeze_k = False

    lead_shape = inp_5.shape[:-2]  # (B, T, *spatial)
    B, T = int(lead_shape[0]), int(lead_shape[1])
    spatial = lead_shape[2:]
    S = len(spatial)
    n_taps, K = int(inp_5.shape[-2]), int(inp_5.shape[-1])
    n_sp = 1
    for s in spatial:
        n_sp *= int(s)
    n_p = B * n_sp * K
    dev = inp.device

    gam = gamma.float()
    omg = 1.0 - gam
    # inp_5: (B[0], T[1], *spatial[2..2+S-1], n_taps[2+S], K[3+S]) -> (n_taps, B, *spatial, K, T)
    u_perm = (2 + S, 0, *range(2, 2 + S), 3 + S, 1)
    u_full = inp_5.float().permute(u_perm).reshape(n_taps, n_p, T)
    # st_4: (B[0], *spatial[1..S], n_taps[1+S], K[2+S]) -> (n_taps, B, *spatial, K)
    st_perm = (1 + S, 0, *range(1, 1 + S), 2 + S)
    e_c = st_4.float().permute(st_perm).reshape(n_taps, n_p)

    # ch: (n_taps[0], B[1], *spatial[2..2+S-1], K[2+S], lc[3+S]) -> (B, lc, *spatial, n_taps, K)
    ch_perm = (1, 3 + S, *range(2, 2 + S), 0, 2 + S)
    end_perm = (1, *range(2, 2 + S), 0, 2 + S)

    if ema_block is None:
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ar = torch.arange(T, device=dev, dtype=torch.long)
            diff = ar[:, None] - ar[None, :]
            d_cl = diff.clamp_min(0).float()
            causal = diff >= 0
            mt = ((gam[:, None, None] ** d_cl[None]) * omg[:, None, None]).masked_fill(~causal[None], 0.0)
            mt = mt.transpose(1, 2).contiguous()
            pow_g = (gam[:, None] ** (ar.float() + 1.0)[None]).unsqueeze(1)
            em = torch.bmm(u_full, mt) + e_c.unsqueeze(-1) * pow_g
            e_c = em[:, :, -1]
            seq_out = em.reshape(n_taps, B, *spatial, K, T).permute(ch_perm)
            end_out = e_c.reshape(n_taps, B, *spatial, K).permute(end_perm).contiguous()
        if squeeze_k:
            return seq_out.squeeze(-1), end_out.squeeze(-1)
        return seq_out, end_out

    chunks: list[torch.Tensor] = []
    cached_lc = -1
    mats: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        for s0 in range(0, T, ema_block):
            lc = min(s0 + ema_block, T) - s0
            u_mat = u_full[:, :, s0 : s0 + lc]
            if lc != cached_lc:
                ar = torch.arange(lc, device=dev, dtype=torch.long)
                diff = ar[:, None] - ar[None, :]
                d_cl = diff.clamp_min(0).float()
                causal = diff >= 0
                mt = ((gam[:, None, None] ** d_cl[None]) * omg[:, None, None]).masked_fill(~causal[None], 0.0)
                mt = mt.transpose(1, 2).contiguous()
                pow_g = (gam[:, None] ** (ar.float() + 1.0)[None]).unsqueeze(1)
                mats = (mt, pow_g)
                cached_lc = lc
            assert mats is not None
            em = torch.bmm(u_mat, mats[0]) + e_c.unsqueeze(-1) * mats[1]
            e_c = em[:, :, -1]
            chunks.append(em.reshape(n_taps, B, *spatial, K, lc).permute(ch_perm))

    seq_out = torch.cat(chunks, dim=1)
    end_out = e_c.reshape(n_taps, B, *spatial, K).permute(end_perm).contiguous()
    if squeeze_k:
        return seq_out.squeeze(-1), end_out.squeeze(-1)
    return seq_out, end_out


def _const_ema_seq(
    inp: torch.Tensor,
    state0: torch.Tensor,
    gamma: torch.Tensor,
    *,
    ema_block: int = 128,
    grad_ckpt: bool = False,
    ckpt_block: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked parallel EMA with optional time-blocked activation checkpointing."""
    if not (grad_ckpt and torch.is_grad_enabled()):
        return _const_ema_seq_core(inp, state0, gamma, ema_block)
    T = int(inp.shape[1])
    blk = max(1, min(int(ema_block), int(ckpt_block)))
    if T <= blk:
        return torch.utils.checkpoint.checkpoint(
            _const_ema_seq_core, inp, state0, gamma, blk, use_reentrant=False
        )
    chunks: list[torch.Tensor] = []
    carry = state0.float()
    for s0 in range(0, T, blk):
        s1 = min(s0 + blk, T)
        seq_c, carry = torch.utils.checkpoint.checkpoint(
            _const_ema_seq_core,
            inp[:, s0:s1],
            carry,
            gamma,
            blk,
            use_reentrant=False,
        )
        chunks.append(seq_c)
    return torch.cat(chunks, dim=1), carry


def _agg_basis_seq(x_pad: torch.Tensor, conv_w: torch.Tensor, T: int, max_lag: int) -> torch.Tensor:
    """Exact sliding-window lag-basis projection via FP32 `conv1d` (zero `cumsum` drift).

    Args:
        x_pad: `(B, max_lag + T, M, D)` tensor where index `max_lag + t` is step `t`.
        conv_w: `(n_taps, 1, max_lag)` reversed basis kernel (`conv_w[k, 0, j] = basis[max_lag - 1 - j, k]`).
    Returns:
        `(B, T, M, n_taps, D)` float32 tensor matching `_agg_basis_step` to `< 1e-6`.
    """
    B, _, M, D = x_pad.shape
    n_taps = int(conv_w.shape[0])
    x_in = x_pad[:, : T + max_lag - 1].float().permute(0, 2, 3, 1).reshape(B * M * D, 1, T + max_lag - 1)
    with torch.amp.autocast(device_type=x_pad.device.type, enabled=False):
        y = F.conv1d(x_in, conv_w.float())
    return y.reshape(B, M, D, n_taps, T).permute(0, 4, 1, 3, 2).contiguous()


def _agg_basis_step(
    ring: torch.Tensor,
    ptr: Union[int, torch.Tensor],
    filled: Union[int, torch.Tensor],
    max_lag: int,
    ar_lags: torch.Tensor,
    basis: torch.Tensor,
) -> torch.Tensor:
    """Exact single-step lag-basis projection from circular ring `(B, M, max_lag + 1, D)`."""
    w_p = max_lag + 1
    slots = torch.remainder(ptr - ar_lags, w_p)
    valid = (ar_lags <= filled).to(torch.float32)
    hist = ring.index_select(2, slots).float() * valid[None, None, :, None]
    with torch.amp.autocast(device_type=ring.device.type, enabled=False):
        return torch.einsum("bmld,lk->bmkd", hist, basis.float()).contiguous()


@dataclass
class BiCausalEdgePipeState:
    """Recurrent state for `BiCausalNormEdgePipe` (exact `forward_seq == step` contract)."""

    # Fast unconditional cosine-normalized forward (u -> y) EMAs + sample-weight tracker
    fwd_num_f: torch.Tensor   # (B, C, Ms, n_fwd_taps, k_p)
    fwd_sq_f: torch.Tensor    # (B, C, n_fwd_taps)
    fwd_sk_f: torch.Tensor    # (B, Ms, n_fwd_taps)
    fwd_w_f: torch.Tensor     # (B, Ms, n_fwd_taps)
    # Slow excitation-gated cosine-normalized forward (u -> y) EMAs + sample-weight tracker
    fwd_num_s: torch.Tensor   # (B, C, Ms, n_fwd_taps, k_p)
    fwd_sq_s: torch.Tensor    # (B, C, Ms, n_fwd_taps)
    fwd_sk_s: torch.Tensor    # (B, Ms, n_fwd_taps)
    fwd_w_s: torch.Tensor     # (B, Ms, n_fwd_taps)
    # Fast unconditional cosine-normalized reverse (y -> u) EMAs + sample-weight tracker
    rev_num_f: torch.Tensor   # (B, C, Ms, n_rev_lags, k_rev)
    rev_sq_f: torch.Tensor    # (B, Ms, n_rev_lags)
    rev_sk_f: torch.Tensor    # (B, C, n_rev_lags)
    rev_w_f: torch.Tensor     # (B, Ms, n_rev_lags)
    # Slow excitation-gated cosine-normalized reverse (y -> u) EMAs + sample-weight tracker
    rev_num_s: torch.Tensor   # (B, C, Ms, n_rev_lags, k_rev)
    rev_sq_s: torch.Tensor    # (B, Ms, n_rev_lags)
    rev_sk_s: torch.Tensor    # (B, C, Ms, n_rev_lags)
    rev_w_s: torch.Tensor     # (B, Ms, n_rev_lags)
    # Circular lag rings
    k_mv_ring: torch.Tensor   # (B, Ms, max_lag + 1, k_p)
    pipe_ring: torch.Tensor   # (B, Ms, max_lag + 1, k_pipe)
    exc_ring: torch.Tensor    # (B, Ms, max_lag + 1, 2)  [g_exc, mm_slot]
    k_cv_ring: torch.Tensor   # (B, C, max_rev_lag + 1, k_rev)
    # Ring cursors (pure Python ints -> zero host-device sync!)
    ptr: int
    filled: int
    rev_ptr: int
    rev_filled: int

    def _map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "BiCausalEdgePipeState":
        return BiCausalEdgePipeState(
            fn(self.fwd_num_f), fn(self.fwd_sq_f), fn(self.fwd_sk_f), fn(self.fwd_w_f),
            fn(self.fwd_num_s), fn(self.fwd_sq_s), fn(self.fwd_sk_s), fn(self.fwd_w_s),
            fn(self.rev_num_f), fn(self.rev_sq_f), fn(self.rev_sk_f), fn(self.rev_w_f),
            fn(self.rev_num_s), fn(self.rev_sq_s), fn(self.rev_sk_s), fn(self.rev_w_s),
            fn(self.k_mv_ring), fn(self.pipe_ring), fn(self.exc_ring), fn(self.k_cv_ring),
            self.ptr, self.filled, self.rev_ptr, self.rev_filled,
        )

    def detach(self) -> "BiCausalEdgePipeState":
        return self._map(lambda t: t.detach())

    def clone_expand(self, K: int) -> "BiCausalEdgePipeState":
        k_i = int(K)
        return self._map(lambda t: t.repeat_interleave(k_i, dim=0).contiguous())

    def select(self, idx: torch.Tensor) -> "BiCausalEdgePipeState":
        i = idx.to(device=self.fwd_num_f.device, dtype=torch.long)
        return self._map(lambda t: t[i].contiguous())

    def reset_rows(self, mask: torch.Tensor) -> "BiCausalEdgePipeState":
        rm = mask.to(device=self.fwd_num_f.device, dtype=torch.bool).reshape(-1)
        return self._map(lambda t: torch.where(rm.reshape(-1, *([1] * (t.ndim - 1))), torch.zeros_like(t), t))

    def clear_short_term_context(self, *, keep_plant_memory: bool = True) -> "BiCausalEdgePipeState":
        if keep_plant_memory:
            return BiCausalEdgePipeState(
                torch.zeros_like(self.fwd_num_f), torch.zeros_like(self.fwd_sq_f),
                torch.zeros_like(self.fwd_sk_f), torch.zeros_like(self.fwd_w_f),
                self.fwd_num_s.detach().clone(), self.fwd_sq_s.detach().clone(),
                self.fwd_sk_s.detach().clone(), self.fwd_w_s.detach().clone(),
                torch.zeros_like(self.rev_num_f), torch.zeros_like(self.rev_sq_f),
                torch.zeros_like(self.rev_sk_f), torch.zeros_like(self.rev_w_f),
                self.rev_num_s.detach().clone(), self.rev_sq_s.detach().clone(),
                self.rev_sk_s.detach().clone(), self.rev_w_s.detach().clone(),
                torch.zeros_like(self.k_mv_ring), torch.zeros_like(self.pipe_ring),
                torch.zeros_like(self.exc_ring), torch.zeros_like(self.k_cv_ring),
                0, 0, 0, 0,
            )
        return self._map(torch.zeros_like)._with_cursors(0, 0, 0, 0)

    def _with_cursors(self, ptr: int, filled: int, rev_ptr: int, rev_filled: int) -> "BiCausalEdgePipeState":
        return BiCausalEdgePipeState(
            self.fwd_num_f, self.fwd_sq_f, self.fwd_sk_f, self.fwd_w_f,
            self.fwd_num_s, self.fwd_sq_s, self.fwd_sk_s, self.fwd_w_s,
            self.rev_num_f, self.rev_sq_f, self.rev_sk_f, self.rev_w_f,
            self.rev_num_s, self.rev_sq_s, self.rev_sk_s, self.rev_w_s,
            self.k_mv_ring, self.pipe_ring, self.exc_ring, self.k_cv_ring,
            ptr, filled, rev_ptr, rev_filled,
        )

    @staticmethod
    def cat(sts: Sequence["BiCausalEdgePipeState"]) -> "BiCausalEdgePipeState":
        s0 = sts[0]
        return BiCausalEdgePipeState(
            fwd_num_f=torch.cat([s.fwd_num_f for s in sts], dim=0),
            fwd_sq_f=torch.cat([s.fwd_sq_f for s in sts], dim=0),
            fwd_sk_f=torch.cat([s.fwd_sk_f for s in sts], dim=0),
            fwd_w_f=torch.cat([s.fwd_w_f for s in sts], dim=0),
            fwd_num_s=torch.cat([s.fwd_num_s for s in sts], dim=0),
            fwd_sq_s=torch.cat([s.fwd_sq_s for s in sts], dim=0),
            fwd_sk_s=torch.cat([s.fwd_sk_s for s in sts], dim=0),
            fwd_w_s=torch.cat([s.fwd_w_s for s in sts], dim=0),
            rev_num_f=torch.cat([s.rev_num_f for s in sts], dim=0),
            rev_sq_f=torch.cat([s.rev_sq_f for s in sts], dim=0),
            rev_sk_f=torch.cat([s.rev_sk_f for s in sts], dim=0),
            rev_w_f=torch.cat([s.rev_w_f for s in sts], dim=0),
            rev_num_s=torch.cat([s.rev_num_s for s in sts], dim=0),
            rev_sq_s=torch.cat([s.rev_sq_s for s in sts], dim=0),
            rev_sk_s=torch.cat([s.rev_sk_s for s in sts], dim=0),
            rev_w_s=torch.cat([s.rev_w_s for s in sts], dim=0),
            k_mv_ring=torch.cat([s.k_mv_ring for s in sts], dim=0),
            pipe_ring=torch.cat([s.pipe_ring for s in sts], dim=0),
            exc_ring=torch.cat([s.exc_ring for s in sts], dim=0),
            k_cv_ring=torch.cat([s.k_cv_ring for s in sts], dim=0),
            ptr=s0.ptr,
            filled=s0.filled,
            rev_ptr=s0.rev_ptr,
            rev_filled=s0.rev_filled,
        )


class BiCausalNormEdgePipe(nn.Module):
    """Drop-in M.6.4 / M.7 bidirectional, cosine-normalized, Haar-dipole, excitation-gated edge pipe.

    Output edge representation `e_cm (..., C, Ms, d_edge)` is explicitly split into exact gauge subspaces:
      - `e_cm[..., :d_edge_odd]`  — strictly ODD under per-CV or per-MV sign flips (`s_c[i] * s_m[j]`).
      - `e_cm[..., d_edge_odd:]`  — strictly EVEN (invariant) under arbitrary per-CV / per-MV sign flips.
    Output CV pipe injection `delta_h_cv (..., C, d_ch)` is strictly ODD in CV signs (`s_c[i]`) and
    strictly EVEN (invariant) under arbitrary MV sign flips (`s_m[j]`).
    """

    def __init__(
        self,
        cfg: Optional[M6Config] = None,
        *,
        d_ch: Optional[int] = None,
        d_edge: Optional[int] = None,
        mf_dim: Optional[int] = None,
        k_per_bin: Optional[int] = None,
        k_rev: int = 2,
        k_pipe: Optional[int] = None,
        max_lag: Optional[int] = None,
        lag_bins: Optional[tuple[tuple[int, int], ...]] = None,
        haar_min_width: int = 4,
        rev_lags: tuple[int, ...] = DEFAULT_REV_LAGS,
        fast_gamma: Optional[float] = None,
        slow_gamma: Optional[float] = None,
        selective_graph: Optional[bool] = None,
        edge_gate_mode: Optional[str] = None,
        edge_prior_mode: Optional[str] = None,
        cos_eps: float = DEFAULT_COS_EPS,
        exc_scale_init: float = 10.0,
        shrink_prior_init: float = 0.15,
        include_pipe: bool = True,
        pipe_hidden_dim: Optional[int] = None,
        zero_init_out: bool = False,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch if d_ch is not None else (cfg.d_ch if cfg is not None else 320))
        self.d_edge = int(d_edge if d_edge is not None else (cfg.d_edge if cfg is not None else 96))
        if self.d_edge < 2:
            raise ValueError(f"d_edge must be >= 2 for [odd, even] gauge split, got {self.d_edge}")
        self.d_edge_odd = self.d_edge // 2
        self.d_edge_even = self.d_edge - self.d_edge_odd
        self.mf_dim = int(mf_dim if mf_dim is not None else (cfg.mf_dim if cfg is not None else 20))
        self.k_p = int(k_per_bin if k_per_bin is not None else (cfg.k_per_bin if cfg is not None else 4))
        self.k_rev = int(k_rev)
        self.k_pipe = int(k_pipe if k_pipe is not None else (cfg.k_pipe if cfg is not None else 8))
        self.selective_graph = bool(
            selective_graph if selective_graph is not None else (cfg.selective_graph if cfg is not None else False)
        )
        self.edge_gate_mode = str(
            edge_gate_mode if edge_gate_mode is not None else (cfg.edge_gate_mode if cfg is not None else "softmax_sink")
        )
        epm_default = "soft_or" if self.edge_gate_mode == "softmax_sink" else "additive"
        self.edge_prior_mode = str(
            edge_prior_mode
            if edge_prior_mode is not None
            else (getattr(cfg, "edge_prior_mode", epm_default) if cfg is not None else epm_default)
        )
        if self.edge_prior_mode not in VALID_EDGE_PRIOR_MODES:
            raise ValueError(
                f"Unsupported edge_prior_mode={self.edge_prior_mode!r}; expected one of {VALID_EDGE_PRIOR_MODES}"
            )
        self.include_pipe = bool(include_pipe)
        self.cos_eps = float(cos_eps)

        ml_req = int(max_lag if max_lag is not None else (cfg.max_lag if cfg is not None else 128))
        self.lag_bins = resolve_lag_bins(DEFAULT_LAG_BINS_M2 if lag_bins is None else lag_bins, max_lag=ml_req)
        self.n_bins = len(self.lag_bins)
        self.max_lag = max(hi for _, hi in self.lag_bins)
        self.haar_min_width = int(haar_min_width)

        fwd_basis, fwd_exc_basis, haar_indices = build_haar_lag_basis(
            self.lag_bins, self.max_lag, haar_min_width=self.haar_min_width
        )
        self.haar_bin_indices = haar_indices
        self.n_haar = len(haar_indices)
        self.n_fwd_taps = self.n_bins + self.n_haar

        rev_clean = tuple(sorted({int(l) for l in rev_lags}))
        if not rev_clean or rev_clean[0] < 0:
            raise ValueError(f"rev_lags must be non-empty non-negative ints, got {rev_lags!r}")
        self.rev_lags = rev_clean
        self.n_rev_lags = len(self.rev_lags)
        self.max_rev_lag = max(self.rev_lags)

        self.d_fwd = self.n_fwd_taps * self.k_p
        self.d_rev = self.n_rev_lags * self.k_rev
        self.d_pipe = self.n_fwd_taps * self.k_pipe

        # Static orthonormal lag-basis buffers (forward box + Haar + lagged excitation)
        self.register_buffer("_fwd_basis", fwd_basis, persistent=False)
        self.register_buffer("_fwd_conv_w", fwd_basis.flip(0).transpose(0, 1).unsqueeze(1).contiguous(), persistent=False)
        self.register_buffer("_fwd_exc_basis", fwd_exc_basis, persistent=False)
        self.register_buffer(
            "_fwd_exc_conv_w", fwd_exc_basis.flip(0).transpose(0, 1).unsqueeze(1).contiguous(), persistent=False
        )
        self.register_buffer("_ar_lags", torch.arange(1, self.max_lag + 1, dtype=torch.long), persistent=False)
        self.register_buffer("_rev_lags_t", torch.tensor(self.rev_lags, dtype=torch.long), persistent=False)

        # Shared odd RMSNorms on CV/MV states and 1-step innovations (quiet-safe floor on innovations)
        innov_eps = DEFAULT_INNOV_NORM_FLOOR * DEFAULT_INNOV_NORM_FLOOR
        odd_eps = DEFAULT_ODD_NORM_FLOOR * DEFAULT_ODD_NORM_FLOOR
        self.qn = RMSNorm(self.d_ch)
        self.qdn = RMSNorm(self.d_ch, eps=innov_eps)
        self.kn = RMSNorm(self.d_ch)
        self.kdn = RMSNorm(self.d_ch, eps=innov_eps)

        # Forward (u -> y) bias-free odd projections
        self.q_cur = nn.Linear(self.d_ch, self.d_fwd, bias=False)
        self.q_dif = nn.Linear(self.d_ch, self.d_fwd, bias=False)
        self.k_cur = nn.Linear(self.d_ch, self.k_p, bias=False)
        self.k_dif = nn.Linear(self.d_ch, self.k_p, bias=False)
        # Strictly even CV activity gate (acts on _smooth_abs(qn(h_cv)))
        self.cv_gate = nn.Linear(self.d_ch, 1)
        nn.init.zeros_(self.cv_gate.weight)
        nn.init.constant_(self.cv_gate.bias, 0.5)

        # Reverse (y -> u, lags 0..4) bias-free odd projections
        self.q_rev_cur = nn.Linear(self.d_ch, self.d_rev, bias=False)
        self.q_rev_dif = nn.Linear(self.d_ch, self.d_rev, bias=False)
        self.k_rev_cur = nn.Linear(self.d_ch, self.k_rev, bias=False)
        self.k_rev_dif = nn.Linear(self.d_ch, self.k_rev, bias=False)

        # Excitation-gated slow-memory & confidence-shrinkage parameters (strictly even)
        self.exc_mod = nn.Linear(self.d_ch, 1)
        nn.init.zeros_(self.exc_mod.weight)
        nn.init.constant_(self.exc_mod.bias, 1.5)
        init_scale_raw = math.log(math.expm1(max(1e-3, float(exc_scale_init))))
        self.exc_scale = nn.Parameter(torch.full((), init_scale_raw, dtype=torch.float32))
        sp_init = math.log(math.expm1(max(1e-4, float(shrink_prior_init))))
        self.shrink_prior_raw = nn.Parameter(torch.tensor([sp_init, sp_init], dtype=torch.float32))

        fg = float(fast_gamma if fast_gamma is not None else (cfg.fast_gamma if cfg is not None else 0.88))
        sg = float(slow_gamma if slow_gamma is not None else (cfg.slow_gamma if cfg is not None else 0.985))
        fg_logit = math.log(fg / (1.0 - fg))
        sg_logit = math.log(sg / (1.0 - sg))
        self.fwd_fast_logits = nn.Parameter(torch.full((self.n_fwd_taps,), fg_logit, dtype=torch.float32))
        self.fwd_slow_logits = nn.Parameter(torch.full((self.n_fwd_taps,), sg_logit, dtype=torch.float32))
        self.rev_fast_logits = nn.Parameter(torch.full((self.n_rev_lags,), fg_logit, dtype=torch.float32))
        self.rev_slow_logits = nn.Parameter(torch.full((self.n_rev_lags,), sg_logit, dtype=torch.float32))

        # Equivariant edge projection: odd inputs -> e_odd; even inputs -> e_even + gating of e_odd
        # Odd channels: [rho_fwd_fast, rho_fwd_slow, rho_rev_fast, rho_rev_slow, pair_clean]
        self.c_odd = 2 * (self.d_fwd + self.d_rev) + 1
        # Even channels: [smooth_abs(x_odd), pair_known, has_prior, 4 energy-confidence summaries]
        self.c_even = self.c_odd + 6
        self.edge_odd_in = nn.Linear(self.c_odd, self.d_edge_odd, bias=False)
        self.edge_even_in = nn.Linear(self.c_even, self.d_edge_even, bias=True)
        self.edge_odd_norm = RMSNorm(self.d_edge_odd, eps=odd_eps)
        self.edge_even_norm = RMSNorm(self.d_edge_even)
        self.edge_odd_gate = nn.Linear(self.d_edge_even, self.d_edge_odd, bias=True)
        self.edge_odd_out = nn.Linear(self.d_edge_odd, self.d_edge_odd, bias=False)
        self.edge_even_out = nn.Linear(self.d_edge_even, self.d_edge_even, bias=True)
        if zero_init_out:
            nn.init.zeros_(self.edge_odd_out.weight)
            nn.init.zeros_(self.edge_even_out.weight)
            nn.init.zeros_(self.edge_even_out.bias)
        else:
            nn.init.normal_(self.edge_odd_out.weight, std=0.02)
            nn.init.normal_(self.edge_even_out.weight, std=0.02)
            nn.init.zeros_(self.edge_even_out.bias)

        # Equivariant axial edge mixing (even context gates odd residual -> exact per-channel Z_2 equivariance)
        self.axial_even = nn.Sequential(
            nn.Linear(3 * self.d_edge_even, self.d_edge_even),
            RMSNorm(self.d_edge_even),
            nn.SiLU(),
            nn.Linear(self.d_edge_even, self.d_edge_even),
        )
        nn.init.zeros_(self.axial_even[-1].weight)
        nn.init.zeros_(self.axial_even[-1].bias)
        self.axial_odd_gate = nn.Linear(3 * self.d_edge_even, self.d_edge_odd, bias=True)
        self.axial_odd_out = nn.Linear(self.d_edge_odd, self.d_edge_odd, bias=False)
        nn.init.zeros_(self.axial_odd_out.weight)
        self.edge_out_norm_odd = RMSNorm(self.d_edge_odd, eps=odd_eps)
        self.edge_out_norm_even = RMSNorm(self.d_edge_even)

        # Optional selective-graph edge gate (strictly even via e_even + has_prior)
        if self.selective_graph:
            self.pipe_sel_norm: Optional[RMSNorm] = RMSNorm(self.d_edge_even)
            self.pipe_sel: Optional[nn.Linear] = nn.Linear(self.d_edge_even, 1, bias=True)
            nn.init.normal_(self.pipe_sel.weight, std=0.02)
            nn.init.constant_(self.pipe_sel.bias, -3.5)
            use_soft_or = self.edge_gate_mode == "softmax_sink" and self.edge_prior_mode == "soft_or"
            prior_init = _SOFTMAX_SINK_INIT_PRIOR if use_soft_or else 5.5
            self.pipe_sel_prior: Optional[nn.Parameter] = nn.Parameter(torch.full((), prior_init, dtype=torch.float32))
            null_init = _SOFTMAX_SINK_INIT_NULL if self.edge_gate_mode == "softmax_sink" else -0.5
            self.pipe_null: Optional[nn.Parameter] = nn.Parameter(torch.full((), null_init, dtype=torch.float32))
        else:
            self.pipe_sel_norm = None
            self.pipe_sel = None
            self.pipe_sel_prior = None
            self.pipe_null = None

        # In-flight MV move pipeline over all 25 box+Haar taps (odd kernel * odd MV move => MV-flip invariant CV injection)
        if self.include_pipe:
            p_hid = int(pipe_hidden_dim if pipe_hidden_dim is not None else self.d_ch)
            self.pipe_mv_norm: Optional[RMSNorm] = RMSNorm(self.mf_dim)
            self.mv_pipe_proj: Optional[nn.Linear] = nn.Linear(self.mf_dim, self.k_pipe, bias=False)
            self.pipe_edge_norm: Optional[RMSNorm] = RMSNorm(self.d_edge_odd, eps=odd_eps)
            self.pipe_edge_kern: Optional[nn.Linear] = nn.Linear(self.d_edge_odd, self.d_pipe, bias=False)
            nn.init.normal_(self.pipe_edge_kern.weight, std=0.05)
            self.pipe_out_in: Optional[nn.Linear] = nn.Linear(self.d_pipe, p_hid, bias=False)
            self.pipe_out_norm: Optional[RMSNorm] = RMSNorm(p_hid, eps=odd_eps)
            self.pipe_out_proj: Optional[nn.Linear] = nn.Linear(p_hid, self.d_ch, bias=False)
            if zero_init_out:
                nn.init.zeros_(self.pipe_out_proj.weight)
            else:
                nn.init.normal_(
                    self.pipe_out_proj.weight, std=0.005 / math.sqrt(max(1.0, float(self.d_ch) / 256.0))
                )
        else:
            self.pipe_mv_norm = None
            self.mv_pipe_proj = None
            self.pipe_edge_norm = None
            self.pipe_edge_kern = None
            self.pipe_out_in = None
            self.pipe_out_norm = None
            self.pipe_out_proj = None
        self._compiled_fns: dict[str, Any] = {}
        self._compile_min_b: int = 1

    def __deepcopy__(self, memo: dict[int, Any]) -> "BiCausalNormEdgePipe":
        from aio.m6.model import _deepcopy_strip_compiled

        return _deepcopy_strip_compiled(self, memo)

    def set_compile_hooks(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        seq_mode: str = "default",
        step_mode: str = "default",
        dynamic: bool = True,
        backend: str = "inductor",
        allow_b1: Optional[bool] = None,
    ) -> None:
        """Attach `torch.compile` hooks to heavy pairwise scan / step EMA + edge MLP kernels without altering `state_dict()`."""
        self._compiled_fns.clear()
        eff_allow_b1 = (not bool(dynamic)) if allow_b1 is None else bool(allow_b1)
        self._compile_min_b = 1 if eff_allow_b1 else 2
        if not (seq or step) or not hasattr(torch, "compile"):
            return
        from aio.m6.model import _compile_m6_callable, _configure_m6_dynamo

        _configure_m6_dynamo()
        if seq:
            self._compiled_fns["seq_chunk_base"] = _compile_m6_callable(
                self._forward_seq_chunk_base, mode=seq_mode, dynamic=dynamic, backend=backend
            )
            if self.selective_graph:
                self._compiled_fns["seq_chunk_sel"] = _compile_m6_callable(
                    self._forward_seq_chunk_sel, mode=seq_mode, dynamic=dynamic, backend=backend
                )
        if step:
            self._compiled_fns["step_ema_finish"] = _compile_m6_callable(
                self._step_ema_and_finish_core, mode=step_mode, dynamic=dynamic, backend=backend
            )

    def init_state(
        self,
        B: int,
        C: int,
        M_slots: int,
        device: Union[str, torch.device],
        dtype: torch.dtype = torch.float32,
    ) -> BiCausalEdgePipeState:
        dev = torch.device(device)
        st_dt = torch.float32 if dtype is None else dtype
        w_fwd = self.max_lag + 1
        w_rev = self.max_rev_lag + 1
        return BiCausalEdgePipeState(
            fwd_num_f=torch.zeros(B, C, M_slots, self.n_fwd_taps, self.k_p, device=dev, dtype=st_dt),
            fwd_sq_f=torch.zeros(B, C, self.n_fwd_taps, device=dev, dtype=st_dt),
            fwd_sk_f=torch.zeros(B, M_slots, self.n_fwd_taps, device=dev, dtype=st_dt),
            fwd_w_f=torch.zeros(B, M_slots, self.n_fwd_taps, device=dev, dtype=st_dt),
            fwd_num_s=torch.zeros(B, C, M_slots, self.n_fwd_taps, self.k_p, device=dev, dtype=st_dt),
            fwd_sq_s=torch.zeros(B, C, M_slots, self.n_fwd_taps, device=dev, dtype=st_dt),
            fwd_sk_s=torch.zeros(B, M_slots, self.n_fwd_taps, device=dev, dtype=st_dt),
            fwd_w_s=torch.zeros(B, M_slots, self.n_fwd_taps, device=dev, dtype=st_dt),
            rev_num_f=torch.zeros(B, C, M_slots, self.n_rev_lags, self.k_rev, device=dev, dtype=st_dt),
            rev_sq_f=torch.zeros(B, M_slots, self.n_rev_lags, device=dev, dtype=st_dt),
            rev_sk_f=torch.zeros(B, C, self.n_rev_lags, device=dev, dtype=st_dt),
            rev_w_f=torch.zeros(B, M_slots, self.n_rev_lags, device=dev, dtype=st_dt),
            rev_num_s=torch.zeros(B, C, M_slots, self.n_rev_lags, self.k_rev, device=dev, dtype=st_dt),
            rev_sq_s=torch.zeros(B, M_slots, self.n_rev_lags, device=dev, dtype=st_dt),
            rev_sk_s=torch.zeros(B, C, M_slots, self.n_rev_lags, device=dev, dtype=st_dt),
            rev_w_s=torch.zeros(B, M_slots, self.n_rev_lags, device=dev, dtype=st_dt),
            k_mv_ring=torch.zeros(B, M_slots, w_fwd, self.k_p, device=dev, dtype=st_dt),
            pipe_ring=torch.zeros(B, M_slots, w_fwd, self.k_pipe, device=dev, dtype=st_dt),
            exc_ring=torch.zeros(B, M_slots, w_fwd, 2, device=dev, dtype=st_dt),
            k_cv_ring=torch.zeros(B, C, w_rev, self.k_rev, device=dev, dtype=st_dt),
            ptr=0,
            filled=0,
            rev_ptr=0,
            rev_filled=0,
        )

    def _gammas(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gf_fwd = torch.sigmoid(self.fwd_fast_logits.float()).clamp(0.45, 0.998)
        gs_fwd = torch.sigmoid(self.fwd_slow_logits.float()).clamp(0.45, 0.998)
        gf_rev = torch.sigmoid(self.rev_fast_logits.float()).clamp(0.45, 0.998)
        gs_rev = torch.sigmoid(self.rev_slow_logits.float()).clamp(0.45, 0.998)
        return gf_fwd, gs_fwd, gf_rev, gs_rev

    def _proj_inputs(
        self,
        h_cv: torch.Tensor,
        dh_cv: torch.Tensor,
        h_mv: torch.Tensor,
        dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        confirm_mask: Optional[torch.Tensor],
        excitation_u: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qn_c = self.qn(h_cv)
        qdn_c = self.qdn(dh_cv)
        kn_m = self.kn(h_mv)
        kdn_m = self.kdn(dh_mv)

        # Forward queries (CV, strictly odd) & keys (MV, strictly odd)
        q_fwd = torch.tanh(self.q_cur(qn_c) + self.q_dif(qdn_c)).reshape(*h_cv.shape[:-1], self.n_fwd_taps, self.k_p)
        cv_g = torch.sigmoid(self.cv_gate(_smooth_abs(qn_c))).unsqueeze(-1)
        q_fwd = q_fwd * cv_g * cv_mask[..., None, None]
        k_mv = torch.tanh(self.k_cur(kn_m) + self.k_dif(kdn_m)) * mm_slot[..., None]

        # Reverse queries (MV, strictly odd) & keys (CV, strictly odd)
        q_rev = torch.tanh(self.q_rev_cur(kn_m) + self.q_rev_dif(kdn_m)).reshape(
            *h_mv.shape[:-1], self.n_rev_lags, self.k_rev
        ) * mm_slot[..., None, None]
        k_cv = torch.tanh(self.k_rev_cur(qn_c) + self.k_rev_dif(qdn_c)) * cv_mask[..., None]

        # In-flight MV pipe embedding (strictly odd)
        if self.include_pipe:
            assert self.pipe_mv_norm is not None and self.mv_pipe_proj is not None
            m_pipe = torch.tanh(self.mv_pipe_proj(self.pipe_mv_norm(mv_feat_slot))) * mm_slot[..., None]
        else:
            m_pipe = h_mv.new_zeros(*h_mv.shape[:-1], self.k_pipe)

        # Strictly even excitation gate in [0, 1] (0 identically when quiet or unconfirmed)
        with torch.amp.autocast(device_type=h_mv.device.type, enabled=False):
            if excitation_u is not None:
                exc_mag = excitation_u.float().abs()
            else:
                dh_sq_mean = dh_mv.float().square().mean(dim=-1)
                exc_mag = (torch.sqrt(dh_sq_mean + 1e-12) - 1e-6).clamp_min(0.0)
            s_exc = F.softplus(self.exc_scale.float())
            r_sq = (s_exc * exc_mag).square()
            e_sat = r_sq / (1.0 + r_sq)
            exc_logit = F.linear(
                _smooth_abs(kn_m.float()),
                self.exc_mod.weight.float(),
                self.exc_mod.bias.float() if self.exc_mod.bias is not None else None,
            )[..., 0]
            mod = torch.sigmoid(exc_logit)
            mm_f = mm_slot.float()
            conf_f = (confirm_mask.float().clamp(0.0, 1.0) * mm_f) if confirm_mask is not None else mm_f
            g_exc = (e_sat * mod * conf_f).clamp(0.0, 1.0)

        return q_fwd, k_mv, q_rev, k_cv, m_pipe, g_exc

    @staticmethod
    def _extract_prefix(ring: torch.Tensor, ptr: int, filled: int, max_lag: int) -> torch.Tensor:
        if max_lag <= 0:
            return ring.new_zeros(ring.shape[0], 0, ring.shape[1], ring.shape[3])
        offsets = torch.arange(max_lag, 0, -1, device=ring.device, dtype=torch.long)
        pref = ring.index_select(2, (ptr - offsets) % (max_lag + 1)).permute(0, 2, 1, 3)
        return pref * (offsets <= filled).to(pref.dtype)[None, :, None, None]

    def _cosine_norm(
        self, num: torch.Tensor, sq: torch.Tensor, sk: torch.Tensor, w_acc: torch.Tensor, w_prior: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact confidence-shrunk streaming cosine normalization in FP32."""
        eps = self.cos_eps
        prod = (sq.float() * sk.float()).clamp_min(0.0)
        denom = torch.sqrt(prod + (eps * eps))
        w_f = w_acc.float().clamp_min(0.0)
        shrink = w_f / (w_f + w_prior.float().clamp_min(1e-4))
        rho = (num.float() / denom.unsqueeze(-1)) * shrink.unsqueeze(-1)
        return rho, prod

    def _finish_edge_pipe(
        self,
        rho_fwd_f: torch.Tensor,
        rho_fwd_s: torch.Tensor,
        rho_rev_f: torch.Tensor,
        rho_rev_s: torch.Tensor,
        e_conf: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        m_bins: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        lead = rho_fwd_f.shape[:-2]  # (B, [T,] C, Ms)
        pm = (cv_mask[..., :, None] * mm_slot[..., None, :]).to(dt)[..., None]

        # Build strictly ODD and strictly EVEN feature vectors
        x_odd = torch.cat(
            (
                rho_fwd_f.reshape(*lead, self.d_fwd).to(dt),
                rho_fwd_s.reshape(*lead, self.d_fwd).to(dt),
                rho_rev_f.reshape(*lead, self.d_rev).to(dt),
                rho_rev_s.reshape(*lead, self.d_rev).to(dt),
                pair_prior_slot[..., 0:1].to(dt),
            ),
            dim=-1,
        ) * pm
        x_even = torch.cat(
            (
                _smooth_abs(x_odd),
                pair_prior_slot[..., 1:3].to(dt),
                e_conf.to(dt),
            ),
            dim=-1,
        ) * pm

        h_even = F.silu(self.edge_even_norm(self.edge_even_in(x_even)))
        e_even = self.edge_even_out(h_even) * pm
        g_odd = torch.sigmoid(self.edge_odd_gate(h_even))
        h_odd = self.edge_odd_norm(self.edge_odd_in(x_odd)) * g_odd
        e_odd = self.edge_odd_out(h_odd) * pm

        # Axial edge mixing & selective graph gate (strictly driven by e_even -> exact Z_2^C x Z_2^Ms equivariance)
        e_even_f = e_even.float()
        z_pipe: Optional[torch.Tensor] = None
        if self.selective_graph:
            assert (
                self.pipe_sel_norm is not None
                and self.pipe_sel is not None
                and self.pipe_sel.bias is not None
                and self.pipe_sel_prior is not None
                and self.pipe_null is not None
            )
            with torch.amp.autocast(device_type=e_even.device.type, enabled=False):
                edge_m_f = (cv_mask.float() > 0.5).float()[..., :, None] * (mm_slot.float() > 0.5).float()[..., None, :]
                hp_f = pair_prior_slot[..., 2].float()
                ws_f = w_slot.float()
                e_sel_f = self.pipe_sel_norm(e_even_f).float()
                z_pipe_raw = F.linear(e_sel_f, self.pipe_sel.weight.float(), self.pipe_sel.bias.float())[..., 0]
                z_pipe = apply_edge_prior_logit(
                    z_pipe_raw, self.pipe_sel_prior, hp_f, self.edge_gate_mode, self.edge_prior_mode
                )
                if self.edge_gate_mode == "softmax_sink":
                    c_sz, ms_sz = z_pipe.shape[-2], z_pipe.shape[-1]
                    z_lead = z_pipe.shape[:-2]
                    log_c = cv_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0).log()
                    sink_c2m = (self.pipe_null.float() + log_c)[..., None, :].expand(*z_lead, 1, ms_sz)
                    logits_c2m = torch.cat((z_pipe.masked_fill(edge_m_f < 0.5, -1e9), sink_c2m), dim=-2)
                    w_c2m = torch.softmax(logits_c2m, dim=-2)[..., :-1, :] * edge_m_f

                    log_m = ws_f.sum(dim=-1, keepdim=True).clamp_min(1.0).log()
                    log_ws = torch.log(ws_f.clamp_min(1e-6))[..., None, :]
                    sink_m2c = (self.pipe_null.float() + log_m)[..., :, None].expand(*z_lead, c_sz, 1)
                    inv_m2c = (edge_m_f < 0.5) | (ws_f[..., None, :] <= 0.0)
                    logits_m2c = torch.cat(((z_pipe + log_ws).masked_fill(inv_m2c, -1e9), sink_m2c), dim=-1)
                    w_m2c = torch.softmax(logits_m2c, dim=-1)[..., :-1] * edge_m_f
                else:
                    g_pipe = torch.sigmoid(z_pipe).square() * edge_m_f
                    g_null = torch.sigmoid(self.pipe_null.float()).square()
                    w_c2m = g_pipe / (g_pipe.sum(dim=-2, keepdim=True) + g_null + 1e-8)
                    g_pipe_m = g_pipe * ws_f[..., None, :]
                    w_m2c = g_pipe_m / (g_pipe_m.sum(dim=-1, keepdim=True) + g_null + 1e-8)
                ev_cv_ctx = (e_even_f * w_c2m[..., None]).sum(dim=-3, keepdim=True).to(dt)
                ev_mv_ctx = (e_even_f * w_m2c[..., None]).sum(dim=-2, keepdim=True).to(dt)
        else:
            inv_c = cv_mask.float().sum(dim=-1).clamp_min(1.0).reciprocal()[..., None, None, None]
            inv_m = w_slot.float().sum(dim=-1).clamp_min(1.0).reciprocal()[..., None, None, None]
            ev_cv_ctx = ((e_even_f * cv_mask.float()[..., :, None, None]).sum(dim=-3, keepdim=True) * inv_c).to(dt)
            ev_mv_ctx = ((e_even_f * w_slot.float()[..., None, :, None]).sum(dim=-2, keepdim=True) * inv_m).to(dt)
            w_m2c = None

        ax_in = torch.cat((e_even, ev_cv_ctx.expand_as(e_even), ev_mv_ctx.expand_as(e_even)), dim=-1)
        e_even = self.edge_out_norm_even((e_even + self.axial_even(ax_in)) * pm) * pm
        e_odd = self.edge_out_norm_odd((e_odd + self.axial_odd_out(e_odd * torch.sigmoid(self.axial_odd_gate(ax_in)))) * pm) * pm
        e_cm = torch.cat((e_odd, e_even), dim=-1)

        # In-flight MV pipeline over all 25 box+Haar taps
        if self.include_pipe:
            assert (
                self.pipe_edge_norm is not None
                and self.pipe_edge_kern is not None
                and self.pipe_out_in is not None
                and self.pipe_out_norm is not None
                and self.pipe_out_proj is not None
            )
            w_kern = self.pipe_edge_kern(self.pipe_edge_norm(e_odd)).to(dt) * pm
            with torch.amp.autocast(device_type=e_cm.device.type, enabled=False):
                if w_m2c is not None:
                    pipe_raw = torch.einsum(
                        "...ij,...ijd,...jd->...id",
                        w_m2c,
                        w_kern.float(),
                        (m_bins.to(dt) * mm_slot.to(dt)[..., None]).float(),
                    )
                else:
                    inv_m_p = w_slot.float().sum(dim=-1).clamp_min(1.0).reciprocal()[..., None, None]
                    pipe_raw = (
                        torch.einsum("...ijd,...jd->...id", w_kern.float(), (m_bins.to(dt) * w_slot.to(dt)[..., None]).float())
                        * inv_m_p
                    )
            h_p = _odd_silu(self.pipe_out_norm(self.pipe_out_in(symlog(pipe_raw).to(dt))))
            delta_h_cv = self.pipe_out_proj(h_p) * cv_mask[..., None]
        else:
            delta_h_cv = e_cm.new_zeros(*cv_mask.shape, self.d_ch)

        return e_cm, delta_h_cv, z_pipe

    def _forward_seq_chunk(
        self,
        q_fwd_c: torch.Tensor,
        k_bins_c: torch.Tensor,
        m_bins_c: torch.Tensor,
        g_fwd_tap_c: torch.Tensor,
        fill_fwd_tap_c: torch.Tensor,
        q_rev_c: torch.Tensor,
        k_cv_lags_c: torch.Tensor,
        rev_fill_tap_c: torch.Tensor,
        g_exc_c: torch.Tensor,
        pair_prior_c: torch.Tensor,
        cv_mask_c: torch.Tensor,
        mm_slot_c: torch.Tensor,
        w_slot_c: torch.Tensor,
        gf_fwd: torch.Tensor,
        gs_fwd: torch.Tensor,
        gf_rev: torch.Tensor,
        gs_rev: torch.Tensor,
        w_prior_f: torch.Tensor,
        w_prior_s: torch.Tensor,
        c_fwd_num_f: torch.Tensor,
        c_fwd_sq_f: torch.Tensor,
        c_fwd_sk_f: torch.Tensor,
        c_fwd_w_f: torch.Tensor,
        c_fwd_num_s: torch.Tensor,
        c_fwd_sq_s: torch.Tensor,
        c_fwd_sk_s: torch.Tensor,
        c_fwd_w_s: torch.Tensor,
        c_rev_num_f: torch.Tensor,
        c_rev_sq_f: torch.Tensor,
        c_rev_sk_f: torch.Tensor,
        c_rev_w_f: torch.Tensor,
        c_rev_num_s: torch.Tensor,
        c_rev_sq_s: torch.Tensor,
        c_rev_sk_s: torch.Tensor,
        c_rev_w_s: torch.Tensor,
        ema_block_c: int,
        dt: torch.dtype,
        emit_z: bool,
        emit_corr: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Exact single time-chunk pairwise recurrence + cosine norm + `_finish_edge_pipe`.

        Designed to be invoked inside `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`:
        keeps all `(B, T, C, Ms, ...)` intermediates local to one `ckpt_time_chunk`-tick slice and
        returns a flat tuple of pure `torch.Tensor`s (never `None`).
        """
        B, lc, C = int(q_fwd_c.shape[0]), int(q_fwd_c.shape[1]), int(q_fwd_c.shape[2])
        Ms = int(k_bins_c.shape[2])
        dev = q_fwd_c.device

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pm_f = (cv_mask_c[..., :, None] * mm_slot_c[..., None, :]).float()

            # ---- Forward (u -> y): fast unconditional + slow excitation-gated ----
            qf_f = q_fwd_c.float()
            psi_fwd = (qf_f.unsqueeze(3) * k_bins_c.unsqueeze(2)) * pm_f[..., None, None]
            qf_sq = qf_f.square().sum(dim=-1) * cv_mask_c.float().unsqueeze(-1)
            kf_sq = k_bins_c.square().sum(dim=-1) * mm_slot_c.float().unsqueeze(-1)

            fwd_num_f_seq, fwd_num_f_end = _const_ema_seq_core(psi_fwd, c_fwd_num_f, gf_fwd, ema_block_c)
            fwd_sq_f_seq, fwd_sq_f_end = _const_ema_seq_core(qf_sq, c_fwd_sq_f, gf_fwd, ema_block_c)
            fwd_sk_f_seq, fwd_sk_f_end = _const_ema_seq_core(kf_sq, c_fwd_sk_f, gf_fwd, ema_block_c)
            fwd_w_f_seq, fwd_w_f_end = _const_ema_seq_core(fill_fwd_tap_c, c_fwd_w_f, gf_fwd, ema_block_c)

            alpha_fwd_s = (1.0 - gs_fwd)[None, None, None, :] * g_fwd_tap_c
            decay_fwd_s = 1.0 - alpha_fwd_s
            qf_sq_edge = qf_sq.unsqueeze(3).expand(B, lc, C, Ms, self.n_fwd_taps) * pm_f[..., None]
            fwd_pack_in = torch.cat((psi_fwd, qf_sq_edge.unsqueeze(-1)), dim=-1) * alpha_fwd_s[:, :, None, :, :, None]
            fwd_pack_s0 = torch.cat((c_fwd_num_s, c_fwd_sq_s.unsqueeze(-1)), dim=-1)
            fwd_pack_seq, fwd_pack_end = _causal_gated_scan_core(
                decay_fwd_s[:, :, None, :, :, None], fwd_pack_in, fwd_pack_s0, strict_pos_decay=True
            )
            fwd_num_s_seq, fwd_sq_s_seq = fwd_pack_seq[..., :-1], fwd_pack_seq[..., -1]
            fwd_num_s_end, fwd_sq_s_end = fwd_pack_end[..., :-1], fwd_pack_end[..., -1]
            fwd_mv_in = torch.stack((kf_sq, torch.ones_like(kf_sq)), dim=-1) * alpha_fwd_s.unsqueeze(-1)
            fwd_mv_s0 = torch.stack((c_fwd_sk_s, c_fwd_w_s), dim=-1)
            fwd_mv_seq, fwd_mv_end = _causal_gated_scan_core(decay_fwd_s.unsqueeze(-1), fwd_mv_in, fwd_mv_s0)
            fwd_sk_s_seq, fwd_w_s_seq = fwd_mv_seq[..., 0], fwd_mv_seq[..., 1]
            fwd_sk_s_end, fwd_w_s_end = fwd_mv_end[..., 0], fwd_mv_end[..., 1]

            # ---- Reverse (y -> u, lags 0..4): fast unconditional + slow excitation-gated ----
            qr_f = q_rev_c.float()
            psi_rev = (k_cv_lags_c.unsqueeze(3) * qr_f.unsqueeze(2)) * pm_f[..., None, None]
            qr_sq = qr_f.square().sum(dim=-1) * mm_slot_c.float().unsqueeze(-1)
            kr_sq = k_cv_lags_c.square().sum(dim=-1) * cv_mask_c.float().unsqueeze(-1)

            rev_num_f_seq, rev_num_f_end = _const_ema_seq_core(psi_rev, c_rev_num_f, gf_rev, ema_block_c)
            rev_sq_f_seq, rev_sq_f_end = _const_ema_seq_core(qr_sq, c_rev_sq_f, gf_rev, ema_block_c)
            rev_sk_f_seq, rev_sk_f_end = _const_ema_seq_core(kr_sq, c_rev_sk_f, gf_rev, ema_block_c)
            rev_w_f_seq, rev_w_f_end = _const_ema_seq_core(rev_fill_tap_c, c_rev_w_f, gf_rev, ema_block_c)

            g_rev_tap = g_exc_c.float().unsqueeze(-1).expand(B, lc, Ms, self.n_rev_lags)
            alpha_rev_s = (1.0 - gs_rev)[None, None, None, :] * g_rev_tap
            decay_rev_s = 1.0 - alpha_rev_s
            kr_sq_edge = kr_sq.unsqueeze(3).expand(B, lc, C, Ms, self.n_rev_lags) * pm_f[..., None]
            rev_pack_in = torch.cat((psi_rev, kr_sq_edge.unsqueeze(-1)), dim=-1) * alpha_rev_s[:, :, None, :, :, None]
            rev_pack_s0 = torch.cat((c_rev_num_s, c_rev_sk_s.unsqueeze(-1)), dim=-1)
            rev_pack_seq, rev_pack_end = _causal_gated_scan_core(
                decay_rev_s[:, :, None, :, :, None], rev_pack_in, rev_pack_s0, strict_pos_decay=True
            )
            rev_num_s_seq, rev_sk_s_seq = rev_pack_seq[..., :-1], rev_pack_seq[..., -1]
            rev_num_s_end, rev_sk_s_end = rev_pack_end[..., :-1], rev_pack_end[..., -1]
            rev_mv_in = torch.stack((qr_sq, torch.ones_like(qr_sq)), dim=-1) * alpha_rev_s.unsqueeze(-1)
            rev_mv_s0 = torch.stack((c_rev_sq_s, c_rev_w_s), dim=-1)
            rev_mv_seq, rev_mv_end = _causal_gated_scan_core(decay_rev_s.unsqueeze(-1), rev_mv_in, rev_mv_s0)
            rev_sq_s_seq, rev_w_s_seq = rev_mv_seq[..., 0], rev_mv_seq[..., 1]
            rev_sq_s_end, rev_w_s_end = rev_mv_end[..., 0], rev_mv_end[..., 1]

            # ---- Confidence-shrunk running cosine normalization + even energy confidence ----
            rho_fwd_f, p_ff = self._cosine_norm(
                fwd_num_f_seq, fwd_sq_f_seq.unsqueeze(3), fwd_sk_f_seq.unsqueeze(2), fwd_w_f_seq.unsqueeze(2), w_prior_f
            )
            rho_fwd_s, p_fs = self._cosine_norm(
                fwd_num_s_seq, fwd_sq_s_seq, fwd_sk_s_seq.unsqueeze(2), fwd_w_s_seq.unsqueeze(2), w_prior_s
            )
            rho_rev_f, p_rf = self._cosine_norm(
                rev_num_f_seq, rev_sq_f_seq.unsqueeze(2), rev_sk_f_seq.unsqueeze(3), rev_w_f_seq.unsqueeze(2), w_prior_f
            )
            rho_rev_s, p_rs = self._cosine_norm(
                rev_num_s_seq, rev_sq_s_seq.unsqueeze(2), rev_sk_s_seq, rev_w_s_seq.unsqueeze(2), w_prior_s
            )

            e_conf = torch.stack(
                (
                    torch.log1p(p_ff.mean(dim=-1) * 16.0),
                    torch.log1p(p_fs.mean(dim=-1) * 16.0),
                    torch.log1p(p_rf.mean(dim=-1) * 16.0),
                    torch.log1p(p_rs.mean(dim=-1) * 16.0),
                ),
                dim=-1,
            )

        e_cm_c, d_cv_c, z_pipe_c = self._finish_edge_pipe(
            rho_fwd_f, rho_fwd_s, rho_rev_f, rho_rev_s, e_conf,
            pair_prior_c, m_bins_c, cv_mask_c, mm_slot_c, w_slot_c, dt,
        )
        out: list[torch.Tensor] = [
            e_cm_c, d_cv_c,
            fwd_num_f_end, fwd_sq_f_end, fwd_sk_f_end, fwd_w_f_end,
            fwd_num_s_end, fwd_sq_s_end, fwd_sk_s_end, fwd_w_s_end,
            rev_num_f_end, rev_sq_f_end, rev_sk_f_end, rev_w_f_end,
            rev_num_s_end, rev_sq_s_end, rev_sk_s_end, rev_w_s_end,
        ]
        if emit_z:
            assert z_pipe_c is not None
            out.append(z_pipe_c)
        if emit_corr:
            out.extend((rho_fwd_f, rho_fwd_s, rho_rev_f, rho_rev_s))
        return tuple(out)

    def _forward_seq_chunk_base(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Pure-tensor compiled wrapper (`emit_z=False, emit_corr=False, ema_block=None`) for dynamic `chk=32/64` sharing."""
        return self._forward_seq_chunk(*tensors, ema_block_c=None, dt=tensors[0].dtype, emit_z=False, emit_corr=False)

    def _forward_seq_chunk_sel(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Pure-tensor compiled wrapper (`emit_z=True, emit_corr=False, ema_block=None`) for dynamic `chk=32/64` sharing."""
        return self._forward_seq_chunk(*tensors, ema_block_c=None, dt=tensors[0].dtype, emit_z=True, emit_corr=False)

    def forward_seq(
        self,
        h_cv: torch.Tensor,
        dh_cv: torch.Tensor,
        h_mv: torch.Tensor,
        dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: Optional[BiCausalEdgePipeState] = None,
        *,
        confirm_mask: Optional[torch.Tensor] = None,
        excitation_u: Optional[torch.Tensor] = None,
        ema_block: int = 128,
        return_sel_logits: bool = False,
        return_corr: bool = False,
        grad_ckpt: bool = False,
        ckpt_time_chunk: Optional[int] = None,
    ) -> tuple[Any, ...]:
        B, T, C, _ = h_cv.shape
        Ms, dev, dt = int(h_mv.shape[2]), h_cv.device, h_cv.dtype
        use_ckpt = bool(grad_ckpt) and torch.is_grad_enabled()
        emit_z = bool(return_sel_logits) and self.selective_graph
        emit_corr = bool(return_corr)
        comp_key = "seq_chunk_sel" if emit_z else "seq_chunk_base"
        can_comp_ep = (
            (comp_key in self._compiled_fns)
            and (not emit_corr)
            and (B >= self._compile_min_b)
            and (C >= 2)
            and (Ms >= 2)
            and (T >= 2)
        )
        use_chunked = use_ckpt or can_comp_ep

        q_fwd, k_mv, q_rev, k_cv, m_pipe, g_exc = self._proj_inputs(
            h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot, confirm_mask, excitation_u
        )

        st = self.init_state(B, C, Ms, dev, torch.float32) if state is None else state
        k_mv_pref = self._extract_prefix(st.k_mv_ring, st.ptr, st.filled, self.max_lag).to(dev, torch.float32)
        p_pref = self._extract_prefix(st.pipe_ring, st.ptr, st.filled, self.max_lag).to(dev, torch.float32)
        e_pref = self._extract_prefix(st.exc_ring, st.ptr, st.filled, self.max_lag).to(dev, torch.float32)
        k_cv_pref = self._extract_prefix(st.k_cv_ring, st.rev_ptr, st.rev_filled, self.max_rev_lag).to(dev, torch.float32)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            k_mv_pad = torch.cat((k_mv_pref, k_mv.float()), dim=1)
            p_pad = torch.cat((p_pref, m_pipe.float()), dim=1)
            exc_pair = torch.stack((g_exc.float(), mm_slot.float()), dim=-1)  # (B, T, Ms, 2)
            e_pad = torch.cat((e_pref, exc_pair), dim=1)
            k_cv_pad = torch.cat((k_cv_pref, k_cv.float()), dim=1) if self.max_rev_lag > 0 else k_cv.float()

            # Forward lag aggregations via exact FP32 conv1d (zero cumsum drift)
            k_bins = _agg_basis_seq(k_mv_pad, self._fwd_conv_w, T, self.max_lag)  # (B, T, Ms, n_fwd_taps, k_p)
            m_bins = _agg_basis_seq(p_pad, self._fwd_conv_w, T, self.max_lag).reshape(B, T, Ms, self.d_pipe)
            e_bins = _agg_basis_seq(e_pad, self._fwd_exc_conv_w, T, self.max_lag)  # (B, T, Ms, n_fwd_taps, 2)
            g_fwd_tap = (e_bins[..., 0] * mm_slot.float().unsqueeze(-1)).clamp(0.0, 1.0)
            fill_fwd_tap = (e_bins[..., 1] * mm_slot.float().unsqueeze(-1)).clamp(0.0, 1.0)

            # Reverse causal lag gather (lags 0..max_rev_lag)
            rev_slices = [
                k_cv_pad[:, self.max_rev_lag - lag : self.max_rev_lag + T - lag]
                for lag in self.rev_lags
            ]
            k_cv_lags = torch.stack(rev_slices, dim=3)  # (B, T, C, n_rev_lags, k_rev)
            t_ar = torch.arange(T, device=dev, dtype=torch.long)
            rev_fill_tap = (
                ((st.rev_filled + t_ar[:, None]) >= self._rev_lags_t[None, :]).to(torch.float32)[None, :, None, :]
                * mm_slot.float().unsqueeze(-1)
            )  # (B, T, Ms, n_rev_lags)

            gf_fwd, gs_fwd, gf_rev, gs_rev = self._gammas()
            w_prior_f = F.softplus(self.shrink_prior_raw[0].float())
            w_prior_s = F.softplus(self.shrink_prior_raw[1].float())

            # Pack final circular ring buffers for exact step/chunk continuation
            w_fwd = self.max_lag + 1
            k_mv_ring_n = torch.zeros(B, Ms, w_fwd, self.k_p, device=dev, dtype=torch.float32)
            pipe_ring_n = torch.zeros(B, Ms, w_fwd, self.k_pipe, device=dev, dtype=torch.float32)
            exc_ring_n = torch.zeros(B, Ms, w_fwd, 2, device=dev, dtype=torch.float32)
            k_mv_ring_n[:, :, : self.max_lag] = k_mv_pad[:, -self.max_lag :].permute(0, 2, 1, 3)
            pipe_ring_n[:, :, : self.max_lag] = p_pad[:, -self.max_lag :].permute(0, 2, 1, 3)
            exc_ring_n[:, :, : self.max_lag] = e_pad[:, -self.max_lag :].permute(0, 2, 1, 3)

            w_rev = self.max_rev_lag + 1
            k_cv_ring_n = torch.zeros(B, C, w_rev, self.k_rev, device=dev, dtype=torch.float32)
            if self.max_rev_lag > 0:
                k_cv_ring_n[:, :, : self.max_rev_lag] = k_cv_pad[:, -self.max_rev_lag :].permute(0, 2, 1, 3)

            if not use_chunked:
                pm_f = (cv_mask[..., :, None] * mm_slot[..., None, :]).float()

                # ---- Forward (u -> y): fast unconditional + slow excitation-gated ----
                qf_f = q_fwd.float()
                psi_fwd = (qf_f.unsqueeze(3) * k_bins.unsqueeze(2)) * pm_f[..., None, None]
                qf_sq = qf_f.square().sum(dim=-1) * cv_mask.float().unsqueeze(-1)  # (B, T, C, n_fwd_taps)
                kf_sq = k_bins.square().sum(dim=-1) * mm_slot.float().unsqueeze(-1)  # (B, T, Ms, n_fwd_taps)

                fwd_num_f_seq, fwd_num_f_end = _const_ema_seq(psi_fwd, st.fwd_num_f.to(dev), gf_fwd, ema_block=ema_block)
                fwd_sq_f_seq, fwd_sq_f_end = _const_ema_seq(qf_sq, st.fwd_sq_f.to(dev), gf_fwd, ema_block=ema_block)
                fwd_sk_f_seq, fwd_sk_f_end = _const_ema_seq(kf_sq, st.fwd_sk_f.to(dev), gf_fwd, ema_block=ema_block)
                fwd_w_f_seq, fwd_w_f_end = _const_ema_seq(fill_fwd_tap, st.fwd_w_f.to(dev), gf_fwd, ema_block=ema_block)

                alpha_fwd_s = (1.0 - gs_fwd)[None, None, None, :] * g_fwd_tap  # (B, T, Ms, n_fwd_taps)
                decay_fwd_s = 1.0 - alpha_fwd_s
                qf_sq_edge = qf_sq.unsqueeze(3).expand(B, T, C, Ms, self.n_fwd_taps) * pm_f[..., None]
                fwd_pack_in = torch.cat((psi_fwd, qf_sq_edge.unsqueeze(-1)), dim=-1) * alpha_fwd_s[:, :, None, :, :, None]
                fwd_pack_s0 = torch.cat((st.fwd_num_s.to(dev), st.fwd_sq_s.to(dev).unsqueeze(-1)), dim=-1)
                fwd_pack_seq, fwd_pack_end = _causal_gated_scan(
                    decay_fwd_s[:, :, None, :, :, None], fwd_pack_in, fwd_pack_s0
                )
                fwd_num_s_seq, fwd_sq_s_seq = fwd_pack_seq[..., :-1], fwd_pack_seq[..., -1]
                fwd_num_s_end, fwd_sq_s_end = fwd_pack_end[..., :-1], fwd_pack_end[..., -1]
                fwd_mv_in = torch.stack((kf_sq, torch.ones_like(kf_sq)), dim=-1) * alpha_fwd_s.unsqueeze(-1)
                fwd_mv_s0 = torch.stack((st.fwd_sk_s.to(dev), st.fwd_w_s.to(dev)), dim=-1)
                fwd_mv_seq, fwd_mv_end = _causal_gated_scan(decay_fwd_s.unsqueeze(-1), fwd_mv_in, fwd_mv_s0)
                fwd_sk_s_seq, fwd_w_s_seq = fwd_mv_seq[..., 0], fwd_mv_seq[..., 1]
                fwd_sk_s_end, fwd_w_s_end = fwd_mv_end[..., 0], fwd_mv_end[..., 1]

                # ---- Reverse (y -> u, lags 0..4): fast unconditional + slow excitation-gated ----
                qr_f = q_rev.float()
                psi_rev = (k_cv_lags.unsqueeze(3) * qr_f.unsqueeze(2)) * pm_f[..., None, None]
                qr_sq = qr_f.square().sum(dim=-1) * mm_slot.float().unsqueeze(-1)  # (B, T, Ms, n_rev_lags)
                kr_sq = k_cv_lags.square().sum(dim=-1) * cv_mask.float().unsqueeze(-1)  # (B, T, C, n_rev_lags)

                rev_num_f_seq, rev_num_f_end = _const_ema_seq(psi_rev, st.rev_num_f.to(dev), gf_rev, ema_block=ema_block)
                rev_sq_f_seq, rev_sq_f_end = _const_ema_seq(qr_sq, st.rev_sq_f.to(dev), gf_rev, ema_block=ema_block)
                rev_sk_f_seq, rev_sk_f_end = _const_ema_seq(kr_sq, st.rev_sk_f.to(dev), gf_rev, ema_block=ema_block)
                rev_w_f_seq, rev_w_f_end = _const_ema_seq(rev_fill_tap, st.rev_w_f.to(dev), gf_rev, ema_block=ema_block)

                g_rev_tap = g_exc.float().unsqueeze(-1).expand(B, T, Ms, self.n_rev_lags)
                alpha_rev_s = (1.0 - gs_rev)[None, None, None, :] * g_rev_tap  # (B, T, Ms, n_rev_lags)
                decay_rev_s = 1.0 - alpha_rev_s
                kr_sq_edge = kr_sq.unsqueeze(3).expand(B, T, C, Ms, self.n_rev_lags) * pm_f[..., None]
                rev_pack_in = torch.cat((psi_rev, kr_sq_edge.unsqueeze(-1)), dim=-1) * alpha_rev_s[:, :, None, :, :, None]
                rev_pack_s0 = torch.cat((st.rev_num_s.to(dev), st.rev_sk_s.to(dev).unsqueeze(-1)), dim=-1)
                rev_pack_seq, rev_pack_end = _causal_gated_scan(
                    decay_rev_s[:, :, None, :, :, None], rev_pack_in, rev_pack_s0
                )
                rev_num_s_seq, rev_sk_s_seq = rev_pack_seq[..., :-1], rev_pack_seq[..., -1]
                rev_num_s_end, rev_sk_s_end = rev_pack_end[..., :-1], rev_pack_end[..., -1]
                rev_mv_in = torch.stack((qr_sq, torch.ones_like(qr_sq)), dim=-1) * alpha_rev_s.unsqueeze(-1)
                rev_mv_s0 = torch.stack((st.rev_sq_s.to(dev), st.rev_w_s.to(dev)), dim=-1)
                rev_mv_seq, rev_mv_end = _causal_gated_scan(decay_rev_s.unsqueeze(-1), rev_mv_in, rev_mv_s0)
                rev_sq_s_seq, rev_w_s_seq = rev_mv_seq[..., 0], rev_mv_seq[..., 1]
                rev_sq_s_end, rev_w_s_end = rev_mv_end[..., 0], rev_mv_end[..., 1]

                # ---- Confidence-shrunk running cosine normalization + even energy confidence ----
                rho_fwd_f, p_ff = self._cosine_norm(
                    fwd_num_f_seq, fwd_sq_f_seq.unsqueeze(3), fwd_sk_f_seq.unsqueeze(2), fwd_w_f_seq.unsqueeze(2), w_prior_f
                )
                rho_fwd_s, p_fs = self._cosine_norm(
                    fwd_num_s_seq, fwd_sq_s_seq, fwd_sk_s_seq.unsqueeze(2), fwd_w_s_seq.unsqueeze(2), w_prior_s
                )
                rho_rev_f, p_rf = self._cosine_norm(
                    rev_num_f_seq, rev_sq_f_seq.unsqueeze(2), rev_sk_f_seq.unsqueeze(3), rev_w_f_seq.unsqueeze(2), w_prior_f
                )
                rho_rev_s, p_rs = self._cosine_norm(
                    rev_num_s_seq, rev_sq_s_seq.unsqueeze(2), rev_sk_s_seq, rev_w_s_seq.unsqueeze(2), w_prior_s
                )

                e_conf = torch.stack(
                    (
                        torch.log1p(p_ff.mean(dim=-1) * 16.0),
                        torch.log1p(p_fs.mean(dim=-1) * 16.0),
                        torch.log1p(p_rf.mean(dim=-1) * 16.0),
                        torch.log1p(p_rs.mean(dim=-1) * 16.0),
                    ),
                    dim=-1,
                )

        if not use_chunked:
            e_cm, delta_h_cv, z_pipe = self._finish_edge_pipe(
                rho_fwd_f, rho_fwd_s, rho_rev_f, rho_rev_s, e_conf,
                pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt,
            )
        else:
            comp_fn = self._compiled_fns.get(comp_key) if can_comp_ep else None
            default_chk = 32 if (C * Ms > 1200) else 64
            chunk_t = max(1, int(ckpt_time_chunk) if ckpt_time_chunk is not None else default_chk)
            init_carries = (
                st.fwd_num_f.to(dev).float(),
                st.fwd_sq_f.to(dev).float(),
                st.fwd_sk_f.to(dev).float(),
                st.fwd_w_f.to(dev).float(),
                st.fwd_num_s.to(dev).float(),
                st.fwd_sq_s.to(dev).float(),
                st.fwd_sk_s.to(dev).float(),
                st.fwd_w_s.to(dev).float(),
                st.rev_num_f.to(dev).float(),
                st.rev_sq_f.to(dev).float(),
                st.rev_sk_f.to(dev).float(),
                st.rev_w_f.to(dev).float(),
                st.rev_num_s.to(dev).float(),
                st.rev_sq_s.to(dev).float(),
                st.rev_sk_s.to(dev).float(),
                st.rev_w_s.to(dev).float(),
            )
            # Match chunk-0 carry `requires_grad` with chunk-1..N outputs under `torch.compile`
            # so Dynamo compiles `_forward_seq_chunk_{base,sel}` once instead of twice.
            if comp_fn is not None and torch.is_grad_enabled() and (q_fwd.requires_grad or gf_fwd.requires_grad):
                init_carries = tuple(
                    t if t.requires_grad else t.detach().requires_grad_(True) for t in init_carries
                )
            (
                fwd_num_f_end, fwd_sq_f_end, fwd_sk_f_end, fwd_w_f_end,
                fwd_num_s_end, fwd_sq_s_end, fwd_sk_s_end, fwd_w_s_end,
                rev_num_f_end, rev_sq_f_end, rev_sk_f_end, rev_w_f_end,
                rev_num_s_end, rev_sq_s_end, rev_sk_s_end, rev_w_s_end,
            ) = init_carries

            e_cm_chunks: list[torch.Tensor] = []
            d_cv_chunks: list[torch.Tensor] = []
            z_pipe_chunks: list[torch.Tensor] = []
            rho_ff_chunks: list[torch.Tensor] = []
            rho_fs_chunks: list[torch.Tensor] = []
            rho_rf_chunks: list[torch.Tensor] = []
            rho_rs_chunks: list[torch.Tensor] = []

            for s0 in range(0, T, chunk_t):
                s1 = min(s0 + chunk_t, T)
                lc_c = s1 - s0
                chunk_tensors = (
                    q_fwd[:, s0:s1],
                    k_bins[:, s0:s1],
                    m_bins[:, s0:s1],
                    g_fwd_tap[:, s0:s1],
                    fill_fwd_tap[:, s0:s1],
                    q_rev[:, s0:s1],
                    k_cv_lags[:, s0:s1],
                    rev_fill_tap[:, s0:s1],
                    g_exc[:, s0:s1],
                    pair_prior_slot[:, s0:s1],
                    cv_mask[:, s0:s1],
                    mm_slot[:, s0:s1],
                    w_slot[:, s0:s1],
                    gf_fwd,
                    gs_fwd,
                    gf_rev,
                    gs_rev,
                    w_prior_f,
                    w_prior_s,
                    fwd_num_f_end,
                    fwd_sq_f_end,
                    fwd_sk_f_end,
                    fwd_w_f_end,
                    fwd_num_s_end,
                    fwd_sq_s_end,
                    fwd_sk_s_end,
                    fwd_w_s_end,
                    rev_num_f_end,
                    rev_sq_f_end,
                    rev_sk_f_end,
                    rev_w_f_end,
                    rev_num_s_end,
                    rev_sq_s_end,
                    rev_sk_s_end,
                    rev_w_s_end,
                )
                use_comp_this = (comp_fn is not None) and (lc_c >= 2) and (lc_c <= int(ema_block))
                if use_ckpt:
                    if use_comp_this:
                        assert comp_fn is not None
                        res_c = torch.utils.checkpoint.checkpoint(comp_fn, *chunk_tensors, use_reentrant=False)
                    else:
                        ema_blk_c = max(1, min(int(ema_block), lc_c))
                        res_c = torch.utils.checkpoint.checkpoint(
                            self._forward_seq_chunk,
                            *chunk_tensors,
                            ema_blk_c,
                            dt,
                            emit_z,
                            emit_corr,
                            use_reentrant=False,
                        )
                else:
                    if use_comp_this:
                        assert comp_fn is not None
                        res_c = comp_fn(*chunk_tensors)
                    else:
                        ema_blk_c = max(1, min(int(ema_block), lc_c))
                        res_c = self._forward_seq_chunk(
                            *chunk_tensors, ema_blk_c, dt, emit_z, emit_corr
                        )
                e_cm_chunks.append(res_c[0])
                d_cv_chunks.append(res_c[1])
                (
                    fwd_num_f_end, fwd_sq_f_end, fwd_sk_f_end, fwd_w_f_end,
                    fwd_num_s_end, fwd_sq_s_end, fwd_sk_s_end, fwd_w_s_end,
                    rev_num_f_end, rev_sq_f_end, rev_sk_f_end, rev_w_f_end,
                    rev_num_s_end, rev_sq_s_end, rev_sk_s_end, rev_w_s_end,
                ) = res_c[2:18]
                idx = 18
                if emit_z:
                    z_pipe_chunks.append(res_c[idx])
                    idx += 1
                if emit_corr:
                    rho_ff_chunks.append(res_c[idx])
                    rho_fs_chunks.append(res_c[idx + 1])
                    rho_rf_chunks.append(res_c[idx + 2])
                    rho_rs_chunks.append(res_c[idx + 3])

            e_cm = e_cm_chunks[0] if len(e_cm_chunks) == 1 else torch.cat(e_cm_chunks, dim=1)
            delta_h_cv = d_cv_chunks[0] if len(d_cv_chunks) == 1 else torch.cat(d_cv_chunks, dim=1)
            z_pipe = (
                (z_pipe_chunks[0] if len(z_pipe_chunks) == 1 else torch.cat(z_pipe_chunks, dim=1))
                if emit_z
                else None
            )
            if emit_corr:
                rho_fwd_f = rho_ff_chunks[0] if len(rho_ff_chunks) == 1 else torch.cat(rho_ff_chunks, dim=1)
                rho_fwd_s = rho_fs_chunks[0] if len(rho_fs_chunks) == 1 else torch.cat(rho_fs_chunks, dim=1)
                rho_rev_f = rho_rf_chunks[0] if len(rho_rf_chunks) == 1 else torch.cat(rho_rf_chunks, dim=1)
                rho_rev_s = rho_rs_chunks[0] if len(rho_rs_chunks) == 1 else torch.cat(rho_rs_chunks, dim=1)
                g_rev_tap = g_exc.float().unsqueeze(-1).expand(B, T, Ms, self.n_rev_lags)
        next_state = BiCausalEdgePipeState(
            fwd_num_f=fwd_num_f_end,
            fwd_sq_f=fwd_sq_f_end,
            fwd_sk_f=fwd_sk_f_end,
            fwd_w_f=fwd_w_f_end,
            fwd_num_s=fwd_num_s_end,
            fwd_sq_s=fwd_sq_s_end,
            fwd_sk_s=fwd_sk_s_end,
            fwd_w_s=fwd_w_s_end,
            rev_num_f=rev_num_f_end,
            rev_sq_f=rev_sq_f_end,
            rev_sk_f=rev_sk_f_end,
            rev_w_f=rev_w_f_end,
            rev_num_s=rev_num_s_end,
            rev_sq_s=rev_sq_s_end,
            rev_sk_s=rev_sk_s_end,
            rev_w_s=rev_w_s_end,
            k_mv_ring=k_mv_ring_n,
            pipe_ring=pipe_ring_n,
            exc_ring=exc_ring_n,
            k_cv_ring=k_cv_ring_n,
            ptr=self.max_lag % w_fwd,
            filled=min(st.filled + T, self.max_lag),
            rev_ptr=self.max_rev_lag % w_rev,
            rev_filled=min(st.rev_filled + T, self.max_rev_lag),
        )
        corr_dict = (
            {
                "rho_fwd_fast": rho_fwd_f,
                "rho_fwd_slow": rho_fwd_s,
                "rho_rev_fast": rho_rev_f,
                "rho_rev_slow": rho_rev_s,
                "g_exc_fwd": g_fwd_tap,
                "g_exc_rev": g_rev_tap,
            }
            if return_corr
            else None
        )
        if return_sel_logits and return_corr:
            return e_cm, delta_h_cv, next_state, z_pipe, corr_dict
        if return_sel_logits:
            return e_cm, delta_h_cv, next_state, z_pipe
        if return_corr:
            return e_cm, delta_h_cv, next_state, corr_dict
        return e_cm, delta_h_cv, next_state

    def _step_ema_and_finish_core(
        self,
        q_fwd: torch.Tensor,
        q_rev: torch.Tensor,
        g_exc: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        k_bins: torch.Tensor,
        m_bins: torch.Tensor,
        g_fwd_tap: torch.Tensor,
        fill_fwd_tap: torch.Tensor,
        k_cv_lags: torch.Tensor,
        rev_fill_tap: torch.Tensor,
        fwd_num_f: torch.Tensor,
        fwd_sq_f: torch.Tensor,
        fwd_sk_f: torch.Tensor,
        fwd_w_f: torch.Tensor,
        fwd_num_s: torch.Tensor,
        fwd_sq_s: torch.Tensor,
        fwd_sk_s: torch.Tensor,
        fwd_w_s: torch.Tensor,
        rev_num_f: torch.Tensor,
        rev_sq_f: torch.Tensor,
        rev_sk_f: torch.Tensor,
        rev_w_f: torch.Tensor,
        rev_num_s: torch.Tensor,
        rev_sq_s: torch.Tensor,
        rev_sk_s: torch.Tensor,
        rev_w_s: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Pure-tensor single-tick EMA update + cosine normalization + `_finish_edge_pipe` (compile & CUDA-Graph safe)."""
        B, C = int(q_fwd.shape[0]), int(q_fwd.shape[1])
        Ms = int(q_rev.shape[1])
        dev, dt = q_fwd.device, q_fwd.dtype

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            gf_fwd, gs_fwd, gf_rev, gs_rev = self._gammas()
            w_prior_f = F.softplus(self.shrink_prior_raw[0].float())
            w_prior_s = F.softplus(self.shrink_prior_raw[1].float())
            pm_f = (cv_mask[:, :, None] * mm_slot[:, None, :]).float()

            # ---- Forward (u -> y) updates ----
            qf_f = q_fwd.float()
            psi_fwd = (qf_f.unsqueeze(2) * k_bins.unsqueeze(1)) * pm_f[..., None, None]
            qf_sq = qf_f.square().sum(dim=-1) * cv_mask.float().unsqueeze(-1)
            kf_sq = k_bins.square().sum(dim=-1) * mm_slot.float().unsqueeze(-1)

            gf_b = gf_fwd[None, None, :]
            fwd_num_f_n = gf_fwd[None, None, None, :, None] * fwd_num_f.float() + (1.0 - gf_fwd)[None, None, None, :, None] * psi_fwd
            fwd_sq_f_n = gf_b * fwd_sq_f.float() + (1.0 - gf_b) * qf_sq
            fwd_sk_f_n = gf_b * fwd_sk_f.float() + (1.0 - gf_b) * kf_sq
            fwd_w_f_n = gf_b * fwd_w_f.float() + (1.0 - gf_b) * fill_fwd_tap

            alpha_fwd_s = (1.0 - gs_fwd)[None, None, :] * g_fwd_tap
            decay_fwd_s = 1.0 - alpha_fwd_s
            qf_sq_edge = qf_sq.unsqueeze(2).expand(B, C, Ms, self.n_fwd_taps) * pm_f[..., None]
            fwd_num_s_n = decay_fwd_s[:, None, :, :, None] * fwd_num_s.float() + alpha_fwd_s[:, None, :, :, None] * psi_fwd
            fwd_sq_s_n = decay_fwd_s[:, None, :, :] * fwd_sq_s.float() + alpha_fwd_s[:, None, :, :] * qf_sq_edge
            fwd_sk_s_n = decay_fwd_s * fwd_sk_s.float() + alpha_fwd_s * kf_sq
            fwd_w_s_n = decay_fwd_s * fwd_w_s.float() + alpha_fwd_s

            # ---- Reverse (y -> u) updates ----
            qr_f = q_rev.float()
            psi_rev = (k_cv_lags.unsqueeze(2) * qr_f.unsqueeze(1)) * pm_f[..., None, None]
            qr_sq = qr_f.square().sum(dim=-1) * mm_slot.float().unsqueeze(-1)
            kr_sq = k_cv_lags.square().sum(dim=-1) * cv_mask.float().unsqueeze(-1)

            gr_b = gf_rev[None, None, :]
            rev_num_f_n = gf_rev[None, None, None, :, None] * rev_num_f.float() + (1.0 - gf_rev)[None, None, None, :, None] * psi_rev
            rev_sq_f_n = gr_b * rev_sq_f.float() + (1.0 - gr_b) * qr_sq
            rev_sk_f_n = gr_b * rev_sk_f.float() + (1.0 - gr_b) * kr_sq
            rev_w_f_n = gr_b * rev_w_f.float() + (1.0 - gr_b) * rev_fill_tap

            g_rev_tap = g_exc.float().unsqueeze(-1).expand(B, Ms, self.n_rev_lags)
            alpha_rev_s = (1.0 - gs_rev)[None, None, :] * g_rev_tap
            decay_rev_s = 1.0 - alpha_rev_s
            kr_sq_edge = kr_sq.unsqueeze(2).expand(B, C, Ms, self.n_rev_lags) * pm_f[..., None]
            rev_num_s_n = decay_rev_s[:, None, :, :, None] * rev_num_s.float() + alpha_rev_s[:, None, :, :, None] * psi_rev
            rev_sq_s_n = decay_rev_s * rev_sq_s.float() + alpha_rev_s * qr_sq
            rev_sk_s_n = decay_rev_s[:, None, :, :] * rev_sk_s.float() + alpha_rev_s[:, None, :, :] * kr_sq_edge
            rev_w_s_n = decay_rev_s * rev_w_s.float() + alpha_rev_s

            # ---- Confidence-shrunk running cosine normalization + even energy confidence ----
            rho_fwd_f, p_ff = self._cosine_norm(
                fwd_num_f_n, fwd_sq_f_n.unsqueeze(2), fwd_sk_f_n.unsqueeze(1), fwd_w_f_n.unsqueeze(1), w_prior_f
            )
            rho_fwd_s, p_fs = self._cosine_norm(
                fwd_num_s_n, fwd_sq_s_n, fwd_sk_s_n.unsqueeze(1), fwd_w_s_n.unsqueeze(1), w_prior_s
            )
            rho_rev_f, p_rf = self._cosine_norm(
                rev_num_f_n, rev_sq_f_n.unsqueeze(1), rev_sk_f_n.unsqueeze(2), rev_w_f_n.unsqueeze(1), w_prior_f
            )
            rho_rev_s, p_rs = self._cosine_norm(
                rev_num_s_n, rev_sq_s_n.unsqueeze(1), rev_sk_s_n, rev_w_s_n.unsqueeze(1), w_prior_s
            )

            e_conf = torch.stack(
                (
                    torch.log1p(p_ff.mean(dim=-1) * 16.0),
                    torch.log1p(p_fs.mean(dim=-1) * 16.0),
                    torch.log1p(p_rf.mean(dim=-1) * 16.0),
                    torch.log1p(p_rs.mean(dim=-1) * 16.0),
                ),
                dim=-1,
            )

        e_cm, delta_h_cv, _ = self._finish_edge_pipe(
            rho_fwd_f, rho_fwd_s, rho_rev_f, rho_rev_s, e_conf,
            pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt,
        )
        return (
            e_cm, delta_h_cv,
            fwd_num_f_n, fwd_sq_f_n, fwd_sk_f_n, fwd_w_f_n,
            fwd_num_s_n, fwd_sq_s_n, fwd_sk_s_n, fwd_w_s_n,
            rev_num_f_n, rev_sq_f_n, rev_sk_f_n, rev_w_f_n,
            rev_num_s_n, rev_sq_s_n, rev_sk_s_n, rev_w_s_n,
        )

    def _forward_step_core_inplace(
        self,
        h_cv: torch.Tensor,
        dh_cv: torch.Tensor,
        h_mv: torch.Tensor,
        dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        confirm_mask: Optional[torch.Tensor],
        excitation_u: Optional[torch.Tensor],
        fwd_num_f: torch.Tensor,
        fwd_sq_f: torch.Tensor,
        fwd_sk_f: torch.Tensor,
        fwd_w_f: torch.Tensor,
        fwd_num_s: torch.Tensor,
        fwd_sq_s: torch.Tensor,
        fwd_sk_s: torch.Tensor,
        fwd_w_s: torch.Tensor,
        rev_num_f: torch.Tensor,
        rev_sq_f: torch.Tensor,
        rev_sk_f: torch.Tensor,
        rev_w_f: torch.Tensor,
        rev_num_s: torch.Tensor,
        rev_sq_s: torch.Tensor,
        rev_sk_s: torch.Tensor,
        rev_w_s: torch.Tensor,
        k_mv_ring: torch.Tensor,
        pipe_ring: torch.Tensor,
        exc_ring: torch.Tensor,
        k_cv_ring: torch.Tensor,
        ptr_t: torch.Tensor,
        filled_t: torch.Tensor,
        rev_ptr_t: torch.Tensor,
        rev_filled_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-buffer tensor-cursor single-tick step (zero Python cursors, 100% CUDA-Graph capture safe)."""
        B, Ms, dev = int(h_cv.shape[0]), int(h_mv.shape[1]), h_cv.device
        q_fwd, k_mv, q_rev, k_cv, m_pipe, g_exc = self._proj_inputs(
            h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot, confirm_mask, excitation_u
        )
        w_rev = self.max_rev_lag + 1
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ptr_0 = ptr_t[0]
            rev_ptr_0 = rev_ptr_t[0]
            k_bins = _agg_basis_step(k_mv_ring, ptr_0, filled_t, self.max_lag, self._ar_lags, self._fwd_basis)
            m_bins = _agg_basis_step(pipe_ring, ptr_0, filled_t, self.max_lag, self._ar_lags, self._fwd_basis).reshape(
                B, Ms, self.d_pipe
            )
            e_bins = _agg_basis_step(exc_ring, ptr_0, filled_t, self.max_lag, self._ar_lags, self._fwd_exc_basis)
            g_fwd_tap = (e_bins[..., 0] * mm_slot.float().unsqueeze(-1)).clamp(0.0, 1.0)
            fill_fwd_tap = (e_bins[..., 1] * mm_slot.float().unsqueeze(-1)).clamp(0.0, 1.0)

            k_mv_ring.index_copy_(2, ptr_t, k_mv.to(k_mv_ring.dtype).unsqueeze(2))
            pipe_ring.index_copy_(2, ptr_t, m_pipe.to(pipe_ring.dtype).unsqueeze(2))
            exc_ring.index_copy_(
                2, ptr_t, torch.stack((g_exc.float(), mm_slot.float()), dim=-1).to(exc_ring.dtype).unsqueeze(2)
            )
            k_cv_ring.index_copy_(2, rev_ptr_t, k_cv.to(k_cv_ring.dtype).unsqueeze(2))

            rev_slots = torch.remainder(rev_ptr_0 - self._rev_lags_t, w_rev)
            rev_valid = (self._rev_lags_t <= rev_filled_t).to(torch.float32)
            k_cv_lags = k_cv_ring.index_select(2, rev_slots).float() * rev_valid[None, None, :, None]
            rev_fill_tap = rev_valid[None, None, :] * mm_slot.float().unsqueeze(-1)

        res = self._step_ema_and_finish_core(
            q_fwd, q_rev, g_exc, pair_prior_slot, cv_mask, mm_slot, w_slot,
            k_bins, m_bins, g_fwd_tap, fill_fwd_tap, k_cv_lags, rev_fill_tap,
            fwd_num_f, fwd_sq_f, fwd_sk_f, fwd_w_f,
            fwd_num_s, fwd_sq_s, fwd_sk_s, fwd_w_s,
            rev_num_f, rev_sq_f, rev_sk_f, rev_w_f,
            rev_num_s, rev_sq_s, rev_sk_s, rev_w_s,
        )
        e_cm, delta_h_cv = res[0], res[1]
        for dst, src in zip(
            (
                fwd_num_f, fwd_sq_f, fwd_sk_f, fwd_w_f,
                fwd_num_s, fwd_sq_s, fwd_sk_s, fwd_w_s,
                rev_num_f, rev_sq_f, rev_sk_f, rev_w_f,
                rev_num_s, rev_sq_s, rev_sk_s, rev_w_s,
            ),
            res[2:18],
        ):
            dst.copy_(src)
        return e_cm, delta_h_cv

    def step(
        self,
        h_cv: torch.Tensor,
        dh_cv: torch.Tensor,
        h_mv: torch.Tensor,
        dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: Optional[BiCausalEdgePipeState] = None,
        *,
        confirm_mask: Optional[torch.Tensor] = None,
        excitation_u: Optional[torch.Tensor] = None,
        inplace_state: bool = False,
        return_sel_logits: bool = False,
        return_corr: bool = False,
    ) -> tuple[Any, ...]:
        B, C, _ = h_cv.shape
        Ms, dev, dt = int(h_mv.shape[1]), h_cv.device, h_cv.dtype

        q_fwd, k_mv, q_rev, k_cv, m_pipe, g_exc = self._proj_inputs(
            h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot, confirm_mask, excitation_u
        )
        st = self.init_state(B, C, Ms, dev, torch.float32) if state is None else state
        w_fwd = self.max_lag + 1
        w_rev = self.max_rev_lag + 1
        eff_inplace = (
            bool(inplace_state)
            and (not torch.is_grad_enabled())
            and st.k_mv_ring.device == dev
            and st.pipe_ring.device == dev
            and st.exc_ring.device == dev
            and st.k_cv_ring.device == dev
        )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Forward lag reads BEFORE writing current step `t`
            k_bins = _agg_basis_step(st.k_mv_ring.to(dev), st.ptr, st.filled, self.max_lag, self._ar_lags, self._fwd_basis)
            m_bins = _agg_basis_step(st.pipe_ring.to(dev), st.ptr, st.filled, self.max_lag, self._ar_lags, self._fwd_basis).reshape(
                B, Ms, self.d_pipe
            )
            e_bins = _agg_basis_step(
                st.exc_ring.to(dev), st.ptr, st.filled, self.max_lag, self._ar_lags, self._fwd_exc_basis
            )  # (B, Ms, n_fwd_taps, 2)
            g_fwd_tap = (e_bins[..., 0] * mm_slot.float().unsqueeze(-1)).clamp(0.0, 1.0)
            fill_fwd_tap = (e_bins[..., 1] * mm_slot.float().unsqueeze(-1)).clamp(0.0, 1.0)

            if eff_inplace:
                k_mv_ring_n, pipe_ring_n, exc_ring_n, k_cv_ring_n = (
                    st.k_mv_ring, st.pipe_ring, st.exc_ring, st.k_cv_ring
                )
            else:
                k_mv_ring_n = st.k_mv_ring.to(dev).clone()
                pipe_ring_n = st.pipe_ring.to(dev).clone()
                exc_ring_n = st.exc_ring.to(dev).clone()
                k_cv_ring_n = st.k_cv_ring.to(dev).clone()

            k_mv_ring_n[:, :, st.ptr] = k_mv.to(k_mv_ring_n.dtype)
            pipe_ring_n[:, :, st.ptr] = m_pipe.to(pipe_ring_n.dtype)
            exc_ring_n[:, :, st.ptr] = torch.stack((g_exc.float(), mm_slot.float()), dim=-1).to(exc_ring_n.dtype)

            # Reverse ring writes current `k_cv(t)` BEFORE reading lags `0..max_rev_lag`
            k_cv_ring_n[:, :, st.rev_ptr] = k_cv.to(k_cv_ring_n.dtype)
            rev_slots = torch.remainder(st.rev_ptr - self._rev_lags_t, w_rev)
            rev_valid = (self._rev_lags_t <= st.rev_filled).to(torch.float32)
            k_cv_lags = k_cv_ring_n.index_select(2, rev_slots).float() * rev_valid[None, None, :, None]
            rev_fill_tap = rev_valid[None, None, :] * mm_slot.float().unsqueeze(-1)

        if (not return_sel_logits) and (not return_corr):
            can_comp_step = (
                ("step_ema_finish" in self._compiled_fns)
                and (B >= self._compile_min_b)
                and (C >= 2)
                and (Ms >= 2)
            )
            step_fn = (
                self._compiled_fns["step_ema_finish"]
                if can_comp_step
                else self._step_ema_and_finish_core
            )
            res = step_fn(
                q_fwd, q_rev, g_exc, pair_prior_slot, cv_mask, mm_slot, w_slot,
                k_bins, m_bins, g_fwd_tap, fill_fwd_tap, k_cv_lags, rev_fill_tap,
                st.fwd_num_f.to(dev), st.fwd_sq_f.to(dev), st.fwd_sk_f.to(dev), st.fwd_w_f.to(dev),
                st.fwd_num_s.to(dev), st.fwd_sq_s.to(dev), st.fwd_sk_s.to(dev), st.fwd_w_s.to(dev),
                st.rev_num_f.to(dev), st.rev_sq_f.to(dev), st.rev_sk_f.to(dev), st.rev_w_f.to(dev),
                st.rev_num_s.to(dev), st.rev_sq_s.to(dev), st.rev_sk_s.to(dev), st.rev_w_s.to(dev),
            )
            e_cm, delta_h_cv = res[0], res[1]
            (
                fwd_num_f_n, fwd_sq_f_n, fwd_sk_f_n, fwd_w_f_n,
                fwd_num_s_n, fwd_sq_s_n, fwd_sk_s_n, fwd_w_s_n,
                rev_num_f_n, rev_sq_f_n, rev_sk_f_n, rev_w_f_n,
                rev_num_s_n, rev_sq_s_n, rev_sk_s_n, rev_w_s_n,
            ) = res[2:18]
            next_state = BiCausalEdgePipeState(
                fwd_num_f=fwd_num_f_n,
                fwd_sq_f=fwd_sq_f_n,
                fwd_sk_f=fwd_sk_f_n,
                fwd_w_f=fwd_w_f_n,
                fwd_num_s=fwd_num_s_n,
                fwd_sq_s=fwd_sq_s_n,
                fwd_sk_s=fwd_sk_s_n,
                fwd_w_s=fwd_w_s_n,
                rev_num_f=rev_num_f_n,
                rev_sq_f=rev_sq_f_n,
                rev_sk_f=rev_sk_f_n,
                rev_w_f=rev_w_f_n,
                rev_num_s=rev_num_s_n,
                rev_sq_s=rev_sq_s_n,
                rev_sk_s=rev_sk_s_n,
                rev_w_s=rev_w_s_n,
                k_mv_ring=k_mv_ring_n,
                pipe_ring=pipe_ring_n,
                exc_ring=exc_ring_n,
                k_cv_ring=k_cv_ring_n,
                ptr=(st.ptr + 1) % w_fwd,
                filled=min(st.filled + 1, self.max_lag),
                rev_ptr=(st.rev_ptr + 1) % w_rev,
                rev_filled=min(st.rev_filled + 1, self.max_rev_lag),
            )
            return e_cm, delta_h_cv, next_state

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            gf_fwd, gs_fwd, gf_rev, gs_rev = self._gammas()
            w_prior_f = F.softplus(self.shrink_prior_raw[0].float())
            w_prior_s = F.softplus(self.shrink_prior_raw[1].float())
            pm_f = (cv_mask[:, :, None] * mm_slot[:, None, :]).float()

            # ---- Forward (u -> y) updates ----
            qf_f = q_fwd.float()
            psi_fwd = (qf_f.unsqueeze(2) * k_bins.unsqueeze(1)) * pm_f[..., None, None]
            qf_sq = qf_f.square().sum(dim=-1) * cv_mask.float().unsqueeze(-1)
            kf_sq = k_bins.square().sum(dim=-1) * mm_slot.float().unsqueeze(-1)

            gf_b = gf_fwd[None, None, :]
            fwd_num_f_n = gf_fwd[None, None, None, :, None] * st.fwd_num_f.to(dev).float() + (1.0 - gf_fwd)[None, None, None, :, None] * psi_fwd
            fwd_sq_f_n = gf_b * st.fwd_sq_f.to(dev).float() + (1.0 - gf_b) * qf_sq
            fwd_sk_f_n = gf_b * st.fwd_sk_f.to(dev).float() + (1.0 - gf_b) * kf_sq
            fwd_w_f_n = gf_b * st.fwd_w_f.to(dev).float() + (1.0 - gf_b) * fill_fwd_tap

            alpha_fwd_s = (1.0 - gs_fwd)[None, None, :] * g_fwd_tap  # (B, Ms, n_fwd_taps)
            decay_fwd_s = 1.0 - alpha_fwd_s
            qf_sq_edge = qf_sq.unsqueeze(2).expand(B, C, Ms, self.n_fwd_taps) * pm_f[..., None]
            fwd_num_s_n = decay_fwd_s[:, None, :, :, None] * st.fwd_num_s.to(dev).float() + alpha_fwd_s[:, None, :, :, None] * psi_fwd
            fwd_sq_s_n = decay_fwd_s[:, None, :, :] * st.fwd_sq_s.to(dev).float() + alpha_fwd_s[:, None, :, :] * qf_sq_edge
            fwd_sk_s_n = decay_fwd_s * st.fwd_sk_s.to(dev).float() + alpha_fwd_s * kf_sq
            fwd_w_s_n = decay_fwd_s * st.fwd_w_s.to(dev).float() + alpha_fwd_s

            # ---- Reverse (y -> u) updates ----
            qr_f = q_rev.float()
            psi_rev = (k_cv_lags.unsqueeze(2) * qr_f.unsqueeze(1)) * pm_f[..., None, None]
            qr_sq = qr_f.square().sum(dim=-1) * mm_slot.float().unsqueeze(-1)
            kr_sq = k_cv_lags.square().sum(dim=-1) * cv_mask.float().unsqueeze(-1)

            gr_b = gf_rev[None, None, :]
            rev_num_f_n = gf_rev[None, None, None, :, None] * st.rev_num_f.to(dev).float() + (1.0 - gf_rev)[None, None, None, :, None] * psi_rev
            rev_sq_f_n = gr_b * st.rev_sq_f.to(dev).float() + (1.0 - gr_b) * qr_sq
            rev_sk_f_n = gr_b * st.rev_sk_f.to(dev).float() + (1.0 - gr_b) * kr_sq
            rev_w_f_n = gr_b * st.rev_w_f.to(dev).float() + (1.0 - gr_b) * rev_fill_tap

            g_rev_tap = g_exc.float().unsqueeze(-1).expand(B, Ms, self.n_rev_lags)
            alpha_rev_s = (1.0 - gs_rev)[None, None, :] * g_rev_tap  # (B, Ms, n_rev_lags)
            decay_rev_s = 1.0 - alpha_rev_s
            kr_sq_edge = kr_sq.unsqueeze(2).expand(B, C, Ms, self.n_rev_lags) * pm_f[..., None]
            rev_num_s_n = decay_rev_s[:, None, :, :, None] * st.rev_num_s.to(dev).float() + alpha_rev_s[:, None, :, :, None] * psi_rev
            rev_sq_s_n = decay_rev_s * st.rev_sq_s.to(dev).float() + alpha_rev_s * qr_sq
            rev_sk_s_n = decay_rev_s[:, None, :, :] * st.rev_sk_s.to(dev).float() + alpha_rev_s[:, None, :, :] * kr_sq_edge
            rev_w_s_n = decay_rev_s * st.rev_w_s.to(dev).float() + alpha_rev_s

            # ---- Confidence-shrunk running cosine normalization + even energy confidence ----
            rho_fwd_f, p_ff = self._cosine_norm(
                fwd_num_f_n, fwd_sq_f_n.unsqueeze(2), fwd_sk_f_n.unsqueeze(1), fwd_w_f_n.unsqueeze(1), w_prior_f
            )
            rho_fwd_s, p_fs = self._cosine_norm(
                fwd_num_s_n, fwd_sq_s_n, fwd_sk_s_n.unsqueeze(1), fwd_w_s_n.unsqueeze(1), w_prior_s
            )
            rho_rev_f, p_rf = self._cosine_norm(
                rev_num_f_n, rev_sq_f_n.unsqueeze(1), rev_sk_f_n.unsqueeze(2), rev_w_f_n.unsqueeze(1), w_prior_f
            )
            rho_rev_s, p_rs = self._cosine_norm(
                rev_num_s_n, rev_sq_s_n.unsqueeze(1), rev_sk_s_n, rev_w_s_n.unsqueeze(1), w_prior_s
            )

            e_conf = torch.stack(
                (
                    torch.log1p(p_ff.mean(dim=-1) * 16.0),
                    torch.log1p(p_fs.mean(dim=-1) * 16.0),
                    torch.log1p(p_rf.mean(dim=-1) * 16.0),
                    torch.log1p(p_rs.mean(dim=-1) * 16.0),
                ),
                dim=-1,
            )

        e_cm, delta_h_cv, z_pipe = self._finish_edge_pipe(
            rho_fwd_f, rho_fwd_s, rho_rev_f, rho_rev_s, e_conf,
            pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt,
        )
        next_state = BiCausalEdgePipeState(
            fwd_num_f=fwd_num_f_n,
            fwd_sq_f=fwd_sq_f_n,
            fwd_sk_f=fwd_sk_f_n,
            fwd_w_f=fwd_w_f_n,
            fwd_num_s=fwd_num_s_n,
            fwd_sq_s=fwd_sq_s_n,
            fwd_sk_s=fwd_sk_s_n,
            fwd_w_s=fwd_w_s_n,
            rev_num_f=rev_num_f_n,
            rev_sq_f=rev_sq_f_n,
            rev_sk_f=rev_sk_f_n,
            rev_w_f=rev_w_f_n,
            rev_num_s=rev_num_s_n,
            rev_sq_s=rev_sq_s_n,
            rev_sk_s=rev_sk_s_n,
            rev_w_s=rev_w_s_n,
            k_mv_ring=k_mv_ring_n,
            pipe_ring=pipe_ring_n,
            exc_ring=exc_ring_n,
            k_cv_ring=k_cv_ring_n,
            ptr=(st.ptr + 1) % w_fwd,
            filled=min(st.filled + 1, self.max_lag),
            rev_ptr=(st.rev_ptr + 1) % w_rev,
            rev_filled=min(st.rev_filled + 1, self.max_rev_lag),
        )
        corr_dict = (
            {
                "rho_fwd_fast": rho_fwd_f,
                "rho_fwd_slow": rho_fwd_s,
                "rho_rev_fast": rho_rev_f,
                "rho_rev_slow": rho_rev_s,
                "g_exc_fwd": g_fwd_tap,
                "g_exc_rev": g_rev_tap,
            }
            if return_corr
            else None
        )
        if return_sel_logits and return_corr:
            return e_cm, delta_h_cv, next_state, z_pipe, corr_dict
        if return_sel_logits:
            return e_cm, delta_h_cv, next_state, z_pipe
        if return_corr:
            return e_cm, delta_h_cv, next_state, corr_dict
        return e_cm, delta_h_cv, next_state

    # Drop-in alias matching `GaplessEdgePipeM6.forward_step`
    forward_step = step


class BiCausalEdgePipeBridge(nn.Module):
    """Optional zero-init additive residual bridge (`~0.37M` params on flagship `d_ch=1536, d_edge=320`).

    Wraps a compact bottleneck `BiCausalNormEdgePipe` with zero-initialized output projections so
    existing `M6Policy` checkpoints warm-start with exact `0.0` Step-0 output delta while preserving
    exact `forward_seq == step` parity and exact `Z_2^C x Z_2^Ms` mirror equivariance.
    """

    def __init__(
        self,
        cfg: Optional[M6Config] = None,
        *,
        d_ch: Optional[int] = None,
        d_edge: Optional[int] = None,
        mf_dim: Optional[int] = None,
        d_bottleneck: int = 64,
        d_edge_bridge: int = 96,
        k_per_bin: int = 2,
        k_rev: int = 2,
        k_pipe: int = 4,
        max_lag: Optional[int] = None,
        haar_min_width: int = 4,
        rev_lags: tuple[int, ...] = DEFAULT_REV_LAGS,
        fast_gamma: Optional[float] = None,
        slow_gamma: Optional[float] = None,
        selective_graph: Optional[bool] = None,
        edge_gate_mode: Optional[str] = None,
        edge_prior_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch if d_ch is not None else (cfg.d_ch if cfg is not None else 320))
        self.d_edge = int(d_edge if d_edge is not None else (cfg.d_edge if cfg is not None else 96))
        self.d_edge_odd = self.d_edge // 2
        self.d_edge_even = self.d_edge - self.d_edge_odd
        self.d_bottleneck = int(min(d_bottleneck, self.d_ch))
        d_eb = int(min(d_edge_bridge, self.d_edge))
        if d_eb % 2 != 0:
            d_eb = max(2, d_eb - 1)
        self.d_edge_bridge = d_eb

        # Bias-free odd bottleneck down-projections preserve exact CV/MV sign equivariance
        self.cv_down = nn.Linear(self.d_ch, self.d_bottleneck, bias=False)
        self.mv_down = nn.Linear(self.d_ch, self.d_bottleneck, bias=False)
        self.core = BiCausalNormEdgePipe(
            cfg=cfg,
            d_ch=self.d_bottleneck,
            d_edge=self.d_edge_bridge,
            mf_dim=mf_dim,
            k_per_bin=k_per_bin,
            k_rev=k_rev,
            k_pipe=k_pipe,
            max_lag=max_lag,
            haar_min_width=haar_min_width,
            rev_lags=rev_lags,
            fast_gamma=fast_gamma,
            slow_gamma=slow_gamma,
            selective_graph=selective_graph,
            edge_gate_mode=edge_gate_mode,
            edge_prior_mode=edge_prior_mode,
            include_pipe=True,
            pipe_hidden_dim=self.d_bottleneck,
            zero_init_out=False,
        )
        # Zero-init equivariant up-projections -> exact 0.0 residual at Step-0 warm-start
        self.edge_up_odd = nn.Linear(self.core.d_edge_odd, self.d_edge_odd, bias=False)
        self.edge_up_even = nn.Linear(self.core.d_edge_even, self.d_edge_even, bias=True)
        self.pipe_up = nn.Linear(self.d_bottleneck, self.d_ch, bias=False)
        nn.init.zeros_(self.edge_up_odd.weight)
        nn.init.zeros_(self.edge_up_even.weight)
        nn.init.zeros_(self.edge_up_even.bias)
        nn.init.zeros_(self.pipe_up.weight)

    def init_state(
        self,
        B: int,
        C: int,
        M_slots: int,
        device: Union[str, torch.device],
        dtype: torch.dtype = torch.float32,
    ) -> BiCausalEdgePipeState:
        return self.core.init_state(B, C, M_slots, device, dtype)

    def _project_up(
        self,
        e_sub: torch.Tensor,
        d_cv_sub: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        base_e_cm: Optional[torch.Tensor],
        base_delta_h_cv: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pm = (cv_mask[..., :, None] * mm_slot[..., None, :]).to(e_sub.dtype)[..., None]
        d_odd = self.edge_up_odd(e_sub[..., : self.core.d_edge_odd]) * pm
        d_even = self.edge_up_even(e_sub[..., self.core.d_edge_odd :]) * pm
        delta_e = torch.cat((d_odd, d_even), dim=-1)
        delta_h = self.pipe_up(d_cv_sub) * cv_mask[..., None].to(d_cv_sub.dtype)
        out_e = (base_e_cm + delta_e) if base_e_cm is not None else delta_e
        out_h = (base_delta_h_cv + delta_h) if base_delta_h_cv is not None else delta_h
        return out_e, out_h

    def forward_seq(
        self,
        h_cv: torch.Tensor,
        dh_cv: torch.Tensor,
        h_mv: torch.Tensor,
        dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: Optional[BiCausalEdgePipeState] = None,
        *,
        base_e_cm: Optional[torch.Tensor] = None,
        base_delta_h_cv: Optional[torch.Tensor] = None,
        confirm_mask: Optional[torch.Tensor] = None,
        excitation_u: Optional[torch.Tensor] = None,
        ema_block: int = 128,
        grad_ckpt: bool = False,
        ckpt_time_chunk: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, BiCausalEdgePipeState]:
        e_sub, d_cv_sub, next_st = self.core.forward_seq(
            self.cv_down(h_cv),
            self.cv_down(dh_cv),
            self.mv_down(h_mv),
            self.mv_down(dh_mv),
            mv_feat_slot,
            pair_prior_slot,
            cv_mask,
            mm_slot,
            w_slot,
            state,
            confirm_mask=confirm_mask,
            excitation_u=excitation_u,
            ema_block=ema_block,
            grad_ckpt=grad_ckpt,
            ckpt_time_chunk=ckpt_time_chunk,
        )
        if bool(grad_ckpt) and torch.is_grad_enabled():
            T = int(e_sub.shape[1])
            chunk_t = max(1, int(ckpt_time_chunk))
            if T <= chunk_t:
                out_e, out_h = torch.utils.checkpoint.checkpoint(
                    self._project_up,
                    e_sub,
                    d_cv_sub,
                    cv_mask,
                    mm_slot,
                    base_e_cm,
                    base_delta_h_cv,
                    use_reentrant=False,
                )
            else:
                e_chunks: list[torch.Tensor] = []
                h_chunks: list[torch.Tensor] = []
                for s0 in range(0, T, chunk_t):
                    s1 = min(s0 + chunk_t, T)
                    ec, hc = torch.utils.checkpoint.checkpoint(
                        self._project_up,
                        e_sub[:, s0:s1],
                        d_cv_sub[:, s0:s1],
                        cv_mask[:, s0:s1],
                        mm_slot[:, s0:s1],
                        base_e_cm[:, s0:s1] if base_e_cm is not None else None,
                        base_delta_h_cv[:, s0:s1] if base_delta_h_cv is not None else None,
                        use_reentrant=False,
                    )
                    e_chunks.append(ec)
                    h_chunks.append(hc)
                out_e = torch.cat(e_chunks, dim=1)
                out_h = torch.cat(h_chunks, dim=1)
        else:
            out_e, out_h = self._project_up(e_sub, d_cv_sub, cv_mask, mm_slot, base_e_cm, base_delta_h_cv)
        return out_e, out_h, next_st

    def step(
        self,
        h_cv: torch.Tensor,
        dh_cv: torch.Tensor,
        h_mv: torch.Tensor,
        dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: Optional[BiCausalEdgePipeState] = None,
        *,
        base_e_cm: Optional[torch.Tensor] = None,
        base_delta_h_cv: Optional[torch.Tensor] = None,
        confirm_mask: Optional[torch.Tensor] = None,
        excitation_u: Optional[torch.Tensor] = None,
        inplace_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, BiCausalEdgePipeState]:
        e_sub, d_cv_sub, next_st = self.core.step(
            self.cv_down(h_cv),
            self.cv_down(dh_cv),
            self.mv_down(h_mv),
            self.mv_down(dh_mv),
            mv_feat_slot,
            pair_prior_slot,
            cv_mask,
            mm_slot,
            w_slot,
            state,
            confirm_mask=confirm_mask,
            excitation_u=excitation_u,
            inplace_state=inplace_state,
        )
        out_e, out_h = self._project_up(e_sub, d_cv_sub, cv_mask, mm_slot, base_e_cm, base_delta_h_cv)
        return out_e, out_h, next_st

    forward_step = step


def compute_raw_bicausal_corr_seq(
    dy: torch.Tensor,
    du: torch.Tensor,
    *,
    max_lag: int = 128,
    lag_bins: Optional[tuple[tuple[int, int], ...]] = None,
    haar_min_width: int = 4,
    rev_lags: tuple[int, ...] = DEFAULT_REV_LAGS,
    slow_gamma: float = 0.985,
    exc_scale: float = 10.0,
    shrink_prior: float = 0.15,
    confirm_mask: Optional[torch.Tensor] = None,
    cos_eps: float = 1e-5,
) -> dict[str, torch.Tensor]:
    """Parameter-free confidence-shrunk cosine-normalized forward+Haar & reverse correlation on `(dy, du)`.

    Uses the exact same orthonormal `1/sqrt(w)` + Haar lag basis, reverse ring (`0..4`), excitation-gated
    associative scan, and confidence-shrunk cosine normalization as `BiCausalNormEdgePipe` (100% FP32).

    Args:
        dy: `(B, T, C)` CV innovations.
        du: `(B, T, M)` MV innovations.
    Returns:
        dict with `rho_fwd_slow (B, T, C, M, n_fwd_taps)`, `rho_rev_slow (B, T, C, M, n_rev_lags)`,
        `raw_mean_ema (B, T, C, M, n_bins)` (legacy `1/width` unnormalized EMA baseline),
        `g_exc_fwd`, and `g_exc_rev`.
    """
    B, T, C = dy.shape
    M = int(du.shape[2])
    dev = dy.device
    bins = resolve_lag_bins(DEFAULT_LAG_BINS_M2 if lag_bins is None else lag_bins, max_lag=max_lag)
    ml = max(hi for _, hi in bins)
    fwd_basis, fwd_exc_basis, _ = build_haar_lag_basis(bins, ml, haar_min_width=haar_min_width)
    fwd_basis = fwd_basis.to(dev)
    fwd_exc_basis = fwd_exc_basis.to(dev)
    fwd_conv_w = fwd_basis.flip(0).transpose(0, 1).unsqueeze(1).contiguous()
    fwd_exc_conv_w = fwd_exc_basis.flip(0).transpose(0, 1).unsqueeze(1).contiguous()

    # Legacy 1/width mean basis for direct baseline comparison
    mean_basis = torch.zeros(ml, len(bins), device=dev, dtype=torch.float32)
    for bi, (lo, hi) in enumerate(bins):
        mean_basis[lo - 1 : hi, bi] = 1.0 / float(hi - lo + 1)
    mean_conv_w = mean_basis.flip(0).transpose(0, 1).unsqueeze(1).contiguous()

    rev_clean = tuple(sorted({int(l) for l in rev_lags}))
    max_rl = max(rev_clean)
    n_fwd = int(fwd_basis.shape[1])
    n_rev = len(rev_clean)
    wp = max(1e-4, float(shrink_prior))

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        dy_f = dy.float()
        du_f = du.float()
        r_sq = (float(exc_scale) * du_f.abs()).square()
        g_exc = r_sq / (1.0 + r_sq)
        if confirm_mask is not None:
            g_exc = g_exc * confirm_mask.float().clamp(0.0, 1.0)

        du_pad = torch.cat((torch.zeros(B, ml, M, 1, device=dev), du_f.unsqueeze(-1)), dim=1)
        e_pad = torch.cat((torch.zeros(B, ml, M, 1, device=dev), g_exc.unsqueeze(-1)), dim=1)
        u_bins = _agg_basis_seq(du_pad, fwd_conv_w, T, ml).squeeze(-1)  # (B, T, M, n_fwd)
        u_mean_bins = _agg_basis_seq(du_pad, mean_conv_w, T, ml).squeeze(-1)  # (B, T, M, n_bins)
        g_fwd = _agg_basis_seq(e_pad, fwd_exc_conv_w, T, ml).squeeze(-1).clamp(0.0, 1.0)  # (B, T, M, n_fwd)

        # Forward excitation-gated confidence-shrunk cosine correlation
        alpha_f = (1.0 - float(slow_gamma)) * g_fwd  # (B, T, M, n_fwd)
        decay_f = 1.0 - alpha_f
        psi_f = dy_f[:, :, :, None, None] * u_bins[:, :, None, :, :]  # (B, T, C, M, n_fwd)
        y2_f = dy_f.square()[:, :, :, None, None].expand(B, T, C, M, n_fwd)
        u2_f = u_bins.square()
        pack_in = torch.stack((psi_f, y2_f), dim=-1) * alpha_f[:, :, None, :, :, None]
        pack_seq, _ = _causal_gated_scan(
            decay_f[:, :, None, :, :, None], pack_in, torch.zeros(B, C, M, n_fwd, 2, device=dev)
        )
        num_f, sy_f = pack_seq[..., 0], pack_seq[..., 1]
        mv_f_in = torch.stack((u2_f, torch.ones_like(u2_f)), dim=-1) * alpha_f.unsqueeze(-1)
        mv_f_seq, _ = _causal_gated_scan(decay_f.unsqueeze(-1), mv_f_in, torch.zeros(B, M, n_fwd, 2, device=dev))
        su_f, wf = mv_f_seq[..., 0], mv_f_seq[..., 1]
        shrink_f = wf / (wf + wp)
        rho_fwd = (num_f / torch.sqrt((sy_f * su_f[:, :, None, :, :]).clamp_min(0.0) + (cos_eps * cos_eps))) * shrink_f[:, :, None, :, :]

        # Legacy 1/width unnormalized unconditional EMA baseline
        psi_legacy = dy_f[:, :, :, None, None] * u_mean_bins[:, :, None, :, :]
        gam_leg = torch.full((len(bins),), float(slow_gamma), device=dev, dtype=torch.float32)
        raw_mean_ema, _ = _const_ema_seq(psi_legacy, torch.zeros(B, C, M, len(bins), device=dev), gam_leg)

        # Reverse causal lags (0..max_rl)
        dy_pad = torch.cat((torch.zeros(B, max_rl, C, device=dev), dy_f), dim=1) if max_rl > 0 else dy_f
        y_rev_lags = torch.stack(
            [dy_pad[:, max_rl - lag : max_rl + T - lag] for lag in rev_clean], dim=3
        )  # (B, T, C, n_rev)
        g_rev = g_exc.unsqueeze(-1).expand(B, T, M, n_rev)
        alpha_r = (1.0 - float(slow_gamma)) * g_rev
        decay_r = 1.0 - alpha_r
        psi_r = y_rev_lags[:, :, :, None, :] * du_f[:, :, None, :, None]  # (B, T, C, M, n_rev)
        y2_r = y_rev_lags.square()[:, :, :, None, :].expand(B, T, C, M, n_rev)
        u2_r = du_f.square().unsqueeze(-1).expand(B, T, M, n_rev)
        pack_r_in = torch.stack((psi_r, y2_r), dim=-1) * alpha_r[:, :, None, :, :, None]
        pack_r_seq, _ = _causal_gated_scan(
            decay_r[:, :, None, :, :, None], pack_r_in, torch.zeros(B, C, M, n_rev, 2, device=dev)
        )
        num_r, sy_r = pack_r_seq[..., 0], pack_r_seq[..., 1]
        mv_r_in = torch.stack((u2_r, torch.ones_like(u2_r)), dim=-1) * alpha_r.unsqueeze(-1)
        mv_r_seq, _ = _causal_gated_scan(decay_r.unsqueeze(-1), mv_r_in, torch.zeros(B, M, n_rev, 2, device=dev))
        su_r, wr = mv_r_seq[..., 0], mv_r_seq[..., 1]
        shrink_r = wr / (wr + wp)
        rho_rev = (num_r / torch.sqrt((su_r[:, :, None, :, :] * sy_r).clamp_min(0.0) + (cos_eps * cos_eps))) * shrink_r[:, :, None, :, :]

    return {
        "rho_fwd_slow": rho_fwd,
        "rho_rev_slow": rho_rev,
        "raw_mean_ema": raw_mean_ema,
        "g_exc_fwd": g_fwd,
        "g_exc_rev": g_rev,
    }


__all__ = [
    "DEFAULT_COS_EPS",
    "DEFAULT_INNOV_NORM_FLOOR",
    "DEFAULT_ODD_NORM_FLOOR",
    "DEFAULT_REV_LAGS",
    "VALID_EDGE_PRIOR_MODES",
    "BiCausalEdgePipeBridge",
    "BiCausalEdgePipeState",
    "BiCausalNormEdgePipe",
    "apply_edge_prior_logit",
    "build_haar_lag_basis",
    "compute_raw_bicausal_corr_seq",
    "migrate_legacy_softor_sel_priors",
    "set_policy_edge_prior_mode",
]
