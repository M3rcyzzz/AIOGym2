"""AIO M.5 Pure-Neural Universal APC Architecture (`M5Policy`) + Train-Only Aux/Critic Modules.

Solves all 6 empirically proven bottlenecks of AIO M.4 (`DirectPolicy`):
  1. Consumes versioned `aio.m5.obs_contract/v2` (`ObsV2Step`) preserving true zone stiffness,
     smooth `symlog`, causal `is_flat` frozen-sensor scores, and `act_slip` valve health.
  2. Gapless 15-bin (`1..128`) persistent dual-EMA + quadratic excitation-gated pair memory
     correlating BOTH `dy` (self-regulating) AND `d2y` (integrating) with lagged `du` bins,
     completely eliminating `t=128..255` amnesia and lag>64 blind spots.
  3. Per-tick O(1) `CascadedMultiScaleMemory` (`tau = 2, 8, 32`) + shared 1-layer per-channel
     `GRUCell` + per-tick learned in-flight MV pipeline injection into CVs (zero refresh blind spots).
  4. Pure-neural MIMO decorrelation via `NeuralMVGram` (`MV x MV` co-movement EMA) + Pairformer
     `AxialPairMix` blocks + optional 128-tick patched Temporal/Spatial Transformer.
  5. Scale-invariant multi-head softmax CV<->MV routing (Log-N temperature + RMSNorm) + plant-wide
     max/mean alarm + 2-step pure-neural action refinement + smooth learned amplitude brake (NO hard
     `deadband=0.10` paralysis!) + bounded per-MV `log_std` (`sigma in [0.15, 0.35]`).
  6. Cleanly separable train-only `M5AuxSysIDHeads` & `M5PrivilegedCritic` that are 100% stripped
     at checkpoint export (`export_deploy_state_dict`) so deployed `M5Policy` has ZERO aux/critic
     weights and ZERO privileged inputs.

Constitutional deployment guarantees:
  - 100% pure neural network forward pass at deploy: ZERO PID, ZERO Smith predictor, ZERO analytical
    gain matrix, ZERO online QP/MPC/RLS solver.
  - ZERO references to `ProcessBatch`, `SimState`, `ExternalPlantSpec`, `price`, or `work_order`.
  - Exact `S_C x S_M` permutation equivariance (zero channel index embeddings).
  - ZERO `.item()`, `.nonzero()`, `.cpu()`, or `.tolist()` in forward; Blackwell G4 BF16 &
    `torch.compile` friendly; exact `< 1e-5` (FP32) step-vs-sequence replay parity.
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from aio.m4.obs_v2 import F_CV_V2, F_MV_V2, F_PRIOR_V2, ObsV2Step, symlog
from aio.m4.temporal_v5 import (
    LEARNED_PAIR_K,
    LEARNED_PAIR_SUMMARY_DIM,
    IntentWorkingMemory,
    LearnedBasisPoolEncoder,
    LearnedGatedPairMemory,
    LearnedPairState,
    SharedGatedLinearRecurrence,
    intent_memory_dim,
)

# Gapless 15-bin log-spaced causal lag partition covering EVERY integer lag 1..128 (zero blind gaps!).
W_PIPE: int = 128
LAG_BINS_V5: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 6),
    (7, 8),
    (9, 12),
    (13, 16),
    (17, 24),
    (25, 32),
    (33, 48),
    (49, 64),
    (65, 84),
    (85, 106),
    (107, 128),
)
N_LAG_BINS: int = len(LAG_BINS_V5)  # 15

# Raw pair belief feature width:
#   fast_corr (30) + slow_corr (30) + excit_corr (30) + excit_gain (30) + excit_conf (15) = 135
_PAIR_STAT_DIM: int = 4 * (2 * N_LAG_BINS) + N_LAG_BINS  # 135
_HIST_TOKEN_DIM: int = max(F_CV_V2, F_MV_V2)  # 25
_URG_FEAT_DIM: int = 8  # err_eff, viol_lo, viol_hi, dy_innov, d2y_innov, is_flat, log_stiff, cv_weight

# Named model tiers:
#   (d_ch, d_edge, n_temp, n_space, n_axial, heads, d_gram, n_refine)
M5_SIZES: dict[str, tuple[int, int, int, int, int, int, int, int]] = {
    "tiny": (104, 48, 1, 1, 2, 4, 16, 2),
    "small": (272, 128, 2, 2, 2, 8, 32, 2),
    "medium": (448, 192, 3, 3, 2, 7, 32, 2),
    "large": (640, 256, 4, 4, 2, 10, 48, 2),
    "xl100m": (1024, 192, 3, 3, 2, 16, 32, 2),
}

_FORBIDDEN_DEPLOY_FRAGMENTS: tuple[str, ...] = (
    "aux_heads",
    "critic",
    "privileged",
    "sysid",
)

# Guard CUDA 16-bit gridDim.y / gridDim.z limit (65,535) in SDPA / batched attention kernels.
# Chunking triggers ONLY when effective batch exceeds _SDPA_MAX_BATCH (zero overhead otherwise).
_SDPA_MAX_BATCH: int = 32768
_MS_SCAN_CHUNK_SIZE: int = 32
# L2-friendly edge chunking thresholds for large `(B, C, M)` batches (e.g. `48x20` search/rollout).
# Small batches (`12x5`, `24x10`, low-B `48x20`) stay single-kernel with zero loop overhead.
_EDGE_POOL_CHUNK_EDGES: int = 32768
_EDGE_INIT_MAX_EDGES: int = 65536
_EDGE_INIT_CHUNK_EDGES: int = 32768


def _autocast_device_type(device: torch.device) -> str:
    return device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"


def _linear_fp32(mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Execute tiny logit / scalar / 1-D projections in FP32 to prevent 7-bit BF16 quantization drift.

    If weights were explicitly cast to a lower precision (e.g. `.bfloat16()`), falls back seamlessly.
    """
    if mod.weight.dtype == torch.float32:
        ac_type = _autocast_device_type(x.device)
        if torch.is_autocast_enabled(ac_type):
            with torch.autocast(ac_type, enabled=False):
                return F.linear(x.float(), mod.weight, mod.bias)
        return F.linear(x.float(), mod.weight, mod.bias)
    return mod(x.to(mod.weight.dtype)).float()


def lag_to_bin_index(lag: int) -> int:
    """Map an integer dead-time lag `1..128` to its 0-indexed gapless bin in `0..14`."""
    lv = max(1, min(W_PIPE, int(lag)))
    for idx, (lo, hi) in enumerate(LAG_BINS_V5):
        if lo <= lv <= hi:
            return idx
    return N_LAG_BINS - 1


def _build_lag_bin_matrix() -> torch.Tensor:
    """Build `(W_PIPE, N_LAG_BINS)` variance-normalized (`1/sqrt(width)`) lag-bin projection."""
    mat = torch.zeros((W_PIPE, N_LAG_BINS), dtype=torch.float32)
    for bi, (lo, hi) in enumerate(LAG_BINS_V5):
        width = float(hi - lo + 1)
        mat[lo - 1 : hi, bi] = 1.0 / math.sqrt(width)
    return mat


class RMSNorm(nn.Module):
    """Lightweight FP32-safe Root-Mean-Square normalization (torch.compile & BF16 friendly)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (xf * inv) * self.weight.float()
        # Preserve FP32 under autocast (FP32 weights) so downstream SiLU/residuals avoid 7-bit BF16
        # quantization while nn.Linear GEMMs still execute on BF16 Tensor Cores; if weights were
        # explicitly cast (e.g. `.bfloat16()`), match input dtype.
        return out if self.weight.dtype == torch.float32 else out.to(x.dtype)


class RunningStandardize(nn.Module):
    """Mask-aware running zero-mean / variance-floored standardization (frozen constant buffers in .eval())."""

    def __init__(
        self,
        dim: int,
        *,
        scale_inv_sqrt: bool = False,
        momentum: float = 0.002,
        eps: float = 1e-4,
        min_var: float = 1.0,
        isotropic: bool = False,
    ) -> None:
        super().__init__()
        self.dim: int = int(dim)
        self.scale_inv_sqrt: bool = bool(scale_inv_sqrt)
        self.momentum: float = float(momentum)
        self.eps: float = float(eps)
        self.min_var: float = float(min_var)
        self.isotropic: bool = bool(isotropic)
        self.freeze_stats: bool = False
        self.register_buffer("running_mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("inited", torch.tensor(False, dtype=torch.bool))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        xf = x.float()
        do_upd = self.training and (not self.freeze_stats) and (xf.numel() > 0)
        bm: Optional[torch.Tensor] = None
        bv: Optional[torch.Tensor] = None
        has_valid: Optional[torch.Tensor] = None
        first_init: Optional[torch.Tensor] = None
        if do_upd:
            with torch.no_grad():
                red_dims = tuple(range(xf.ndim - 1))
                if mask is not None:
                    mf = (mask.to(device=xf.device) > 0.5).float().unsqueeze(-1)
                    cnt = mf.sum(dim=red_dims)
                    has_valid = cnt.reshape(()) > 0.5
                    cnt_s = cnt.clamp_min(1.0)
                    bm = (xf * mf).sum(dim=red_dims) / cnt_s
                    bv = ((xf - bm).pow(2) * mf).sum(dim=red_dims) / cnt_s
                else:
                    has_valid = torch.tensor(True, device=xf.device, dtype=torch.bool)
                    bm = xf.mean(dim=red_dims)
                    bv = (xf - bm).pow(2).mean(dim=red_dims)
                bv = bv.clamp_min(self.eps)
                first_init = (~self.inited) & has_valid
                self.running_mean.copy_(torch.where(first_init, bm, self.running_mean))
                self.running_var.copy_(torch.where(first_init, bv, self.running_var))
                self.inited.copy_(self.inited | has_valid)
            mean_use = self.running_mean.detach().clone()
            var_use = self.running_var.detach().clone()
        else:
            mean_use = self.running_mean
            var_use = self.running_var

        var_floor = max(self.min_var, self.eps)
        if self.isotropic:
            denom = torch.sqrt(var_use.mean().clamp_min(var_floor))
        else:
            denom = torch.sqrt(var_use.clamp_min(var_floor))
        y = (xf - mean_use) / denom
        if self.scale_inv_sqrt:
            y = y / math.sqrt(float(self.dim))

        if do_upd and bm is not None and bv is not None and has_valid is not None and first_init is not None:
            with torch.no_grad():
                upd = (~first_init) & has_valid
                m_f = self.momentum
                self.running_mean.copy_(torch.where(upd, (1.0 - m_f) * self.running_mean + m_f * bm, self.running_mean))
                self.running_var.copy_(torch.where(upd, (1.0 - m_f) * self.running_var + m_f * bv, self.running_var))
        return y.to(x.dtype)


@dataclass(frozen=True)
class M5Config:
    """Immutable architectural configuration for AIO M.5 (`M5Policy`)."""

    size: str = "small"
    window: int = 128
    patch: int = 8
    refresh: int = 8
    deadband: float = 0.0
    sigma_min: float = 0.15
    sigma_max: float = 0.35
    use_temporal_transformer: bool = True
    gamma_fast: float = 0.88
    gamma_slow: float = 0.988
    excit_alpha: float = 0.015
    excit_ref: float = 0.15
    grad_ckpt: bool = False
    n_refine_steps: Optional[int] = None
    temporal_mode: Literal["gru_ms", "gated_linear"] = "gru_ms"
    pair_mem_mode: Literal["fixed_stats", "learned_gated"] = "fixed_stats"
    use_intent_memory: bool = False
    clean_readout: bool = False

    def __post_init__(self) -> None:
        if self.size not in M5_SIZES:
            raise ValueError(f"Unsupported size={self.size!r}; expected one of {tuple(M5_SIZES)}")
        if not isinstance(self.window, int) or isinstance(self.window, bool) or self.window < 16:
            raise ValueError(f"window must be int >= 16, got {self.window!r}")
        if not isinstance(self.patch, int) or isinstance(self.patch, bool) or self.patch < 1 or self.window % self.patch != 0:
            raise ValueError(f"patch must divide window={self.window}, got {self.patch!r}")
        if not isinstance(self.refresh, int) or isinstance(self.refresh, bool) or self.refresh < 1:
            raise ValueError(f"refresh must be int >= 1, got {self.refresh!r}")
        if not (math.isfinite(self.deadband) and 0.0 <= self.deadband < 0.8):
            raise ValueError(f"deadband must be in [0, 0.8), got {self.deadband!r}")
        if not (0.01 <= self.sigma_min < self.sigma_max <= 1.0):
            raise ValueError(f"Expected 0.01 <= sigma_min < sigma_max <= 1.0, got ({self.sigma_min}, {self.sigma_max})")
        if not (0.0 < self.gamma_fast < 1.0 and 0.0 < self.gamma_slow < 1.0):
            raise ValueError(f"gamma_fast/gamma_slow must be in (0, 1), got ({self.gamma_fast}, {self.gamma_slow})")
        if not (0.0 < self.excit_alpha <= 0.5 and self.excit_ref > 0.0):
            raise ValueError(f"Invalid excit params ({self.excit_alpha}, {self.excit_ref})")
        if not isinstance(self.clean_readout, bool):
            raise ValueError(f"clean_readout must be bool, got {self.clean_readout!r}")
        if self.n_refine_steps is not None:
            min_ref = 0 if self.clean_readout else 1
            if not isinstance(self.n_refine_steps, int) or isinstance(self.n_refine_steps, bool) or self.n_refine_steps < min_ref:
                raise ValueError(f"n_refine_steps must be None or int >= {min_ref}, got {self.n_refine_steps!r}")
        if self.temporal_mode not in ("gru_ms", "gated_linear"):
            raise ValueError(f"Unsupported temporal_mode={self.temporal_mode!r}; expected 'gru_ms' or 'gated_linear'")
        if self.pair_mem_mode not in ("fixed_stats", "learned_gated"):
            raise ValueError(f"Unsupported pair_mem_mode={self.pair_mem_mode!r}; expected 'fixed_stats' or 'learned_gated'")
        if not isinstance(self.use_intent_memory, bool):
            raise ValueError(f"use_intent_memory must be bool, got {self.use_intent_memory!r}")

    @property
    def dims(self) -> tuple[int, int, int, int, int, int, int, int]:
        d_ch, d_edge, n_temp, n_space, n_axial, heads, d_gram, n_ref = M5_SIZES[self.size]
        if self.n_refine_steps is None:
            eff_ref = 0 if self.clean_readout else n_ref
        else:
            eff_ref = self.n_refine_steps
        return d_ch, d_edge, n_temp, n_space, n_axial, heads, d_gram, eff_ref

    @property
    def d_ch(self) -> int:
        return self.dims[0]

    @property
    def d_edge(self) -> int:
        return self.dims[1]

    @property
    def d_gram(self) -> int:
        return self.dims[6]

    @property
    def d_int(self) -> int:
        return intent_memory_dim(self.d_ch)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Union[Mapping[str, Any], M5Config]) -> M5Config:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping or M5Config, got {type(data).__name__}")
        raw_nr = data.get("n_refine_steps", None)
        return cls(
            size=str(data.get("size", cls.size)),
            window=int(data.get("window", cls.window)),
            patch=int(data.get("patch", cls.patch)),
            refresh=int(data.get("refresh", cls.refresh)),
            deadband=float(data.get("deadband", cls.deadband)),
            sigma_min=float(data.get("sigma_min", cls.sigma_min)),
            sigma_max=float(data.get("sigma_max", cls.sigma_max)),
            use_temporal_transformer=bool(data.get("use_temporal_transformer", cls.use_temporal_transformer)),
            gamma_fast=float(data.get("gamma_fast", cls.gamma_fast)),
            gamma_slow=float(data.get("gamma_slow", cls.gamma_slow)),
            excit_alpha=float(data.get("excit_alpha", cls.excit_alpha)),
            excit_ref=float(data.get("excit_ref", cls.excit_ref)),
            grad_ckpt=bool(data.get("grad_ckpt", cls.grad_ckpt)),
            n_refine_steps=None if raw_nr is None else int(raw_nr),
            temporal_mode=str(data.get("temporal_mode", cls.temporal_mode)),  # type: ignore[arg-type]
            pair_mem_mode=str(data.get("pair_mem_mode", cls.pair_mem_mode)),  # type: ignore[arg-type]
            use_intent_memory=bool(data.get("use_intent_memory", cls.use_intent_memory)),
            clean_readout=bool(data.get("clean_readout", cls.clean_readout)),
        )


class _EdgeC2MReduce(torch.autograd.Function):
    """Memory-optimal CV->MV weighted edge reduction avoiding `(B, S, L, C, M, H, dh)` autograd bloat.

    Computes `out[b, s, l, m, h, d] = sum_c x[b, s, l, c, h, d] * e[b, s, c, m, h, d] * w[b, s, l, c, m, h]`
    strictly in FP32 accumulation (eliminating 7-bit BF16 reduction drift across `C=12..48` before RMSNorm!)
    while saving ONLY compact `(x, e, w)` for backward (`8x-14x` lower VRAM on `24x10` & `48x20`!) and
    avoiding `torch.empty` + copy overhead on `L == 1` rollout ticks.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, e, w)
        b, s, l_len, _c, h_cnt, dh = x.shape
        if l_len == 1:
            return (
                (x[:, :, 0, :, None].float() * e.float()) * w[:, :, 0].float().unsqueeze(-1)
            ).sum(dim=2).unsqueeze(2)
        m = e.shape[3]
        out = torch.empty((b, s, l_len, m, h_cnt, dh), device=x.device, dtype=torch.float32)
        ef = e.float()
        for li in range(l_len):
            out[:, :, li] = ((x[:, :, li, :, None].float() * ef) * w[:, :, li].float().unsqueeze(-1)).sum(dim=2)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        x, e, w = ctx.saved_tensors
        l_len = x.shape[2]
        need_x, need_e, need_w = ctx.needs_input_grad
        ef = e.float()
        if l_len == 1:
            go_0 = grad_out[:, :, 0].float()
            x_0 = x[:, :, 0].float()
            w_0 = w[:, :, 0].float().unsqueeze(-1)
            gx = ((go_0[:, :, None] * ef) * w_0).sum(dim=3).to(x.dtype).unsqueeze(2) if need_x else None
            if need_e or need_w:
                gx_prod = go_0[:, :, None] * x_0[:, :, :, None]
                ge = (gx_prod * w_0).to(e.dtype) if need_e else None
                gw = (gx_prod * ef).sum(dim=-1).to(w.dtype).unsqueeze(2) if need_w else None
            else:
                ge, gw = None, None
            return gx, ge, gw
        gx = torch.empty_like(x) if need_x else None
        ge = torch.zeros_like(e, dtype=torch.float32) if need_e else None
        gw = torch.empty_like(w) if need_w else None
        for li in range(l_len):
            go_l = grad_out[:, :, li].float()          # (B, S, M, H, dh)
            x_l = x[:, :, li].float()                  # (B, S, C, H, dh)
            w_l = w[:, :, li].float().unsqueeze(-1)    # (B, S, C, M, H, 1)
            if need_x and gx is not None:
                gx[:, :, li] = ((go_l[:, :, None] * ef) * w_l).sum(dim=3).to(x.dtype)
            if need_e or need_w:
                gx_prod = go_l[:, :, None] * x_l[:, :, :, None]  # (B, S, C, M, H, dh)
                if need_e and ge is not None:
                    ge.add_(gx_prod * w_l)
                if need_w and gw is not None:
                    gw[:, :, li] = (gx_prod * ef).sum(dim=-1).to(w.dtype)
        return gx, (ge.to(e.dtype) if (need_e and ge is not None) else None), gw


class _EdgeM2CReduce(torch.autograd.Function):
    """Memory-optimal MV->CV weighted edge reduction avoiding `(B, S, L, C, M, H, dh)` autograd bloat.

    Computes `out[b, s, l, c, h, d] = sum_m x[b, s, l, m, h, d] * e[b, s, c, m, h, d] * w[b, s, l, c, m, h]`
    strictly in FP32 accumulation while saving ONLY compact `(x, e, w)` for backward.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, e, w)
        b, s, l_len, _m, h_cnt, dh = x.shape
        if l_len == 1:
            return (
                (x[:, :, 0, None, :].float() * e.float()) * w[:, :, 0].float().unsqueeze(-1)
            ).sum(dim=3).unsqueeze(2)
        c = e.shape[2]
        out = torch.empty((b, s, l_len, c, h_cnt, dh), device=x.device, dtype=torch.float32)
        ef = e.float()
        for li in range(l_len):
            out[:, :, li] = ((x[:, :, li, None, :].float() * ef) * w[:, :, li].float().unsqueeze(-1)).sum(dim=3)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        x, e, w = ctx.saved_tensors
        l_len = x.shape[2]
        need_x, need_e, need_w = ctx.needs_input_grad
        ef = e.float()
        if l_len == 1:
            go_0 = grad_out[:, :, 0].float()
            x_0 = x[:, :, 0].float()
            w_0 = w[:, :, 0].float().unsqueeze(-1)
            gx = ((go_0[:, :, :, None] * ef) * w_0).sum(dim=2).to(x.dtype).unsqueeze(2) if need_x else None
            if need_e or need_w:
                gx_prod = go_0[:, :, :, None] * x_0[:, :, None, :]
                ge = (gx_prod * w_0).to(e.dtype) if need_e else None
                gw = (gx_prod * ef).sum(dim=-1).to(w.dtype).unsqueeze(2) if need_w else None
            else:
                ge, gw = None, None
            return gx, ge, gw
        gx = torch.empty_like(x) if need_x else None
        ge = torch.zeros_like(e, dtype=torch.float32) if need_e else None
        gw = torch.empty_like(w) if need_w else None
        for li in range(l_len):
            go_l = grad_out[:, :, li].float()          # (B, S, C, H, dh)
            x_l = x[:, :, li].float()                  # (B, S, M, H, dh)
            w_l = w[:, :, li].float().unsqueeze(-1)    # (B, S, C, M, H, 1)
            if need_x and gx is not None:
                gx[:, :, li] = ((go_l[:, :, :, None] * ef) * w_l).sum(dim=2).to(x.dtype)
            if need_e or need_w:
                gx_prod = go_l[:, :, :, None] * x_l[:, :, None, :]  # (B, S, C, M, H, dh)
                if need_e and ge is not None:
                    ge.add_(gx_prod * w_l)
                if need_w and gw is not None:
                    gw[:, :, li] = (gx_prod * ef).sum(dim=-1).to(w.dtype)
        return gx, (ge.to(e.dtype) if (need_e and ge is not None) else None), gw


def _edge_c2m_reduce(x: torch.Tensor, e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Fast-path CV->MV weighted edge reduction (bypasses autograd.Function on `no_grad` `L == 1` rollout ticks)."""
    if (not torch.is_grad_enabled()) and x.shape[2] == 1:
        return ((x[:, :, 0, :, None].float() * e.float()) * w[:, :, 0].float().unsqueeze(-1)).sum(dim=2).unsqueeze(2)
    return _EdgeC2MReduce.apply(x, e, w)


def _edge_m2c_reduce(x: torch.Tensor, e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Fast-path MV->CV weighted edge reduction (bypasses autograd.Function on `no_grad` `L == 1` rollout ticks)."""
    if (not torch.is_grad_enabled()) and x.shape[2] == 1:
        return ((x[:, :, 0, None, :].float() * e.float()) * w[:, :, 0].float().unsqueeze(-1)).sum(dim=3).unsqueeze(2)
    return _EdgeM2CReduce.apply(x, e, w)


@dataclass
class _RefineEdgeCache:
    """Precomputed refresh-segment edge projections for one `ActionRefinementStep`."""

    m2c_att_e: torch.Tensor   # (B, S, C, M, H)
    m2c_val_e: torch.Tensor   # (B, S, C, M, H, dh)  (post-tanh)
    c2m_att_e: torch.Tensor   # (B, S, C, M, H)
    c2m_val_e: torch.Tensor   # (B, S, C, M, H, dh)  (post-tanh)

    def clone(self) -> _RefineEdgeCache:
        return _RefineEdgeCache(
            m2c_att_e=self.m2c_att_e.clone(),
            m2c_val_e=self.m2c_val_e.clone(),
            c2m_att_e=self.c2m_att_e.clone(),
            c2m_val_e=self.c2m_val_e.clone(),
        )

    def detach(self) -> _RefineEdgeCache:
        return _RefineEdgeCache(
            m2c_att_e=self.m2c_att_e.detach(),
            m2c_val_e=self.m2c_val_e.detach(),
            c2m_att_e=self.c2m_att_e.detach(),
            c2m_val_e=self.c2m_val_e.detach(),
        )

    def slice_segments(self, sl: slice) -> _RefineEdgeCache:
        return _RefineEdgeCache(
            m2c_att_e=self.m2c_att_e[:, sl],
            m2c_val_e=self.m2c_val_e[:, sl],
            c2m_att_e=self.c2m_att_e[:, sl],
            c2m_val_e=self.c2m_val_e[:, sl],
        )


@dataclass
class _EdgeReadoutCache:
    """Precomputed refresh-segment edge projections shared across all `L <= refresh` sub-ticks."""

    pipe_w: torch.Tensor      # (B, S, C, M, pipe_k, N_LAG_BINS)
    pipe_v_e: torch.Tensor    # (B, S, C, M, H, dh)
    pipe_att_e: torch.Tensor  # (B, S, C, M, H)
    c2m_att_e: torch.Tensor   # (B, S, C, M, H)
    c2m_val_e: torch.Tensor   # (B, S, C, M, H, dh)  (post-tanh)
    dv_att_e: torch.Tensor    # (B, S, C, M, H)
    dv_val_e: torch.Tensor    # (B, S, C, M, H, dh)  (post-tanh)
    refine: tuple[_RefineEdgeCache, ...]

    def clone(self) -> _EdgeReadoutCache:
        return _EdgeReadoutCache(
            pipe_w=self.pipe_w.clone(),
            pipe_v_e=self.pipe_v_e.clone(),
            pipe_att_e=self.pipe_att_e.clone(),
            c2m_att_e=self.c2m_att_e.clone(),
            c2m_val_e=self.c2m_val_e.clone(),
            dv_att_e=self.dv_att_e.clone(),
            dv_val_e=self.dv_val_e.clone(),
            refine=tuple(r.clone() for r in self.refine),
        )

    def detach(self) -> _EdgeReadoutCache:
        return _EdgeReadoutCache(
            pipe_w=self.pipe_w.detach(),
            pipe_v_e=self.pipe_v_e.detach(),
            pipe_att_e=self.pipe_att_e.detach(),
            c2m_att_e=self.c2m_att_e.detach(),
            c2m_val_e=self.c2m_val_e.detach(),
            dv_att_e=self.dv_att_e.detach(),
            dv_val_e=self.dv_val_e.detach(),
            refine=tuple(r.detach() for r in self.refine),
        )

    def slice_segments(self, sl: slice) -> _EdgeReadoutCache:
        return _EdgeReadoutCache(
            pipe_w=self.pipe_w[:, sl],
            pipe_v_e=self.pipe_v_e[:, sl],
            pipe_att_e=self.pipe_att_e[:, sl],
            c2m_att_e=self.c2m_att_e[:, sl],
            c2m_val_e=self.c2m_val_e[:, sl],
            dv_att_e=self.dv_att_e[:, sl],
            dv_val_e=self.dv_val_e[:, sl],
            refine=tuple(r.slice_segments(sl) for r in self.refine),
        )

    def to_flat_tensors(self) -> tuple[torch.Tensor, ...]:
        items: list[torch.Tensor] = [
            self.pipe_w,
            self.pipe_v_e,
            self.pipe_att_e,
            self.c2m_att_e,
            self.c2m_val_e,
            self.dv_att_e,
            self.dv_val_e,
        ]
        for r in self.refine:
            items.extend((r.m2c_att_e, r.m2c_val_e, r.c2m_att_e, r.c2m_val_e))
        return tuple(items)

    @classmethod
    def from_flat_tensors(cls, flat: tuple[torch.Tensor, ...], n_refine: int) -> _EdgeReadoutCache:
        refine: list[_RefineEdgeCache] = []
        idx = 7
        for _ in range(n_refine):
            refine.append(
                _RefineEdgeCache(
                    m2c_att_e=flat[idx],
                    m2c_val_e=flat[idx + 1],
                    c2m_att_e=flat[idx + 2],
                    c2m_val_e=flat[idx + 3],
                )
            )
            idx += 4
        return cls(
            pipe_w=flat[0],
            pipe_v_e=flat[1],
            pipe_att_e=flat[2],
            c2m_att_e=flat[3],
            c2m_val_e=flat[4],
            dv_att_e=flat[5],
            dv_val_e=flat[6],
            refine=tuple(refine),
        )


    def to(
        self,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        non_blocking: bool = False,
    ) -> _EdgeReadoutCache:
        if device is None and dtype is None:
            return self
        flat = tuple(t.to(device=device, dtype=dtype, non_blocking=non_blocking) for t in self.to_flat_tensors())
        return _EdgeReadoutCache.from_flat_tensors(flat, len(self.refine))

    def repeat_interleave(self, repeats: int, dim: int = 0) -> _EdgeReadoutCache:
        flat = tuple(t.repeat_interleave(repeats, dim=dim).clone() for t in self.to_flat_tensors())
        return _EdgeReadoutCache.from_flat_tensors(flat, len(self.refine))

    def index_select(self, indices: torch.Tensor, dim: int = 0) -> _EdgeReadoutCache:
        idx_l = indices.to(dtype=torch.long)
        flat = tuple(t.index_select(dim, idx_l.to(device=t.device)) for t in self.to_flat_tensors())
        return _EdgeReadoutCache.from_flat_tensors(flat, len(self.refine))

    def slice_batch(self, sl: Union[slice, torch.Tensor, Sequence[int]]) -> _EdgeReadoutCache:
        if isinstance(sl, torch.Tensor):
            return self.index_select(sl, dim=0)
        if isinstance(sl, (list, tuple)):
            return self.index_select(torch.as_tensor(sl, dtype=torch.long), dim=0)
        flat = tuple(t[sl] for t in self.to_flat_tensors())
        return _EdgeReadoutCache.from_flat_tensors(flat, len(self.refine))

    @classmethod
    def cat_batch(cls, caches: Sequence[_EdgeReadoutCache], dim: int = 0) -> _EdgeReadoutCache:
        if not caches:
            raise ValueError("_EdgeReadoutCache.cat_batch requires at least one cache")
        n_ref = len(caches[0].refine)
        if any(len(c.refine) != n_ref for c in caches):
            raise ValueError("_EdgeReadoutCache.cat_batch mismatched refine depth across caches")
        flats = [c.to_flat_tensors() for c in caches]
        cat_flat = tuple(torch.cat([fl[i] for fl in flats], dim=dim) for i in range(len(flats[0])))
        return cls.from_flat_tensors(cat_flat, n_ref)


@dataclass
class M5State:
    """Persistent causal memory state for `M5Policy` (O(1) per-tick update, zero CPU sync)."""

    tick: int
    has_ctx: bool
    du_ring: torch.Tensor          # (B, M, W_PIPE) FP32, index 0 = lag 1 (t-1), index 127 = lag 128
    # Gapless 15-bin persistent dual-EMA + excitation-gated pair belief (2 = [dy, d2y])
    pair_fast: torch.Tensor        # (B, C, M, 2, 15) FP32
    u2_fast: torch.Tensor          # (B, M, 15) FP32
    y2_fast: torch.Tensor          # (B, C, 2) FP32
    pair_slow: torch.Tensor        # (B, C, M, 2, 15) FP32
    u2_slow: torch.Tensor          # (B, M, 15) FP32
    y2_slow: torch.Tensor          # (B, C, 2) FP32
    pair_excit: torch.Tensor       # (B, C, M, 2, 15) FP32
    u2_excit: torch.Tensor         # (B, M, 15) FP32
    y2_excit: torch.Tensor         # (B, C, 2) FP32
    excit_count: torch.Tensor      # (B, M, 15) FP32 cumulative MV excitation energy
    # NeuralMVGram (MV x MV co-movement EMA)
    gram_fast: torch.Tensor        # (B, M, M) FP32
    gram_slow: torch.Tensor        # (B, M, M) FP32
    gram_excit: torch.Tensor       # (B, M, M) FP32
    gram_u2_fast: torch.Tensor     # (B, M) FP32
    gram_u2_slow: torch.Tensor     # (B, M) FP32
    gram_u2_excit: torch.Tensor    # (B, M) FP32
    # Continuous per-tick multi-scale memory (tau = 2, 8, 32) & per-channel GRU hidden state
    ms_e1: torch.Tensor            # (B, C + M, 3, d_ms) FP32
    ms_e2: torch.Tensor            # (B, C + M, 3, d_ms) FP32
    gru_h: torch.Tensor            # (B, C + M, d_ch) FP32
    # Recent patched temporal history buffer (oldest -> newest)
    hist_ring: Optional[torch.Tensor]  # (B, C + M, window, _HIST_TOKEN_DIM) FP32 or None
    # Cached refresh-cadence context & decorrelated edge belief
    cached_edge: torch.Tensor      # (B, C, M, d_edge) FP32
    cached_ctx_cv: torch.Tensor    # (B, C, d_ch) FP32
    cached_ctx_mv: torch.Tensor    # (B, M, d_ch) FP32
    # Optional precomputed edge readout projections for fast ticks (lazily recomputed if None)
    cached_edge_proj: Optional[_EdgeReadoutCache] = None
    # Opt-in #584 Pillar 1 state fields (strictly None in default gru_ms + fixed_stats mode)
    glr_h: Optional[torch.Tensor] = None
    learned_pair_state: Optional[LearnedPairState] = None
    # Opt-in M.5 V4.3 Pillar 1 per-MV closed-loop intent working memory ((B, M, d_int) FP32 or None)
    intent_h: Optional[torch.Tensor] = None
    # True ONLY if produced by a non-continuable cache replay lacking terminal pair/gram state
    pair_state_stale: bool = False
    # Opt-in lazy circular hist_ring staging buffer (zero DRAM copy on non-refresh ticks; None/0 when idle)
    _hist_stage: Optional[torch.Tensor] = None  # (B, C + M, cap, _HIST_TOKEN_DIM) FP32 or None
    _hist_stage_len: int = 0

    def __post_init__(self) -> None:
        self._hist_stage_ver: int = (
            int(self._hist_stage._version) if self._hist_stage is not None else -1
        )

    def flush_hist_ring(self) -> M5State:
        """Materialize any pending lazy-staged tokens into `hist_ring` in one `torch.cat` (bit-exact)."""
        k = int(self._hist_stage_len)
        if k <= 0:
            if self._hist_stage is None:
                return self
            return replace(self, _hist_stage=None, _hist_stage_len=0)
        if self.hist_ring is None or self._hist_stage is None:
            raise ValueError(
                f"M5State.flush_hist_ring inconsistent staging state: "
                f"_hist_stage_len={k}, hist_ring_is_none={self.hist_ring is None}, "
                f"_hist_stage_is_none={self._hist_stage is None}"
            )
        hist = self.hist_ring.float()
        w = int(hist.shape[2])
        stage_valid = self._hist_stage.to(device=hist.device, dtype=torch.float32)[:, :, :k, :]
        if k >= w:
            flushed = stage_valid[:, :, -w:, :].contiguous()
        else:
            flushed = torch.cat((hist[:, :, k:, :], stage_valid), dim=2)
        return replace(self, hist_ring=flushed, _hist_stage=None, _hist_stage_len=0)

    def _transform_fields(
        self,
        tensor_fn: Any,
        *,
        edge_proj_fn: Optional[Any] = None,
        learned_pair_fn: Optional[Any] = None,
    ) -> M5State:
        """Dynamically apply a transform across EVERY field on `M5State` (impossible to drop fields)."""
        kw: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, torch.Tensor):
                kw[f.name] = tensor_fn(val)
            elif isinstance(val, LearnedPairState):
                kw[f.name] = val if learned_pair_fn is None else learned_pair_fn(val)
            elif isinstance(val, _EdgeReadoutCache):
                kw[f.name] = val if edge_proj_fn is None else edge_proj_fn(val)
            elif isinstance(val, bool):
                kw[f.name] = bool(val)
            elif isinstance(val, int):
                kw[f.name] = int(val)
            else:
                kw[f.name] = val
        out = M5State(**kw)
        if (
            self._hist_stage is not None
            and out._hist_stage is not None
            and out._hist_stage.device == self._hist_stage.device
            and out._hist_stage.device.type != "meta"
            and out._hist_stage.untyped_storage().data_ptr()
            == self._hist_stage.untyped_storage().data_ptr()
        ):
            out._hist_stage_ver = int(getattr(self, "_hist_stage_ver", -1))
        return out

    def clone(self) -> M5State:
        return self._transform_fields(
            lambda t: t.clone(),
            edge_proj_fn=lambda ep: ep.clone(),
            learned_pair_fn=lambda lp: lp.clone(),
        )

    def detach(self) -> M5State:
        return self._transform_fields(
            lambda t: t.detach(),
            edge_proj_fn=lambda ep: ep.detach(),
            learned_pair_fn=lambda lp: lp.detach(),
        )

    def to(
        self,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        non_blocking: bool = False,
    ) -> M5State:
        if device is None and dtype is None:
            return self
        return self._transform_fields(
            lambda t: t.to(device=device, dtype=dtype, non_blocking=non_blocking),
            edge_proj_fn=lambda ep: ep.to(device=device, dtype=dtype, non_blocking=non_blocking),
            learned_pair_fn=lambda lp: lp.to(device=device, dtype=dtype, non_blocking=non_blocking),
        )

    def repeat_interleave(self, repeats: int, dim: int = 0) -> M5State:
        r = int(repeats)
        if r < 1:
            raise ValueError(f"repeat_interleave requires repeats >= 1, got {r}")
        return self._transform_fields(
            lambda t: t.repeat_interleave(r, dim=dim).clone(),
            edge_proj_fn=lambda ep: ep.repeat_interleave(r, dim=dim),
            learned_pair_fn=lambda lp: lp.repeat_interleave(r, dim=dim),
        )

    def index_select(self, indices: torch.Tensor, dim: int = 0) -> M5State:
        idx_l = indices.to(dtype=torch.long)
        return self._transform_fields(
            lambda t: t.index_select(dim, idx_l.to(device=t.device)),
            edge_proj_fn=lambda ep: ep.index_select(idx_l, dim=dim),
            learned_pair_fn=lambda lp: lp.index_select(idx_l, dim=dim),
        )

    def slice_batch(self, sl: Union[slice, torch.Tensor, Sequence[int]]) -> M5State:
        if isinstance(sl, torch.Tensor):
            return self.index_select(sl, dim=0)
        if isinstance(sl, (list, tuple)):
            return self.index_select(torch.as_tensor(sl, dtype=torch.long), dim=0)
        out = self._transform_fields(
            lambda t: t[sl],
            edge_proj_fn=lambda ep: ep.slice_batch(sl),
            learned_pair_fn=lambda lp: lp.slice_batch(sl),
        )
        if out._hist_stage is not None:
            out._hist_stage = out._hist_stage.clone()
            out._hist_stage_ver = int(out._hist_stage._version)
        return out

    @classmethod
    def cat_batch(cls, states: Sequence[M5State], dim: int = 0, *, strict_tick: bool = True) -> M5State:
        if not states:
            raise ValueError("M5State.cat_batch requires at least one M5State")
        if len(states) == 1:
            return states[0].clone()
        tick0 = int(states[0].tick)
        has_ctx0 = bool(states[0].has_ctx)
        for i, s in enumerate(states[1:], start=1):
            if bool(s.has_ctx) != has_ctx0 or (strict_tick and int(s.tick) != tick0):
                raise ValueError(
                    f"M5State.cat_batch metadata mismatch at index {i}: "
                    f"(tick={s.tick}, has_ctx={s.has_ctx}) != ({tick0}, {has_ctx0})"
                )
        stage_lens = [int(s._hist_stage_len) for s in states]
        has_any_stage = any((l > 0) or (s._hist_stage is not None) for s, l in zip(states, stage_lens))
        if has_any_stage:
            same_len = (stage_lens[0] > 0) and all(l == stage_lens[0] for l in stage_lens)
            same_cap = (
                same_len
                and all(s._hist_stage is not None for s in states)
                and all(
                    int(s._hist_stage.shape[2]) == int(states[0]._hist_stage.shape[2])  # type: ignore[union-attr]
                    for s in states
                )
            )
            if not same_cap:
                states = [
                    s.flush_hist_ring() if (s._hist_stage_len > 0 or s._hist_stage is not None) else s
                    for s in states
                ]
                stage_lens = [0] * len(states)
        kw: dict[str, Any] = {}
        for f in fields(cls):
            name = f.name
            vals = [getattr(s, name) for s in states]
            if name == "tick":
                kw[name] = tick0
            elif name == "has_ctx":
                kw[name] = has_ctx0
            elif name == "pair_state_stale":
                kw[name] = any(bool(v) for v in vals)
            elif name == "_hist_stage_len":
                kw[name] = int(stage_lens[0])
            elif name == "cached_edge_proj":
                if all(isinstance(v, _EdgeReadoutCache) for v in vals):
                    kw[name] = _EdgeReadoutCache.cat_batch(vals, dim=dim)
                else:
                    kw[name] = None
            elif name == "learned_pair_state":
                if all(v is None for v in vals):
                    kw[name] = None
                elif all(isinstance(v, LearnedPairState) for v in vals):
                    kw[name] = LearnedPairState.cat_batch(vals, dim=dim)
                else:
                    raise ValueError("M5State.cat_batch cannot mix None and LearnedPairState across states")
            elif all(v is None for v in vals):
                kw[name] = None
            elif all(isinstance(v, torch.Tensor) for v in vals):
                kw[name] = torch.cat(vals, dim=dim)
            else:
                raise ValueError(f"M5State.cat_batch cannot mix None and Tensor on field {name!r}")
        return cls(**kw)

    def normalized_pair_excit_corr(self, eps: float = 0.002) -> torch.Tensor:
        """Return normalized persistent excitation-gated pair correlation `(B, C, M, 2, K)` in `[-1, 1]`."""
        if self.learned_pair_state is not None:
            return self.learned_pair_state.normalized_pair_corr(eps=eps)
        denom = torch.sqrt(
            (self.y2_excit[:, :, None, :, None] + eps)
            * (self.u2_excit[:, None, :, None, :] + eps)
        )
        return (self.pair_excit / denom).clamp(-1.0, 1.0)

    def reset_masked(self, reset_b: torch.Tensor) -> M5State:
        """Zero all persistent state tensors for batch entries where `reset_b` `(B,)` is True (zero CPU sync)."""
        rb = reset_b.to(device=self.du_ring.device, dtype=torch.bool)

        def _z(t: torch.Tensor) -> torch.Tensor:
            m = rb.to(device=t.device).reshape(rb.shape[0], *([1] * (t.ndim - 1)))
            return torch.where(m, torch.zeros_like(t), t)

        return self._transform_fields(
            _z,
            edge_proj_fn=lambda _ep: None,
            learned_pair_fn=lambda lp: lp.reset_masked(rb),
        )

    def reset_mask(self, reset_b: torch.Tensor) -> M5State:
        """Backward-compatible alias for `reset_masked`."""
        return self.reset_masked(reset_b)

    def clear_short_term_context(self, *, keep_plant_memory: bool = True) -> M5State:
        """Reset short-term trajectory buffers across a discontinuous boundary (preserving all active mode fields)."""
        short_term_fields = {
            "du_ring",
            "ms_e1",
            "ms_e2",
            "gru_h",
            "hist_ring",
            "glr_h",
            "intent_h",
            "cached_edge",
            "cached_ctx_cv",
            "cached_ctx_mv",
        }
        kw: dict[str, Any] = {}
        for f in fields(self):
            name = f.name
            val = getattr(self, name)
            if name == "tick":
                kw[name] = 0
            elif name == "has_ctx":
                kw[name] = False
            elif name == "cached_edge_proj":
                kw[name] = None
            elif name == "_hist_stage":
                kw[name] = None
            elif name == "_hist_stage_len":
                kw[name] = 0
            elif name == "pair_state_stale":
                kw[name] = bool(val) if keep_plant_memory else False
            elif name == "learned_pair_state":
                if val is None:
                    kw[name] = None
                elif keep_plant_memory:
                    kw[name] = val.clear_short_term_context()
                else:
                    kw[name] = LearnedPairState.from_tuple(tuple(torch.zeros_like(t) for t in val.to_tuple()))
            elif isinstance(val, torch.Tensor):
                if (not keep_plant_memory) or (name in short_term_fields):
                    kw[name] = torch.zeros_like(val)
                else:
                    kw[name] = val.detach().clone()
            else:
                kw[name] = val
        return M5State(**kw)

    def validate_for_config(
        self,
        cfg: M5Config,
        *,
        batch: Optional[int] = None,
        nc: Optional[int] = None,
        nm: Optional[int] = None,
    ) -> None:
        """Validate that all required mode-specific fields & batch dimensions match `cfg` (zero CPU sync)."""
        b_ref = int(self.du_ring.shape[0]) if batch is None else int(batch)
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, torch.Tensor):
                if val.ndim < 1 or int(val.shape[0]) != b_ref:
                    raise ValueError(
                        f"M5State.{f.name} batch mismatch: expected {b_ref}, got shape {tuple(val.shape)}"
                    )
            elif isinstance(val, LearnedPairState):
                for t_lp in val.to_tuple():
                    if int(t_lp.shape[0]) != b_ref:
                        raise ValueError(
                            f"M5State.learned_pair_state batch mismatch: expected {b_ref}, got {tuple(t_lp.shape)}"
                        )

        if cfg.temporal_mode == "gated_linear":
            if self.glr_h is None:
                raise ValueError(
                    "M5State.glr_h is None for temporal_mode='gated_linear' "
                    "(state was likely constructed/forked/sliced without canonical M5State methods)"
                )
            if nc is not None and nm is not None and int(self.glr_h.shape[1]) != (int(nc) + int(nm)):
                raise ValueError(
                    f"M5State.glr_h channel dim mismatch: expected {int(nc) + int(nm)}, got {tuple(self.glr_h.shape)}"
                )
        else:
            if int(self.gru_h.shape[1]) == 0 or int(self.ms_e1.shape[1]) == 0 or int(self.ms_e2.shape[1]) == 0:
                raise ValueError(
                    f"M5State GRU/MS fields are empty for temporal_mode='gru_ms': "
                    f"gru_h={tuple(self.gru_h.shape)}, ms_e1={tuple(self.ms_e1.shape)}, ms_e2={tuple(self.ms_e2.shape)}"
                )
            if nc is not None and nm is not None and int(self.gru_h.shape[1]) != (int(nc) + int(nm)):
                raise ValueError(
                    f"M5State.gru_h channel dim mismatch: expected {int(nc) + int(nm)}, got {tuple(self.gru_h.shape)}"
                )

        if cfg.pair_mem_mode == "learned_gated":
            if self.learned_pair_state is None:
                raise ValueError(
                    "M5State.learned_pair_state is None for pair_mem_mode='learned_gated' "
                    "(state was likely constructed/forked/sliced without canonical M5State methods)"
                )
            if nc is not None and nm is not None:
                if tuple(self.learned_pair_state.pair_mem.shape[:3]) != (b_ref, int(nc), int(nm)):
                    raise ValueError(
                        f"M5State.learned_pair_state.pair_mem shape mismatch: expected "
                        f"({b_ref}, {nc}, {nm}, ...), got {tuple(self.learned_pair_state.pair_mem.shape)}"
                    )
        else:
            if int(self.pair_fast.shape[1]) == 0 or int(self.pair_fast.shape[2]) == 0:
                raise ValueError(
                    f"M5State.pair_fast is empty for pair_mem_mode='fixed_stats': shape={tuple(self.pair_fast.shape)}"
                )
            if nc is not None and nm is not None and tuple(self.pair_fast.shape[:3]) != (b_ref, int(nc), int(nm)):
                raise ValueError(
                    f"M5State.pair_fast shape mismatch: expected ({b_ref}, {nc}, {nm}, ...), "
                    f"got {tuple(self.pair_fast.shape)}"
                )

        if cfg.use_temporal_transformer:
            if self.hist_ring is None:
                raise ValueError("M5State.hist_ring is None while use_temporal_transformer=True")
            if int(self.hist_ring.shape[2]) != int(cfg.window):
                raise ValueError(
                    f"M5State.hist_ring window mismatch: expected {cfg.window}, got {tuple(self.hist_ring.shape)}"
                )

        if int(self._hist_stage_len) < 0:
            raise ValueError(f"M5State._hist_stage_len must be >= 0, got {self._hist_stage_len}")
        if int(self._hist_stage_len) > 0:
            if self.hist_ring is None or self._hist_stage is None:
                raise ValueError(
                    f"M5State._hist_stage_len={self._hist_stage_len} requires non-None hist_ring and _hist_stage"
                )
            if int(self._hist_stage.shape[2]) < int(self._hist_stage_len):
                raise ValueError(
                    f"M5State._hist_stage capacity {int(self._hist_stage.shape[2])} < "
                    f"_hist_stage_len={self._hist_stage_len}"
                )
            if nc is not None and nm is not None and int(self._hist_stage.shape[1]) != (int(nc) + int(nm)):
                raise ValueError(
                    f"M5State._hist_stage channel dim mismatch: expected {int(nc) + int(nm)}, "
                    f"got {tuple(self._hist_stage.shape)}"
                )

        if cfg.use_intent_memory:
            if self.intent_h is None:
                raise ValueError(
                    "M5State.intent_h is None for use_intent_memory=True "
                    "(state was likely constructed/forked/sliced without canonical M5State methods)"
                )
            if self.intent_h.ndim != 3:
                raise ValueError(
                    f"M5State.intent_h must be 3D (B, M, d_int), got shape {tuple(self.intent_h.shape)}"
                )
            if self.intent_h.dtype != torch.float32:
                raise ValueError(f"M5State.intent_h must be torch.float32, got {self.intent_h.dtype}")
            if self.intent_h.device != self.du_ring.device:
                raise ValueError(
                    f"M5State.intent_h device mismatch: expected {self.du_ring.device}, got {self.intent_h.device}"
                )
            exp_d_int = cfg.d_int
            if int(self.intent_h.shape[2]) != exp_d_int:
                raise ValueError(
                    f"M5State.intent_h dim mismatch: expected {exp_d_int}, got {tuple(self.intent_h.shape)}"
                )
            if nm is not None and int(self.intent_h.shape[1]) != int(nm):
                raise ValueError(
                    f"M5State.intent_h MV dim mismatch: expected {int(nm)}, got {tuple(self.intent_h.shape)}"
                )

        if nc is not None and nm is not None:
            if tuple(self.cached_edge.shape[:3]) != (b_ref, int(nc), int(nm)):
                raise ValueError(
                    f"M5State.cached_edge shape mismatch: expected ({b_ref}, {nc}, {nm}, ...), "
                    f"got {tuple(self.cached_edge.shape)}"
                )

    def fields_summary(self) -> dict[str, Any]:
        """Return a complete, dynamically-inspected summary of every field on `M5State`."""
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, torch.Tensor):
                out[f.name] = {"shape": tuple(val.shape), "dtype": str(val.dtype), "device": str(val.device)}
            elif isinstance(val, LearnedPairState):
                out[f.name] = {
                    lf.name: {
                        "shape": tuple(getattr(val, lf.name).shape),
                        "dtype": str(getattr(val, lf.name).dtype),
                        "device": str(getattr(val, lf.name).device),
                    }
                    for lf in fields(val)
                }
            elif isinstance(val, _EdgeReadoutCache):
                flat = val.to_flat_tensors()
                out[f.name] = {
                    "n_tensors": len(flat),
                    "n_refine": len(val.refine),
                    "shape_pipe_w": tuple(val.pipe_w.shape),
                    "dtype": str(val.pipe_w.dtype),
                    "device": str(val.pipe_w.device),
                }
            else:
                out[f.name] = val
        return out

    def get_nested_tensor(self, name: str) -> Optional[torch.Tensor]:
        """Retrieve a top-level or dot-nested tensor field (e.g. `'glr_h'` or `'learned_pair_state.pair_mem'`)."""
        cur: Any = self
        for part in name.split("."):
            if cur is None:
                return None
            cur = getattr(cur, part, None)
        return cur if isinstance(cur, torch.Tensor) else None

    def make_carry_grad_state(self) -> tuple[M5State, dict[str, torch.Tensor]]:
        """Detach `self` (preserving ALL fields) and attach `requires_grad_(True)` on all differentiable carry tensors.

        Covers `ms_e1`, `ms_e2`, `gru_h` (`gru_ms`), `glr_h` (`gated_linear`), all 10 tensors of
        `learned_pair_state` (`learned_gated`), and `cached_edge`, `cached_ctx_cv`, `cached_ctx_mv`.
        """
        base = self.detach().flush_hist_ring()
        carry: dict[str, torch.Tensor] = {}

        def _leaf(t: torch.Tensor) -> torch.Tensor:
            return t.detach().clone().requires_grad_(True)

        updates: dict[str, Any] = {"cached_edge_proj": None}
        for cname in ("cached_edge", "cached_ctx_cv", "cached_ctx_mv"):
            t = _leaf(getattr(base, cname))
            carry[cname] = t
            updates[cname] = t

        if int(base.ms_e1.shape[1]) > 0:
            for cname in ("ms_e1", "ms_e2", "gru_h"):
                t = _leaf(getattr(base, cname))
                carry[cname] = t
                updates[cname] = t

        if base.glr_h is not None:
            t_glr = _leaf(base.glr_h)
            carry["glr_h"] = t_glr
            updates["glr_h"] = t_glr

        if base.intent_h is not None:
            t_int = _leaf(base.intent_h)
            carry["intent_h"] = t_int
            updates["intent_h"] = t_int

        if base.learned_pair_state is not None:
            lp_kw: dict[str, torch.Tensor] = {}
            for lf in fields(base.learned_pair_state):
                t_lp = _leaf(getattr(base.learned_pair_state, lf.name))
                carry[f"learned_pair_state.{lf.name}"] = t_lp
                lp_kw[lf.name] = t_lp
            updates["learned_pair_state"] = LearnedPairState(**lp_kw)

        return replace(base, **updates), carry


# ==============================================================================
# Policy-Bound Refresh Cache Fingerprinting & Terminal-State Snapshots (#584 R1)
# ==============================================================================
def _unwrap_m5_policy(model: Any) -> M5Policy:
    cur = model
    if isinstance(cur, M5TrainWrapper):
        cur = cur.policy
    while hasattr(cur, "_orig_mod"):
        cur = cur._orig_mod
    if not isinstance(cur, M5Policy):
        raise TypeError(f"Expected M5Policy or M5TrainWrapper, got {type(model).__name__}")
    return cur


@dataclass(frozen=True)
class PolicyCacheFingerprint:
    """Lightweight exact binding between a refresh cache and its source policy / EMA tag / weights.

    - For `pair_mem_mode == 'fixed_stats'`, `parameter_dependent=False`: cache depends only on public
      observations and fixed decay constants, so it may safely be shared across online & EMA copies.
    - For `pair_mem_mode == 'learned_gated'`, `parameter_dependent=True`: cache depends on `pair_mem`
      weights and source policy/EMA identity; consuming it on any different policy, EMA copy, or
      after any `pair_mem` weight update raises `ValueError`!
    """

    pair_mem_mode: str
    parameter_dependent: bool
    policy_id: int
    ema_tag: str
    param_digest: str
    refresh: int
    fixed_stats_params: Optional[tuple[float, float, float, float]] = None

    def verify_compatible(self, model: Any, *, ema_tag: Optional[str] = None) -> None:
        policy = _unwrap_m5_policy(model)
        if policy.cfg.pair_mem_mode != self.pair_mem_mode:
            raise ValueError(
                f"Refresh cache pair_mem_mode mismatch: cache={self.pair_mem_mode!r}, "
                f"policy={policy.cfg.pair_mem_mode!r}"
            )
        if int(policy.cfg.refresh) != int(self.refresh):
            raise ValueError(
                f"Refresh cache cadence mismatch: cache refresh={self.refresh}, policy refresh={policy.cfg.refresh}"
            )
        if not self.parameter_dependent:
            if self.fixed_stats_params is not None:
                cur_fixed = (
                    float(policy.cfg.gamma_fast),
                    float(policy.cfg.gamma_slow),
                    float(policy.cfg.excit_alpha),
                    float(policy.cfg.excit_ref),
                )
                if cur_fixed != self.fixed_stats_params:
                    raise ValueError(
                        f"Refresh cache fixed_stats hyperparams mismatch: cache={self.fixed_stats_params}, "
                        f"policy={cur_fixed}"
                    )
            return

        cur = policy_cache_fingerprint(policy, ema_tag=ema_tag)
        if cur.ema_tag != self.ema_tag:
            raise ValueError(
                f"Parameter-dependent refresh cache EMA tag mismatch: cache ema_tag={self.ema_tag!r} "
                f"cannot be consumed by policy with ema_tag={cur.ema_tag!r}"
            )
        if cur.policy_id != self.policy_id:
            raise ValueError(
                f"Parameter-dependent refresh cache policy isolation violation: cache built for "
                f"policy_id={self.policy_id} (ema_tag={self.ema_tag!r}) cannot be consumed by "
                f"different policy_id={cur.policy_id} (ema_tag={cur.ema_tag!r})"
            )
        if cur.param_digest != self.param_digest:
            raise ValueError(
                f"Parameter-dependent refresh cache is stale: pair_mem weights changed "
                f"(cache digest={self.param_digest}, current digest={cur.param_digest})"
            )

    def is_compatible(self, model: Any, *, ema_tag: Optional[str] = None) -> bool:
        try:
            self.verify_compatible(model, ema_tag=ema_tag)
            return True
        except ValueError:
            return False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def policy_cache_fingerprint(
    model: Any,
    *,
    ema_tag: Optional[str] = None,
) -> PolicyCacheFingerprint:
    """Compute a lightweight, bit-exact `PolicyCacheFingerprint` for `M5Policy` or `M5TrainWrapper`."""
    policy = _unwrap_m5_policy(model)
    tag = str(ema_tag) if ema_tag is not None else str(getattr(policy, "_cache_ema_tag", "online"))
    if policy.cfg.pair_mem_mode == "learned_gated":
        if policy.pair_mem is None:
            raise ValueError("M5Policy has pair_mem_mode='learned_gated' but policy.pair_mem is None")
        h = hashlib.blake2b(digest_size=16)
        for pname, p in sorted(policy.pair_mem.named_parameters()):
            h.update(pname.encode("utf-8"))
            h.update(b"\x00")
            if p.device.type == "meta":
                h.update(repr((tuple(p.shape), str(p.dtype))).encode("utf-8"))
            else:
                h.update(p.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
        return PolicyCacheFingerprint(
            pair_mem_mode="learned_gated",
            parameter_dependent=True,
            policy_id=int(id(policy)),
            ema_tag=tag,
            param_digest=h.hexdigest(),
            refresh=int(policy.cfg.refresh),
            fixed_stats_params=None,
        )

    fixed_params = (
        float(policy.cfg.gamma_fast),
        float(policy.cfg.gamma_slow),
        float(policy.cfg.excit_alpha),
        float(policy.cfg.excit_ref),
    )
    digest = hashlib.blake2b(repr(fixed_params).encode("utf-8"), digest_size=16).hexdigest()
    return PolicyCacheFingerprint(
        pair_mem_mode="fixed_stats",
        parameter_dependent=False,
        policy_id=int(id(policy)),
        ema_tag=tag,
        param_digest=digest,
        refresh=int(policy.cfg.refresh),
        fixed_stats_params=fixed_params,
    )


@dataclass
class PairGramBoundaryState:
    """Compact parameter-free boundary snapshot required for bit-exact FP32 streaming recompute & continuation."""

    t_offset: int          # Sequence index `t0` where this snapshot applies
    state_tick: int        # Absolute `M5State.tick` at `t0`
    has_ctx: bool          # `M5State.has_ctx` at `t0`
    du_ring: torch.Tensor
    pair_fast: torch.Tensor
    u2_fast: torch.Tensor
    y2_fast: torch.Tensor
    pair_slow: torch.Tensor
    u2_slow: torch.Tensor
    y2_slow: torch.Tensor
    pair_excit: torch.Tensor
    u2_excit: torch.Tensor
    y2_excit: torch.Tensor
    excit_count: torch.Tensor
    gram_fast: torch.Tensor
    gram_slow: torch.Tensor
    gram_excit: torch.Tensor
    gram_u2_fast: torch.Tensor
    gram_u2_slow: torch.Tensor
    gram_u2_excit: torch.Tensor

    @classmethod
    def from_m5_state(cls, st: M5State, *, t_offset: int = 0) -> PairGramBoundaryState:
        return cls(
            t_offset=int(t_offset),
            state_tick=int(st.tick),
            has_ctx=bool(st.has_ctx),
            du_ring=st.du_ring.detach().float().clone(),
            pair_fast=st.pair_fast.detach().float().clone(),
            u2_fast=st.u2_fast.detach().float().clone(),
            y2_fast=st.y2_fast.detach().float().clone(),
            pair_slow=st.pair_slow.detach().float().clone(),
            u2_slow=st.u2_slow.detach().float().clone(),
            y2_slow=st.y2_slow.detach().float().clone(),
            pair_excit=st.pair_excit.detach().float().clone(),
            u2_excit=st.u2_excit.detach().float().clone(),
            y2_excit=st.y2_excit.detach().float().clone(),
            excit_count=st.excit_count.detach().float().clone(),
            gram_fast=st.gram_fast.detach().float().clone(),
            gram_slow=st.gram_slow.detach().float().clone(),
            gram_excit=st.gram_excit.detach().float().clone(),
            gram_u2_fast=st.gram_u2_fast.detach().float().clone(),
            gram_u2_slow=st.gram_u2_slow.detach().float().clone(),
            gram_u2_excit=st.gram_u2_excit.detach().float().clone(),
        )

    def slice_batch(self, b_sl: Any) -> PairGramBoundaryState:
        return PairGramBoundaryState(
            t_offset=self.t_offset,
            state_tick=self.state_tick,
            has_ctx=self.has_ctx,
            du_ring=self.du_ring[b_sl],
            pair_fast=self.pair_fast[b_sl],
            u2_fast=self.u2_fast[b_sl],
            y2_fast=self.y2_fast[b_sl],
            pair_slow=self.pair_slow[b_sl],
            u2_slow=self.u2_slow[b_sl],
            y2_slow=self.y2_slow[b_sl],
            pair_excit=self.pair_excit[b_sl],
            u2_excit=self.u2_excit[b_sl],
            y2_excit=self.y2_excit[b_sl],
            excit_count=self.excit_count[b_sl],
            gram_fast=self.gram_fast[b_sl],
            gram_slow=self.gram_slow[b_sl],
            gram_excit=self.gram_excit[b_sl],
            gram_u2_fast=self.gram_u2_fast[b_sl],
            gram_u2_slow=self.gram_u2_slow[b_sl],
            gram_u2_excit=self.gram_u2_excit[b_sl],
        )

    def memory_bytes(self) -> int:
        tensors = (
            self.du_ring,
            self.pair_fast,
            self.u2_fast,
            self.y2_fast,
            self.pair_slow,
            self.u2_slow,
            self.y2_slow,
            self.pair_excit,
            self.u2_excit,
            self.y2_excit,
            self.excit_count,
            self.gram_fast,
            self.gram_slow,
            self.gram_excit,
            self.gram_u2_fast,
            self.gram_u2_slow,
            self.gram_u2_excit,
        )
        return sum(int(t.numel()) * int(t.element_size()) for t in tensors)


@dataclass
class LearnedPairBoundaryState:
    """Compact parameter-dependent boundary snapshot for `pair_mem_mode == 'learned_gated'`."""

    t_offset: int
    state_tick: int
    has_ctx: bool
    state: LearnedPairState

    @classmethod
    def from_m5_state(cls, st: M5State, *, t_offset: int = 0) -> LearnedPairBoundaryState:
        if st.learned_pair_state is None:
            raise ValueError("M5State.learned_pair_state is None; cannot create LearnedPairBoundaryState")
        return cls(
            t_offset=int(t_offset),
            state_tick=int(st.tick),
            has_ctx=bool(st.has_ctx),
            state=st.learned_pair_state.detach().to(dtype=torch.float32).clone(),
        )

    def slice_batch(self, b_sl: Any) -> LearnedPairBoundaryState:
        return LearnedPairBoundaryState(
            t_offset=self.t_offset,
            state_tick=self.state_tick,
            has_ctx=self.has_ctx,
            state=self.state.slice_batch(b_sl),
        )

    def memory_bytes(self) -> int:
        return self.state.memory_bytes()


class CachedRefreshChunk(tuple):
    """2-tuple `(pair_stats, gram_raw)` carrying exact terminal pair state and policy fingerprint.

    100% unpack-compatible with legacy `(ps, gr) = cache.get_chunk(...)` while preserving:
      1. Exact terminal pair/gram state (`PairGramBoundaryState` or `LearnedPairBoundaryState`) so
         `cached 32 -> uncached 32` matches `raw 64` to `< 1e-5` FP32 across all 4 modes, AND
      2. Exact `PolicyCacheFingerprint` verifying policy/EMA/weight isolation in `learned_gated` mode.
    """

    pair_stats: torch.Tensor
    gram_raw: torch.Tensor
    terminal_pair_state: Optional[Union[PairGramBoundaryState, LearnedPairBoundaryState, LearnedPairState]]
    fingerprint: Optional[PolicyCacheFingerprint]
    parameter_dependent: bool
    ref_ticks: tuple[int, ...]
    chunk_span: Optional[tuple[int, int]]
    cache_only_noncontinuable: bool

    def __new__(
        cls,
        pair_stats: torch.Tensor,
        gram_raw: torch.Tensor,
        *,
        terminal_pair_state: Optional[Union[PairGramBoundaryState, LearnedPairBoundaryState, LearnedPairState]] = None,
        fingerprint: Optional[PolicyCacheFingerprint] = None,
        ref_ticks: Sequence[int] = (),
        chunk_span: Optional[tuple[int, int]] = None,
        cache_only_noncontinuable: bool = False,
    ) -> CachedRefreshChunk:
        obj = super().__new__(cls, (pair_stats, gram_raw))
        obj.pair_stats = pair_stats
        obj.gram_raw = gram_raw
        obj.terminal_pair_state = None if cache_only_noncontinuable else terminal_pair_state
        obj.fingerprint = fingerprint
        obj.parameter_dependent = bool(fingerprint.parameter_dependent) if fingerprint is not None else False
        obj.ref_ticks = tuple(int(x) for x in ref_ticks)
        obj.chunk_span = None if chunk_span is None else (int(chunk_span[0]), int(chunk_span[1]))
        obj.cache_only_noncontinuable = bool(cache_only_noncontinuable or (obj.terminal_pair_state is None))
        return obj


class TransformerBlock(nn.Module):
    """Pre-RMSNorm multi-head self-attention + 4x GELU FFN residual block."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"Width d={d} must be divisible by heads={heads}")
        self.heads = heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.ff1 = nn.Linear(d, 4 * d)
        self.ff2 = nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, seq, d = x.shape
        xf = x.float()
        q, k, v = (
            self.qkv(self.n1(xf))
            .view(b, seq, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        am = None if attn_mask is None else attn_mask.to(q.dtype)
        max_b = max(1, int(_SDPA_MAX_BATCH))
        if b <= max_b:
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(b, seq, d)
        else:
            chunks: list[torch.Tensor] = []
            slice_am = am is not None and am.ndim >= 3 and am.shape[0] == b
            for s0 in range(0, b, max_b):
                s1 = min(b, s0 + max_b)
                am_c = am[s0:s1] if (slice_am and am is not None) else am
                hc = F.scaled_dot_product_attention(q[s0:s1], k[s0:s1], v[s0:s1], attn_mask=am_c)
                chunks.append(hc.transpose(1, 2).reshape(s1 - s0, seq, d))
            h = torch.cat(chunks, dim=0)
        xf = xf + self.out(h).float()
        return xf + self.ff2(F.gelu(self.ff1(self.n2(xf)))).float()


class CascadedMultiScaleMemory(nn.Module):
    """O(1) per-tick 2-stage cascaded causal EMA (`tau = 2, 8, 32` ticks) exposing level, velocity & curvature."""

    TAUS: tuple[float, float, float] = (2.0, 8.0, 32.0)

    def __init__(self, d_ch: int, d_ms: int) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.d_ms = int(d_ms)
        self.norm = RMSNorm(self.d_ch)
        self.in_proj = nn.Linear(self.d_ch, self.d_ms, bias=False)
        # 3 timescales x 3 derivatives (level=e1, velocity=e1-e2, curvature=u-2*e1+e2)
        self.out_proj = nn.Linear(9 * self.d_ms, self.d_ch, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

        # Learnable decay rates initialized cleanly at tau = (2, 8, 32) ticks
        init_logits = torch.tensor(
            [math.log(math.exp(-1.0 / tau) / (1.0 - math.exp(-1.0 / tau))) for tau in self.TAUS],
            dtype=torch.float32,
        )
        self.decay_logits = nn.Parameter(init_logits)

    def gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.30, 0.995)  # (3,)

    def project_input(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.in_proj(self.norm(x)).float() * mask.float()[..., None]

    def step_from_u(
        self,
        u: torch.Tensor,
        e1: torch.Tensor,
        e2: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-tick update given pre-projected `u: (B, N, d_ms)` -> `(delta_h, next_e1, next_e2)`."""
        g = self.gammas()[None, None, :, None]  # (1, 1, 3, 1)
        u3 = u.unsqueeze(-2)  # (B, N, 1, d_ms)
        m3 = mask.float()[:, :, None, None]
        next_e1 = (g * e1 + (1.0 - g) * u3) * m3
        next_e2 = (g * e2 + (1.0 - g) * next_e1) * m3
        vel = next_e1 - next_e2
        curv = (u3 - 2.0 * next_e1 + next_e2) * m3
        feat = torch.cat((next_e1, vel, curv), dim=-2).flatten(-2)  # (B, N, 9 * d_ms)
        return feat, next_e1, next_e2

    def forward_sequence(
        self,
        u_seq: torch.Tensor,
        e1_0: torch.Tensor,
        e2_0: torch.Tensor,
        mask_seq: torch.Tensor,
        *,
        chunk_size: int = _MS_SCAN_CHUNK_SIZE,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact parallel Toeplitz scan over `T` ticks matching `step_from_u` to `< 1e-6` FP32.

        Computes BOTH cascaded stages `(e1, e2)` simultaneously via chunked lower-triangular
        Toeplitz matmuls (`ceil(T / chunk_size)` BLAS GEMMs instead of `T` Python iterations!),
        100% differentiable with zero `.item()` / CPU syncs.
        """
        b, t_len, n, d_ms = u_seq.shape
        if t_len == 0:
            empty_feat = u_seq.new_empty((b, 0, n, 9 * d_ms), dtype=torch.float32)
            return empty_feat, e1_0.float(), e2_0.float()
        if t_len == 1:
            feat0, e1_end, e2_end = self.step_from_u(
                u_seq[:, 0].float(), e1_0.float(), e2_0.float(), mask_seq[:, 0].float()
            )
            return feat0.unsqueeze(1), e1_end, e2_end

        dev = u_seq.device
        m_f = mask_seq.float()
        u_f = u_seq.float() * m_f[..., None]
        g = self.gammas()  # (3,) FP32

        l_max = min(t_len, max(1, int(chunk_size)))
        k_dt = torch.float32 if dev.type == "mps" else torch.float64
        gk = g.to(k_dt)
        om_gk = 1.0 - gk
        idx = torch.arange(l_max, device=dev, dtype=k_dt)
        diff = idx[:, None] - idx[None, :]               # (L, L)
        tril = (diff >= 0.0).to(k_dt)
        dist = diff.clamp_min(0.0)                       # safe for pow backward (no negative exponents!)

        g_pow = gk[:, None, None].pow(dist[None, :, :]) * tril[None, :, :]          # (3, L, L)
        a1 = om_gk[:, None, None] * g_pow                                           # (3, L, L)
        a2 = (om_gk.pow(2)[:, None, None] * (dist[None, :, :] + 1.0)) * g_pow       # (3, L, L)
        a12 = torch.cat((a1, a2), dim=0).float()                                    # (6, L, L)

        tp1 = idx + 1.0
        p1_k = gk[:, None].pow(tp1[None, :])             # (3, L)
        p1 = p1_k.float()
        p21 = ((om_gk[:, None] * tp1[None, :]) * p1_k).float()  # (3, L)

        bn = b * n
        u_flat = u_f.permute(1, 0, 2, 3).reshape(t_len, bn * d_ms).contiguous()
        m_flat = m_f.permute(1, 0, 2).reshape(t_len, bn, 1, 1)
        e1_cur = e1_0.float().reshape(bn, 3, d_ms)
        e2_cur = e2_0.float().reshape(bn, 3, d_ms)

        e1_chunks: list[torch.Tensor] = []
        e2_chunks: list[torch.Tensor] = []
        for t0 in range(0, t_len, l_max):
            t1 = min(t_len, t0 + l_max)
            cl = t1 - t0
            a_c = a12[:, :cl, :cl] if cl < l_max else a12
            p1_c = p1[:, :cl] if cl < l_max else p1
            p21_c = p21[:, :cl] if cl < l_max else p21

            inp_12 = (a_c.reshape(6 * cl, cl) @ u_flat[t0:t1]).view(6, cl, bn, d_ms)
            inp_1 = inp_12[:3].permute(1, 2, 0, 3)       # (cl, bn, 3, d_ms)
            inp_2 = inp_12[3:].permute(1, 2, 0, 3)       # (cl, bn, 3, d_ms)

            p1_t = p1_c.t()[:, None, :, None]            # (cl, 1, 3, 1)
            p21_t = p21_c.t()[:, None, :, None]          # (cl, 1, 3, 1)
            m_c = m_flat[t0:t1]

            e1_c = (p1_t * e1_cur[None] + inp_1) * m_c
            e2_c = (p1_t * e2_cur[None] + p21_t * e1_cur[None] + inp_2) * m_c
            e1_chunks.append(e1_c)
            e2_chunks.append(e2_c)
            e1_cur = e1_c[-1]
            e2_cur = e2_c[-1]

        e1_cat = e1_chunks[0] if len(e1_chunks) == 1 else torch.cat(e1_chunks, dim=0)
        e2_cat = e2_chunks[0] if len(e2_chunks) == 1 else torch.cat(e2_chunks, dim=0)
        e1_all = e1_cat.view(t_len, b, n, 3, d_ms).permute(1, 0, 2, 3, 4)
        e2_all = e2_cat.view(t_len, b, n, 3, d_ms).permute(1, 0, 2, 3, 4)

        vel = e1_all - e2_all
        curv = (u_f.unsqueeze(-2) - 2.0 * e1_all + e2_all) * m_f[:, :, :, None, None]
        feat = torch.cat((e1_all, vel, curv), dim=-2).flatten(-2)  # (B, T, N, 9 * d_ms)
        return feat, e1_cur.view(b, n, 3, d_ms), e2_cur.view(b, n, 3, d_ms)


class FastGRUCell(nn.Module):
    """Bit-exact step/sequence parity 1-layer shared per-channel GRUCell (fused C++/cuDNN kernels)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = int(d)
        self.norm = RMSNorm(self.d)
        self.ih = nn.Linear(self.d, 3 * self.d, bias=True)
        self.hh = nn.Linear(self.d, 3 * self.d, bias=True)

    def precompute_ih(self, x: torch.Tensor) -> torch.Tensor:
        return self.ih(self.norm(x)).float()

    def step_from_ih(self, ih: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Exact FP32 GRUCell step matching single-tick and sequence scan bit-for-bit."""
        hh = F.linear(h, self.hh.weight.float(), self.hh.bias.float())
        i_r, i_z, i_n = ih.chunk(3, dim=-1)
        h_r, h_z, h_n = hh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_next = (1.0 - z) * n + z * h
        return h_next * mask.float()[..., None]

    def step(self, x: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Single-tick fused FP32 `gru_cell` step (1 kernel vs 14 ops in Python)."""
        b, n, d = x.shape
        xn = self.norm(x).float().reshape(b * n, d)
        hf = h.float().reshape(b * n, d)
        hy = torch._VF.gru_cell(
            xn,
            hf,
            self.ih.weight.float(),
            self.hh.weight.float(),
            self.ih.bias.float(),
            self.hh.bias.float(),
        )
        return hy.view(b, n, d) * mask.float()[..., None]

    def forward_sequence(
        self,
        x_seq: torch.Tensor,
        h0: torch.Tensor,
        mask_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused FP32 sequence GRU scan matching `step` / `step_from_ih` to `< 1e-6` (1 cuDNN/C++ kernel!)."""
        b, t_len, n, d = x_seq.shape
        if t_len == 0:
            return x_seq.new_empty((b, 0, n, d), dtype=torch.float32), h0.float()
        if t_len == 1:
            h1 = self.step(x_seq[:, 0], h0, mask_seq[:, 0])
            return h1.unsqueeze(1), h1

        m_f = mask_seq.float()
        xn = self.norm(x_seq).float()  # (B, T, N, d)
        xn_t = xn.permute(1, 0, 2, 3).reshape(t_len, b * n, d).contiguous()
        h0_t = (h0.float() * m_f[:, 0, :, None]).reshape(1, b * n, d).contiguous()
        params = (
            self.ih.weight.float(),
            self.hh.weight.float(),
            self.ih.bias.float(),
            self.hh.bias.float(),
        )
        if x_seq.is_cuda and hasattr(torch.backends.cudnn, "flags"):
            with torch.backends.cudnn.flags(allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32)):
                y_raw, _ = torch._VF.gru(xn_t, h0_t, params, True, 1, 0.0, self.training, False, False)
        else:
            y_raw, _ = torch._VF.gru(xn_t, h0_t, params, True, 1, 0.0, self.training, False, False)
        y = y_raw.view(t_len, b, n, d).permute(1, 0, 2, 3) * m_f[..., None]
        return y, y[:, -1]


class LagPoolEncoder(nn.Module):
    """Shared-weight per-lag-bin neural encoder + multi-head cross-lag softmax pooling.

    Operates on per-bin causal statistics `(B, C, M, 15, 9)` (fast/slow/excit dy & d2y corr,
    excit gain dy & d2y, excitation confidence). Sharing weights across all 15 gapless lag
    bins gives 15x sample efficiency and lets the network cleanly attend to the dominant
    active lag bin (lag 1 through lag 128) without noise dilution from inactive lag bins.
    """

    BIN_FEAT_DIM: int = 9
    _BIN_IN_DIM: int = 17  # 9 signed stats + 8 unsigned magnitudes |c_fast, c_slow, c_ex, g_ex|

    def __init__(self, d_edge: int) -> None:
        super().__init__()
        self.d_edge = int(d_edge)
        self.heads = 4 if (self.d_edge % 4 == 0) else 2
        self.dh = self.d_edge // self.heads
        # Magnitude-preserving per-bin MLP (signed + |mag| -> immediate sign, dead-bin & coupling SNR!)
        self.bin_mlp = nn.Sequential(
            nn.Linear(self._BIN_IN_DIM, self.d_edge),
            nn.SiLU(),
            nn.Linear(self.d_edge, self.d_edge),
        )
        self.lag_pos = nn.Parameter(torch.randn(1, 1, 1, N_LAG_BINS, self.d_edge) * 0.02)
        self.bin_att = nn.Linear(self.d_edge, self.heads)
        self.bin_val = nn.Linear(self.d_edge, self.d_edge, bias=False)

    def _encode_chunk(self, bs: torch.Tensor) -> torch.Tensor:
        # bs: (..., L, 9) -> (..., d_edge) FP32
        prefix = bs.shape[:-2]
        l_bins = bs.shape[-2]
        x_in = torch.cat((bs, bs[..., :8].abs()), dim=-1)             # (..., L, 17)
        pos = self.lag_pos.float().view(*([1] * len(prefix)), l_bins, self.d_edge)
        h = self.bin_mlp(x_in).float() + pos                          # (..., L, d_edge) FP32
        logits = _linear_fp32(self.bin_att, h)                        # (..., L, H) FP32
        w = torch.softmax(logits, dim=-2)                             # (..., L, H) FP32
        # Exact linear associativity (bin_val has bias=False):
        #   sum_l w[..., l, h] * (h[..., l] @ W_h^T) == (sum_l w[..., l, h] * h[..., l]) @ W_h^T
        # Eliminates BOTH 5D `v` (..., L, H, dh) AND 5D `v * w` broadcast product allocations
        # while keeping the softmax weighted reduction in FP32 and cutting bin_val GEMM by N_LAG_BINS.
        ac_type = _autocast_device_type(h.device)
        if torch.is_autocast_enabled(ac_type):
            with torch.autocast(ac_type, enabled=False):
                h_pool = torch.einsum("...kh,...kd->...hd", w, h)     # (..., H, d_edge) FP32
        else:
            h_pool = torch.einsum("...kh,...kd->...hd", w, h)         # (..., H, d_edge) FP32
        w_val = self.bin_val.weight.view(self.heads, self.dh, self.d_edge)
        if w_val.dtype != torch.float32:
            out = torch.einsum("...hi,hdi->...hd", h_pool.to(w_val.dtype), w_val).float()
        else:
            out = torch.einsum("...hi,hdi->...hd", h_pool, w_val).float()
        out = out.reshape(*prefix, self.d_edge)
        if self.bin_val.bias is not None:
            out = out + self.bin_val.bias.float()
        return out

    def forward(self, bin_stats: torch.Tensor) -> torch.Tensor:
        # bin_stats: (B, C, M, 15, 9) -> (B, C, M, d_edge)
        b, c, m, l_bins, feat_dim = bin_stats.shape
        n_edges = b * c * m
        chunk_edges = max(1, int(_EDGE_POOL_CHUNK_EDGES))
        if n_edges <= chunk_edges:
            return self._encode_chunk(bin_stats)

        bs_flat = bin_stats.reshape(n_edges, l_bins, feat_dim)
        if not torch.is_grad_enabled():
            out = torch.empty((n_edges, self.d_edge), device=bin_stats.device, dtype=torch.float32)
            for s0 in range(0, n_edges, chunk_edges):
                s1 = min(n_edges, s0 + chunk_edges)
                out[s0:s1] = self._encode_chunk(bs_flat[s0:s1])
            return out.view(b, c, m, self.d_edge)

        chunks: list[torch.Tensor] = []
        for s0 in range(0, n_edges, chunk_edges):
            s1 = min(n_edges, s0 + chunk_edges)
            chunks.append(self._encode_chunk(bs_flat[s0:s1]))
        return torch.cat(chunks, dim=0).view(b, c, m, self.d_edge)


class AxialPairMix(nn.Module):
    """Size-invariant Pairformer axial row/column + MV-Gram decorrelation block (`E: (B, C, M, d_edge)`)."""

    def __init__(self, d_edge: int, d_gram: int) -> None:
        super().__init__()
        self.d_edge = int(d_edge)
        self.d_gram = int(d_gram)
        self.heads = 4 if (self.d_edge % 4 == 0) else 2
        self.dh = self.d_edge // self.heads

        self.norm = RMSNorm(self.d_edge)
        self.row_att = nn.Linear(self.d_edge, self.heads, bias=False)
        self.row_val = nn.Linear(self.d_edge, self.d_edge, bias=False)
        self.col_att = nn.Linear(self.d_edge, self.heads, bias=False)
        self.col_val = nn.Linear(self.d_edge, self.d_edge, bias=False)
        self.logn_row = nn.Parameter(torch.tensor(0.35))
        self.logn_col = nn.Parameter(torch.tensor(0.35))

        self.mlp = nn.Sequential(
            nn.Linear(5 * self.d_edge, 2 * self.d_edge),
            nn.SiLU(),
            nn.Linear(2 * self.d_edge, self.d_edge),
        )
        nn.init.normal_(self.mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)

        # MV-Gram decorrelation branch: mixes E[i, l] into E[i, j] weighted by MV co-movement z_gram[j, l]
        self.gram_att = nn.Linear(self.d_gram, self.heads, bias=False)
        self.gram_val = nn.Linear(self.d_edge, self.d_edge, bias=False)
        self.gram_mlp = nn.Sequential(
            nn.Linear(3 * self.d_edge, 2 * self.d_edge),
            nn.SiLU(),
            nn.Linear(2 * self.d_edge, self.d_edge),
        )
        nn.init.normal_(self.gram_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.gram_mlp[-1].bias)

    def forward(
        self,
        e: torch.Tensor,
        z_gram: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> torch.Tensor:
        # e: (B, C, M, d_e); z_gram: (B, M, M, d_g); cv_mask: (B, C); mv_mask: (B, M)
        b, c, m, de = e.shape
        h_cnt, dh = self.heads, self.dh
        cm_f = cv_mask.float()
        mm_f = mv_mask.float()
        pm = (cm_f[:, :, None] * mm_f[:, None, :])[..., None]
        ef = e.float()
        en = self.norm(ef) * pm

        # 1. Row attention across MVs per CV (with Log-N temperature scaling; FP32 weights & reduction)
        mm_ok = (mm_f > 0.5)[:, None, :, None]  # (B, 1, M, 1)
        n_m = mm_f.sum(dim=-1).clamp_min(1.0)
        s_row = 1.0 + F.softplus(self.logn_row.float()) * torch.log(n_m)[:, None, None, None]
        e_row = (_linear_fp32(self.row_att, en) * s_row).masked_fill(~mm_ok, -1e4)
        w_row = torch.softmax(e_row, dim=2) * mm_f[:, None, :, None]
        v_row = self.row_val(en).float().view(b, c, m, h_cnt, dh)
        ctx_row = (v_row * w_row.unsqueeze(-1)).sum(dim=2).reshape(b, c, 1, de).expand(b, c, m, de)

        # 2. Column attention across CVs per MV (with Log-N temperature scaling; FP32 weights & reduction)
        cm_ok = (cm_f > 0.5)[:, :, None, None]  # (B, C, 1, 1)
        n_c = cm_f.sum(dim=-1).clamp_min(1.0)
        s_col = 1.0 + F.softplus(self.logn_col.float()) * torch.log(n_c)[:, None, None, None]
        e_col = (_linear_fp32(self.col_att, en) * s_col).masked_fill(~cm_ok, -1e4)
        w_col = torch.softmax(e_col, dim=1) * cm_f[:, :, None, None]
        v_col = self.col_val(en).float().view(b, c, m, h_cnt, dh)
        ctx_col = (v_col * w_col.unsqueeze(-1)).sum(dim=1).reshape(b, 1, m, de).expand(b, c, m, de)

        upd = self.mlp(torch.cat((en, ctx_row, ctx_col, en * ctx_row, en * ctx_col), dim=-1)).float()

        # 3. MV-Gram decorrelation mixing across co-moving MV partners l -> j (FP32 weights & reduction)
        e_g = _linear_fp32(self.gram_att, z_gram).masked_fill(~mm_ok, -1e4)  # (B, M_j, M_l, H)
        w_g = torch.softmax(e_g, dim=2) * mm_f[:, None, :, None]
        v_g = self.gram_val(en).float().view(b, c, m, h_cnt, dh)  # (B, C, M_l, H, dh)
        ctx_g = torch.einsum("bclhd,bjlh->bcjhd", v_g, w_g).reshape(b, c, m, de)
        upd = upd + self.gram_mlp(torch.cat((en, ctx_g, en * ctx_g), dim=-1)).float()

        return (ef + upd) * pm


class ActionRefinementStep(nn.Module):
    """One pure-neural iterative action-coupling refinement round (`a -> delta_cv -> fb_mv -> a'`)."""

    def __init__(self, d_ch: int, d_edge: int, d_alarm: int) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.d_edge = int(d_edge)
        self.heads = 4 if (self.d_ch % 4 == 0) else 2
        self.dh = self.d_ch // self.heads

        # MV -> CV tentative coupling effect projection (pure neural, zero plant formula!)
        self.mv_prop = nn.Linear(self.d_ch + 1, self.d_ch)
        self.m2c_att_e = nn.Linear(self.d_edge, self.heads, bias=False)
        self.m2c_val_e = nn.Linear(self.d_edge, self.d_ch, bias=False)
        self.m2c_logn = nn.Parameter(torch.tensor(0.35))
        self.m2c_norm = RMSNorm(self.d_ch)

        # CV residual conflict reaction
        self.cv_resid = nn.Sequential(
            nn.Linear(2 * self.d_ch, self.d_ch),
            RMSNorm(self.d_ch),
            nn.SiLU(),
            nn.Linear(self.d_ch, self.d_ch),
        )

        # CV -> MV feedback routing (scale-invariant softmax + RMSNorm)
        self.c2m_att_e = nn.Linear(self.d_edge, self.heads, bias=False)
        self.c2m_att_c = nn.Linear(self.d_ch, self.heads, bias=False)
        self.c2m_val_e = nn.Linear(self.d_edge, self.d_ch, bias=False)
        self.c2m_logn = nn.Parameter(torch.tensor(0.35))
        self.c2m_norm = RMSNorm(self.d_ch)

        # MV latent residual update
        self.mv_upd = nn.Sequential(
            nn.Linear(2 * self.d_ch + d_alarm, self.d_ch),
            RMSNorm(self.d_ch),
            nn.SiLU(),
            nn.Linear(self.d_ch, self.d_ch),
        )
        nn.init.normal_(self.mv_upd[-1].weight, std=0.05)
        nn.init.zeros_(self.mv_upd[-1].bias)
        self.act_proj = nn.Linear(self.d_ch, 1)
        nn.init.normal_(self.act_proj.weight, std=0.05)
        nn.init.zeros_(self.act_proj.bias)

    def precompute_edge(self, edge: torch.Tensor) -> _RefineEdgeCache:
        """Precompute edge-only projections ONCE on `(B, S, C, M, d_edge)` (shared across `L <= refresh` ticks)."""
        b, s, c, m, _ = edge.shape
        h_cnt, dh = self.heads, self.dh
        m2c_raw = self.m2c_val_e(edge)
        c2m_raw = self.c2m_val_e(edge)
        return _RefineEdgeCache(
            m2c_att_e=_linear_fp32(self.m2c_att_e, edge),
            m2c_val_e=torch.tanh(m2c_raw.float()).to(m2c_raw.dtype).view(b, s, c, m, h_cnt, dh),
            c2m_att_e=_linear_fp32(self.c2m_att_e, edge),
            c2m_val_e=torch.tanh(c2m_raw.float()).to(c2m_raw.dtype).view(b, s, c, m, h_cnt, dh),
        )

    def forward_segmented(
        self,
        z_mv: torch.Tensor,
        a_cur: torch.Tensor,
        cv_node: torch.Tensor,
        edge_cache: _RefineEdgeCache,
        plant_alarm: torch.Tensor,
        edge_ctrl_mask: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Segment-grouped refinement (`(B, S, L, ...)` with `(B, S, C, M, ...)` cached edge projections).

        Heavy CV GEMMs execute in active autocast dtype (BF16 Tensor Cores on CUDA); softmax logits,
        edge reductions, RMSNorms, residual streams, and lightweight per-MV action stream (`M <= 20`)
        execute in FP32 for rock-solid BF16 batch-size parity.
        """
        b, s, l_len, c, _ = cv_node.shape
        m = z_mv.shape[3]
        h_cnt, dh = self.heads, self.dh
        ac_type = _autocast_device_type(cv_node.device)
        em_b = edge_ctrl_mask > 0.5  # (B, S, L, C, M)
        ecm_f = edge_ctrl_mask.float()
        cm_f = cv_mask.float()
        mm_f = mv_mask.float()

        # 1. MV -> CV coupling delta via scale-invariant multi-head softmax + FP32 zero-bloat reduction
        z_in = z_mv.float()
        if self.mv_prop.weight.dtype == torch.float32:
            with torch.autocast(ac_type, enabled=False):
                mv_p = self.mv_prop(torch.cat((z_in, a_cur.float().unsqueeze(-1)), dim=-1)) * mm_f[..., None]
        else:
            mv_p = self.mv_prop(
                torch.cat((z_in, a_cur.float().unsqueeze(-1)), dim=-1).to(self.mv_prop.weight.dtype)
            ).float() * mm_f[..., None]
        n_m = ecm_f.sum(dim=4).clamp_min(1.0)  # (B, S, L, C)
        s_m = 1.0 + F.softplus(self.m2c_logn.float()) * torch.log(n_m)[:, :, :, :, None, None]
        att_m2c = (edge_cache.m2c_att_e[:, :, None].float() * s_m).masked_fill(~em_b[..., None], -1e4)
        w_m2c = torch.softmax(att_m2c, dim=4) * ecm_f[..., None]
        mv_p_h = mv_p.view(b, s, l_len, m, h_cnt, dh)
        delta_cv_h = _edge_m2c_reduce(mv_p_h, edge_cache.m2c_val_e, w_m2c)
        has_mv_for_cv = (ecm_f.sum(dim=4, keepdim=True) > 0.5).float()
        delta_cv = self.m2c_norm(delta_cv_h.reshape(b, s, l_len, c, self.d_ch)).float() * has_mv_for_cv * cm_f[..., None]

        # 2. CV residual after tentative MV moves (heavy per-CV GEMM on BF16 Tensor Cores!)
        cv_res = self.cv_resid(torch.cat((cv_node.float(), delta_cv), dim=-1))
        cv_res_w = cv_res * cm_f.to(cv_res.dtype)[..., None]

        # 3. CV -> MV feedback via scale-invariant multi-head softmax + FP32 zero-bloat reduction
        n_c = ecm_f.sum(dim=3).clamp_min(1.0)  # (B, S, L, M)
        s_c = 1.0 + F.softplus(self.c2m_logn.float()) * torch.log(n_c)[:, :, :, None, :, None]
        att_c2m = (
            (edge_cache.c2m_att_e[:, :, None].float() + _linear_fp32(self.c2m_att_c, cv_res_w)[:, :, :, :, None, :]) * s_c
        ).masked_fill(~em_b[..., None], -1e4)
        w_c2m = torch.softmax(att_c2m, dim=3) * ecm_f[..., None]
        cv_res_h = cv_res_w.view(b, s, l_len, c, h_cnt, dh)
        fb_mv_h = _edge_c2m_reduce(cv_res_h, edge_cache.c2m_val_e, w_c2m)
        has_cv_for_mv = (ecm_f.sum(dim=3, keepdim=True).transpose(3, 4) > 0.5).float()
        fb_mv = self.c2m_norm(fb_mv_h.reshape(b, s, l_len, m, self.d_ch)).float() * has_cv_for_mv * mm_f[..., None]

        # 4. MV latent & proposal update (lightweight per-MV final action stream in FP32)
        if self.act_proj.weight.dtype == torch.float32:
            with torch.autocast(ac_type, enabled=False):
                z_next = (z_in + self.mv_upd(torch.cat((z_in, fb_mv, plant_alarm.float()), dim=-1))) * mm_f[..., None]
                a_next = torch.tanh(self.act_proj(z_next).squeeze(-1)) * mm_f
        else:
            wdt = self.act_proj.weight.dtype
            z_next = (
                z_in + self.mv_upd(torch.cat((z_in, fb_mv, plant_alarm.float()), dim=-1).to(wdt)).float()
            ) * mm_f[..., None]
            a_next = torch.tanh(self.act_proj(z_next.to(wdt)).float().squeeze(-1)) * mm_f
        return z_next, a_next

    def forward(
        self,
        z_mv: torch.Tensor,
        a_cur: torch.Tensor,
        cv_node: torch.Tensor,
        edge: torch.Tensor,
        plant_alarm: torch.Tensor,
        edge_ctrl_mask: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, m, _ = edge.shape
        h_cnt, dh = self.heads, self.dh
        em_b = edge_ctrl_mask > 0.5  # (B, C, M)

        # 1. MV -> CV coupling delta via scale-invariant multi-head softmax + RMSNorm
        mv_p = self.mv_prop(torch.cat((z_mv, a_cur.unsqueeze(-1)), dim=-1)) * mv_mask[..., None]
        n_m = edge_ctrl_mask.sum(dim=2).clamp_min(1.0)  # (B, C)
        s_m = 1.0 + F.softplus(self.m2c_logn.float()) * torch.log(n_m)[:, :, None, None]
        att_m2c = (self.m2c_att_e(edge).float() * s_m).masked_fill(~em_b[..., None], -1e4)
        w_m2c = torch.softmax(att_m2c, dim=2) * edge_ctrl_mask[..., None]
        v_m2c = (mv_p[:, None, :, :] * torch.tanh(self.m2c_val_e(edge))).view(b, c, m, h_cnt, dh)
        has_mv_for_cv = (edge_ctrl_mask.sum(dim=2, keepdim=True) > 0.5).float()
        delta_cv_raw = (v_m2c.float() * w_m2c.float().unsqueeze(-1)).sum(dim=2).reshape(b, c, self.d_ch)
        delta_cv = self.m2c_norm(delta_cv_raw) * has_mv_for_cv * cv_mask.float()[..., None]

        # 2. CV residual after tentative MV moves
        cv_res = self.cv_resid(torch.cat((cv_node.float(), delta_cv), dim=-1)).float() * cv_mask.float()[..., None]

        # 3. CV -> MV feedback via scale-invariant multi-head softmax + RMSNorm
        n_c = edge_ctrl_mask.sum(dim=1).clamp_min(1.0)  # (B, M)
        s_c = 1.0 + F.softplus(self.c2m_logn.float()) * torch.log(n_c)[:, None, :, None]
        att_c2m = (
            (_linear_fp32(self.c2m_att_e, edge) + _linear_fp32(self.c2m_att_c, cv_res)[:, :, None, :]) * s_c
        ).masked_fill(~em_b[..., None], -1e4)
        w_c2m = torch.softmax(att_c2m, dim=1) * edge_ctrl_mask.float()[..., None]
        v_c2m = (cv_res[:, :, None, :] * torch.tanh(self.c2m_val_e(edge).float())).view(b, c, m, h_cnt, dh)
        has_cv_for_mv = (edge_ctrl_mask.sum(dim=1, keepdim=True).transpose(1, 2) > 0.5).float()
        fb_mv_raw = (v_c2m.float() * w_c2m.unsqueeze(-1)).sum(dim=1).reshape(b, m, self.d_ch)
        fb_mv = self.c2m_norm(fb_mv_raw) * has_cv_for_mv * mv_mask.float()[..., None]

        # 4. MV latent & proposal update
        z_next = (z_mv.float() + self.mv_upd(torch.cat((z_mv.float(), fb_mv, plant_alarm.float()), dim=-1)).float()) * mv_mask.float()[..., None]
        a_next = torch.tanh(_linear_fp32(self.act_proj, z_next).squeeze(-1)) * mv_mask.float()
        return z_next, a_next


class M5Policy(nn.Module):
    """Standalone deployable pure-neural AIO M.5 universal APC actor.

    ZERO auxiliary SysID heads, ZERO critic weights, ZERO privileged inputs, ZERO formulas.
    Supports both single-tick online rollout (`step_act`) and fast batched chunked backprop
    (`forward_sequence`) with `< 1e-5` FP32 numerical parity.
    """

    def __init__(self, cfg: M5Config) -> None:
        super().__init__()
        self.cfg = cfg
        d_ch, d_edge, n_temp, n_space, n_axial, heads, d_gram, n_refine = cfg.dims
        self.d_ch = d_ch
        self.d_edge = d_edge
        self.d_gram = d_gram
        self.n_refine = n_refine
        self.d_ms = max(24, d_ch // 4)
        self.d_alarm = max(32, d_ch // 2)
        self.route_heads = 4 if (d_ch % 4 == 0) else 2
        self.route_dh = d_ch // self.route_heads
        self._compiled_fns: dict[str, Any] = {}
        self._compile_inference_only: bool = True

        self.register_buffer("lag_bin_mat", _build_lag_bin_matrix(), persistent=False)

        # ---- 1. Per-tick channel embeddings + CascadedMultiScale + GRUCell ----
        if cfg.clean_readout:
            self.cv_in_norm: Optional[RunningStandardize] = RunningStandardize(
                F_CV_V2, momentum=0.002, min_var=1.0, isotropic=False
            )
            self.mv_in_norm: Optional[RunningStandardize] = RunningStandardize(
                F_MV_V2, momentum=0.002, min_var=1.0, isotropic=False
            )
        else:
            self.cv_in_norm = None
            self.mv_in_norm = None
        self.cv_in = nn.Sequential(
            nn.Linear(F_CV_V2, d_ch),
            RMSNorm(d_ch),
            nn.SiLU(),
            nn.Linear(d_ch, d_ch),
        )
        self.mv_in = nn.Sequential(
            nn.Linear(F_MV_V2, d_ch),
            RMSNorm(d_ch),
            nn.SiLU(),
            nn.Linear(d_ch, d_ch),
        )
        self.role_emb = nn.Parameter(torch.randn(2, d_ch) * 0.03)
        self.clock_emb = nn.Linear(1, d_ch)

        if cfg.temporal_mode == "gated_linear":
            self.ms_mem: Optional[CascadedMultiScaleMemory] = None
            self.gru: Optional[FastGRUCell] = None
            self.glr: Optional[SharedGatedLinearRecurrence] = SharedGatedLinearRecurrence(
                d_ch, n_layers=2, tau_min=2.0, tau_max=256.0
            )
        else:
            self.ms_mem = CascadedMultiScaleMemory(d_ch, self.d_ms)
            self.gru = FastGRUCell(d_ch)
            self.glr = None

        # ---- 2. Optional 128-tick Patched Temporal + Spatial Transformer (refresh cadence) ----
        if cfg.use_temporal_transformer:
            self.temp_patch = nn.Linear(cfg.patch * _HIST_TOKEN_DIM, d_ch)
            self.temp_pos = nn.Parameter(torch.randn(1, cfg.window // cfg.patch, d_ch) * 0.02)
            self.temp_blocks = nn.ModuleList([TransformerBlock(d_ch, heads) for _ in range(n_temp)])
            self.temp_norm = RMSNorm(d_ch)
            self.space_blocks = nn.ModuleList([TransformerBlock(d_ch, heads) for _ in range(n_space)])
            self.space_norm = RMSNorm(d_ch)
            self.ctx_out = nn.Linear(d_ch, d_ch, bias=False)
            nn.init.normal_(self.ctx_out.weight, std=0.02)
        else:
            self.temp_patch = None
            self.temp_pos = None
            self.temp_blocks = nn.ModuleList()
            self.temp_norm = None
            self.space_blocks = nn.ModuleList()
            self.space_norm = None
            self.ctx_out = None

        # ---- 3. NeuralMVGram + Gapless Pair Belief Edge Encoder + AxialPairMix ----
        self.gram_enc = nn.Sequential(
            nn.Linear(6, d_gram),
            RMSNorm(d_gram),
            nn.SiLU(),
            nn.Linear(d_gram, d_gram),
        )
        self.edge_cv_proj = nn.Sequential(nn.Linear(d_ch, d_edge, bias=False), RMSNorm(d_edge))
        self.edge_mv_proj = nn.Sequential(nn.Linear(d_ch, d_edge, bias=False), RMSNorm(d_edge))
        if cfg.pair_mem_mode == "learned_gated":
            self.pair_mem: Optional[LearnedGatedPairMemory] = LearnedGatedPairMemory(k_mem=LEARNED_PAIR_K)
            self.edge_lag_pool: Optional[LagPoolEncoder] = None
            self.edge_learned_pool: Optional[LearnedBasisPoolEncoder] = LearnedBasisPoolEncoder(
                d_edge, k_mem=LEARNED_PAIR_K
            )
            pair_stat_dim = LEARNED_PAIR_SUMMARY_DIM
        else:
            self.pair_mem = None
            self.edge_lag_pool = LagPoolEncoder(d_edge)
            self.edge_learned_pool = None
            pair_stat_dim = _PAIR_STAT_DIM
        self.edge_pair_proj = nn.Linear(pair_stat_dim, d_edge)
        self.edge_gram_proj = nn.Sequential(nn.Linear(d_gram, d_edge, bias=False), RMSNorm(d_edge))
        self.edge_mlp = nn.Sequential(
            nn.Linear(5 * d_edge + F_PRIOR_V2, 2 * d_edge),
            RMSNorm(2 * d_edge),
            nn.SiLU(),
            nn.Linear(2 * d_edge, d_edge),
        )
        self.prior_skip = nn.Linear(F_PRIOR_V2, d_edge, bias=False)
        self.pair_skip = nn.Linear(pair_stat_dim, d_edge, bias=False)
        self.axial_blocks = nn.ModuleList([AxialPairMix(d_edge, d_gram) for _ in range(n_axial)])
        self.edge_out_norm = RMSNorm(d_edge)

        # ---- 4. Per-Tick In-Flight MV Pipeline Injection into CVs (Pure Neural!) ----
        self.pipe_k = 4
        self.pipe_edge_w = nn.Linear(d_edge, self.pipe_k * N_LAG_BINS)
        self.pipe_edge_v = nn.Linear(d_edge + self.pipe_k, d_ch)
        self.pipe_att_e = nn.Linear(d_edge, self.route_heads, bias=False)
        self.pipe_logn = nn.Parameter(torch.tensor(0.35))
        self.pipe_norm = RMSNorm(d_ch)
        self.pipe_gate = nn.Linear(d_ch, d_ch, bias=False)
        nn.init.normal_(self.pipe_gate.weight, std=0.05)

        # ---- 5. Per-Tick Urgency, Plant-Wide Alarm & Scale-Invariant Softmax CV->MV Routing ----
        self.urg_proj = nn.Sequential(
            nn.Linear(_URG_FEAT_DIM, d_ch),
            RMSNorm(d_ch),
            nn.SiLU(),
            nn.Linear(d_ch, d_ch),
        )
        self.alarm_proj = nn.Linear(d_ch + _URG_FEAT_DIM, self.d_alarm)
        self.alarm_norm = RMSNorm(2 * self.d_alarm)

        # Controlled CV -> MV multi-head softmax routing
        self.c2m_att_e = nn.Linear(d_edge, self.route_heads, bias=False)
        self.c2m_att_c = nn.Linear(d_ch, self.route_heads, bias=False)
        self.c2m_att_u = nn.Linear(_URG_FEAT_DIM, self.route_heads, bias=False)
        self.c2m_att_m = nn.Linear(d_ch, self.route_heads, bias=False)
        self.c2m_logn = nn.Parameter(torch.tensor(0.40))
        self.c2m_val_c = nn.Linear(d_ch, d_ch, bias=False)
        self.c2m_val_e = nn.Linear(d_edge, d_ch, bias=False)
        self.c2m_norm = RMSNorm(d_ch)

        # Dedicated DV -> MV feedforward softmax routing (zeroed when no DVs exist)
        self.dv_att_e = nn.Linear(d_edge, self.route_heads, bias=False)
        self.dv_att_c = nn.Linear(d_ch, self.route_heads, bias=False)
        self.dv_val_c = nn.Linear(d_ch, d_ch, bias=False)
        self.dv_val_e = nn.Linear(d_edge, d_ch, bias=False)
        self.dv_norm = RMSNorm(d_ch)

        # ---- 6. Action Head (+ optional Pure-Neural Action Refinement / Amplitude Brake) ----
        self.mv_init = nn.Sequential(
            nn.Linear(3 * d_ch + 2 * self.d_alarm, d_ch),
            RMSNorm(d_ch),
            nn.SiLU(),
            nn.Linear(d_ch, d_ch),
        )
        if cfg.clean_readout and n_refine == 0:
            self.act_init_head: Optional[nn.Linear] = None
            self.refine_steps = nn.ModuleList([])
        else:
            self.act_init_head = nn.Linear(d_ch, 1)
            nn.init.normal_(self.act_init_head.weight, std=0.05)
            nn.init.zeros_(self.act_init_head.bias)
            self.refine_steps = nn.ModuleList(
                [ActionRefinementStep(d_ch, d_edge, 2 * self.d_alarm) for _ in range(n_refine)]
            )

        # ---- 6.5. Optional Closed-Loop Intent Working Memory (M.5 V4.3 Pillar 1) ----
        self.d_int = intent_memory_dim(d_ch)
        if cfg.use_intent_memory:
            self.intent_mem: Optional[IntentWorkingMemory] = IntentWorkingMemory(
                d_ch=d_ch,
                d_mv_obs=F_MV_V2,
                d_alarm=2 * self.d_alarm,
                d_int=self.d_int,
            )
        else:
            self.intent_mem = None

        if cfg.clean_readout:
            self.mu_norm: Optional[RMSNorm] = None
            self.mu_center: Optional[RunningStandardize] = RunningStandardize(
                d_ch, scale_inv_sqrt=True, momentum=0.002, min_var=0.05, isotropic=True
            )
            self.mu_head = nn.Linear(d_ch, 1)
            nn.init.normal_(self.mu_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.mu_head.bias)
            self.amp_brake: Optional[nn.Sequential] = None
        else:
            self.mu_norm = RMSNorm(d_ch)
            self.mu_center = None
            self.mu_head = nn.Linear(d_ch, 1)
            nn.init.normal_(self.mu_head.weight, std=0.12)
            nn.init.zeros_(self.mu_head.bias)
            # Smooth learned amplitude brake (NO hard deadband=0.10 paralysis!)
            self.amp_brake = nn.Sequential(
                nn.Linear(d_ch + 2 * self.d_alarm, max(32, d_ch // 2)),
                nn.SiLU(),
                nn.Linear(max(32, d_ch // 2), 1),
            )
            nn.init.normal_(self.amp_brake[-1].weight, std=0.02)
            nn.init.constant_(self.amp_brake[-1].bias, 1.5)  # sigmoid(1.5) = 0.82 -> zero cold-start paralysis

        # Bounded per-MV log_std head (maps strictly to [sigma_min, sigma_max] = [0.15, 0.35])
        self.log_std_head = nn.Linear(d_ch, 1)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.zeros_(self.log_std_head.bias)  # sigmoid(0) = 0.5 -> midpoint sigma = 0.25

    def set_running_stats_frozen(self, frozen: bool) -> None:
        """Toggle `freeze_stats` on all `RunningStandardize` submodules (e.g. during PPO epochs)."""
        flag = bool(frozen)
        for mod in self.modules():
            if isinstance(mod, RunningStandardize):
                mod.freeze_stats = flag

    def compile_modules(
        self,
        mode: str = "default",
        *,
        dynamic: bool = True,
        fullgraph: bool = False,
        backend: str = "inductor",
        inference_only: bool = True,
    ) -> M5Policy:
        """Opt-in `torch.compile` on pure-tensor hot paths (zero dataclass mutation or state_dict pollution).

        Compiles `_compute_slow_context`, `_precompute_edge_cache`, `_fast_readout_segmented`, and
        pair/temporal step kernels with `dynamic=True` so varying `(C, M)` plant shapes (`12x5`,
        `24x10`, `48x20`, mech, comp) reuse compiled kernels without recompilation thrash.

        When `inference_only=True` (default), compiled kernels are dispatched ONLY during eval +
        no-grad inference (`not self.training and not torch.is_grad_enabled()`) and fall back to
        eager execution during training / autograd backward (preventing TorchInductor recompilation
        storms from variable distillation chunks and `torch.utils.checkpoint.checkpoint` when
        `grad_ckpt=True`).
        """
        self._compile_inference_only = bool(inference_only)
        if not hasattr(torch, "compile"):
            return self
        try:
            import torch._dynamo as _dynamo

            if int(getattr(_dynamo.config, "cache_size_limit", 0)) < 32:
                _dynamo.config.cache_size_limit = 32
        except Exception:
            pass
        kw: dict[str, Any] = dict(backend=backend, dynamic=dynamic, fullgraph=fullgraph)
        if backend == "inductor":
            kw["mode"] = mode
        fns: dict[str, Any] = {
            "slow_context": torch.compile(self._compute_slow_context_impl, **kw),
            "precompute_edge": torch.compile(self._precompute_edge_cache_flat_impl, **kw),
        }
        if self.cfg.use_intent_memory:
            assert self.intent_mem is not None
            fns["fast_readout_trunk"] = torch.compile(self._fast_readout_trunk_segmented_flat_impl, **kw)
            fns["intent_mem_step"] = torch.compile(self.intent_mem.step, **kw)
            fns["action_heads"] = torch.compile(self._apply_action_heads, **kw)
        else:
            fns["fast_readout"] = torch.compile(self._fast_readout_segmented_flat_impl, **kw)
        if self.cfg.pair_mem_mode == "learned_gated":
            assert self.pair_mem is not None
            fns["learned_pair_step"] = torch.compile(self.pair_mem.step_tensors, **kw)
            fns["learned_pair_assemble"] = torch.compile(self.pair_mem.assemble_features, **kw)
        else:
            fns["update_pair_gram"] = torch.compile(self._update_pair_and_gram_step_impl, **kw)
        if self.cfg.temporal_mode == "gated_linear":
            assert self.glr is not None
            fns["glr_step"] = torch.compile(self.glr.step, **kw)
        self._compiled_fns = fns
        return self

    def _get_compiled(self, key: str, fallback: Any) -> Any:
        """Return compiled fast-path callable when eligible, or eager `fallback`."""
        if not self._compiled_fns:
            return fallback
        if self._compile_inference_only and (self.training or torch.is_grad_enabled()):
            return fallback
        return self._compiled_fns.get(key, fallback)

    def uncompile_modules(self) -> M5Policy:
        """Clear compiled fast-path wrappers (returns `self` to eager execution)."""
        self._compiled_fns.clear()
        self._compile_inference_only = True
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> M5Policy:
        saved = self._compiled_fns
        self._compiled_fns = {}
        try:
            cls = self.__class__
            dup = cls.__new__(cls)
            memo[id(self)] = dup
            for k, v in self.__dict__.items():
                setattr(dup, k, copy.deepcopy(v, memo))
            dup._compiled_fns = {}
            dup._compile_inference_only = True
            return dup
        finally:
            self._compiled_fns = saved

    def init_state(
        self,
        batch: int,
        nc: int,
        nm: int,
        *,
        device: Optional[torch.device | str] = None,
    ) -> M5State:
        """Create a zero-initialized causal `M5State` for `(batch, nc, nm)` in FP32."""
        dev = next(self.parameters()).device if device is None else torch.device(device)
        f32 = torch.float32
        n_tot = nc + nm
        hist_ring = (
            torch.zeros((batch, n_tot, self.cfg.window, _HIST_TOKEN_DIM), device=dev, dtype=f32)
            if self.cfg.use_temporal_transformer
            else None
        )
        if self.cfg.pair_mem_mode == "learned_gated":
            assert self.pair_mem is not None
            learned_pair_state: Optional[LearnedPairState] = self.pair_mem.init_state(batch, nc, nm, device=dev)
            pair_fast = torch.zeros((batch, 0, 0, 2, 0), device=dev, dtype=f32)
            u2_fast = torch.zeros((batch, 0, 0), device=dev, dtype=f32)
            y2_fast = torch.zeros((batch, 0, 2), device=dev, dtype=f32)
            pair_slow = torch.zeros((batch, 0, 0, 2, 0), device=dev, dtype=f32)
            u2_slow = torch.zeros((batch, 0, 0), device=dev, dtype=f32)
            y2_slow = torch.zeros((batch, 0, 2), device=dev, dtype=f32)
            pair_excit = torch.zeros((batch, 0, 0, 2, 0), device=dev, dtype=f32)
            u2_excit = torch.zeros((batch, 0, 0), device=dev, dtype=f32)
            y2_excit = torch.zeros((batch, 0, 2), device=dev, dtype=f32)
            excit_count = torch.zeros((batch, 0, 0), device=dev, dtype=f32)
            gram_fast = torch.zeros((batch, 0, 0), device=dev, dtype=f32)
            gram_slow = torch.zeros((batch, 0, 0), device=dev, dtype=f32)
            gram_excit = torch.zeros((batch, 0, 0), device=dev, dtype=f32)
            gram_u2_fast = torch.zeros((batch, 0), device=dev, dtype=f32)
            gram_u2_slow = torch.zeros((batch, 0), device=dev, dtype=f32)
            gram_u2_excit = torch.zeros((batch, 0), device=dev, dtype=f32)
        else:
            learned_pair_state = None
            pair_fast = torch.zeros((batch, nc, nm, 2, N_LAG_BINS), device=dev, dtype=f32)
            u2_fast = torch.zeros((batch, nm, N_LAG_BINS), device=dev, dtype=f32)
            y2_fast = torch.zeros((batch, nc, 2), device=dev, dtype=f32)
            pair_slow = torch.zeros((batch, nc, nm, 2, N_LAG_BINS), device=dev, dtype=f32)
            u2_slow = torch.zeros((batch, nm, N_LAG_BINS), device=dev, dtype=f32)
            y2_slow = torch.zeros((batch, nc, 2), device=dev, dtype=f32)
            pair_excit = torch.zeros((batch, nc, nm, 2, N_LAG_BINS), device=dev, dtype=f32)
            u2_excit = torch.zeros((batch, nm, N_LAG_BINS), device=dev, dtype=f32)
            y2_excit = torch.zeros((batch, nc, 2), device=dev, dtype=f32)
            excit_count = torch.zeros((batch, nm, N_LAG_BINS), device=dev, dtype=f32)
            gram_fast = torch.zeros((batch, nm, nm), device=dev, dtype=f32)
            gram_slow = torch.zeros((batch, nm, nm), device=dev, dtype=f32)
            gram_excit = torch.zeros((batch, nm, nm), device=dev, dtype=f32)
            gram_u2_fast = torch.zeros((batch, nm), device=dev, dtype=f32)
            gram_u2_slow = torch.zeros((batch, nm), device=dev, dtype=f32)
            gram_u2_excit = torch.zeros((batch, nm), device=dev, dtype=f32)

        if self.cfg.temporal_mode == "gated_linear":
            assert self.glr is not None
            glr_h: Optional[torch.Tensor] = self.glr.init_state(batch, n_tot, device=dev)
            ms_e1 = torch.zeros((batch, 0, 3, self.d_ms), device=dev, dtype=f32)
            ms_e2 = torch.zeros((batch, 0, 3, self.d_ms), device=dev, dtype=f32)
            gru_h = torch.zeros((batch, 0, self.d_ch), device=dev, dtype=f32)
        else:
            glr_h = None
            ms_e1 = torch.zeros((batch, n_tot, 3, self.d_ms), device=dev, dtype=f32)
            ms_e2 = torch.zeros((batch, n_tot, 3, self.d_ms), device=dev, dtype=f32)
            gru_h = torch.zeros((batch, n_tot, self.d_ch), device=dev, dtype=f32)

        if self.cfg.use_intent_memory:
            assert self.intent_mem is not None
            intent_h: Optional[torch.Tensor] = self.intent_mem.init_state(batch, nm, dev)
        else:
            intent_h = None

        return M5State(
            tick=0,
            has_ctx=False,
            du_ring=torch.zeros((batch, nm, W_PIPE), device=dev, dtype=f32),
            pair_fast=pair_fast,
            u2_fast=u2_fast,
            y2_fast=y2_fast,
            pair_slow=pair_slow,
            u2_slow=u2_slow,
            y2_slow=y2_slow,
            pair_excit=pair_excit,
            u2_excit=u2_excit,
            y2_excit=y2_excit,
            excit_count=excit_count,
            gram_fast=gram_fast,
            gram_slow=gram_slow,
            gram_excit=gram_excit,
            gram_u2_fast=gram_u2_fast,
            gram_u2_slow=gram_u2_slow,
            gram_u2_excit=gram_u2_excit,
            ms_e1=ms_e1,
            ms_e2=ms_e2,
            gru_h=gru_h,
            hist_ring=hist_ring,
            cached_edge=torch.zeros((batch, nc, nm, self.d_edge), device=dev, dtype=f32),
            cached_ctx_cv=torch.zeros((batch, nc, self.d_ch), device=dev, dtype=f32),
            cached_ctx_mv=torch.zeros((batch, nm, self.d_ch), device=dev, dtype=f32),
            glr_h=glr_h,
            learned_pair_state=learned_pair_state,
            intent_h=intent_h,
        )

    @staticmethod
    def _ac_type(device: torch.device) -> str:
        return device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"

    def _pack_hist_token(self, cv_feat: torch.Tensor, mv_feat: torch.Tensor) -> torch.Tensor:
        """Pad `cv_feat (..., C, F_CV_V2)` and `mv_feat (..., M, F_MV_V2)` to shared `_HIST_TOKEN_DIM`."""
        pad_mv = _HIST_TOKEN_DIM - F_MV_V2
        if pad_mv > 0:
            mv_pad = F.pad(mv_feat, (0, pad_mv))
        else:
            mv_pad = mv_feat
        return torch.cat((cv_feat, mv_pad), dim=-2)

    def _update_pair_and_gram_step_impl(
        self,
        dy_innov: torch.Tensor,
        d2y_innov: torch.Tensor,
        du_innov: torch.Tensor,
        u_pipe: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        pair_fast: torch.Tensor,
        u2_fast: torch.Tensor,
        y2_fast: torch.Tensor,
        pair_slow: torch.Tensor,
        u2_slow: torch.Tensor,
        y2_slow: torch.Tensor,
        pair_excit: torch.Tensor,
        u2_excit: torch.Tensor,
        y2_excit: torch.Tensor,
        excit_count: torch.Tensor,
        gram_fast: torch.Tensor,
        gram_slow: torch.Tensor,
        gram_excit: torch.Tensor,
        gram_u2_fast: torch.Tensor,
        gram_u2_slow: torch.Tensor,
        gram_u2_excit: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Exact FP32 single-step update of gapless dual-EMA + excitation-gated pair & MV-Gram beliefs."""
        gf = float(self.cfg.gamma_fast)
        gs = float(self.cfg.gamma_slow)
        alpha_ex = float(self.cfg.excit_alpha)
        e_ref_sq = float(self.cfg.excit_ref) ** 2

        cm = cv_mask.float()
        mm = mv_mask.float()
        pm = cm[:, :, None] * mm[:, None, :]  # (B, C, M)
        mm2 = mm[:, :, None] * mm[:, None, :]  # (B, M, M)

        y_pair = torch.stack((dy_innov.float(), d2y_innov.float()), dim=-1) * cm[:, :, None]  # (B, C, 2)
        up = u_pipe.float() * mm[:, :, None]  # (B, M, 15)
        du = du_innov.float() * mm  # (B, M)

        # Outer product correlating BOTH dy and d2y against all 15 gapless lagged MV bins
        phi = y_pair[:, :, None, :, None] * up[:, None, :, None, :] * pm[:, :, :, None, None]
        e_u = up.pow(2)  # (B, M, 15)
        e_y = y_pair.pow(2)  # (B, C, 2)

        # 1. Fast EMA (gamma=0.88)
        pair_fast = gf * pair_fast + (1.0 - gf) * phi
        u2_fast = gf * u2_fast + (1.0 - gf) * e_u
        y2_fast = gf * y2_fast + (1.0 - gf) * e_y

        # 2. Slow EMA (gamma=0.988)
        pair_slow = gs * pair_slow + (1.0 - gs) * phi
        u2_slow = gs * u2_slow + (1.0 - gs) * e_u
        y2_slow = gs * y2_slow + (1.0 - gs) * e_y

        # 3. Quadratic Excitation-Gated Persistent Pair Memory:
        #    When MV excitation e_u -> 0 (quiet closed-loop regulation), g_u -> 0 and pair_excit
        #    FREEZES its identified belief instead of decaying into closed-loop sign inversion!
        e_u_sq = e_u.pow(2)
        g_u = (alpha_ex * e_u_sq / (e_u_sq + e_ref_sq)).clamp(0.0, 0.25) * mm[:, :, None]  # (B, M, 15)
        g_u_exp = g_u[:, None, :, None, :]  # (B, 1, M, 1, 15)
        pair_excit = (1.0 - g_u_exp) * pair_excit + g_u_exp * phi
        u2_excit = (1.0 - g_u) * u2_excit + g_u * e_u
        g_plant = g_u.amax(dim=(1, 2))[:, None, None]  # (B, 1, 1) -> 0 when entire plant is quiet
        y2_excit = (1.0 - g_plant) * y2_excit + g_plant * e_y
        excit_count = (excit_count + e_u).clamp_max(1e6)

        # 4. NeuralMVGram (MV x MV co-movement EMA: fast, slow, excitation-gated)
        du_outer = (du[:, :, None] * du[:, None, :]) * mm2
        du_sq = du.pow(2)
        gram_fast = gf * gram_fast + (1.0 - gf) * du_outer
        gram_u2_fast = gf * gram_u2_fast + (1.0 - gf) * du_sq
        gram_slow = gs * gram_slow + (1.0 - gs) * du_outer
        gram_u2_slow = gs * gram_u2_slow + (1.0 - gs) * du_sq

        e_du_sq = du_sq.pow(2)
        g_m = (alpha_ex * e_du_sq / (e_du_sq + e_ref_sq)).clamp(0.0, 0.25) * mm
        g_mm = torch.maximum(g_m[:, :, None], g_m[:, None, :]) * mm2
        gram_excit = (1.0 - g_mm) * gram_excit + g_mm * du_outer
        gram_u2_excit = (1.0 - g_m) * gram_u2_excit + g_m * du_sq

        return (
            pair_fast,
            u2_fast,
            y2_fast,
            pair_slow,
            u2_slow,
            y2_slow,
            pair_excit,
            u2_excit,
            y2_excit,
            excit_count,
            gram_fast,
            gram_slow,
            gram_excit,
            gram_u2_fast,
            gram_u2_slow,
            gram_u2_excit,
        )

    def _update_pair_and_gram_step(
        self,
        *,
        dy_innov: torch.Tensor,
        d2y_innov: torch.Tensor,
        du_innov: torch.Tensor,
        u_pipe: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        pair_fast: torch.Tensor,
        u2_fast: torch.Tensor,
        y2_fast: torch.Tensor,
        pair_slow: torch.Tensor,
        u2_slow: torch.Tensor,
        y2_slow: torch.Tensor,
        pair_excit: torch.Tensor,
        u2_excit: torch.Tensor,
        y2_excit: torch.Tensor,
        excit_count: torch.Tensor,
        gram_fast: torch.Tensor,
        gram_slow: torch.Tensor,
        gram_excit: torch.Tensor,
        gram_u2_fast: torch.Tensor,
        gram_u2_slow: torch.Tensor,
        gram_u2_excit: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        fn = self._get_compiled("update_pair_gram", self._update_pair_and_gram_step_impl)
        return fn(
            dy_innov,
            d2y_innov,
            du_innov,
            u_pipe,
            cv_mask,
            mv_mask,
            pair_fast,
            u2_fast,
            y2_fast,
            pair_slow,
            u2_slow,
            y2_slow,
            pair_excit,
            u2_excit,
            y2_excit,
            excit_count,
            gram_fast,
            gram_slow,
            gram_excit,
            gram_u2_fast,
            gram_u2_slow,
            gram_u2_excit,
        )

    @staticmethod
    def _assemble_pair_and_gram_features(
        pair_fast: torch.Tensor,
        u2_fast: torch.Tensor,
        y2_fast: torch.Tensor,
        pair_slow: torch.Tensor,
        u2_slow: torch.Tensor,
        y2_slow: torch.Tensor,
        pair_excit: torch.Tensor,
        u2_excit: torch.Tensor,
        y2_excit: torch.Tensor,
        excit_count: torch.Tensor,
        gram_fast: torch.Tensor,
        gram_slow: torch.Tensor,
        gram_excit: torch.Tensor,
        gram_u2_fast: torch.Tensor,
        gram_u2_slow: torch.Tensor,
        gram_u2_excit: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert raw FP32 pair/gram accumulators into normalized `(pair_stats (..., C, M, 135), gram_raw (..., M, M, 6))`."""
        eps = 0.002

        def _corr2(p: torch.Tensor, u2: torch.Tensor, y2: torch.Tensor) -> torch.Tensor:
            den = torch.sqrt((y2[..., :, None, :, None] + eps) * (u2[..., None, :, None, :] + eps))
            return (p / den).clamp(-1.0, 1.0)  # (..., C, M, 2, 15)

        c_fast_2 = _corr2(pair_fast, u2_fast, y2_fast)
        c_slow_2 = _corr2(pair_slow, u2_slow, y2_slow)
        c_ex_2 = _corr2(pair_excit, u2_excit, y2_excit)
        g_ex_2 = symlog(pair_excit / (u2_excit[..., None, :, None, :] + 0.01))  # (..., C, M, 2, 15)
        nc = pair_fast.shape[-4]
        conf = (torch.log1p(excit_count) / 6.0).unsqueeze(-3).expand(*pair_fast.shape[:-4], nc, -1, -1)
        pm = (cv_mask[..., :, None] * mv_mask[..., None, :])[..., None]
        # Per-lag-bin structured stats: (..., C, M, 15, 9) -> flattened to (..., C, M, 135)
        bin_stats = torch.stack(
            (
                c_fast_2[..., 0, :],
                c_fast_2[..., 1, :],
                c_slow_2[..., 0, :],
                c_slow_2[..., 1, :],
                c_ex_2[..., 0, :],
                c_ex_2[..., 1, :],
                g_ex_2[..., 0, :],
                g_ex_2[..., 1, :],
                conf,
            ),
            dim=-1,
        ) * pm[..., None]
        pair_stats = bin_stats.flatten(-2)  # (..., C, M, 135)

        def _gcos(g: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
            den = torch.sqrt((u2[..., :, None] + eps) * (u2[..., None, :] + eps))
            return (g / den).clamp(-1.0, 1.0)

        mm2 = (mv_mask[..., :, None] * mv_mask[..., None, :])[..., None]
        gram_raw = torch.stack(
            (
                symlog(gram_fast),
                _gcos(gram_fast, gram_u2_fast),
                symlog(gram_slow),
                _gcos(gram_slow, gram_u2_slow),
                symlog(gram_excit),
                _gcos(gram_excit, gram_u2_excit),
            ),
            dim=-1,
        ) * mm2
        return pair_stats, gram_raw

    def _compute_slow_context_impl(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        pair_stats: torch.Tensor,
        gram_raw: torch.Tensor,
        prior: torch.Tensor,
        dt: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        hist_window: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refresh-cadence slow blocks: Optional Temporal/Spatial Transformer + EdgeEncoder + AxialPairMix.

        Runs heavy GEMMs & SDPA under CUDA BF16 autocast while guarding CUDA's 65,535 grid-dim limit
        via `_SDPA_MAX_BATCH` chunking and keeping reductions, norms, and residuals numerically exact.
        """
        b, c, _ = h_cv.shape
        m = h_mv.shape[1]
        n = c + m
        use_ckpt = bool(self.cfg.grad_ckpt and self.training and torch.is_grad_enabled())
        max_sdpa = max(1, int(_SDPA_MAX_BATCH))

        # 1. Optional 128-tick patched Temporal + Spatial Transformer
        if self.cfg.use_temporal_transformer and hist_window is not None and self.temp_patch is not None:
            assert (
                self.temp_pos is not None
                and self.temp_norm is not None
                and self.space_norm is not None
                and self.ctx_out is not None
            )
            p_len = self.cfg.patch
            n_patches = self.cfg.window // p_len
            bn = b * n
            # hist_window: (B, N, W, _HIST_TOKEN_DIM) -> (B * N, n_patches, patch * dim)
            patches = hist_window.reshape(bn, n_patches, p_len * _HIST_TOKEN_DIM)
            add = torch.cat(
                (self.role_emb[0].float().expand(b, c, -1), self.role_emb[1].float().expand(b, m, -1)),
                dim=1,
            )
            log_dt = torch.log(dt.reshape(b, 1).float().clamp_min(1e-4))
            add_flat = (add + _linear_fp32(self.clock_emb, log_dt)[:, None, :]).reshape(bn, 1, self.d_ch)
            t_pos = self.temp_pos.float()

            if bn <= max_sdpa:
                x_t = self.temp_patch(patches).float() + t_pos + add_flat
                for blk in self.temp_blocks:
                    x_t = checkpoint(blk, x_t, use_reentrant=False) if use_ckpt else blk(x_t)
                x_s = self.temp_norm(x_t[:, -1]).reshape(b, n, self.d_ch)
            else:
                t_chunks: list[torch.Tensor] = []
                for s0 in range(0, bn, max_sdpa):
                    s1 = min(bn, s0 + max_sdpa)
                    x_c = self.temp_patch(patches[s0:s1]).float() + t_pos + add_flat[s0:s1]
                    for blk in self.temp_blocks:
                        x_c = checkpoint(blk, x_c, use_reentrant=False) if use_ckpt else blk(x_c)
                    t_chunks.append(self.temp_norm(x_c[:, -1]))
                x_s = torch.cat(t_chunks, dim=0).reshape(b, n, self.d_ch)

            full_mask = torch.cat((cv_mask.float(), mv_mask.float()), dim=1)  # (B, N)
            # Additive SDPA mask masking inactive channel keys (always unmasks self to prevent NaN)
            key_ok = (full_mask > 0.5)[:, None, None, :]  # (B, 1, 1, N)
            eye = torch.eye(n, device=x_s.device, dtype=torch.bool)[None, None, :, :]
            sp_mask = torch.where(key_ok | eye, 0.0, -1e4).to(x_s.dtype)
            sp_heads = self.space_blocks[0].heads if len(self.space_blocks) > 0 else 1
            sp_step = min(max_sdpa, max(1, (2 * max_sdpa - 1) // max(1, sp_heads)))
            if b <= sp_step:
                for blk in self.space_blocks:
                    if use_ckpt:
                        x_s = checkpoint(blk, x_s, sp_mask, use_reentrant=False)
                    else:
                        x_s = blk(x_s, attn_mask=sp_mask)
            else:
                sp_chunks: list[torch.Tensor] = []
                for s0 in range(0, b, sp_step):
                    s1 = min(b, s0 + sp_step)
                    xc = x_s[s0:s1]
                    mc = sp_mask[s0:s1]
                    for blk in self.space_blocks:
                        if use_ckpt:
                            xc = checkpoint(blk, xc, mc, use_reentrant=False)
                        else:
                            xc = blk(xc, attn_mask=mc)
                    sp_chunks.append(xc)
                x_s = torch.cat(sp_chunks, dim=0)
            x_ctx = self.ctx_out(self.space_norm(x_s)).float() * full_mask[:, :, None]
            ctx_cv = x_ctx[:, :c]
            ctx_mv = x_ctx[:, c:]
        else:
            ctx_cv = torch.zeros_like(h_cv, dtype=torch.float32)
            ctx_mv = torch.zeros_like(h_mv, dtype=torch.float32)

        # 2. NeuralMVGram encoding + edge initialization (FP32 reductions, tiny per-channel projs & skips)
        hc = h_cv.float() + ctx_cv
        hm = h_mv.float() + ctx_mv
        cm_f = cv_mask.float()
        mm_f = mv_mask.float()
        z_gram = self.gram_enc(gram_raw.float()).float()
        gram_mv_sum = (z_gram * mm_f[:, None, :, None]).sum(dim=2) / mm_f.sum(dim=1, keepdim=True).clamp_min(1.0)[:, :, None]

        # Per-channel refresh projections operate only on (B*R, C) / (B*R, M) (<0.1% FLOPs) before broadcast
        # across all C*M edges; running them in FP32 prevents a 1-ULP flip from cloning across entire rows/cols!
        ac_type = _autocast_device_type(hc.device)
        if self.edge_cv_proj[0].weight.dtype == torch.float32:
            with torch.autocast(ac_type, enabled=False):
                ec_c = self.edge_cv_proj(hc)
                em_m = self.edge_mv_proj(hm)
                eg_m = self.edge_gram_proj(gram_mv_sum)
        else:
            wdt = self.edge_cv_proj[0].weight.dtype
            ec_c = self.edge_cv_proj(hc.to(wdt)).float()
            em_m = self.edge_mv_proj(hm.to(wdt)).float()
            eg_m = self.edge_gram_proj(gram_mv_sum.to(wdt)).float()

        edge_max = max(1, int(_EDGE_INIT_MAX_EDGES))
        edge_chunk = max(1, int(_EDGE_INIT_CHUNK_EDGES))
        pm = (cm_f[:, :, None] * mm_f[:, None, :])[..., None]
        if (b * c * m) <= edge_max or b <= 1:
            e = (
                checkpoint(
                    self._edge_init_chunk,
                    ec_c,
                    em_m,
                    eg_m,
                    pair_stats,
                    prior,
                    cm_f,
                    mm_f,
                    use_reentrant=False,
                )
                if use_ckpt
                else self._edge_init_chunk(ec_c, em_m, eg_m, pair_stats, prior, cm_f, mm_f)
            )
        else:
            b_step = max(1, edge_chunk // max(1, c * m))
            if not torch.is_grad_enabled():
                e = torch.empty((b, c, m, self.d_edge), device=hc.device, dtype=torch.float32)
                for s0 in range(0, b, b_step):
                    s1 = min(b, s0 + b_step)
                    e[s0:s1] = self._edge_init_chunk(
                        ec_c[s0:s1],
                        em_m[s0:s1],
                        eg_m[s0:s1],
                        pair_stats[s0:s1],
                        prior[s0:s1],
                        cm_f[s0:s1],
                        mm_f[s0:s1],
                    )
            else:
                e_chunks: list[torch.Tensor] = []
                for s0 in range(0, b, b_step):
                    s1 = min(b, s0 + b_step)
                    e_args = (
                        ec_c[s0:s1],
                        em_m[s0:s1],
                        eg_m[s0:s1],
                        pair_stats[s0:s1],
                        prior[s0:s1],
                        cm_f[s0:s1],
                        mm_f[s0:s1],
                    )
                    if use_ckpt:
                        e_chunks.append(checkpoint(self._edge_init_chunk, *e_args, use_reentrant=False))
                    else:
                        e_chunks.append(self._edge_init_chunk(*e_args))
                e = torch.cat(e_chunks, dim=0)

        # 3. Pairformer AxialPairMix blocks (row + column + MV-Gram decorrelation) with batch-overflow guard
        ax_heads = self.axial_blocks[0].heads if len(self.axial_blocks) > 0 else 1
        ax_factor = max(1, c, m, ax_heads)
        if b * ax_factor <= max_sdpa and ((b * c * m) <= edge_max or b <= 1):
            for ax in self.axial_blocks:
                if use_ckpt:
                    e = checkpoint(ax, e, z_gram, cm_f, mm_f, use_reentrant=False)
                else:
                    e = ax(e, z_gram, cm_f, mm_f)
        else:
            ax_step = max(1, max_sdpa // ax_factor)
            if (b * c * m) > edge_max:
                ax_step = min(ax_step, max(1, edge_chunk // max(1, c * m)))
            if not torch.is_grad_enabled():
                for s0 in range(0, b, ax_step):
                    s1 = min(b, s0 + ax_step)
                    ec_i = e[s0:s1]
                    zg_i = z_gram[s0:s1]
                    cm_i = cm_f[s0:s1]
                    mm_i = mm_f[s0:s1]
                    for ax in self.axial_blocks:
                        ec_i = ax(ec_i, zg_i, cm_i, mm_i)
                    e[s0:s1] = ec_i
            else:
                ax_chunks: list[torch.Tensor] = []
                for s0 in range(0, b, ax_step):
                    s1 = min(b, s0 + ax_step)
                    ec_i = e[s0:s1]
                    zg_i = z_gram[s0:s1]
                    cm_i = cm_f[s0:s1]
                    mm_i = mm_f[s0:s1]
                    for ax in self.axial_blocks:
                        if use_ckpt:
                            ec_i = checkpoint(ax, ec_i, zg_i, cm_i, mm_i, use_reentrant=False)
                        else:
                            ec_i = ax(ec_i, zg_i, cm_i, mm_i)
                    ax_chunks.append(ec_i)
                e = torch.cat(ax_chunks, dim=0)
        e = self.edge_out_norm(e).float() * pm
        return e, ctx_cv, ctx_mv

    def _edge_init_chunk(
        self,
        ec_c: torch.Tensor,
        em_m: torch.Tensor,
        eg_m: torch.Tensor,
        pair_stats: torch.Tensor,
        prior: torch.Tensor,
        cm_f: torch.Tensor,
        mm_f: torch.Tensor,
    ) -> torch.Tensor:
        """Per-batch-slice edge initialization (`el_proj + ep_proj + edge_mlp + prior_skip + pair_skip`)."""
        b_i, c, _ = ec_c.shape
        m = em_m.shape[1]
        ec_proj = ec_c[:, :, None, :].expand(b_i, c, m, self.d_edge)
        em_proj = em_m[:, None, :, :].expand(b_i, c, m, self.d_edge)
        eg_proj = eg_m[:, None, :, :].expand(b_i, c, m, self.d_edge)
        ps_f = pair_stats.float()
        if self.cfg.pair_mem_mode == "learned_gated":
            assert self.edge_learned_pool is not None
            el_proj = self.edge_learned_pool(ps_f)
        else:
            assert self.edge_lag_pool is not None
            el_proj = self.edge_lag_pool(ps_f.reshape(b_i, c, m, N_LAG_BINS, LagPoolEncoder.BIN_FEAT_DIM))
        ep_proj = self.edge_pair_proj(ps_f).float()
        pr_f = prior.float()
        e_i = (
            self.edge_mlp(torch.cat((ec_proj, em_proj, el_proj, ep_proj, eg_proj, pr_f), dim=-1)).float()
            + el_proj
            + self.prior_skip(pr_f).float()
            + self.pair_skip(ps_f).float()
        )
        pm_i = (cm_f[:, :, None] * mm_f[:, None, :])[..., None]
        return e_i * pm_i

    def _compute_slow_context(
        self,
        *,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        pair_stats: torch.Tensor,
        gram_raw: torch.Tensor,
        prior: torch.Tensor,
        dt: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        hist_window: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fn = self._get_compiled("slow_context", self._compute_slow_context_impl)
        b, c, _ = h_cv.shape
        m = h_mv.shape[1]
        edge_max = max(1, int(_EDGE_INIT_MAX_EDGES))
        # When `slow_context` is torch.compiled (dynamic=True), slice huge batches OUTSIDE the
        # compiled graph so Dynamo never specializes/unrolls `range(0, SymInt(b), b_step)` and
        # every chunk reuses the single compiled dynamic graph with bounded peak VRAM.
        if fn is not self._compute_slow_context_impl and b > 1 and (b * c * m) > edge_max:
            edge_chunk = max(1, int(_EDGE_INIT_CHUNK_EDGES))
            b_step = max(1, edge_chunk // max(1, c * m))
            if not torch.is_grad_enabled():
                e_out = torch.empty((b, c, m, self.d_edge), device=h_cv.device, dtype=torch.float32)
                cc_out = torch.empty((b, c, self.d_ch), device=h_cv.device, dtype=torch.float32)
                cm_out = torch.empty((b, m, self.d_ch), device=h_cv.device, dtype=torch.float32)
                for s0 in range(0, b, b_step):
                    s1 = min(b, s0 + b_step)
                    e_i, cc_i, cm_i = fn(
                        h_cv[s0:s1],
                        h_mv[s0:s1],
                        pair_stats[s0:s1],
                        gram_raw[s0:s1],
                        prior[s0:s1],
                        dt[s0:s1],
                        cv_mask[s0:s1],
                        mv_mask[s0:s1],
                        None if hist_window is None else hist_window[s0:s1],
                    )
                    e_out[s0:s1] = e_i
                    cc_out[s0:s1] = cc_i
                    cm_out[s0:s1] = cm_i
                return e_out, cc_out, cm_out
            e_list: list[torch.Tensor] = []
            cc_list: list[torch.Tensor] = []
            cm_list: list[torch.Tensor] = []
            for s0 in range(0, b, b_step):
                s1 = min(b, s0 + b_step)
                e_i, cc_i, cm_i = fn(
                    h_cv[s0:s1],
                    h_mv[s0:s1],
                    pair_stats[s0:s1],
                    gram_raw[s0:s1],
                    prior[s0:s1],
                    dt[s0:s1],
                    cv_mask[s0:s1],
                    mv_mask[s0:s1],
                    None if hist_window is None else hist_window[s0:s1],
                )
                e_list.append(e_i)
                cc_list.append(cc_i)
                cm_list.append(cm_i)
            return torch.cat(e_list, dim=0), torch.cat(cc_list, dim=0), torch.cat(cm_list, dim=0)
        return fn(h_cv, h_mv, pair_stats, gram_raw, prior, dt, cv_mask, mv_mask, hist_window)

    def _precompute_edge_cache_flat_impl(self, edge_seg: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Pure-tensor implementation of `_precompute_edge_cache` (`torch.compile` friendly)."""
        b, s, c, m, _ = edge_seg.shape
        h_cnt, dh = self.route_heads, self.route_dh
        pipe_w = self.pipe_edge_w(edge_seg).view(b, s, c, m, self.pipe_k, N_LAG_BINS)
        # Exact algebraic split of pipe_edge_v(cat(e, raw_pipe)) = F.linear(e, W_e, b) + F.linear(raw_pipe, W_p)
        w_pipe_e = self.pipe_edge_v.weight[:, : self.d_edge]
        b_pipe = self.pipe_edge_v.bias
        ac_dt = pipe_w.dtype
        pipe_v_e = F.linear(
            edge_seg.to(ac_dt),
            w_pipe_e.to(ac_dt),
            None if b_pipe is None else b_pipe.to(ac_dt),
        ).view(b, s, c, m, h_cnt, dh)
        c2m_raw = self.c2m_val_e(edge_seg)
        dv_raw = self.dv_val_e(edge_seg)
        items: list[torch.Tensor] = [
            pipe_w,
            pipe_v_e,
            _linear_fp32(self.pipe_att_e, edge_seg),
            _linear_fp32(self.c2m_att_e, edge_seg),
            torch.tanh(c2m_raw.float()).to(c2m_raw.dtype).view(b, s, c, m, h_cnt, dh),
            _linear_fp32(self.dv_att_e, edge_seg),
            torch.tanh(dv_raw.float()).to(dv_raw.dtype).view(b, s, c, m, h_cnt, dh),
        ]
        for ref_blk in self.refine_steps:
            rc = ref_blk.precompute_edge(edge_seg)
            items.extend((rc.m2c_att_e, rc.m2c_val_e, rc.c2m_att_e, rc.c2m_val_e))
        return tuple(items)

    def _precompute_edge_cache(self, edge_seg: torch.Tensor) -> _EdgeReadoutCache:
        """Precompute ALL edge-only readout & refinement projections ONCE per refresh segment `(B, S, C, M, d_edge)`.

        Eliminates `8x` redundant `(B*T, C, M, d_edge -> d_ch)` GEMMs and `(B*T, C, M, d_edge + pipe_k)`
        concat allocations in `forward_sequence` AND skips edge GEMMs on fast ticks of `step_act`!
        """
        fn = self._get_compiled("precompute_edge", self._precompute_edge_cache_flat_impl)
        return _EdgeReadoutCache.from_flat_tensors(fn(edge_seg), len(self.refine_steps))

    def _apply_action_heads(
        self,
        z_mv: torch.Tensor,
        a_cur: torch.Tensor,
        plant_alarm: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 7: final action head (`mu_norm -> mu_head`), smooth learned amplitude brake, and bounded `log_std`."""
        ac_type = self._ac_type(z_mv.device)
        mm_f = mv_mask.float()
        z_mv_f = z_mv.float()
        a_cur_f = a_cur.float()
        pa_f = plant_alarm.float()
        if pa_f.ndim == z_mv_f.ndim - 1:
            pa_f = pa_f.unsqueeze(-2).expand(*z_mv_f.shape[:-1], 2 * self.d_alarm)

        if self.mu_head.weight.dtype == torch.float32:
            with torch.autocast(ac_type, enabled=False):
                if self.cfg.clean_readout:
                    assert self.mu_center is not None
                    z_c = self.mu_center(z_mv_f, mask=mm_f)
                    raw_mu = self.mu_head(z_c).squeeze(-1)
                    if self.act_init_head is not None:
                        raw_mu = raw_mu + a_cur_f
                    mu = torch.tanh(raw_mu) * mm_f
                    z_std = z_c
                else:
                    assert self.mu_norm is not None and self.amp_brake is not None
                    z_out = self.mu_norm(z_mv_f)
                    raw_mu = self.mu_head(z_out).squeeze(-1) + a_cur_f
                    gate_amp = torch.sigmoid(self.amp_brake(torch.cat((z_mv_f, pa_f), dim=-1))).squeeze(-1)
                    mu = torch.tanh(raw_mu) * gate_amp * mm_f
                    z_std = z_out
                if self.cfg.deadband > 0.0:
                    db = float(self.cfg.deadband)
                    mu = mu.sign() * (mu.abs() - db).relu() / (1.0 - db)

                s_lo = float(self.cfg.sigma_min)
                s_hi = float(self.cfg.sigma_max)
                std = s_lo + (s_hi - s_lo) * torch.sigmoid(self.log_std_head(z_std).squeeze(-1))
                log_std = torch.log(std)
                return mu, log_std

        wdt = self.mu_head.weight.dtype
        if self.cfg.clean_readout:
            assert self.mu_center is not None
            z_c = self.mu_center(z_mv_f, mask=mm_f)
            raw_mu = self.mu_head(z_c.to(wdt)).float().squeeze(-1)
            if self.act_init_head is not None:
                raw_mu = raw_mu + a_cur_f
            mu = torch.tanh(raw_mu) * mm_f
            z_std_w = z_c.to(wdt)
        else:
            assert self.mu_norm is not None and self.amp_brake is not None
            z_out = self.mu_norm(z_mv_f.to(wdt))
            raw_mu = self.mu_head(z_out).float().squeeze(-1) + a_cur_f
            gate_amp = torch.sigmoid(self.amp_brake(torch.cat((z_mv_f, pa_f), dim=-1).to(wdt)).float()).squeeze(-1)
            mu = torch.tanh(raw_mu) * gate_amp * mm_f
            z_std_w = z_out
        if self.cfg.deadband > 0.0:
            db = float(self.cfg.deadband)
            mu = mu.sign() * (mu.abs() - db).relu() / (1.0 - db)
        s_lo = float(self.cfg.sigma_min)
        s_hi = float(self.cfg.sigma_max)
        std = s_lo + (s_hi - s_lo) * torch.sigmoid(self.log_std_head(z_std_w).float().squeeze(-1))
        log_std = torch.log(std)
        return mu, log_std

    def _fast_readout_trunk_segmented_flat_impl(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        ctx_cv: torch.Tensor,
        ctx_mv: torch.Tensor,
        u_pipe: torch.Tensor,
        urg_vec: torch.Tensor,
        prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        is_dv: torch.Tensor,
        *ec_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-tensor Stages 1-6 segment-grouped readout trunk (`torch.compile` friendly).

        Returns `(z_mv_f, a_cur_f, plant_alarm_vec, cv_node)` strictly right AFTER Stage 6
        (`refine_steps`) and BEFORE optional `IntentWorkingMemory` and Stage 7 (`_apply_action_heads`).
        """
        edge_cache = _EdgeReadoutCache.from_flat_tensors(ec_flat, len(self.refine_steps))
        b, s, l_len, c, _ = h_cv.shape
        m = h_mv.shape[3]
        h_cnt, dh = self.route_heads, self.route_dh
        ac_type = self._ac_type(h_cv.device)

        cm_f = cv_mask.float()
        mm_f = mv_mask.float()
        dv_f = is_dv.float()
        pr0 = prior[..., 0].float()

        # Active controlled edges strictly honor prior[..., 0] == 1 & non-DV
        ctrl_cv = cm_f * (1.0 - dv_f)  # (B, S, L, C)
        edge_ctrl_mask = (pr0 > 0.5).float() * ctrl_cv[:, :, :, :, None] * mm_f[:, :, :, None, :]  # (B, S, L, C, M)
        edge_ctrl_b = edge_ctrl_mask > 0.5

        # 1. Per-tick in-flight MV pipeline injection into CVs (exact split + FP32 reductions!)
        raw_pipe = torch.einsum("bscmkn,bsqmn->bsqcmk", edge_cache.pipe_w.float(), u_pipe.float())  # (B, S, L, C, M, pipe_k)
        n_m = edge_ctrl_mask.sum(dim=4).clamp_min(1.0)  # (B, S, L, C)
        s_pm = 1.0 + F.softplus(self.pipe_logn.float()) * torch.log(n_m)[:, :, :, :, None, None]
        att_p = (edge_cache.pipe_att_e[:, :, None].float() * s_pm).masked_fill(~edge_ctrl_b[..., None], -1e4)
        w_p = torch.softmax(att_p, dim=4) * edge_ctrl_mask[..., None]  # (B, S, L, C, M, H) FP32
        has_mv = (edge_ctrl_mask.sum(dim=4, keepdim=True) > 0.5).float()
        pipe_e_agg = torch.einsum("bsqcmh,bscmhd->bsqchd", w_p, edge_cache.pipe_v_e.float())
        raw_pipe_agg = torch.einsum("bsqcmk,bsqcmh->bsqchk", raw_pipe, w_p)
        w_pipe_p = self.pipe_edge_v.weight[:, self.d_edge :].float().view(h_cnt, dh, self.pipe_k)
        pipe_p_agg = torch.einsum("bsqchk,hdk->bsqchd", raw_pipe_agg, w_pipe_p)
        pipe_cv = self.pipe_norm((pipe_e_agg + pipe_p_agg).reshape(b, s, l_len, c, self.d_ch)).float() * has_mv

        # 2. Combined per-tick CV & MV node representations (BF16 GEMMs + FP32 residual stream!)
        urg_f = urg_vec.float()
        cv_node = (
            h_cv.float()
            + 0.25 * ctx_cv[:, :, None].float()
            + self.pipe_gate(pipe_cv).float()
            + self.urg_proj(urg_f).float()
        ) * cm_f[..., None]
        mv_node = (h_mv.float() + 0.25 * ctx_mv[:, :, None].float()) * mm_f[..., None]

        # 3. Plant-wide max + mean CV alarm broadcast to all MVs (FP32 max/mean reduction for stability)
        alarm_i = self.alarm_proj(torch.cat((cv_node, urg_f), dim=-1)).float()  # (B, S, L, C, d_alarm)
        ctrl_ok = ctrl_cv > 0.5
        has_ctrl_any = (ctrl_cv.sum(dim=3, keepdim=True) > 0.5).float()  # (B, S, L, 1)
        alarm_mean = (alarm_i * ctrl_cv[..., None]).sum(dim=3) / ctrl_cv.sum(dim=3, keepdim=True).clamp_min(1.0)
        alarm_max = alarm_i.masked_fill(~ctrl_ok[..., None], -1e4).amax(dim=3) * has_ctrl_any
        plant_alarm_vec = self.alarm_norm(torch.cat((alarm_mean, alarm_max), dim=-1)).float() * has_ctrl_any
        plant_alarm = plant_alarm_vec[:, :, :, None, :].expand(b, s, l_len, m, 2 * self.d_alarm)

        # 4. Scale-invariant multi-head softmax CV -> MV routing (FP32 logits/weights + zero-bloat reduction!)
        n_c = edge_ctrl_mask.sum(dim=3).clamp_min(1.0)  # (B, S, L, M)
        s_c = 1.0 + F.softplus(self.c2m_logn.float()) * torch.log(n_c)[:, :, :, None, :, None]
        score_c2m = (
            (
                edge_cache.c2m_att_e[:, :, None].float()
                + _linear_fp32(self.c2m_att_c, cv_node)[:, :, :, :, None, :]
                + _linear_fp32(self.c2m_att_u, urg_f)[:, :, :, :, None, :]
                + _linear_fp32(self.c2m_att_m, mv_node)[:, :, :, None, :, :]
            )
            * s_c
        ).masked_fill(~edge_ctrl_b[..., None], -1e4)
        w_c2m = torch.softmax(score_c2m, dim=3) * edge_ctrl_mask[..., None]
        vc_c2m = self.c2m_val_c(cv_node).view(b, s, l_len, c, h_cnt, dh)
        msg_c2m_h = _edge_c2m_reduce(vc_c2m, edge_cache.c2m_val_e, w_c2m)
        has_ctrl_mv = (edge_ctrl_mask.sum(dim=3, keepdim=True).transpose(3, 4) > 0.5).float()
        msg_c2m = self.c2m_norm(msg_c2m_h.reshape(b, s, l_len, m, self.d_ch)).float() * has_ctrl_mv

        # 5. Dedicated DV -> MV feedforward softmax routing (exact 0 if no DVs)
        dv_edge_mask = (cm_f * dv_f)[:, :, :, :, None] * mm_f[:, :, :, None, :]
        dv_edge_b = dv_edge_mask > 0.5
        score_dv = (
            edge_cache.dv_att_e[:, :, None].float() + _linear_fp32(self.dv_att_c, cv_node)[:, :, :, :, None, :]
        ).masked_fill(~dv_edge_b[..., None], -1e4)
        w_dv = torch.softmax(score_dv, dim=3) * dv_edge_mask[..., None]
        vc_dv = self.dv_val_c(cv_node).view(b, s, l_len, c, h_cnt, dh)
        msg_dv_h = _edge_c2m_reduce(vc_dv, edge_cache.dv_val_e, w_dv)
        has_dv_mv = (dv_edge_mask.sum(dim=3, keepdim=True).transpose(3, 4) > 0.5).float()
        msg_dv = self.dv_norm(msg_dv_h.reshape(b, s, l_len, m, self.d_ch)).float() * has_dv_mv

        # 6. Initial MV proposal + optional Pure-Neural Action Refinement (per-MV final stream in FP32)
        mv_init_wdt = self.mv_init[0].weight.dtype
        if mv_init_wdt == torch.float32:
            with torch.autocast(ac_type, enabled=False):
                z_mv = self.mv_init(torch.cat((mv_node, msg_c2m, msg_dv, plant_alarm), dim=-1)) * mm_f[..., None]
                if self.act_init_head is not None:
                    a_cur = torch.tanh(self.act_init_head(z_mv).squeeze(-1)) * mm_f
                else:
                    a_cur = z_mv.new_zeros(mm_f.shape)
        else:
            z_mv = self.mv_init(torch.cat((mv_node, msg_c2m, msg_dv, plant_alarm), dim=-1).to(mv_init_wdt)).float() * mm_f[..., None]
            if self.act_init_head is not None:
                a_cur = torch.tanh(self.act_init_head(z_mv.to(mv_init_wdt)).float().squeeze(-1)) * mm_f
            else:
                a_cur = z_mv.new_zeros(mm_f.shape)
        for ref_blk, ref_ec in zip(self.refine_steps, edge_cache.refine):
            z_mv, a_cur = ref_blk.forward_segmented(
                z_mv,
                a_cur,
                cv_node,
                ref_ec,
                plant_alarm,
                edge_ctrl_mask,
                cm_f,
                mm_f,
            )

        return z_mv.float(), a_cur.float(), plant_alarm_vec, cv_node

    def _fast_readout_trunk_segmented(
        self,
        *,
        h_cv: torch.Tensor,          # (B, S, L, C, d_ch)
        h_mv: torch.Tensor,          # (B, S, L, M, d_ch)
        ctx_cv: torch.Tensor,        # (B, S, C, d_ch)
        ctx_mv: torch.Tensor,        # (B, S, M, d_ch)
        edge_cache: _EdgeReadoutCache,
        u_pipe: torch.Tensor,        # (B, S, L, M, N_LAG_BINS)
        urg_vec: torch.Tensor,       # (B, S, L, C, _URG_FEAT_DIM)
        prior: torch.Tensor,         # (B, S, L, C, M, 3)
        cv_mask: torch.Tensor,       # (B, S, L, C)
        mv_mask: torch.Tensor,       # (B, S, L, M)
        is_dv: torch.Tensor,         # (B, S, L, C)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fn = self._get_compiled("fast_readout_trunk", self._fast_readout_trunk_segmented_flat_impl)
        return fn(
            h_cv,
            h_mv,
            ctx_cv,
            ctx_mv,
            u_pipe,
            urg_vec,
            prior,
            cv_mask,
            mv_mask,
            is_dv,
            *edge_cache.to_flat_tensors(),
        )

    def _fast_readout_segmented_flat_impl(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        ctx_cv: torch.Tensor,
        ctx_mv: torch.Tensor,
        u_pipe: torch.Tensor,
        urg_vec: torch.Tensor,
        prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        is_dv: torch.Tensor,
        *ec_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-tensor segment-grouped Blackwell BF16 readout (`torch.compile` friendly)."""
        z_mv_f, a_cur_f, plant_alarm_vec, cv_node = self._fast_readout_trunk_segmented_flat_impl(
            h_cv,
            h_mv,
            ctx_cv,
            ctx_mv,
            u_pipe,
            urg_vec,
            prior,
            cv_mask,
            mv_mask,
            is_dv,
            *ec_flat,
        )
        mu, log_std = self._apply_action_heads(z_mv_f, a_cur_f, plant_alarm_vec, mv_mask)
        return mu, log_std, cv_node, z_mv_f

    def _fast_readout_segmented(
        self,
        *,
        h_cv: torch.Tensor,          # (B, S, L, C, d_ch)
        h_mv: torch.Tensor,          # (B, S, L, M, d_ch)
        ctx_cv: torch.Tensor,        # (B, S, C, d_ch)
        ctx_mv: torch.Tensor,        # (B, S, M, d_ch)
        edge_cache: _EdgeReadoutCache,
        u_pipe: torch.Tensor,        # (B, S, L, M, N_LAG_BINS)
        urg_vec: torch.Tensor,       # (B, S, L, C, _URG_FEAT_DIM)
        prior: torch.Tensor,         # (B, S, L, C, M, 3)
        cv_mask: torch.Tensor,       # (B, S, L, C)
        mv_mask: torch.Tensor,       # (B, S, L, M)
        is_dv: torch.Tensor,         # (B, S, L, C)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fn = self._get_compiled("fast_readout", self._fast_readout_segmented_flat_impl)
        return fn(
            h_cv,
            h_mv,
            ctx_cv,
            ctx_mv,
            u_pipe,
            urg_vec,
            prior,
            cv_mask,
            mv_mask,
            is_dv,
            *edge_cache.to_flat_tensors(),
        )

    def _fast_readout(
        self,
        *,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        ctx_cv: torch.Tensor,
        ctx_mv: torch.Tensor,
        edge: torch.Tensor,
        u_pipe: torch.Tensor,
        urg_vec: torch.Tensor,
        prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        is_dv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-tick FP32 readout: in-flight pipeline + plant alarm + scale-invariant routing + 2-step refinement."""
        ac_type = self._ac_type(h_cv.device)
        with torch.autocast(ac_type, enabled=False):
            hc = h_cv.float()
            hm = h_mv.float()
            e = edge.float()
            up = u_pipe.float()
            urg = urg_vec.float()
            cm = cv_mask.float()
            mm = mv_mask.float()
            dv = is_dv.float()
            pr0 = prior[..., 0].float()

            b, c, m, _ = e.shape
            h_cnt, dh = self.route_heads, self.route_dh

            # Active controlled edges strictly honor prior[..., 0] == 1 & non-DV
            ctrl_cv = cm * (1.0 - dv)
            edge_ctrl_mask = (pr0 > 0.5).float() * ctrl_cv[:, :, None] * mm[:, None, :]
            edge_ctrl_b = edge_ctrl_mask > 0.5

            # 1. Per-tick in-flight MV pipeline injection into CVs (pure neural delay compensation!)
            pipe_w = self.pipe_edge_w(e).view(b, c, m, self.pipe_k, N_LAG_BINS)
            raw_pipe = torch.einsum("bcmkl,bml->bcmk", pipe_w, up)  # (B, C, M, K_pipe)
            pipe_v = self.pipe_edge_v(torch.cat((e, raw_pipe), dim=-1)).view(b, c, m, h_cnt, dh)
            n_m = edge_ctrl_mask.sum(dim=2).clamp_min(1.0)
            s_pm = 1.0 + F.softplus(self.pipe_logn.float()) * torch.log(n_m)[:, :, None, None]
            att_p = (self.pipe_att_e(e) * s_pm).masked_fill(~edge_ctrl_b[..., None], -1e4)
            w_p = torch.softmax(att_p, dim=2) * edge_ctrl_mask[..., None]
            has_mv = (edge_ctrl_mask.sum(dim=2, keepdim=True) > 0.5).float()
            pipe_cv = self.pipe_norm((pipe_v * w_p.unsqueeze(-1)).sum(dim=2).reshape(b, c, self.d_ch)) * has_mv

            # 2. Combined per-tick CV & MV node representations
            cv_node = (hc + 0.25 * ctx_cv.float() + self.pipe_gate(pipe_cv) + self.urg_proj(urg)) * cm[..., None]
            mv_node = (hm + 0.25 * ctx_mv.float()) * mm[..., None]

            # 3. Plant-wide max + mean CV alarm broadcast to all MVs (O(1) invariant across C=1..48!)
            alarm_i = self.alarm_proj(torch.cat((cv_node, urg), dim=-1))  # (B, C, d_alarm)
            ctrl_ok = ctrl_cv > 0.5
            has_ctrl_any = (ctrl_cv.sum(dim=1, keepdim=True) > 0.5).float()  # (B, 1)
            alarm_mean = (alarm_i * ctrl_cv[:, :, None]).sum(dim=1) / ctrl_cv.sum(dim=1, keepdim=True).clamp_min(1.0)
            alarm_max = alarm_i.masked_fill(~ctrl_ok[:, :, None], -1e4).amax(dim=1) * has_ctrl_any
            plant_alarm_vec = self.alarm_norm(torch.cat((alarm_mean, alarm_max), dim=-1)) * has_ctrl_any
            plant_alarm = plant_alarm_vec[:, None, :].expand(b, m, 2 * self.d_alarm)

            # 4. Scale-invariant multi-head softmax CV -> MV routing (NO 1/sqrt(C) dilution!)
            n_c = edge_ctrl_mask.sum(dim=1).clamp_min(1.0)  # (B, M)
            s_c = 1.0 + F.softplus(self.c2m_logn.float()) * torch.log(n_c)[:, None, :, None]
            score_c2m = (
                (
                    self.c2m_att_e(e)
                    + self.c2m_att_c(cv_node)[:, :, None, :]
                    + self.c2m_att_u(urg)[:, :, None, :]
                    + self.c2m_att_m(mv_node)[:, None, :, :]
                )
                * s_c
            ).masked_fill(~edge_ctrl_b[..., None], -1e4)
            w_c2m = torch.softmax(score_c2m, dim=1) * edge_ctrl_mask[..., None]
            val_c2m = (self.c2m_val_c(cv_node)[:, :, None, :] * torch.tanh(self.c2m_val_e(e))).view(
                b, c, m, h_cnt, dh
            )
            has_ctrl_mv = (edge_ctrl_mask.sum(dim=1, keepdim=True).transpose(1, 2) > 0.5).float()
            msg_c2m = self.c2m_norm((val_c2m * w_c2m.unsqueeze(-1)).sum(dim=1).reshape(b, m, self.d_ch)) * has_ctrl_mv

            # 5. Dedicated DV -> MV feedforward softmax routing (exact 0 if no DVs)
            dv_edge_mask = (cm * dv)[:, :, None] * mm[:, None, :]
            dv_edge_b = dv_edge_mask > 0.5
            score_dv = (self.dv_att_e(e) + self.dv_att_c(cv_node)[:, :, None, :]).masked_fill(~dv_edge_b[..., None], -1e4)
            w_dv = torch.softmax(score_dv, dim=1) * dv_edge_mask[..., None]
            val_dv = (self.dv_val_c(cv_node)[:, :, None, :] * torch.tanh(self.dv_val_e(e))).view(b, c, m, h_cnt, dh)
            has_dv_mv = (dv_edge_mask.sum(dim=1, keepdim=True).transpose(1, 2) > 0.5).float()
            msg_dv = self.dv_norm((val_dv * w_dv.unsqueeze(-1)).sum(dim=1).reshape(b, m, self.d_ch)) * has_dv_mv

            # 6. Initial MV proposal + optional Pure-Neural Action Refinement
            z_mv = self.mv_init(torch.cat((mv_node, msg_c2m, msg_dv, plant_alarm), dim=-1)) * mm[..., None]
            if self.act_init_head is not None:
                a_cur = torch.tanh(self.act_init_head(z_mv).squeeze(-1)) * mm
            else:
                a_cur = z_mv.new_zeros(mm.shape)
            for ref_blk in self.refine_steps:
                z_mv, a_cur = ref_blk(
                    z_mv,
                    a_cur,
                    cv_node,
                    e,
                    plant_alarm,
                    edge_ctrl_mask,
                    cm,
                    mm,
                )

            # 7. Final smooth learned amplitude brake (NO hard deadband=0.10!) + bounded per-MV log_std
            mu, log_std = self._apply_action_heads(z_mv, a_cur, plant_alarm, mm)
            return mu, log_std, cv_node, z_mv

    @staticmethod
    def _urg_tensor(obs: ObsV2Step) -> torch.Tensor:
        return torch.stack(
            (
                obs.err_eff,
                obs.viol_lo,
                obs.viol_hi,
                obs.dy_innov,
                obs.d2y_innov,
                obs.is_flat,
                obs.log_stiff,
                obs.cv_weight,
            ),
            dim=-1,
        )

    def _channel_embed(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        dt: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Embed `(..., C, F_CV_V2)` and `(..., M, F_MV_V2)` -> `(..., C + M, d_ch)`."""
        b = cv_feat.shape[0]
        c = cv_feat.shape[-2]
        m = mv_feat.shape[-2]
        dt_t = dt.reshape(b, *([1] * (cv_feat.ndim - 2))).to(device=cv_feat.device, dtype=cv_feat.dtype)
        clk = self.clock_emb(torch.log(dt_t.clamp_min(1e-4)))  # (B, ..., d_ch)
        if cv_feat.ndim == 3:
            clk_c = clk[:, None, :]
            clk_m = clk[:, None, :]
            r0 = self.role_emb[0][None, None, :]
            r1 = self.role_emb[1][None, None, :]
        else:
            clk_c = clk[:, :, None, :]
            clk_m = clk[:, :, None, :]
            r0 = self.role_emb[0][None, None, None, :]
            r1 = self.role_emb[1][None, None, None, :]
        if self.cv_in_norm is not None:
            cv_feat = self.cv_in_norm(cv_feat, mask=cv_mask)
        if self.mv_in_norm is not None:
            mv_feat = self.mv_in_norm(mv_feat, mask=mv_mask)
        hc = (self.cv_in(cv_feat) + r0 + clk_c) * cv_mask[..., None].to(cv_feat.dtype)
        hm = (self.mv_in(mv_feat) + r1 + clk_m) * mv_mask[..., None].to(mv_feat.dtype)
        return torch.cat((hc, hm), dim=-2)

    def step_act(
        self,
        obs: ObsV2Step,
        prior: torch.Tensor,
        dt: torch.Tensor,
        state: Optional[M5State] = None,
        *,
        return_features: bool = False,
        return_refresh_stats: bool = False,
        lazy_hist_ring: bool = False,
    ) -> Union[
        tuple[torch.Tensor, torch.Tensor, M5State],
        tuple[torch.Tensor, torch.Tensor, M5State, dict[str, Any]],
    ]:
        """Single-tick strictly causal inference / rollout step (zero CPU sync, O(C+M) fast ticks).

        Args:
            obs: Single-tick `ObsV2Step` with shapes `(B, C, ...)` and `(B, M, ...)`.
            prior: `(B, C, M, 3)` qualitative edge prior `(possible_link, signed_dir, dir_known)`.
            dt: `(B,)` or scalar physical period in seconds.
            state: Previous `M5State` (auto-initialized if None).
            return_features: If True (training only!), also return dict with `edge_feat`, `cv_feat`, `mv_feat`.
            lazy_hist_ring: If True, stage `tok_cur` into a tiny `(B, N, refresh, 25)` buffer on
                non-refresh ticks instead of copying the full `hist_ring`, flushing bit-exact right
                before slow refresh (or on `flush_hist_ring()` / `lazy_hist_ring=False`). Default False.

        Returns:
            `(mu, log_std, next_state)` (or 4-tuple with `features` when `return_features=True`).
        """
        b, c, _ = obs.cv_feat.shape
        m = obs.mv_feat.shape[1]
        dev = obs.cv_feat.device
        st = self.init_state(b, c, m, device=dev) if state is None else state
        st.validate_for_config(self.cfg, batch=b, nc=c, nm=m)
        if st.pair_state_stale:
            raise RuntimeError(
                "Cannot call step_act from an M5State produced by a non-continuable cached replay "
                "(pair_state_stale=True); use a terminal-state-preserving RefreshStatsCache / "
                "CachedRefreshChunk or run uncached from raw history."
            )
        dt_b = dt.to(device=dev, dtype=torch.float32)
        if dt_b.ndim == 0:
            dt_b = dt_b.reshape(1).expand(b)
        elif dt_b.numel() == 1 and b > 1:
            dt_b = dt_b.reshape(1).expand(b)
        else:
            dt_b = dt_b.reshape(b)

        ac_type = self._ac_type(dev)
        # 1. Causal 15-bin MV pipeline (strictly lag >= 1 BEFORE inserting current tick's du)
        with torch.autocast(ac_type, enabled=False):
            u_pipe = torch.einsum("bml,lk->bmk", st.du_ring.float(), self.lag_bin_mat.float())
            du_cur = (obs.du_innov.float() * obs.mv_mask.float()).unsqueeze(-1)
            du_ring_next = torch.cat((du_cur, st.du_ring.float()[..., :-1]), dim=-1)

            if self.cfg.pair_mem_mode == "learned_gated":
                assert self.pair_mem is not None and st.learned_pair_state is not None
                fn_lp_step = self._get_compiled("learned_pair_step", self.pair_mem.step_tensors)
                lp_next_t = fn_lp_step(
                    obs.dy_innov,
                    obs.d2y_innov,
                    obs.du_innov,
                    obs.cv_mask,
                    obs.mv_mask,
                    *st.learned_pair_state.to_tuple(),
                )
                learned_pair_next: Optional[LearnedPairState] = LearnedPairState.from_tuple(lp_next_t)
                pair_fast, u2_fast, y2_fast = st.pair_fast, st.u2_fast, st.y2_fast
                pair_slow, u2_slow, y2_slow = st.pair_slow, st.u2_slow, st.y2_slow
                pair_excit, u2_excit, y2_excit = st.pair_excit, st.u2_excit, st.y2_excit
                excit_count = st.excit_count
                gram_fast, gram_slow, gram_excit = st.gram_fast, st.gram_slow, st.gram_excit
                gram_u2_fast, gram_u2_slow, gram_u2_excit = st.gram_u2_fast, st.gram_u2_slow, st.gram_u2_excit
            else:
                learned_pair_next = None
                (
                    pair_fast,
                    u2_fast,
                    y2_fast,
                    pair_slow,
                    u2_slow,
                    y2_slow,
                    pair_excit,
                    u2_excit,
                    y2_excit,
                    excit_count,
                    gram_fast,
                    gram_slow,
                    gram_excit,
                    gram_u2_fast,
                    gram_u2_slow,
                    gram_u2_excit,
                ) = self._update_pair_and_gram_step(
                    dy_innov=obs.dy_innov,
                    d2y_innov=obs.d2y_innov,
                    du_innov=obs.du_innov,
                    u_pipe=u_pipe,
                    cv_mask=obs.cv_mask,
                    mv_mask=obs.mv_mask,
                    pair_fast=st.pair_fast.float(),
                    u2_fast=st.u2_fast.float(),
                    y2_fast=st.y2_fast.float(),
                    pair_slow=st.pair_slow.float(),
                    u2_slow=st.u2_slow.float(),
                    y2_slow=st.y2_slow.float(),
                    pair_excit=st.pair_excit.float(),
                    u2_excit=st.u2_excit.float(),
                    y2_excit=st.y2_excit.float(),
                    excit_count=st.excit_count.float(),
                    gram_fast=st.gram_fast.float(),
                    gram_slow=st.gram_slow.float(),
                    gram_excit=st.gram_excit.float(),
                    gram_u2_fast=st.gram_u2_fast.float(),
                    gram_u2_slow=st.gram_u2_slow.float(),
                    gram_u2_excit=st.gram_u2_excit.float(),
                )

            # 2. Per-tick channel embed + temporal backbone (FP32 for exact parity)
            full_mask = torch.cat((obs.cv_mask.float(), obs.mv_mask.float()), dim=1)
            x_in = self._channel_embed(
                obs.cv_feat.float(), obs.mv_feat.float(), dt_b, obs.cv_mask.float(), obs.mv_mask.float()
            )
            if self.cfg.temporal_mode == "gated_linear":
                assert self.glr is not None and st.glr_h is not None
                fn_glr_step = self._get_compiled("glr_step", self.glr.step)
                h_all, glr_h_next = fn_glr_step(x_in, st.glr_h.float(), full_mask)
                h_cv = h_all[:, :c]
                h_mv = h_all[:, c:]
                ms_e1_next, ms_e2_next, gru_h_next = st.ms_e1, st.ms_e2, st.gru_h
            else:
                assert self.ms_mem is not None and self.gru is not None
                ms_u = self.ms_mem.project_input(x_in, full_mask)
                ms_feat, ms_e1_next, ms_e2_next = self.ms_mem.step_from_u(
                    ms_u, st.ms_e1.float(), st.ms_e2.float(), full_mask
                )
                x_ms = x_in + F.linear(ms_feat, self.ms_mem.out_proj.weight.float()) * full_mask[..., None]
                gru_h_next = self.gru.step(x_ms, st.gru_h.float(), full_mask)
                h_cv = gru_h_next[:, :c]
                h_mv = gru_h_next[:, c:]
                glr_h_next = None

            need_refresh = (not st.has_ctx) or ((st.tick % self.cfg.refresh) == 0)
            if self.cfg.use_temporal_transformer:
                assert st.hist_ring is not None
                tok_cur = self._pack_hist_token(obs.cv_feat.float(), obs.mv_feat.float()).unsqueeze(2)
                k_pending = int(st._hist_stage_len)
                w_hist = int(st.hist_ring.shape[2])
                if (not lazy_hist_ring) or need_refresh:
                    if k_pending > 0:
                        assert st._hist_stage is not None
                        stage_valid = st._hist_stage.to(device=dev, dtype=torch.float32)[:, :, :k_pending, :]
                        total_new = k_pending + 1
                        if total_new >= w_hist:
                            hist_ring_next: Optional[torch.Tensor] = torch.cat(
                                (stage_valid, tok_cur), dim=2
                            )[:, :, -w_hist:, :].contiguous()
                        else:
                            hist_ring_next = torch.cat(
                                (st.hist_ring.float()[:, :, total_new:, :], stage_valid, tok_cur), dim=2
                            )
                    else:
                        hist_ring_next = torch.cat((st.hist_ring.float()[:, :, 1:, :], tok_cur), dim=2)
                    hist_stage_next: Optional[torch.Tensor] = None
                    hist_stage_len_next: int = 0
                else:
                    cap = max(1, int(self.cfg.refresh))
                    base_hist = st.hist_ring
                    stage = st._hist_stage
                    if k_pending >= cap:
                        assert stage is not None
                        stage_valid = stage.to(device=dev, dtype=torch.float32)[:, :, :k_pending, :]
                        if k_pending >= w_hist:
                            base_hist = stage_valid[:, :, -w_hist:, :].contiguous()
                        else:
                            base_hist = torch.cat((base_hist.float()[:, :, k_pending:, :], stage_valid), dim=2)
                        k_pending = 0
                        stage = None
                    hist_ring_next = base_hist
                    can_inplace = (
                        stage is not None
                        and k_pending > 0
                        and (not torch.is_grad_enabled())
                        and (not stage.requires_grad)
                        and (not tok_cur.requires_grad)
                        and (int(stage._version) == int(getattr(st, "_hist_stage_ver", -1)))
                        and int(stage.shape[0]) == b
                        and int(stage.shape[1]) == (c + m)
                        and int(stage.shape[2]) > k_pending
                        and int(stage.shape[3]) == _HIST_TOKEN_DIM
                        and stage.dtype == torch.float32
                        and stage.device == dev
                    )
                    if can_inplace:
                        assert stage is not None
                        stage[:, :, k_pending : k_pending + 1, :] = tok_cur
                        hist_stage_next = stage
                        hist_stage_len_next = k_pending + 1
                    elif torch.is_grad_enabled() or tok_cur.requires_grad or (stage is not None and stage.requires_grad):
                        if k_pending > 0:
                            assert stage is not None
                            hist_stage_next = torch.cat((stage.float()[:, :, :k_pending, :], tok_cur), dim=2)
                        else:
                            hist_stage_next = tok_cur
                        hist_stage_len_next = k_pending + 1
                    else:
                        stage_new = torch.zeros(
                            (b, c + m, cap, _HIST_TOKEN_DIM), device=dev, dtype=torch.float32
                        )
                        if k_pending > 0:
                            assert stage is not None
                            stage_new[:, :, :k_pending, :] = stage.to(device=dev, dtype=torch.float32)[
                                :, :, :k_pending, :
                            ]
                        stage_new[:, :, k_pending : k_pending + 1, :] = tok_cur
                        hist_stage_next = stage_new
                        hist_stage_len_next = k_pending + 1
            else:
                hist_ring_next = None
                hist_stage_next = None
                hist_stage_len_next = 0

        # 3. Refresh slow blocks on cadence ticks or cold start (BF16 allowed on heavy Transformer/Axial!)
        ref_ps_out: Optional[torch.Tensor] = None
        ref_gr_out: Optional[torch.Tensor] = None
        if need_refresh:
            with torch.autocast(ac_type, enabled=False):
                if self.cfg.pair_mem_mode == "learned_gated":
                    assert self.pair_mem is not None and learned_pair_next is not None
                    fn_lp_asm = self._get_compiled("learned_pair_assemble", self.pair_mem.assemble_features)
                    pair_stats, gram_raw = fn_lp_asm(
                        learned_pair_next.pair_mem,
                        learned_pair_next.pair_u2,
                        learned_pair_next.pair_y2,
                        learned_pair_next.gram_fast,
                        learned_pair_next.gram_slow,
                        learned_pair_next.gram_excit,
                        learned_pair_next.gram_u2_fast,
                        learned_pair_next.gram_u2_slow,
                        learned_pair_next.gram_u2_excit,
                        obs.cv_mask.float(),
                        obs.mv_mask.float(),
                    )
                else:
                    pair_stats, gram_raw = self._assemble_pair_and_gram_features(
                        pair_fast,
                        u2_fast,
                        y2_fast,
                        pair_slow,
                        u2_slow,
                        y2_slow,
                        pair_excit,
                        u2_excit,
                        y2_excit,
                        excit_count,
                        gram_fast,
                        gram_slow,
                        gram_excit,
                        gram_u2_fast,
                        gram_u2_slow,
                        gram_u2_excit,
                        obs.cv_mask.float(),
                        obs.mv_mask.float(),
                    )
            if return_refresh_stats:
                ref_ps_out = pair_stats.detach()
                ref_gr_out = gram_raw.detach()
            cached_edge, cached_ctx_cv, cached_ctx_mv = self._compute_slow_context(
                h_cv=h_cv,
                h_mv=h_mv,
                pair_stats=pair_stats,
                gram_raw=gram_raw,
                prior=prior,
                dt=dt_b,
                cv_mask=obs.cv_mask,
                mv_mask=obs.mv_mask,
                hist_window=hist_ring_next,
            )
            cached_edge_proj = self._precompute_edge_cache(cached_edge.unsqueeze(1))
        else:
            cached_edge = st.cached_edge.float()
            cached_ctx_cv = st.cached_ctx_cv.float()
            cached_ctx_mv = st.cached_ctx_mv.float()
            expected_dt = torch.get_autocast_dtype(ac_type) if torch.is_autocast_enabled(ac_type) else torch.float32
            if (
                st.cached_edge_proj is not None
                and st.cached_edge_proj.pipe_w.dtype == expected_dt
                and st.cached_edge_proj.pipe_w.device == dev
                and st.cached_edge_proj.pipe_w.shape[0] == b
            ):
                cached_edge_proj = st.cached_edge_proj
            else:
                cached_edge_proj = self._precompute_edge_cache(cached_edge.unsqueeze(1))

        # 4. Per-tick fast readout + 2-step refinement reusing precomputed edge projections!
        if self.cfg.use_intent_memory:
            assert self.intent_mem is not None and st.intent_h is not None
            z_mv_seg, a_cur_seg, pa_seg, cv_seg = self._fast_readout_trunk_segmented(
                h_cv=h_cv[:, None, None],
                h_mv=h_mv[:, None, None],
                ctx_cv=cached_ctx_cv[:, None],
                ctx_mv=cached_ctx_mv[:, None],
                edge_cache=cached_edge_proj,
                u_pipe=u_pipe[:, None, None],
                urg_vec=self._urg_tensor(obs)[:, None, None],
                prior=prior[:, None, None],
                cv_mask=obs.cv_mask[:, None, None],
                mv_mask=obs.mv_mask[:, None, None],
                is_dv=obs.is_dv[:, None, None],
            )
            fn_int_step = self._get_compiled("intent_mem_step", self.intent_mem.step)
            z_mv_final, intent_h_next = fn_int_step(
                z_mv_seg[:, 0, 0],
                obs.mv_feat,
                pa_seg[:, 0, 0],
                obs.mv_mask,
                st.intent_h,
            )
            fn_heads = self._get_compiled("action_heads", self._apply_action_heads)
            mu, log_std = fn_heads(z_mv_final, a_cur_seg[:, 0, 0], pa_seg[:, 0, 0], obs.mv_mask)
            cv_node = cv_seg[:, 0, 0]
            mv_node = z_mv_final
        else:
            mu_seg, ls_seg, cv_seg, mv_seg = self._fast_readout_segmented(
                h_cv=h_cv[:, None, None],
                h_mv=h_mv[:, None, None],
                ctx_cv=cached_ctx_cv[:, None],
                ctx_mv=cached_ctx_mv[:, None],
                edge_cache=cached_edge_proj,
                u_pipe=u_pipe[:, None, None],
                urg_vec=self._urg_tensor(obs)[:, None, None],
                prior=prior[:, None, None],
                cv_mask=obs.cv_mask[:, None, None],
                mv_mask=obs.mv_mask[:, None, None],
                is_dv=obs.is_dv[:, None, None],
            )
            mu = mu_seg[:, 0, 0]
            log_std = ls_seg[:, 0, 0]
            cv_node = cv_seg[:, 0, 0]
            mv_node = mv_seg[:, 0, 0]
            intent_h_next = None

        next_state = M5State(
            tick=st.tick + 1,
            has_ctx=True,
            du_ring=du_ring_next,
            pair_fast=pair_fast,
            u2_fast=u2_fast,
            y2_fast=y2_fast,
            pair_slow=pair_slow,
            u2_slow=u2_slow,
            y2_slow=y2_slow,
            pair_excit=pair_excit,
            u2_excit=u2_excit,
            y2_excit=y2_excit,
            excit_count=excit_count,
            gram_fast=gram_fast,
            gram_slow=gram_slow,
            gram_excit=gram_excit,
            gram_u2_fast=gram_u2_fast,
            gram_u2_slow=gram_u2_slow,
            gram_u2_excit=gram_u2_excit,
            ms_e1=ms_e1_next,
            ms_e2=ms_e2_next,
            gru_h=gru_h_next,
            hist_ring=hist_ring_next,
            cached_edge=cached_edge,
            cached_ctx_cv=cached_ctx_cv,
            cached_ctx_mv=cached_ctx_mv,
            cached_edge_proj=cached_edge_proj,
            glr_h=glr_h_next,
            learned_pair_state=learned_pair_next,
            intent_h=intent_h_next,
            _hist_stage=hist_stage_next,
            _hist_stage_len=hist_stage_len_next,
        )
        if return_features or return_refresh_stats:
            feats: dict[str, Any] = dict(edge_feat=cached_edge, cv_feat=cv_node, mv_feat=mv_node)
            if return_refresh_stats:
                feats["refreshed"] = need_refresh
                feats["pair_stats"] = ref_ps_out
                feats["gram_raw"] = ref_gr_out
            return mu, log_std, next_state, feats
        return mu, log_std, next_state

    def forward_sequence(
        self,
        obs_seq: ObsV2Step,
        prior: torch.Tensor,
        dt: torch.Tensor,
        init_state: Optional[M5State] = None,
        *,
        return_features: bool = False,
        expand_edge_feat: bool = True,
        precomputed_pair_gram: Optional[Any] = None,
        cached_refresh_stats: Optional[Any] = None,
        return_paired_aux: bool = False,
        snapshot_tick: Optional[int] = None,
        val_start_tick: Optional[int] = None,
        ema_snapshot_tick: Optional[int] = None,
        state_only: bool = False,
        intent_warmup_window: int = 16,
    ) -> Union[
        tuple[torch.Tensor, torch.Tensor, M5State],
        tuple[torch.Tensor, torch.Tensor, M5State, dict[str, Any]],
    ]:
        """Fast chunked/batched sequence forward matching `step_act` bit-for-bit (`< 1e-5` FP32).

        Batches:
          - All `T` ticks of `u_pipe` via one `unfold` + `einsum`
          - All `T` ticks of channel/MS/GRU input GEMMs in one batched matmul
          - All `R` refresh ticks of Temporal/Spatial Transformer + EdgeEncoder + AxialPairMix in one GPU batch
          - All `T` ticks of action readout + 2-step refinement in one parallel `(B*T, ...)` pass!

        Args:
            obs_seq: Sequence `ObsV2Step` with time dimension `T` (`(B, T, C, ...)` and `(B, T, M, ...)`).
            prior: `(B, C, M, 3)` or `(B, T, C, M, 3)` edge prior.
            dt: `(B,)` or scalar period in seconds.
            init_state: Optional starting `M5State` at chunk boundary.
            return_features: If True (training only!), also return dict with sequence `edge_feat`, `cv_feat`, `mv_feat`.
            precomputed_pair_gram: Optional `CachedRefreshChunk`, `RefreshStatsCache`, or legacy `(ps, gr)` 2-tuple.
            cached_refresh_stats: Alias for `precomputed_pair_gram` accepting `RefreshStatsCache` / `CachedRefreshChunk`.
        """
        if precomputed_pair_gram is not None and cached_refresh_stats is not None:
            raise ValueError("Pass at most one of precomputed_pair_gram or cached_refresh_stats")
        cache_in = cached_refresh_stats if cached_refresh_stats is not None else precomputed_pair_gram

        b, t_len, c, _ = obs_seq.cv_feat.shape
        m = obs_seq.mv_feat.shape[2]
        dev = obs_seq.cv_feat.device
        st = self.init_state(b, c, m, device=dev) if init_state is None else init_state
        st.validate_for_config(self.cfg, batch=b, nc=c, nm=m)
        if st._hist_stage_len > 0:
            st = st.flush_hist_ring()

        if cache_in is None and st.pair_state_stale:
            raise RuntimeError(
                "Cannot continue uncached forward_sequence from an M5State produced by a "
                "non-continuable cached replay (pair_state_stale=True); use a terminal-state-preserving "
                "RefreshStatsCache / CachedRefreshChunk or run uncached from raw history."
            )

        # Resolve RefreshStatsCache / CachedRefreshChunk / legacy 2-tuple & verify policy fingerprint
        term_pair_state: Optional[Union[PairGramBoundaryState, LearnedPairBoundaryState, LearnedPairState]] = None
        ps_r_in_raw: Optional[torch.Tensor] = None
        gr_r_in_raw: Optional[torch.Tensor] = None
        if cache_in is not None:
            if hasattr(cache_in, "get_chunk") and callable(cache_in.get_chunk):
                c_init_tick = getattr(cache_in, "init_tick", None)
                if c_init_tick is not None and int(c_init_tick) != int(st.tick):
                    raise ValueError(
                        f"RefreshStatsCache init_tick mismatch: cache built at tick={c_init_tick}, "
                        f"but init_state.tick={st.tick}"
                    )
                c_seq_len = getattr(cache_in, "seq_len", None)
                if c_seq_len is not None and t_len > int(c_seq_len):
                    raise ValueError(
                        f"RefreshStatsCache seq_len={c_seq_len} is shorter than obs_seq t_len={t_len}"
                    )
                cache_in = cache_in.get_chunk(
                    policy=self,
                    obs_seq=obs_seq,
                    b_sl=slice(0, b),
                    t0=0,
                    t1=t_len,
                    as_fp32=False,
                )

            if isinstance(cache_in, CachedRefreshChunk):
                if cache_in.fingerprint is not None:
                    cache_in.fingerprint.verify_compatible(self)
                elif self.cfg.pair_mem_mode == "learned_gated":
                    raise ValueError(
                        "Parameter-dependent learned_gated CachedRefreshChunk requires a PolicyCacheFingerprint"
                    )
                if cache_in.chunk_span is not None:
                    span_len_c = int(cache_in.chunk_span[1]) - int(cache_in.chunk_span[0])
                    if span_len_c != t_len:
                        raise ValueError(
                            f"CachedRefreshChunk span length mismatch: chunk_span={cache_in.chunk_span} "
                            f"(len={span_len_c}) != obs_seq t_len={t_len}"
                        )
                ps_r_in_raw = cache_in.pair_stats
                gr_r_in_raw = cache_in.gram_raw
                term_pair_state = cache_in.terminal_pair_state
            else:
                if self.cfg.pair_mem_mode == "learned_gated":
                    raise ValueError(
                        "Cannot consume untagged raw (pair_stats, gram_raw) tuple in parameter-dependent "
                        "learned_gated mode; pass a policy-fingerprinted RefreshStatsCache or CachedRefreshChunk."
                    )
                ps_r_in_raw, gr_r_in_raw = cache_in
                term_pair_state = None

        dt_b = dt.to(device=dev, dtype=torch.float32)
        if dt_b.ndim == 0:
            dt_b = dt_b.reshape(1).expand(b)
        elif dt_b.numel() == 1 and b > 1:
            dt_b = dt_b.reshape(1).expand(b)
        else:
            dt_b = dt_b.reshape(b)

        prior_t = prior.unsqueeze(1).expand(b, t_len, c, m, F_PRIOR_V2) if prior.ndim == 4 else prior
        ac_type = self._ac_type(dev)

        # ---- Stage 1: Exact vectorized 15-bin MV pipeline + pre-projected channel GEMMs ----
        with torch.autocast(ac_type, enabled=False):
            du_seq = obs_seq.du_innov.float() * obs_seq.mv_mask.float()  # (B, T, M)
            du_hist_chron = st.du_ring.float().flip(-1).transpose(1, 2)  # (B, W_PIPE, M) oldest -> newest
            full_du = torch.cat((du_hist_chron, du_seq), dim=1)  # (B, W_PIPE + T, M)
            du_ring_end = full_du[:, -W_PIPE:].transpose(1, 2).flip(-1).contiguous()
            # In state_only + learned_gated mode, u_pipe_seq is ONLY used in Stage 3 tail (not Stage 1/2!)
            u_pipe_offset: int = 0
            if state_only and self.cfg.pair_mem_mode == "learned_gated":
                if self.cfg.use_intent_memory:
                    u_pipe_offset = max(0, t_len - max(1, int(intent_warmup_window)))
                    du_wins = full_du[:, u_pipe_offset : t_len + W_PIPE - 1].unfold(1, W_PIPE, 1).flip(-1)
                    u_pipe_seq: Optional[torch.Tensor] = torch.einsum("btml,lk->btmk", du_wins, self.lag_bin_mat.float())
                else:
                    u_pipe_seq = None
            else:
                # Windows of length W_PIPE ending at t-1, flipped so index 0 = lag 1 (exact match to step_act!)
                du_wins = full_du[:, : t_len + W_PIPE - 1].unfold(1, W_PIPE, 1).flip(-1)  # (B, T, M, W_PIPE)
                u_pipe_seq = torch.einsum("btml,lk->btmk", du_wins, self.lag_bin_mat.float())  # (B, T, M, 15)

            full_mask_seq = torch.cat((obs_seq.cv_mask.float(), obs_seq.mv_mask.float()), dim=2)  # (B, T, C+M)
            x_in_seq = self._channel_embed(
                obs_seq.cv_feat.float(),
                obs_seq.mv_feat.float(),
                dt_b,
                obs_seq.cv_mask.float(),
                obs_seq.mv_mask.float(),
            )  # (B, T, C+M, d_ch)

            # Determine exact refresh ticks matching step_act
            refresh_ticks: list[int] = []
            for ti in range(t_len):
                has_c = st.has_ctx or (ti > 0)
                if (not has_c) or (((st.tick + ti) % self.cfg.refresh) == 0):
                    refresh_ticks.append(ti)

            # Fast detached warmup (`state_only=True`):
            # Stage 1 (du_ring, hist_ring, glr_h/gru_h, pair_mem) ALWAYS runs over 100% of ticks (exact!).
            # Stage 2/3 only evaluate the tail refresh ticks required for `end_state` (`cached_edge/ctx`
            # and optional `intent_h` over `intent_warmup_window` ticks), skipping `_apply_action_heads`!
            state_only_tail_start: int = 0
            if state_only and t_len > 0:
                if self.cfg.use_intent_memory:
                    iw = max(1, int(intent_warmup_window))
                    state_only_tail_start = max(0, t_len - iw)
                    if refresh_ticks:
                        before_tail = [rt for rt in refresh_ticks if rt <= state_only_tail_start]
                        in_tail = [rt for rt in refresh_ticks if rt > state_only_tail_start]
                        refresh_ticks = (before_tail[-1:] if before_tail else []) + in_tail
                else:
                    state_only_tail_start = t_len
                    refresh_ticks = refresh_ticks[-1:] if refresh_ticks else []
            refresh_set = set(refresh_ticks)

            # Pre-allocate full temporal history buffer if Temporal Transformer is enabled
            if self.cfg.use_temporal_transformer:
                assert st.hist_ring is not None
                tok_seq = self._pack_hist_token(obs_seq.cv_feat.float(), obs_seq.mv_feat.float()).transpose(1, 2)
                full_hist = torch.cat((st.hist_ring.float(), tok_seq), dim=2)  # (B, N, W + T, D)
                hist_ring_end: Optional[torch.Tensor] = full_hist[:, :, -self.cfg.window :, :].contiguous()
            else:
                full_hist = None
                hist_ring_end = None

            ps_r_pre: Optional[torch.Tensor] = None
            gr_r_pre: Optional[torch.Tensor] = None
            end_pair_state_stale = False
            s_tk_use: Optional[int] = (
                max(0, min(t_len - 1, int(snapshot_tick)))
                if (return_paired_aux and snapshot_tick is not None and t_len > 0)
                else None
            )
            v_st_use: Optional[int] = (
                max(0, min(t_len - 1, int(val_start_tick)))
                if (return_paired_aux and val_start_tick is not None and t_len > 0)
                else None
            )
            e_tk_use: Optional[int] = (
                max(0, min(t_len - 1, int(ema_snapshot_tick)))
                if (return_paired_aux and ema_snapshot_tick is not None and t_len > 0)
                else None
            )
            snap_lp_state: Optional[LearnedPairState] = None
            ema_snap_lp_state: Optional[LearnedPairState] = None
            snap_fixed_pair: Optional[tuple[torch.Tensor, ...]] = None
            ema_snap_fixed_pair: Optional[tuple[torch.Tensor, ...]] = None
            val_pair_corr_abs: Optional[torch.Tensor] = None
            if self.cfg.pair_mem_mode == "learned_gated":
                assert self.pair_mem is not None and st.learned_pair_state is not None
                pair_fast, u2_fast, y2_fast = st.pair_fast, st.u2_fast, st.y2_fast
                pair_slow, u2_slow, y2_slow = st.pair_slow, st.u2_slow, st.y2_slow
                pair_excit, u2_excit, y2_excit = st.pair_excit, st.u2_excit, st.y2_excit
                excit_count = st.excit_count
                gram_fast, gram_slow, gram_excit = st.gram_fast, st.gram_slow, st.gram_excit
                gram_u2_fast, gram_u2_slow, gram_u2_excit = st.gram_u2_fast, st.gram_u2_slow, st.gram_u2_excit
                if cache_in is not None and (not torch.is_grad_enabled()):
                    assert ps_r_in_raw is not None and gr_r_in_raw is not None
                    if len(refresh_ticks) > 0:
                        if int(ps_r_in_raw.shape[1]) != len(refresh_ticks) or int(gr_r_in_raw.shape[1]) != len(refresh_ticks):
                            raise ValueError(
                                f"precomputed_pair_gram length mismatch: got "
                                f"{(int(ps_r_in_raw.shape[1]), int(gr_r_in_raw.shape[1]))}, "
                                f"expected {len(refresh_ticks)} refresh ticks"
                            )
                        ps_r_pre = ps_r_in_raw.detach().to(device=dev, dtype=torch.float32)
                        gr_r_pre = gr_r_in_raw.detach().to(device=dev, dtype=torch.float32)
                    if term_pair_state is not None:
                        lp_term = (
                            term_pair_state.state
                            if isinstance(term_pair_state, LearnedPairBoundaryState)
                            else term_pair_state
                        )
                        if not isinstance(lp_term, LearnedPairState):
                            raise TypeError(
                                f"Expected LearnedPairState/LearnedPairBoundaryState terminal state in "
                                f"learned_gated mode, got {type(term_pair_state).__name__}"
                            )
                        if tuple(lp_term.pair_mem.shape[:3]) != (b, c, m):
                            raise ValueError(
                                f"Terminal LearnedPairState shape mismatch: expected ({b}, {c}, {m}, ...), "
                                f"got {tuple(lp_term.pair_mem.shape)}"
                            )
                        learned_pair_end: Optional[LearnedPairState] = lp_term.detach().to(
                            device=dev, dtype=torch.float32
                        ).clone()
                        end_pair_state_stale = False
                    else:
                        learned_pair_end = st.learned_pair_state
                        end_pair_state_stale = (t_len > 0) or bool(st.pair_state_stale)
                else:
                    if st.pair_state_stale:
                        raise RuntimeError(
                            "Cannot run learned_gated pair_mem.forward_sequence from a stale M5State "
                            "(pair_state_stale=True)"
                        )
                    if e_tk_use is not None:
                        ps_r_pre, gr_r_pre, learned_pair_end, snap_lp_state, val_pair_corr_abs, ema_snap_lp_state = (
                            self.pair_mem.forward_sequence(
                                obs_seq.dy_innov,
                                obs_seq.d2y_innov,
                                obs_seq.du_innov,
                                obs_seq.cv_mask,
                                obs_seq.mv_mask,
                                st.learned_pair_state,
                                refresh_ticks,
                                snapshot_tick=s_tk_use,
                                val_start_tick=v_st_use,
                                extra_snap_tick=e_tk_use,
                            )
                        )
                    elif s_tk_use is not None or v_st_use is not None:
                        ps_r_pre, gr_r_pre, learned_pair_end, snap_lp_state, val_pair_corr_abs = (
                            self.pair_mem.forward_sequence(
                                obs_seq.dy_innov,
                                obs_seq.d2y_innov,
                                obs_seq.du_innov,
                                obs_seq.cv_mask,
                                obs_seq.mv_mask,
                                st.learned_pair_state,
                                refresh_ticks,
                                snapshot_tick=s_tk_use,
                                val_start_tick=v_st_use,
                            )
                        )
                    else:
                        ps_r_pre, gr_r_pre, learned_pair_end = self.pair_mem.forward_sequence(
                            obs_seq.dy_innov,
                            obs_seq.d2y_innov,
                            obs_seq.du_innov,
                            obs_seq.cv_mask,
                            obs_seq.mv_mask,
                            st.learned_pair_state,
                            refresh_ticks,
                        )
                    end_pair_state_stale = False
            else:
                learned_pair_end = None
                # Scan parameter-free pair/gram state under no_grad (or skip completely when cached from rollout!)
                pair_fast, u2_fast, y2_fast = st.pair_fast.float(), st.u2_fast.float(), st.y2_fast.float()
                pair_slow, u2_slow, y2_slow = st.pair_slow.float(), st.u2_slow.float(), st.y2_slow.float()
                pair_excit, u2_excit, y2_excit = st.pair_excit.float(), st.u2_excit.float(), st.y2_excit.float()
                excit_count = st.excit_count.float()
                gram_fast, gram_slow, gram_excit = st.gram_fast.float(), st.gram_slow.float(), st.gram_excit.float()
                gram_u2_fast, gram_u2_slow, gram_u2_excit = (
                    st.gram_u2_fast.float(),
                    st.gram_u2_slow.float(),
                    st.gram_u2_excit.float(),
                )
                if cache_in is not None:
                    assert ps_r_in_raw is not None and gr_r_in_raw is not None
                    if len(refresh_ticks) > 0:
                        if int(ps_r_in_raw.shape[1]) != len(refresh_ticks) or int(gr_r_in_raw.shape[1]) != len(refresh_ticks):
                            raise ValueError(
                                f"precomputed_pair_gram length mismatch: got "
                                f"{(int(ps_r_in_raw.shape[1]), int(gr_r_in_raw.shape[1]))}, "
                                f"expected {len(refresh_ticks)} refresh ticks"
                            )
                        ps_r_pre = ps_r_in_raw.detach().to(device=dev, dtype=torch.float32)
                        gr_r_pre = gr_r_in_raw.detach().to(device=dev, dtype=torch.float32)
                    if term_pair_state is not None:
                        if not isinstance(term_pair_state, PairGramBoundaryState):
                            raise TypeError(
                                f"Expected PairGramBoundaryState terminal state in fixed_stats mode, "
                                f"got {type(term_pair_state).__name__}"
                            )
                        if tuple(term_pair_state.pair_fast.shape[:3]) != (b, c, m):
                            raise ValueError(
                                f"Terminal PairGramBoundaryState shape mismatch: expected ({b}, {c}, {m}, ...), "
                                f"got {tuple(term_pair_state.pair_fast.shape)}"
                            )
                        pair_fast = term_pair_state.pair_fast.detach().to(device=dev, dtype=torch.float32).clone()
                        u2_fast = term_pair_state.u2_fast.detach().to(device=dev, dtype=torch.float32).clone()
                        y2_fast = term_pair_state.y2_fast.detach().to(device=dev, dtype=torch.float32).clone()
                        pair_slow = term_pair_state.pair_slow.detach().to(device=dev, dtype=torch.float32).clone()
                        u2_slow = term_pair_state.u2_slow.detach().to(device=dev, dtype=torch.float32).clone()
                        y2_slow = term_pair_state.y2_slow.detach().to(device=dev, dtype=torch.float32).clone()
                        pair_excit = term_pair_state.pair_excit.detach().to(device=dev, dtype=torch.float32).clone()
                        u2_excit = term_pair_state.u2_excit.detach().to(device=dev, dtype=torch.float32).clone()
                        y2_excit = term_pair_state.y2_excit.detach().to(device=dev, dtype=torch.float32).clone()
                        excit_count = term_pair_state.excit_count.detach().to(device=dev, dtype=torch.float32).clone()
                        gram_fast = term_pair_state.gram_fast.detach().to(device=dev, dtype=torch.float32).clone()
                        gram_slow = term_pair_state.gram_slow.detach().to(device=dev, dtype=torch.float32).clone()
                        gram_excit = term_pair_state.gram_excit.detach().to(device=dev, dtype=torch.float32).clone()
                        gram_u2_fast = term_pair_state.gram_u2_fast.detach().to(device=dev, dtype=torch.float32).clone()
                        gram_u2_slow = term_pair_state.gram_u2_slow.detach().to(device=dev, dtype=torch.float32).clone()
                        gram_u2_excit = term_pair_state.gram_u2_excit.detach().to(device=dev, dtype=torch.float32).clone()
                        end_pair_state_stale = False
                    else:
                        end_pair_state_stale = (t_len > 0) or bool(st.pair_state_stale)
                else:
                    ref_pair_stats: list[torch.Tensor] = []
                    ref_gram_raw: list[torch.Tensor] = []
                    val_pair_corr_list: list[torch.Tensor] = []
                    with torch.no_grad():
                        for ti in range(t_len):
                            (
                                pair_fast,
                                u2_fast,
                                y2_fast,
                                pair_slow,
                                u2_slow,
                                y2_slow,
                                pair_excit,
                                u2_excit,
                                y2_excit,
                                excit_count,
                                gram_fast,
                                gram_slow,
                                gram_excit,
                                gram_u2_fast,
                                gram_u2_slow,
                                gram_u2_excit,
                            ) = self._update_pair_and_gram_step(
                                dy_innov=obs_seq.dy_innov[:, ti],
                                d2y_innov=obs_seq.d2y_innov[:, ti],
                                du_innov=obs_seq.du_innov[:, ti],
                                u_pipe=u_pipe_seq[:, ti],
                                cv_mask=obs_seq.cv_mask[:, ti],
                                mv_mask=obs_seq.mv_mask[:, ti],
                                pair_fast=pair_fast,
                                u2_fast=u2_fast,
                                y2_fast=y2_fast,
                                pair_slow=pair_slow,
                                u2_slow=u2_slow,
                                y2_slow=y2_slow,
                                pair_excit=pair_excit,
                                u2_excit=u2_excit,
                                y2_excit=y2_excit,
                                excit_count=excit_count,
                                gram_fast=gram_fast,
                                gram_slow=gram_slow,
                                gram_excit=gram_excit,
                                gram_u2_fast=gram_u2_fast,
                                gram_u2_slow=gram_u2_slow,
                                gram_u2_excit=gram_u2_excit,
                            )
                            if s_tk_use is not None and ti == s_tk_use:
                                snap_fixed_pair = (
                                    pair_fast.clone(),
                                    u2_fast.clone(),
                                    y2_fast.clone(),
                                    pair_slow.clone(),
                                    u2_slow.clone(),
                                    y2_slow.clone(),
                                    pair_excit.clone(),
                                    u2_excit.clone(),
                                    y2_excit.clone(),
                                    excit_count.clone(),
                                    gram_fast.clone(),
                                    gram_slow.clone(),
                                    gram_excit.clone(),
                                    gram_u2_fast.clone(),
                                    gram_u2_slow.clone(),
                                    gram_u2_excit.clone(),
                                )
                            if v_st_use is not None and ti >= v_st_use:
                                denom_e = torch.sqrt(
                                    (y2_excit.clamp_min(0.0)[:, :, None, :, None] + 0.002)
                                    * (u2_excit.clamp_min(0.0)[:, None, :, None, :] + 0.002)
                                )
                                val_pair_corr_list.append((pair_excit / denom_e).clamp(-1.0, 1.0).abs())
                            if ti in refresh_set:
                                ps_t, gr_t = self._assemble_pair_and_gram_features(
                                    pair_fast,
                                    u2_fast,
                                    y2_fast,
                                    pair_slow,
                                    u2_slow,
                                    y2_slow,
                                    pair_excit,
                                    u2_excit,
                                    y2_excit,
                                    excit_count,
                                    gram_fast,
                                    gram_slow,
                                    gram_excit,
                                    gram_u2_fast,
                                    gram_u2_slow,
                                    gram_u2_excit,
                                    obs_seq.cv_mask[:, ti].float(),
                                    obs_seq.mv_mask[:, ti].float(),
                                )
                                ref_pair_stats.append(ps_t)
                                ref_gram_raw.append(gr_t)
                    if refresh_ticks:
                        ps_r_pre = torch.stack(ref_pair_stats, dim=1)
                        gr_r_pre = torch.stack(ref_gram_raw, dim=1)
                    if val_pair_corr_list:
                        val_pair_corr_abs = torch.stack(val_pair_corr_list, dim=1)

            # Temporal sequence backbone: either exact O(log T) parallel scan GLR or MS + fused GRU
            snap_glr_h: Optional[torch.Tensor] = None
            ema_snap_glr_h: Optional[torch.Tensor] = None
            val_h_all_seq: Optional[torch.Tensor] = None
            if self.cfg.temporal_mode == "gated_linear":
                assert self.glr is not None and st.glr_h is not None
                if s_tk_use is not None or v_st_use is not None or e_tk_use is not None:
                    h_all_seq, glr_h_end, glr_h_seq = self.glr.forward_sequence(
                        x_in_seq, st.glr_h.float(), full_mask_seq, return_h_seq=True
                    )
                    if s_tk_use is not None:
                        snap_glr_h = glr_h_seq[:, s_tk_use]
                    if e_tk_use is not None:
                        ema_snap_glr_h = glr_h_seq[:, e_tk_use].detach()
                    if v_st_use is not None:
                        val_h_all_seq = glr_h_seq[:, v_st_use:].detach().mean(dim=3)
                else:
                    h_all_seq, glr_h_end = self.glr.forward_sequence(x_in_seq, st.glr_h.float(), full_mask_seq)
                h_cv_seq = h_all_seq[:, :, :c]
                h_mv_seq = h_all_seq[:, :, c:]
                ms_e1, ms_e2, gru_h = st.ms_e1, st.ms_e2, st.gru_h
            else:
                assert self.ms_mem is not None and self.gru is not None
                ms_e1, ms_e2 = st.ms_e1.float(), st.ms_e2.float()
                gru_h = st.gru_h.float()
                ms_u_seq = self.ms_mem.project_input(x_in_seq, full_mask_seq)  # (B, T, C+M, d_ms)
                ms_feat_seq, ms_e1, ms_e2 = self.ms_mem.forward_sequence(ms_u_seq, ms_e1, ms_e2, full_mask_seq)
                # Batch MS out_proj + fused C++/cuDNN GRU across ALL T ticks (ZERO 128-step Python loop!)
                x_ms_seq = x_in_seq + F.linear(ms_feat_seq, self.ms_mem.out_proj.weight.float()) * full_mask_seq[..., None]
                gru_seq, gru_h = self.gru.forward_sequence(x_ms_seq, gru_h, full_mask_seq)  # (B, T, N, d_ch)
                if v_st_use is not None:
                    val_h_all_seq = gru_seq[:, v_st_use:].detach()
                h_cv_seq = gru_seq[:, :, :c]
                h_mv_seq = gru_seq[:, :, c:]
                glr_h_end = None

        # ---- Stage 2: Batched Slow Refresh (ALL R refresh ticks in ONE GPU batch!) ----
        seg_spans: list[tuple[int, int]] = []
        if refresh_ticks:
            r_cnt = len(refresh_ticks)
            r_idx = torch.tensor(refresh_ticks, device=dev, dtype=torch.long)
            h_cv_r = h_cv_seq[:, r_idx].reshape(b * r_cnt, c, self.d_ch)
            h_mv_r = h_mv_seq[:, r_idx].reshape(b * r_cnt, m, self.d_ch)
            assert ps_r_pre is not None and gr_r_pre is not None
            pair_stat_dim = LEARNED_PAIR_SUMMARY_DIM if self.cfg.pair_mem_mode == "learned_gated" else _PAIR_STAT_DIM
            ps_r = ps_r_pre.reshape(b * r_cnt, c, m, pair_stat_dim)
            gr_r = gr_r_pre.reshape(b * r_cnt, m, m, 6)
            pr_r = prior_t[:, r_idx].reshape(b * r_cnt, c, m, F_PRIOR_V2)
            cm_r = obs_seq.cv_mask[:, r_idx].reshape(b * r_cnt, c)
            mm_r = obs_seq.mv_mask[:, r_idx].reshape(b * r_cnt, m)
            dt_r = dt_b[:, None].expand(b, r_cnt).reshape(b * r_cnt)

            if full_hist is not None:
                hw_list = [full_hist[:, :, ti + 1 : ti + 1 + self.cfg.window, :] for ti in refresh_ticks]
                hw_r: Optional[torch.Tensor] = torch.stack(hw_list, dim=1).reshape(
                    b * r_cnt, c + m, self.cfg.window, _HIST_TOKEN_DIM
                )
            else:
                hw_r = None

            edge_r, ctx_cv_r, ctx_mv_r = self._compute_slow_context(
                h_cv=h_cv_r,
                h_mv=h_mv_r,
                pair_stats=ps_r,
                gram_raw=gr_r,
                prior=pr_r,
                dt=dt_r,
                cv_mask=cm_r,
                mv_mask=mm_r,
                hist_window=hw_r,
            )
            edge_r = edge_r.view(b, r_cnt, c, m, self.d_edge)
            ctx_cv_r = ctx_cv_r.view(b, r_cnt, c, self.d_ch)
            ctx_mv_r = ctx_mv_r.view(b, r_cnt, m, self.d_ch)

            if refresh_ticks[0] > 0:
                edge_seg = torch.cat((st.cached_edge.float()[:, None], edge_r), dim=1)
                ctx_cv_seg = torch.cat((st.cached_ctx_cv.float()[:, None], ctx_cv_r), dim=1)
                ctx_mv_seg = torch.cat((st.cached_ctx_mv.float()[:, None], ctx_mv_r), dim=1)
                seg_spans.append((0, refresh_ticks[0]))
            else:
                edge_seg = edge_r
                ctx_cv_seg = ctx_cv_r
                ctx_mv_seg = ctx_mv_r
            for ri, t_start in enumerate(refresh_ticks):
                t_end = refresh_ticks[ri + 1] if (ri + 1) < r_cnt else t_len
                seg_spans.append((t_start, t_end))
            cached_edge_end = edge_r[:, -1]
            cached_ctx_cv_end = ctx_cv_r[:, -1]
            cached_ctx_mv_end = ctx_mv_r[:, -1]
        else:
            edge_seg = st.cached_edge.float()[:, None]
            ctx_cv_seg = st.cached_ctx_cv.float()[:, None]
            ctx_mv_seg = st.cached_ctx_mv.float()[:, None]
            seg_spans.append((0, t_len))
            cached_edge_end = st.cached_edge.float()
            cached_ctx_cv_end = st.cached_ctx_cv.float()
            cached_ctx_mv_end = st.cached_ctx_mv.float()

        # ---- Stage 3: Precompute Edge Cache ONCE on (B, S, C, M, d_edge) & Run Grouped BF16 Readout! ----
        if state_only and (not self.cfg.use_intent_memory):
            # When `use_intent_memory=False`, Stage 3 readout has ZERO effect on `end_state` (100% bit-exact!)
            mu_seq = obs_seq.cv_feat.new_empty((b, 0, m), dtype=torch.float32)
            log_std_seq = obs_seq.cv_feat.new_empty((b, 0, m), dtype=torch.float32)
            cv_node_seq = obs_seq.cv_feat.new_empty((b, 0, c, self.d_ch), dtype=torch.float32)
            mv_node_seq = obs_seq.cv_feat.new_empty((b, 0, m, self.d_ch), dtype=torch.float32)
            intent_h_end = None
            intent_h_snap = None
            ema_intent_h_snap = None
        else:
            if state_only and state_only_tail_start > 0:
                # Trim seg_spans to cover ONLY `[state_only_tail_start, t_len)` for fast `intent_h` warmup
                trimmed_spans: list[tuple[int, int]] = []
                keep_seg_idxs: list[int] = []
                for s_i_tr, (ta_tr, tb_tr) in enumerate(seg_spans):
                    if tb_tr <= state_only_tail_start:
                        continue
                    trimmed_spans.append((max(ta_tr, state_only_tail_start), tb_tr))
                    keep_seg_idxs.append(s_i_tr)
                if keep_seg_idxs:
                    if len(keep_seg_idxs) < len(seg_spans):
                        ks_t = torch.tensor(keep_seg_idxs, device=dev, dtype=torch.long)
                        edge_seg = edge_seg[:, ks_t]
                        ctx_cv_seg = ctx_cv_seg[:, ks_t]
                        ctx_mv_seg = ctx_mv_seg[:, ks_t]
                    seg_spans = trimmed_spans

            edge_cache_all = self._precompute_edge_cache(edge_seg)
            urg_seq = self._urg_tensor(obs_seq)  # (B, T, C, _URG_FEAT_DIM)

            # Group contiguous segments sharing identical span length (1 group in standard T % refresh == 0 runs,
            # at most 3 groups [lead, bulk, tail] when st.tick or t_len is non-aligned!)
            if self.cfg.use_intent_memory:
                assert self.intent_mem is not None and st.intent_h is not None
                z_mv_parts: list[torch.Tensor] = []
                a_cur_parts: list[torch.Tensor] = []
                pa_parts: list[torch.Tensor] = []
                cv_parts: list[torch.Tensor] = []
                n_segs = len(seg_spans)
                s_i = 0
                while s_i < n_segs:
                    span_len = seg_spans[s_i][1] - seg_spans[s_i][0]
                    s_j = s_i + 1
                    while s_j < n_segs and (seg_spans[s_j][1] - seg_spans[s_j][0]) == span_len:
                        s_j += 1
                    n_grp = s_j - s_i
                    t_start_g = seg_spans[s_i][0]
                    t_end_g = seg_spans[s_j - 1][1]
                    t_sl = slice(t_start_g, t_end_g)
                    s_sl = slice(s_i, s_j)
                    ec_g = edge_cache_all if (s_i == 0 and s_j == n_segs) else edge_cache_all.slice_segments(s_sl)

                    t_grp = n_grp * span_len
                    assert u_pipe_seq is not None
                    u_sl = slice(t_start_g - u_pipe_offset, t_end_g - u_pipe_offset)
                    z_mv_g, a_cur_g, pa_g, cv_g = self._fast_readout_trunk_segmented(
                        h_cv=h_cv_seq[:, t_sl].view(b, n_grp, span_len, c, self.d_ch),
                        h_mv=h_mv_seq[:, t_sl].view(b, n_grp, span_len, m, self.d_ch),
                        ctx_cv=ctx_cv_seg[:, s_sl],
                        ctx_mv=ctx_mv_seg[:, s_sl],
                        edge_cache=ec_g,
                        u_pipe=u_pipe_seq[:, u_sl].view(b, n_grp, span_len, m, N_LAG_BINS),
                        urg_vec=urg_seq[:, t_sl].view(b, n_grp, span_len, c, _URG_FEAT_DIM),
                        prior=prior_t[:, t_sl].view(b, n_grp, span_len, c, m, F_PRIOR_V2),
                        cv_mask=obs_seq.cv_mask[:, t_sl].view(b, n_grp, span_len, c),
                        mv_mask=obs_seq.mv_mask[:, t_sl].view(b, n_grp, span_len, m),
                        is_dv=obs_seq.is_dv[:, t_sl].view(b, n_grp, span_len, c),
                    )
                    z_mv_parts.append(z_mv_g.reshape(b, t_grp, m, self.d_ch))
                    a_cur_parts.append(a_cur_g.reshape(b, t_grp, m))
                    pa_parts.append(pa_g.reshape(b, t_grp, 2 * self.d_alarm))
                    cv_parts.append(cv_g.reshape(b, t_grp, c, self.d_ch))
                    s_i = s_j

                if len(z_mv_parts) == 1:
                    z_mv_seq, a_cur_seq, pa_seq, cv_node_seq = (
                        z_mv_parts[0],
                        a_cur_parts[0],
                        pa_parts[0],
                        cv_parts[0],
                    )
                else:
                    z_mv_seq = torch.cat(z_mv_parts, dim=1)
                    a_cur_seq = torch.cat(a_cur_parts, dim=1)
                    pa_seq = torch.cat(pa_parts, dim=1)
                    cv_node_seq = torch.cat(cv_parts, dim=1)

                t_im_sl = slice(state_only_tail_start, t_len) if (state_only and state_only_tail_start > 0) else slice(None)
                intent_h_snap: Optional[torch.Tensor] = None
                ema_intent_h_snap: Optional[torch.Tensor] = None
                if e_tk_use is not None and not state_only:
                    mv_node_seq, intent_h_end, intent_h_snap, ema_intent_h_snap = self.intent_mem.forward_sequence(
                        z_mv_seq,
                        obs_seq.mv_feat[:, t_im_sl],
                        pa_seq,
                        obs_seq.mv_mask[:, t_im_sl],
                        st.intent_h,
                        snapshot_tick=s_tk_use,
                        extra_snap_tick=e_tk_use,
                    )
                elif s_tk_use is not None and not state_only:
                    mv_node_seq, intent_h_end, intent_h_snap = self.intent_mem.forward_sequence(
                        z_mv_seq,
                        obs_seq.mv_feat[:, t_im_sl],
                        pa_seq,
                        obs_seq.mv_mask[:, t_im_sl],
                        st.intent_h,
                        snapshot_tick=s_tk_use,
                    )
                else:
                    mv_node_seq, intent_h_end = self.intent_mem.forward_sequence(
                        z_mv_seq,
                        obs_seq.mv_feat[:, t_im_sl],
                        pa_seq,
                        obs_seq.mv_mask[:, t_im_sl],
                        st.intent_h,
                    )
                if state_only:
                    mu_seq = obs_seq.cv_feat.new_empty((b, 0, m), dtype=torch.float32)
                    log_std_seq = obs_seq.cv_feat.new_empty((b, 0, m), dtype=torch.float32)
                else:
                    fn_heads = self._get_compiled("action_heads", self._apply_action_heads)
                    mu_seq, log_std_seq = fn_heads(mv_node_seq, a_cur_seq, pa_seq, obs_seq.mv_mask)
            else:
                intent_h_snap = None
                ema_intent_h_snap = None
                mu_parts: list[torch.Tensor] = []
                ls_parts: list[torch.Tensor] = []
                cv_parts = []
                mv_parts: list[torch.Tensor] = []
                n_segs = len(seg_spans)
                s_i = 0
                while s_i < n_segs:
                    span_len = seg_spans[s_i][1] - seg_spans[s_i][0]
                    s_j = s_i + 1
                    while s_j < n_segs and (seg_spans[s_j][1] - seg_spans[s_j][0]) == span_len:
                        s_j += 1
                    n_grp = s_j - s_i
                    t_start_g = seg_spans[s_i][0]
                    t_end_g = seg_spans[s_j - 1][1]
                    t_sl = slice(t_start_g, t_end_g)
                    s_sl = slice(s_i, s_j)
                    ec_g = edge_cache_all if (s_i == 0 and s_j == n_segs) else edge_cache_all.slice_segments(s_sl)

                    mu_g, ls_g, cv_g, mv_g = self._fast_readout_segmented(
                        h_cv=h_cv_seq[:, t_sl].view(b, n_grp, span_len, c, self.d_ch),
                        h_mv=h_mv_seq[:, t_sl].view(b, n_grp, span_len, m, self.d_ch),
                        ctx_cv=ctx_cv_seg[:, s_sl],
                        ctx_mv=ctx_mv_seg[:, s_sl],
                        edge_cache=ec_g,
                        u_pipe=u_pipe_seq[:, t_sl].view(b, n_grp, span_len, m, N_LAG_BINS),
                        urg_vec=urg_seq[:, t_sl].view(b, n_grp, span_len, c, _URG_FEAT_DIM),
                        prior=prior_t[:, t_sl].view(b, n_grp, span_len, c, m, F_PRIOR_V2),
                        cv_mask=obs_seq.cv_mask[:, t_sl].view(b, n_grp, span_len, c),
                        mv_mask=obs_seq.mv_mask[:, t_sl].view(b, n_grp, span_len, m),
                        is_dv=obs_seq.is_dv[:, t_sl].view(b, n_grp, span_len, c),
                    )
                    t_grp = n_grp * span_len
                    mu_parts.append(mu_g.reshape(b, t_grp, m))
                    ls_parts.append(ls_g.reshape(b, t_grp, m))
                    cv_parts.append(cv_g.reshape(b, t_grp, c, self.d_ch))
                    mv_parts.append(mv_g.reshape(b, t_grp, m, self.d_ch))
                    s_i = s_j

                if len(mu_parts) == 1:
                    mu_seq, log_std_seq, cv_node_seq, mv_node_seq = mu_parts[0], ls_parts[0], cv_parts[0], mv_parts[0]
                else:
                    mu_seq = torch.cat(mu_parts, dim=1)
                    log_std_seq = torch.cat(ls_parts, dim=1)
                    cv_node_seq = torch.cat(cv_parts, dim=1)
                    mv_node_seq = torch.cat(mv_parts, dim=1)
                intent_h_end = None

        end_state = M5State(
            tick=st.tick + t_len,
            has_ctx=True,
            du_ring=du_ring_end,
            pair_fast=pair_fast,
            u2_fast=u2_fast,
            y2_fast=y2_fast,
            pair_slow=pair_slow,
            u2_slow=u2_slow,
            y2_slow=y2_slow,
            pair_excit=pair_excit,
            u2_excit=u2_excit,
            y2_excit=y2_excit,
            excit_count=excit_count,
            gram_fast=gram_fast,
            gram_slow=gram_slow,
            gram_excit=gram_excit,
            gram_u2_fast=gram_u2_fast,
            gram_u2_slow=gram_u2_slow,
            gram_u2_excit=gram_u2_excit,
            ms_e1=ms_e1,
            ms_e2=ms_e2,
            gru_h=gru_h,
            hist_ring=hist_ring_end,
            cached_edge=cached_edge_end,
            cached_ctx_cv=cached_ctx_cv_end,
            cached_ctx_mv=cached_ctx_mv_end,
            cached_edge_proj=None,
            glr_h=glr_h_end,
            learned_pair_state=learned_pair_end,
            intent_h=intent_h_end,
            pair_state_stale=end_pair_state_stale,
        )
        if return_features or return_paired_aux:
            seg_tick_list: list[int] = []
            for s_idx, (t_a, t_b) in enumerate(seg_spans):
                seg_tick_list.extend([s_idx] * (t_b - t_a))
            seg_tick_idx = torch.tensor(seg_tick_list, device=dev, dtype=torch.long)
            feats_out: dict[str, Any] = {}
            if return_features:
                feats_out.update(
                    dict(
                        edge_feat_seg=edge_seg,
                        seg_tick_idx=seg_tick_idx,
                        seg_spans=tuple(seg_spans),
                        cv_feat=cv_node_seq,
                        mv_feat=mv_node_seq,
                    )
                )
                if expand_edge_feat:
                    feats_out["edge_feat"] = edge_seg[:, seg_tick_idx]
            if return_paired_aux:
                if s_tk_use is not None:
                    snap_seg_i = seg_tick_list[s_tk_use]
                    du_ring_snap = full_du[:, s_tk_use + 1 : s_tk_use + 1 + W_PIPE].transpose(1, 2).flip(-1).contiguous()
                    hist_ring_snap = (
                        full_hist[:, :, s_tk_use + 1 : s_tk_use + 1 + self.cfg.window, :].contiguous()
                        if full_hist is not None
                        else None
                    )
                    if snap_fixed_pair is not None:
                        (
                            pf_s, u2f_s, y2f_s, ps_s, u2s_s, y2s_s, pe_s, u2e_s, y2e_s, ec_s,
                            gf_s, gs_s, ge_s, gu2f_s, gu2s_s, gu2e_s,
                        ) = snap_fixed_pair
                    else:
                        pf_s, u2f_s, y2f_s = pair_fast, u2_fast, y2_fast
                        ps_s, u2s_s, y2s_s = pair_slow, u2_slow, y2_slow
                        pe_s, u2e_s, y2e_s, ec_s = pair_excit, u2_excit, y2_excit, excit_count
                        gf_s, gs_s, ge_s = gram_fast, gram_slow, gram_excit
                        gu2f_s, gu2s_s, gu2e_s = gram_u2_fast, gram_u2_slow, gram_u2_excit
                    feats_out["snapshot_state"] = M5State(
                        tick=st.tick + s_tk_use + 1,
                        has_ctx=True,
                        du_ring=du_ring_snap,
                        pair_fast=pf_s,
                        u2_fast=u2f_s,
                        y2_fast=y2f_s,
                        pair_slow=ps_s,
                        u2_slow=u2s_s,
                        y2_slow=y2s_s,
                        pair_excit=pe_s,
                        u2_excit=u2e_s,
                        y2_excit=y2e_s,
                        excit_count=ec_s,
                        gram_fast=gf_s,
                        gram_slow=gs_s,
                        gram_excit=ge_s,
                        gram_u2_fast=gu2f_s,
                        gram_u2_slow=gu2s_s,
                        gram_u2_excit=gu2e_s,
                        ms_e1=ms_e1,
                        ms_e2=ms_e2,
                        gru_h=gru_h,
                        hist_ring=hist_ring_snap,
                        cached_edge=edge_seg[:, snap_seg_i],
                        cached_ctx_cv=ctx_cv_seg[:, snap_seg_i],
                        cached_ctx_mv=ctx_mv_seg[:, snap_seg_i],
                        cached_edge_proj=None,
                        glr_h=snap_glr_h,
                        learned_pair_state=snap_lp_state,
                        intent_h=intent_h_snap,
                        pair_state_stale=end_pair_state_stale,
                    )
                if e_tk_use is not None and self.cfg.temporal_mode == "gated_linear" and self.cfg.pair_mem_mode == "learned_gated":
                    ema_seg_i = seg_tick_list[e_tk_use]
                    du_ring_ema = full_du[:, e_tk_use + 1 : e_tk_use + 1 + W_PIPE].transpose(1, 2).flip(-1).detach().contiguous()
                    hist_ring_ema = (
                        full_hist[:, :, e_tk_use + 1 : e_tk_use + 1 + self.cfg.window, :].detach().contiguous()
                        if full_hist is not None
                        else None
                    )
                    feats_out["ema_snapshot_state"] = M5State(
                        tick=st.tick + e_tk_use + 1,
                        has_ctx=True,
                        du_ring=du_ring_ema,
                        pair_fast=pair_fast.detach(),
                        u2_fast=u2_fast.detach(),
                        y2_fast=y2_fast.detach(),
                        pair_slow=pair_slow.detach(),
                        u2_slow=u2_slow.detach(),
                        y2_slow=y2_slow.detach(),
                        pair_excit=pair_excit.detach(),
                        u2_excit=u2_excit.detach(),
                        y2_excit=y2_excit.detach(),
                        excit_count=excit_count.detach(),
                        gram_fast=gram_fast.detach(),
                        gram_slow=gram_slow.detach(),
                        gram_excit=gram_excit.detach(),
                        gram_u2_fast=gram_u2_fast.detach(),
                        gram_u2_slow=gram_u2_slow.detach(),
                        gram_u2_excit=gram_u2_excit.detach(),
                        ms_e1=ms_e1.detach(),
                        ms_e2=ms_e2.detach(),
                        gru_h=gru_h.detach(),
                        hist_ring=hist_ring_ema,
                        cached_edge=edge_seg[:, ema_seg_i].detach(),
                        cached_ctx_cv=ctx_cv_seg[:, ema_seg_i].detach(),
                        cached_ctx_mv=ctx_mv_seg[:, ema_seg_i].detach(),
                        cached_edge_proj=None,
                        glr_h=ema_snap_glr_h,
                        learned_pair_state=ema_snap_lp_state,
                        intent_h=ema_intent_h_snap,
                        pair_state_stale=end_pair_state_stale,
                    )
                if v_st_use is not None and val_h_all_seq is not None and val_pair_corr_abs is not None:
                    v_seg_idx = seg_tick_idx[v_st_use:]
                    feats_out["val_h_all"] = val_h_all_seq
                    feats_out["val_ctx_cv"] = ctx_cv_seg.detach()[:, v_seg_idx]
                    feats_out["val_ctx_mv"] = ctx_mv_seg.detach()[:, v_seg_idx]
                    feats_out["val_pair_corr_abs"] = val_pair_corr_abs
            return mu_seq, log_std_seq, end_state, feats_out
        return mu_seq, log_std_seq, end_state


# ==============================================================================
# Cleanly Separable TRAINING-ONLY Auxiliary SysID Heads & Privileged Critic
# (100% STRIPPED AT CHECKPOINT EXPORT / DEPLOY!)
# ==============================================================================
class M5AuxSysIDHeads(nn.Module):
    """Training-only auxiliary SysID & fault representation supervision heads.

    Supervises `M5Policy`'s internal edge, CV, and MV representations during training so
    60-edge blind MIMO identification learns directly from dense representation signals
    instead of stalling on 1-bit scalar RLOO returns. 100% stripped at deploy export!
    """

    def __init__(self, cfg: M5Config) -> None:
        super().__init__()
        d_ch = cfg.d_ch
        d_edge = cfg.d_edge
        h_e = max(64, d_edge)
        h_n = max(64, d_ch // 2)

        self.edge_trunk = nn.Sequential(
            RMSNorm(d_edge),
            nn.Linear(d_edge, h_e),
            nn.SiLU(),
        )
        # Edge heads: sign_logit (-> tanh), log_abs_K, 15-bin dead time, is_coupled, is_rhp
        self.head_sign = nn.Linear(h_e, 1)
        self.head_log_abs_k = nn.Linear(h_e, 1)
        self.head_dead_bin = nn.Linear(h_e, N_LAG_BINS)
        self.head_is_coupled = nn.Linear(h_e, 1)
        self.head_is_rhp = nn.Linear(h_e, 1)

        # CV heads: is_frozen, is_integrating
        self.cv_trunk = nn.Sequential(
            RMSNorm(d_ch),
            nn.Linear(d_ch, h_n),
            nn.SiLU(),
        )
        self.head_is_frozen = nn.Linear(h_n, 1)
        self.head_is_integrating = nn.Linear(h_n, 1)

        # MV head: is_stuck
        self.mv_trunk = nn.Sequential(
            RMSNorm(d_ch),
            nn.Linear(d_ch, h_n),
            nn.SiLU(),
        )
        self.head_is_stuck = nn.Linear(h_n, 1)

    def forward(
        self,
        edge_feat: torch.Tensor,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        ef = self.edge_trunk(edge_feat.float())
        cf = self.cv_trunk(cv_feat.float())
        mf = self.mv_trunk(mv_feat.float())
        sign_logit = self.head_sign(ef).squeeze(-1)
        return dict(
            sign_logit=sign_logit,
            sign_tanh=torch.tanh(sign_logit),
            log_abs_k=self.head_log_abs_k(ef).squeeze(-1),
            dead_bin_logits=self.head_dead_bin(ef),
            is_coupled_logit=self.head_is_coupled(ef).squeeze(-1),
            is_rhp_logit=self.head_is_rhp(ef).squeeze(-1),
            is_frozen_logit=self.head_is_frozen(cf).squeeze(-1),
            is_integrating_logit=self.head_is_integrating(cf).squeeze(-1),
            is_stuck_logit=self.head_is_stuck(mf).squeeze(-1),
        )

    def compute_loss(
        self,
        preds: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
        *,
        edge_mask: Optional[torch.Tensor] = None,
        coupled_mask: Optional[torch.Tensor] = None,
        cv_mask: Optional[torch.Tensor] = None,
        mv_mask: Optional[torch.Tensor] = None,
        weights: Optional[Mapping[str, float]] = None,
        denominators: Optional[Mapping[str, Union[float, torch.Tensor]]] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute masked multi-task SysID + fault auxiliary losses (returns dict with `total_loss`).

        When `denominators` is provided (keys: `'sign_k'`, `'coupled'`, `'edge'`, `'cv'`, `'mv'`),
        each head divides by its full-rollout global active count so gradient accumulation is
        100% invariant to arbitrary `(micro_batch, time_chunk)` splits!
        """
        w_cfg = dict(
            sign_k=1.0,
            log_abs_k=0.5,
            dead_bin=0.5,
            is_coupled=0.5,
            is_rhp=0.5,
            is_frozen=0.5,
            is_integrating=0.5,
            is_stuck=0.5,
        )
        if weights is not None:
            w_cfg.update({k: float(v) for k, v in weights.items()})

        ref = preds["sign_tanh"]
        total = ref.new_zeros(())
        out: dict[str, torch.Tensor] = {}

        def _masked_mean(
            loss_elem: torch.Tensor,
            mask: Optional[torch.Tensor],
            denom_key: Optional[str] = None,
        ) -> torch.Tensor:
            if mask is None:
                return loss_elem.mean()
            m = mask.to(device=loss_elem.device, dtype=loss_elem.dtype)
            if denominators is not None and denom_key is not None and denom_key in denominators:
                d_raw = denominators[denom_key]
                denom = (
                    d_raw.to(device=loss_elem.device, dtype=loss_elem.dtype).clamp_min(1.0)
                    if isinstance(d_raw, torch.Tensor)
                    else max(1.0, float(d_raw))
                )
            else:
                denom = m.sum().clamp_min(1.0)
            return (loss_elem * m).sum() / denom

        em = edge_mask
        cm_coup = coupled_mask if coupled_mask is not None else em

        if "sign_k" in targets:
            tgt = targets["sign_k"].float()
            # Masked Huber on tanh + BCE on sign_logit for coupled edges (fast convergence!)
            m_s = cm_coup
            if m_s is None:
                m_s = (tgt.abs() > 0.5).float()
            else:
                m_s = m_s.float() * (tgt.abs() > 0.5).float()
            l_reg = F.smooth_l1_loss(preds["sign_tanh"], tgt, reduction="none")
            l_bce = F.binary_cross_entropy_with_logits(preds["sign_logit"], (tgt > 0.0).float(), reduction="none")
            l_sign = _masked_mean(0.5 * l_reg + 0.5 * l_bce, m_s, "sign_k")
            out["loss_sign_k"] = l_sign
            total = total + w_cfg["sign_k"] * l_sign

        if "log_abs_k" in targets:
            l_k = _masked_mean(
                F.smooth_l1_loss(preds["log_abs_k"], targets["log_abs_k"].float(), reduction="none"),
                cm_coup,
                "coupled",
            )
            out["loss_log_abs_k"] = l_k
            total = total + w_cfg["log_abs_k"] * l_k

        if "dead_bin" in targets:
            logits = preds["dead_bin_logits"]
            tgt_b = targets["dead_bin"].long().clamp(0, N_LAG_BINS - 1)
            ce = F.cross_entropy(logits.reshape(-1, N_LAG_BINS), tgt_b.reshape(-1), reduction="none").reshape_as(tgt_b)
            l_db = _masked_mean(ce, cm_coup, "coupled")
            out["loss_dead_bin"] = l_db
            total = total + w_cfg["dead_bin"] * l_db

        if "is_coupled" in targets:
            l_cp = _masked_mean(
                F.binary_cross_entropy_with_logits(preds["is_coupled_logit"], targets["is_coupled"].float(), reduction="none"),
                em,
                "edge",
            )
            out["loss_is_coupled"] = l_cp
            total = total + w_cfg["is_coupled"] * l_cp

        if "is_rhp" in targets:
            l_rhp = _masked_mean(
                F.binary_cross_entropy_with_logits(preds["is_rhp_logit"], targets["is_rhp"].float(), reduction="none"),
                cm_coup,
                "coupled",
            )
            out["loss_is_rhp"] = l_rhp
            total = total + w_cfg["is_rhp"] * l_rhp

        if "is_frozen" in targets:
            l_fr = _masked_mean(
                F.binary_cross_entropy_with_logits(preds["is_frozen_logit"], targets["is_frozen"].float(), reduction="none"),
                cv_mask,
                "cv",
            )
            out["loss_is_frozen"] = l_fr
            total = total + w_cfg["is_frozen"] * l_fr

        if "is_integrating" in targets:
            l_int = _masked_mean(
                F.binary_cross_entropy_with_logits(
                    preds["is_integrating_logit"], targets["is_integrating"].float(), reduction="none"
                ),
                cv_mask,
                "cv",
            )
            out["loss_is_integrating"] = l_int
            total = total + w_cfg["is_integrating"] * l_int

        if "is_stuck" in targets:
            l_st = _masked_mean(
                F.binary_cross_entropy_with_logits(preds["is_stuck_logit"], targets["is_stuck"].float(), reduction="none"),
                mv_mask,
                "mv",
            )
            out["loss_is_stuck"] = l_st
            total = total + w_cfg["is_stuck"] * l_st

        out["total_loss"] = total
        return out


class M5PrivilegedCritic(nn.Module):
    """Lightweight training-only asymmetric value critic `V_phi(cv_feat, mv_feat, priv_summary)` for GAE.

    100% pure RL (ZERO MPC teacher!), 100% discarded at checkpoint export / deploy.
    """

    def __init__(self, cfg: M5Config, priv_dim: int = 16) -> None:
        super().__init__()
        d_ch = cfg.d_ch
        h = max(128, d_ch // 2)
        self.priv_dim = int(priv_dim)

        self.cv_norm = RMSNorm(d_ch)
        self.cv_att = nn.Linear(d_ch, 1, bias=False)
        self.cv_proj = nn.Linear(d_ch, h)

        self.mv_norm = RMSNorm(d_ch)
        self.mv_att = nn.Linear(d_ch, 1, bias=False)
        self.mv_proj = nn.Linear(d_ch, h)

        self.priv_enc = nn.Sequential(
            nn.Linear(self.priv_dim, h),
            RMSNorm(h),
            nn.SiLU(),
            nn.Linear(h, h),
        )
        self.val_head = nn.Sequential(
            nn.Linear(3 * h, h),
            RMSNorm(h),
            nn.SiLU(),
            nn.Linear(h, 1),
        )
        nn.init.normal_(self.val_head[-1].weight, std=0.02)
        nn.init.zeros_(self.val_head[-1].bias)

    def forward(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        priv_summary: torch.Tensor,
        *,
        cv_mask: Optional[torch.Tensor] = None,
        mv_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute scalar value estimate `(...,)` from policy channel features + compact privileged summary."""
        cf = self.cv_norm(cv_feat.float())
        mf = self.mv_norm(mv_feat.float())

        c_logits = self.cv_att(cf).squeeze(-1)
        if cv_mask is not None:
            cm_b = cv_mask > 0.5
            c_logits = c_logits.masked_fill(~cm_b, -1e4)
            wc = torch.softmax(c_logits, dim=-1) * cm_b.float()
        else:
            wc = torch.softmax(c_logits, dim=-1)
        cv_pool = (self.cv_proj(cf) * wc.unsqueeze(-1)).sum(dim=-2)

        m_logits = self.mv_att(mf).squeeze(-1)
        if mv_mask is not None:
            mm_b = mv_mask > 0.5
            m_logits = m_logits.masked_fill(~mm_b, -1e4)
            wm = torch.softmax(m_logits, dim=-1) * mm_b.float()
        else:
            wm = torch.softmax(m_logits, dim=-1)
        mv_pool = (self.mv_proj(mf) * wm.unsqueeze(-1)).sum(dim=-2)

        pv = self.priv_enc(priv_summary.float())
        return self.val_head(torch.cat((cv_pool, mv_pool, pv), dim=-1)).squeeze(-1)


def apply_small_gain_action_head_init(policy: M5Policy, gain: float = 0.02) -> None:
    """Scale-invariant small-gain init (`std = gain / sqrt(d_ch)`) on action output heads.

    Prevents width-dependent `tanh` rail-lock at initialization (`|mu| ~ 0.8` -> `sech^2 ~ 0.05`)
    across `tiny/small/medium/large` so pure-RL rollouts start near bumpless Hold with full
    unclipped counterfactual sibling spread and unsuppressed policy gradients.
    """
    if getattr(policy.cfg, "clean_readout", False):
        # `mu_center` already scales features by `1/sqrt(d_ch)`; keep gentle O(0.02) head std.
        std_clean = min(max(float(gain), 0.01), 0.1)
        with torch.no_grad():
            nn.init.normal_(policy.mu_head.weight, mean=0.0, std=std_clean)
            nn.init.zeros_(policy.mu_head.bias)
            if policy.act_init_head is not None:
                nn.init.normal_(policy.act_init_head.weight, mean=0.0, std=std_clean / math.sqrt(max(1, int(policy.d_ch))))
                nn.init.zeros_(policy.act_init_head.bias)
            for ref_blk in policy.refine_steps:
                nn.init.normal_(ref_blk.act_proj.weight, mean=0.0, std=std_clean / math.sqrt(max(1, int(policy.d_ch))))
                nn.init.zeros_(ref_blk.act_proj.bias)
        return
    std = float(gain) / math.sqrt(max(1, int(policy.d_ch)))
    with torch.no_grad():
        nn.init.normal_(policy.mu_head.weight, mean=0.0, std=std)
        nn.init.zeros_(policy.mu_head.bias)
        if policy.act_init_head is not None:
            nn.init.normal_(policy.act_init_head.weight, mean=0.0, std=std)
            nn.init.zeros_(policy.act_init_head.bias)
        for ref_blk in policy.refine_steps:
            nn.init.normal_(ref_blk.act_proj.weight, mean=0.0, std=std)
            nn.init.zeros_(ref_blk.act_proj.bias)


class M5TrainWrapper(nn.Module):
    """Training-only container bundling deployable `policy` with separable `aux_heads` and `critic`."""

    def __init__(self, cfg: M5Config, *, priv_dim: int = 16, use_critic: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.policy = M5Policy(cfg)
        self.aux_heads = M5AuxSysIDHeads(cfg)
        self.critic: Optional[M5PrivilegedCritic] = M5PrivilegedCritic(cfg, priv_dim=priv_dim) if use_critic else None

    def export_deploy_state_dict(self) -> dict[str, torch.Tensor]:
        """Export a deploy-only `M5Policy` state_dict with 100% of aux_heads & critic weights stripped."""
        return export_deploy_state_dict(self)


def _strip_prefix(key: str, prefix: str) -> str:
    return key[len(prefix) :] if key.startswith(prefix) else key


def _strip_orig_mod_segments(key: str) -> str:
    parts = [p for p in str(key).split(".") if p != "_orig_mod"]
    return ".".join(parts)


def export_deploy_state_dict(
    model_or_state: Union[M5Policy, M5TrainWrapper, Mapping[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Strip 100% of training-only `aux_heads` & `critic` weights and verify zero forbidden keys remain."""
    cur: Any = model_or_state
    while hasattr(cur, "_orig_mod"):
        cur = cur._orig_mod
    if isinstance(cur, M5TrainWrapper):
        raw_sd: Mapping[str, torch.Tensor] = cur.state_dict()
    elif isinstance(cur, M5Policy):
        raw_sd = cur.state_dict()
    elif isinstance(cur, Mapping):
        raw_sd = cur
    else:
        raise TypeError(f"Expected M5Policy, M5TrainWrapper, or state_dict Mapping; got {type(model_or_state).__name__}")

    clean: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = _strip_orig_mod_segments(str(k))
        if nk.startswith("aux_heads.") or nk.startswith("critic."):
            continue
        nk = _strip_prefix(nk, "policy.")
        nk = _strip_orig_mod_segments(nk)
        lower_k = nk.lower()
        for frag in _FORBIDDEN_DEPLOY_FRAGMENTS:
            if frag in lower_k:
                raise RuntimeError(f"Constitutional violation: forbidden training-only key {nk!r} leaked into deploy export!")
        clean[nk] = v.detach().clone()

    if not clean:
        raise ValueError("export_deploy_state_dict produced an empty state_dict")
    return clean


def m5_model_size(cfg_or_net: Union[M5Config, M5Policy]) -> int:
    """Return exact deployable parameter count for `M5Policy` without allocating weights when given `M5Config`."""
    if isinstance(cfg_or_net, M5Policy):
        return sum(p.numel() for p in cfg_or_net.parameters())
    with torch.device("meta"):
        net = M5Policy(cfg_or_net)
    return sum(p.numel() for p in net.parameters())


def m5_model_name(cfg_or_net: Union[M5Config, M5Policy]) -> str:
    """Return canonical AIO M.5 identifier `AIO M.5.<params>.PureNeural`."""
    n = m5_model_size(cfg_or_net)
    if n >= 999_500_000:
        tag = f"{round(n / 1_000_000_000)}B"
    elif n >= 999_500:
        tag = f"{round(n / 1_000_000)}M"
    elif n >= 1_000:
        tag = f"{round(n / 1_000)}K"
    else:
        tag = str(n)
    return f"AIO M.5.{tag}.PureNeural"


__all__ = [
    "W_PIPE",
    "LAG_BINS_V5",
    "N_LAG_BINS",
    "M5_SIZES",
    "lag_to_bin_index",
    "RMSNorm",
    "RunningStandardize",
    "M5Config",
    "M5State",
    "PolicyCacheFingerprint",
    "policy_cache_fingerprint",
    "PairGramBoundaryState",
    "LearnedPairBoundaryState",
    "CachedRefreshChunk",
    "CascadedMultiScaleMemory",
    "FastGRUCell",
    "SharedGatedLinearRecurrence",
    "LearnedPairState",
    "LearnedGatedPairMemory",
    "LearnedBasisPoolEncoder",
    "intent_memory_dim",
    "IntentWorkingMemory",
    "LagPoolEncoder",
    "AxialPairMix",
    "ActionRefinementStep",
    "M5Policy",
    "M5AuxSysIDHeads",
    "M5PrivilegedCritic",
    "M5TrainWrapper",
    "export_deploy_state_dict",
    "m5_model_size",
    "m5_model_name",
]
