"""DreamerV3 Symlog TwoHot Truncated Value Head & Training Wrapper for AIO M.5 Search.

Provides scale-robust distributional value estimation strictly from public causal `M5State`
representations (ZERO privileged simulator features, ZERO plant/price leakage, 100% invariant
across `12x5`, `24x10`, `48x20`, and all 4 `(temporal_mode x pair_mem_mode)` combinations):

  1. Exact math primitives:
       - `symlog(x) = sign(x) * log1p(|x|)`
       - `symexp(z) = sign(z) * expm1(|z|)`
       - `twohot_encode(target_symlog, bins)` (DreamerV3 exact two-hot target projection)
  2. `SymlogTwoHotValueHead(nn.Module)`:
       - Uniform symlog bin support (`num_bins=129` on `[-12.0, 12.0]`, covering raw values up
         to `±symexp(12) ≈ ±162,754` with ultra-fine logarithmic resolution near 0).
       - Public scale-invariant `extract_features(policy, state, obs_v2=None)` pooling CV/MV
         recurrent states (`gru_h` or `glr_h`) + cached context + excitation-gated pair
         correlation summary + optional `obs_v2` urgency summary with masked `(mean, max, std)`.
       - Zero-initialized final linear head (`logits = 0` -> exact `0.0` initial value).
       - FP32-exact `predict_value(logits)` and TwoHot cross-entropy `loss(logits, target_raw)`.
  3. `M5SearchTrainWrapper(nn.Module)`:
       - Bundles `policy` (initialized via `apply_safe_near_zero_action_init`), `value_head`,
         and frozen `ema_policy` (`requires_grad=False`) with `update_ema(tau)` and smooth
         CE-calibrated `bootstrap_weight(recent_val_ce)` gating.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

from aio.m4.core_v5 import M5Config, M5Policy, M5State, RMSNorm
from aio.m4.obs_v2 import ObsV2Step
from aio.m5_search.policy_init import (
    DEFAULT_INIT_LOG_STD,
    DEFAULT_SAFE_ACTION_INIT_GAIN,
    apply_safe_near_zero_action_init,
    export_deploy_actor_checkpoint,
)


def _autocast_device_type(device: torch.device) -> str:
    return device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Exact odd-symmetric logarithmic compression `sign(x) * log1p(|x|)`."""
    xf = x if x.is_floating_point() else x.float()
    return torch.sign(xf) * torch.log1p(torch.abs(xf))


def symexp(z: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `symlog`: `sign(z) * expm1(|z|)`."""
    zf = z if z.is_floating_point() else z.float()
    return torch.sign(zf) * torch.expm1(torch.abs(zf))


def twohot_encode(target_symlog: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Exact DreamerV3 two-hot encoding of `target_symlog` onto 1-D sorted `bins`.

    Clamps `target_symlog` inside `[bins[0], bins[-1]]` and places linear interpolation weights
    `w_hi = (z - b_lo) / (b_hi - b_lo)` and `w_lo = 1 - w_hi` onto adjacent bin indices
    `(idx_lo, idx_hi = idx_lo + 1)`. Guarantees:
      - `twohot.sum(dim=-1) == 1.0`
      - `(twohot * bins).sum(dim=-1) == clamp(target_symlog, bins[0], bins[-1])` to `< 1e-6`
      - Zero CPU syncs (`.item()` / `.nonzero()` free) and works on arbitrary leading shapes.
    """
    if bins.ndim != 1 or int(bins.numel()) < 2:
        raise ValueError(f"bins must be a 1-D tensor with at least 2 elements, got shape {tuple(bins.shape)}")

    b_f = bins if bins.is_floating_point() else bins.float()
    num_bins = int(b_f.numel())
    z = target_symlog.to(device=b_f.device, dtype=b_f.dtype)
    z_c = z.clamp(min=b_f[0], max=b_f[-1])

    # Largest index idx_lo in [0, num_bins - 2] with bins[idx_lo] <= z_c (strictly distinct from idx_hi).
    idx_lo = (torch.searchsorted(b_f, z_c, right=True) - 1).clamp(0, num_bins - 2)
    idx_hi = idx_lo + 1

    b_lo = b_f[idx_lo]
    b_hi = b_f[idx_hi]
    denom = (b_hi - b_lo).clamp_min(1e-12)
    w_hi = ((z_c - b_lo) / denom).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi

    out = torch.zeros((*z_c.shape, num_bins), device=b_f.device, dtype=b_f.dtype)
    out.scatter_(-1, idx_lo.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_(-1, idx_hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def _masked_pool_mean_max_std(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Scale-invariant & permutation-invariant masked `(mean, max, std)` pooling `(B, N, D) -> (B, 3*D)`.

    Uses safe finite fill values and `+ 1e-6` inside `sqrt` so both forward and backward remain
    100% finite even when `N <= 1`, `x == 0`, or all channels in a batch item are masked out.
    """
    b, n, d = x.shape
    xf = x.float()
    if n == 0:
        return xf.new_zeros((b, 3 * d))

    if mask is None:
        mean = xf.mean(dim=1)
        mx = xf.amax(dim=1)
        var = (xf - mean.unsqueeze(1)).pow(2).mean(dim=1)
        std = torch.sqrt(var.clamp_min(0.0) + 1e-6)
        return torch.cat((mean, mx, std), dim=-1)

    m_b = mask.to(device=xf.device) > 0.5  # (B, N)
    m_f = m_b.float().unsqueeze(-1)  # (B, N, 1)
    cnt_raw = m_f.sum(dim=1)  # (B, 1)
    cnt = cnt_raw.clamp_min(1.0)
    has_any = (cnt_raw > 0.5).float()

    mean = (xf * m_f).sum(dim=1) / cnt
    # Finite lower sentinel strictly below every entry in `xf` -> zero NaN in backward even if mask is empty.
    sentinel = xf.amin(dim=1, keepdim=True).detach() - 1.0
    mx = torch.where(m_b.unsqueeze(-1), xf, sentinel).amax(dim=1) * has_any
    var = ((xf - mean.unsqueeze(1)).pow(2) * m_f).sum(dim=1) / cnt
    std = torch.sqrt(var.clamp_min(0.0) + 1e-6) * has_any
    return torch.cat((mean, mx, std), dim=-1)


def _masked_scalar_mean_max(x: torch.Tensor, mask: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked `(mean, max)` over channel dimension `(B, N) -> ((B, 1), (B, 1))` in FP32."""
    xf = x.float()
    if xf.shape[1] == 0:
        z = xf.new_zeros((xf.shape[0], 1))
        return z, z
    if mask is None:
        return xf.mean(dim=1, keepdim=True), xf.amax(dim=1, keepdim=True)
    m_b = mask.to(device=xf.device) > 0.5
    m_f = m_b.float()
    cnt_raw = m_f.sum(dim=1, keepdim=True)
    has_any = (cnt_raw > 0.5).float()
    mean = (xf * m_f).sum(dim=1, keepdim=True) / cnt_raw.clamp_min(1.0)
    sentinel = xf.amin(dim=1, keepdim=True).detach() - 1.0
    mx = torch.where(m_b, xf, sentinel).amax(dim=1, keepdim=True) * has_any
    return mean, mx


def _last_step_2d(t: torch.Tensor) -> torch.Tensor:
    """Normalize a single-step `(B, N)` or sequence `(B, T, N)` tensor to `(B, N)`."""
    if t.ndim == 3:
        return t[:, -1]
    return t


class SymlogTwoHotValueHead(nn.Module):
    """DreamerV3 Symlog TwoHot truncated value critic strictly on public causal `M5State`.

    Zero privileged simulator leakage: consumes ONLY public `M5State` recurrent/context tensors
    and optional public `ObsV2Step` masks/urgency summaries. Fixed-width representation works
    identically across variable `(C, M)` plant sizes (`12x5`, `24x10`, `48x20`, mech, comp) and
    all 4 `(temporal_mode x pair_mem_mode)` architectural combinations.
    """

    _PAIR_SUMMARY_DIM: int = 2
    _OBS_SUMMARY_DIM: int = 10

    def __init__(
        self,
        d_ch: int,
        *,
        num_bins: int = 129,
        min_symlog: float = -12.0,
        max_symlog: float = 12.0,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if int(d_ch) < 1:
            raise ValueError(f"d_ch must be >= 1, got {d_ch!r}")
        if int(num_bins) < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins!r}")
        if not (math.isfinite(float(min_symlog)) and math.isfinite(float(max_symlog)) and float(min_symlog) < float(max_symlog)):
            raise ValueError(f"Expected finite min_symlog < max_symlog, got ({min_symlog!r}, {max_symlog!r})")
        if int(hidden_dim) < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim!r}")

        self.d_ch: int = int(d_ch)
        self.num_bins: int = int(num_bins)
        self.min_symlog: float = float(min_symlog)
        self.max_symlog: float = float(max_symlog)
        self.hidden_dim: int = int(hidden_dim)
        self.feat_dim: int = 6 * self.d_ch + self._PAIR_SUMMARY_DIM + self._OBS_SUMMARY_DIM

        self.register_buffer(
            "bins",
            torch.linspace(self.min_symlog, self.max_symlog, self.num_bins, dtype=torch.float32),
        )

        self.in_norm = RMSNorm(self.feat_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.feat_dim, self.hidden_dim),
            RMSNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            RMSNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.logits_head = nn.Linear(self.hidden_dim, self.num_bins)
        # DreamerV3 zero-init final layer -> uniform bin logits -> exact 0.0 initial value prediction!
        nn.init.zeros_(self.logits_head.weight)
        nn.init.zeros_(self.logits_head.bias)

    def extract_features(
        self,
        policy: M5Policy,
        state: M5State,
        obs_v2: Optional[ObsV2Step] = None,
    ) -> torch.Tensor:
        """Extract a fixed-width scale-invariant public representation `(B, feat_dim)` from `M5State`.

        Supports BOTH `temporal_mode="gru_ms"` (`state.gru_h`) and `temporal_mode="gated_linear"`
        (`state.glr_h`), AND BOTH `pair_mem_mode="fixed_stats"` and `pair_mem_mode="learned_gated"`.
        Applies exact masking when `obs_v2` provides `cv_mask` / `mv_mask`.
        """
        pol: Any = policy
        while hasattr(pol, "_orig_mod"):
            pol = pol._orig_mod
        if not isinstance(pol, M5Policy):
            raise TypeError(f"extract_features expects M5Policy, got {type(policy).__name__}")

        ctx_cv = state.cached_ctx_cv.float()  # (B, C, d_ch)
        ctx_mv = state.cached_ctx_mv.float()  # (B, M, d_ch)
        b, c, d_ch_state = ctx_cv.shape
        m = int(ctx_mv.shape[1])
        if int(d_ch_state) != self.d_ch:
            raise ValueError(
                f"M5State channel width d_ch={d_ch_state} does not match SymlogTwoHotValueHead.d_ch={self.d_ch}"
            )

        # 1. Temporal channel state across both `gru_ms` and `gated_linear` modes
        if pol.cfg.temporal_mode == "gated_linear":
            if state.glr_h is None:
                raise ValueError("M5State.glr_h is None for policy with temporal_mode='gated_linear'")
            # glr_h: (B, C + M, n_layers, d_ch) -> aggregate across all recurrent layers
            h_all = state.glr_h.float().mean(dim=2)
        else:
            if int(state.gru_h.shape[1]) != (c + m):
                raise ValueError(
                    f"M5State.gru_h shape {tuple(state.gru_h.shape)} incompatible with C+M={c + m}"
                )
            h_all = state.gru_h.float()

        cv_h = h_all[:, :c, :] + 0.25 * ctx_cv
        mv_h = h_all[:, c : c + m, :] + 0.25 * ctx_mv

        # 2. Optional public masks from ObsV2Step
        cv_mask: Optional[torch.Tensor] = None
        mv_mask: Optional[torch.Tensor] = None
        if obs_v2 is not None:
            cv_mask = _last_step_2d(obs_v2.cv_mask).to(device=cv_h.device)
            mv_mask = _last_step_2d(obs_v2.mv_mask).to(device=mv_h.device)

        cv_pool = _masked_pool_mean_max_std(cv_h, cv_mask)  # (B, 3 * d_ch)
        mv_pool = _masked_pool_mean_max_std(mv_h, mv_mask)  # (B, 3 * d_ch)

        # 3. Scale- & mode-invariant excitation-gated pair-belief confidence summary (works for both
        #    fixed_stats K=15 and learned_gated K=16 via M5State.normalized_pair_excit_corr())
        pair_corr_abs = state.normalized_pair_excit_corr().float().abs()  # (B, C, M, 2, K)
        pair_cell_mean = pair_corr_abs.mean(dim=(-2, -1)).reshape(b, c * m)
        pair_cell_max = pair_corr_abs.amax(dim=(-2, -1)).reshape(b, c * m)
        if cv_mask is not None and mv_mask is not None:
            pm_flat = ((cv_mask > 0.5)[:, :, None] & (mv_mask > 0.5)[:, None, :]).reshape(b, c * m)
        else:
            pm_flat = None
        pair_mean, _ = _masked_scalar_mean_max(pair_cell_mean, pm_flat)
        _, pair_max = _masked_scalar_mean_max(pair_cell_max, pm_flat)
        pair_summary = torch.cat((pair_mean, pair_max), dim=-1)  # (B, 2)

        # 4. Optional public ObsV2 urgency summary (zero-filled cleanly when obs_v2 is None)
        if obs_v2 is not None:
            dev = cv_h.device
            err_mean, err_max = _masked_scalar_mean_max(_last_step_2d(obs_v2.err_eff).to(device=dev).abs(), cv_mask)
            vlo_mean, vlo_max = _masked_scalar_mean_max(_last_step_2d(obs_v2.viol_lo).to(device=dev).clamp_min(0.0), cv_mask)
            vhi_mean, vhi_max = _masked_scalar_mean_max(_last_step_2d(obs_v2.viol_hi).to(device=dev).clamp_min(0.0), cv_mask)
            dy_mean, dy_max = _masked_scalar_mean_max(_last_step_2d(obs_v2.dy_innov).to(device=dev).abs(), cv_mask)
            du_mean, du_max = _masked_scalar_mean_max(_last_step_2d(obs_v2.du_innov).to(device=dev).abs(), mv_mask)
            obs_summary = torch.cat(
                (err_mean, err_max, vlo_mean, vlo_max, vhi_mean, vhi_max, dy_mean, dy_max, du_mean, du_max),
                dim=-1,
            )  # (B, 10)
        else:
            obs_summary = cv_h.new_zeros((b, self._OBS_SUMMARY_DIM))

        return torch.cat((cv_pool, mv_pool, pair_summary, obs_summary), dim=-1)

    @torch.no_grad()
    def extract_features_sequence(
        self,
        h_all_seq: torch.Tensor,
        ctx_cv_seq: torch.Tensor,
        ctx_mv_seq: torch.Tensor,
        pair_corr_abs_seq: torch.Tensor,
        obs_v2_seq: Optional[ObsV2Step] = None,
    ) -> torch.Tensor:
        """Vectorized sequence extraction `(B, T, feat_dim)` matching `extract_features` to `< 1e-6` with ZERO step loops."""
        b, t_len, c, d_ch_state = ctx_cv_seq.shape
        m = int(ctx_mv_seq.shape[2])
        if int(d_ch_state) != self.d_ch:
            raise ValueError(
                f"ctx_cv_seq channel width d_ch={d_ch_state} does not match SymlogTwoHotValueHead.d_ch={self.d_ch}"
            )
        bt = b * t_len
        dev = ctx_cv_seq.device
        h_all_bt = h_all_seq.float().reshape(bt, c + m, self.d_ch)
        cv_h = h_all_bt[:, :c, :] + 0.25 * ctx_cv_seq.float().reshape(bt, c, self.d_ch)
        mv_h = h_all_bt[:, c : c + m, :] + 0.25 * ctx_mv_seq.float().reshape(bt, m, self.d_ch)

        cv_mask: Optional[torch.Tensor] = None
        mv_mask: Optional[torch.Tensor] = None
        if obs_v2_seq is not None:
            cv_mask = obs_v2_seq.cv_mask.to(device=dev).reshape(bt, c)
            mv_mask = obs_v2_seq.mv_mask.to(device=dev).reshape(bt, m)

        cv_pool = _masked_pool_mean_max_std(cv_h, cv_mask)  # (B*T, 3 * d_ch)
        mv_pool = _masked_pool_mean_max_std(mv_h, mv_mask)  # (B*T, 3 * d_ch)

        p_abs = pair_corr_abs_seq.float().reshape(bt, c, m, -1)
        pair_cell_mean = p_abs.mean(dim=-1).reshape(bt, c * m)
        pair_cell_max = p_abs.amax(dim=-1).reshape(bt, c * m)
        if cv_mask is not None and mv_mask is not None:
            pm_flat = ((cv_mask > 0.5)[:, :, None] & (mv_mask > 0.5)[:, None, :]).reshape(bt, c * m)
        else:
            pm_flat = None
        pair_mean, _ = _masked_scalar_mean_max(pair_cell_mean, pm_flat)
        _, pair_max = _masked_scalar_mean_max(pair_cell_max, pm_flat)
        pair_summary = torch.cat((pair_mean, pair_max), dim=-1)

        if obs_v2_seq is not None:
            err_mean, err_max = _masked_scalar_mean_max(obs_v2_seq.err_eff.to(device=dev).reshape(bt, c).abs(), cv_mask)
            vlo_mean, vlo_max = _masked_scalar_mean_max(obs_v2_seq.viol_lo.to(device=dev).reshape(bt, c).clamp_min(0.0), cv_mask)
            vhi_mean, vhi_max = _masked_scalar_mean_max(obs_v2_seq.viol_hi.to(device=dev).reshape(bt, c).clamp_min(0.0), cv_mask)
            dy_mean, dy_max = _masked_scalar_mean_max(obs_v2_seq.dy_innov.to(device=dev).reshape(bt, c).abs(), cv_mask)
            du_mean, du_max = _masked_scalar_mean_max(obs_v2_seq.du_innov.to(device=dev).reshape(bt, m).abs(), mv_mask)
            obs_summary = torch.cat(
                (err_mean, err_max, vlo_mean, vlo_max, vhi_mean, vhi_max, dy_mean, dy_max, du_mean, du_max),
                dim=-1,
            )
        else:
            obs_summary = cv_h.new_zeros((bt, self._OBS_SUMMARY_DIM))

        return torch.cat((cv_pool, mv_pool, pair_summary, obs_summary), dim=-1).view(b, t_len, self.feat_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map public pooled features `(..., feat_dim)` -> TwoHot bin logits `(..., num_bins)` in FP32."""
        ac_type = _autocast_device_type(features.device)
        with torch.autocast(ac_type, enabled=False):
            h = self.trunk(self.in_norm(features.float()))
            return self.logits_head(h)

    def forward_from_state(
        self,
        policy: M5Policy,
        state: M5State,
        obs_v2: Optional[ObsV2Step] = None,
    ) -> torch.Tensor:
        """Compute TwoHot bin logits `(B, num_bins)` directly from public `(policy, state, obs_v2)`."""
        feats = self.extract_features(policy, state, obs_v2=obs_v2)
        return self.forward(feats)

    def predict_value(self, logits: torch.Tensor) -> torch.Tensor:
        """Decode TwoHot bin logits `(..., num_bins)` to scalar physical value `symexp(E[bins])` in FP32."""
        ac_type = _autocast_device_type(logits.device)
        with torch.autocast(ac_type, enabled=False):
            probs = F.softmax(logits.float(), dim=-1)
            bins = self.bins.to(device=probs.device, dtype=torch.float32)
            expected_symlog = (probs * bins).sum(dim=-1)
            return symexp(expected_symlog)

    def loss(
        self,
        logits: torch.Tensor,
        target_raw: torch.Tensor,
        *,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute exact DreamerV3 Symlog TwoHot cross-entropy loss in FP32.

        `L = -sum_k twohot(symlog(target_raw))_k * log_softmax(logits)_k`
        """
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean', 'sum', or 'none'")

        ac_type = _autocast_device_type(logits.device)
        with torch.autocast(ac_type, enabled=False):
            log_probs = F.log_softmax(logits.float(), dim=-1)
            bins = self.bins.to(device=log_probs.device, dtype=torch.float32)
            target_twohot = twohot_encode(symlog(target_raw.float()), bins).detach()
            per_elem = -(target_twohot * log_probs).sum(dim=-1)
            if reduction == "none":
                return per_elem
            if reduction == "sum":
                return per_elem.sum()
            return per_elem.mean()


class M5SearchTrainWrapper(nn.Module):
    """Training container for Sampled-MuZero Real-Hflash Search + Iterative Self-Distillation.

    Holds:
      - `policy`: Online trainable `M5Policy` initialized via `apply_safe_near_zero_action_init`.
      - `value_head`: Public-state `SymlogTwoHotValueHead` (100% stripped at deploy export).
      - `ema_policy`: Frozen EMA shadow copy of `policy` (`eval()`, `requires_grad=False`).
    """

    def __init__(
        self,
        cfg: M5Config,
        *,
        num_bins: int = 129,
        safe_init_gain: float = DEFAULT_SAFE_ACTION_INIT_GAIN,
        init_log_std: float = DEFAULT_INIT_LOG_STD,
    ) -> None:
        super().__init__()
        self.cfg: M5Config = cfg
        self.policy: M5Policy = M5Policy(cfg)
        self.init_stats: dict[str, float] = apply_safe_near_zero_action_init(
            self.policy,
            gain=safe_init_gain,
            init_log_std=init_log_std,
        )
        self.value_head: SymlogTwoHotValueHead = SymlogTwoHotValueHead(
            cfg.d_ch,
            num_bins=num_bins,
        )
        self.ema_policy: M5Policy = copy.deepcopy(self.policy).eval()
        for p in self.ema_policy.parameters():
            p.requires_grad_(False)

        # Bind policy-cache EMA tags matching `aio.m4.core_v5.policy_cache_fingerprint`
        self.policy._cache_ema_tag = "online"  # type: ignore[attr-defined]
        self.ema_policy._cache_ema_tag = "ema"  # type: ignore[attr-defined]

    @torch.no_grad()
    def update_ema(self, tau: float = 0.02) -> None:
        """Polyak-update `ema_policy` toward `policy`: `theta_ema <- (1 - tau) * theta_ema + tau * theta`."""
        t = float(tau)
        if (not math.isfinite(t)) or t < 0.0 or t > 1.0:
            raise ValueError(f"tau must be finite in [0, 1], got {tau!r}")
        ema_params = [p.data for p in self.ema_policy.parameters()]
        cur_params = [p.data for p in self.policy.parameters()]
        if ema_params and all(
            pe.device == pc.device and pe.dtype == pc.dtype for pe, pc in zip(ema_params, cur_params)
        ):
            try:
                torch._foreach_lerp_(ema_params, cur_params, t)
            except (RuntimeError, TypeError):
                for pe, pc in zip(ema_params, cur_params):
                    pe.lerp_(pc, t)
        else:
            for pe, pc in zip(ema_params, cur_params):
                pe.lerp_(pc.to(device=pe.device, dtype=pe.dtype), t)
        for b_ema, b_cur in zip(self.ema_policy.buffers(), self.policy.buffers()):
            b_ema.data.copy_(b_cur.data.to(device=b_ema.device, dtype=b_ema.dtype))
        self.ema_policy.eval()

    def bootstrap_weight(
        self,
        recent_val_ce: Optional[float],
        max_weight: float = 1.0,
        ce_high: float = 3.5,
        ce_low: float = 1.5,
    ) -> float:
        """Smoothly ramp value-bootstrap weight `0.0 -> max_weight` as value CE drops `ce_high -> ce_low`.

        Returns `0.0` whenever `recent_val_ce` is `None`, non-finite, or `>= ce_high` so an
        untrained / uncalibrated TwoHot value head NEVER misleads early search rollouts.
        Uses C^1 cubic smoothstep `3t^2 - 2t^3` on `t = (ce_high - ce) / (ce_high - ce_low)`.
        """
        mw = float(max_weight)
        if (not math.isfinite(mw)) or mw <= 0.0:
            return 0.0
        if recent_val_ce is None:
            return 0.0
        ce = float(recent_val_ce)
        if not math.isfinite(ce):
            return 0.0
        hi = float(ce_high)
        lo = float(ce_low)
        if hi <= lo:
            return mw if ce <= lo else 0.0
        if ce >= hi:
            return 0.0
        if ce <= lo:
            return mw
        t = (hi - ce) / (hi - lo)
        smooth = t * t * (3.0 - 2.0 * t)
        return mw * smooth

    def export_deploy_actor(
        self,
        path: Union[str, Path],
        *,
        use_ema: bool = True,
        meta: Optional[dict[str, Any]] = None,
    ) -> Path:
        """Export strictly deployable `ema_policy` (or `policy`) with 100% of critic/EMA stripped."""
        src = self.ema_policy if use_ema else self.policy
        return export_deploy_actor_checkpoint(src, path, meta=meta)


__all__ = [
    "symlog",
    "symexp",
    "twohot_encode",
    "SymlogTwoHotValueHead",
    "M5SearchTrainWrapper",
]
