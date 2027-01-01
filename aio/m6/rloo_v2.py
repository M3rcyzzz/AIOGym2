"""Pure Black-Box `CRN-RLOO v2` Core Primitives for AIO M.6 (Zero Critic, 100% Pure-PyTorch).

Implements the five mathematically airtight Phase 2 RL primitives from the M.6.3 breakthrough
blueprint, designed to be minimal, fully vectorized on GPU, and free of critic or teacher debt:

  1. `compute_alive_only_crn_rloo_advantages`:
     Alive-only separated operational + bounded survival LOO advantages with a physical
     quiet-plant return-scale floor (`op_std_floor=0.5`). Eliminates the `H5` `198x` dead-sibling
     collapse, post-trip suicide bonus, and quiet-plant micro-noise amplification while preserving
     exact zero-mean `E[adv | alive_pre] == 0` at every `(u, t)` with `n_alive >= 2`.
  2. `sample_ar1_exploration_step`, `ar1_sequence_gaussian_log_prob`, & `ar1_conditional_gaussian_log_prob`:
     Exact conditional AR(1) temporally-correlated exploration (`rho=0.88`, stationary marginal
     variance `Var(e_t) == sigma^2`) with exact tanh-squashed Jacobian log-prob matching `M.6`
     `box_v2` action space `y in (-1, 1)`, bit-exact zero-bias PPO ratio parity (`ratio == 1`),
     and live differentiable `e_prev = u_raw_{t-1} - mu_{t-1}` sequence log-likelihood eliminating
     the `1 / (1 - rho)` = `8.33x` detached-`e_prev` gradient bias.
  3. `sample_subset_mv_explore_mask`:
     Vectorized uniform subset-MV exploration mask (`<= min(M_active, max_explore_mvs)` active
     MVs shared across CRN siblings), eliminating `1/M` SNR dilution on `24x10` / `48x20` / `N=48`.
  4. `compute_delta_box_anchor_loss` (& `compute_delta_box_anchor_loss_with_breakdown`):
     `sigma`-decoupled SmoothL1 trust-region anchor in physical `box_v2` stroke space
     (`anchor_space="delta_box"`) or canonical bounded `y = tanh(mu)` space
     (`anchor_space="y_tanh"`, unit slope at `y = 0`, eliminating the `625x` near-zero cubic
     gradient deadzone), eliminating the `1/(2*sigma^2)` Gaussian KL stiffness trap.
  5. `compute_tail_augmented_returns` & `compute_tail_augmented_rloo_advantages`:
     Two-segment horizon builder combining BPTT active segment (`T_bptt=192`) with no-grad tail
     rollout (`T_tail=192`, `gamma=0.996`) with bit-for-bit full-horizon return parity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Optional, Union

import torch
import torch.nn.functional as F

from aio.m6.model import BOX_V2_CUBIC, BOX_V2_LINEAR, LOG_STD_INIT_BIAS

_LOG_2PI: float = math.log(2.0 * math.pi)
_LOG_2: float = math.log(2.0)


@dataclass(frozen=True)
class CRNRLOOV2Config:
    """Validated default hyperparameters for pure black-box `CRN-RLOO v2`."""

    gamma: float = 0.996
    rho: float = 0.88
    std_min: float = 0.08
    std_max: float = 0.16
    dual_mv_sigma_floor: float = 0.0
    max_explore_mvs: int = 4
    survival_weight: float = 1.5
    survival_clip: float = 4.0
    op_clip: float = 4.0
    op_std_floor: float = 0.5
    quiet_op_std_floor: Optional[float] = None
    surv_std_floor: float = 0.0
    adv_clip: Optional[float] = 4.0
    anchor_beta: float = 0.02
    anchor_space: Literal["delta_box", "y_tanh"] = "delta_box"
    t_bptt: int = 192
    t_tail: int = 192
    group_size: int = 8

    def __post_init__(self) -> None:
        if not (math.isfinite(self.gamma) and 0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if not (math.isfinite(self.rho) and 0.0 <= self.rho < 1.0):
            raise ValueError(f"rho must be in [0, 1), got {self.rho}")
        if not (math.isfinite(self.std_min) and math.isfinite(self.std_max) and 0.0 < self.std_min <= self.std_max):
            raise ValueError(f"Expected 0 < std_min <= std_max, got ({self.std_min}, {self.std_max})")
        if not (math.isfinite(self.dual_mv_sigma_floor) and 0.0 <= float(self.dual_mv_sigma_floor) <= 0.5):
            raise ValueError(
                f"dual_mv_sigma_floor must be finite and in [0.0, 0.5], got {self.dual_mv_sigma_floor}"
            )
        if int(self.max_explore_mvs) < 1:
            raise ValueError(f"max_explore_mvs must be >= 1, got {self.max_explore_mvs}")
        if not (math.isfinite(self.survival_weight) and self.survival_weight >= 0.0):
            raise ValueError(f"survival_weight must be >= 0, got {self.survival_weight}")
        if not (math.isfinite(self.survival_clip) and self.survival_clip > 0.0):
            raise ValueError(f"survival_clip must be > 0, got {self.survival_clip}")
        if not (math.isfinite(self.op_clip) and self.op_clip > 0.0):
            raise ValueError(f"op_clip must be > 0, got {self.op_clip}")
        if not (math.isfinite(self.op_std_floor) and self.op_std_floor >= 0.0):
            raise ValueError(f"op_std_floor must be >= 0, got {self.op_std_floor}")
        if self.quiet_op_std_floor is not None and not (
            math.isfinite(self.quiet_op_std_floor) and self.quiet_op_std_floor >= 0.0
        ):
            raise ValueError(f"quiet_op_std_floor must be >= 0 or None, got {self.quiet_op_std_floor}")
        if not (math.isfinite(self.surv_std_floor) and self.surv_std_floor >= 0.0):
            raise ValueError(f"surv_std_floor must be >= 0, got {self.surv_std_floor}")
        if self.adv_clip is not None and not (math.isfinite(self.adv_clip) and self.adv_clip > 0.0):
            raise ValueError(f"adv_clip must be > 0 or None, got {self.adv_clip}")
        if not (math.isfinite(self.anchor_beta) and self.anchor_beta > 0.0):
            raise ValueError(f"anchor_beta must be > 0, got {self.anchor_beta}")
        if self.anchor_space not in ("delta_box", "y_tanh"):
            raise ValueError(f"anchor_space must be 'delta_box' or 'y_tanh', got {self.anchor_space!r}")
        if int(self.t_bptt) < 1 or int(self.t_tail) < 0:
            raise ValueError(f"Expected t_bptt >= 1 and t_tail >= 0, got ({self.t_bptt}, {self.t_tail})")
        if int(self.group_size) < 2:
            raise ValueError(f"group_size must be >= 2 for LOO baseline, got {self.group_size}")


@dataclass(frozen=True)
class AliveOnlyRLOOOutput:
    """Outputs and diagnostics of `compute_alive_only_crn_rloo_advantages`."""

    adv: torch.Tensor       # (U, G, T) float32 combined alive-only LOO advantage
    adv_op: torch.Tensor    # (U, G, T) float32 operational LOO advantage (over horizon survivors)
    adv_surv: torch.Tensor  # (U, G, T) float32 survival LOO advantage (unscaled by survival_weight)
    r_op: torch.Tensor      # (U, G, T) float32 discounted operational return over clean alive ticks
    r_surv: torch.Tensor    # (U, G, T) float32 bounded survival return in [0, 1]
    n_alive: torch.Tensor   # (U, T) int64 count of alive siblings per (unit, tick)
    telemetry: dict[str, float]


@dataclass(frozen=True)
class DeferCounterfactualOutput:
    """Outputs and diagnostics of `compute_defer_counterfactual_weights`."""

    weights: torch.Tensor      # (U,) float32 restraint selection weight in [0, 1]
    r_move: torch.Tensor       # (U,) float32 discounted operational return of det_move
    r_defer: torch.Tensor      # (U,) float32 discounted operational return of det_defer
    surv_move: torch.Tensor    # (U,) bool full-horizon survival of det_move
    surv_defer: torch.Tensor   # (U,) bool full-horizon survival of det_defer
    defer_wins: torch.Tensor   # (U,) bool units where defer strictly beat move
    move_wins: torch.Tensor    # (U,) bool units where move strictly beat defer
    trip_saves: torch.Tensor   # (U,) bool units where defer survived while move tripped
    telemetry: dict[str, float]


@dataclass(frozen=True)
class AR1StepSample:
    """Outputs of one conditional AR(1) temporally-correlated exploration step."""

    u_raw: torch.Tensor       # (..., M) float32 sampled pre-tanh action
    y: torch.Tensor           # (..., M) float32 tanh(u_raw) in (-1, 1)
    e_next: torch.Tensor      # (..., M) float32 updated innovation state e_t
    e_prev: torch.Tensor      # (..., M) float32 innovation state e_{t-1} actually conditioned on
    log_prob: torch.Tensor    # (..., M) float32 exact per-MV squashed-Gaussian conditional log-prob
    mu_cond: torch.Tensor     # (..., M) float32 conditional Gaussian mean
    sigma_cond: torch.Tensor  # (..., M) float32 conditional Gaussian std


def resolve_rloo_v2_std(
    log_std: torch.Tensor,
    *,
    std_min: float = 0.08,
    std_max: float = 0.16,
) -> torch.Tensor:
    """Map policy `log_std` smoothly into `[std_min, std_max]` (clears `box_v2` small-move deadzone)."""
    s_lo, s_hi = float(std_min), float(std_max)
    if not (math.isfinite(s_lo) and math.isfinite(s_hi) and 0.0 < s_lo <= s_hi):
        raise ValueError(f"Expected 0 < std_min <= std_max, got ({std_min}, {std_max})")
    return s_lo + (s_hi - s_lo) * torch.sigmoid(log_std.float() - float(LOG_STD_INIT_BIAS))


def apply_dual_mv_sigma_floor(
    sigma_base: torch.Tensor,
    *,
    dual_mv: torch.Tensor,
    mv_mask: torch.Tensor,
    quiet_mask: Optional[torch.Tensor] = None,
    dual_mv_sigma_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply an opt-in exploration-std floor strictly on active, non-quiet, sign-unknown (`dual_mv`) MVs.

    Uses only public-obs `dual_mv` (`gain_sign == 0` on active MVs), `mv_mask > 0.5`, and
    `~quiet_mask`. When `dual_mv_sigma_floor == 0.0`, returns `sigma_base` untouched with zero
    overhead for bit-exact legacy parity.

    Returns:
        `(sigma_eff, dual_boost_mask)` where `dual_boost_mask` matches `sigma_base.shape` (`bool`).
    """
    floor = float(dual_mv_sigma_floor)
    if not (math.isfinite(floor) and floor >= 0.0):
        raise ValueError(f"dual_mv_sigma_floor must be finite and >= 0, got {dual_mv_sigma_floor}")
    shape = tuple(sigma_base.shape)
    dev = sigma_base.device
    if floor == 0.0:
        return sigma_base, torch.zeros(shape, device=dev, dtype=torch.bool)

    dual_b = _align_mv_feature_mask(dual_mv, shape, dev, name="dual_mv")
    mm_b = _align_mv_feature_mask(mv_mask, shape, dev, name="mv_mask")
    boost_mask = dual_b & mm_b
    if quiet_mask is not None:
        qm_b = _align_prefix_bool_mask(quiet_mask, shape, dev, name="quiet_mask")
        boost_mask = boost_mask & (~qm_b)
    sigma_eff = torch.where(boost_mask, torch.clamp(sigma_base, min=floor), sigma_base)
    return sigma_eff, boost_mask


# ==============================================================================
# Internal Broadcasting & Numerically-Exact Core Helpers
# ==============================================================================
def _align_mv_feature_float(
    x: Union[torch.Tensor, float, int],
    target_shape: tuple[int, ...],
    device: torch.device,
    *,
    name: str = "sigma",
) -> torch.Tensor:
    """Broadcast a scalar or per-MV float tensor `(..., M)` / `(..., T, M)` cleanly to `target_shape`."""
    if not isinstance(x, torch.Tensor):
        return torch.broadcast_to(torch.tensor(float(x), device=device, dtype=torch.float32), target_shape)
    t = x.to(device=device, dtype=torch.float32)
    if t.ndim == 0 or t.ndim == len(target_shape):
        try:
            return torch.broadcast_to(t, target_shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} shape {tuple(t.shape)} is not broadcastable to {target_shape}") from exc
    if t.ndim >= 1 and len(target_shape) >= 2 and int(t.shape[-1]) in (1, int(target_shape[-1])):
        lead = t.shape[:-1]
        n_miss = len(target_shape) - t.ndim
        if len(lead) <= len(target_shape) - 1 and all(
            int(a) in (1, int(b)) for a, b in zip(lead, target_shape[: len(lead)])
        ):
            view_shape = tuple(lead) + (1,) * n_miss + (int(t.shape[-1]),)
            return torch.broadcast_to(t.reshape(view_shape), target_shape)
    try:
        return torch.broadcast_to(t, target_shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} shape {tuple(t.shape)} cannot be aligned to target shape {target_shape}") from exc


def _align_prefix_bool_mask(
    mask: Union[torch.Tensor, bool],
    target_shape: tuple[int, ...],
    device: torch.device,
    *,
    name: str = "mask",
) -> torch.Tensor:
    """Broadcast a bool/numeric mask whose shape matches `target_shape` or its leading prefix."""
    if isinstance(mask, bool):
        return torch.full(target_shape, mask, device=device, dtype=torch.bool)
    m = mask.to(device=device)
    mb = m if m.dtype == torch.bool else (m > 0.5)
    if mb.ndim == 0 or mb.ndim == len(target_shape):
        try:
            return torch.broadcast_to(mb, target_shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} shape {tuple(mb.shape)} is not broadcastable to {target_shape}") from exc
    if mb.ndim < len(target_shape) and tuple(mb.shape) == target_shape[: mb.ndim]:
        expanded_shape = tuple(mb.shape) + (1,) * (len(target_shape) - mb.ndim)
        return torch.broadcast_to(mb.reshape(expanded_shape), target_shape)
    raise ValueError(f"{name} shape {tuple(mb.shape)} does not match target shape {target_shape} or its prefix")


def _align_mv_feature_mask(
    mask: torch.Tensor,
    target_shape: tuple[int, ...],
    device: torch.device,
    *,
    name: str = "mv_mask",
) -> torch.Tensor:
    """Broadcast a per-MV mask of shape `(..., M)` (optionally missing the time axis `-2`) to `target_shape`."""
    m = mask.to(device=device)
    mb = m if m.dtype == torch.bool else (m > 0.5)
    if mb.ndim == len(target_shape):
        try:
            return torch.broadcast_to(mb, target_shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} shape {tuple(mb.shape)} is not broadcastable to {target_shape}") from exc
    # Support time-invariant per-MV masks such as (B, M) -> (B, T, M), (U, G, M) -> (U, G, T, M),
    # or (U, M) -> (U, G, T, M) when trailing MV dim matches.
    if mb.ndim >= 1 and len(target_shape) >= 2 and int(mb.shape[-1]) == int(target_shape[-1]):
        lead = mb.shape[:-1]
        n_miss = len(target_shape) - mb.ndim
        if len(lead) <= len(target_shape) - 1 and tuple(lead) == target_shape[: len(lead)]:
            view_shape = tuple(lead) + (1,) * n_miss + (int(mb.shape[-1]),)
            return torch.broadcast_to(mb.reshape(view_shape), target_shape)
    raise ValueError(f"{name} shape {tuple(mb.shape)} cannot be aligned to target shape {target_shape}")


def _proportional_zero_mean_clip(
    x: torch.Tensor,
    clip_val: Optional[float],
    *,
    dim: int = 1,
) -> torch.Tensor:
    """Bound `|x| <= clip_val` by uniform per-group rescaling so `sum(x, dim) == 0` is preserved identically."""
    if clip_val is None:
        return x
    c = float(clip_val)
    max_abs = x.abs().amax(dim=dim, keepdim=True)
    scale = torch.where(max_abs > c, c / max_abs.clamp_min(1e-12), torch.ones_like(max_abs))
    return x * scale


def _align_unit_time_param(
    param: Union[torch.Tensor, float, int, bool],
    u_dim: int,
    t_dim: int,
    device: torch.device,
    *,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    """Align a sibling-invariant per-unit / per-(unit, tick) tensor to broadcast onto `(U, 1, T)`."""
    t = (
        param.to(device=device, dtype=dtype)
        if isinstance(param, torch.Tensor)
        else torch.tensor(param, device=device, dtype=dtype)
    )
    if t.ndim == 0:
        return t.reshape(1, 1, 1)
    if t.ndim == 1:
        if int(t.shape[0]) in (1, u_dim):
            return t.reshape(int(t.shape[0]), 1, 1)
    elif t.ndim == 2:
        s0, s1 = int(t.shape[0]), int(t.shape[1])
        if s0 in (1, u_dim) and s1 == 1:
            return t.reshape(s0, 1, 1)
        if s0 in (1, u_dim) and s1 == t_dim:
            return t.reshape(s0, 1, t_dim)
    elif t.ndim == 3:
        s0, s1, s2 = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
        if s1 == 1 and s0 in (1, u_dim) and s2 in (1, t_dim):
            return t
    raise ValueError(
        f"{name} shape {tuple(t.shape)} must be sibling-invariant (broadcastable to ({u_dim}, 1, {t_dim}) "
        f"via (), (U,), (U, 1), (U, T), or (U, 1, T))"
    )


def _resolve_op_std_floor_tensor(
    op_std_floor: Union[float, torch.Tensor],
    quiet_op_std_floor: Optional[float],
    unit_quiet_mask: Optional[Union[torch.Tensor, bool]],
    u_dim: int,
    t_dim: int,
    device: torch.device,
) -> Union[float, torch.Tensor]:
    """Validate and resolve a sibling-invariant operational std floor (scalar or `(U, 1, 1|T)` tensor)."""
    if isinstance(op_std_floor, torch.Tensor):
        f_raw = op_std_floor.to(device=device, dtype=torch.float32)
        if f_raw.numel() > 0 and not bool((torch.isfinite(f_raw) & (f_raw >= 0.0)).all().item()):
            raise ValueError("op_std_floor tensor must be finite and >= 0 everywhere")
        base_floor: Union[float, torch.Tensor] = (
            _align_unit_time_param(f_raw, u_dim, t_dim, device, dtype=torch.float32, name="op_std_floor")
            if (u_dim > 0 and t_dim > 0)
            else f_raw
        )
    else:
        osf = float(op_std_floor)
        if not (math.isfinite(osf) and osf >= 0.0):
            raise ValueError(f"op_std_floor must be >= 0, got {op_std_floor}")
        base_floor = osf

    if quiet_op_std_floor is None:
        return base_floor

    qosf = float(quiet_op_std_floor)
    if not (math.isfinite(qosf) and qosf >= 0.0):
        raise ValueError(f"quiet_op_std_floor must be >= 0 or None, got {quiet_op_std_floor}")
    if unit_quiet_mask is None or u_dim == 0 or t_dim == 0:
        return base_floor

    uqm_b = _align_unit_time_param(unit_quiet_mask, u_dim, t_dim, device, dtype=torch.bool, name="unit_quiet_mask")
    base_t = (
        base_floor
        if isinstance(base_floor, torch.Tensor)
        else torch.tensor(base_floor, device=device, dtype=torch.float32)
    )
    q_t = torch.tensor(qosf, device=device, dtype=torch.float32)
    return torch.where(uqm_b, q_t, base_t)


def _masked_loo_standardize(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_val: Optional[float],
    eps: float = 1e-4,
    std_floor: Union[float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """Compute exact zero-mean LOO standardized advantages strictly over `mask == True` siblings along dim=1.

    Uses the algebraically identical centered form `(n / (n - 1)) * (x - mean_S)` for `x - loo_S`,
    which avoids catastrophic cancellation when `|mean_S| >> sd_S` and guarantees
    `sum_{g in S} adv[u, g, t] == 0` identically even after bounding via proportional scaling.
    When `std_floor > 0` (scalar or sibling-invariant `(U, 1, 1|T)` tensor), floors the per-group
    denominator `max(sd_v, std_floor) + eps` so near-zero variance quiet units are attenuated
    smoothly without breaking exact zero-mean symmetry.
    """
    m_f = mask.float()
    n = m_f.sum(dim=1, keepdim=True)                                   # (U, 1, T)
    has_pair = (n >= 2.0) & mask                                       # (U, G, T)
    mean_v = (values * m_f).sum(dim=1, keepdim=True) / n.clamp_min(1.0)
    centered = torch.where(mask, values - mean_v, torch.zeros_like(values))
    # Two-pass centering removes FP32 cancellation residual when |mean_v| >> sd_v.
    resid_mean = (centered * m_f).sum(dim=1, keepdim=True) / n.clamp_min(1.0)
    centered = torch.where(mask, centered - resid_mean, torch.zeros_like(values))
    var_v = (centered.square() * m_f).sum(dim=1, keepdim=True) / n.clamp_min(1.0)
    sd_v = var_v.clamp_min(0.0).sqrt()
    loo_diff = (n / (n - 1.0).clamp_min(1.0)) * centered               # exact x_g - loo_{-g}
    if isinstance(std_floor, torch.Tensor):
        denom = torch.maximum(sd_v, std_floor.to(device=sd_v.device, dtype=sd_v.dtype)) + float(eps)
    else:
        denom = sd_v.clamp_min(float(std_floor)) + float(eps)
    raw = torch.where(has_pair & (sd_v > 1e-6), loo_diff / denom, torch.zeros_like(values))
    return _proportional_zero_mean_clip(raw, clip_val, dim=1)


def _discounted_sum_reverse(
    values: torch.Tensor,
    gamma: float,
    *,
    bootstrap: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact reverse-Horner discounted sum along dim=-1: `R[..., t] = values[..., t] + gamma * R[..., t+1]`."""
    t_len = int(values.shape[-1])
    out = torch.empty(values.shape, device=values.device, dtype=torch.float32)
    if t_len == 0:
        return out
    g = float(gamma)
    run = (
        torch.zeros(values.shape[:-1], device=values.device, dtype=torch.float32)
        if bootstrap is None
        else bootstrap.to(device=values.device, dtype=torch.float32).clone()
    )
    v_f = values.float()
    for t in range(t_len - 1, -1, -1):
        run = v_f[..., t] + g * run
        out[..., t] = run
    return out


# ==============================================================================
# 1. Alive-Only Separated Operational + Bounded Survival CRN-RLOO Advantages
# ==============================================================================
def compute_alive_only_crn_rloo_advantages(
    op_cost: torch.Tensor,
    alive_pre: torch.Tensor,
    tripped: torch.Tensor,
    gamma: float = 0.996,
    survival_weight: float = 1.5,
    survival_clip: float = 4.0,
    *,
    op_clip: float = 4.0,
    op_std_floor: Union[float, torch.Tensor] = 0.5,
    quiet_op_std_floor: Optional[float] = None,
    unit_quiet_mask: Optional[Union[torch.Tensor, bool]] = None,
    surv_std_floor: float = 0.0,
    adv_clip: Optional[float] = 4.0,
    eps: float = 1e-4,
) -> AliveOnlyRLOOOutput:
    """Compute alive-only separated operational + bounded survival CRN-RLOO advantages.

    Args:
        op_cost: `(U, G, T)` per-tick operational costs (dead/tripped ticks may contain `L_FAIL`,
            arbitrarily large values, or non-finite values; they are strictly masked out).
        alive_pre: `(U, G, T)` bool mask indicating whether each fork was alive BEFORE step `t`.
        tripped: `(U, G, T)` bool indicator of trip/fail (event-only or cumulative; both accepted).
        gamma: Discount factor in `(0, 1]` (default `0.996`).
        survival_weight: Weight on bounded survival LOO advantage `adv_surv` (default `1.5`).
        survival_clip: Maximum absolute magnitude of `adv_surv` via zero-mean proportional scaling.
        op_clip: Maximum absolute magnitude of `adv_op` via zero-mean proportional scaling.
        op_std_floor: Physical return-scale floor applied ONLY to `adv_op` normalization
            (`denom = max(sd_v, op_std_floor) + eps`, default `0.5`). Accepts a non-negative scalar
            or sibling-invariant tensor broadcastable to `(U, 1, T)`. Prevents near-zero variance
            quiet-plant exploration noise from being amplified into full `+-1.5` advantages while
            leaving active units (`sd_v >> 0.5`) and `adv_surv` completely untouched.
        quiet_op_std_floor: Optional lower `op_std_floor` applied strictly on units where
            `unit_quiet_mask` is `True` (default `None` falls back to `op_std_floor`). Allows
            quiet units with real AR(1) chatter spread (`sd_v ~ 0.05..0.30`) to retain strong
            anti-chatter RL advantages without lowering active units' `op_std_floor`, while
            preserving exact zero-mean `E[adv | alive_pre] == 0` identically per `(u, t)`.
        unit_quiet_mask: Optional sibling-invariant bool mask (`(U,)`, `(U, 1)`, `(U, T)`, or
            `(U, 1, T)`) selecting units that receive `quiet_op_std_floor`.
        surv_std_floor: Optional return-scale floor applied to `adv_surv` LOO standardization
            (`denom = max(sd_surv, surv_std_floor) + eps`, default `0.0` for legacy parity).
            Damps near-zero survival spread when all siblings trip within a few ticks (eliminating
            all-tripped gradient spikes) while leaving genuine mixed-survival contrast
            (`sd_surv ~ 0.50`) completely untouched and preserving exact zero-mean
            `E[adv_surv | alive_pre] == 0` identically.
        adv_clip: Optional maximum absolute magnitude of combined `adv` via zero-mean scaling.
        eps: Small denominator stabilizer for LOO std normalization.

    Guarantees:
        - `E[adv | alive_pre] == 0` identically on every `(u, t)` with `n_alive >= 2`, and
          `adv == 0` whenever `n_alive <= 1` or `~alive_pre`.
        - Dead/tripped costs (`~alive_pre` or `tripped`) NEVER enter `r_op`, `r_surv`, or `adv`:
          changing dead-tick cost from `500` to `50000` shifts surviving advantages by `0.000000`.
        - Operational LOO compares only forks surviving the remaining horizon `[t, T-1]`, preventing
          early-trip "suicide bonuses" and keeping surviving forks' contrast completely unpolluted.
        - A fork tripping at `k_trip` receives a sharp negative survival penalty across all
          `t <= k_trip` where it was alive, while at `t > k_trip` its dead corpse is excluded.
    """
    if op_cost.ndim != 3:
        raise ValueError(f"Expected op_cost shape (U, G, T), got {tuple(op_cost.shape)}")
    if alive_pre.shape != op_cost.shape or tripped.shape != op_cost.shape:
        raise ValueError(
            f"Shape mismatch: op_cost={tuple(op_cost.shape)}, "
            f"alive_pre={tuple(alive_pre.shape)}, tripped={tuple(tripped.shape)}"
        )
    g_val, sw, sc, oc, ep = float(gamma), float(survival_weight), float(survival_clip), float(op_clip), float(eps)
    if not (math.isfinite(g_val) and 0.0 < g_val <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if not (math.isfinite(sw) and sw >= 0.0):
        raise ValueError(f"survival_weight must be >= 0, got {survival_weight}")
    if not (math.isfinite(sc) and sc > 0.0 and math.isfinite(oc) and oc > 0.0 and math.isfinite(ep) and ep > 0.0):
        raise ValueError(f"Invalid clip/eps params: survival_clip={survival_clip}, op_clip={op_clip}, eps={eps}")
    ssf = float(surv_std_floor)
    if not (math.isfinite(ssf) and ssf >= 0.0):
        raise ValueError(f"surv_std_floor must be finite and >= 0, got {surv_std_floor}")
    if adv_clip is not None and not (math.isfinite(float(adv_clip)) and float(adv_clip) > 0.0):
        raise ValueError(f"adv_clip must be > 0 or None, got {adv_clip}")

    u_dim, g_dim, t_dim = op_cost.shape
    dev = op_cost.device
    eff_op_std_floor = _resolve_op_std_floor_tensor(
        op_std_floor, quiet_op_std_floor, unit_quiet_mask, u_dim, t_dim, dev
    )
    if u_dim == 0 or g_dim == 0 or t_dim == 0:
        z = torch.zeros((u_dim, g_dim, t_dim), device=dev, dtype=torch.float32)
        n_al = torch.zeros((u_dim, t_dim), device=dev, dtype=torch.int64)
        return AliveOnlyRLOOOutput(
            adv=z, adv_op=z, adv_surv=z, r_op=z, r_surv=z, n_alive=n_al,
            telemetry={"alive_frac": 0.0, "trip_fork_frac": 0.0, "mixed_surv_unit_frac": 0.0, "max_abs_alive_mean": 0.0},
        )

    alive_b = alive_pre.to(device=dev, dtype=torch.bool)
    trip_b = tripped.to(device=dev, dtype=torch.bool)
    trip_cum = trip_b.cumsum(dim=-1) > 0
    prev_trip_cum = torch.cat((torch.zeros((u_dim, g_dim, 1), device=dev, dtype=torch.bool), trip_cum[..., :-1]), dim=-1)

    # Effective pre-tick alive set excludes any corpse whose trip already occurred on an earlier tick.
    alive_eff = alive_b & (~prev_trip_cum)
    # Clean operational ticks strictly exclude both dead ticks and the fatal trip tick itself.
    op_valid = alive_eff & (~trip_cum)

    # 1. Operational discounted return strictly over clean alive ticks (0.0 on dead/tripped ticks).
    zero_f = torch.zeros((u_dim, g_dim, t_dim), device=dev, dtype=torch.float32)
    neg_op_clean = torch.where(
        op_valid,
        -op_cost.to(device=dev, dtype=torch.float32).nan_to_num(0.0, posinf=0.0, neginf=0.0),
        zero_f,
    )
    r_op = _discounted_sum_reverse(neg_op_clean, g_val)
    r_op = torch.where(alive_eff, r_op, zero_f)

    # 2. Bounded survival return in [0, 1]: blends remaining discounted alive fraction with
    #    horizon-completion indicator so surviving all the way (1.0) strictly dominates even
    #    late trips (<0.5), while earlier trips still rank strictly below later trips.
    not_op_valid = ~op_valid
    has_future_trip = not_op_valid.flip(-1).cumsum(dim=-1).flip(-1) > 0
    survives_rem = alive_eff & (~has_future_trip)

    rem_surv = _discounted_sum_reverse(op_valid.float(), g_val)
    ones_t = torch.ones((1, 1, t_dim), device=dev, dtype=torch.float32)
    rem_max = _discounted_sum_reverse(ones_t, g_val).clamp_min(1.0)
    rem_frac = (rem_surv / rem_max).clamp(0.0, 1.0)
    r_surv = torch.where(alive_eff, 0.5 * rem_frac + 0.5 * survives_rem.float(), zero_f)

    # 3. Separated alive-only LOO advantages:
    #    - `adv_op`: LOO strictly over siblings surviving the full remaining horizon [t, T-1]
    #      (eliminates early-trip suicide bonus & dead-horizon truncation contamination;
    #      since `survives_rem <= alive_eff`, `sum_{alive_eff} adv_op == 0` identically!).
    #    - `adv_surv`: LOO strictly over all `alive_eff` siblings at tick `t` (gives tripping
    #      forks a sharp negative penalty at all `t <= k_trip` and zero effect at `t > k_trip`).
    adv_op = _masked_loo_standardize(r_op, survives_rem, clip_val=oc, eps=ep, std_floor=eff_op_std_floor)
    adv_surv = _masked_loo_standardize(r_surv, alive_eff, clip_val=sc, eps=ep, std_floor=ssf)

    adv_comb = adv_op + sw * adv_surv
    adv = _proportional_zero_mean_clip(adv_comb, adv_clip, dim=1)
    adv = torch.where(alive_eff, adv, zero_f)

    n_alive = alive_eff.sum(dim=1)  # (U, T) int64
    with torch.no_grad():
        al_f = alive_eff.float()
        has_pair_ut = n_alive >= 2
        if bool(has_pair_ut.any().item()):
            alive_mean_ut = (adv * al_f).sum(dim=1) / n_alive.clamp_min(1).float()
            max_abs_alive_mean = float(alive_mean_ut[has_pair_ut].abs().max().item())
        else:
            max_abs_alive_mean = 0.0
        fork_survived = survives_rem[:, :, 0]
        n_surv_u = fork_survived.sum(dim=1)
        mixed_u = (n_surv_u > 0) & (n_surv_u < g_dim)
        telemetry = {
            "alive_frac": float(al_f.mean().item()),
            "trip_fork_frac": float((~fork_survived).float().mean().item()),
            "mixed_surv_unit_frac": float(mixed_u.float().mean().item()),
            "op_adv_std": float(adv_op[alive_eff].std(unbiased=False).item()) if bool(alive_eff.any().item()) else 0.0,
            "surv_adv_std": float(adv_surv[alive_eff].std(unbiased=False).item()) if bool(alive_eff.any().item()) else 0.0,
            "max_abs_alive_mean": max_abs_alive_mean,
        }
    return AliveOnlyRLOOOutput(
        adv=adv, adv_op=adv_op, adv_surv=adv_surv, r_op=r_op, r_surv=r_surv, n_alive=n_alive, telemetry=telemetry
    )


# ==============================================================================
# 2. Exact Conditional AR(1) Temporally-Correlated Exploration & Log-Prob
# ==============================================================================
def _ar1_conditional_params(
    mu: torch.Tensor,
    sigma: Union[torch.Tensor, float],
    e_prev: Optional[torch.Tensor],
    *,
    rho: float,
    is_reset: Optional[Union[torch.Tensor, bool]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(mu_cond, sigma_cond, e_prev_used, reset_mask)` for exact AR(1) transition."""
    r = float(rho)
    if not (math.isfinite(r) and 0.0 <= r < 1.0):
        raise ValueError(f"rho must be in [0, 1), got {rho}")
    dev = mu.device
    mu_f = mu.to(dtype=torch.float32)
    shape = tuple(mu_f.shape)
    sig_f = _align_mv_feature_float(sigma, shape, dev, name="sigma").clamp_min(1e-6)

    if e_prev is None:
        rst = torch.ones(shape, device=dev, dtype=torch.bool)
        e_prev_used = torch.zeros(shape, device=dev, dtype=torch.float32)
    else:
        ep_f = torch.broadcast_to(e_prev.to(device=dev, dtype=torch.float32), shape)
        if is_reset is None:
            rst = torch.zeros(shape, device=dev, dtype=torch.bool)
            e_prev_used = ep_f
        else:
            rst = _align_prefix_bool_mask(is_reset, shape, dev, name="is_reset")
            e_prev_used = torch.where(rst, torch.zeros_like(ep_f), ep_f)

    innov_scale = math.sqrt(max(0.0, 1.0 - r * r))
    mu_cond = torch.where(rst, mu_f, mu_f + r * e_prev_used)
    sigma_cond = torch.where(rst, sig_f, innov_scale * sig_f)
    return mu_cond, sigma_cond, e_prev_used, rst


def ar1_conditional_gaussian_log_prob(
    u_raw: torch.Tensor,
    mu: torch.Tensor,
    sigma: Union[torch.Tensor, float],
    e_prev: Optional[torch.Tensor] = None,
    *,
    rho: float = 0.88,
    is_reset: Optional[Union[torch.Tensor, bool]] = None,
    mask: Optional[torch.Tensor] = None,
    reduce_mv: bool = False,
) -> torch.Tensor:
    """Exact conditional tanh-squashed Gaussian log-prob for AR(1) exploration.

    Evaluates `log p(y_t | mu_t, sigma_t, e_{t-1})` where `y_t = tanh(u_raw)` and:
        - on `t == 0` / `is_reset`: `u_raw ~ N(mu_t, sigma_t^2)`
        - on `t > 0` / `~is_reset`: `u_raw ~ N(mu_t + rho * e_{t-1}, (1 - rho^2) * sigma_t^2)`

    Uses the overflow-safe Jacobian `log(1 - tanh^2(u)) = 2 * (log(2) - u - softplus(-2u))`.
    Supports arbitrary leading batch/group/time dims `(..., M)`.

    Note:
        For multi-step sequence PPO updates, you MUST call `ar1_sequence_gaussian_log_prob`
        instead of passing detached rollout residuals `e_prev` into this function. Treating
        `e_{t-1}` as detached omits `-rho * grad_theta mu_{t-1}` from the joint AR(1) sequence
        log-density, inflating constant-shift policy gradients by `1 / (1 - rho)` (`8.33x` at
        `rho = 0.88`). Use this primitive directly only for single-step rollout log-prob
        evaluation (as in `sample_ar1_exploration_step`) or when `e_prev` is itself live.
    """
    dev = mu.device
    u_f = u_raw.to(device=dev, dtype=torch.float32)
    mu_f = mu.to(dtype=torch.float32)
    if u_f.shape != mu_f.shape:
        raise ValueError(f"u_raw shape {tuple(u_f.shape)} must match mu shape {tuple(mu_f.shape)}")

    mu_cond, sigma_cond, _, _ = _ar1_conditional_params(mu_f, sigma, e_prev, rho=rho, is_reset=is_reset)
    s = sigma_cond.clamp_min(1e-6)
    z = (u_f - mu_cond) / s
    lp = -0.5 * (z.square() + 2.0 * torch.log(s) + _LOG_2PI) - 2.0 * (_LOG_2 - u_f - F.softplus(-2.0 * u_f))

    if mask is not None:
        m = _align_mv_feature_mask(mask, tuple(lp.shape), dev, name="mask")
        lp = torch.where(m, lp, torch.zeros_like(lp))
        if reduce_mv:
            m_f = m.float()
            return lp.sum(dim=-1) / m_f.sum(dim=-1).clamp_min(1.0)
        return lp
    if reduce_mv:
        return lp.mean(dim=-1)
    return lp


def ar1_sequence_gaussian_log_prob(
    u_raw: torch.Tensor,
    mu: torch.Tensor,
    sigma: Union[torch.Tensor, float],
    rho: float = 0.88,
    *,
    is_reset: Optional[Union[torch.Tensor, bool]] = None,
    prev_e_init: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    reduce_mv: bool = False,
) -> torch.Tensor:
    """Exact unbiased Markovian AR(1) sequence log-prob (differentiates live through `mu[..., t-1, :]`).

    Evaluates each conditional step of the exact AR(1) trajectory log-density:
        `log p_theta(y_{0:T-1} | s_{0:T-1}) = sum_t log p_theta(y_t | u_{t-1}, s_{t-1}, s_t)`
    where `y_t = tanh(u_raw_t)` and the previous-step residual is computed LIVE as:
        `e_prev_live[..., t, :] = u_raw[..., t - 1, :] - mu[..., t - 1, :]`  (for `t >= 1`).
    Differentiating live through `mu[..., t - 1, :]` includes the exact `-rho * grad_theta mu_{t-1}`
    transition term, eliminating the `1 / (1 - rho)` (`8.33x` at `rho = 0.88`) constant-shift
    gradient bias of detached `e_prev`, while remaining 100% causal for per-tick advantages `A_t`
    (`E[grad log p_t | F_{t-1}] == 0`) and bit-identical to `sample_ar1_exploration_step` at
    `theta == theta_old`.

    Args:
        u_raw: `(..., T, M)` sampled pre-tanh actions along time axis `-2` and MV axis `-1`.
        mu: `(..., T, M)` live policy means `mu_theta(s_t)` (requires grad during PPO update).
        sigma: `(..., T, M)` (or scalar/broadcastable) policy marginal stds `sigma_theta(s_t)`.
        rho: AR(1) autocorrelation coefficient in `[0, 1)` (default `0.88`).
        is_reset: Optional bool/float mask of shape `(..., T)` (or broadcastable prefix) marking
            boundaries where temporal coupling resets (`e_prev = 0`, marginal std `sigma`).
            When `prev_e_init is None`, `t == 0` is always treated as a reset boundary.
        prev_e_init: Optional `(..., M)` (or `(..., 1, M)`) initial residual `e_{-1}` at chunk
            start `t == 0`. When provided, `t == 0` resets only where `is_reset[..., 0]` is `True`.
        mask: Optional bool/float active/explored MV mask of shape `(..., T, M)` or `(..., M)`.
            Masked-out MVs receive `0.0` log-prob and zero out `e_prev_live` on the subsequent step.
        reduce_mv: If `True`, returns masked mean across the trailing MV axis `(..., T)`.

    Returns:
        Per-MV `(..., T, M)` or MV-reduced `(..., T)` exact squashed-Gaussian AR(1) log-probs.
    """
    if u_raw.ndim < 2:
        raise ValueError(f"Expected u_raw with ndim >= 2 (..., T, M), got {tuple(u_raw.shape)}")
    dev = mu.device
    u_f = u_raw.to(device=dev, dtype=torch.float32)
    mu_f = mu.to(dtype=torch.float32)
    if u_f.shape != mu_f.shape:
        raise ValueError(f"u_raw shape {tuple(u_f.shape)} must match mu shape {tuple(mu_f.shape)}")

    r_chk = float(rho)
    if not (math.isfinite(r_chk) and 0.0 <= r_chk < 1.0):
        raise ValueError(f"rho must be in [0, 1), got {rho}")

    t_len = int(u_f.shape[-2])
    lead_shape = tuple(u_f.shape[:-2])
    m_dim = int(u_f.shape[-1])
    if t_len == 0:
        out_shape = lead_shape + (0,) if reduce_mv else tuple(u_f.shape)
        return (mu_f.sum() * 0.0).expand(out_shape).clone()

    e_cur = u_f - mu_f
    if prev_e_init is None:
        e_prev_0 = torch.zeros(lead_shape + (1, m_dim), device=dev, dtype=torch.float32)
        rst = torch.zeros(lead_shape + (t_len,), device=dev, dtype=torch.bool)
        rst[..., 0] = True
    else:
        pe = prev_e_init.to(device=dev, dtype=torch.float32)
        if pe.ndim == u_f.ndim - 1 and int(pe.shape[-1]) == m_dim:
            pe = pe.unsqueeze(-2)
        try:
            e_prev_0 = torch.broadcast_to(pe, lead_shape + (1, m_dim))
        except RuntimeError as exc:
            raise ValueError(
                f"prev_e_init shape {tuple(prev_e_init.shape)} is not broadcastable to {lead_shape + (1, m_dim)}"
            ) from exc
        rst = torch.zeros(lead_shape + (t_len,), device=dev, dtype=torch.bool)

    if is_reset is not None:
        rst_user = _align_prefix_bool_mask(is_reset, tuple(rst.shape), dev, name="is_reset")
        rst = rst | rst_user

    e_prev_live = torch.cat((e_prev_0, e_cur[..., :-1, :]), dim=-2)

    if mask is not None:
        m_b = _align_mv_feature_mask(mask, tuple(u_f.shape), dev, name="mask")
        prev_m0 = torch.zeros(lead_shape + (1, m_dim), device=dev, dtype=torch.bool) if prev_e_init is None else m_b[..., :1, :]
        prev_m = torch.cat((prev_m0, m_b[..., :-1, :]), dim=-2)
        e_prev_live = torch.where(prev_m, e_prev_live, torch.zeros_like(e_prev_live))

    return ar1_conditional_gaussian_log_prob(
        u_f,
        mu_f,
        sigma,
        e_prev_live,
        rho=rho,
        is_reset=rst,
        mask=mask,
        reduce_mv=reduce_mv,
    )


def sample_ar1_exploration_step(
    mu: torch.Tensor,
    sigma: Union[torch.Tensor, float],
    e_prev: Optional[torch.Tensor] = None,
    *,
    rho: float = 0.88,
    is_reset: Optional[Union[torch.Tensor, bool]] = None,
    explore_mask: Optional[torch.Tensor] = None,
    eps: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    u_clip: Optional[float] = 6.0,
) -> AR1StepSample:
    """Sample one conditional AR(1) temporally-correlated exploration step and its exact log-prob.

    Maintains stationary marginal variance `Var(e_t) == sigma^2` across all `t >= 0` via:
        - `t == 0` or `is_reset`: `e_t = sigma * eps_t`
        - `t > 0` and `~is_reset`: `e_t = rho * e_{t-1} + sqrt(1 - rho^2) * sigma * eps_t`

    When `explore_mask` is provided, masked-out MVs run strictly deterministic (`u_raw = mu`,
    `e_next = 0.0`, `log_prob = 0.0`) so inactive or non-selected MVs never inject noise or leak
    into PPO importance ratios.
    """
    dev = mu.device
    mu_f = mu.to(dtype=torch.float32)
    shape = tuple(mu_f.shape)
    mu_cond, sigma_cond, e_prev_used, rst = _ar1_conditional_params(mu_f, sigma, e_prev, rho=rho, is_reset=is_reset)

    if eps is not None:
        eps_f = torch.broadcast_to(eps.to(device=dev, dtype=torch.float32), shape)
    elif generator is not None:
        gen_dev = generator.device
        eps_f = torch.randn(shape, generator=generator, device=gen_dev, dtype=torch.float32).to(device=dev)
    else:
        eps_f = torch.randn(shape, device=dev, dtype=torch.float32)

    r = float(rho)
    u_raw_stoch = mu_cond + sigma_cond * eps_f
    if u_clip is not None:
        uc = float(u_clip)
        if not (math.isfinite(uc) and uc > 0.0):
            raise ValueError(f"u_clip must be > 0 or None, got {u_clip}")
        u_raw_stoch = u_raw_stoch.clamp(-uc, uc)
        mu_det = mu_f.clamp(-uc, uc)
    else:
        mu_det = mu_f
    # Keep `e_next` bit-identical to the realized residual `u_raw - mu` so sequence PPO updates
    # via `ar1_sequence_gaussian_log_prob` match rollout `log_prob` to `0.000e+00` at `theta == theta_old`.
    e_next_stoch = u_raw_stoch - mu_f

    if explore_mask is not None:
        exp_m = _align_mv_feature_mask(explore_mask, shape, dev, name="explore_mask")
        u_raw = torch.where(exp_m, u_raw_stoch, mu_det)
        e_next = torch.where(exp_m, e_next_stoch, torch.zeros_like(e_next_stoch))
        e_prev_out = torch.where(exp_m, e_prev_used, torch.zeros_like(e_prev_used))
    else:
        exp_m = None
        u_raw = u_raw_stoch
        e_next = e_next_stoch
        e_prev_out = e_prev_used

    y = torch.tanh(u_raw)
    log_prob = ar1_conditional_gaussian_log_prob(
        u_raw,
        mu_f,
        sigma,
        e_prev_out,
        rho=r,
        is_reset=rst,
        mask=exp_m,
        reduce_mv=False,
    )
    return AR1StepSample(
        u_raw=u_raw,
        y=y,
        e_next=e_next,
        e_prev=e_prev_out,
        log_prob=log_prob,
        mu_cond=mu_cond,
        sigma_cond=sigma_cond,
    )


def ar1_prev_innovations_from_sequence(
    e_seq: torch.Tensor,
    is_reset: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift a rollout innovation sequence `e_seq (..., T, M)` into `(e_prev_seq, reset_seq)`.

    Warning:
        Do NOT pass detached rollout residuals from this helper into `ar1_conditional_gaussian_log_prob`
        for multi-step PPO updates (omitting `-rho * grad_theta mu_{t-1}` biases constant-shift
        gradients by `1 / (1 - rho)` = `8.33x` at `rho = 0.88`). Use `ar1_sequence_gaussian_log_prob`
        for sequence PPO updates instead; this helper is retained for diagnostics and backwards
        compatibility only.
    """
    if e_seq.ndim < 2:
        raise ValueError(f"Expected e_seq with ndim >= 2 (..., T, M), got {tuple(e_seq.shape)}")
    dev = e_seq.device
    t_len = int(e_seq.shape[-2])
    zero_first = torch.zeros(e_seq.shape[:-2] + (1, e_seq.shape[-1]), device=dev, dtype=e_seq.dtype)
    e_prev_seq = torch.cat((zero_first, e_seq[..., :-1, :]), dim=-2) if t_len > 0 else e_seq.clone()
    rst_base = torch.zeros(e_seq.shape[:-1], device=dev, dtype=torch.bool)
    if t_len > 0:
        rst_base[..., 0] = True
    if is_reset is not None:
        rst_user = _align_prefix_bool_mask(is_reset, tuple(rst_base.shape), dev, name="is_reset")
        rst_base = rst_base | rst_user
    e_prev_seq = torch.where(rst_base.unsqueeze(-1), torch.zeros_like(e_prev_seq), e_prev_seq)
    return e_prev_seq, rst_base


# ==============================================================================
# 3. Subset-MV Exploration Mask (Eliminates 1/M Multi-MV SNR Dilution)
# ==============================================================================
def sample_subset_mv_explore_mask(
    mv_mask: torch.Tensor,
    max_explore_mvs: int = 4,
    *,
    share_across_group: bool = True,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Uniformly sample at most `min(M_active, max_explore_mvs)` active MVs to explore stochastically.

    Args:
        mv_mask: `(U, G, M)` (or `(U, M)`) active MV mask (bool or float `> 0.5`).
        max_explore_mvs: Maximum number of simultaneously perturbed MVs (default `4`).
        share_across_group: When `True` (default, optimal for CRN-RLOO), shares the uniform random
            MV ranking across all `G` sibling forks of unit `u` so all siblings contrast the exact
            same MV subset with zero cross-MV nuisance variance.
        generator: Optional `torch.Generator` for deterministic sampling.

    Returns:
        Bool mask with the exact same shape as `mv_mask`, guaranteed to have:
          - `explore_mask <= mv_mask` (zero perturbations on inactive MVs),
          - exact cardinality `min(M_active, max_explore_mvs)` on every row,
          - exact uniform marginal coverage `min(M_active, max_explore_mvs) / M_active` across active MVs.
    """
    k_max = int(max_explore_mvs)
    if k_max < 0:
        raise ValueError(f"max_explore_mvs must be >= 0, got {max_explore_mvs}")
    if mv_mask.ndim not in (2, 3):
        raise ValueError(f"Expected mv_mask shape (U, M) or (U, G, M), got {tuple(mv_mask.shape)}")

    dev = mv_mask.device
    active = mv_mask if mv_mask.dtype == torch.bool else (mv_mask > 0.5)
    m_dim = int(active.shape[-1])
    if k_max == 0 or m_dim == 0 or active.numel() == 0:
        return torch.zeros_like(active, dtype=torch.bool)

    key_shape = (int(active.shape[0]), 1, m_dim) if (active.ndim == 3 and share_across_group) else tuple(active.shape)
    key_dtype = torch.float32 if dev.type == "mps" else torch.float64
    if generator is not None:
        gen_dev = generator.device
        gen_dt = torch.float32 if gen_dev.type == "mps" else key_dtype
        keys = torch.rand(key_shape, generator=generator, device=gen_dev, dtype=gen_dt).to(device=dev, dtype=key_dtype)
    else:
        keys = torch.rand(key_shape, device=dev, dtype=key_dtype)

    scores = torch.broadcast_to(keys, active.shape)
    # Inactive MVs receive strictly negative score (-1.0) so they always sort after every active MV.
    scores = torch.where(active, scores, torch.full_like(scores, -1.0))
    order = torch.argsort(scores, dim=-1, descending=True)
    ranks = torch.empty_like(order)
    idx = torch.arange(m_dim, device=dev, dtype=order.dtype).expand_as(order)
    ranks.scatter_(-1, order, idx)
    return active & (ranks < k_max)


# ==============================================================================
# 4. Sigma-Decoupled Physical `delta_box` SmoothL1 Trust-Region Anchor
# ==============================================================================
def _box_v2_fwd(y: torch.Tensor, *, box_v2_linear: float, box_v2_cubic: float) -> torch.Tensor:
    return y * (float(box_v2_linear) + float(box_v2_cubic) * y * y)


def _delta_box_anchor_terms(
    y_cur: torch.Tensor,
    y_anchor: torch.Tensor,
    mv_mask: torch.Tensor,
    alive_pre: torch.Tensor,
    *,
    anchor_beta: float = 0.02,
    anchor_space: Literal["delta_box", "y_tanh"] = "delta_box",
    outer_pi_mask: Optional[torch.Tensor] = None,
    outer_pi_mult: float = 1.0,
    quiet_mult: float = 1.0,
    quiet_thresh: float = 0.02,
    unit_quiet_mask: Optional[torch.Tensor] = None,
    box_v2_linear: float = BOX_V2_LINEAR,
    box_v2_cubic: float = BOX_V2_CUBIC,
    skip_empty_check: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Validate inputs and compute `(loss, weighted_elem_loss_or_None, valid_mask, quiet_anchor_mask)`."""
    if anchor_space not in ("delta_box", "y_tanh"):
        raise ValueError(f"anchor_space must be 'delta_box' or 'y_tanh', got {anchor_space!r}")
    beta = float(anchor_beta)
    opi_m = float(outer_pi_mult)
    q_m = float(quiet_mult)
    q_th = float(quiet_thresh)
    if not (math.isfinite(beta) and beta > 0.0):
        raise ValueError(f"anchor_beta must be > 0, got {anchor_beta}")
    if not (math.isfinite(opi_m) and opi_m >= 0.0 and math.isfinite(q_m) and q_m >= 0.0 and math.isfinite(q_th) and q_th >= 0.0):
        raise ValueError(f"Invalid anchor weight params: outer_pi_mult={outer_pi_mult}, quiet_mult={quiet_mult}, quiet_thresh={quiet_thresh}")
    if y_cur.shape != y_anchor.shape:
        raise ValueError(f"y_cur shape {tuple(y_cur.shape)} must match y_anchor shape {tuple(y_anchor.shape)}")

    dev = y_cur.device
    shape = tuple(y_cur.shape)
    yc = y_cur.to(dtype=torch.float32)
    ya = y_anchor.detach().to(device=dev, dtype=torch.float32)

    mv_b = _align_mv_feature_mask(mv_mask, shape, dev, name="mv_mask")
    al_b = _align_prefix_bool_mask(alive_pre, shape, dev, name="alive_pre")
    valid = mv_b & al_b

    opi_b = (
        _align_mv_feature_mask(outer_pi_mask, shape, dev, name="outer_pi_mask")
        if outer_pi_mask is not None
        else None
    )
    unit_quiet_b = (
        _align_prefix_bool_mask(unit_quiet_mask, shape, dev, name="unit_quiet_mask")
        if unit_quiet_mask is not None
        else None
    )

    small_ya = ya.abs() < q_th
    quiet_anchor = (small_ya & (~opi_b)) if opi_b is not None else small_ya
    if unit_quiet_b is not None:
        quiet_anchor = quiet_anchor | unit_quiet_b

    if (not skip_empty_check) and (not bool(valid.any().item())):
        return (yc * 0.0).sum(), None, valid, quiet_anchor

    if anchor_space == "y_tanh":
        elem_loss = F.smooth_l1_loss(yc, ya, beta=beta, reduction="none")
    else:
        d_cur = _box_v2_fwd(yc, box_v2_linear=box_v2_linear, box_v2_cubic=box_v2_cubic)
        d_anc = _box_v2_fwd(ya, box_v2_linear=box_v2_linear, box_v2_cubic=box_v2_cubic)
        elem_loss = F.smooth_l1_loss(d_cur, d_anc, beta=beta, reduction="none")

    # Mutually-exclusive weight precedence prevents `outer_pi_mult * quiet_mult` collision on
    # collapsed active `outer_pi_sp` ports (where `|y_anchor| < quiet_thresh`):
    #   1. `unit_quiet_b` True (genuinely quiet plant, wired or unwired) -> `quiet_mult`
    #   2. Else `opi_b` True (ACTIVE `outer_pi_sp` channel) -> `outer_pi_mult` (never multiplied by `quiet_mult`)
    #   3. Else (`~opi_b` on active plant) -> `quiet_mult` if `|y_anchor| < quiet_thresh` else `1.0`
    w = valid.float()
    if q_m != 1.0 or (opi_b is not None and opi_m != 1.0):
        ones = torch.ones_like(w)
        q_t = torch.full_like(w, q_m)
        w_mult = torch.where(small_ya, q_t, ones) if q_m != 1.0 else ones
        if opi_b is not None:
            w_mult = torch.where(opi_b, torch.full_like(w, opi_m), w_mult)
        if unit_quiet_b is not None:
            w_mult = torch.where(unit_quiet_b, q_t, w_mult)
        w = w * w_mult

    w_loss = elem_loss * w
    denom = valid.float().sum().clamp_min(1.0)
    return w_loss.sum() / denom, w_loss, valid, quiet_anchor


def compute_delta_box_anchor_loss(
    y_cur: torch.Tensor,
    y_anchor: torch.Tensor,
    mv_mask: torch.Tensor,
    alive_pre: torch.Tensor,
    *,
    anchor_beta: float = 0.02,
    anchor_space: Literal["delta_box", "y_tanh"] = "delta_box",
    outer_pi_mask: Optional[torch.Tensor] = None,
    outer_pi_mult: float = 1.0,
    quiet_mult: float = 1.0,
    quiet_thresh: float = 0.02,
    unit_quiet_mask: Optional[torch.Tensor] = None,
    box_v2_linear: float = BOX_V2_LINEAR,
    box_v2_cubic: float = BOX_V2_CUBIC,
) -> torch.Tensor:
    """Compute `sigma`-independent SmoothL1 trust-region anchor in `delta_box` or `y_tanh` space.

    Replaces `1/(2*sigma^2)` Gaussian KL with one of two `sigma`-decoupled SmoothL1 anchors:
      - `anchor_space="delta_box"` (default, legacy parity):
        `SmoothL1(box_v2_fwd(y_cur) - box_v2_fwd(y_anchor.detach()), beta=anchor_beta)`
        in physical `box_v2` stroke space. Note that `box_v2_fwd(y) = 0.04*y + 0.46*y^3` has
        slope `0.04` at `y = 0`, which attenuates near-zero SmoothL1 gradients w.r.t. `y` by up
        to `0.04^2 = 1/625` (`625x`) on quiet ticks.
      - `anchor_space="y_tanh"`:
        `SmoothL1(y_cur, y_anchor.detach(), beta=anchor_beta)` directly in canonical bounded
        `y = tanh(mu) in (-1, 1)` space — 100% decoupled from exploration `sigma`, smooth
        everywhere, and with unit slope `1.0` at `y = 0` (eliminating the `625x` near-zero
        quiet-tick gradient deadzone).

    Weighting follows mutually-exclusive precedence to avoid `outer_pi_mult * quiet_mult`
    collision on collapsed active `outer_pi_sp` channels (`|y_anchor| < quiet_thresh`):
      1. If `unit_quiet_mask` is True (genuinely quiet plant, wired or unwired): `quiet_mult`.
      2. Else if `outer_pi_mask` is True (active `outer_pi_sp` channel): strictly `outer_pi_mult`.
      3. Else (non-`outer_pi_sp` channel on active plant): `quiet_mult` if `|y_anchor| < quiet_thresh` else `1.0`.
    """
    loss, _, _, _ = _delta_box_anchor_terms(
        y_cur,
        y_anchor,
        mv_mask,
        alive_pre,
        anchor_beta=anchor_beta,
        anchor_space=anchor_space,
        outer_pi_mask=outer_pi_mask,
        outer_pi_mult=outer_pi_mult,
        quiet_mult=quiet_mult,
        quiet_thresh=quiet_thresh,
        unit_quiet_mask=unit_quiet_mask,
        box_v2_linear=box_v2_linear,
        box_v2_cubic=box_v2_cubic,
    )
    return loss


def compute_delta_box_anchor_loss_with_breakdown(
    y_cur: torch.Tensor,
    y_anchor: torch.Tensor,
    mv_mask: torch.Tensor,
    alive_pre: torch.Tensor,
    *,
    anchor_beta: float = 0.02,
    anchor_space: Literal["delta_box", "y_tanh"] = "delta_box",
    outer_pi_mask: Optional[torch.Tensor] = None,
    outer_pi_mult: float = 1.0,
    quiet_mult: float = 1.0,
    quiet_thresh: float = 0.02,
    unit_quiet_mask: Optional[torch.Tensor] = None,
    box_v2_linear: float = BOX_V2_LINEAR,
    box_v2_cubic: float = BOX_V2_CUBIC,
    return_tensors: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute `compute_delta_box_anchor_loss` together with detached quiet vs active anchor telemetry.

    Returns `(loss, breakdown)` where `loss` is bit-identical to `compute_delta_box_anchor_loss`
    and `breakdown` splits weighted anchor loss across valid elements matching the exact quiet gate
    `unit_quiet_mask | ((|y_anchor| < quiet_thresh) & ~outer_pi_mask)` (`anchor_loss_quiet`) vs its
    complement (`anchor_loss_active`), plus exact elementwise sums/counts for microbatch-invariant
    accumulation in multi-microbatch trainers. When `return_tensors=True`, returns 0-D detached GPU
    tensors (`quiet_sum_t`, `quiet_count_t`, `active_sum_t`, `active_count_t`) with ZERO host syncs.
    """
    loss, w_loss, valid, quiet_anchor = _delta_box_anchor_terms(
        y_cur,
        y_anchor,
        mv_mask,
        alive_pre,
        anchor_beta=anchor_beta,
        anchor_space=anchor_space,
        outer_pi_mask=outer_pi_mask,
        outer_pi_mult=outer_pi_mult,
        quiet_mult=quiet_mult,
        quiet_thresh=quiet_thresh,
        unit_quiet_mask=unit_quiet_mask,
        box_v2_linear=box_v2_linear,
        box_v2_cubic=box_v2_cubic,
        skip_empty_check=bool(return_tensors),
    )
    if return_tensors:
        assert w_loss is not None
        with torch.no_grad():
            w_det = w_loss.detach()
            valid_q = (valid & quiet_anchor).float()
            valid_a = (valid & (~quiet_anchor)).float()
            return loss, {
                "quiet_sum_t": (w_det * valid_q).sum(),
                "quiet_count_t": valid_q.sum(),
                "active_sum_t": (w_det * valid_a).sum(),
                "active_count_t": valid_a.sum(),
            }
    if w_loss is None:
        return loss, {
            "anchor_loss_quiet": 0.0,
            "anchor_loss_active": 0.0,
            "anchor_quiet_frac": 0.0,
            "quiet_sum": 0.0,
            "quiet_count": 0.0,
            "active_sum": 0.0,
            "active_count": 0.0,
        }
    with torch.no_grad():
        w_det = w_loss.detach()
        valid_q = (valid & quiet_anchor).float()
        valid_a = (valid & (~quiet_anchor)).float()
        q_sum, q_cnt, a_sum, a_cnt = torch.stack(
            (
                (w_det * valid_q).sum(),
                valid_q.sum(),
                (w_det * valid_a).sum(),
                valid_a.sum(),
            )
        ).tolist()
        tot_cnt = q_cnt + a_cnt
        breakdown = {
            "anchor_loss_quiet": (q_sum / q_cnt) if q_cnt > 0.5 else 0.0,
            "anchor_loss_active": (a_sum / a_cnt) if a_cnt > 0.5 else 0.0,
            "anchor_quiet_frac": (q_cnt / tot_cnt) if tot_cnt > 0.5 else 0.0,
            "quiet_sum": float(q_sum),
            "quiet_count": float(q_cnt),
            "active_sum": float(a_sum),
            "active_count": float(a_cnt),
        }
    return loss, breakdown


def compute_log_std_anchor_loss(
    sigma_cur: torch.Tensor,
    sigma_anchor: torch.Tensor,
    mv_mask: torch.Tensor,
    alive_pre: torch.Tensor,
) -> torch.Tensor:
    """Optional decoupled log-std anchor `mean((log(sigma_cur) - log(sigma_anchor))^2)` over valid MVs."""
    if sigma_cur.shape != sigma_anchor.shape:
        raise ValueError(f"sigma_cur shape {tuple(sigma_cur.shape)} must match sigma_anchor shape {tuple(sigma_anchor.shape)}")
    dev = sigma_cur.device
    shape = tuple(sigma_cur.shape)
    sc = sigma_cur.to(dtype=torch.float32).clamp_min(1e-6)
    sa = sigma_anchor.detach().to(device=dev, dtype=torch.float32).clamp_min(1e-6)
    valid = _align_mv_feature_mask(mv_mask, shape, dev, name="mv_mask") & _align_prefix_bool_mask(alive_pre, shape, dev, name="alive_pre")
    if not bool(valid.any().item()):
        return (sc * 0.0).sum()
    sq = (torch.log(sc) - torch.log(sa)).square()
    return (sq * valid.float()).sum() / valid.float().sum().clamp_min(1.0)


# ==============================================================================
# 5. Two-Segment Horizon Return Builder (T_bptt + No-Grad T_tail)
# ==============================================================================
def compute_tail_augmented_returns(
    active_costs: torch.Tensor,
    tail_costs: Optional[torch.Tensor] = None,
    *,
    gamma: float = 0.996,
    active_valid: Optional[torch.Tensor] = None,
    tail_valid: Optional[torch.Tensor] = None,
    return_bootstrap: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Combine BPTT active-segment costs `(..., T_bptt)` with no-grad tail costs `(..., T_tail)`.

    Computes the tail discounted return `tail_bootstrap` backwards over `tail_costs` (without
    retaining per-tick tail return buffers) and uses it as the exact boundary bootstrap for the
    active segment's reverse-Horner scan — guaranteeing bit-for-bit parity (`max |diff| == 0.0`)
    with the full `(T_bptt + T_tail)` discounted return sliced to `:T_bptt`.
    """
    g_val = float(gamma)
    if not (math.isfinite(g_val) and 0.0 < g_val <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if active_costs.ndim < 1:
        raise ValueError(f"active_costs must have ndim >= 1, got {tuple(active_costs.shape)}")

    dev = active_costs.device
    lead_shape = tuple(active_costs.shape[:-1])
    neg_act = -active_costs.to(dtype=torch.float32).nan_to_num(0.0, posinf=0.0, neginf=0.0)
    if active_valid is not None:
        av = _align_prefix_bool_mask(active_valid, tuple(active_costs.shape), dev, name="active_valid")
        neg_act = torch.where(av, neg_act, torch.zeros_like(neg_act))

    if tail_costs is not None and int(tail_costs.shape[-1]) > 0:
        if tuple(tail_costs.shape[:-1]) != lead_shape:
            raise ValueError(
                f"tail_costs leading shape {tuple(tail_costs.shape[:-1])} must match "
                f"active_costs leading shape {lead_shape}"
            )
        neg_tail = -tail_costs.detach().to(device=dev, dtype=torch.float32).nan_to_num(0.0, posinf=0.0, neginf=0.0)
        if tail_valid is not None:
            tv = _align_prefix_bool_mask(tail_valid, tuple(tail_costs.shape), dev, name="tail_valid")
            neg_tail = torch.where(tv, neg_tail, torch.zeros_like(neg_tail))
        # Exact tail boundary return `sum_{tau=0}^{T_tail-1} gamma^tau * (-c_tail[tau])`
        tail_boot = torch.zeros(lead_shape, device=dev, dtype=torch.float32)
        for t in range(int(neg_tail.shape[-1]) - 1, -1, -1):
            tail_boot = neg_tail[..., t] + g_val * tail_boot
    else:
        tail_boot = torch.zeros(lead_shape, device=dev, dtype=torch.float32)

    r_active = _discounted_sum_reverse(neg_act, g_val, bootstrap=tail_boot)
    if return_bootstrap:
        return r_active, tail_boot
    return r_active


def compute_tail_augmented_rloo_advantages(
    active_op_cost: torch.Tensor,
    active_alive_pre: torch.Tensor,
    active_tripped: torch.Tensor,
    tail_op_cost: Optional[torch.Tensor] = None,
    tail_alive_pre: Optional[torch.Tensor] = None,
    tail_tripped: Optional[torch.Tensor] = None,
    gamma: float = 0.996,
    survival_weight: float = 1.5,
    survival_clip: float = 4.0,
    *,
    op_clip: float = 4.0,
    op_std_floor: Union[float, torch.Tensor] = 0.5,
    quiet_op_std_floor: Optional[float] = None,
    unit_quiet_mask: Optional[Union[torch.Tensor, bool]] = None,
    surv_std_floor: float = 0.0,
    adv_clip: Optional[float] = 4.0,
    eps: float = 1e-4,
) -> AliveOnlyRLOOOutput:
    """Two-segment wrapper combining `(T_bptt)` active + `(T_tail)` detached tail for `CRN-RLOO v2`.

    Preserves full `(T_bptt + T_tail)` credit assignment for BOTH operational returns and delayed
    tail trips, then slices all returned tensors back to `(U, G, T_bptt)` so backward VRAM stays
    strictly bounded by `T_bptt`.
    """
    t_bptt = int(active_op_cost.shape[-1])
    has_tail = tail_op_cost is not None and int(tail_op_cost.shape[-1]) > 0
    if has_tail:
        if tail_alive_pre is None or tail_tripped is None:
            raise ValueError("tail_alive_pre and tail_tripped are required whenever tail_op_cost is non-empty")
        full_cost = torch.cat((active_op_cost, tail_op_cost.to(device=active_op_cost.device)), dim=-1)
        full_alive = torch.cat((active_alive_pre, tail_alive_pre.to(device=active_alive_pre.device)), dim=-1)
        full_trip = torch.cat((active_tripped, tail_tripped.to(device=active_tripped.device)), dim=-1)
    else:
        full_cost, full_alive, full_trip = active_op_cost, active_alive_pre, active_tripped

    t_full = int(full_cost.shape[-1])
    full_out = compute_alive_only_crn_rloo_advantages(
        full_cost,
        full_alive,
        full_trip,
        gamma=gamma,
        survival_weight=survival_weight,
        survival_clip=survival_clip,
        op_clip=op_clip,
        op_std_floor=op_std_floor,
        quiet_op_std_floor=quiet_op_std_floor,
        unit_quiet_mask=unit_quiet_mask,
        surv_std_floor=surv_std_floor,
        adv_clip=adv_clip,
        eps=eps,
    )
    telem = dict(full_out.telemetry)
    if has_tail and t_bptt > 0 and active_op_cost.shape[0] > 0 and active_op_cost.shape[1] >= 2:
        short_osf = (
            op_std_floor[..., :t_bptt]
            if (isinstance(op_std_floor, torch.Tensor) and op_std_floor.ndim >= 2 and int(op_std_floor.shape[-1]) == t_full)
            else op_std_floor
        )
        short_uqm = (
            unit_quiet_mask[..., :t_bptt]
            if (isinstance(unit_quiet_mask, torch.Tensor) and unit_quiet_mask.ndim >= 2 and int(unit_quiet_mask.shape[-1]) == t_full)
            else unit_quiet_mask
        )
        with torch.no_grad():
            short_out = compute_alive_only_crn_rloo_advantages(
                active_op_cost, active_alive_pre, active_tripped,
                gamma=gamma, survival_weight=survival_weight, survival_clip=survival_clip,
                op_clip=op_clip, op_std_floor=short_osf,
                quiet_op_std_floor=quiet_op_std_floor, unit_quiet_mask=short_uqm,
                surv_std_floor=surv_std_floor,
                adv_clip=adv_clip, eps=eps,
            )
            win_short = short_out.adv[:, :, 0].argmax(dim=1)
            win_full = full_out.adv[:, :, 0].argmax(dim=1)
            telem["tail_rank_flip_rate"] = float((win_short != win_full).float().mean().item())
    else:
        telem["tail_rank_flip_rate"] = 0.0

    return AliveOnlyRLOOOutput(
        adv=full_out.adv[..., :t_bptt],
        adv_op=full_out.adv_op[..., :t_bptt],
        adv_surv=full_out.adv_surv[..., :t_bptt],
        r_op=full_out.r_op[..., :t_bptt],
        r_surv=full_out.r_surv[..., :t_bptt],
        n_alive=full_out.n_alive[..., :t_bptt],
        telemetry=telem,
    )


def _align_prefix_float_weight(
    weight: Union[torch.Tensor, float, int],
    target_shape: tuple[int, ...],
    device: torch.device,
    *,
    name: str = "defer_unit_weight",
) -> torch.Tensor:
    """Broadcast a finite non-negative float weight matching `target_shape` or its leading prefix."""
    w = (
        weight.detach().to(device=device, dtype=torch.float32)
        if isinstance(weight, torch.Tensor)
        else torch.tensor(float(weight), device=device, dtype=torch.float32)
    )
    if w.numel() > 0 and not bool((torch.isfinite(w) & (w >= 0.0)).all().item()):
        raise ValueError(f"{name} must be finite and >= 0 everywhere")
    if w.ndim == 0 or w.ndim == len(target_shape):
        try:
            return torch.broadcast_to(w, target_shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} shape {tuple(w.shape)} is not broadcastable to {target_shape}") from exc
    if w.ndim < len(target_shape) and tuple(w.shape) == target_shape[: w.ndim]:
        expanded_shape = tuple(w.shape) + (1,) * (len(target_shape) - w.ndim)
        return torch.broadcast_to(w.reshape(expanded_shape), target_shape)
    raise ValueError(f"{name} shape {tuple(w.shape)} does not match target shape {target_shape} or its prefix")


# ==============================================================================
# 6. Counterfactual Defer-vs-Move Supervision Selector (#591 #8264263777)
# ==============================================================================
def _clean_horizon_return_and_survival(
    op_cost: torch.Tensor,
    alive_pre: torch.Tensor,
    tripped: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute clean discounted operational return at `t=0` and full-horizon survival for `(U, T)` rollouts."""
    dev = op_cost.device
    u_dim, t_dim = op_cost.shape
    alive_b = alive_pre.to(device=dev, dtype=torch.bool)
    trip_b = tripped.to(device=dev, dtype=torch.bool)
    trip_cum = trip_b.cumsum(dim=-1) > 0
    prev_trip_cum = torch.cat(
        (torch.zeros((u_dim, 1), device=dev, dtype=torch.bool), trip_cum[..., :-1]),
        dim=-1,
    )
    alive_eff = alive_b & (~prev_trip_cum)
    op_valid = alive_eff & (~trip_cum)
    zero_f = torch.zeros((u_dim, t_dim), device=dev, dtype=torch.float32)
    neg_op_clean = torch.where(
        op_valid,
        -op_cost.to(device=dev, dtype=torch.float32).nan_to_num(0.0, posinf=0.0, neginf=0.0),
        zero_f,
    )
    r_seq = _discounted_sum_reverse(neg_op_clean, gamma)
    r0 = torch.where(alive_eff[:, 0], r_seq[:, 0], torch.zeros((u_dim,), device=dev, dtype=torch.float32))
    surv = op_valid.all(dim=-1)
    return r0, surv


def compute_defer_counterfactual_weights(
    cost_move: torch.Tensor,
    alive_move: torch.Tensor,
    trip_move: torch.Tensor,
    cost_defer: torch.Tensor,
    alive_defer: torch.Tensor,
    trip_defer: torch.Tensor,
    gamma: float = 0.996,
    defer_margin: float = 0.02,
    defer_scale: float = 5.0,
) -> DeferCounterfactualOutput:
    """Compare deterministic `det_move` vs `det_defer` rollouts to select restraint supervision weights.

    Given identical post-prefix starting states and exogenous disturbances over the full
    `(T_bptt + T_tail)` response horizon (`(U, T)` tensors), computes exact discounted clean
    operational returns `R_move`, `R_defer` (matching `CRN-RLOO v2`) and survival flags
    `surv_move`, `surv_defer`.

    Defer strictly wins on unit `u` iff:
      1. `surv_defer & ~surv_move` (moving tripped while deferring survived) -> full weight `1.0`.
      2. `(surv_defer & surv_move) & ((R_defer - R_move) > defer_margin * max(1.0, abs(R_defer)))`
         -> smooth bounded weight `clamp((R_defer - R_move) / (defer_scale + 0.2 * abs(R_defer)), 0.0, 1.0)`.
      3. Otherwise (moving matched/beat deferring, student was already near 0 so `R_defer == R_move`,
         or deferring tripped) -> weight `0.0` (zero passivity collapse lock-in!).

    Note:
        These deterministic counterfactual branches are used EXCLUSIVELY to select restraint
        experience (`compute_defer_restraint_loss`) and MUST NEVER be injected into PPO
        importance-sampling `log_prob` / `ratio * adv` as stochastic samples.
    """
    if cost_move.ndim != 2:
        raise ValueError(f"Expected cost_move shape (U, T), got {tuple(cost_move.shape)}")
    expected = tuple(cost_move.shape)
    for nm, tens in (
        ("alive_move", alive_move),
        ("trip_move", trip_move),
        ("cost_defer", cost_defer),
        ("alive_defer", alive_defer),
        ("trip_defer", trip_defer),
    ):
        if tuple(tens.shape) != expected:
            raise ValueError(f"Shape mismatch: {nm}={tuple(tens.shape)} vs cost_move={expected}")
    g_val, dm, ds = float(gamma), float(defer_margin), float(defer_scale)
    if not (math.isfinite(g_val) and 0.0 < g_val <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if not (math.isfinite(dm) and dm >= 0.0):
        raise ValueError(f"defer_margin must be finite and >= 0, got {defer_margin}")
    if not (math.isfinite(ds) and ds > 0.0):
        raise ValueError(f"defer_scale must be finite and > 0, got {defer_scale}")

    u_dim, t_dim = expected
    dev = cost_move.device
    if u_dim == 0 or t_dim == 0:
        zf = torch.zeros((u_dim,), device=dev, dtype=torch.float32)
        zb = torch.zeros((u_dim,), device=dev, dtype=torch.bool)
        return DeferCounterfactualOutput(
            weights=zf,
            r_move=zf,
            r_defer=zf,
            surv_move=zb,
            surv_defer=zb,
            defer_wins=zb,
            move_wins=zb,
            trip_saves=zb,
            telemetry={
                "defer_win_frac": 0.0,
                "defer_move_win_frac": 0.0,
                "defer_trip_save_frac": 0.0,
                "defer_mean_net_gain": 0.0,
                "defer_mean_weight": 0.0,
            },
        )

    r_move, surv_move = _clean_horizon_return_and_survival(cost_move, alive_move, trip_move, g_val)
    r_defer, surv_defer = _clean_horizon_return_and_survival(
        cost_defer.to(device=dev), alive_defer.to(device=dev), trip_defer.to(device=dev), g_val
    )

    net_gain = r_defer - r_move
    trip_save = surv_defer & (~surv_move)
    both_surv = surv_defer & surv_move
    defer_thresh = dm * r_defer.abs().clamp_min(1.0)
    op_win = both_surv & (net_gain > defer_thresh)
    w_op = (net_gain / (ds + 0.2 * r_defer.abs())).clamp(0.0, 1.0)
    weights = torch.where(
        trip_save,
        torch.ones_like(net_gain),
        torch.where(op_win, w_op, torch.zeros_like(net_gain)),
    )

    defer_wins = trip_save | op_win
    move_thresh = dm * r_move.abs().clamp_min(1.0)
    move_wins = (surv_move & (~surv_defer)) | (both_surv & ((r_move - r_defer) > move_thresh))

    with torch.no_grad():
        telemetry = {
            "defer_win_frac": float(defer_wins.float().mean().item()),
            "defer_move_win_frac": float(move_wins.float().mean().item()),
            "defer_trip_save_frac": float(trip_save.float().mean().item()),
            "defer_mean_net_gain": (
                float(net_gain[both_surv].mean().item()) if bool(both_surv.any().item()) else 0.0
            ),
            "defer_mean_weight": float(weights.mean().item()),
        }
    return DeferCounterfactualOutput(
        weights=weights,
        r_move=r_move,
        r_defer=r_defer,
        surv_move=surv_move,
        surv_defer=surv_defer,
        defer_wins=defer_wins,
        move_wins=move_wins,
        trip_saves=trip_save,
        telemetry=telemetry,
    )


def compute_defer_restraint_loss(
    y_cur: torch.Tensor,
    mv_mask: torch.Tensor,
    alive_pre: torch.Tensor,
    defer_unit_weight: Union[torch.Tensor, float],
    defer_window_ticks: int,
    *,
    beta: float = 0.05,
) -> torch.Tensor:
    """Counterfactual-selected SmoothL1 restraint loss pulling `y_cur[..., :W, :] -> 0` over `[0, W)`.

    Applied strictly over the intervention window `[0, W)` (`W = min(T, defer_window_ticks)`) on
    valid active MVs (`mv_mask & alive_pre`), weighted by detached `defer_unit_weight` and
    normalized cleanly by total valid active MVs over `[0, W)` so scale is independent of batch
    size and MV count `M`. Produces exact `0.0` loss and `0.0` gradient wherever
    `defer_unit_weight == 0` or `t >= W`.

    State-alignment invariant:
        `y_cur` MUST be evaluated on states matching the counterfactual defer branch — for `W == 1`,
        the shared common decision state `s_0` at `t = 0`; for `W > 1`, `det_defer`'s own `[0, W)`
        state trajectory (NEVER divergent stochastic exploration states `s_{g, t}` for `t >= 1`).
    """
    if y_cur.ndim < 3:
        raise ValueError(f"Expected y_cur shape (..., T, M) with ndim >= 3, got {tuple(y_cur.shape)}")
    w_ticks = int(defer_window_ticks)
    if w_ticks < 0:
        raise ValueError(f"defer_window_ticks must be >= 0, got {defer_window_ticks}")
    b_val = float(beta)
    if not (math.isfinite(b_val) and b_val > 0.0):
        raise ValueError(f"beta must be finite and > 0, got {beta}")

    dev = y_cur.device
    t_dim = int(y_cur.shape[-2])
    w_len = min(t_dim, w_ticks)
    if w_len == 0 or y_cur.numel() == 0:
        return (y_cur.to(dtype=torch.float32) * 0.0).sum()

    y_w = y_cur[..., :w_len, :].to(dtype=torch.float32)
    shape_w = tuple(y_w.shape)

    mv_in = mv_mask
    if isinstance(mv_in, torch.Tensor) and mv_in.ndim == y_cur.ndim and int(mv_in.shape[-2]) == t_dim:
        mv_in = mv_in[..., :w_len, :]
    al_in = alive_pre
    if isinstance(al_in, torch.Tensor) and al_in.ndim == y_cur.ndim - 1 and int(al_in.shape[-1]) == t_dim:
        al_in = al_in[..., :w_len]

    mv_b = _align_mv_feature_mask(mv_in, shape_w, dev, name="mv_mask")
    al_b = _align_prefix_bool_mask(al_in, shape_w, dev, name="alive_pre")
    valid = mv_b & al_b

    w_u = _align_prefix_float_weight(defer_unit_weight, shape_w, dev, name="defer_unit_weight")
    if (not bool(valid.any().item())) or (not bool((w_u > 0.0).any().item())):
        return (y_cur.to(dtype=torch.float32) * 0.0).sum()

    elem_loss = F.smooth_l1_loss(y_w, torch.zeros_like(y_w), beta=b_val, reduction="none")
    w_eff = valid.float() * w_u
    denom = valid.float().sum().clamp_min(1.0)
    return (elem_loss * w_eff).sum() / denom


__all__ = [
    "AR1StepSample",
    "AliveOnlyRLOOOutput",
    "CRNRLOOV2Config",
    "DeferCounterfactualOutput",
    "apply_dual_mv_sigma_floor",
    "ar1_conditional_gaussian_log_prob",
    "ar1_prev_innovations_from_sequence",
    "ar1_sequence_gaussian_log_prob",
    "compute_alive_only_crn_rloo_advantages",
    "compute_defer_counterfactual_weights",
    "compute_defer_restraint_loss",
    "compute_delta_box_anchor_loss",
    "compute_delta_box_anchor_loss_with_breakdown",
    "compute_log_std_anchor_loss",
    "compute_tail_augmented_returns",
    "compute_tail_augmented_rloo_advantages",
    "resolve_rloo_v2_std",
    "sample_ar1_exploration_step",
    "sample_subset_mv_explore_mask",
]
