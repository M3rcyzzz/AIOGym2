"""Safe near-zero action-head initialization & pure deploy actor export for AIO M.5 Search.

Solves two structural requirements of the Endgame Sampled-MuZero Real-Hflash Fork Search +
Iterative Self-Distillation (`aio/m5_search/`) architecture:
  1. `apply_safe_near_zero_action_init`:
     Re-initializes `M5Policy`'s action output heads (`mu_head`, `act_init_head`, and
     `refine_steps[*].act_proj`) with scale-invariant near-zero weights `N(0, gain / sqrt(d_in))`
     and zero biases, plus calibrated `log_std` initialization — eliminating `81%–89%` rail-lock
     on 720-step `dev-linear-12x5` (`< 1.0%` tail boundary push-out) while preserving strictly
     nonzero step-1 gradients across EVERY backbone layer and leaving `M5Policy.__init__` untouched.
  2. `export_deploy_actor_checkpoint`:
     Exports a strictly deploy-only pure-neural checkpoint that loads directly into
     `AIOM5PublicController` (`from_checkpoint` / `load_m5_deploy_checkpoint`) while enforcing
     a hard constitutional block against any forbidden training/search/privileged key.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Optional, Union

import torch
from torch import nn

from aio.m4.core_v5 import M5Config, M5Policy, m5_model_name, m5_model_size
from aio.m4.obs_v2 import OBS_CONTRACT_V2_VERSION

# Empirically calibrated on 3 seeds (5001, 5002, 5003) across 720-step `dev-linear-12x5`
# (`384-720` tail window, including `boundary_park` unit 11 parked on `z=1.0` at t=0 where
# `push_out_k` triggers at `|a| > 1e-5`): `gain=3e-6` achieves 0.000% push-out on ALL 3 seeds
# for both `tiny` and `small` (vs 84%–100% default / 14%–67% at 0.02 / 1.5%–3.125% at 0.001)
# while preserving strictly nonzero step-1 gradients on 100% of backbone layers.
DEFAULT_SAFE_ACTION_INIT_GAIN: float = 3e-6
DEFAULT_INIT_LOG_STD: float = -2.0

# Hard constitutional ban-list for deploy actor state_dict keys (case-insensitive substring match).
FORBIDDEN_DEPLOY_KEY_SUBSTRINGS: tuple[str, ...] = (
    "critic",
    "value_head",
    "priv",
    "aux",
    "ema",
    "search",
    "oracle",
    "teacher",
    "price",
    "sysid",
)

# Minimum sigmoid probability margin used only when `exp(init_log_std)` falls outside
# `[cfg.sigma_min, cfg.sigma_max]` so `log_std_head` retains a clean nonzero step-1 gradient.
_LOG_STD_PROB_EPS: float = 1e-2


def _strip_orig_mod(key: str) -> str:
    cur = str(key)
    while cur.startswith("_orig_mod."):
        cur = cur[len("_orig_mod.") :]
    return cur


def _unwrap_policy_module(module: nn.Module) -> nn.Module:
    cur: Any = module
    while hasattr(cur, "_orig_mod"):
        cur = cur._orig_mod
    return cur


def _sanitize_meta_for_weights_only(obj: Any) -> Any:
    """Recursively convert metadata values to `torch.load(..., weights_only=True)`-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu").clone()
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_meta_for_weights_only(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_sanitize_meta_for_weights_only(v) for v in obj)
    if isinstance(obj, list):
        return [_sanitize_meta_for_weights_only(v) for v in obj]
    return str(obj)


def _save_torch_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        os.close(fd)
        torch.save(payload, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def apply_safe_near_zero_action_init(
    policy: M5Policy,
    *,
    gain: float = DEFAULT_SAFE_ACTION_INIT_GAIN,
    init_log_std: float = DEFAULT_INIT_LOG_STD,
) -> dict[str, float]:
    """Scale `M5Policy` action output heads to near-zero `N(0, gain / sqrt(d_in))` and set `log_std`.

    Does NOT modify `M5Policy.__init__` so all existing `#584` baseline initialization tests remain
    bit-exact. Scales:
      - `policy.mu_head`
      - `policy.act_init_head`
      - `policy.refine_steps[*].act_proj`
    each with `weight ~ N(0, gain / sqrt(d_in))` and `bias = 0`, and configures `policy.log_std_head`
    (zero weight, calibrated logit bias) so initial action standard deviation targets
    `exp(init_log_std)` within `M5Policy`'s architectural `[sigma_min, sigma_max]` bounds without
    saturating `sigmoid` gradients.

    Args:
        policy: Target `M5Policy` instance (eager or `torch.compile`-wrapped).
        gain: Scale-invariant output gain (`std = gain / sqrt(d_in)`). Must be finite and `> 0`.
        init_log_std: Desired initial log standard deviation (e.g. `-2.0`). Must be finite.

    Returns:
        Dictionary of diagnostic float scalars describing the applied initialization.
    """
    unwrapped = _unwrap_policy_module(policy)
    if not isinstance(unwrapped, M5Policy):
        raise TypeError(f"apply_safe_near_zero_action_init expects M5Policy, got {type(policy).__name__}")

    g = float(gain)
    if (not math.isfinite(g)) or g <= 0.0:
        raise ValueError(f"gain must be finite and > 0, got {gain!r}")

    ils = float(init_log_std)
    if not math.isfinite(ils):
        raise ValueError(f"init_log_std must be finite, got {init_log_std!r}")

    is_clean_readout = bool(getattr(unwrapped.cfg, "clean_readout", False))
    action_heads: list[nn.Linear] = [unwrapped.mu_head]
    if unwrapped.act_init_head is not None:
        action_heads.append(unwrapped.act_init_head)
    for ref_blk in unwrapped.refine_steps:
        action_heads.append(ref_blk.act_proj)

    with torch.no_grad():
        if is_clean_readout:
            # In `clean_readout=True`, `mu_center` already scales features by `1/sqrt(d_ch)`.
            # Keep gentle O(0.02) head init rather than crushing to 3e-6 / sqrt(d_ch)!
            clean_std = min(max(g, 0.01), 0.1)
            nn.init.normal_(unwrapped.mu_head.weight, mean=0.0, std=clean_std)
            if unwrapped.mu_head.bias is not None:
                nn.init.zeros_(unwrapped.mu_head.bias)
            for head in action_heads[1:]:
                d_in_h = max(1, int(head.in_features))
                nn.init.normal_(head.weight, mean=0.0, std=clean_std / math.sqrt(float(d_in_h)))
                if head.bias is not None:
                    nn.init.zeros_(head.bias)
            eff_weight_std = clean_std
        else:
            for head in action_heads:
                d_in_h = max(1, int(head.in_features))
                std_h = g / math.sqrt(float(d_in_h))
                nn.init.normal_(head.weight, mean=0.0, std=std_h)
                if head.bias is not None:
                    nn.init.zeros_(head.bias)
            eff_weight_std = g / math.sqrt(float(max(1, int(unwrapped.mu_head.in_features))))

        # Configure bounded `log_std_head` -> std = sigma_min + (sigma_max - sigma_min) * sigmoid(bias)
        nn.init.zeros_(unwrapped.log_std_head.weight)
        s_lo = float(unwrapped.cfg.sigma_min)
        s_hi = float(unwrapped.cfg.sigma_max)
        target_std = math.exp(ils)
        span = max(1e-8, s_hi - s_lo)
        raw_p = (target_std - s_lo) / span
        eff_p = min(max(raw_p, _LOG_STD_PROB_EPS), 1.0 - _LOG_STD_PROB_EPS)
        log_std_bias = math.log(eff_p / (1.0 - eff_p))
        if unwrapped.log_std_head.bias is not None:
            unwrapped.log_std_head.bias.fill_(log_std_bias)
        achieved_std = s_lo + span * (1.0 / (1.0 + math.exp(-log_std_bias)))
        achieved_log_std = math.log(achieved_std)

        d_in_ref = max(1, int(unwrapped.mu_head.in_features))
        mu_rms = float(unwrapped.mu_head.weight.detach().float().pow(2).mean().sqrt().item())

    return {
        "gain": g,
        "d_in": float(d_in_ref),
        "weight_std": eff_weight_std,
        "init_log_std": ils,
        "achieved_log_std": achieved_log_std,
        "achieved_std": achieved_std,
        "log_std_bias": log_std_bias,
        "n_action_heads_scaled": float(len(action_heads)),
        "mu_head_weight_rms": mu_rms,
    }


def validate_deploy_state_dict(state_dict: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Enforce hard constitutional key checks on a deploy `policy_state_dict`.

    Inspects EVERY key in `state_dict` and raises `ValueError` if any forbidden substring
    (`critic`, `value_head`, `priv`, `aux`, `ema`, `search`, `oracle`, `teacher`, `price`, `sysid`)
    appears. Returns a clean detached CPU copy of all tensors with `_orig_mod.` prefixes removed.
    """
    if not isinstance(state_dict, Mapping) or len(state_dict) == 0:
        raise ValueError("Deploy policy_state_dict must be a non-empty Mapping")

    clean: dict[str, torch.Tensor] = {}
    for raw_k, val in state_dict.items():
        k = _strip_orig_mod(str(raw_k))
        lk = k.lower()
        for frag in FORBIDDEN_DEPLOY_KEY_SUBSTRINGS:
            if frag in lk:
                raise ValueError(
                    f"Constitutional deploy violation: forbidden key {k!r} "
                    f"(matched forbidden fragment {frag!r}) in policy_state_dict."
                )
        if not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for deploy key {k!r}, got {type(val).__name__}")
        clean[k] = val.detach().to(device="cpu").clone()
    return clean


def export_deploy_actor_checkpoint(
    policy: M5Policy,
    path: Union[str, Path],
    *,
    meta: Optional[dict[str, Any]] = None,
) -> Path:
    """Export a strictly deploy-only pure-neural `M5Policy` checkpoint for `AIOM5PublicController`.

    Performs hard constitutional enforcement over EVERY key in `policy_state_dict`, raising
    `ValueError` if any forbidden key (`critic`, `value_head`, `priv`, `aux`, `ema`, `search`,
    `oracle`, `teacher`, `price`, `sysid`) appears or if keys do not match a pure `M5Policy(cfg)`.

    Saves an atomic `weights_only=True`-compatible checkpoint containing both:
      - `policy_state_dict`, `cfg`, `meta` (Endgame M.5 search export contract), AND
      - `state_dict`, `config`, `obs_contract`, `model_name`, `params` (`AIOM5PublicController`
        direct loading contract via `AIOM5PublicController.from_checkpoint`).

    Args:
        policy: Pure deployable `M5Policy` (eager or `torch.compile`-wrapped).
        path: Destination checkpoint path (`.pt`).
        meta: Optional JSON/weights_only-safe metadata dictionary.

    Returns:
        Resolved `Path` written to disk.
    """
    if not isinstance(policy, nn.Module):
        raise TypeError(f"export_deploy_actor_checkpoint expects M5Policy, got {type(policy).__name__}")

    unwrapped = _unwrap_policy_module(policy)
    # Inspect EVERY key in state_dict FIRST so accidental training wrappers or tampered policies
    # immediately raise ValueError naming the forbidden key.
    clean_sd = validate_deploy_state_dict(unwrapped.state_dict())

    if not isinstance(unwrapped, M5Policy):
        raise ValueError(
            f"export_deploy_actor_checkpoint requires pure deployable M5Policy, got {type(unwrapped).__name__}"
        )

    cfg: M5Config = unwrapped.cfg
    with torch.device("meta"):
        expected_keys = set(M5Policy(cfg).state_dict().keys())
    actual_keys = set(clean_sd.keys())
    extra_keys = sorted(actual_keys - expected_keys)
    missing_keys = sorted(expected_keys - actual_keys)
    if extra_keys or missing_keys:
        raise ValueError(
            f"Deploy state_dict key mismatch against pure M5Policy(cfg): "
            f"extra={extra_keys[:8]}, missing={missing_keys[:8]}"
        )

    cfg_dict = asdict(cfg)
    clean_meta: dict[str, Any] = (
        dict(_sanitize_meta_for_weights_only(meta)) if meta is not None else {}
    )

    payload: dict[str, Any] = {
        "policy_state_dict": clean_sd,
        "state_dict": clean_sd,
        "cfg": cfg_dict,
        "config": cfg_dict,
        "obs_contract": OBS_CONTRACT_V2_VERSION,
        "model_name": m5_model_name(cfg),
        "params": m5_model_size(cfg),
        "meta": clean_meta,
    }

    out_path = Path(path).expanduser()
    _save_torch_atomic(out_path, payload)
    return out_path


__all__ = [
    "DEFAULT_SAFE_ACTION_INIT_GAIN",
    "DEFAULT_INIT_LOG_STD",
    "FORBIDDEN_DEPLOY_KEY_SUBSTRINGS",
    "apply_safe_near_zero_action_init",
    "validate_deploy_state_dict",
    "export_deploy_actor_checkpoint",
]
