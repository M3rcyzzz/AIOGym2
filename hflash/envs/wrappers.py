"""Clean, history-free environment wrappers for hflash (`SinglePlantEnv` and `VecEnv`).

Wrappers:
  - `FlatObsWrapper`      — flattens semantic 23-key `Obs` into a clean contiguous vector (ZERO legacy dead slots)
  - `DirectActingWrapper` — maps paired negative-gain MVs into a canonical direct-acting (+1 gain sign) frame
  - `BlindPairingWrapper` — masks `pairing=0` and `gain_sign=0` (`apply_unpaired`)
  - `FaultWrapper`        — declaratively attaches a `FaultSpec` (or builder callable) on `reset()`
  - `ActionSmoothWrapper` — first-order exponential / delta-clamped action smoothing
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Union

import numpy as np
import torch

from hflash.core.types import FaultSpec, ProcessBatch
from hflash.envs._spaces import Box, EnvBase
from hflash.protocol.obs import OBS_KEYS, Obs, apply_unpaired, get_obs_profile


def _is_torch(x: Any) -> bool:
    return isinstance(x, torch.Tensor)


def flatten_obs(
    obs: Mapping[str, Any],
    *,
    batched: bool = False,
    obs_version: Optional[str] = None,
) -> tuple[Any, dict[str, slice]]:
    """Flatten a semantic `Obs` dict into a contiguous vector according to `obs_version` (#520).

    Defaults to `obs_version='v1'` (frozen 26-key `OBS_KEYS`, `16*ncv + 8*nmv + ncv*nmv + 1`)
    for byte-layout compatibility with legacy flat policies; pass `obs_version='v2'` or `'v3'`
    to preserve bound-active flags and actuator-feedback / limit-conflict fields losslessly.
    """
    profile = get_obs_profile("v1" if obs_version is None else obs_version)
    keys = profile.keys
    missing = [k for k in keys if k not in obs]
    if missing:
        raise KeyError(
            f"Observation dict is missing keys {missing} required by obs_version={profile.version!r}"
        )
    parts = []
    slices: dict[str, slice] = {}
    offset = 0
    use_torch = any(_is_torch(obs[k]) for k in keys)
    batch_n = int(obs["cv_value"].shape[0]) if batched else 1
    for k in keys:
        v = obs[k]
        if use_torch:
            t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.float32)
            if batched:
                if t.ndim == 0:
                    flat = t.reshape(1, 1).expand(batch_n, 1)
                else:
                    flat = t.reshape(t.shape[0], -1)
                width = int(flat.shape[1])
            else:
                flat = t.reshape(-1)
                width = int(flat.shape[0])
            parts.append(flat)
        else:
            a = np.asarray(v, dtype=np.float32)
            if batched:
                if a.ndim == 0:
                    flat = np.broadcast_to(a.reshape(1, 1), (batch_n, 1))
                else:
                    flat = a.reshape(a.shape[0], -1)
                width = int(flat.shape[1])
            else:
                flat = a.reshape(-1)
                width = int(flat.shape[0])
            parts.append(flat)
        slices[k] = slice(offset, offset + width)
        offset += width
    out = torch.cat(parts, dim=-1) if use_torch else np.concatenate(parts, axis=-1)
    return out, slices


def unflatten_obs(
    flat: Any,
    ncv: int,
    nmv: int,
    *,
    obs_version: str = "v1",
    batched: bool = False,
) -> dict[str, Any]:
    """Losslessly reconstruct a semantic `Obs` dict from `flatten_obs(..., obs_version=...)` (#520)."""
    profile = get_obs_profile(obs_version)
    c, m = int(ncv), int(nmv)
    expected = profile.flat_dim(c, m)
    is_t = _is_torch(flat)
    arr = flat if is_t else np.asarray(flat, dtype=np.float32)
    if arr.shape[-1] != expected:
        raise ValueError(
            f"Expected flat obs width {expected} for obs_version={profile.version!r} ({c}x{m}), got {arr.shape[-1]}"
        )
    lead = (int(arr.shape[0]),) if batched else ()
    cv_set = set(profile.cv_1d_keys)
    mv_set = set(profile.mv_1d_keys)
    out: dict[str, Any] = {}
    offset = 0
    for k in profile.keys:
        if k in cv_set:
            sl = arr[..., offset : offset + c]
            out[k] = sl.reshape(*lead, c)
            offset += c
        elif k in mv_set:
            sl = arr[..., offset : offset + m]
            out[k] = sl.reshape(*lead, m)
            offset += m
        elif k == "pairing":
            w = c * m
            sl = arr[..., offset : offset + w]
            out[k] = sl.reshape(*lead, c, m)
            offset += w
        elif k == "dt":
            sl = arr[..., offset : offset + 1]
            out[k] = sl.reshape(*lead)
            offset += 1
        else:
            raise ValueError(f"Unmapped obs key {k!r} in profile {profile.version!r}")
    return out


def flat_obs_dim(ncv: int, nmv: int, *, obs_version: str = "v1") -> int:
    """Exact width of `flatten_obs` for `(ncv, nmv)` under `obs_version` (v1 default: 16*ncv + 8*nmv + ncv*nmv + 1)."""
    return get_obs_profile(obs_version).flat_dim(ncv, nmv)


class _BaseWrapper(EnvBase):
    """Lightweight transparent wrapper forwarding attributes to `self.env`."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.observation_space = getattr(env, "observation_space", None)
        self.action_space = getattr(env, "action_space", None)
        if hasattr(env, "single_observation_space"):
            self.single_observation_space = env.single_observation_space
        if hasattr(env, "single_action_space"):
            self.single_action_space = env.single_action_space
        if hasattr(env, "num_envs"):
            self.num_envs = env.num_envs

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def close(self) -> None:
        self.env.close()


class FlatObsWrapper(_BaseWrapper):
    """Flatten semantic `Obs` dict into a contiguous Box vector locked to `obs_version` (#520)."""

    def __init__(self, env: Any, *, obs_version: Optional[str] = None) -> None:
        super().__init__(env)
        self._batched = hasattr(env, "num_envs")
        ver = str(getattr(env, "obs_version", "v1")) if obs_version is None else str(obs_version)
        self.obs_profile = get_obs_profile(ver)
        self.obs_version = self.obs_profile.version
        self.obs_capabilities = dict(self.obs_profile.capabilities)
        ncv = int(env.ncv)
        nmv = int(env.nmv)
        dim = flat_obs_dim(ncv, nmv, obs_version=self.obs_version)
        self.feature_slices: dict[str, slice] = {}
        if self._batched:
            self.single_observation_space = Box(-np.inf, np.inf, (dim,), np.float32)
            self.observation_space = Box(-np.inf, np.inf, (int(env.num_envs), dim), np.float32)
        else:
            self.observation_space = Box(-np.inf, np.inf, (dim,), np.float32)

    def _transform(self, obs: Any) -> Any:
        if isinstance(obs, Mapping):
            flat, slices = flatten_obs(obs, batched=self._batched, obs_version=self.obs_version)
            self.feature_slices = slices
            return flat
        return obs

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._transform(obs), info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._transform(obs), reward, terminated, truncated, info


class DirectActingWrapper(_BaseWrapper):
    """Transform MV actions and MV observation coordinates into a canonical direct-acting (+1 gain sign) frame.

    For every MV slot `j` with `gain_sign[..., j] < 0`:
      - Negates incoming action `a[..., j]` before passing to the underlying env;
      - Negates `mv_pos`, `mv_prev_pos`, swaps and negates `(mv_lo, mv_hi) -> (-mv_hi, -mv_lo)`,
        and sets `gain_sign[..., j] = +1`.
    MVs with `gain_sign == 0` (unpaired or `gain_reversal`) or `+1` are left untouched.
    """

    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self._sign: Any = None
        self._sign_np: Optional[np.ndarray] = None

    def _map_obs(self, obs: Any) -> Any:
        if not isinstance(obs, Mapping):
            return obs
        gs = obs["gain_sign"]
        if _is_torch(gs):
            s = torch.where(gs < 0, torch.full_like(gs, -1.0), torch.ones_like(gs))
            self._sign = s
            self._sign_np = None
            neg = gs < 0
            out = dict(obs)
            out["mv_pos"] = obs["mv_pos"] * s
            out["mv_prev_pos"] = obs["mv_prev_pos"] * s
            out["mv_lo"] = torch.where(neg, -obs["mv_hi"], obs["mv_lo"])
            out["mv_hi"] = torch.where(neg, -obs["mv_lo"], obs["mv_hi"])
            for fk in ("mv_achieved", "mv_prev_achieved", "mv_sat"):
                if fk in obs and obs[fk] is not None:
                    out[fk] = obs[fk] * s
            out["gain_sign"] = gs.abs()
            return out
        gs_a = np.asarray(gs)
        s_a = np.where(gs_a < 0, -1.0, 1.0).astype(gs_a.dtype)
        self._sign = s_a
        self._sign_np = s_a
        neg_a = gs_a < 0
        out = dict(obs)
        out["mv_pos"] = np.asarray(obs["mv_pos"]) * s_a
        out["mv_prev_pos"] = np.asarray(obs["mv_prev_pos"]) * s_a
        out["mv_lo"] = np.where(neg_a, -np.asarray(obs["mv_hi"]), np.asarray(obs["mv_lo"]))
        out["mv_hi"] = np.where(neg_a, -np.asarray(obs["mv_lo"]), np.asarray(obs["mv_hi"]))
        for fk in ("mv_achieved", "mv_prev_achieved", "mv_sat"):
            if fk in obs and obs[fk] is not None:
                out[fk] = np.asarray(obs[fk]) * s_a
        out["gain_sign"] = np.abs(gs_a)
        return out

    def _map_action(self, action: Any) -> Any:
        if self._sign is None:
            return action
        if _is_torch(action):
            s = self._sign.to(device=action.device, dtype=action.dtype) if _is_torch(self._sign) else torch.as_tensor(self._sign, device=action.device, dtype=action.dtype)
            return action * s
        if self._sign_np is None:
            self._sign_np = self._sign.detach().cpu().numpy() if _is_torch(self._sign) else np.asarray(self._sign)
        return np.asarray(action, dtype=np.float32) * self._sign_np

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._map_obs(obs), info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(self._map_action(action))
        return self._map_obs(obs), reward, terminated, truncated, info


class BlindPairingWrapper(_BaseWrapper):
    """Mask `pairing` and `gain_sign` to zero for blind-pairing evaluation and training."""

    def _mask(self, obs: Any) -> Any:
        if isinstance(obs, Mapping):
            return apply_unpaired(obs)  # type: ignore[arg-type]
        return obs

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._mask(obs), info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._mask(obs), reward, terminated, truncated, info


class FaultWrapper(_BaseWrapper):
    """Declaratively attach a `FaultSpec` (or callable `(ProcessBatch) -> FaultSpec`) on every `reset()`."""

    def __init__(self, env: Any, faults: Union[FaultSpec, Callable[[ProcessBatch], FaultSpec]]) -> None:
        super().__init__(env)
        self._faults = faults

    def _attach(self) -> None:
        base = self.env
        while hasattr(base, "env"):
            base = base.env
        batch: Optional[ProcessBatch] = getattr(base, "batch", None)
        if batch is None:
            return
        spec = self._faults(batch) if callable(self._faults) else self._faults
        base.batch = batch.with_faults(spec)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._attach()
        return obs, info

    def step(self, action: Any):
        return self.env.step(action)


class ActionSmoothWrapper(_BaseWrapper):
    """Action smoothing via exponential filter (`alpha`) and/or max per-step delta (`max_delta`)."""

    def __init__(self, env: Any, *, alpha: float = 0.3, max_delta: Optional[float] = None) -> None:
        super().__init__(env)
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.max_delta = None if max_delta is None else float(max_delta)
        self._prev: Any = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        self._prev = None
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any):
        if _is_torch(action):
            if self._prev is None:
                prev = torch.zeros_like(action)
            else:
                prev = self._prev.to(device=action.device, dtype=action.dtype)
            out = (1.0 - self.alpha) * action + self.alpha * prev
            if self.max_delta is not None:
                out = prev + (out - prev).clamp(-self.max_delta, self.max_delta)
            self._prev = out.detach()
        else:
            a = np.asarray(action, dtype=np.float32)
            prev_a = np.zeros_like(a) if self._prev is None else np.asarray(self._prev, dtype=np.float32)
            out_a = (1.0 - self.alpha) * a + self.alpha * prev_a
            if self.max_delta is not None:
                out_a = prev_a + np.clip(out_a - prev_a, -self.max_delta, self.max_delta)
            self._prev = out_a.copy()
            out = out_a
        return self.env.step(out)


__all__ = [
    "ActionSmoothWrapper",
    "BlindPairingWrapper",
    "DirectActingWrapper",
    "FaultWrapper",
    "FlatObsWrapper",
    "flat_obs_dim",
    "flatten_obs",
    "unflatten_obs",
]
