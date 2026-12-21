"""Lightweight Gymnasium space & base-class compatibility layer (works with or without `gymnasium`)."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:
    import gymnasium as _gym
    from gymnasium.spaces import Box as Box
    from gymnasium.spaces import Dict as DictSpace
    from gymnasium.vector import VectorEnv as VectorEnvBase

    EnvBase = _gym.Env
    HAS_GYMNASIUM = True
except ImportError:
    HAS_GYMNASIUM = False

    class Box:  # type: ignore[no-redef]
        """Minimal Gymnasium-compatible continuous Box space."""

        def __init__(
            self,
            low: float | np.ndarray,
            high: float | np.ndarray,
            shape: Optional[Sequence[int]] = None,
            dtype: Any = np.float32,
        ) -> None:
            self.dtype = np.dtype(dtype)
            if shape is None:
                low_a = np.asarray(low, dtype=self.dtype)
                high_a = np.asarray(high, dtype=self.dtype)
                self.shape = tuple(int(s) for s in np.broadcast_shapes(low_a.shape, high_a.shape))
            else:
                self.shape = tuple(int(s) for s in shape)
                low_a = np.broadcast_to(np.asarray(low, dtype=self.dtype), self.shape).copy()
                high_a = np.broadcast_to(np.asarray(high, dtype=self.dtype), self.shape).copy()
            self.low = low_a
            self.high = high_a

        def contains(self, x: Any) -> bool:
            arr = np.asarray(x)
            if tuple(arr.shape) != self.shape:
                return False
            return bool(np.all(arr >= self.low) and np.all(arr <= self.high))

        def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
            g = rng if rng is not None else np.random.default_rng()
            lo = np.where(np.isfinite(self.low), self.low, -1.0)
            hi = np.where(np.isfinite(self.high), self.high, 1.0)
            return g.uniform(lo, hi, size=self.shape).astype(self.dtype)

        def __repr__(self) -> str:
            return f"Box(shape={self.shape}, dtype={self.dtype})"

    class DictSpace:  # type: ignore[no-redef]
        """Minimal Gymnasium-compatible Dict space."""

        def __init__(self, spaces: Mapping[str, Any]) -> None:
            self.spaces: dict[str, Any] = dict(spaces)

        def __getitem__(self, key: str) -> Any:
            return self.spaces[key]

        def keys(self):
            return self.spaces.keys()

        def items(self):
            return self.spaces.items()

        def contains(self, x: Any) -> bool:
            if not isinstance(x, Mapping) or set(x.keys()) != set(self.spaces.keys()):
                return False
            return all(space.contains(x[k]) for k, space in self.spaces.items())

        def sample(self, rng: Optional[np.random.Generator] = None) -> dict[str, Any]:
            g = rng if rng is not None else np.random.default_rng()
            return {k: space.sample(g) for k, space in self.spaces.items()}

        def __repr__(self) -> str:
            return f"Dict({list(self.spaces.keys())})"

    class EnvBase:  # type: ignore[no-redef]
        """Minimal Gymnasium-compatible single-environment base class."""

        metadata: dict[str, Any] = {}
        observation_space: Any = None
        action_space: Any = None

        def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
            raise NotImplementedError

        def step(self, action: Any):
            raise NotImplementedError

        def close(self) -> None:
            pass

    class VectorEnvBase:  # type: ignore[no-redef]
        """Minimal Gymnasium-compatible vector-environment base class."""

        metadata: dict[str, Any] = {}
        num_envs: int = 1
        single_observation_space: Any = None
        single_action_space: Any = None
        observation_space: Any = None
        action_space: Any = None

        def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
            raise NotImplementedError

        def step(self, actions: Any):
            raise NotImplementedError

        def close(self) -> None:
            pass


def make_obs_dict_space(ncv: int, nmv: int, *, batch_size: Optional[int] = None) -> DictSpace:
    """Build the semantic `DictSpace` for single or batched `Obs` emitted by `observe()`."""
    lead = () if batch_size is None else (int(batch_size),)
    box = lambda *s: Box(-np.inf, np.inf, (*lead, *s), np.float32)  # noqa: E731
    return DictSpace(
        {
            "cv_value": box(ncv),
            "cv_prev": box(ncv),
            "cv_target": box(ncv),
            "cv_prev_target": box(ncv),
            "cv_lo": box(ncv),
            "cv_hi": box(ncv),
            "cv_lo_active": box(ncv),
            "cv_hi_active": box(ncv),
            "cv_band": box(ncv),
            "cv_tol": box(ncv),
            "cv_mask": box(ncv),
            "cv_is_tracked": box(ncv),
            "cv_is_zone": box(ncv),
            "cv_is_dv": box(ncv),
            "cv_known": box(ncv),
            "cv_age": box(ncv),
            "cv_priority": box(ncv),
            "cv_zone_weight": box(ncv),
            "mv_pos": box(nmv),
            "mv_prev_pos": box(nmv),
            "mv_lo": box(nmv),
            "mv_hi": box(nmv),
            "mv_slew": box(nmv),
            "mv_slew_nom": box(nmv),
            "mv_mask": box(nmv),
            "pairing": box(ncv, nmv),
            "gain_sign": box(nmv),
            "dt": box(),
        }
    )


__all__ = [
    "Box",
    "DictSpace",
    "EnvBase",
    "HAS_GYMNASIUM",
    "VectorEnvBase",
    "make_obs_dict_space",
]
