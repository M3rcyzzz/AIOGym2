"""Batched GPU-accelerated differentiable vector environment (`VecEnv` & `make_vec`) with `detach_graph(mask)`.

Supports:
  - Semantic `Obs` dict (`obs_mode='dict'`) or clean dead-slot-free flat tensor (`obs_mode='flat'`)
  - Both `grad=False` (NumPy or detached PyTorch tensors) and `grad=True` (end-to-end differentiable PyTorch tensors)
  - Per-episode or full-batch truncated-BPTT graph cutting via `env.detach_graph(mask=None)`
  - Seamless multi-window stays via `env.resume_next_window()`
  - Works cleanly with or without `gymnasium` installed.
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.physics_state import PhysicsState, extract_physics_state
from hflash.core.step import detach_state, reset as core_reset, resume as core_resume, step as core_step
from hflash.core.types import HORIZON, NSEG, GradConfig, ProcessBatch, SimState
from hflash.envs._spaces import Box, VectorEnvBase, make_obs_dict_space
from hflash.envs.single_env import observe_with_units, resolve_env_id
from hflash.envs.wrappers import flat_obs_dim, flatten_obs
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR
from hflash.protocol.obs import PublicSpec


class VecEnv(VectorEnvBase):
    """Batched differentiable process control VectorEnv with native TBPTT `detach_graph(mask)`."""

    def __init__(
        self,
        env_id: Union[str, Sequence[str], ProcessBatch] = "standard_v2",
        *,
        num_envs: int = 16,
        seed: int = 0,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        grad: bool = False,
        tensors: Optional[bool] = None,
        obs_mode: Literal["dict", "flat"] = "dict",
        reward_mode: Literal["huber", "cost", "outside"] = "huber",
        units: Literal["normalized", "physical"] = "normalized",
        dims: Optional[Union[str, Sequence[int]]] = None,
        horizon: int = HORIZON,
        nseg: int = NSEG,
        unpaired: bool = False,
        permute_slots: bool = True,
        include_contrib: bool = True,
        grad_cfg: GradConfig = GradConfig(),
        calm: bool = False,
        autoreset: bool = False,
        **builder_kwargs: Any,
    ) -> None:
        if obs_mode not in ("dict", "flat"):
            raise ValueError(f"obs_mode must be 'dict' or 'flat', got {obs_mode!r}")
        if reward_mode not in ("huber", "cost", "outside"):
            raise ValueError(f"reward_mode must be 'huber', 'cost', or 'outside', got {reward_mode!r}")
        if units not in ("normalized", "physical"):
            raise ValueError(f"units must be 'normalized' or 'physical', got {units!r}")

        self.env_id = env_id
        self.num_envs = int(env_id.n) if isinstance(env_id, ProcessBatch) else int(num_envs)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = dtype
        self.grad = bool(grad)
        self.as_torch = True if (tensors is None and self.grad) else bool(tensors)
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.units: Literal["normalized", "physical"] = units
        self._dims_req = dims
        self.horizon = int(horizon)
        self.nseg = int(nseg)
        self.unpaired = bool(unpaired)
        self.permute_slots = bool(permute_slots)
        self.include_contrib = bool(include_contrib)
        self.grad_cfg = grad_cfg
        self.calm = bool(calm)
        self.autoreset = bool(autoreset)
        self.builder_kwargs = dict(builder_kwargs)

        self._fixed_batch: Optional[ProcessBatch] = env_id if isinstance(env_id, ProcessBatch) else None
        if self._fixed_batch is not None:
            self._kind, self._spec = "fixed", {}
            self.ncv, self.nmv = self._fixed_batch.ncv, self._fixed_batch.nmv
        else:
            self._kind, self._spec = resolve_env_id(env_id)
            if self._kind == "mech":
                pobjs = MB.pool(self._spec["plants"], include_contrib=self.include_contrib)
                d4 = MB._auto_dims(pobjs, dims)
                self.ncv, self.nmv = d4[0], d4[1]
            else:
                d_use = dims if dims is not None else (self._spec.get("dims") or "12x5")
                d4 = PR.resolve_dims(d_use)
                self.ncv, self.nmv = d4[0], d4[1]

        if self.obs_mode == "flat":
            fdim = flat_obs_dim(self.ncv, self.nmv)
            self.single_observation_space = Box(-np.inf, np.inf, (fdim,), np.float32)
            self.observation_space = Box(-np.inf, np.inf, (self.num_envs, fdim), np.float32)
        else:
            self.single_observation_space = make_obs_dict_space(self.ncv, self.nmv, batch_size=None)
            self.observation_space = make_obs_dict_space(self.ncv, self.nmv, batch_size=self.num_envs)
        self.single_action_space = Box(-1.0, 1.0, (self.nmv,), np.float32)
        self.action_space = Box(-1.0, 1.0, (self.num_envs, self.nmv), np.float32)

        self.batch: Optional[ProcessBatch] = None
        self.state: Optional[SimState] = None
        self.k: int = 0
        self._batch_count: int = 0

    def _build_batch(self, b_seed: int) -> ProcessBatch:
        if self._fixed_batch is not None:
            return self._fixed_batch.to(self.device, self.dtype)
        if self._kind == "mech":
            return MB.build_mech(
                self.num_envs,
                seed=b_seed,
                plants=self._spec["plants"],
                dims=self._dims_req,
                device=self.device,
                dtype=self.dtype,
                nseg=self.nseg,
                permute_slots=self.permute_slots,
                include_contrib=self.include_contrib,
                **self.builder_kwargs,
            )
        d_arg = self._dims_req if self._dims_req is not None else (self._spec.get("dims") or "12x5")
        return PR.build(
            self.num_envs,
            seed=b_seed,
            dims=d_arg,
            family=self._spec.get("family"),
            mixture=self._spec.get("mixture"),
            device=self.device,
            dtype=self.dtype,
            nseg=self.nseg,
            permute_slots=self.permute_slots,
            **self.builder_kwargs,
        )

    def _out(self, x: torch.Tensor) -> Any:
        if self.as_torch:
            return x if self.grad else x.detach()
        return x.detach().cpu().numpy()

    def _format_obs(self, k_obs: int) -> Any:
        assert self.batch is not None and self.state is not None
        obs_t = observe_with_units(self.batch, self.state, k_obs, units=self.units, unpaired=self.unpaired)
        if self.obs_mode == "flat":
            flat, _ = flatten_obs(obs_t, batched=True)
            return self._out(flat)
        if self.as_torch:
            return obs_t if self.grad else {k_: v_.detach() for k_, v_ in obs_t.items()}
        return {k_: v_.detach().cpu().numpy() for k_, v_ in obs_t.items()}

    def detach_graph(self, mask: Optional[torch.Tensor] = None) -> None:
        """Cut autograd history across the full batch (`mask=None`) or selected episodes (`mask: (B,) bool`)."""
        if self.state is not None:
            self.state = detach_state(self.state, mask=mask)

    def physics_state(self) -> PhysicsState:
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before physics_state()")
        return extract_physics_state(self.batch, self.state, self.k)

    def public_spec(self, episode: int = 0) -> PublicSpec:
        if self.batch is None:
            raise RuntimeError("Call reset() before public_spec()")
        return self.batch.public_spec(units=self.units, unpaired=self.unpaired, episode=episode)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        if seed is not None:
            self.seed = int(seed)
            self._batch_count = 0
        b_seed = self.seed + self._batch_count
        self._batch_count += 1
        self.batch = self._build_batch(b_seed)
        self.state = core_reset(self.batch, calm=self.calm)
        self.k = 0
        info = dict(
            k=0,
            k_first=self._out(self.batch.k_first),
            mv_mask=self._out(self.batch.c["mvm"] > 0),
            cv_mask=self._out(self.batch.c["rowm"] > 0),
        )
        return self._format_obs(0), info

    def resume_next_window(self, *, seed: Optional[int] = None):
        """Advance seamlessly to the next `HORIZON`-step continuation window on the exact same plants."""
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before resume_next_window()")
        self.batch = PR.next_window(self.batch, seed=seed)
        self.state = core_resume(self.batch, self.state, calm=self.calm)
        self.k = 0
        info = dict(
            k=0,
            window=self.batch.meta.get("window", 0),
            mv_mask=self._out(self.batch.c["mvm"] > 0),
            cv_mask=self._out(self.batch.c["rowm"] > 0),
        )
        return self._format_obs(0), info

    def step(self, actions: Any):
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before step()")
        if self.k >= self.horizon and self.autoreset:
            obs, info = self.reset()
            z = torch.zeros(self.num_envs, device=self.batch.device, dtype=self.batch.dtype)
            zf = torch.zeros(self.num_envs, device=self.batch.device, dtype=torch.bool)
            return obs, self._out(z), self._out(zf), self._out(zf), info

        a = actions if isinstance(actions, torch.Tensor) else torch.as_tensor(np.asarray(actions))
        a = a.to(device=self.batch.device, dtype=self.batch.dtype)
        if not self.grad:
            a = a.detach()

        with torch.set_grad_enabled(self.grad):
            st_next, out = core_step(self.batch, self.state, a, self.k, grad_cfg=self.grad_cfg, calm=self.calm)
            if self.reward_mode == "huber":
                rew = -out.loss
            elif self.reward_mode == "cost":
                rew = -out.cost
            else:
                rew = -out.outside.sum(dim=-1).to(self.batch.dtype)

        scored = self.k >= self.batch.k_first
        self.state = st_next if self.grad else detach_state(st_next)
        self.k += 1
        terminated = out.fail | out.trip
        truncated = torch.full((self.num_envs,), self.k >= self.horizon, dtype=torch.bool, device=self.batch.device)
        obs = self._format_obs(min(self.k, self.horizon - 1))
        info = dict(
            k=self.k,
            scored=self._out(scored),
            loss=self._out(out.loss.detach()),
            cost=self._out(out.cost.detach()),
            fail=self._out(out.fail),
            trip=self._out(out.trip),
            outside=self._out(out.outside),
            mv_mask=self._out(self.batch.c["mvm"] > 0),
            cv_mask=self._out(self.batch.c["rowm"] > 0),
        )
        return obs, self._out(rew), self._out(terminated), self._out(truncated), info


def make_vec(
    env_id: Union[str, Sequence[str], ProcessBatch] = "standard_v2",
    num_envs: int = 16,
    seed: int = 0,
    device: Union[str, torch.device] = "cpu",
    grad: bool = False,
    obs_mode: Literal["dict", "flat"] = "dict",
    reward_mode: Literal["huber", "cost", "outside"] = "huber",
    **kwargs: Any,
) -> VecEnv:
    """Create a batched GPU-accelerated differentiable `VecEnv`."""
    return VecEnv(
        env_id,
        num_envs=num_envs,
        seed=seed,
        device=device,
        grad=grad,
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        **kwargs,
    )


__all__ = [
    "VecEnv",
    "make_vec",
]
