"""Batched GPU-accelerated vector environment (`VecEnv` & `make_vec`) under pure `torch.no_grad()`.

Supports:
  - Semantic `Obs` dict (`obs_mode='dict'`) or clean dead-slot-free flat tensor (`obs_mode='flat'`)
  - Both NumPy arrays (`tensors=False`) and zero-copy GPU/CPU PyTorch tensors (`tensors=True`)
  - Privileged ground-truth `physics_state()` for asymmetric RL critics
  - Seamless multi-window stays via `env.resume_next_window()`
  - Works cleanly with or without `gymnasium` installed.
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.physics_state import PhysicsState, extract_physics_state
from hflash.core.step import observe, reset as core_reset, resume as core_resume, step as core_step
from hflash.core.types import HORIZON, NSEG, ProcessBatch, SimState
from hflash.envs._spaces import Box, VectorEnvBase, make_obs_dict_space
from hflash.envs.single_env import resolve_env_id
from hflash.envs.wrappers import flat_obs_dim, flatten_obs
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR
from hflash.protocol.obs import DEFAULT_OBS_VERSION, PublicSpec, get_obs_profile, require_obs_capabilities


class VecEnv(VectorEnvBase):
    """Batched GPU-accelerated process control VectorEnv (`torch.no_grad()`)."""

    def __init__(
        self,
        env_id: Union[str, Sequence[str], ProcessBatch, Sequence[ProcessBatch]] = "standard_v2",
        *,
        num_envs: int = 16,
        seed: int = 0,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        tensors: bool = False,
        obs_mode: Literal["dict", "flat"] = "dict",
        obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
        require_capabilities: Sequence[str] = (),
        reward_mode: Literal["huber", "cost", "outside"] = "huber",
        units: Literal["normalized", "physical"] = "normalized",
        dims: Optional[Union[str, Sequence[int]]] = None,
        horizon: int = HORIZON,
        nseg: int = NSEG,
        unpaired: bool = False,
        permute_slots: bool = True,
        include_contrib: bool = True,
        guard_mode: Literal["adaptive", "static_guarded", "fixed"] = "adaptive",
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

        self.obs_profile = get_obs_profile(obs_version)
        require_obs_capabilities(self.obs_profile, require_capabilities)
        self.obs_version: Literal["v1", "v2", "v3"] = self.obs_profile.version
        self.obs_capabilities: dict[str, bool] = dict(self.obs_profile.capabilities)
        self.env_id = env_id
        self._fixed_windows: Optional[tuple[ProcessBatch, ...]] = None
        self._window_cursor: int = 0
        if isinstance(env_id, ProcessBatch):
            self._fixed_batch: Optional[ProcessBatch] = env_id
        elif (
            isinstance(env_id, Sequence)
            and not isinstance(env_id, (str, bytes))
            and len(env_id) > 0
            and all(isinstance(item, ProcessBatch) for item in env_id)
        ):
            self._fixed_windows = tuple(env_id)  # type: ignore[arg-type]
            self._fixed_batch = self._fixed_windows[0]
        else:
            self._fixed_batch = None

        self.num_envs = int(self._fixed_batch.n) if self._fixed_batch is not None else int(num_envs)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = dtype
        self.as_torch = bool(tensors)
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.units: Literal["normalized", "physical"] = units
        self._dims_req = dims
        self.horizon = int(horizon)
        self.nseg = int(nseg)
        self.unpaired = bool(unpaired)
        self.permute_slots = bool(permute_slots)
        self.include_contrib = bool(include_contrib)
        self.guard_mode: Literal["adaptive", "static_guarded", "fixed"] = guard_mode
        self.calm = bool(calm)
        self.autoreset = bool(autoreset)
        self.builder_kwargs = dict(builder_kwargs)

        if self._fixed_batch is not None:
            if self._fixed_windows is not None:
                self.unpaired = bool(
                    self.unpaired or any(b.meta.get("unpaired", False) for b in self._fixed_windows)
                )
            else:
                self.unpaired = bool(self.unpaired or self._fixed_batch.meta.get("unpaired", False))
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
            fdim = flat_obs_dim(self.ncv, self.nmv, obs_version=self.obs_version)
            self.single_observation_space = Box(-np.inf, np.inf, (fdim,), np.float32)
            self.observation_space = Box(-np.inf, np.inf, (self.num_envs, fdim), np.float32)
        else:
            self.single_observation_space = make_obs_dict_space(
                self.ncv, self.nmv, batch_size=None, obs_version=self.obs_version
            )
            self.observation_space = make_obs_dict_space(
                self.ncv, self.nmv, batch_size=self.num_envs, obs_version=self.obs_version
            )
        self.single_action_space = Box(-1.0, 1.0, (self.nmv,), np.float32)
        self.action_space = Box(-1.0, 1.0, (self.num_envs, self.nmv), np.float32)

        self.batch: Optional[ProcessBatch] = None
        self.state: Optional[SimState] = None
        self.k: int = 0
        self._batch_count: int = 0
        self._cached_k_first: Any = None
        self._cached_mv_mask: Any = None
        self._cached_cv_mask: Any = None

    def _build_batch(self, b_seed: int) -> ProcessBatch:
        if self._fixed_windows is not None:
            self._window_cursor = 0
            return self._fixed_windows[0].to(self.device, self.dtype)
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
            return x.detach()
        return x.detach().cpu().numpy()

    def _format_obs(self, k_obs: int) -> Any:
        assert self.batch is not None and self.state is not None
        obs_t = observe(
            self.batch,
            self.state,
            k_obs,
            units=self.units,
            unpaired=self.unpaired,
            obs_version=self.obs_version,
        )
        if self.obs_mode == "flat":
            flat, _ = flatten_obs(obs_t, batched=True, obs_version=self.obs_version)
            return self._out(flat)
        if self.as_torch:
            return {k_: v_.detach() for k_, v_ in obs_t.items()}
        return {k_: v_.detach().cpu().numpy() for k_, v_ in obs_t.items()}

    def physics_state(self) -> PhysicsState:
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before physics_state()")
        return extract_physics_state(self.batch, self.state, self.k)

    def public_spec(self, episode: int = 0) -> PublicSpec:
        if self.batch is None:
            raise RuntimeError("Call reset() before public_spec()")
        return self.batch.public_spec(units=self.units, unpaired=self.unpaired, episode=episode)

    def _public_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.batch is not None
        from hflash.protocol.obs import _gather_last

        mvm = self.batch.c["mvm"] > 0
        rowm = (self.batch.c["rowm"] * (1.0 - self.batch.c["dvr"]) if self.batch.blind else self.batch.c["rowm"]) > 0
        if self.batch.mv_perm is not None:
            mvm = _gather_last(mvm, self.batch.mv_perm)
        if self.batch.row_perm is not None:
            rowm = _gather_last(rowm, self.batch.row_perm)
        return mvm, rowm

    def _refresh_mask_cache(self) -> None:
        assert self.batch is not None
        mvm, rowm = self._public_masks()
        self._cached_k_first = self._out(self.batch.k_first)
        self._cached_mv_mask = self._out(mvm)
        self._cached_cv_mask = self._out(rowm)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        if seed is not None:
            self.seed = int(seed)
            self._batch_count = 0
        b_seed = self.seed + self._batch_count
        self._batch_count += 1
        self.batch = self._build_batch(b_seed)
        self.state = core_reset(self.batch, calm=self.calm)
        self.k = 0
        self._refresh_mask_cache()
        info = dict(
            k=0,
            k_first=self._cached_k_first,
            mv_mask=self._cached_mv_mask,
            cv_mask=self._cached_cv_mask,
            obs_version=self.obs_version,
            obs_capabilities=dict(self.obs_capabilities),
        )
        return self._format_obs(0), info

    def resume_next_window(self, *, seed: Optional[int] = None, allow_truncated: bool = False):
        """Advance seamlessly to the next `HORIZON`-step continuation window on the exact same plants.

        When constructed over a pre-compiled/fixed window sequence (`CompiledTask.make_vec()` or
        `make_vec([w0, w1])`), consumes the exact next pre-compiled window (preserving scenario
        attachments such as `SupplyCapEvent` on both native and frozen replay tasks), rejects
        unfinished transitions unless `allow_truncated=True`, and rejects advancing past the final
        prepared window (#534). Bare generative envs retain live `PR.next_window()` continuation.
        """
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before resume_next_window()")
        if self.horizon != HORIZON:
            raise ValueError(
                f"resume_next_window() requires horizon == {HORIZON} (got horizon={self.horizon}); "
                f"splicing a truncated window into a {HORIZON}-step continuation window is unsupported (#527)."
            )
        truncated_transition = bool(self.k < self.horizon)
        if self._fixed_windows is not None:
            if truncated_transition and not allow_truncated:
                raise ValueError(
                    f"Cannot resume_next_window() before completing the current compiled window "
                    f"(k={self.k} < horizon={self.horizon}); pass allow_truncated=True only for explicit "
                    "diagnostic truncation (#534)."
                )
            if self._window_cursor + 1 >= len(self._fixed_windows):
                raise ValueError(
                    f"Compiled/fixed multi-window sequence exhausted "
                    f"({self._window_cursor + 1}/{len(self._fixed_windows)} window(s) consumed); "
                    "refusing to fabricate an uncompiled window (#534)."
                )
            self._window_cursor += 1
            self.batch = self._fixed_windows[self._window_cursor].to(self.device, self.dtype)
            restarted = (self.state.fail | self.state.tripped).clone()
            self.state = core_resume(self.batch, self.state, calm=self.calm)
            self.k = 0
            self._refresh_mask_cache()
            info = dict(
                k=0,
                window=self._window_cursor,
                windows_total=len(self._fixed_windows),
                restarted=self._out(restarted),
                truncated_transition=truncated_transition,
                mv_mask=self._cached_mv_mask,
                cv_mask=self._cached_cv_mask,
            )
            return self._format_obs(0), info

        self.batch = PR.next_window(self.batch, seed=seed)
        restarted = (self.state.fail | self.state.tripped).clone()
        self.state = core_resume(self.batch, self.state, calm=self.calm)
        self.k = 0
        self._refresh_mask_cache()
        info = dict(
            k=0,
            window=self.batch.meta.get("window", 0),
            restarted=self._out(restarted),
            truncated_transition=truncated_transition,
            mv_mask=self._cached_mv_mask,
            cv_mask=self._cached_cv_mask,
        )
        return self._format_obs(0), info

    def step(self, actions: Any):
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before step()")
        if self.k >= self.horizon and self.autoreset:
            self.reset()

        a = actions if isinstance(actions, torch.Tensor) else torch.as_tensor(np.asarray(actions))
        a = a.to(device=self.batch.device, dtype=self.batch.dtype).detach()

        with torch.no_grad():
            st_next, out = core_step(self.batch, self.state, a, self.k, guard_mode=self.guard_mode, calm=self.calm)
            if self.reward_mode == "huber":
                rew = -out.loss
            elif self.reward_mode == "cost":
                rew = -out.cost
            else:
                rew = -out.outside.sum(dim=-1).to(self.batch.dtype)

        scored = self.k >= self.batch.k_first
        self.state = st_next
        self.k += 1
        terminated = st_next.fail | st_next.tripped
        truncated = torch.full((self.num_envs,), self.k >= self.horizon, dtype=torch.bool, device=self.batch.device)
        k_obs = self.k if self.k < HORIZON else (HORIZON - 1)
        obs = self._format_obs(k_obs)
        outside_pub = out.outside
        if self.batch.row_perm is not None:
            from hflash.protocol.obs import _gather_last

            outside_pub = _gather_last(outside_pub, self.batch.row_perm)
        info = dict(
            k=self.k,
            scored=self._out(scored),
            loss=self._out(out.loss),
            cost=self._out(out.cost),
            fail=self._out(st_next.fail),
            trip=self._out(st_next.tripped),
            outside=self._out(outside_pub),
            mv_mask=self._cached_mv_mask,
            cv_mask=self._cached_cv_mask,
        )
        if self.autoreset and self.k >= self.horizon:
            info["final_observation"] = obs
            obs, _ = self.reset()
        return obs, self._out(rew), self._out(terminated), self._out(truncated), info


def make_vec(
    env_id: Union[str, Sequence[str], ProcessBatch, Sequence[ProcessBatch]] = "standard_v2",
    num_envs: int = 16,
    seed: int = 0,
    device: Union[str, torch.device] = "cpu",
    tensors: bool = False,
    obs_mode: Literal["dict", "flat"] = "dict",
    reward_mode: Literal["huber", "cost", "outside"] = "huber",
    **kwargs: Any,
) -> VecEnv:
    """Create a batched GPU-accelerated `VecEnv` (`torch.no_grad()`)."""
    return VecEnv(
        env_id,
        num_envs=num_envs,
        seed=seed,
        device=device,
        tensors=tensors,
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        **kwargs,
    )


__all__ = [
    "VecEnv",
    "make_vec",
]
