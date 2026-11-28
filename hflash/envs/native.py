"""Native functional PyTorch differentiable environment (`DiffEnv`) for direct BPTT / SHAC / world-model training.

Exposes zero-overhead functional stepping (`reset`, `step`, `observe`, `detach`, `physics_state`) and
`rollout_window(policy_fn, window=64, grad_cfg=...)` for direct gradient flow through the physics kernel.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Sequence, Union

import torch

from hflash.core.physics_state import PhysicsState, extract_physics_state
from hflash.core.step import detach_state, reset as core_reset, resume as core_resume, step as core_step
from hflash.core.types import GradConfig, ProcessBatch, SimState, StepOut
from hflash.envs.single_env import observe_with_units
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR
from hflash.protocol.obs import Obs


@dataclass
class RolloutResult:
    """Differentiable outputs of `DiffEnv.rollout_window`."""

    final_state: SimState
    final_obs: Obs
    losses: torch.Tensor       # (W, B) live differentiable Huber losses
    costs: torch.Tensor        # (W, B) live differentiable quadratic costs
    outsides: torch.Tensor     # (W, B, ncv) bool
    fails: torch.Tensor        # (W, B) bool
    trips: torch.Tensor        # (W, B) bool
    next_k: int

    @property
    def mean_loss(self) -> torch.Tensor:
        return self.losses.mean()

    @property
    def total_loss(self) -> torch.Tensor:
        return self.losses.sum()


def _call_policy(policy_fn: Callable[..., torch.Tensor], obs: Obs, k: int) -> torch.Tensor:
    try:
        sig = inspect.signature(policy_fn)
        params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        has_var = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
        if has_var or len(params) >= 2:
            return policy_fn(obs, k)
        return policy_fn(obs)
    except (ValueError, TypeError):
        return policy_fn(obs)


class DiffEnv:
    """Native functional PyTorch differentiable process environment wrapping a `ProcessBatch`."""

    def __init__(
        self,
        batch: ProcessBatch,
        *,
        units: Literal["normalized", "physical"] = "normalized",
        unpaired: bool = False,
        grad_cfg: GradConfig = GradConfig(),
    ) -> None:
        self.batch = batch
        self.units: Literal["normalized", "physical"] = units
        self.unpaired = bool(unpaired)
        self.grad_cfg = grad_cfg

    @classmethod
    def from_prior(
        cls,
        n: int,
        *,
        seed: int = 0,
        dims: Union[str, Sequence[int]] = "12x5",
        family: Optional[str] = None,
        mixture: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        units: Literal["normalized", "physical"] = "normalized",
        unpaired: bool = False,
        grad_cfg: GradConfig = GradConfig(),
        **kwargs: Any,
    ) -> "DiffEnv":
        batch = PR.build(n, seed=seed, dims=dims, family=family, mixture=mixture, device=device, dtype=dtype, **kwargs)
        return cls(batch, units=units, unpaired=unpaired, grad_cfg=grad_cfg)

    @classmethod
    def from_mech(
        cls,
        n: int,
        *,
        seed: int = 0,
        plants: Union[str, Sequence[str]] = ("qtank",),
        dims: Optional[Union[str, Sequence[int]]] = None,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        units: Literal["normalized", "physical"] = "normalized",
        unpaired: bool = False,
        grad_cfg: GradConfig = GradConfig(),
        **kwargs: Any,
    ) -> "DiffEnv":
        batch = MB.build_mech(n, seed=seed, plants=plants, dims=dims, device=device, dtype=dtype, **kwargs)
        return cls(batch, units=units, unpaired=unpaired, grad_cfg=grad_cfg)

    @property
    def n(self) -> int:
        return self.batch.n

    @property
    def ncv(self) -> int:
        return self.batch.ncv

    @property
    def nmv(self) -> int:
        return self.batch.nmv

    @property
    def device(self) -> torch.device:
        return self.batch.device

    @property
    def dtype(self) -> torch.dtype:
        return self.batch.dtype

    def reset(self, *, calm: bool = False) -> tuple[SimState, Obs]:
        st = core_reset(self.batch, calm=calm)
        return st, self.observe(st, 0)

    def observe(
        self,
        state: SimState,
        k: int,
        *,
        units: Optional[Literal["normalized", "physical"]] = None,
        unpaired: Optional[bool] = None,
    ) -> Obs:
        return observe_with_units(
            self.batch,
            state,
            k,
            units=self.units if units is None else units,
            unpaired=self.unpaired if unpaired is None else unpaired,
        )

    def step(
        self,
        state: SimState,
        action: torch.Tensor,
        k: int,
        *,
        grad_cfg: Optional[GradConfig] = None,
        calm: bool = False,
    ) -> tuple[SimState, Obs, StepOut]:
        st_next, out = core_step(self.batch, state, action, k, grad_cfg=self.grad_cfg if grad_cfg is None else grad_cfg, calm=calm)
        return st_next, self.observe(st_next, k + 1), out

    def detach(self, state: SimState, mask: Optional[torch.Tensor] = None) -> SimState:
        """Truncated-BPTT state detach across full batch (`mask=None`) or selected episodes (`mask: (B,) bool`)."""
        return detach_state(state, mask=mask)

    def physics_state(self, state: SimState, k: int) -> PhysicsState:
        return extract_physics_state(self.batch, state, k)

    def next_window(self, state: SimState, *, seed: Optional[int] = None, calm: bool = False) -> tuple["DiffEnv", SimState, Obs]:
        nb = PR.next_window(self.batch, seed=seed)
        env2 = DiffEnv(nb, units=self.units, unpaired=self.unpaired, grad_cfg=self.grad_cfg)
        st2 = core_resume(nb, state, calm=calm)
        return env2, st2, env2.observe(st2, 0)

    def rollout_window(
        self,
        policy_fn: Callable[..., torch.Tensor],
        window: int = 64,
        *,
        state: Optional[SimState] = None,
        k0: int = 0,
        grad_cfg: Optional[GradConfig] = None,
        detach_every: Optional[int] = None,
        units: Optional[Literal["normalized", "physical"]] = None,
        unpaired: Optional[bool] = None,
        calm: bool = False,
    ) -> RolloutResult:
        """Roll out `window` differentiable steps under `policy_fn(obs[, k]) -> action (B, nmv)`."""
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        gcfg = self.grad_cfg if grad_cfg is None else grad_cfg
        u_mode = self.units if units is None else units
        unp = self.unpaired if unpaired is None else unpaired

        st = core_reset(self.batch, calm=calm) if state is None else state
        obs = self.observe(st, k0, units=u_mode, unpaired=unp)
        losses, costs, outsides, fails, trips = [], [], [], [], []
        for t_i in range(window):
            k_cur = k0 + t_i
            if detach_every is not None and detach_every > 0 and t_i > 0 and (t_i % detach_every == 0):
                st = self.detach(st)
                obs = self.observe(st, k_cur, units=u_mode, unpaired=unp)
            act = _call_policy(policy_fn, obs, k_cur)
            st, out = core_step(self.batch, st, act, k_cur, grad_cfg=gcfg, calm=calm)
            obs = self.observe(st, k_cur + 1, units=u_mode, unpaired=unp)
            losses.append(out.loss)
            costs.append(out.cost)
            outsides.append(out.outside)
            fails.append(out.fail)
            trips.append(out.trip)

        return RolloutResult(
            final_state=st,
            final_obs=obs,
            losses=torch.stack(losses, dim=0),
            costs=torch.stack(costs, dim=0),
            outsides=torch.stack(outsides, dim=0),
            fails=torch.stack(fails, dim=0),
            trips=torch.stack(trips, dim=0),
            next_k=k0 + window,
        )


__all__ = [
    "DiffEnv",
    "RolloutResult",
]
