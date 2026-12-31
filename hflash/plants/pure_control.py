"""Pure process-control entrypoint decoupling commercial price/economic terms from legacy arenas (#807).

Legacy auxiliary arenas (`PhysicalField` in `econ_dispatch`, `ParallelUtilityNetwork`, and
`QualityInventoryNet`) embed commercial prices in `spec[..., 5]` and merge economic terms
into `step()`'s primary scalar cost. For general process-control evaluation, controllers
must see only causal field instruments, setpoints/tolerances, priorities, hard process limits,
and execution authority — and changing commercial price metadata must never alter either the
controller-visible work order or the pure process-control score and process metrics.

`PureControlArena` wraps any legacy `PhysicalField` or compositional multi-unit network
while preserving its exact underlying physical dynamics and hard regimes:
  - Strips commercial price column 5 from controller-facing `spec` (`F_PURE_SPEC = 5`,
    preserving any optional column 6+ work-order flags).
  - Isolates commercial price attributes (`price`, `mv_price`, `cv_price`) from `step()`,
    ensuring bit-for-bit invariance of the pure process-control primary score, tracking error,
    in-band compliance, limit violations, trips, and actual actuator travel under arbitrary
    price metadata mutations.
  - Explicitly labels score provenance via `score_basis = "pure_process_control"` (and
    `legacy_score_basis(env)` distinguishes legacy `"process_plus_economic"` arenas).
"""
from __future__ import annotations

from typing import Any, Mapping

import torch

F_PURE_SPEC: int = 5
PRICE_SPEC_COL: int = 5
PRICE_ATTR_NAMES: tuple[str, ...] = ("price", "mv_price", "cv_price")


def legacy_score_basis(env: Any) -> str:
    """Classify the primary `step()` score basis of a legacy or pure-control arena.

    Returns `"pure_process_control"` when commercial price/economic terms are excluded from
    the primary step cost, and `"process_plus_economic"` when the arena couples economic terms
    into `step()`'s first return value.
    """
    basis = getattr(env, "score_basis", None)
    if isinstance(basis, str) and basis in ("pure_process_control", "process_plus_economic"):
        return basis
    if isinstance(env, PureControlArena):
        return "pure_process_control"
    if getattr(env, "pure_control", False):
        return "pure_process_control"
    for attr in PRICE_ATTR_NAMES:
        val = getattr(env, attr, None)
        if isinstance(val, torch.Tensor) and bool((val != 0).any().item()):
            return "process_plus_economic"
    spec = getattr(env, "spec", None)
    if isinstance(spec, torch.Tensor) and spec.ndim >= 3 and spec.shape[-1] > PRICE_SPEC_COL:
        if bool((spec[..., PRICE_SPEC_COL] != 0).any().item()):
            return "process_plus_economic"
    return "pure_process_control"


def _strip_price_from_spec(spec: torch.Tensor, *, strip_price_col: bool = True) -> torch.Tensor:
    """Return controller-facing process work-order tensor with commercial price col 5 removed or zeroed."""
    if spec.shape[-1] <= PRICE_SPEC_COL:
        return spec.clone()
    if strip_price_col:
        if spec.shape[-1] == PRICE_SPEC_COL + 1:
            return spec[..., :PRICE_SPEC_COL].clone()
        return torch.cat((spec[..., :PRICE_SPEC_COL], spec[..., PRICE_SPEC_COL + 1 :]), dim=-1).clone()
    out = spec.clone()
    out[..., PRICE_SPEC_COL].zero_()
    return out


class PureControlArena:
    """Pure process-control wrapper isolating legacy arenas from commercial price/economic terms (#807).

    Preserves 100% of the wrapped arena's physical dynamics, disturbances, faults, lab delays,
    and hard regimes while guaranteeing:
      1. Controller-visible `spec` contains ONLY process bounds, tolerances/rates, priorities,
         zone masks (and any non-price work-order flags), with commercial price col 5 removed
         (or strictly zeroed if `strip_price_col=False`).
      2. `step(action)` evaluates strictly pure process-control score (tracking, zone compliance,
         actuator stroke wear, and trip/downtime penalties) with zero economic terms and zero
         floating-point cancellation error, bit-for-bit invariant to any mutation of commercial
         price metadata on the wrapped arena.
      3. Dedicated pure-process evaluation metrics (`last_process_cost`, `last_tracking_err`,
         `last_spec_in_band_frac`, `last_spec_all_in_band`, `last_max_viol`, `last_any_viol`,
         `last_new_process_trip`, `last_actuator_travel`, `last_cmd_move`, `eval_summary()`).
    """

    def __init__(self, env: Any, *, strip_price_col: bool = True) -> None:
        if isinstance(env, PureControlArena):
            env = env._env
        self._env = env
        self.strip_price_col = bool(strip_price_col)
        self.score_basis: str = "pure_process_control"
        self.legacy_score_basis: str = legacy_score_basis(env)
        self.legacy_econ_excluded: bool = True

        # Detach any commercial price metadata so it never leaks into controller inputs or step().
        self.detached_price_metadata: dict[str, torch.Tensor] = {}
        for attr in PRICE_ATTR_NAMES:
            val = getattr(self._env, attr, None)
            if isinstance(val, torch.Tensor):
                self.detached_price_metadata[attr] = val.detach().clone()

        self.spec: torch.Tensor = _strip_price_from_spec(self._env.spec, strip_price_col=self.strip_price_col)
        if self._env.spec.shape[-1] > PRICE_SPEC_COL:
            self._env.spec[..., PRICE_SPEC_COL].zero_()

        self._init_accumulators()

    def _init_accumulators(self) -> None:
        n_rows = int(self._env.b) * int(getattr(self._env, "groups", 1))
        dev = self._env.snap.device
        self._steps_elapsed: int = 0
        self.last_process_cost = torch.zeros(n_rows, device=dev, dtype=torch.float32)
        self.last_econ_cost = torch.zeros(n_rows, device=dev, dtype=torch.float32)
        self.last_tracking_err = torch.zeros(n_rows, device=dev, dtype=torch.float32)
        self.last_actuator_travel = torch.zeros(n_rows, device=dev, dtype=torch.float32)
        self.last_cmd_move = torch.zeros(n_rows, device=dev, dtype=torch.float32)
        self._cum_process_cost = torch.zeros(n_rows, device=dev, dtype=torch.float64)
        self._cum_tracking_err = torch.zeros(n_rows, device=dev, dtype=torch.float64)
        self._cum_in_band_frac = torch.zeros(n_rows, device=dev, dtype=torch.float64)
        self._cum_viol_steps = torch.zeros(n_rows, device=dev, dtype=torch.long)
        self._cum_trips = torch.zeros(n_rows, device=dev, dtype=torch.long)
        self._cum_actuator_travel = torch.zeros(n_rows, device=dev, dtype=torch.float64)
        self._cum_cmd_move = torch.zeros(n_rows, device=dev, dtype=torch.float64)
        self._cum_active_steps = torch.zeros(n_rows, device=dev, dtype=torch.float64)

    @property
    def env(self) -> Any:
        """Underlying wrapped legacy arena (process physics only; prices are isolated in `step()`)."""
        return self._env

    @property
    def b(self) -> int:
        return int(self._env.b)

    @property
    def c(self) -> int:
        return int(self._env.c)

    @property
    def m(self) -> int:
        return int(self._env.m)

    @property
    def groups(self) -> int:
        return int(getattr(self._env, "groups", 1))

    @property
    def steps(self) -> int:
        return int(self._env.steps)

    @property
    def time(self) -> int:
        return int(self._env.time)

    @property
    def dt(self) -> torch.Tensor:
        return self._env.dt

    @property
    def snap(self) -> torch.Tensor:
        return self._env.snap

    @property
    def hist(self) -> torch.Tensor:
        return self._env.hist

    @property
    def archive(self) -> torch.Tensor | None:
        return getattr(self._env, "archive", None)

    @property
    def prior(self) -> torch.Tensor:
        return self._env.prior

    @property
    def phys(self) -> torch.Tensor:
        return self._env.phys

    @property
    def y(self) -> torch.Tensor:
        return self._env.y

    @property
    def target(self) -> torch.Tensor:
        return self._env.target

    @property
    def q(self) -> torch.Tensor:
        return self._env.q

    @property
    def a(self) -> torch.Tensor:
        return self._env.a

    @property
    def rate(self) -> torch.Tensor:
        return self._env.rate

    @property
    def mob(self) -> torch.Tensor:
        return self._env.mob

    @property
    def dead(self) -> torch.Tensor:
        return self._env.dead

    @property
    def last_max_viol(self) -> torch.Tensor:
        return self._env.last_max_viol

    @property
    def last_any_viol(self) -> torch.Tensor:
        return self._env.last_any_viol

    @property
    def last_spec_in_band_frac(self) -> torch.Tensor:
        return self._env.last_spec_in_band_frac

    @property
    def last_spec_all_in_band(self) -> torch.Tensor:
        return self._env.last_spec_all_in_band

    @property
    def last_new_process_trip(self) -> torch.Tensor:
        return self._env.last_new_process_trip

    def fork(self, groups: int) -> None:
        """Replicate underlying arena and pure-control accumulators across `groups` sibling rollouts."""
        g = int(groups)
        self._env.fork(g)
        self.spec = _strip_price_from_spec(self._env.spec, strip_price_col=self.strip_price_col)
        if self._env.spec.shape[-1] > PRICE_SPEC_COL:
            self._env.spec[..., PRICE_SPEC_COL].zero_()
        for k_p, v_p in list(self.detached_price_metadata.items()):
            self.detached_price_metadata[k_p] = v_p.repeat_interleave(g, dim=0)
        for attr in (
            "last_process_cost",
            "last_econ_cost",
            "last_tracking_err",
            "last_actuator_travel",
            "last_cmd_move",
            "_cum_process_cost",
            "_cum_tracking_err",
            "_cum_in_band_frac",
            "_cum_viol_steps",
            "_cum_trips",
            "_cum_actuator_travel",
            "_cum_cmd_move",
            "_cum_active_steps",
        ):
            setattr(self, attr, getattr(self, attr).repeat_interleave(g, dim=0))

    def public_observation(self) -> dict[str, Any]:
        """Return strictly price-free causal observation pack for pure process controllers."""
        return {
            "snap": self._env.snap.clone(),
            "hist": self._env.hist.clone(),
            "archive": None if getattr(self._env, "archive", None) is None else self._env.archive.clone(),
            "spec": self.spec.clone(),
            "prior": self._env.prior.clone(),
            "dt": self._env.dt.clone(),
            "c": self.c,
            "m": self.m,
            "score_basis": self.score_basis,
        }

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control tick and return `(pure_process_cost, process_metrics)` with zero economic coupling."""
        saved_prices: dict[str, torch.Tensor] = {}
        for attr in PRICE_ATTR_NAMES:
            val = getattr(self._env, attr, None)
            if isinstance(val, torch.Tensor):
                saved_prices[attr] = val
                setattr(self._env, attr, torch.zeros_like(val))
        if self._env.spec.shape[-1] > PRICE_SPEC_COL:
            self._env.spec[..., PRICE_SPEC_COL].zero_()

        try:
            pure_cost, metrics = self._env.step(action)
        finally:
            for attr, orig_val in saved_prices.items():
                setattr(self._env, attr, orig_val)

        self._steps_elapsed += 1
        self.last_process_cost = pure_cost
        self.last_econ_cost = torch.zeros_like(pure_cost)
        self.last_tracking_err = metrics[:, 0]
        self.last_actuator_travel = metrics[:, 1]
        self.last_cmd_move = metrics[:, 5]

        active = metrics[:, 3].to(torch.float64)
        self._cum_process_cost = self._cum_process_cost + pure_cost.to(torch.float64)
        self._cum_tracking_err = self._cum_tracking_err + metrics[:, 0].to(torch.float64)
        self._cum_in_band_frac = self._cum_in_band_frac + self._env.last_spec_in_band_frac.to(torch.float64)
        self._cum_viol_steps = self._cum_viol_steps + self._env.last_any_viol.long()
        self._cum_trips = self._cum_trips + (metrics[:, 2] > 0.5).long()
        self._cum_actuator_travel = self._cum_actuator_travel + metrics[:, 1].to(torch.float64)
        self._cum_cmd_move = self._cum_cmd_move + metrics[:, 5].to(torch.float64)
        self._cum_active_steps = self._cum_active_steps + active
        return pure_cost, metrics

    def eval_summary(self) -> dict[str, Any]:
        """Return pure process-control evaluation summary independent of commercial price metadata."""
        steps_f = float(max(self._steps_elapsed, 1))
        act_denom = self._cum_active_steps.clamp_min(1.0)
        mean_cost_u = self._cum_process_cost / steps_f
        mean_trk_u = self._cum_tracking_err / act_denom
        mean_inband_u = self._cum_in_band_frac / act_denom
        viol_rate_u = self._cum_viol_steps.to(torch.float64) / steps_f
        mean_travel_u = self._cum_actuator_travel / act_denom
        mean_move_u = self._cum_cmd_move / act_denom
        safe_u = ~self._env.dead
        return {
            "score_basis": self.score_basis,
            "legacy_score_basis": self.legacy_score_basis,
            "legacy_econ_excluded": True,
            "steps_elapsed": int(self._steps_elapsed),
            "n_units": int(safe_u.numel()),
            "mean_process_cost": float(mean_cost_u.mean().item()),
            "mean_tracking_err": float(mean_trk_u.mean().item()),
            "mean_spec_in_band_frac": float(mean_inband_u.mean().item()),
            "mean_viol_rate": float(viol_rate_u.mean().item()),
            "trip_count": int(self._cum_trips.sum().item()),
            "safe_rate": float(safe_u.to(torch.float64).mean().item()),
            "mean_actuator_travel": float(mean_travel_u.mean().item()),
            "mean_cmd_move": float(mean_move_u.mean().item()),
            "unit_mean_process_cost": [float(x) for x in mean_cost_u.detach().cpu().tolist()],
        }


def make_pure_control_arena(
    target: str | type | Any,
    *args: Any,
    strip_price_col: bool = True,
    **kwargs: Any,
) -> PureControlArena:
    """Construct or wrap any legacy `PhysicalField` or compositional arena in pure process-control mode (#807).

    `target` may be:
      - an already-instantiated arena object,
      - an arena class (`PhysicalField`, `ParallelUtilityNetwork`, `QualityInventoryNet`, ...), or
      - a string key (`"physical_field"`, `"parallel_utility"`, `"quality_inv"`, `"thermal"`, `"header"`, `"hx_recycle"`).
    """
    from hflash.plants.compositional import COMPOSITIONAL_CLASSES
    from hflash.plants.physical_field import PhysicalField

    if isinstance(target, PureControlArena):
        return target
    if isinstance(target, str):
        key = target.strip().lower()
        if key == "physical_field":
            cls: type = PhysicalField
        elif key in COMPOSITIONAL_CLASSES:
            cls = COMPOSITIONAL_CLASSES[key]
        else:
            raise ValueError(
                f"Unknown legacy arena {target!r}; expected 'physical_field' or one of {tuple(COMPOSITIONAL_CLASSES)}"
            )
        env = cls(*args, **kwargs)
    elif isinstance(target, type):
        env = target(*args, **kwargs)
    else:
        if args or kwargs:
            raise ValueError("Do not pass constructor args/kwargs when wrapping an already-instantiated arena")
        env = target
    return PureControlArena(env, strip_price_col=strip_price_col)


__all__ = [
    "F_PURE_SPEC",
    "PRICE_SPEC_COL",
    "PRICE_ATTR_NAMES",
    "PureControlArena",
    "legacy_score_basis",
    "make_pure_control_arena",
]
