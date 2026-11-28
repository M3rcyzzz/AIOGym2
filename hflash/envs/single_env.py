"""Single-plant community environment (`SinglePlantEnv` & `make`) supporting all 38 mechanistic plants and prior families.

Works cleanly both with and without `gymnasium` installed. Defaults to `units='physical'` so control
researchers and RL baselines immediately see true engineering units (Kelvin, bar, cm, mol/s) for single
mechanistic plants, while also supporting `units='normalized'` for general policies.
"""
from __future__ import annotations

from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.physics_state import PhysicsState, extract_physics_state
from hflash.core.step import detach_state, observe, reset as core_reset, step as core_step
from hflash.core.types import HORIZON, NSEG, GradConfig, ProcessBatch, SimState
from hflash.envs._spaces import Box, EnvBase, make_obs_dict_space
from hflash.envs.wrappers import flat_obs_dim, flatten_obs
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR
from hflash.plants.registry import REGISTRY, SUITES
from hflash.protocol.obs import Obs, PublicSpec

# Friendly versioned Gymnasium-style IDs covering all 38 registered mechanistic plants
ENV_ALIASES: dict[str, str] = {
    # core_suite (24 MIT)
    "QTank-v1": "qtank",
    "PH-v1": "ph",
    "VDV-v1": "vdv",
    "ExCSTR-v1": "excstr",
    "Bioreactor-v1": "bio",
    "Evaporator-v1": "evap",
    "Furnace-v1": "furnace",
    "GasNet-v1": "gasnet",
    "HEXNet-v1": "hex",
    "ColumnA-v1": "column",
    "Building-v1": "bldg",
    "Compressor-v1": "comp",
    "RSR-v1": "rsr",
    "Ammonia-v1": "amm",
    "FiredHeater-v1": "heater",
    "BSM1-v1": "bsm1",
    "BTColumn-v1": "btcol",
    "MethanolCol-v1": "meoh",
    "Debutanizer-v1": "debut",
    "Boiler-v1": "boiler",
    "WilliamsOtto-v1": "wo",
    "MMAReactor-v1": "mma",
    "Crystallizer-v1": "cryst",
    "DrumBoiler-v1": "boiler2",
    # modern_suite (8 MIT)
    "FCCU-v1": "fccu",
    "MultiDelayCol-v1": "multidelay_col",
    "FedBatchBio-v1": "fedbatch_bio",
    "DCChiller-v1": "dc_chiller",
    "PEMElectrolyzer-v1": "pem_elec",
    "HeatRxn-v1": "heat_rxn",
    "Headbox-v1": "headbox",
    "InteractingTanks-v1": "interacting_tanks",
    # contrib_suite (6 attributed industrial benchmarks)
    "TEP-v1": "tep",
    "TEP9-v1": "tep9",
    "VAM-v1": "vam",
    "GasLib-v1": "gaslib",
    "Refrigeration-v1": "refrig",
    "BadgwellHeater-v1": "badgwell",
}

_PRIOR_ALIASES: dict[str, tuple[Optional[str], Optional[str], Optional[str]]] = {
    # alias: (family, mixture, dims)
    "Standard-12x5-v2": ("standard_v2", None, "12x5"),
    "Standard-24x10-v2": ("standard_v2", None, "24x10"),
    "Standard-48x20-v2": ("standard_v2", None, "48x20"),
    "Curriculum-12x5-v2": (None, "full_curriculum", "12x5"),
    "Curriculum-24x10-v2": (None, "full_curriculum", "24x10"),
    "Curriculum-48x20-v2": (None, "full_curriculum", "48x20"),
    "BoundaryPark-12x5-v1": ("boundary_park", None, "12x5"),
    "StrongNonlinear-12x5-v1": ("strong_nonlinear", None, "12x5"),
    "LongDelayRHP-12x5-v1": ("long_delay_rhp", None, "12x5"),
    "GradeTransition-12x5-v1": ("grade_transition", None, "12x5"),
    "Turndown-12x5-v1": ("turndown", None, "12x5"),
    "PeriodicDist-12x5-v1": ("periodic_disturbance", None, "12x5"),
    "MultiFaultStress-12x5-v1": ("multi_fault_stress", None, "12x5"),
}

_LOWER_ALIASES: dict[str, str] = {k.lower(): v for k, v in ENV_ALIASES.items()}
_LOWER_PRIOR: dict[str, tuple[Optional[str], Optional[str], Optional[str]]] = {k.lower(): v for k, v in _PRIOR_ALIASES.items()}


def resolve_env_id(env_id: Union[str, Sequence[str]]) -> tuple[str, dict[str, Any]]:
    """Resolve an environment ID to `('mech' | 'prior', spec_dict)`.

    Accepts:
      - Versioned mechanistic aliases (`"ColumnA-v1"`, `"FCCU-v1"`, `"hflash/DCChiller-v1"`, ...)
      - Direct registry plant names (`"fccu"`, `"column"`, `"qtank"`, ...) or suite names (`"modern_suite"`)
      - Sequence of plant names (`("qtank", "fccu")`)
      - Prior family names (`"standard_v2"`, `"boundary_park"`, ...), mixture names (`"full_curriculum"`),
        or versioned prior aliases (`"Standard-12x5-v2"`, `"Curriculum-24x10-v2"`).
    """
    if not isinstance(env_id, str):
        return "mech", {"plants": tuple(env_id)}
    raw = env_id.strip()
    if raw.startswith("hflash/"):
        raw = raw[len("hflash/") :]
    if raw in ENV_ALIASES:
        return "mech", {"plants": (ENV_ALIASES[raw],)}
    low = raw.lower()
    if low in _LOWER_ALIASES:
        return "mech", {"plants": (_LOWER_ALIASES[low],)}
    if raw in REGISTRY:
        return "mech", {"plants": (raw,)}
    if low in REGISTRY:
        return "mech", {"plants": (low,)}
    if raw in SUITES:
        return "mech", {"plants": raw}
    if raw in _PRIOR_ALIASES:
        fam, mix, d = _PRIOR_ALIASES[raw]
        return "prior", {"family": fam, "mixture": mix, "dims": d}
    if low in _LOWER_PRIOR:
        fam, mix, d = _LOWER_PRIOR[low]
        return "prior", {"family": fam, "mixture": mix, "dims": d}
    if raw in PR.FAMILY_IDS:
        return "prior", {"family": raw, "mixture": None, "dims": None}
    if raw in PR.MIXTURES:
        return "prior", {"family": None, "mixture": raw, "dims": None}
    raise ValueError(
        f"Unknown env_id {env_id!r}. Pass a registered plant name ({len(REGISTRY)} available), "
        f"alias (e.g. 'ColumnA-v1', 'FCCU-v1', 'QTank-v1'), prior family {PR.FAMILIES}, or mixture {tuple(PR.MIXTURES)}."
    )


def observe_with_units(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    *,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
) -> Obs:
    """Observe `batch` in `normalized` or true engineering `physical` units (applying `phys_map` when present)."""
    obs = observe(batch, state, k, units=units, unpaired=unpaired)
    if units != "physical":
        return obs
    pm = batch.meta.get("phys_map")
    if pm is None:
        return obs
    cv_off = pm["cv_offset"].to(device=batch.device, dtype=obs["cv_value"].dtype)
    cv_sc = pm["cv_scale"].to(device=batch.device, dtype=obs["cv_value"].dtype)
    mv_off = pm["mv_offset"].to(device=batch.device, dtype=obs["mv_pos"].dtype)
    mv_sc = pm["mv_scale"].to(device=batch.device, dtype=obs["mv_pos"].dtype)
    if batch.row_perm is not None:
        cv_off = torch.gather(cv_off, 1, batch.row_perm)
        cv_sc = torch.gather(cv_sc, 1, batch.row_perm)
    if batch.mv_perm is not None:
        mv_off = torch.gather(mv_off, 1, batch.mv_perm)
        mv_sc = torch.gather(mv_sc, 1, batch.mv_perm)

    out = dict(obs)
    cm = obs["cv_mask"]
    known = obs["cv_known"] > 0
    zero_c = torch.zeros_like(obs["cv_value"])
    out["cv_value"] = torch.where(known, cv_off + obs["cv_value"] * cv_sc, zero_c) * cm
    out["cv_prev"] = torch.where(known, cv_off + obs["cv_prev"] * cv_sc, zero_c) * cm
    out["cv_target"] = (cv_off + obs["cv_target"] * cv_sc) * cm
    out["cv_prev_target"] = (cv_off + obs["cv_prev_target"] * cv_sc) * cm
    out["cv_lo"] = (cv_off + obs["cv_lo"] * cv_sc) * cm
    out["cv_hi"] = (cv_off + obs["cv_hi"] * cv_sc) * cm
    out["cv_band"] = (obs["cv_band"] * cv_sc) * cm

    mm = obs["mv_mask"]
    out["mv_pos"] = (mv_off + obs["mv_pos"] * mv_sc) * mm
    out["mv_prev_pos"] = (mv_off + obs["mv_prev_pos"] * mv_sc) * mm
    out["mv_lo"] = (mv_off + obs["mv_lo"] * mv_sc) * mm
    out["mv_hi"] = (mv_off + obs["mv_hi"] * mv_sc) * mm
    out["mv_slew"] = (obs["mv_slew"] * mv_sc) * mm
    return out  # type: ignore[return-value]


class SinglePlantEnv(EnvBase):
    """Single-episode Gymnasium-compatible process control environment (physical or normalized units)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_id: Union[str, ProcessBatch],
        *,
        units: Literal["normalized", "physical"] = "physical",
        seed: int = 0,
        dims: Optional[Union[str, Sequence[int]]] = None,
        obs_mode: Literal["dict", "flat"] = "dict",
        reward_mode: Literal["huber", "cost", "outside"] = "huber",
        horizon: int = HORIZON,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        nseg: int = NSEG,
        unpaired: bool = False,
        permute_slots: bool = False,
        include_contrib: bool = True,
        grad_cfg: GradConfig = GradConfig(),
        calm: bool = False,
        **builder_kwargs: Any,
    ) -> None:
        if units not in ("normalized", "physical"):
            raise ValueError(f"units must be 'normalized' or 'physical', got {units!r}")
        if obs_mode not in ("dict", "flat"):
            raise ValueError(f"obs_mode must be 'dict' or 'flat', got {obs_mode!r}")
        if reward_mode not in ("huber", "cost", "outside"):
            raise ValueError(f"reward_mode must be 'huber', 'cost', or 'outside', got {reward_mode!r}")

        self.env_id = env_id
        self.units: Literal["normalized", "physical"] = units
        self.seed = int(seed)
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.horizon = int(horizon)
        self.device = torch.device(device)
        self.dtype = dtype
        self.nseg = int(nseg)
        self.unpaired = bool(unpaired)
        self.permute_slots = bool(permute_slots)
        self.include_contrib = bool(include_contrib)
        self.grad_cfg = grad_cfg
        self.calm = bool(calm)
        self.builder_kwargs = dict(builder_kwargs)
        self._dims_req = dims

        self._fixed_batch: Optional[ProcessBatch] = env_id if isinstance(env_id, ProcessBatch) else None
        if self._fixed_batch is not None:
            if self._fixed_batch.n != 1:
                raise ValueError(f"SinglePlantEnv requires a batch of n=1, got n={self._fixed_batch.n}")
            self._kind, self._spec = "fixed", {}
            self.ncv, self.nmv = self._fixed_batch.ncv, self._fixed_batch.nmv
        else:
            self._kind, self._spec = resolve_env_id(env_id)  # type: ignore[arg-type]
            if self._kind == "mech":
                pobjs = MB.pool(self._spec["plants"], include_contrib=self.include_contrib)
                d4 = MB._auto_dims(pobjs, "compact" if dims is None else dims)
                self.ncv, self.nmv = d4[0], d4[1]
            else:
                d_use = dims if dims is not None else (self._spec.get("dims") or "12x5")
                d4 = PR.resolve_dims(d_use)
                self.ncv, self.nmv = d4[0], d4[1]

        if self.obs_mode == "flat":
            self.observation_space = Box(-np.inf, np.inf, (flat_obs_dim(self.ncv, self.nmv),), np.float32)
        else:
            self.observation_space = make_obs_dict_space(self.ncv, self.nmv, batch_size=None)
        self.action_space = Box(-1.0, 1.0, (self.nmv,), np.float32)

        self.batch: Optional[ProcessBatch] = None
        self.state: Optional[SimState] = None
        self.k: int = 0
        self._episode_count: int = 0

    def _build_batch(self, ep_seed: int) -> ProcessBatch:
        if self._fixed_batch is not None:
            return self._fixed_batch
        if self._kind == "mech":
            d_arg = "compact" if self._dims_req is None else self._dims_req
            kw = dict(self.builder_kwargs)
            kw.setdefault("canonical_order", not self.permute_slots)
            return MB.build_mech(
                1,
                seed=ep_seed,
                plants=self._spec["plants"],
                dims=d_arg,
                device=self.device,
                dtype=self.dtype,
                nseg=self.nseg,
                permute_slots=self.permute_slots,
                include_contrib=self.include_contrib,
                **kw,
            )
        d_arg = self._dims_req if self._dims_req is not None else (self._spec.get("dims") or "12x5")
        return PR.build(
            1,
            seed=ep_seed,
            dims=d_arg,
            family=self._spec.get("family"),
            mixture=self._spec.get("mixture"),
            device=self.device,
            dtype=self.dtype,
            nseg=self.nseg,
            permute_slots=self.permute_slots,
            **self.builder_kwargs,
        )

    def _format_obs(self, k_obs: int) -> Union[dict[str, np.ndarray], np.ndarray]:
        assert self.batch is not None and self.state is not None
        obs_t = observe_with_units(self.batch, self.state, k_obs, units=self.units, unpaired=self.unpaired)
        obs_np: dict[str, np.ndarray] = {}
        for key, val in obs_t.items():
            arr = val[0].detach().cpu().numpy().astype(np.float32, copy=False)
            obs_np[key] = arr
        if self.obs_mode == "flat":
            flat, _ = flatten_obs(obs_np, batched=False)
            return flat
        return obs_np

    @property
    def public_spec(self) -> PublicSpec:
        if self.batch is not None:
            return self.batch.public_spec(units=self.units, unpaired=self.unpaired, episode=0)
        from hflash.protocol.obs import make_spec

        return make_spec(self.ncv, self.nmv, units=self.units, paired=not self.unpaired)

    def physics_state(self) -> PhysicsState:
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before physics_state()")
        return extract_physics_state(self.batch, self.state, self.k)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        if seed is not None:
            self.seed = int(seed)
            self._episode_count = 0
        ep_seed = self.seed + self._episode_count
        self._episode_count += 1
        self.batch = self._build_batch(ep_seed)
        self.state = core_reset(self.batch, calm=self.calm)
        self.k = 0
        info = dict(
            k=0,
            spec=self.public_spec,
            k_first=int(self.batch.k_first[0].item()),
            mv_mask=self.batch.c["mvm"][0].detach().cpu().numpy().astype(bool),
            cv_mask=self.batch.c["rowm"][0].detach().cpu().numpy().astype(bool),
            units=self.units,
        )
        return self._format_obs(0), info

    def step(self, action: Any):
        if self.batch is None or self.state is None:
            raise RuntimeError("Call reset() before step()")
        a_t = action if isinstance(action, torch.Tensor) else torch.as_tensor(np.asarray(action, dtype=np.float32))
        if a_t.ndim == 1:
            a_t = a_t.unsqueeze(0)
        a_t = a_t.to(device=self.batch.device, dtype=self.batch.dtype).detach()

        with torch.no_grad():
            st_next, out = core_step(self.batch, self.state, a_t, self.k, grad_cfg=self.grad_cfg, calm=self.calm)

        if self.reward_mode == "huber":
            reward = float(-out.loss[0].item())
        elif self.reward_mode == "cost":
            reward = float(-out.cost[0].item())
        else:
            reward = float(-out.outside[0].sum().item())

        terminated = bool(out.fail[0].item() or out.trip[0].item())
        scored = bool(self.k >= int(self.batch.k_first[0].item()))
        self.state = detach_state(st_next)
        self.k += 1
        truncated = bool(self.k >= self.horizon)
        obs = self._format_obs(min(self.k, self.horizon - 1))
        info = dict(
            k=self.k,
            scored=scored,
            loss=float(out.loss[0].item()),
            cost=float(out.cost[0].item()),
            fail=bool(out.fail[0].item()),
            trip=bool(out.trip[0].item()),
            outside=out.outside[0].detach().cpu().numpy(),
            mv_mask=self.batch.c["mvm"][0].detach().cpu().numpy().astype(bool),
            cv_mask=self.batch.c["rowm"][0].detach().cpu().numpy().astype(bool),
        )
        return obs, reward, terminated, truncated, info


def make(
    env_id: Union[str, ProcessBatch],
    *,
    units: Literal["normalized", "physical"] = "physical",
    seed: int = 0,
    **kwargs: Any,
) -> SinglePlantEnv:
    """Create a single-plant environment by alias (`'ColumnA-v1'`, `'FCCU-v1'`, `'DCChiller-v1'`, ...) or registry name."""
    return SinglePlantEnv(env_id, units=units, seed=seed, **kwargs)


__all__ = [
    "ENV_ALIASES",
    "SinglePlantEnv",
    "make",
    "observe_with_units",
    "resolve_env_id",
]
