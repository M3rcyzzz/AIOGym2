"""Three-layer community environment API for hflash: single-plant, GPU-batched VecEnv, native DiffEnv, and wrappers."""

from hflash.envs._spaces import Box, DictSpace, EnvBase, HAS_GYMNASIUM, VectorEnvBase
from hflash.envs.native import DiffEnv, RolloutResult
from hflash.envs.single_env import ENV_ALIASES, SinglePlantEnv, make, observe_with_units, resolve_env_id
from hflash.envs.vec_env import VecEnv, make_vec
from hflash.envs.wrappers import (
    ActionSmoothWrapper,
    BlindPairingWrapper,
    DirectActingWrapper,
    FaultWrapper,
    FlatObsWrapper,
    flat_obs_dim,
    flatten_obs,
)

__all__ = [
    "ActionSmoothWrapper",
    "BlindPairingWrapper",
    "Box",
    "DictSpace",
    "DiffEnv",
    "DirectActingWrapper",
    "ENV_ALIASES",
    "EnvBase",
    "FaultWrapper",
    "FlatObsWrapper",
    "HAS_GYMNASIUM",
    "RolloutResult",
    "SinglePlantEnv",
    "VecEnv",
    "VectorEnvBase",
    "flat_obs_dim",
    "flatten_obs",
    "make",
    "make_vec",
    "observe_with_units",
    "resolve_env_id",
]
