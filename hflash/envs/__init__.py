"""Two-layer environment API for hflash: single-plant `SinglePlantEnv`, GPU-batched `VecEnv`, and wrappers."""

from hflash.envs._spaces import Box, DictSpace, EnvBase, HAS_GYMNASIUM, VectorEnvBase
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
    unflatten_obs,
)

__all__ = [
    "ActionSmoothWrapper",
    "BlindPairingWrapper",
    "Box",
    "DictSpace",
    "DirectActingWrapper",
    "ENV_ALIASES",
    "EnvBase",
    "FaultWrapper",
    "FlatObsWrapper",
    "HAS_GYMNASIUM",
    "SinglePlantEnv",
    "VecEnv",
    "VectorEnvBase",
    "flat_obs_dim",
    "flatten_obs",
    "make",
    "make_vec",
    "observe_with_units",
    "resolve_env_id",
    "unflatten_obs",
]
