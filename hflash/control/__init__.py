"""Reference controllers, DMC solver, teacher sidecar, Oracle NMPC, and non-causal bound for hflash."""

from hflash.control.baselines import AdaptiveMPC, Hold, SIMCPI, StaticMPC, StepTestMPC, tune_simc_pi
from hflash.control.bound import BoundResult, ClairvoyantBound
from hflash.control.dmc import (
    DEFAULT_HORIZON,
    DMCSolver,
    NominalModel,
    StepResponseModel,
    spd_solve,
    step_responses,
)
from hflash.control.oracle import ExactLinearNow, OracleNMPC, compute_frozen_oracle_anchor
from hflash.control.sidecar import LABEL_LAGS, TeacherSidecar

__all__ = [
    "AdaptiveMPC",
    "BoundResult",
    "ClairvoyantBound",
    "DEFAULT_HORIZON",
    "DMCSolver",
    "ExactLinearNow",
    "Hold",
    "LABEL_LAGS",
    "NominalModel",
    "OracleNMPC",
    "SIMCPI",
    "StaticMPC",
    "StepResponseModel",
    "StepTestMPC",
    "TeacherSidecar",
    "compute_frozen_oracle_anchor",
    "spd_solve",
    "step_responses",
    "tune_simc_pi",
]
