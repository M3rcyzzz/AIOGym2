"""Reference controllers, DMC solver, teacher sidecar, Oracle NMPC, and non-causal bound for hflash."""

from hflash.control.baselines import AdaptiveMPC, Hold, StaticMPC, StepTestMPC
from hflash.control.bound import BoundResult, ClairvoyantBound
from hflash.control.dmc import (
    DEFAULT_HORIZON,
    DMCSolver,
    NominalModel,
    StepResponseModel,
    effective_horizon,
    effective_unit_horizons,
    spd_solve,
    step_responses,
)
from hflash.control.oracle import (
    BATCH_DIGEST_V2,
    BATCH_DIGEST_V3,
    ExactLinearNow,
    OracleNMPC,
    batch_digest_version,
    compute_batch_sha256,
    compute_frozen_oracle_anchor,
    compute_wired_batch_sha256,
)
from hflash.control.sidecar import LABEL_LAGS, TeacherSidecar

__all__ = [
    "AdaptiveMPC",
    "BATCH_DIGEST_V2",
    "BATCH_DIGEST_V3",
    "BoundResult",
    "ClairvoyantBound",
    "DEFAULT_HORIZON",
    "DMCSolver",
    "ExactLinearNow",
    "Hold",
    "LABEL_LAGS",
    "NominalModel",
    "OracleNMPC",
    "StaticMPC",
    "StepResponseModel",
    "StepTestMPC",
    "TeacherSidecar",
    "batch_digest_version",
    "compute_batch_sha256",
    "compute_frozen_oracle_anchor",
    "compute_wired_batch_sha256",
    "effective_horizon",
    "effective_unit_horizons",
    "spd_solve",
    "step_responses",
]
