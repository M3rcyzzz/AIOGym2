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
    BATCH_DIGEST,
    ExactLinearNow,
    OracleNMPC,
    compute_batch_sha256,
    compute_frozen_oracle_anchor,
)
from hflash.control.sidecar import LABEL_LAGS, TeacherSidecar
from hflash.control.wired_linear import (
    compute_wired_port_trust_mask,
    linearize_wired_closed_loop_volterra,
)

__all__ = [
    "AdaptiveMPC",
    "BATCH_DIGEST",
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
    "compute_batch_sha256",
    "compute_frozen_oracle_anchor",
    "compute_wired_port_trust_mask",
    "effective_horizon",
    "effective_unit_horizons",
    "linearize_wired_closed_loop_volterra",
    "spd_solve",
    "step_responses",
]
