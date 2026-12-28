"""AIO M.6: Clean, 100% Pure-Neural Coupled Graph-Attention APC Architecture.

Public deployment surface:
  - `M6Config`, `M6_SIZES`, `M6State`, `M6ObsTracker`, `M6Policy`
  - `extract_m6_step_features`, `export_deploy_state_dict`, `save_deploy_checkpoint`, `load_deploy_checkpoint`
  - `AIOM6PublicController`, `AIOM6ControlV1Session`, `load_m6_controller`

Training-only surface (kept strictly outside `M6Policy` and deploy checkpoints):
  - `M6AuxPhysicsHeads`, `compute_aux_physics_loss`
"""
from __future__ import annotations

from aio.m6.controller import (
    AIOM6ControlV1Session,
    AIOM6PublicController,
    M6_ADAPTER_VERSION,
    load_m6_controller,
    policy,
)
from aio.m6.model import (
    CF_M6,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M6_ARCH_VERSION,
    M6_SIZES,
    MF_M6,
    M6AuxPhysicsHeads,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    compute_aux_physics_loss,
    compute_selective_edge_bce_loss,
    export_deploy_state_dict,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_model_name,
    m6_param_count,
    save_deploy_checkpoint,
)

__all__ = [
    "AIOM6ControlV1Session",
    "AIOM6PublicController",
    "CF_M6",
    "FORBIDDEN_DEPLOY_KEY_FRAGMENTS",
    "M6AuxPhysicsHeads",
    "M6Config",
    "M6ObsTracker",
    "M6Policy",
    "M6State",
    "M6_ADAPTER_VERSION",
    "M6_ARCH_VERSION",
    "M6_SIZES",
    "MF_M6",
    "compute_aux_physics_loss",
    "compute_selective_edge_bce_loss",
    "export_deploy_state_dict",
    "extract_m6_step_features",
    "load_deploy_checkpoint",
    "load_m6_controller",
    "m6_model_name",
    "m6_param_count",
    "policy",
    "save_deploy_checkpoint",
]
