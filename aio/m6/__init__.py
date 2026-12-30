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
    BOX_V2_CUBIC,
    BOX_V2_LINEAR,
    BOX_V2_MAX_DELTA,
    CF_M6,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M6_ARCH_VERSION,
    M6_SIZES,
    MF_M6,
    MF_M6_V2,
    VALID_ACTION_SPACES,
    VALID_EDGE_GATE_MODES,
    VALID_EDGE_PIPE_MODES,
    VALID_OBS_VERSIONS,
    M6AuxPhysicsHeads,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    box_v2_to_slew_action,
    box_v2_to_y,
    clip_delta_box_to_bounds,
    compute_aux_physics_loss,
    compute_selective_edge_bce_loss,
    export_deploy_state_dict,
    extract_m6_clean_v2_step_features,
    extract_m6_step_features,
    flip_mv_feat_m6_v2,
    load_deploy_checkpoint,
    m6_model_name,
    m6_param_count,
    resolve_mv_box_span,
    save_deploy_checkpoint,
    slew_action_to_box_v2,
    y_to_box_v2,
)

__all__ = [
    "AIOM6ControlV1Session",
    "AIOM6PublicController",
    "BOX_V2_CUBIC",
    "BOX_V2_LINEAR",
    "BOX_V2_MAX_DELTA",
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
    "MF_M6_V2",
    "VALID_ACTION_SPACES",
    "VALID_EDGE_GATE_MODES",
    "VALID_EDGE_PIPE_MODES",
    "VALID_OBS_VERSIONS",
    "box_v2_to_slew_action",
    "box_v2_to_y",
    "clip_delta_box_to_bounds",
    "compute_aux_physics_loss",
    "compute_selective_edge_bce_loss",
    "export_deploy_state_dict",
    "extract_m6_clean_v2_step_features",
    "extract_m6_step_features",
    "flip_mv_feat_m6_v2",
    "load_deploy_checkpoint",
    "load_m6_controller",
    "m6_model_name",
    "m6_param_count",
    "policy",
    "resolve_mv_box_span",
    "save_deploy_checkpoint",
    "slew_action_to_box_v2",
    "y_to_box_v2",
]
