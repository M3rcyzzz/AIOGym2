"""AIO M.7 (`OmniGrow`): Function-Preserving Residual Expansion of `AIO M.2.30M.OmniPlan`.

Public deployment surface:
  - `M7Config`, `M7_SIZES`, `M7State`, `M7ObsTracker`, `M7Policy`, `OmniGrowResidualBranch`
  - `extract_m7_step_features`, `flip_mv_feat_m7`, `export_m7_deploy_state_dict`,
    `save_m7_checkpoint`, `load_m7_checkpoint`, `load_base_omniplan_into_m7`, `extract_base_cfg_from_ckpt`
  - `AIOM7PublicController`, `AIOM7ControlV1Session`, `load_m7_controller`
"""
from __future__ import annotations

from aio.m7.controller import (
    AIOM7ControlV1Session,
    AIOM7PublicController,
    M7_ADAPTER_VERSION,
    load_m7_controller,
    policy,
)
from aio.m7.model import (
    AIOM2Policy,
    CF_M7,
    DEFAULT_M7_BASE_CFG,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M7_ARCH_VERSION,
    M7_SIZES,
    MF_M7_BASE,
    MF_M7_RICH,
    M7Config,
    M7ObsTracker,
    M7Policy,
    M7State,
    OmniGrowResidualBranch,
    export_m7_deploy_state_dict,
    extract_base_cfg_from_ckpt,
    extract_m7_step_features,
    flip_mv_feat_m7,
    load_base_omniplan_into_m7,
    load_m7_checkpoint,
    m7_grow_param_count,
    m7_model_name,
    m7_param_count,
    save_m7_checkpoint,
)

__all__ = [
    "AIOM2Policy",
    "AIOM7ControlV1Session",
    "AIOM7PublicController",
    "CF_M7",
    "DEFAULT_M7_BASE_CFG",
    "FORBIDDEN_DEPLOY_KEY_FRAGMENTS",
    "M7Config",
    "M7ObsTracker",
    "M7Policy",
    "M7State",
    "M7_ADAPTER_VERSION",
    "M7_ARCH_VERSION",
    "M7_SIZES",
    "MF_M7_BASE",
    "MF_M7_RICH",
    "OmniGrowResidualBranch",
    "export_m7_deploy_state_dict",
    "extract_base_cfg_from_ckpt",
    "extract_m7_step_features",
    "flip_mv_feat_m7",
    "load_base_omniplan_into_m7",
    "load_m7_checkpoint",
    "load_m7_controller",
    "m7_grow_param_count",
    "m7_model_name",
    "m7_param_count",
    "policy",
    "save_m7_checkpoint",
]
