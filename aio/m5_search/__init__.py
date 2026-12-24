"""Endgame Sampled-MuZero Real-Hflash Fork Search & Iterative Self-Distillation (`aio/m5_search/`)."""
from __future__ import annotations

from aio.m5_search.belief_forks import (
    build_belief_sister_worlds,
    make_causal_eval_batch,
)
from aio.m5_search.diff_proposal import (
    DiffProposalConfig,
    DiffProposalResult,
    compute_belief_averaged_gradient,
    is_differentiable_batch,
    propose_belief_grad_candidates,
    propose_belief_grad_result,
)
from aio.m5_search.horizon_adapt import (
    DelayHorizonProfile,
    compute_causal_delay_horizon,
)
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
    sample_search_ticket,
)
from aio.m5_search.flywheel_eval import (
    compute_flywheel_verdict,
    eval_search_augmented,
    eval_student_pure_neural,
)
from aio.m5_search.fork_search import (
    ForkSearchResult,
    SearchConfig,
    propose_structured_candidates,
    search_at_fork,
)
from aio.m5_search.policy_init import (
    DEFAULT_SAFE_ACTION_INIT_GAIN,
    apply_safe_near_zero_action_init,
    export_deploy_actor_checkpoint,
)
from aio.m5_search.replay_reanalyze import (
    ChunkForwardGroup,
    PairedPersistReviseGroup,
    SearchReplayBuffer,
    SearchReplayItem,
    forward_items_chunk_with_prefix_grad,
    forward_items_paired_persist_revise,
)
from aio.m5_search.stage1_dagger import (
    M5Stage1DaggerTrainer,
    Stage1DaggerConfig,
    Stage1ReplayRing,
    Stage1Trajectory,
    train_m5_v5_stage1,
)
from aio.m5_search.teacher_bank import (
    CausalTeacherBank,
    ComputeLedger,
    FrozenOmniPlanTeacher,
    OMNIPLAN_HF_REPO_ID,
    OMNIPLAN_HF_REVISION,
    OracleM2TeacherAdapter,
    StaticMPCTeacherAdapter,
    TeacherAssignment,
    compute_art3_identifiable_mask,
    compute_obs_clean_mask,
    resolve_omniplan_snapshot_dir,
    splitmix64,
    splitmix64_float,
)
from aio.m5_search.twohot_critic import (
    M5SearchTrainWrapper,
    SymlogTwoHotValueHead,
    symexp,
    symlog,
    twohot_encode,
)

__all__ = [
    "CausalTeacherBank",
    "ChunkForwardGroup",
    "ComputeLedger",
    "PairedPersistReviseGroup",
    "DEFAULT_SAFE_ACTION_INIT_GAIN",
    "DelayHorizonProfile",
    "DiffProposalConfig",
    "DiffProposalResult",
    "ForkSearchResult",
    "FrozenOmniPlanTeacher",
    "M5SearchDistillEngine",
    "M5SearchTrainWrapper",
    "M5Stage1DaggerTrainer",
    "OMNIPLAN_HF_REPO_ID",
    "OMNIPLAN_HF_REVISION",
    "OracleM2TeacherAdapter",
    "SearchConfig",
    "SearchDistillConfig",
    "SearchReplayBuffer",
    "SearchReplayItem",
    "SearchTicket",
    "Stage1DaggerConfig",
    "Stage1ReplayRing",
    "Stage1Trajectory",
    "StaticMPCTeacherAdapter",
    "SymlogTwoHotValueHead",
    "TeacherAssignment",
    "apply_safe_near_zero_action_init",
    "build_belief_sister_worlds",
    "compute_art3_identifiable_mask",
    "compute_belief_averaged_gradient",
    "compute_causal_delay_horizon",
    "compute_flywheel_verdict",
    "compute_obs_clean_mask",
    "eval_search_augmented",
    "eval_student_pure_neural",
    "export_deploy_actor_checkpoint",
    "forward_items_chunk_with_prefix_grad",
    "forward_items_paired_persist_revise",
    "is_differentiable_batch",
    "make_causal_eval_batch",
    "propose_belief_grad_candidates",
    "propose_belief_grad_result",
    "propose_structured_candidates",
    "resolve_omniplan_snapshot_dir",
    "sample_search_ticket",
    "search_at_fork",
    "splitmix64",
    "splitmix64_float",
    "symexp",
    "symlog",
    "train_m5_v5_stage1",
    "twohot_encode",
]
