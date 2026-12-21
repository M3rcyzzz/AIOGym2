"""Historical one-off Issue diagnostic probes for AIO M.4 (`aio.m4.issue_probes`).

Groups single-issue targeted probes (`#446`, `#462`, `#472`, `#477`, `#486`, `#494`, `#502`, `#514`)
separately from the mandatory Core Release Benchmark layer (`aio.m4.release_bench`). Existing
callers importing directly from `aio.m4.eval_envs` or `aio.m4.bench_suite` remain supported for
backward compatibility; new diagnostic scripts should live as standalone probes rather than
expanding the core benchmark modules.
"""
from __future__ import annotations

from aio.m4.bench_suite import (
    run_archive_order_audit_cmd,
    run_cross_loop_audit_cmd,
    run_ff_timing_audit_cmd,
    run_horizon_truncation_audit_cmd,
    run_linear_mimo_handover_diag_cmd,
    run_order_swap_cmd,
    run_priority_allocation_audit_cmd,
    run_thermal_priority_conflict_audit_cmd,
)
from aio.m4.eval_envs import (
    archive_order_audit,
    cross_loop_audit,
    dv_phase_audit,
    feedforward_timing_audit,
    horizon_truncation_audit,
    linear_mimo_handover_diagnostic,
    order_swap_audit,
    priority_allocation_audit,
    thermal_priority_conflict_audit,
)

ISSUE_PROBE_REGISTRY: dict[str, str] = {
    "issue_446_order_swap": "order_swap_audit",
    "issue_453_dv_phase": "dv_phase_audit",
    "issue_462_ff_timing": "feedforward_timing_audit",
    "issue_472_archive_order": "archive_order_audit",
    "issue_477_cross_loop": "cross_loop_audit",
    "issue_486_priority_allocation": "priority_allocation_audit",
    "issue_494_thermal_priority_conflict": "thermal_priority_conflict_audit",
    "issue_502_linear_mimo_handover": "linear_mimo_handover_diagnostic",
    "issue_514_horizon_truncation": "horizon_truncation_audit",
}

__all__ = [
    "ISSUE_PROBE_REGISTRY",
    "archive_order_audit",
    "cross_loop_audit",
    "dv_phase_audit",
    "feedforward_timing_audit",
    "horizon_truncation_audit",
    "linear_mimo_handover_diagnostic",
    "order_swap_audit",
    "priority_allocation_audit",
    "run_archive_order_audit_cmd",
    "run_cross_loop_audit_cmd",
    "run_ff_timing_audit_cmd",
    "run_horizon_truncation_audit_cmd",
    "run_linear_mimo_handover_diag_cmd",
    "run_order_swap_cmd",
    "run_priority_allocation_audit_cmd",
    "run_thermal_priority_conflict_audit_cmd",
    "thermal_priority_conflict_audit",
]
