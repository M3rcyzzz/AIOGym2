"""Core Release Benchmark layer for AIO M.4 (`aio.m4.release_bench`).

Cleanly separates mandatory **Release Go/No-Go Benchmarks** from one-off historical Issue
diagnostic probes (`aio.m4.issue_probes`):

  1. Frozen 8-track `AIOGym Bench` (via `hflash.bench` + `AIOM4PublicController`)
  2. Fresh-seed Sealed Blind Audit (external SciPy ODE + unseen extreme MIMO + object isolation)
  3. Lean 6-pillar industrial suite (`EVAL_CASES` / `DEV_CASES`, strictly seed-disjoint)
  4. Gate 1.5 train/eval independence audit (`audit_train_eval_independence`)
  5. Core invariance & symmetry gates (`sign_symmetry_audit`, `cv_half_invariance_audit`, `run_handover_audit`)

Any new release evaluation MUST enter through this module rather than appending ad-hoc Issue
scripts to `eval_envs.py` or `bench_suite.py`.
"""
from __future__ import annotations

from aio.m4.bench_suite import (
    run_handover_audit,
    run_independence_check_cmd,
    run_release_audit,
    run_sign_symmetry_cmd,
    run_cv_half_invariance_audit_cmd,
)
from aio.m4.eval_envs import (
    DEV_CASE_MAP,
    DEV_CASES,
    EVAL_CASE_MAP,
    EVAL_CASES,
    EvalCase,
    audit_seed_disjointness,
    cv_half_invariance_audit,
    make_eval_env,
    sign_symmetry_audit,
)
from aio.m4.independence import (
    build_default_release_independence_inventories,
    run_pre_eval_independence_check,
    training_coverage_for_profile,
)

CORE_RELEASE_GATES: tuple[str, ...] = (
    "frozen_8track_aiogym_bench",
    "sealed_blind_audit",
    "six_pillar_industrial_eval",
    "gate_1_5_independence",
    "sign_symmetry",
    "cv_half_invariance",
    "handover_audit",
)

__all__ = [
    "CORE_RELEASE_GATES",
    "DEV_CASES",
    "DEV_CASE_MAP",
    "EVAL_CASES",
    "EVAL_CASE_MAP",
    "EvalCase",
    "audit_seed_disjointness",
    "build_default_release_independence_inventories",
    "cv_half_invariance_audit",
    "make_eval_env",
    "run_cv_half_invariance_audit_cmd",
    "run_handover_audit",
    "run_independence_check_cmd",
    "run_pre_eval_independence_check",
    "run_release_audit",
    "run_sign_symmetry_cmd",
    "sign_symmetry_audit",
    "training_coverage_for_profile",
]
