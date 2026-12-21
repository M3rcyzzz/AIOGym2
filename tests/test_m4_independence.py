"""Tests for #517 pre-evaluation materialized plant/task identity & 4-tier novelty independence check.

Uses strictly synthetic dummy inventories (zero real evaluation seeds or formulas) to verify:
  1. Positive control: two distinct aliases (including tuple-vs-string dims or re-permuted slots)
     producing the same materialized plant & task are detected and suspend the independence claim.
  2. Negative control: genuinely disjoint synthetic inventories pass with 0 exact/canonical overlaps.
  3. Zero-leakage public report schema: emits only check_version, status, scope names/counts,
     overlap counts, regression-only scope names, and dynamic 4-tier novelty counts (no raw hashes/seeds).
  4. Dynamic curriculum reclassification: expanding training coverage from v43_ff to v45_ablate_10
     and v45_universal moves seen `(family, dims)` units into `new_instance_seen_shape_and_family`
     instead of mislabeling them as cross-scale generalization, while preserving `new_shape_seen_family`,
     `new_family_same_simulator`, and `independent_simulator`.
  5. Pre-evaluation integration inside `run_release_audit`: injected overlap fails blocking
     `pre_eval_independence` gate and blocks `GO`.
"""
from __future__ import annotations

import json
from pathlib import Path

import hflash
import torch

from aio.m4.bench_suite import build_parser, run_release_audit
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.independence import (
    INDEPENDENCE_CHECK_VERSION,
    ScopeInventory,
    UnitFingerprint,
    classify_unit_novelty,
    fingerprint_hflash_batch,
    run_pre_eval_independence_check,
    training_coverage_for_profile,
)


def test_517_positive_and_negative_controls_alias_and_permutation_detection() -> None:
    # Build two aliased synthetic linear batches (same materialized plant/task via string vs tuple dims)
    b_dev_alias = hflash.build(4, seed=4242, dims="12x5", family="standard_v2", device="cpu", permute_slots=True)
    b_rel_same = hflash.build(4, seed=4242, dims=(12, 5), family="standard_v2", device="cpu", permute_slots=True)
    # Same underlying plant & task with DIFFERENT slot permutation (permute_slots=False)
    b_rel_reperm = hflash.build(4, seed=4242, dims=(12, 5), family="standard_v2", device="cpu", permute_slots=False)
    # Truly disjoint synthetic batch
    b_rel_disjoint = hflash.build(4, seed=9999, dims=(12, 5), family="standard_v2", device="cpu", permute_slots=True)

    ref = [ScopeInventory(name="synthetic_dev_alias", role="dev", units=fingerprint_hflash_batch(b_dev_alias))]

    # 1. Positive control A: exact alias collision -> detected & independence claim suspended!
    rep_exact = run_pre_eval_independence_check(
        ref,
        [ScopeInventory(name="synthetic_release_alias", role="release", units=fingerprint_hflash_batch(b_rel_same))],
    )
    assert rep_exact["check_version"] == INDEPENDENCE_CHECK_VERSION
    assert rep_exact["independence_passed"] is False
    assert rep_exact["independence_claim_status"] == "SUSPENDED_OVERLAP_DETECTED"
    assert rep_exact["overlap_summary"]["reference_vs_candidate_exact_overlaps"] == 4
    assert rep_exact["overlap_summary"]["reference_vs_candidate_canonical_overlaps"] == 4
    # Public JSON must not leak raw SHA-256 hashes or seeds
    dumped = json.dumps(rep_exact)
    assert ref[0].units[0].exact_sha256 not in dumped
    assert "4242" not in dumped

    # 2. Positive control B: same physical plant/task under different slot permutation -> canonical overlap caught!
    rep_perm = run_pre_eval_independence_check(
        ref,
        [ScopeInventory(name="synthetic_release_reperm", role="release", units=fingerprint_hflash_batch(b_rel_reperm))],
    )
    assert rep_perm["independence_passed"] is False
    assert rep_perm["independence_claim_status"] == "SUSPENDED_OVERLAP_DETECTED"
    assert rep_perm["overlap_summary"]["reference_vs_candidate_exact_overlaps"] == 0
    assert rep_perm["overlap_summary"]["reference_vs_candidate_canonical_overlaps"] == 4

    # 3. Negative control: genuinely disjoint synthetic inventory -> PASS!
    rep_clean = run_pre_eval_independence_check(
        ref,
        [ScopeInventory(name="synthetic_release_disjoint", role="release", units=fingerprint_hflash_batch(b_rel_disjoint))],
        regression_scopes=[
            ScopeInventory(name="synthetic_public_regression", role="regression", units=fingerprint_hflash_batch(b_dev_alias))
        ],
    )
    assert rep_clean["independence_passed"] is True
    assert rep_clean["independence_claim_status"] == "VALID"
    assert rep_clean["overlap_summary"]["reference_vs_candidate_exact_overlaps"] == 0
    assert rep_clean["overlap_summary"]["reference_vs_candidate_canonical_overlaps"] == 0
    assert rep_clean["overlap_summary"]["regression_vs_candidate_canonical_overlaps"] == 0
    assert rep_clean["regression_only_scopes"] == ["synthetic_public_regression"]


def test_517_dynamic_4tier_novelty_reclassification_on_curriculum_expansion() -> None:
    u_lin_12x5 = UnitFingerprint("a1", "a1", "t1", simulator="hflash", family="linear:standard_v2", dims=(12, 5))
    u_lin_18x8 = UnitFingerprint("a2", "a2", "t2", simulator="hflash", family="linear:standard_v2", dims=(18, 8))
    u_lin_rga_12x5 = UnitFingerprint("a3", "a3", "t3", simulator="hflash", family="linear:ill_conditioned_rga", dims=(12, 5))
    u_mech_held = UnitFingerprint("a4", "a4", "t4", simulator="hflash", family="mech:fccu", dims=(12, 5))
    u_scipy = UnitFingerprint("a5", "a5", "t5", simulator="scipy_ode_external", family="ext_cstr", dims=(2, 2))

    # v43_ff: hflash mech pretrain only (ZERO hflash linear families) -> hflash linear is new_family_same_simulator,
    # NOT independent_simulator (only truly independent simulators like scipy_ode_external get independent_simulator)!
    cov_v43 = training_coverage_for_profile("v43_ff", shapes_mode="mixed")
    assert classify_unit_novelty(u_lin_12x5, cov_v43) == "new_family_same_simulator"
    assert classify_unit_novelty(u_mech_held, cov_v43) == "new_family_same_simulator"
    assert classify_unit_novelty(u_scipy, cov_v43) == "independent_simulator"

    # v45_ablate_10: trains on hflash_linear {(4,3),(8,5),(12,5),(24,10),(48,20)} excluding 3 holdout families
    cov_ab10 = training_coverage_for_profile("v45_ablate_10", shapes_mode="mixed")
    assert classify_unit_novelty(u_lin_12x5, cov_ab10) == "new_instance_seen_shape_and_family"
    assert classify_unit_novelty(u_lin_18x8, cov_ab10) == "new_shape_seen_family"
    assert classify_unit_novelty(u_lin_rga_12x5, cov_ab10) == "new_family_same_simulator"
    assert classify_unit_novelty(u_mech_held, cov_ab10) == "new_family_same_simulator"
    assert classify_unit_novelty(u_scipy, cov_ab10) == "independent_simulator"

    # v45_universal: trains on all 14 linear families across 11 shapes (4,2)..(48,20); 18x8 stays new_shape!
    cov_univ = training_coverage_for_profile("v45_universal", shapes_mode="mixed")
    assert classify_unit_novelty(u_lin_12x5, cov_univ) == "new_instance_seen_shape_and_family"
    assert classify_unit_novelty(u_lin_rga_12x5, cov_univ) == "new_instance_seen_shape_and_family"
    assert classify_unit_novelty(u_lin_18x8, cov_univ) == "new_shape_seen_family"
    assert classify_unit_novelty(u_mech_held, cov_univ) == "new_family_same_simulator"
    assert classify_unit_novelty(u_scipy, cov_univ) == "independent_simulator"

    rep = run_pre_eval_independence_check(
        [],
        [
            ScopeInventory(
                name="mixed_eval",
                role="release",
                units=(u_lin_12x5, u_lin_18x8, u_lin_rga_12x5, u_mech_held, u_scipy),
            )
        ],
        training_coverage=cov_ab10,
    )
    nb = rep["novelty_breakdown"]["total_units_by_tier"]
    assert nb == {
        "new_instance_seen_shape_and_family": 1,
        "new_shape_seen_family": 1,
        "new_family_same_simulator": 2,
        "independent_simulator": 1,
    }


def test_517_release_audit_runs_pre_eval_independence_gate_and_blocks_overlap(tmp_path: Path) -> None:
    torch.manual_seed(517)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0)
    net = DirectPolicy(cfg).eval()
    ckpt = tmp_path / "actor.pt"
    torch.save({"config": cfg.to_dict(), "policy": net.state_dict()}, ckpt)
    (tmp_path / "recipe.json").write_text(json.dumps({"mix_profile": "v45_universal", "shapes": "mixed"}), encoding="utf-8")

    # Inject a synthetic collision via internal maintainer hook -> pre_eval_independence MUST fail & block GO!
    dup_batch = hflash.build(2, seed=5171, dims=(4, 2), family="standard_v2", device="cpu", permute_slots=True)
    fps = fingerprint_hflash_batch(dup_batch)

    args = build_parser().parse_args(
        [
            "release-audit",
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(tmp_path / "audit_out"),
            "--skip-m4-eval",
            "--device",
            "cpu",
        ]
    )
    args._extra_ref_scopes = [ScopeInventory(name="synth_ref", role="dev", units=fps)]
    args._extra_cand_scopes = [ScopeInventory(name="synth_cand", role="release", units=fps)]
    rep = run_release_audit(args)

    assert rep["verdict"] == "NO_GO"
    assert rep["pre_eval_independence"]["independence_claim_status"] == "SUSPENDED_OVERLAP_DETECTED"
    assert rep["pre_eval_independence"]["novelty_breakdown"]["training_profile"] == "v45_universal"
    gate = next(g for g in rep["checklist"] if g["gate"] == "pre_eval_independence")
    assert gate["blocking"] is True and gate["status"] == "FAIL"
    assert (tmp_path / "audit_out" / "pre_eval_independence.json").is_file()

    # Verify standalone CLI parser accepts `independence-check`
    p_ic = build_parser().parse_args(["independence-check", "--mix-profile", "v45_universal"])
    assert p_ic.command == "independence-check" and p_ic.mix_profile == "v45_universal"
