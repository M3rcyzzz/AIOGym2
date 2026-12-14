"""Regression tests for #317: exact batch-size lookup parity between exposure planning,
reporting, real `OmniPathologyEnvFactory.build_one` draws, and `--resume-mode exact` safety."""
from __future__ import annotations

import pytest
import torch

from aio.m2_env import (
    OmniPathologyEnvFactory,
    _resolve_synth_batch_size,
    compute_sampling_exposure_table,
    exposure_matched_sampling_plan,
    lookup_batch_by_size,
)


def test_317_full_192_grid_batch_and_limiting_share_parity() -> None:
    """All 192 (hardware_map x ncv=1..64) cases must agree exactly with `lookup_batch_by_size`
    (exact tiers, between adjacent tiers, missing tiers, above max tier, empty map) and hit 25% share < 1e-12."""
    hardware_maps = [
        {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 8},
        {(4, 2): 24, (24, 10): 7},
        {},
    ]
    bm = 8
    target = 0.25
    checked = 0
    for hw in hardware_maps:
        for ncv in range(1, 65):
            nmv = max(1, int(round(ncv * (5.0 / 12.0))))
            dims = (ncv, nmv)
            bs_true = lookup_batch_by_size(dims, hw, default=16)
            assert _resolve_synth_batch_size(dims, hw) == bs_true
            p, eff_mw, table = exposure_matched_sampling_plan(
                target_mech_share=target,
                size_weights=[(ncv, nmv, 1.0)],
                batch_by_size=hw,
                mech_size_shares=[(12, 5, 1.0)],
                mech_batch=bm,
            )
            assert table["E_B_synth"] == float(bs_true)
            limiting = (p * bm) / (p * bm + (1.0 - p) * bs_true)
            assert abs(limiting - target) < 1e-12
            assert abs(table["mech_instance_share"] - target) < 1e-12
            checked += 1
    assert checked == 192


def test_317_independent_build_one_actual_batch_n_parity() -> None:
    """Independently build real batches via `OmniPathologyEnvFactory.build_one` (without assuming
    planning == reporting implies factory agreement) across exact, between-tier, above-max, missing-tier,
    and empty-map configs."""
    cases = [
        # (dims, batch_by_size, expected_bs, expected_p_for_25pct_bm8)
        ((32, 14), {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 8}, 8, 0.25),
        ((16, 7), {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 8}, 24, 0.50),
        ((14, 6), {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 8}, 24, 0.50),
        ((52, 22), {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 8}, 8, 0.25),
        ((10, 4), {(4, 2): 24, (24, 10): 7}, 7, (0.25 * 7) / (0.75 * 8 + 0.25 * 7)),
        ((12, 5), {}, 16, (0.25 * 16) / (0.75 * 8 + 0.25 * 16)),
    ]
    bm = 8
    target = 0.25
    for idx, (dims, hw, exp_bs, exp_p) in enumerate(cases):
        sizes = [(dims[0], dims[1], 1.0)]
        p, eff_mw, table = exposure_matched_sampling_plan(
            target_mech_share=target,
            size_weights=sizes,
            batch_by_size=hw,
            mech_size_shares=[(12, 5, 1.0)],
            mech_batch=bm,
        )
        assert abs(p - exp_p) < 1e-12
        assert table["E_B_synth"] == float(exp_bs)

        fac = OmniPathologyEnvFactory(
            size_weights=sizes,
            batch_by_size=hw,
            mech_prob=p,
            mech_batch=bm,
            mech_size_weights=eff_mw,
            base_seed=505050 + idx * 100,
        )
        # Draw real synth & mech batches independently (forcing neither dims nor size)
        q_synth = fac.build_one(force_mech=False)
        q_mech = fac.build_one(force_mech=True)
        bs_actual = int(q_synth.batch.n)
        bm_actual = int(q_mech.batch.n)
        assert bs_actual == exp_bs
        assert bm_actual == bm
        assert float(bs_actual) == table["E_B_synth"]
        limiting = (p * bm_actual) / (p * bm_actual + (1.0 - p) * bs_actual)
        assert abs(limiting - target) < 1e-12


def test_317_canonical_six_tier_unchanged_and_noncanonical_exact_resume_blocks_silent_drift() -> None:
    """Canonical 6-tier 4/8/12/16/24/48 under 4-tier hardware keeps identical B & p; non-canonical
    32x14 changes `eff_mech_prob` (0.50 -> 0.25) and therefore changes `factory.cfg_sha256()`, so
    `--resume-mode exact` blocks silent ticket stream switching on historical checkpoints."""
    hw = {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 8}
    canonical_6 = [
        (4, 2, 0.08),
        (8, 4, 0.10),
        (12, 5, 0.24),
        (16, 7, 0.12),
        (24, 10, 0.22),
        (48, 20, 0.24),
    ]
    exp_b = {(4, 2): 48, (8, 4): 48, (12, 5): 48, (16, 7): 24, (24, 10): 24, (48, 20): 8}
    for c, m, _ in canonical_6:
        assert _resolve_synth_batch_size((c, m), hw) == exp_b[(c, m)]
    p_can, _, tbl_can = exposure_matched_sampling_plan(
        target_mech_share=0.25,
        size_weights=canonical_6,
        batch_by_size=hw,
        mech_size_shares=[(12, 5, 1.0)],
        mech_batch=8,
    )
    eb_expected = sum(w * exp_b[(c, m)] for c, m, w in canonical_6)
    assert abs(tbl_can["E_B_synth"] - eb_expected) < 1e-12
    assert abs(p_can - (0.25 * eb_expected) / (0.75 * 8.0 + 0.25 * eb_expected)) < 1e-12

    # Non-canonical 32x14 legacy checkpoint had mech_prob=0.50; fixed code computes mech_prob=0.25
    sizes_32 = [(32, 14, 1.0)]
    p_new, eff_mw_new, _ = exposure_matched_sampling_plan(
        target_mech_share=0.25,
        size_weights=sizes_32,
        batch_by_size=hw,
        mech_size_shares=[(12, 5, 1.0)],
        mech_batch=8,
    )
    assert abs(p_new - 0.25) < 1e-12
    fac_legacy = OmniPathologyEnvFactory(
        size_weights=sizes_32, batch_by_size=hw, mech_prob=0.50, mech_batch=8, mech_size_weights=[(12, 5, 1.0)], base_seed=7
    )
    fac_fixed = OmniPathologyEnvFactory(
        size_weights=sizes_32, batch_by_size=hw, mech_prob=p_new, mech_batch=8, mech_size_weights=eff_mw_new, base_seed=7
    )
    assert fac_legacy.cfg_sha256() != fac_fixed.cfg_sha256()
    # Direct reporting table also agrees with real factory B=8 on legacy mech_prob=0.50 (truthfully showing 0.50!)
    tbl_leg = compute_sampling_exposure_table(
        size_weights=sizes_32, batch_by_size=hw, mech_prob=0.50, mech_batch=8, mech_size_weights=[(12, 5, 1.0)]
    )
    assert tbl_leg["E_B_synth"] == 8.0
    assert abs(tbl_leg["mech_instance_share"] - 0.50) < 1e-12
