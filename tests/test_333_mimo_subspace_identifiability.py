"""Verification & falsification tests for #333 (MIMO Subspace-Mode Identifiability Harness)."""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

import hflash
from aio.belief_falsify import (
    audit_mimo_subspace_indep_exc,
    build_mimo_subspace_pair,
    run_mimo_subspace_falsification,
    sample_subspace_mode_pair,
    verify_mimo_subspace_bounds,
)
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.bench.audit import _contains_forbidden_ref


def test_333_exact_rational_witness_bounds() -> None:
    res = verify_mimo_subspace_bounds((4, 8, 12, 16, 20))
    expected_margins = {
        4: Fraction(1, 8),
        8: Fraction(7, 16),
        12: Fraction(13, 24),
        16: Fraction(19, 32),
        20: Fraction(5, 8),
    }
    for m, exp_margin in expected_margins.items():
        r = res[m]
        assert r["blind_rank"] == m - 1
        assert r["smallest_primary_margin_frac"] == exp_margin
        assert abs(r["J_blind"] - 0.5) < 1e-12
        assert abs(r["J_known"] - 0.25) < 1e-12
        assert abs(r["J_wrong"] - 1.25) < 1e-12
        assert abs(r["probe_price"] - float(Fraction(37, 320))) < 1e-12
        assert abs(r["J_paid"] - float(Fraction(117, 320))) < 1e-12
        assert abs(r["paid_margin"] - float(Fraction(43, 320))) < 1e-12


def test_333_verbatim_indep_exc_boundary_audit() -> None:
    torch.set_num_threads(1)
    rows = audit_mimo_subspace_indep_exc((4, 8, 12, 16, 20), seed=27702)
    assert len(rows) == 5
    for row in rows:
        m = row["m"]
        assert row["same_default_rga"] is (m >= 8)
        assert row["rank_blind"] == m - 1
        assert row["rank_info"] == m - 1
        assert row["blind_response_gap"] == 0.0
        assert abs(row["info_response_gap"] - (0.5 / m)) < 1e-6
        assert row["indep_exc_gap_1x"] < 2e-6
        assert row["indep_exc_gap_dual"] < 2e-6


def test_333_subspace_family_splits_and_symmetry_invariants() -> None:
    # Whole-subspace-family holdout: train and eval draw strictly disjoint canonical families
    for m in (8, 12, 20):
        train_fams = {sample_subspace_mode_pair(m, split="train", seed=33300 + s)["family_index"] for s in range(24)}
        eval_fams = {sample_subspace_mode_pair(m, split="eval", seed=33300 + s)["family_index"] for s in range(24)}
        assert train_fams and eval_fams
        assert train_fams.isdisjoint(eval_fams), f"m={m} train/eval subspace families overlap: {train_fams & eval_fams}"

    # Random axis permutation & physical sign flip preserve H+^T H+ == H-^T H-, rank-(m-1) blind invisibility, and b-separation
    for permute_axes, flip_signs in ((True, False), (False, True), (True, True)):
        spec = sample_subspace_mode_pair(12, split="eval", seed=33342, permute_axes=permute_axes, flip_signs=flip_signs)
        Hp, Hn = spec["H_pos"], spec["H_neg"]
        b, c = spec["b"], spec["c"]
        x, z = spec["blind_u"], spec["info_u"]
        if not flip_signs:
            assert float(Hp.min().item()) > 0.0 and float(Hn.min().item()) > 0.0
            assert spec["same_default_rga"] is True
        assert float((Hp.T @ Hp - Hn.T @ Hn).abs().max().item()) < 1e-12
        assert float((Hp @ b - 0.5 * b).abs().max().item()) < 1e-12
        assert float((Hn @ b + 0.5 * b).abs().max().item()) < 1e-12
        assert float((Hp @ c - 0.75 * c).abs().max().item()) < 1e-12
        assert float((Hn @ c - 0.75 * c).abs().max().item()) < 1e-12
        assert float((x @ b).abs().max().item()) < 1e-12
        assert float((z @ c).abs().max().item()) < 1e-12
        assert abs(float((z @ b).abs().max().item()) - 0.5) < 1e-12
        assert int(torch.linalg.matrix_rank(x).item()) == 11
        assert int(torch.linalg.matrix_rank(z).item()) == 11
        assert float((x @ Hp - x @ Hn).abs().max().item()) < 1e-12
        assert abs(float((z @ Hp - z @ Hn).abs().max().item()) - (0.5 / 12.0)) < 1e-12


@pytest.mark.parametrize("pole_r", [0.0, -0.45])
def test_333_hflash_causal_twin_blind_invisibility_and_info_separation(pole_r: float) -> None:
    """Verify real H-Flash ProcessBatch twins with shared causal dynamics (static & lagged):
    blind rank-(m-1) history x produces bit-identical observations across H+ and H-, while
    informative rank-(m-1) history z cleanly separates H+ vs H-."""
    torch.set_num_threads(1)
    m = 8
    bp, bn, meta = build_mimo_subspace_pair(
        m=m,
        n_units=2,
        seed=33308,
        split="eval",
        permute_axes=True,
        flip_signs=False,
        pole_r=pole_r,
        dead_steps=0.0,
        sensor_noise_std=0.0,
    )
    assert meta["same_default_rga"] is True
    assert abs(meta["separation_scale"] - (0.5 / m)) < 1e-12
    assert meta["noise_to_sep_ratio"] == 0.0

    def _replay_in_hflash(u_norm_seq: torch.Tensor) -> tuple[float, float]:
        sp, sn = hflash.reset(bp, calm=True), hflash.reset(bn, calm=True)
        max_y_diff = 0.0
        max_mv_pos_err = 0.0
        for k in range(u_norm_seq.shape[0]):
            op = hflash.observe(bp, sp, k)
            on = hflash.observe(bn, sn, k)
            max_y_diff = max(max_y_diff, float((op["cv_value"] - on["cv_value"]).abs().max().item()))
            if k > 0:
                prev_x = u_norm_seq[k - 1].float().view(1, m).expand(2, m)
                max_mv_pos_err = max(max_mv_pos_err, float((op["mv_pos"] - prev_x).abs().max().item()))
            # Map normalized step delta dx -> action in [-1, 1] relative to mv_slew = 0.5
            x_cur = u_norm_seq[k].float()
            x_prev = u_norm_seq[k - 1].float() if k > 0 else torch.zeros_like(x_cur)
            act = ((x_cur - x_prev) / 0.5).view(1, m).expand(2, m)
            sp, _ = hflash.step(bp, sp, act, k)
            sn, _ = hflash.step(bn, sn, act, k)
        # Final observation after last step
        op = hflash.observe(bp, sp, u_norm_seq.shape[0])
        on = hflash.observe(bn, sn, u_norm_seq.shape[0])
        max_y_diff = max(max_y_diff, float((op["cv_value"] - on["cv_value"]).abs().max().item()))
        return max_y_diff, max_mv_pos_err

    blind_diff, blind_pos_err = _replay_in_hflash(meta["blind_u"])
    info_diff, info_pos_err = _replay_in_hflash(meta["info_u"])
    assert blind_pos_err < 1e-5, f"Normalized mv_pos did not match x_blind: {blind_pos_err}"
    assert info_pos_err < 1e-5, f"Normalized mv_pos did not match z_info: {info_pos_err}"
    assert blind_diff < 1e-5, f"Blind rank-(m-1) history leaked H+ vs H- in H-Flash (pole_r={pole_r}): {blind_diff}"
    if pole_r == 0.0:
        assert abs(info_diff - (0.5 / m)) < 1e-4, f"Static H-Flash info separation mismatch: {info_diff} vs {0.5/m}"
    else:
        assert info_diff > 0.2 * (0.5 / m), f"Lagged H-Flash info separation collapsed: {info_diff}"


def test_333_subspace_falsification_runner_and_difficulty_axes() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(33309)
    net = AIOM3Net(
        d=32,
        n_layers=1,
        n_heads=4,
        d_pair=8,
        n_plan_iters=1,
        window=16,
        lags=(1, 2, 4),
        max_lag=4,
        use_belief=True,
        d_belief_node=16,
        d_belief_edge=8,
    ).eval()

    ctl_check = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    assert _contains_forbidden_ref(ctl_check) is None

    # 1. Clean zero-noise evaluation across all 8 modes (both 1x and dual slots)
    for dual in (False, True):
        rep = run_mimo_subspace_falsification(
            lambda d=dual: AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=d),
            m=8,
            split="eval",
            seed=33311,
            permute_axes=True,
            flip_signs=True,
            sensor_noise_std=0.0,
            readback_known=True,
            analyzer_period=0,
            swap_scope="belief",
        )
        assert set(rep["modes"].keys()) == {
            "info_real",
            "info_swapped",
            "info_cleared",
            "blind",
            "diag_only",
            "rand_budget",
            "rand_stroke_matched",
            "irrelevant_target_info",
            "irrelevant_target_blind",
        }
        assert rep["blind_obs_max_diff"] == 0.0
        assert rep["blind_world_action_diff"] < 1e-6
        assert rep["gates"]["zero_blind_leakage"] is True
        # Blind history cannot beat exact analytical lower bound J_blind = 1/2
        assert rep["modes"]["blind"]["J_mean"] >= 0.5 - 1e-5
        assert set(rep["value_decomposition"].keys()) == {
            "net_info_gain",
            "net_clear_gain",
            "wrong_history_loss",
            "worthy_probe_ceiling",
            "irrelevant_target_delta",
        }

    # 2. Separate difficulty axes: 20-MV noise vs 0.025 separation ratio, missing readback, slow clock
    rep_hard = run_mimo_subspace_falsification(
        lambda: AIOM3Controller(net, device=torch.device("cpu"), amp=False),
        m=20,
        split="canonical",
        seed=33320,
        sensor_noise_std=0.025,
        readback_known=False,
        analyzer_period=3,
        swap_scope="full",
    )
    assert rep_hard["same_default_rga"] is True
    assert abs(rep_hard["separation_scale"] - 0.025) < 1e-12
    assert abs(rep_hard["noise_to_sep_ratio"] - 1.0) < 1e-12
    assert rep_hard["readback_known"] is False
    assert rep_hard["analyzer_period"] == 3
    for mode_stats in rep_hard["modes"].values():
        assert torch.isfinite(torch.tensor(mode_stats["J_mean"]))
