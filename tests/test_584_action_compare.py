"""Comprehensive verification suite for #584 Pillar 3B Local-Fork Action-Comparison Replay & Aux Loss.

Covers all 7 required verification gates:
  1. Exact shared prehistory + identical exogenous disturbances across forked branches
     (`max |obs_t_f[k] - obs_t_f[0]| == 0.0`), plus writable-only `auth_mask` perturbation.
  2. Fixed physical horizon `H_phys = round(horizon_phys_s / dt)` scaling (`dt=1s -> 64`, `dt=2s -> 32` for `64s`)
     and horizon isolation across heterogeneous `dt` batches.
  3. Strict lexicographic ranking (`survived > late_trip > early_trip > hard_fail`, then lower physical cost).
  4. Bias-free 4-bucket classification & retention (`perturbation_wins`, `original_wins`, `all_failed`, `tie`)
     and balanced per-bucket replay quotas (zero silent eviction of `original_wins` or `all_failed`).
  5. Diverging-action-only auxiliary preference loss (`compute_action_compare_aux_loss`):
     exact `0.0` gradient on non-diverging MVs, single-tick `t_f` evaluation only (zero trajectory imitation),
     zero variance-collapse grad, and strict `max_version_lag` staleness gating.
  6. Periodic re-judging (`rejudge_stale_samples`): exact self-rejudge parity (`0.0` flip rate),
     cross-policy continuation re-evaluation, `rejudged_version` refresh, bucket reclassification,
     accurate `rejudge_flip_rate`, and un-rejudgeable drop handling.
  7. Zero deploy leakage (neither `m5_controller.py` nor `core_v5.py` imports/references `action_compare`)
     plus zero-update audit script end-to-end verification.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import random

import pytest
import torch

from aio.m4.action_compare import (
    OUTCOME_KINDS,
    ActionComparisonReplayBuffer,
    ActionComparisonSample,
    BranchOutcome,
    compute_action_compare_aux_loss,
    compute_diverging_action_preference_loss,
    compute_fixed_physical_horizon_ticks,
    generate_local_action_comparisons,
    rank_comparison_branches,
    rejudge_stale_samples,
    summarize_comparison_samples,
)
from aio.m4.core_v5 import M5Config, M5Policy
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.plants import prior as PR
from hflash.plants.mech_builder import build_mech
from hflash.work_order import WorkOrderRecipe, compile_work_order
from scripts.eval_584_action_compare_audit import (
    AuditScenario,
    format_audit_table,
    run_action_compare_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_policy(seed: int = 11, *, refresh: int = 4) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(size="tiny", refresh=refresh, window=32, patch=8)
    pol = M5Policy(cfg)
    pol.eval()
    return pol


def _make_outcome(
    branch_idx: int,
    *,
    status: str = "survived",
    survival_ticks: int = 32,
    horizon_ticks: int = 32,
    dt: float = 1.0,
    cum_phys_cost: float = 10.0,
) -> BranchOutcome:
    s_time = float(survival_ticks) * float(dt)
    mean_c = (float(cum_phys_cost) / max(s_time, 1e-12)) if survival_ticks > 0 else 500.0
    ev_off = None if status == "survived" else int(survival_ticks)
    return BranchOutcome(
        branch_idx=branch_idx,
        status=status,  # type: ignore[arg-type]
        survival_ticks=survival_ticks,
        survival_time_s=s_time,
        horizon_ticks=horizon_ticks,
        dt=dt,
        cum_phys_cost=cum_phys_cost,
        mean_step_cost=mean_c,
        first_event_offset=ev_off,
    )


# ==============================================================================
# Gate 1: Shared Prehistory, Identical Exogenous Disturbances, Auth-Only Perturb
# ==============================================================================
def test_gate1_shared_prehistory_identical_disturbances_and_auth_only_perturb() -> None:
    pol = _make_tiny_policy(seed=101, refresh=4)
    batch = PR.build(
        3,
        seed=4201,
        dims=(12, 5, 2, 2),
        family="multi_fault_stress",
        device="cpu",
        dtype=torch.float32,
        nseg=4,
        permute_slots=True,
        quiet=False,
    )
    batch.c["dt"].fill_(2.0)
    state = hflash_reset(batch, calm=False)
    state_before_u = state.u.clone()
    state_before_y = state.y.clone()

    # Causal recorded prehistory actions (strictly pre-fork warmup; cloning happens inside Hflash!)
    g_pre = torch.Generator(device="cpu").manual_seed(77)
    pre_acts = (torch.rand((3, 12, 5), generator=g_pre) * 0.6 - 0.3).float()

    samples, diag = generate_local_action_comparisons(
        pol,
        batch,
        state,
        horizon_phys_s=32.0,
        prehistory_actions=pre_acts,
        delta=0.25,
        perturbation_mode="single_mv",
        mvs_per_unit=2,
        policy_version=3,
        created_step=15,
        store_sim_snapshot=True,
        seed=4201,
        return_diagnostics=True,
    )

    # Caller's SimState MUST NOT be mutated!
    assert torch.equal(state.u, state_before_u)
    assert torch.equal(state.y, state_before_y)

    assert len(samples) > 0
    # Exact bit-level observation equality across all sibling branches at fork tick t_f
    assert diag["max_fork_obs_diff"] == 0.0
    for s in samples:
        assert s.fork_tick == 12
        assert s.policy_version == 3
        assert s.rejudged_version == 3
        assert s.created_step == 15
        assert s.metadata["fork_obs_max_diff"] == 0.0
        assert s.sim_fork_snapshot is not None
        # Only perturbed writable MV(s) marked in diverging_mv_mask (single_mv -> exactly 1 MV!)
        assert int(s.diverging_mv_mask.sum().item()) == 1
        assert bool((s.diverging_mv_mask & (~s.auth_mask_fork)).any().item()) is False
        non_div = ~s.diverging_mv_mask
        assert (s.a_candidates[:, non_div] - s.a_orig[None, non_div]).abs().max().item() == 0.0

    # Verify identical exogenous disturbances & bit-exact stochastic noise across forked branches!
    snap = samples[0].sim_fork_snapshot
    assert snap is not None
    idx3 = torch.zeros((3,), dtype=torch.long)
    b_k = snap.batch_unit.select_units(idx3)
    st_k = snap.sim_state_fork.select_units(idx3)
    # 1. Identical observations at t_f
    o_k = hflash_observe(b_k, st_k, snap.fork_tick, units="normalized")
    assert (o_k["cv_value"] - o_k["cv_value"][0:1]).abs().max().item() == 0.0
    assert (o_k["mv_pos"] - o_k["mv_pos"][0:1]).abs().max().item() == 0.0
    # 2. Step branches 0 and 1 with IDENTICAL action, branch 2 with DIFFERENT action (calm=False stochastic!)
    a_test = torch.stack((samples[0].a_candidates[0], samples[0].a_candidates[0], samples[0].a_candidates[1]), dim=0)
    st_next = st_k
    for step_off in range(8):
        k_s = snap.fork_tick + step_off
        a_step = a_test if step_off == 0 else torch.zeros_like(a_test)
        st_next, out_s = hflash_step(b_k, st_next, a_step, k_s, calm=False, unpermute=True)
        # Branches 0 and 1 (identical actions) MUST remain bit-for-bit identical even under stochastic noise!
        assert (st_next.y[1] - st_next.y[0]).abs().max().item() == 0.0
        assert (st_next.yt[1] - st_next.yt[0]).abs().max().item() == 0.0
        assert float((out_s.loss[1] - out_s.loss[0]).abs().item()) == 0.0
        # Branch 2 (different action) STILL gets exact identical exogenous disturbances (d, ou, odr)!
        assert (st_next.d[2] - st_next.d[0]).abs().max().item() == 0.0
        assert (st_next.ou[2] - st_next.ou[0]).abs().max().item() == 0.0
        assert (st_next.odr[2] - st_next.odr[0]).abs().max().item() == 0.0

    # Verify non-writable MVs (mv_write_auth==0 via work_order OR pinned mv bounds) are NEVER perturbed!
    wo = compile_work_order(
        PR.build(2, seed=4301, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=False),
        WorkOrderRecipe(
            wiring_modes=("all_direct",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.0,
            plan_steps=32,
        ),
        seed=4301,
    )
    b_w = wo.batch
    # Explicitly revoke remote write authority on MV 0 and MV 2 from reset!
    b_w.wiring_spec.initial_remote_auth[:, 0] = False
    b_w.wiring_spec.initial_remote_auth[:, 2] = False
    st_w = hflash_reset(b_w, calm=True)
    obs_w0 = hflash_observe(b_w, st_w, 0, units="normalized")
    assert float(obs_w0["mv_write_auth"][:, 0].abs().max().item()) == 0.0
    assert float(obs_w0["mv_write_auth"][:, 2].abs().max().item()) == 0.0
    s_w = generate_local_action_comparisons(
        pol,
        b_w,
        st_w,
        horizon_phys_s=16.0,
        prehistory_steps=4,
        delta=0.25,
        mvs_per_unit=None,  # Probe ALL writable MVs!
        min_horizon_ticks=4,
        max_horizon_ticks=16,
        seed=4301,
    )
    assert len(s_w) > 0
    for s in s_w:
        assert not bool(s.auth_mask_fork[0].item())
        assert not bool(s.auth_mask_fork[2].item())
        assert not bool(s.diverging_mv_mask[0].item())
        assert not bool(s.diverging_mv_mask[2].item())
        assert float(s.a_candidates[:, 0].abs().max().item()) == 0.0
        assert float(s.a_candidates[:, 2].abs().max().item()) == 0.0


# ==============================================================================
# Gate 2: Fixed Physical Horizon H_phys Scales Cleanly With dt
# ==============================================================================
def test_gate2_fixed_physical_horizon_scales_with_dt() -> None:
    # Scalar & tensor exactness
    assert compute_fixed_physical_horizon_ticks(1.0, 64.0) == 64
    assert compute_fixed_physical_horizon_ticks(2.0, 64.0) == 32
    assert compute_fixed_physical_horizon_ticks(4.0, 64.0) == 16
    assert compute_fixed_physical_horizon_ticks(0.5, 64.0) == 128

    dt_vec = torch.tensor([1.0, 2.0, 4.0, 0.5], dtype=torch.float32)
    h_vec = compute_fixed_physical_horizon_ticks(dt_vec, 64.0)
    assert isinstance(h_vec, torch.Tensor)
    assert h_vec.tolist() == [64, 32, 16, 128]

    # End-to-end heterogeneous dt batch inside Hflash (unit 0: dt=1s -> 64 ticks; unit 1: dt=2s -> 32 ticks)
    pol = _make_tiny_policy(seed=202, refresh=4)
    batch = PR.build(2, seed=5101, dims=(12, 5, 2, 2), family="standard_v2", quiet=True)
    batch.c["dt"][0] = 1.0
    batch.c["dt"][1] = 2.0
    state = hflash_reset(batch, calm=True)

    samples, diag = generate_local_action_comparisons(
        pol,
        batch,
        state,
        horizon_phys_s=64.0,
        prehistory_steps=4,
        delta=0.20,
        mvs_per_unit=1,
        seed=5101,
        return_diagnostics=True,
    )
    assert diag["horizon_ticks_by_unit"] == [64, 32]
    by_unit = {s.metadata["unit_idx"]: s for s in samples}
    assert set(by_unit.keys()) == {0, 1}
    assert by_unit[0].horizon_ticks == 64
    assert by_unit[1].horizon_ticks == 32
    for bo in by_unit[0].branch_outcomes:
        assert bo.horizon_ticks == 64
        assert bo.dt == pytest.approx(1.0)
        if bo.survived:
            assert bo.survival_ticks == 64
            assert bo.survival_time_s == pytest.approx(64.0)
    for bo in by_unit[1].branch_outcomes:
        assert bo.horizon_ticks == 32
        assert bo.dt == pytest.approx(2.0)
        if bo.survived:
            assert bo.survival_ticks == 32
            assert bo.survival_time_s == pytest.approx(64.0)

    # Horizon isolation: unit 1 run standalone (H_max=32) MUST match unit 1 inside heterogeneous batch (H_max=64)!
    b_u1 = batch.select_units([1])
    s_u1 = generate_local_action_comparisons(
        pol,
        b_u1,
        hflash_reset(b_u1, calm=True),
        horizon_phys_s=64.0,
        prehistory_steps=4,
        delta=0.20,
        mvs_per_unit=1,
        mv_indices=[int(torch.nonzero(by_unit[1].diverging_mv_mask, as_tuple=False)[0].item())],
        seed=5101,
    )
    assert len(s_u1) == 1
    for bo_het, bo_solo in zip(by_unit[1].branch_outcomes, s_u1[0].branch_outcomes):
        assert bo_het.status == bo_solo.status
        assert bo_het.survival_ticks == bo_solo.survival_ticks
        assert bo_het.cum_phys_cost == pytest.approx(bo_solo.cum_phys_cost, rel=1e-5, abs=1e-5)


# ==============================================================================
# Gate 3 & Gate 4: Lexicographic Ranking + Bias-Free 4-Bucket Retention & Quotas
# ==============================================================================
def test_gate3_and_gate4_lexicographic_ranking_and_all_four_buckets() -> None:
    # 1. Survived with high cost strictly beats safety_trip with tiny cost!
    r_surv_vs_trip = rank_comparison_branches(
        [
            _make_outcome(0, status="safety_trip", survival_ticks=25, cum_phys_cost=0.1),
            _make_outcome(1, status="survived", survival_ticks=32, cum_phys_cost=500.0),
            _make_outcome(2, status="hard_fail", survival_ticks=30, cum_phys_cost=0.05),
        ]
    )
    assert r_surv_vs_trip.outcome_kind == "perturbation_wins"
    assert r_surv_vs_trip.ranking_tier == "survival_tier"
    assert r_surv_vs_trip.winner_idx == 1
    assert set(r_surv_vs_trip.loser_idxs) == {0, 2}
    assert r_surv_vs_trip.ordered_idxs == (1, 0, 2)

    # 2. Safety trip strictly beats hard_fail even if hard_fail survived longer!
    r_trip_vs_fail = rank_comparison_branches(
        [
            _make_outcome(0, status="hard_fail", survival_ticks=30, cum_phys_cost=1.0),
            _make_outcome(1, status="safety_trip", survival_ticks=5, cum_phys_cost=100.0),
            _make_outcome(2, status="hard_fail", survival_ticks=10, cum_phys_cost=1.0),
        ]
    )
    assert r_trip_vs_fail.outcome_kind == "all_failed"
    assert r_trip_vs_fail.ranking_tier == "survival_tier"
    assert r_trip_vs_fail.winner_idx == 1
    assert set(r_trip_vs_fail.loser_idxs) == {0, 2}
    assert r_trip_vs_fail.ordered_idxs == (1, 0, 2)

    # 3. Late safety_trip strictly beats early safety_trip (longer survival wins -> all_failed w/ survival contrast)
    r_late_vs_early = rank_comparison_branches(
        [
            _make_outcome(0, status="safety_trip", survival_ticks=10, cum_phys_cost=1.0),
            _make_outcome(1, status="safety_trip", survival_ticks=24, cum_phys_cost=50.0),
            _make_outcome(2, status="safety_trip", survival_ticks=5, cum_phys_cost=0.5),
        ]
    )
    assert r_late_vs_early.outcome_kind == "all_failed"
    assert r_late_vs_early.ranking_tier == "survival_time"
    assert r_late_vs_early.winner_idx == 1
    assert set(r_late_vs_early.loser_idxs) == {0, 2}
    assert r_late_vs_early.ordered_idxs == (1, 0, 2)

    # 4. Identically fatal all_failed -> ZERO supervised action preference!
    r_ident_fatal = rank_comparison_branches(
        [
            _make_outcome(0, status="safety_trip", survival_ticks=12, cum_phys_cost=2.0),
            _make_outcome(1, status="safety_trip", survival_ticks=12, cum_phys_cost=1.0),
            _make_outcome(2, status="safety_trip", survival_ticks=12, cum_phys_cost=3.0),
        ]
    )
    assert r_ident_fatal.outcome_kind == "all_failed"
    assert r_ident_fatal.ranking_tier == "none"
    assert r_ident_fatal.winner_idx is None
    assert r_ident_fatal.loser_idxs == ()

    # 5. Original wins (Tier 2 cost): a_0 strictly beats both +delta and -delta!
    r_orig = rank_comparison_branches(
        [
            _make_outcome(0, status="survived", survival_ticks=32, cum_phys_cost=10.0),
            _make_outcome(1, status="survived", survival_ticks=32, cum_phys_cost=12.5),
            _make_outcome(2, status="survived", survival_ticks=32, cum_phys_cost=13.0),
        ],
        tie_rel_tol=0.01,
        tie_abs_tol=1e-3,
    )
    assert r_orig.outcome_kind == "original_wins"
    assert r_orig.ranking_tier == "cost_tier"
    assert r_orig.winner_idx == 0
    assert r_orig.loser_idxs == (1, 2)

    # 6. Perturbation wins (Tier 2 cost)
    r_pert = rank_comparison_branches(
        [
            _make_outcome(0, status="survived", survival_ticks=32, cum_phys_cost=12.0),
            _make_outcome(1, status="survived", survival_ticks=32, cum_phys_cost=9.0),
            _make_outcome(2, status="survived", survival_ticks=32, cum_phys_cost=14.0),
        ],
        tie_rel_tol=0.01,
        tie_abs_tol=1e-3,
    )
    assert r_pert.outcome_kind == "perturbation_wins"
    assert r_pert.ranking_tier == "cost_tier"
    assert r_pert.winner_idx == 1
    assert set(r_pert.loser_idxs) == {0, 2}

    # 7. Noise-level tie within tie_tol -> ZERO spurious preference supervision!
    r_tie = rank_comparison_branches(
        [
            _make_outcome(0, status="survived", survival_ticks=32, cum_phys_cost=10.000),
            _make_outcome(1, status="survived", survival_ticks=32, cum_phys_cost=9.960),
            _make_outcome(2, status="survived", survival_ticks=32, cum_phys_cost=10.040),
        ],
        tie_tol=0.01,
    )
    assert r_tie.outcome_kind == "tie"
    assert r_tie.ranking_tier == "none"
    assert r_tie.winner_idx is None
    assert r_tie.loser_idxs == ()


def test_gate4_replay_buffer_balanced_quotas_never_evict_other_buckets() -> None:
    pol = _make_tiny_policy(seed=303, refresh=4)
    b = PR.build(1, seed=6001, dims=(6, 3, 1, 1), family="standard_v2", quiet=True)
    b.c["dt"].fill_(2.0)
    st = hflash_reset(b, calm=True)
    base_samples = generate_local_action_comparisons(
        pol, b, st, horizon_phys_s=16.0, prehistory_steps=2, delta=0.2, mvs_per_unit=1, store_sim_snapshot=False
    )
    assert len(base_samples) == 1
    proto = base_samples[0]

    def _clone_with_kind(kind: str, ver: int, sid_offset: int) -> ActionComparisonSample:
        s = copy.deepcopy(proto)
        s.sample_id = 10_000 + sid_offset
        s.outcome_kind = kind  # type: ignore[assignment]
        s.policy_version = ver
        s.rejudged_version = ver
        if kind == "original_wins":
            s.winner_idx = 0
            s.loser_idxs = (1, 2)
        elif kind == "perturbation_wins":
            s.winner_idx = 1
            s.loser_idxs = (0, 2)
        else:
            s.winner_idx = None
            s.loser_idxs = ()
        return s

    buf = ActionComparisonReplayBuffer(capacity=16)  # 4 per bucket
    assert buf.bucket_quotas == {k: 4 for k in OUTCOME_KINDS}

    # Add 3 original_wins, 3 all_failed, 3 tie
    for i in range(3):
        buf.add(_clone_with_kind("original_wins", ver=1, sid_offset=i))
        buf.add(_clone_with_kind("all_failed", ver=1, sid_offset=100 + i))
        buf.add(_clone_with_kind("tie", ver=1, sid_offset=200 + i))

    # Flood with 50 perturbation_wins!
    for i in range(50):
        buf.add(_clone_with_kind("perturbation_wins", ver=2, sid_offset=1000 + i))

    counts = buf.bucket_counts()
    assert counts["perturbation_wins"] == 4
    assert counts["original_wins"] == 3
    assert counts["all_failed"] == 3
    assert counts["tie"] == 3
    assert buf.total_evicted_by_kind["perturbation_wins"] == 46
    assert buf.total_evicted_by_kind["original_wins"] == 0
    assert buf.total_evicted_by_kind["all_failed"] == 0
    assert buf.total_evicted_by_kind["tie"] == 0

    # Balanced sampling draws across all 4 buckets
    drawn = buf.sample(8, balanced=True, rng=random.Random(7))
    assert len(drawn) == 8
    drawn_kinds = {s.outcome_kind for s in drawn}
    assert drawn_kinds == set(OUTCOME_KINDS)


# ==============================================================================
# Gate 5: Diverging-Action-Only Aux Loss Gradient Isolation & Staleness Gating
# ==============================================================================
def test_gate5_diverging_action_only_gradients_no_traj_imitation_and_staleness() -> None:
    # A. Direct math check: exact 0.0 gradient on non-diverging MVs, correct direction on diverging MV
    a_orig = torch.tensor([0.1, 0.2, -0.3, 0.4, -0.1], dtype=torch.float32)
    a_plus = a_orig.clone()
    a_plus[1] += 0.25
    a_minus = a_orig.clone()
    a_minus[1] -= 0.25
    a_cands = torch.stack((a_orig, a_plus, a_minus), dim=0)
    div_mask = torch.tensor([False, True, False, False, False])
    auth_mask = torch.ones((5,), dtype=torch.bool)
    std_ref = torch.full((5,), 0.25, dtype=torch.float32)

    # Case 1: perturbation_wins (+delta wins over a_orig and -delta)
    mu_p = a_orig.clone().requires_grad_(True)
    loss_p, n_p, n_ok = compute_diverging_action_preference_loss(
        mu_p, std_ref, a_cands, winner_idx=1, loser_idxs=(0, 2), diverging_mv_mask=div_mask, auth_mask=auth_mask
    )
    assert n_p == 2 and n_ok == 1  # closer to a_plus than a_minus? at a_orig it's equidistant from + and -, closer to a_orig than a_plus
    loss_p.backward()
    assert mu_p.grad is not None
    # Non-diverging MVs MUST have exact 0.0 gradient!
    for m_non in (0, 2, 3, 4):
        assert float(mu_p.grad[m_non].item()) == 0.0
    # Gradient descent (-grad) MUST push MV 1 strictly toward +delta (> 0)!
    assert float(-mu_p.grad[1].item()) > 0.0

    # Case 2: original_wins (a_orig wins over +delta and -delta): restoring force back toward a_orig!
    mu_drifted = a_orig.clone()
    mu_drifted[1] += 0.05  # drifted slightly toward +delta
    mu_drifted.requires_grad_(True)
    loss_o, n_o, _ = compute_diverging_action_preference_loss(
        mu_drifted, std_ref, a_cands, winner_idx=0, loser_idxs=(1, 2), diverging_mv_mask=div_mask, auth_mask=auth_mask
    )
    assert n_o == 2
    loss_o.backward()
    assert mu_drifted.grad is not None
    for m_non in (0, 2, 3, 4):
        assert float(mu_drifted.grad[m_non].item()) == 0.0
    # Gradient descent (-grad) MUST pull MV 1 strictly back toward a_orig (< 0)!
    assert float(-mu_drifted.grad[1].item()) < 0.0

    # B. End-to-end M5Policy test: single-tick evaluation ONLY + exact 0.0 grad on non-diverging MVs
    pol = _make_tiny_policy(seed=404, refresh=4)
    b12 = PR.build(2, seed=7101, dims=(12, 5, 2, 2), family="standard_v2", quiet=True)
    b12.c["dt"].fill_(2.0)
    s12 = generate_local_action_comparisons(
        pol,
        b12,
        hflash_reset(b12, calm=True),
        horizon_phys_s=32.0,
        prehistory_steps=4,
        delta=0.25,
        perturbation_mode="single_mv",
        mvs_per_unit=1,
        policy_version=5,
        seed=7101,
    )
    assert len(s12) == 2
    for s_item in s12:
        # Confirm strictly 1 of 5 MVs diverges (4 non-diverging MVs MUST get exact 0.0 grad!)
        assert int(s_item.diverging_mv_mask.sum().item()) == 1
        assert int((~s_item.diverging_mv_mask).sum().item()) == 4
    # Also generate a second plant shape (excstr: 4x2) to test multi-shape grouping!
    bm = build_mech(1, seed=7102, plants=["excstr"], dims="compact", quiet=True, fast_train=True)
    sm = generate_local_action_comparisons(
        pol,
        bm,
        hflash_reset(bm, calm=True),
        horizon_phys_s=24.0,
        prehistory_steps=3,  # Different tick % refresh parity from s12!
        delta=0.25,
        perturbation_mode="single_mv",
        mvs_per_unit=1,
        policy_version=5,
        seed=7102,
    )
    assert len(sm) == 1
    assert int(sm[0].diverging_mv_mask.sum().item()) == 1

    # Construct a controlled mix with known labels:
    #   sample 0 (12x5, fresh): perturbation_wins on MV 2
    #   sample 1 (12x5, fresh): original_wins on MV 2
    #   sample 2 (4x2, fresh): perturbation_wins on MV 0
    #   sample 3 (12x5, fresh): tie (zero supervision)
    #   sample 4 (12x5, fresh): all_failed identically fatal (zero supervision)
    #   sample 5 (12x5, STALE: rejudged_version=0 with current=5, max_lag=2 -> SKIPPED!)
    test_samples = [
        copy.deepcopy(s12[0]),
        copy.deepcopy(s12[1]),
        copy.deepcopy(sm[0]),
        copy.deepcopy(s12[0]),
        copy.deepcopy(s12[0]),
        copy.deepcopy(s12[0]),
    ]
    test_samples[0].outcome_kind = "perturbation_wins"
    test_samples[0].winner_idx = 1
    test_samples[0].loser_idxs = (0, 2)

    test_samples[1].outcome_kind = "original_wins"
    test_samples[1].winner_idx = 0
    test_samples[1].loser_idxs = (1, 2)

    test_samples[2].outcome_kind = "perturbation_wins"
    test_samples[2].winner_idx = 1
    test_samples[2].loser_idxs = (0, 2)

    test_samples[3].outcome_kind = "tie"
    test_samples[3].winner_idx = None
    test_samples[3].loser_idxs = ()

    test_samples[4].outcome_kind = "all_failed"
    test_samples[4].winner_idx = None
    test_samples[4].loser_idxs = ()

    test_samples[5].outcome_kind = "perturbation_wins"
    test_samples[5].winner_idx = 1
    test_samples[5].loser_idxs = (0, 2)
    test_samples[5].policy_version = 0
    test_samples[5].rejudged_version = 0

    # Spy on policy.step_act call count: MUST be called ONLY for the 2 distinct shape/parity groups (1 tick each!),
    # NEVER H_phys times (zero trajectory imitation!).
    call_count = 0
    orig_step_act = pol.step_act

    def _spy_step_act(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_step_act(*args, **kwargs)

    pol.train()
    pol.zero_grad(set_to_none=True)
    pol.step_act = _spy_step_act  # type: ignore[method-assign]
    try:
        res = compute_action_compare_aux_loss(
            pol,
            test_samples,
            current_policy_version=5,
            max_version_lag=2,
            beta_pref=2.0,
            margin=0.05,
            return_mu=True,
        )
    finally:
        pol.step_act = orig_step_act  # type: ignore[method-assign]

    assert call_count == 2  # Exactly 1 batched call for 12x5 group (samples 0,1) + 1 for 4x2 group (sample 2)!
    assert res["n_used"] == 3
    assert res["n_stale_skipped"] == 1
    assert res["n_orig_wins"] == 1
    assert res["n_pert_wins"] == 3  # samples 0, 2, 5 (sample 5 skipped as stale)
    assert res["n_all_failed"] == 1
    assert res["n_tie"] == 1
    assert 0.0 <= res["pairwise_acc"] <= 1.0

    loss_t = res["aux_compare_loss"]
    assert torch.isfinite(loss_t) and float(loss_t.item()) > 0.0
    loss_t.backward()

    # Check exact 0.0 gradient on non-diverging MVs on EVERY evaluated mu_cur!
    mu_map = res["mu_cur_by_sample_idx"]
    assert set(mu_map.keys()) == {0, 1, 2}
    for s_idx, mu_t in mu_map.items():
        assert mu_t.grad is not None
        div_m = test_samples[s_idx].diverging_mv_mask
        assert float(mu_t.grad[~div_m].abs().max().item()) == 0.0
        # For sample 0 and 2 (perturbation_wins), grad on diverging MV MUST be strictly non-zero!
        if s_idx in (0, 2):
            assert float(mu_t.grad[div_m].abs().max().item()) > 0.0

    # Policy actor head receives finite non-zero grad, while log_std_head receives ZERO variance-collapse grad!
    assert pol.mu_head.weight.grad is not None
    assert torch.isfinite(pol.mu_head.weight.grad).all()
    assert float(pol.mu_head.weight.grad.abs().max().item()) > 0.0
    if pol.log_std_head.weight.grad is not None:
        assert float(pol.log_std_head.weight.grad.abs().max().item()) == 0.0

    # All-stale batch -> n_used == 0, n_stale_skipped == len, aux_compare_loss == 0.0
    stale_only = compute_action_compare_aux_loss(
        pol,
        [test_samples[5]],
        current_policy_version=5,
        max_version_lag=2,
    )
    assert stale_only["n_used"] == 0
    assert stale_only["n_stale_skipped"] == 1
    assert float(stale_only["aux_compare_loss"].item()) == 0.0

    # Non-stale version_decay check: lag=1 weight strictly < lag=0 weight when mixed with different losses
    s_lag0 = copy.deepcopy(test_samples[0])
    s_lag1 = copy.deepcopy(test_samples[1])
    s_lag0.rejudged_version = 5
    s_lag1.rejudged_version = 4
    out_nod = compute_action_compare_aux_loss(
        pol, [s_lag0, s_lag1], current_policy_version=5, max_version_lag=2, version_decay=1.0
    )
    out_dec = compute_action_compare_aux_loss(
        pol, [s_lag0, s_lag1], current_policy_version=5, max_version_lag=2, version_decay=0.5
    )
    assert out_dec["n_used"] == 2
    assert out_dec["mean_version_lag"] == pytest.approx(0.5)
    assert abs(float(out_nod["aux_compare_loss"].item()) - float(out_dec["aux_compare_loss"].item())) > 1e-6


# ==============================================================================
# Gate 6: Periodic Re-Judger Exact Continuation & Accurate Flip Rate
# ==============================================================================
def test_gate6_rejudge_stale_samples_self_parity_and_cross_policy_flips() -> None:
    pol_v0 = _make_tiny_policy(seed=505, refresh=4)
    pol_v1 = _make_tiny_policy(seed=909, refresh=4)

    batch = PR.build(6, seed=8201, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    batch.c["dt"].fill_(2.0)
    state = hflash_reset(batch, calm=False)

    samples = generate_local_action_comparisons(
        pol_v0,
        batch,
        state,
        horizon_phys_s=40.0,
        prehistory_steps=8,
        delta=0.25,
        mvs_per_unit=2,
        policy_version=0,
        created_step=0,
        store_sim_snapshot=True,
        seed=8201,
    )
    n_gen = len(samples)
    assert n_gen >= 8

    # 1. Self-rejudge (pol_v0 -> pol_v0): MUST be bit-exact (0.0 flip rate, outcomes match!)
    orig_outcomes = [copy.deepcopy(s.branch_outcomes) for s in samples]
    buf_self = ActionComparisonReplayBuffer(
        capacity=64,
        bucket_quotas={k: 16 for k in OUTCOME_KINDS},
    )
    buf_self.extend(copy.deepcopy(samples))
    rj_self = rejudge_stale_samples(
        buf_self,
        pol_v0,
        current_policy_version=5,
        min_version_lag=1,
    )
    assert rj_self["n_rejudged"] == n_gen
    assert rj_self["flip_count"] == 0
    assert rj_self["rejudge_flip_rate"] == 0.0
    assert rj_self["mean_orig_action_drift"] < 1e-5
    for s_after in buf_self.all_samples():
        assert s_after.rejudged_version == 5
        assert s_after.rejudge_count == 1
        assert s_after.last_rejudge_flipped is False

    # Confirm exact cost parity between generated outcomes and self-rejudged outcomes
    by_id_orig = {s.sample_id: o for s, o in zip(samples, orig_outcomes)}
    for s_after in buf_self.all_samples():
        for bo_new, bo_old in zip(s_after.branch_outcomes, by_id_orig[s_after.sample_id]):
            assert bo_new.status == bo_old.status
            assert bo_new.survival_ticks == bo_old.survival_ticks
            assert bo_new.cum_phys_cost == pytest.approx(bo_old.cum_phys_cost, rel=1e-5, abs=1e-5)

    # 2. Cross-policy re-judge (pol_v0 -> pol_v1) + un-rejudgeable snapshot drop + stale->fresh transition
    cross_samples = copy.deepcopy(samples)
    # Remove snapshot from 1 sample to verify drop_unrejudgeable=True
    cross_samples[-1].sim_fork_snapshot = None
    buf_cross = ActionComparisonReplayBuffer(
        capacity=64,
        bucket_quotas={k: 16 for k in OUTCOME_KINDS},
    )
    buf_cross.extend(cross_samples)

    # Before re-judging at version 10 (max_lag=2): ALL samples are stale and skipped!
    pre_aux = compute_action_compare_aux_loss(
        pol_v1,
        buf_cross.all_samples(),
        current_policy_version=10,
        max_version_lag=2,
    )
    assert pre_aux["n_used"] == 0
    assert pre_aux["n_stale_skipped"] == n_gen

    rj_cross = rejudge_stale_samples(
        buf_cross,
        pol_v1,
        current_policy_version=10,
        min_version_lag=1,
        drop_unrejudgeable=True,
    )
    assert rj_cross["n_checked"] == n_gen
    assert rj_cross["n_rejudged"] == n_gen - 1
    assert rj_cross["n_unrejudgeable"] == 1
    assert rj_cross["n_dropped"] == 1
    assert len(buf_cross) == n_gen - 1
    assert rj_cross["rejudge_flip_rate"] == pytest.approx(rj_cross["flip_count"] / float(n_gen - 1))
    assert rj_cross["mean_orig_action_drift"] > 0.0

    # Verify bucket consistency after reclassification!
    actual_counts = {k: 0 for k in OUTCOME_KINDS}
    for s in buf_cross.all_samples():
        assert s.rejudged_version == 10
        assert s.policy_version == 0  # original creation policy_version preserved!
        actual_counts[s.outcome_kind] += 1
    assert buf_cross.bucket_counts() == actual_counts

    # After re-judging at version 10: ZERO stale samples remain!
    post_aux = compute_action_compare_aux_loss(
        pol_v1,
        buf_cross.all_samples(),
        current_policy_version=10,
        max_version_lag=2,
    )
    assert post_aux["n_stale_skipped"] == 0


# ==============================================================================
# Gate 7: Zero Deploy Leakage & Zero-Update Audit Script Smoke Verification
# ==============================================================================
def test_gate7_zero_deploy_leakage_and_audit_script_smoke(tmp_path: Path) -> None:
    # A. Verify neither m5_controller.py nor core_v5.py imports or mentions action_compare!
    for rel_path in ("aio/m4/m5_controller.py", "aio/m4/core_v5.py"):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "action_compare" not in src
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "action_compare" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "action_compare" not in (node.module or "")

    # B. Run zero-update Hflash audit script across all 5 canonical linear + mech scenarios!
    out_json = tmp_path / "audit_584_p3b.json"
    smoke_scenarios = (
        AuditScenario("12x5_standard_v2", "hflash_linear", "standard_v2", 64.0, 4, 16, dims=(12, 5, 2, 2), mvs_per_unit=1),
        AuditScenario("12x5_multi_fault_stress", "hflash_linear", "multi_fault_stress", 64.0, 4, 16, dims=(12, 5, 2, 2), mvs_per_unit=1),
        AuditScenario("12x5_safety_trip_unstable", "hflash_linear", "safety_trip_unstable", 64.0, 4, 16, dims=(12, 5, 2, 2), mvs_per_unit=1),
        AuditScenario("mech_cstr_excstr", "hflash_mech", "excstr", 32.0, 4, 16, dims=None, mvs_per_unit=1),
        AuditScenario("mech_column", "hflash_mech", "column", 1920.0, 4, 16, dims=None, mvs_per_unit=1),
    )
    report = run_action_compare_audit(
        size="tiny",
        n_units=2,
        prehistory_steps=4,
        delta=0.25,
        seed=58499,
        scenarios=smoke_scenarios,
        device="cpu",
        out=out_json,
    )
    assert report["zero_update_verified"] is True
    assert report["max_param_diff_v0"] == 0.0
    assert report["max_param_diff_v1"] == 0.0
    assert report["max_fork_obs_diff"] == 0.0
    assert report["overall"]["self_rejudge_flip_rate"] == 0.0
    assert set(report["scenarios"].keys()) == {s.name for s in smoke_scenarios}
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["overall"]["v0_summary"]["n_samples"] > 0

    table = format_audit_table(report)
    assert "OVERALL" in table
    assert "mech_cstr_excstr" in table
    assert "mech_column" in table

    # Verify summarize_comparison_samples handles empty cleanly
    empty_sum = summarize_comparison_samples([])
    assert empty_sum["n_samples"] == 0
    assert all(v == 0 for v in empty_sum["counts"].values())


def test_extra_subset_mvs_fork_tick_offset_batch_parity_and_bounded_rejudge() -> None:
    pol = _make_tiny_policy(seed=606, refresh=4)
    batch = PR.build(4, seed=9101, dims=(12, 5, 2, 2), family="standard_v2", quiet=True)
    batch.c["dt"].fill_(2.0)
    state = hflash_reset(batch, calm=True)

    # 1. subset_mvs mode + fork_tick > prehistory_steps (prehistory 0..3, frozen policy 4..9, fork at t_f=10)
    samples, diag = generate_local_action_comparisons(
        pol,
        batch,
        state,
        horizon_phys_s=24.0,
        prehistory_steps=4,
        fork_tick=10,
        delta=0.20,
        perturbation_mode="subset_mvs",
        mvs_per_unit=2,
        policy_version=1,
        created_step=10,
        seed=9101,
        return_diagnostics=True,
    )
    assert diag["fork_tick"] == 10
    assert diag["max_fork_obs_diff"] == 0.0
    assert len(samples) > 0
    for s in samples:
        assert s.fork_tick == 10
        assert 1 <= int(s.diverging_mv_mask.sum().item()) <= 2
        assert s.m5_state_fork.tick == 10

    # 2. Verify batched compute_action_compare_aux_loss matches single-sample evaluation to < 1e-5!
    labeled = []
    for i, s in enumerate(samples[:3]):
        sc = copy.deepcopy(s)
        sc.outcome_kind = "perturbation_wins"
        sc.winner_idx = 1
        sc.loser_idxs = (0,)
        sc.rejudged_version = 1 + (i % 2)  # mix lags 0 and 1
        labeled.append(sc)

    pol.eval()
    batched_out = compute_action_compare_aux_loss(
        pol, labeled, current_policy_version=2, max_version_lag=2, beta_pref=2.0, margin=0.05, version_decay=0.8
    )
    single_losses = []
    single_weights = []
    for sc in labeled:
        lag = 2 - sc.rejudged_version
        so = compute_action_compare_aux_loss(
            pol, [sc], current_policy_version=2, max_version_lag=2, beta_pref=2.0, margin=0.05, version_decay=0.8
        )
        single_losses.append(float(so["aux_compare_loss"].item()))
        single_weights.append(0.8 ** lag)
    expected_loss = sum(l * w for l, w in zip(single_losses, single_weights)) / sum(single_weights)
    assert float(batched_out["aux_compare_loss"].item()) == pytest.approx(expected_loss, rel=1e-5, abs=1e-5)

    # 3. Verify 1 optimization step on aux_compare_loss strictly reduces aux_compare_loss!
    pol_opt = copy.deepcopy(pol).train()
    opt = torch.optim.Adam(pol_opt.parameters(), lr=1e-3)
    before = compute_action_compare_aux_loss(
        pol_opt, labeled, current_policy_version=2, max_version_lag=2, beta_pref=2.0, margin=0.1
    )
    loss_before = float(before["aux_compare_loss"].item())
    opt.zero_grad()
    before["aux_compare_loss"].backward()
    opt.step()
    after = compute_action_compare_aux_loss(
        pol_opt, labeled, current_policy_version=2, max_version_lag=2, beta_pref=2.0, margin=0.1
    )
    assert float(after["aux_compare_loss"].item()) < loss_before

    # 4. Verify bounded max_samples in rejudge_stale_samples updates ONLY oldest-version samples!
    buf = ActionComparisonReplayBuffer(capacity=16)
    s_all = copy.deepcopy(samples)
    for idx_i, s_i in enumerate(s_all):
        s_i.rejudged_version = idx_i  # versions 0, 1, 2, 3
        buf.add(s_i)
    rj_part = rejudge_stale_samples(
        buf,
        pol,
        current_policy_version=10,
        min_version_lag=1,
        max_samples=2,
    )
    assert rj_part["n_checked"] == 2
    assert rj_part["n_rejudged"] == 2
    versions_after = sorted(s.rejudged_version for s in buf.all_samples())
    # Two oldest (0, 1) updated to 10; newer ones remain untouched!
    assert versions_after.count(10) == 2
    assert 0 not in versions_after
    assert 1 not in versions_after
