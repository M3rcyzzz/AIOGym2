"""Regression tests for Issue #558: handover-anchored 5-regime event timing, extended segment horizon,
Stage-1 shadow dynamic event coverage, counterfactual no-event checks, and coverage_ledger serialization.
"""
from __future__ import annotations

import json
import pytest
import torch

from aio.m4.core import DirectPolicy, M4Config
from aio.m4.hflash_arena import (
    MECH_PORT_EXECUTION_MODES,
    PLANT_SOLVER_FIDELITIES,
    PORT_EXECUTION_MODES,
    SHADOW_LEGACY_MEAN_ERR_DEFINITION,
    SHADOW_MECHANISM_GROUPS,
    SHADOW_OUTCOME_CLASSES,
    HflashCompositionalArena,
    HflashLinearArena,
    HflashMechArena,
    counterfactual_no_event_check,
)
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.train import (
    _blank_dynamic_event_totals,
    _metadata_only_event_coverage,
    merge_dynamic_event_coverage,
    parse_args,
    run_dev_val,
    serialize_dynamic_event_coverage,
    train,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import BIG, HORIZON, CapSpec, FaultSpec
from hflash.plants.prior import (
    EVENT_REGIME_HISTORY_ONLY,
    EVENT_REGIME_NAMES,
    EVENT_REGIME_NO_EVENT_CONTROL,
    EVENT_REGIME_POST_HANDOVER_RELEASE,
    EVENT_REGIME_POST_HANDOVER_SUSTAINED,
    EVENT_REGIME_STRADDLE_HANDOVER,
    build as build_prior,
    next_window,
)


def _assert_batches_bit_exact(a, b) -> None:
    assert a.n == b.n and a.dims == b.dims and a.nseg == b.nseg
    assert torch.equal(a.P, b.P)
    assert torch.equal(a.T, b.T)
    assert torch.equal(a.seg_k, b.seg_k)
    assert torch.equal(a.kinds, b.kinds)
    assert torch.equal(a.ramp, b.ramp)
    assert torch.equal(a.hold_k, b.hold_k)
    assert torch.equal(a.k_first, b.k_first)
    assert torch.equal(a.settled_k, b.settled_k)
    assert set(a.c.keys()) == set(b.c.keys())
    for k in a.c:
        assert torch.equal(a.c[k], b.c[k]), f"c[{k!r}] mismatch"
    for k in a.start:
        assert torch.equal(a.start[k], b.start[k]), f"start[{k!r}] mismatch"
    if a.cap is None:
        assert b.cap is None
    else:
        assert b.cap is not None
        for f in ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim"):
            assert torch.equal(getattr(a.cap, f), getattr(b.cap, f)), f"cap.{f} mismatch"
    if a.faults is None:
        assert b.faults is None
    else:
        assert b.faults is not None
        for f in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged"):
            assert torch.equal(getattr(a.faults, f), getattr(b.faults, f)), f"faults.{f} mismatch"


def test_default_legacy_mode_bit_exact_zero_frozen_drift() -> None:
    """Default build() (event_anchor_tick=None, event_phase_mode='legacy') has ZERO drift and zero RNG perturbation."""
    for kw in (
        dict(family="standard_v2"),
        dict(family="constraint_conflict_cascade"),
        dict(family="multi_fault_stress"),
        dict(family="async_lab_fouling"),
        dict(mixture="full_curriculum", faults=0.4),
    ):
        b_def = build_prior(16, seed=777, dims="12x5", **kw)
        b_exp = build_prior(
            16,
            seed=777,
            dims="12x5",
            episode_horizon=None,
            event_anchor_tick=None,
            event_rollout_horizon=None,
            event_phase_mode="legacy",
            **kw,
        )
        _assert_batches_bit_exact(b_def, b_exp)
        assert "event_schedule" not in b_def.meta
        assert "event_schedule" not in b_exp.meta

    # next_window() remains bit-exact and continuable on default batches
    b0 = build_prior(8, seed=314, dims="12x5", family="constraint_conflict_cascade")
    b1_a = next_window(b0, seed=999)
    b1_b = next_window(build_prior(8, seed=314, dims="12x5", family="constraint_conflict_cascade"), seed=999)
    _assert_batches_bit_exact(b1_a, b1_b)

    # five_regime uses an independent RNG so underlying plant & cap/fault physics are bit-exact with legacy!
    b_leg = build_prior(24, seed=558, dims="12x5", family="constraint_conflict_cascade")
    b_5r = build_prior(
        24,
        seed=558,
        dims="12x5",
        family="constraint_conflict_cascade",
        event_anchor_tick=384,
        event_rollout_horizon=96,
        event_phase_mode="five_regime",
    )
    assert torch.equal(b_leg.P, b_5r.P)
    assert torch.equal(b_leg.T, b_5r.T)
    assert torch.equal(b_leg.seg_k, b_5r.seg_k)
    assert b_leg.cap is not None and b_5r.cap is not None
    assert torch.equal(b_leg.cap.cap_lo, b_5r.cap.cap_lo)
    assert torch.equal(b_leg.cap.cap_hi, b_5r.cap.cap_hi)
    assert torch.equal(b_leg.cap.expose_obs, b_5r.cap.expose_obs)
    assert torch.equal(b_leg.cap.narrow_lim, b_5r.cap.narrow_lim)
    assert not torch.equal(b_leg.cap.k0, b_5r.cap.k0)

    # Invalid event_phase_mode rejected strictly
    with pytest.raises(ValueError, match="event_phase_mode"):
        build_prior(4, seed=1, dims="12x5", family="standard_v2", event_phase_mode="bad_mode")


@pytest.mark.parametrize("archive_k,expected_w", [(2, 384), (4, 640)])
def test_five_regime_handover_anchor_w384_and_w640_cap_and_fault(archive_k: int, expected_w: int) -> None:
    """Non-cold-start W=384 (K=2) and W=640 (K=4) must overlap, trigger, write, release, and separate recovery."""
    horizon = 96
    cfg = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, archive=archive_k, deadband=0.0)

    for fam, grp_key, reg_key in (
        ("constraint_conflict_cascade", "inner_loop_cap", "cap_regime"),
        ("multi_fault_stress", "faults", "fault_regime"),
    ):
        env = HflashLinearArena(
            cfg,
            b=32,
            dims="12x5",
            seed=12345,
            device="cpu",
            steps=horizon,
            family=fam,
            prior="full",
            history="mixed",
            archive_k=archive_k,
            allow_eval_seed=True,
        )
        assert env.w == expected_w
        sched = env._batch.meta.get("event_schedule")
        assert isinstance(sched, dict)
        assert sched["anchor_tick"] == expected_w
        assert sched["rollout_horizon"] == horizon
        assert sched["phase_mode"] == "five_regime"

        # Verify schedule metadata is lightweight (<2 KB for b=32)
        n_bytes = sum(v.element_size() * v.nelement() for v in sched.values() if isinstance(v, torch.Tensor))
        assert n_bytes < 2048, f"event_schedule tensor footprint too large: {n_bytes} bytes"

        # Check exact timing contracts per regime code 0..4
        reg = sched[reg_key]
        k0_s = sched["cap_k0" if grp_key == "inner_loop_cap" else "fault_k0"]
        dur_s = sched["cap_dur" if grp_key == "inner_loop_cap" else "fault_dur"]
        act_s = sched["cap_active" if grp_key == "inner_loop_cap" else "fault_active"]

        for i in range(32):
            r_i = int(reg[i].item())
            if r_i == -1:
                assert not bool(act_s[i].item())
            elif r_i == EVENT_REGIME_HISTORY_ONLY:
                assert bool(act_s[i].item())
                assert int(k0_s[i].item() + dur_s[i].item()) <= expected_w - 8
            elif r_i == EVENT_REGIME_STRADDLE_HANDOVER:
                assert bool(act_s[i].item())
                assert int(k0_s[i].item()) <= expected_w - 4
                end_i = int(k0_s[i].item() + dur_s[i].item())
                assert expected_w + 12 <= end_i <= expected_w + horizon - 16
            elif r_i == EVENT_REGIME_POST_HANDOVER_RELEASE:
                assert bool(act_s[i].item())
                assert expected_w + 4 <= int(k0_s[i].item()) <= expected_w + horizon // 3
                end_i = int(k0_s[i].item() + dur_s[i].item())
                assert end_i <= expected_w + horizon - 16
            elif r_i == EVENT_REGIME_POST_HANDOVER_SUSTAINED:
                assert bool(act_s[i].item())
                assert int(k0_s[i].item()) >= expected_w + 4
                assert int(k0_s[i].item() + dur_s[i].item()) > expected_w + horizon
            elif r_i == EVENT_REGIME_NO_EVENT_CONTROL:
                assert not bool(act_s[i].item())

        # Step through the full rollout horizon and audit shadow coverage
        zero_a = torch.zeros(32, env.m)
        for _ in range(horizon):
            env.step(zero_a)

        # Without updated_mask, entered_update & entered_update_during_event MUST be "unknown" (never fabricated 0)
        cov_no_upd = env.shadow_event_coverage()
        assert cov_no_upd["execution_fidelity"] == "approx_first_order"
        assert cov_no_upd["by_mechanism_group"][grp_key]["entered_update"] == "unknown"
        assert cov_no_upd["by_mechanism_group"][grp_key]["entered_update_during_event"] == "unknown"

        cov = env.shadow_event_coverage(updated_mask=torch.ones(32, dtype=torch.bool))
        g = cov["by_mechanism_group"][grp_key]
        assert g["generated"] > 0
        assert g["handover_alive"] > 0
        assert g["time_overlap"] > 0
        assert g["triggered"] > 0
        assert g["writable"] > 0
        assert g["entered_update"] > 0
        assert 0 < g["entered_update_during_event"] <= g["entered_update"]
        assert g["observed_release"] > 0
        assert g["sustained_recovery"] == g["task_in_spec_recovery"]
        assert g["legacy_mean_err_definition"] == SHADOW_LEGACY_MEAN_ERR_DEFINITION
        assert 0 <= g["sustained_recovery"] <= g["observed_release"] <= g["time_overlap"] <= g["handover_alive"] <= g["generated"]
        assert 0 <= g["task_in_spec_recovery"] <= g["hard_bound_recovery"] <= g["observed_release"]
        # short_window_unobserved and sustained_recovery are strictly disjoint
        assert g["sustained_recovery"] + g["short_window_unobserved"] <= g["time_overlap"]
        assert g["short_window_unobserved"] > 0
        assert set(g["outcome_breakdown"].keys()) == set(SHADOW_OUTCOME_CLASSES)
        assert sum(g["outcome_breakdown"].values()) == g["time_overlap"]
        assert set(g["phase_counts"].keys()) == set(EVENT_REGIME_NAMES)
        assert g["phase_counts"]["no_event_control"] > 0
        assert set(g["failure_breakdown"].keys()) == {
            "terminated_trip",
            "infeasible",
            "numerical_fail",
            "short_window_unobserved",
        }
        if grp_key == "faults":
            assert g["fault_slots_scheduled"] >= g["generated"]
            assert g["fault_slots_triggered"] >= g["triggered"]


def test_cold_start_remaps_prehandover_regimes_into_post_handover_release() -> None:
    """When W=0 (cold_start), history_only & straddle_handover remap into post_handover_release."""
    b_cap = build_prior(
        40,
        seed=55801,
        dims="12x5",
        family="constraint_conflict_cascade",
        event_anchor_tick=0,
        event_rollout_horizon=96,
        event_phase_mode="five_regime",
    )
    es = b_cap.meta["event_schedule"]
    reg = es["cap_regime"]
    assert int((reg == EVENT_REGIME_HISTORY_ONLY).sum().item()) == 0
    assert int((reg == EVENT_REGIME_STRADDLE_HANDOVER).sum().item()) == 0
    rel_mask = reg == EVENT_REGIME_POST_HANDOVER_RELEASE
    assert int(rel_mask.sum().item()) > 15
    assert (es["cap_k0"][rel_mask] >= 8).all()
    assert (es["cap_k0"][rel_mask] <= 96 // 3).all()
    assert ((es["cap_k0"][rel_mask] + es["cap_dur"][rel_mask]) <= 96 - 16).all()


def test_sustained_recovery_never_counts_short_window_or_tripped_units_and_mech_unknowns() -> None:
    """Strict separation: short_window_unobserved and tripped units are NEVER counted in sustained_recovery."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)
    # Build a 4-unit quiet linear arena with custom CapSpec testing exact release/short-window/trip boundaries
    env = HflashLinearArena(
        cfg,
        b=4,
        dims=(4, 2),
        seed=55802,
        device="cpu",
        steps=24,
        family="standard_v2",
        quiet=True,
        history="cold_start",
        allow_eval_seed=True,
    )
    # Attach exact controlled CapSpec:
    # unit 0: releases at k=10 (14 ticks left >= 8) -> observed_release=1, sustained_recovery=1
    # unit 1: releases at k=20 (4 ticks left < 8)   -> observed_release=1, short_window_unobserved=1, sustained_recovery=0
    # unit 2: stays active through k=24 (k_end=40)  -> observed_release=0, short_window_unobserved=1, sustained_recovery=0
    # unit 3: releases at k=10 (14 ticks left), but trips at k=18 -> observed_release=1, terminated_trip=1, sustained_recovery=0
    cap_act = torch.zeros(4, 2, dtype=torch.bool)
    cap_act[:, 0] = True
    cap_k0 = torch.zeros(4, 2, dtype=torch.long)
    cap_k0[:, 0] = torch.tensor([2, 2, 2, 2], dtype=torch.long)
    cap_dur = torch.ones(4, 2, dtype=torch.long)
    cap_dur[:, 0] = torch.tensor([8, 18, 38, 8], dtype=torch.long)  # ends at 10, 20, 40, 10
    cap_lo = torch.zeros(4, 2, dtype=torch.float32)
    cap_hi = torch.ones(4, 2, dtype=torch.float32)
    cap_hi[:, 0] = (env._batch.start["un"][:, 0] - 0.15).clamp(0.05, 0.80)
    env._batch = env._batch.with_cap(
        CapSpec(
            active=cap_act,
            k0=cap_k0,
            dur=cap_dur,
            cap_lo=cap_lo,
            cap_hi=cap_hi,
            expose_obs=torch.ones(4, dtype=torch.bool),
            narrow_lim=torch.zeros(4, dtype=torch.bool),
        )
    )
    env._init_shadow_event_tracking()

    z_act = torch.zeros(4, 2)
    for t in range(24):
        if t == 18:
            # Inject NaN/trip on unit 3 after it already observed release at k=10
            env._batch.c["trip_lo"] = torch.full((4, 4), float("-inf"))
            env._batch.c["trip_hi"] = torch.full((4, 4), float("inf"))
            env._batch.c["trip_hi"][3, :] = -1e6  # guaranteed process trip on unit 3
        env.step(z_act)

    cov = env.shadow_event_coverage(updated_mask=torch.ones(4, dtype=torch.bool))
    cg = cov["by_mechanism_group"]["inner_loop_cap"]
    assert cg["generated"] == 4
    assert cg["handover_alive"] == 4
    assert cg["time_overlap"] == 4
    assert cg["observed_release"] == 3  # units 0, 1, 3
    assert cg["short_window_unobserved"] == 2  # units 1 (4 ticks left < 8) and 2 (still active at end)
    assert cg["terminated_trip"] == 1  # unit 3
    # Only unit 0 qualifies for sustained_recovery (unit 1 is short_window, unit 2 never released, unit 3 tripped!)
    assert cg["sustained_recovery"] == cg["task_in_spec_recovery"] == 1
    assert cg["sustained_recovery"] < cg["observed_release"]
    assert cg["sustained_recovery"] + cg["short_window_unobserved"] + cg["terminated_trip"] <= cg["time_overlap"]
    assert cg["outcome_breakdown"] == {
        "held_throughout": 1,
        "recovered_after_violation": 0,
        "unrecovered": 0,
        "short_window_unobserved": 2,
        "infeasible": 0,
        "terminated_trip": 1,
    }
    assert sum(cg["outcome_breakdown"].values()) == cg["time_overlap"]

    # Mech & compositional arenas report exact_ode_inner_loop and honest "unknown" for non-episodic groups
    em = HflashMechArena(
        cfg, b=4, plant_name="qtank", seed=20001, device="cpu", steps=16,
        history="mixed", archive_k=1, industrial_drift=True,
    )
    for _ in range(16):
        em.step(torch.zeros(4, em.m))
    cm = em.shadow_event_coverage()
    assert cm["execution_fidelity"] == "exact_ode_inner_loop"
    assert cm["by_mechanism_group"]["mech_drift"]["generated"] == 4
    assert cm["by_mechanism_group"]["mech_drift"]["observed_release"] == "unknown"
    assert cm["by_mechanism_group"]["mech_drift"]["sustained_recovery"] == "unknown"
    assert cm["by_mechanism_group"]["mech_drift"]["phase_counts"] == "unknown"

    ec = HflashCompositionalArena(
        cfg, b=4, comp_family="thermal", n_zones=2, topology="line",
        seed=20002, device="cpu", steps=16, history="mixed", archive_k=1,
    )
    for _ in range(16):
        ec.step(torch.zeros(4, ec.m))
    cc = ec.shadow_event_coverage()
    assert cc["execution_fidelity"] == "exact_ode_inner_loop"
    assert cc["by_mechanism_group"]["comp_networks"]["generated"] == 4
    assert cc["by_mechanism_group"]["comp_networks"]["observed_release"] == "unknown"


def test_segment_timing_episode_horizon_768_places_steps_inside_w640_rollout() -> None:
    """episode_horizon=768 scales seg_k/hold_k/settled_k so steps land inside [640, 736) and step() runs cleanly past 720."""
    for kw in (
        dict(family="standard_v2"),
        dict(family="boundary_park"),
        dict(family="grade_transition"),
        dict(family="step_load_shock"),
        dict(family="constraint_conflict_cascade"),
        dict(mixture="full_curriculum", faults=0.5),
    ):
        b = build_prior(
            32,
            seed=55803,
            dims="12x5",
            nseg=15,
            episode_horizon=768,
            event_anchor_tick=640,
            event_rollout_horizon=96,
            event_phase_mode="five_regime",
            **kw,
        )
        valid = (b.seg_k > 0) & (b.seg_k < BIG)
        in_rollout = (valid & (b.seg_k >= 640) & (b.seg_k < 736)).any(dim=1)
        frac = float(in_rollout.float().mean().item())
        assert frac >= 0.50, f"Expected >=50% units with seg_k in [640, 736) for {kw}, got {frac:.2f}"
        # hold_k and settled_k align monotonically with seg_k on valid segments
        assert (b.hold_k[valid] >= b.seg_k[valid]).all()
        assert (b.settled_k[valid] >= b.seg_k[valid]).all()
        # Mixture concat preserves merged event_schedule
        es = b.meta.get("event_schedule")
        assert isinstance(es, dict) and es["episode_horizon"] == 768
        assert es["cap_regime"].shape == (32,) and es["fault_regime"].shape == (32,)

    # Verify hflash.core.step executes cleanly across ticks k > HORIZON (720..749)
    b_long = build_prior(
        4,
        seed=55804,
        dims=(6, 3),
        family="standard_v2",
        episode_horizon=768,
        event_anchor_tick=640,
        event_rollout_horizon=96,
        event_phase_mode="five_regime",
    )
    st = hflash_reset(b_long, calm=False)
    z_a = torch.zeros(4, 3)
    for k in range(700, 750):
        st, out = hflash_step(b_long, st, z_a, k, calm=False)
        assert torch.isfinite(st.y).all() and torch.isfinite(out.loss).all()
    assert not bool(st.fail.any())


def test_counterfactual_no_event_check_cap_and_fault_matched_exogenous() -> None:
    """Toggling active CapSpec/FaultSpec under identical initial state & exogenous noise yields non-zero MV/CV delta."""
    # 1. Standalone CapSpec at W=384 and FaultSpec at W=640
    for fam, ev_kind, W in (
        ("constraint_conflict_cascade", "cap", 384),
        ("multi_fault_stress", "fault", 640),
    ):
        b = build_prior(
            16,
            seed=55805,
            dims="12x5",
            family=fam,
            episode_horizon=max(HORIZON, W + 96 + 32),
            event_anchor_tick=W,
            event_rollout_horizon=96,
            event_phase_mode="five_regime",
        )
        res = counterfactual_no_event_check(b, event_kind=ev_kind, start_tick=W, steps=96)
        assert res["passed"] is True
        assert res["n_event_overlapping"] > 0
        assert res["n_overlapping_changed"] > 0
        assert res["max_abs_mv_delta"] > 0.0 or res["max_abs_cv_delta"] > 0.0

    # 2. From live handover state on HflashLinearArena (W=384)
    cfg = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, archive=2, deadband=0.0)
    env_cap = HflashLinearArena(
        cfg, b=16, dims="12x5", seed=55806, device="cpu", steps=96,
        family="constraint_conflict_cascade", prior="full", history="mixed", archive_k=2, allow_eval_seed=True,
    )
    cf_cap = counterfactual_no_event_check(
        env_cap._batch, event_kind="cap", start_tick=env_cap.w, steps=96, initial_state=env_cap._state
    )
    assert cf_cap["passed"] is True
    assert cf_cap["max_abs_mv_delta"] > 1e-3
    assert cf_cap["max_abs_cv_delta"] > 1e-3

    # 3. Matched control with NO cap/fault produces exact 0.0 delta (verifies zero noise divergence!)
    b_clean = build_prior(8, seed=55807, dims=(6, 3), family="standard_v2", faults=0.0)
    cf_clean = counterfactual_no_event_check(b_clean, event_kind="both", start_tick=0, steps=32)
    assert cf_clean["passed"] is False
    assert cf_clean["max_abs_mv_delta"] == 0.0
    assert cf_clean["max_abs_cv_delta"] == 0.0
    assert cf_clean["max_abs_cv_age_delta"] == 0.0
    assert cf_clean["max_abs_cv_known_delta"] == 0.0


def test_shadow_event_coverage_fork_parity() -> None:
    """fork(G) replicates shadow trackers cleanly and preserves sibling parity."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    env = HflashLinearArena(
        cfg, b=8, dims="12x5", seed=55808, device="cpu", steps=32,
        family="constraint_conflict_cascade", prior="full", history="mixed", archive_k=1, allow_eval_seed=True,
    )
    env.fork(2)
    assert env.b == 8 and env.groups == 2
    z_act = torch.zeros(16, env.m)
    for _ in range(32):
        env.step(z_act)
    cov = env.shadow_event_coverage(updated_mask=torch.ones(16, dtype=torch.bool))
    assert cov["n_base_units"] == 8
    assert cov["groups"] == 2
    assert cov["n_trajectories"] == 16
    cg = cov["by_mechanism_group"]["inner_loop_cap"]
    # Identical actions across 2 forks -> every counter must be an even integer!
    for k in (
        "generated",
        "handover_alive",
        "time_overlap",
        "triggered",
        "writable",
        "entered_update",
        "entered_update_during_event",
        "observed_release",
        "sustained_recovery",
        "task_in_spec_recovery",
        "reachable_ref_recovery",
        "hard_bound_recovery",
        "mean_err_8tick_fall",
        "relapse_count",
        "sustained_recovery_s_count",
    ):
        assert cg[k] % 2 == 0, f"Fork parity broken on {k}={cg[k]}"
    for ok_k, ok_v in cg["outcome_breakdown"].items():
        assert ok_v % 2 == 0, f"Fork parity broken on outcome_breakdown[{ok_k}]={ok_v}"
    assert sum(cg["outcome_breakdown"].values()) == cg["time_overlap"]


def test_coverage_ledger_dynamic_event_coverage_serialization_and_obs_contract(tmp_path) -> None:
    """Verify train.py aggregates Stage-1 dynamic_event_coverage into coverage_ledger.json & embeds obs_contract."""
    # 1. Unit-test fidelity-separated aggregation across exact_ode, approx_first_order, and metadata_only
    totals = _blank_dynamic_event_totals()
    cfg_u = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    e_lin = HflashLinearArena(
        cfg_u, b=8, dims="12x5", seed=55809, device="cpu", steps=32,
        family="constraint_conflict_cascade", prior="full", history="mixed", archive_k=1, allow_eval_seed=True,
    )
    for _ in range(32):
        e_lin.step(torch.zeros(8, e_lin.m))
    merge_dynamic_event_coverage(totals, e_lin.shadow_event_coverage(updated_mask=torch.ones(8, dtype=torch.bool)))

    e_mech = HflashMechArena(
        cfg_u, b=4, plant_name="qtank", seed=55810, device="cpu", steps=24,
        history="mixed", archive_k=1, industrial_drift=True,
    )
    for _ in range(24):
        e_mech.step(torch.zeros(4, e_mech.m))
    merge_dynamic_event_coverage(totals, e_mech.shadow_event_coverage(updated_mask=torch.ones(4, dtype=torch.bool)))

    meta_only = _metadata_only_event_coverage(
        dict(family="physical_field", history="cold_start", regime="ordinary"),
        n_base_units=4,
        groups=2,
        updated_mask=torch.ones(8, dtype=torch.bool),
    )
    merge_dynamic_event_coverage(totals, meta_only)

    ser = serialize_dynamic_event_coverage(totals)
    # Must be strict JSON serializable (allow_nan=False)
    dumped = json.dumps(ser, allow_nan=False)
    loaded = json.loads(dumped)
    assert loaded["schema"] == "m4-dynamic-event-coverage/v1"
    assert loaded["stage"] == "shadow_stage1"
    assert loaded["legacy_mean_err_definition"] == SHADOW_LEGACY_MEAN_ERR_DEFINITION
    assert loaded["batches_observed"] == 3
    assert loaded["batches_by_execution_fidelity"] == {
        "approx_first_order": 1,
        "exact_ode_inner_loop": 1,
        "metadata_only": 1,
    }
    by_g = loaded["by_mechanism_group"]
    assert set(by_g.keys()) == set(SHADOW_MECHANISM_GROUPS)
    cap_ser = by_g["inner_loop_cap"]
    assert cap_ser["execution_fidelity"] == "approx_first_order"
    assert cap_ser["generated"] > 0
    assert cap_ser["sustained_recovery"] == cap_ser["task_in_spec_recovery"]
    assert cap_ser["legacy_mean_err_definition"] == SHADOW_LEGACY_MEAN_ERR_DEFINITION
    assert set(cap_ser["outcome_breakdown"].keys()) == set(SHADOW_OUTCOME_CLASSES)
    assert sum(cap_ser["outcome_breakdown"].values()) == cap_ser["time_overlap"]
    assert isinstance(cap_ser["entered_update_during_event"], int)
    assert isinstance(cap_ser["reachable_ref_recovery"], int)
    assert isinstance(cap_ser["hard_bound_recovery"], int)
    assert isinstance(cap_ser["mean_err_8tick_fall"], int)
    assert isinstance(cap_ser["relapse_count"], int)
    assert isinstance(cap_ser["sustained_recovery_s_count"], int)
    assert isinstance(cap_ser["sustained_recovery_s_sum"], (int, float))
    assert by_g["mech_drift"]["execution_fidelity"] == "exact_ode_inner_loop"
    assert by_g["mech_drift"]["observed_release"] == "unknown"
    assert by_g["mech_drift"]["outcome_breakdown"] == "unknown"
    assert by_g["cold_start"]["execution_fidelity"] == "metadata_only"
    assert by_g["cold_start"]["generated"] == 8
    assert by_g["cold_start"]["triggered"] == "unknown"
    assert by_g["cold_start"]["outcome_breakdown"] == "unknown"

    # 2. End-to-end mini train() + --resume verifying coverage_ledger.json & checkpoint obs_contract
    out_dir = tmp_path / "run_558"
    argv = [
        "--out", str(out_dir),
        "--size", "tiny",
        "--window", "16",
        "--patch", "8",
        "--refresh", "8",
        "--fast", "5",
        "--archive", "0",
        "--steps", "16",
        "--groups", "2",
        "--batch", "4",
        "--micro", "8",
        "--iters", "4",
        "--save", "2",
        "--log", "2",
        "--eval-every", "0",
        "--mix-profile", "v46_hflash100",
        "--shapes", "micro",
        "--device", "cpu",
        "--seed", "558",
    ]
    train(parse_args(argv + ["--stop-after", "2"]))
    ck_last = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    ck_actor = torch.load(out_dir / "actor.pt", map_location="cpu", weights_only=True)
    assert isinstance(ck_last.get("obs_contract"), dict)
    assert isinstance(ck_actor.get("obs_contract"), dict)
    assert ck_last["obs_contract"] == ck_actor["obs_contract"]
    assert ck_last["obs_contract"]["window"] == 16

    ledger_2 = json.loads((out_dir / "coverage_ledger.json").read_text(encoding="utf-8"))
    assert ledger_2["dynamic_event_coverage"]["batches_observed"] == 2

    # Resume through step 4 and verify dynamic_event_coverage accumulates cleanly across resume
    train(parse_args(argv + ["--resume"]))
    ledger_4 = json.loads((out_dir / "coverage_ledger.json").read_text(encoding="utf-8"))
    dec = ledger_4["dynamic_event_coverage"]
    assert dec["schema"] == "m4-dynamic-event-coverage/v1"
    assert dec["batches_observed"] == 4
    assert sum(dec["batches_by_execution_fidelity"].values()) == 4
    assert set(dec["by_mechanism_group"].keys()) == set(SHADOW_MECHANISM_GROUPS)
    for g_ep in ("inner_loop_cap", "faults"):
        ge = dec["by_mechanism_group"][g_ep]
        assert set(ge["outcome_breakdown"].keys()) == set(SHADOW_OUTCOME_CLASSES)
        assert sum(ge["outcome_breakdown"].values()) == ge["time_overlap"]


def test_issue_558_seed_20731_strict_recovery_and_6way_outcome_breakdown() -> None:
    """#558 Finding 1 exact reproducer (`seed=20731, constraint_conflict_cascade, W=640, cap=[652, 718)`):
    114/114 post-release ticks violate zones on unit 0, so strict `sustained_recovery` & `task_in_spec_recovery`
    MUST be 0 (and `outcome_breakdown['unrecovered'] >= 1`), while legacy `mean_err_8tick_fall` is tracked separately!
    """
    cfg = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, archive=4, deadband=0.0)
    env = HflashLinearArena(
        cfg,
        b=16,
        dims="12x5",
        seed=20731,
        device="cpu",
        steps=192,
        family="constraint_conflict_cascade",
        prior="full",
        history="mixed",
        archive_k=4,
        allow_eval_seed=True,
    )
    assert env.w == 640
    assert not bool(env.pre_dead_mask[0].item())
    assert int(env._sh_cap_k0[0].item()) == 652
    assert int(env._sh_cap_end[0].item()) == 718

    zero_a = torch.zeros(16, env.m)
    u0_post_bad = 0
    u0_post_good = 0
    u0_post_spec_ok = 0
    for t in range(192):
        k = env.w + t
        env.step(zero_a)
        if k >= 718:
            if bool(env.last_any_viol[0].item()):
                u0_post_bad += 1
            else:
                u0_post_good += 1
            if float(env.last_spec_all_in_band[0].item()) >= 0.5:
                u0_post_spec_ok += 1

    assert u0_post_bad == 114 and u0_post_good == 0 and u0_post_spec_ok == 0

    cov = env.shadow_event_coverage(updated_mask=torch.ones(16, dtype=torch.bool))
    cg = cov["by_mechanism_group"]["inner_loop_cap"]
    assert cg["task_in_spec_recovery"] == 0
    assert cg["sustained_recovery"] == 0
    assert cg["reachable_ref_recovery"] == 0
    assert cg["hard_bound_recovery"] == 0
    # Legacy indicator stays explicitly separated and detects the old false-positive 8-tick mean_norm_err fall.
    assert cg["mean_err_8tick_fall"] >= 1
    assert cg["legacy_mean_err_definition"] == "mean_norm_err_le_1.5_for_8_ticks"
    assert cg["sustained_recovery_s_count"] == 0
    assert cg["sustained_recovery_s_mean"] is None
    assert cg["outcome_breakdown"]["unrecovered"] >= 1
    assert cg["outcome_breakdown"]["held_throughout"] == 0
    assert cg["outcome_breakdown"]["recovered_after_violation"] == 0
    assert set(cg["outcome_breakdown"].keys()) == set(SHADOW_OUTCOME_CLASSES)
    assert sum(cg["outcome_breakdown"].values()) == cg["time_overlap"]


def test_6way_outcomes_relapse_dt_seconds_fault_slots_and_update_during_event() -> None:
    """Verify all 6 mutually exclusive outcome classes, relapse_count, dt-weighted sustained_recovery_s_mean,
    entered_update_during_event separation, and multi-slot fault accounting."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)
    env = HflashLinearArena(
        cfg,
        b=6,
        dims=(4, 2),
        seed=55811,
        device="cpu",
        steps=36,
        family="standard_v2",
        quiet=True,
        history="cold_start",
        allow_eval_seed=True,
    )
    # Give every unit a distinct physical sample period `dt` and active zone CV 0 so violations/relapse are deterministic.
    dts = torch.tensor([10.0, 20.0, 30.0, 15.0, 5.0, 25.0], dtype=torch.float32)
    env._batch.c["dt"] = dts.clone()
    env.dt = dts.clone()
    # Ensure CV 0 is an active zone CV on all 6 units with generous initial bounds around yt0.
    yt0 = env._state.yt.clone()
    env._batch.c["zon"][:, 0] = 1.0
    env._batch.c["trk"][:, 0] = 0.0
    env._batch.c["rowm"][:, 0] = 1.0
    lo_a, lo_b, lo_s = env._batch.tlay["lo"]
    hi_a, hi_b, hi_s = env._batch.tlay["hi"]
    lo_orig = env._batch.T[:, :, lo_a:lo_b].reshape(6, env._batch.nseg, *lo_s).clone()
    hi_orig = env._batch.T[:, :, hi_a:hi_b].reshape(6, env._batch.nseg, *hi_s).clone()
    lo_orig[:, :, 0] = yt0[:, 0:1] - 0.50
    hi_orig[:, :, 0] = yt0[:, 0:1] + 0.50
    env._batch.T[:, :, lo_a:lo_b] = lo_orig.reshape(6, env._batch.nseg, -1)
    env._batch.T[:, :, hi_a:hi_b] = hi_orig.reshape(6, env._batch.nseg, -1)
    env._state.lo[:, :, 0] = (yt0[:, 0:1] - 0.50).expand(-1, env._state.lo.shape[1])
    env._state.hi[:, :, 0] = (yt0[:, 0:1] + 0.50).expand(-1, env._state.hi.shape[1])

    # Controlled CapSpec across 6 units:
    # u0: held_throughout (cap [2, 10), 26 ticks left, stays in spec all 36 ticks)
    # u1: recovered_after_violation + relapse (cap [2, 10), violates at k=4, recovers ticks 10..21 (12 ticks), relapses at k=25)
    # u2: unrecovered (cap [2, 10), persistently violates zone bound on CV 0)
    # u3: short_window_unobserved (cap [2, 32), only 4 ticks left < 8)
    # u4: infeasible (cap [2, 10) with narrow_lim=True and cap_hi < ulo -> limit conflict during cap)
    # u5: terminated_trip + trips BEFORE cap starts (cap [15, 25), trips at k=6 -> entered_update includes u5, entered_update_during_event excludes u5!)
    cap_act = torch.zeros(6, 2, dtype=torch.bool)
    cap_act[:, 0] = True
    cap_k0 = torch.zeros(6, 2, dtype=torch.long)
    cap_k0[:, 0] = torch.tensor([2, 2, 2, 2, 2, 15], dtype=torch.long)
    cap_dur = torch.ones(6, 2, dtype=torch.long)
    cap_dur[:, 0] = torch.tensor([8, 8, 8, 30, 8, 10], dtype=torch.long)  # ends at 10, 10, 10, 32, 10, 25
    cap_lo = torch.zeros(6, 2, dtype=torch.float32)
    cap_hi = torch.ones(6, 2, dtype=torch.float32)
    cap_hi[:, 0] = (env._batch.start["un"][:, 0] - 0.10).clamp(0.05, 0.85)
    # Unit 0: gentle cap just below nominal so it triggers clamp without pushing tracked CVs out of band (`held_throughout`)
    cap_hi[0, 0] = (env._batch.start["un"][0, 0] - 0.002).clamp(0.05, 0.95)
    env._batch.c["bandf"][0, :] = 0.50
    # Force MV limit conflict on unit 4 (`narrow_lim=True`, cap_hi < ulo)
    ulo_a, ulo_b, ulo_s = env._batch.tlay["ulo"]
    ulo_t = env._batch.T[:, :, ulo_a:ulo_b].reshape(6, env._batch.nseg, *ulo_s).clone()
    ulo_t[4, :, 0] = 0.40
    env._batch.T[:, :, ulo_a:ulo_b] = ulo_t.reshape(6, env._batch.nseg, -1)
    cap_lo[4, 0] = 0.05
    cap_hi[4, 0] = 0.20
    narrow = torch.tensor([False, False, False, False, True, False], dtype=torch.bool)
    env._batch = env._batch.with_cap(
        CapSpec(
            active=cap_act,
            k0=cap_k0,
            dur=cap_dur,
            cap_lo=cap_lo,
            cap_hi=cap_hi,
            expose_obs=torch.ones(6, dtype=torch.bool),
            narrow_lim=narrow,
        )
    )
    env._init_shadow_event_tracking()

    def _set_cv0_hi(unit_idx: int, hi_val: float) -> None:
        h_cur = env._batch.T[:, :, hi_a:hi_b].reshape(6, env._batch.nseg, *hi_s).clone()
        h_cur[unit_idx, :, 0] = hi_val
        env._batch.T[:, :, hi_a:hi_b] = h_cur.reshape(6, env._batch.nseg, -1)
        env._state.hi[unit_idx, :, 0] = hi_val

    z_act = torch.zeros(6, 2)
    for t in range(36):
        # Unit 2: persistently violating CV 0 zone bound
        if t == 2:
            _set_cv0_hi(2, float(yt0[2, 0].item()) - 0.25)
        # Unit 1: violate during cap at t=4, restore in-band at t=8, then relapse at t=25 (after >=8 in-spec post-release ticks 10..24!)
        if t == 4:
            _set_cv0_hi(1, float(yt0[1, 0].item()) - 0.25)
        elif t == 8:
            _set_cv0_hi(1, float(yt0[1, 0].item()) + 0.50)
        elif t == 25:
            _set_cv0_hi(1, float(yt0[1, 0].item()) - 0.25)
        # Unit 5: trip at t=6 BEFORE its cap starts at k=15
        if t == 6:
            env._batch.c["trip_lo"] = torch.full((6, 4), float("-inf"))
            env._batch.c["trip_hi"] = torch.full((6, 4), float("inf"))
            env._batch.c["trip_hi"][5, :] = -1e6
        env.step(z_act)

    cov = env.shadow_event_coverage(updated_mask=torch.ones(6, dtype=torch.bool))
    cg = cov["by_mechanism_group"]["inner_loop_cap"]
    assert cg["time_overlap"] == 6
    assert cg["outcome_breakdown"] == {
        "held_throughout": 1,
        "recovered_after_violation": 1,
        "unrecovered": 1,
        "short_window_unobserved": 1,
        "infeasible": 1,
        "terminated_trip": 1,
    }
    assert sum(cg["outcome_breakdown"].values()) == cg["time_overlap"]
    assert cg["relapse_count"] == 1
    # Units 0 (streak 26, dt=10), 1 (streak 15 on ticks 10..24, dt=20), and 4 (infeasible during cap but recovered after release)
    # Verify unit 0 and unit 1 recovered and sustained_recovery_s_mean reflects physical unit dt (> 0)!
    assert cg["sustained_recovery"] == cg["task_in_spec_recovery"]
    assert cg["task_in_spec_recovery"] >= 2
    assert cg["sustained_recovery_s_count"] == cg["task_in_spec_recovery"]
    assert cg["sustained_recovery_s_mean"] is not None and cg["sustained_recovery_s_mean"] > 100.0
    # Unit 5 was alive at t=0..5 (so entered_update counts it), but died at t=6 before cap started at k=15!
    assert cg["entered_update"] == 6
    assert cg["entered_update_during_event"] == 5

    # Multi-slot FaultSpec accounting: 2 active slots on unit 0 + 1 active slot on unit 1 -> 3 slots across 2 units
    env_f = HflashLinearArena(
        cfg, b=4, dims=(4, 2), seed=55812, device="cpu", steps=24, family="standard_v2", quiet=True, history="cold_start", allow_eval_seed=True
    )
    f0 = FaultSpec.from_single(
        batch_size=4, ncv=4, nmv=2, kind="bad", k0=2, dur=6, row_idx=0, active=[True, True, False, False]
    )
    f1 = FaultSpec.from_single(
        batch_size=4, ncv=4, nmv=2, kind="stick", k0=4, dur=6, mv_idx=0, active=[True, False, False, False]
    )
    env_f._batch = env_f._batch.with_faults(FaultSpec.combine([f0, f1]))
    env_f._init_shadow_event_tracking()
    for _ in range(24):
        env_f.step(torch.zeros(4, 2))
    fg = env_f.shadow_event_coverage(updated_mask=torch.ones(4, dtype=torch.bool))["by_mechanism_group"]["faults"]
    assert fg["generated"] == 2
    assert fg["triggered"] == 2
    assert fg["fault_slots_scheduled"] == 3
    assert fg["fault_slots_triggered"] == 3
    assert sum(fg["outcome_breakdown"].values()) == fg["time_overlap"]


def test_counterfactual_no_event_check_sensor_fault_age_and_known_deltas() -> None:
    """Sensor faults (`bad` and flagged `dropout`) must surface non-zero `max_abs_cv_known_delta` (and report
    `max_abs_cv_age_delta`) even on a calm steady-state plant with zero action where `d_y == d_mv == 0`."""
    b_base = build_prior(4, seed=55813, dims=(6, 3), family="standard_v2", quiet=True, faults=0.0)
    zero_act = lambda st, k: torch.zeros(4, 3, dtype=st.u.dtype, device=st.u.device)

    # 1. Instrument bad-quality fault on CV 0 in [4, 14) under calm=True steady state
    f_bad = FaultSpec.from_single(batch_size=4, ncv=6, nmv=3, kind="bad", k0=4, dur=10, row_idx=0)
    res_bad = counterfactual_no_event_check(
        b_base.with_faults(f_bad), event_kind="fault", start_tick=0, steps=20, calm=True, action_fn=zero_act
    )
    assert res_bad["passed"] is True
    assert res_bad["n_event_overlapping"] == 4
    assert res_bad["n_overlapping_changed"] == 4
    assert res_bad["max_abs_cv_known_delta"] == 1.0
    assert isinstance(res_bad["max_abs_cv_age_delta"], float) and res_bad["max_abs_cv_age_delta"] >= 0.0

    # 2. Flagged packet dropout (prob=1.0) on CV 0 in [4, 14)
    f_drop = FaultSpec.from_single(
        batch_size=4, ncv=6, nmv=3, kind="dropout", k0=4, dur=10, row_idx=0, param=1.0, flagged=True
    )
    res_drop = counterfactual_no_event_check(
        b_base.with_faults(f_drop), event_kind="fault", start_tick=0, steps=20, calm=True, action_fn=zero_act
    )
    assert res_drop["passed"] is True
    assert res_drop["max_abs_cv_known_delta"] == 1.0
    assert isinstance(res_drop["max_abs_cv_age_delta"], float) and res_drop["max_abs_cv_age_delta"] >= 0.0

    # 3. Verify `multi_fault_stress` also populates both sensor-fault delta fields cleanly
    b_mfs = build_prior(
        16, seed=55814, dims="12x5", family="multi_fault_stress",
        episode_horizon=HORIZON, event_anchor_tick=128, event_rollout_horizon=64, event_phase_mode="five_regime",
    )
    res_mfs = counterfactual_no_event_check(b_mfs, event_kind="fault", start_tick=128, steps=64)
    assert res_mfs["passed"] is True
    assert "max_abs_cv_age_delta" in res_mfs and "max_abs_cv_known_delta" in res_mfs
    assert res_mfs["max_abs_cv_age_delta"] >= 0.0 and res_mfs["max_abs_cv_known_delta"] >= 0.0


def test_dev_hflash_uses_5z_branched_tree_and_generalization_axis_tags() -> None:
    """Dev-val `dev_hflash` must NEVER mislabel 4-zone tree (isomorphic to 4-zone line) as unseen topology:
    it must use 5-zone branched `tree` (`hf_comp_tree_5z`) and tag every case with `generalization_axis`."""
    from hflash.plants.compositional_mech import _topology_edges

    # Confirm 5-zone tree is strictly non-isomorphic to all 4 training topologies (degree sequence [3, 2, 1, 1, 1])
    def _deg_seq(z: int, topo: str) -> list[int]:
        deg = [0] * z
        for u, v in _topology_edges(z, topo):
            deg[u] += 1
            deg[v] += 1
        return sorted(deg, reverse=True)

    tree5_deg = _deg_seq(5, "tree")
    assert 3 in tree5_deg, f"5-zone tree must have a degree-3 branch node, got {tree5_deg}"
    for train_topo in ("line", "ring", "star", "islands"):
        assert tree5_deg != _deg_seq(5, train_topo), f"5-zone tree isomorphic to {train_topo}!"

    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)
    torch.manual_seed(55815)
    net = DirectPolicy(cfg).eval()
    summary = run_dev_val(
        net,
        cfg,
        dev="cpu",
        eval_batch=2,
        eval_steps=8,
        amp=False,
        include_hflash=True,
        ref_cache={},
    )
    dev_hf = summary["dev_hflash"]
    cases = dev_hf["cases"]
    assert "hf_comp_tree_4z" not in cases
    assert "hf_comp_tree_5z" in cases
    expected_axes = {
        "hf_unpaired_12x5": "linear_blind",
        "hf_scale_24x10": "scale_shift",
        "hf_fault_12x5": "param_shift",
        "hf_comp_tree_5z": "structural_topology_shift",
        "hf_mech_drift_cstr": "in_dist_mech",
        "hf_mech_drift_dc6z": "in_dist_mech",
    }
    for cname, exp_ax in expected_axes.items():
        assert cname in cases, f"Missing expected dev_hflash case {cname!r}"
        assert cases[cname]["generalization_axis"] == exp_ax
        assert dev_hf["generalization_axes"][cname] == exp_ax
    for cname, cdata in cases.items():
        assert isinstance(cdata.get("generalization_axis"), str) and len(cdata["generalization_axis"]) > 0


def test_issue_554_orthogonal_solver_fidelity_and_port_execution_modes_ledger() -> None:
    """#554 (14:49:49Z): Split legacy `exact_ode_inner_loop` into orthogonal `plant_solver_fidelity` &
    per-port `port_execution_modes` across `qtank`, `ph` (DAE), `excstr`, `mixing_tank_cascade`,
    linear, compositional networks, and `coverage_ledger.json` aggregation without breaking legacy fields."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)

    # 1. qtank -> exact_symbolic_ode + all direct_actuator
    e_qtank = HflashMechArena(
        cfg, b=2, plant_name="qtank", seed=55401, device="cpu", steps=8,
        history="cold_start", industrial_drift=True,
    )
    for _ in range(8):
        e_qtank.step(torch.zeros(2, e_qtank.m))
    cov_qtank = e_qtank.shadow_event_coverage(updated_mask=torch.ones(2, dtype=torch.bool))
    assert cov_qtank["execution_fidelity"] == "exact_ode_inner_loop"  # legacy preserved
    assert cov_qtank["plant_solver_fidelity"] == "exact_symbolic_ode"
    assert cov_qtank["port_execution_modes"] == {"v1": "direct_actuator", "v2": "direct_actuator"}
    assert cov_qtank["port_execution_mode_counts"] == {"direct_actuator": 2}

    # 2. ph -> exact_symbolic_dae + all direct_actuator
    e_ph = HflashMechArena(
        cfg, b=2, plant_name="ph", seed=55402, device="cpu", steps=8,
        history="cold_start", industrial_drift=True,
    )
    for _ in range(8):
        e_ph.step(torch.zeros(2, e_ph.m))
    cov_ph = e_ph.shadow_event_coverage(updated_mask=torch.ones(2, dtype=torch.bool))
    assert cov_ph["execution_fidelity"] == "exact_ode_inner_loop"
    assert cov_ph["plant_solver_fidelity"] == "exact_symbolic_dae"
    assert cov_ph["port_execution_modes"] == {"q3": "direct_actuator", "q1": "direct_actuator"}

    # 3. excstr -> exact_symbolic_ode + Tsp: explicit_inner_pi, q: direct_actuator
    e_excstr = HflashMechArena(
        cfg, b=2, plant_name="excstr", seed=55403, device="cpu", steps=8,
        history="cold_start", industrial_drift=True,
    )
    for _ in range(8):
        e_excstr.step(torch.zeros(2, e_excstr.m))
    cov_excstr = e_excstr.shadow_event_coverage(updated_mask=torch.ones(2, dtype=torch.bool))
    assert cov_excstr["plant_solver_fidelity"] == "exact_symbolic_ode"
    assert cov_excstr["port_execution_modes"] == {"Tsp": "explicit_inner_pi", "q": "direct_actuator"}
    assert cov_excstr["port_execution_mode_counts"] == {"direct_actuator": 1, "explicit_inner_pi": 1}

    # 4. mixing_tank_cascade -> exact_symbolic_ode + 1st-order followers & direct substitution (NEVER explicit_inner_pi!)
    e_mix = HflashMechArena(
        cfg, b=2, plant_name="mixing_tank_cascade", seed=55404, device="cpu", steps=8,
        history="cold_start", industrial_drift=True,
    )
    for _ in range(8):
        e_mix.step(torch.zeros(2, e_mix.m))
    cov_mix = e_mix.shadow_event_coverage(updated_mask=torch.ones(2, dtype=torch.bool))
    assert cov_mix["plant_solver_fidelity"] == "exact_symbolic_ode"
    assert cov_mix["port_execution_modes"] == {
        "F_hot_sp": "direct_substitution",
        "F_cold_sp": "first_order_follower_approx",
        "F_out_sp": "first_order_follower_approx",
        "Q_coil": "direct_substitution",
    }
    assert "explicit_inner_pi" not in cov_mix["port_execution_modes"].values()
    assert cov_mix["port_execution_mode_counts"] == {
        "direct_substitution": 2,
        "first_order_follower_approx": 2,
    }

    # 5. Linear MIMO -> linear_discrete + all first_order_follower_approx
    e_lin = HflashLinearArena(
        cfg, b=4, dims=(4, 2), seed=55405, device="cpu", steps=12,
        family="constraint_conflict_cascade", prior="full", history="cold_start", allow_eval_seed=True,
    )
    for _ in range(12):
        e_lin.step(torch.zeros(4, e_lin.m))
    cov_lin = e_lin.shadow_event_coverage(updated_mask=torch.ones(4, dtype=torch.bool))
    assert cov_lin["execution_fidelity"] == "approx_first_order"
    assert cov_lin["plant_solver_fidelity"] == "linear_discrete"
    assert cov_lin["port_execution_modes"] == {
        "mv_0": "first_order_follower_approx",
        "mv_1": "first_order_follower_approx",
    }

    # 6. Compositional networks -> exact_symbolic_ode + exact per-port direct_actuator tags
    e_comp = HflashCompositionalArena(
        cfg, b=2, comp_family="thermal", n_zones=2, topology="line",
        seed=55406, device="cpu", steps=8, history="cold_start",
    )
    for _ in range(8):
        e_comp.step(torch.zeros(2, e_comp.m))
    cov_comp = e_comp.shadow_event_coverage(updated_mask=torch.ones(2, dtype=torch.bool))
    assert cov_comp["plant_solver_fidelity"] == "exact_symbolic_ode"
    assert cov_comp["port_execution_modes"] == {
        "u_hdr": "direct_actuator",
        "u_chw_1": "direct_actuator",
        "u_chw_2": "direct_actuator",
        "u_trim_1": "direct_actuator",
        "u_trim_2": "direct_actuator",
    }

    # 7. Metadata-only aux fallback -> metadata_only + unknown port mode
    cov_meta = _metadata_only_event_coverage(
        dict(family="physical_field", history="cold_start", regime="ordinary"),
        n_base_units=2,
        groups=2,
        updated_mask=torch.ones(4, dtype=torch.bool),
    )
    assert cov_meta["plant_solver_fidelity"] == "metadata_only"
    assert cov_meta["port_execution_modes"] == {}

    # 8. Aggregate all 7 batches cleanly into coverage_ledger dynamic_event_coverage & check JSON safety!
    totals = _blank_dynamic_event_totals()
    for c_item in (cov_qtank, cov_ph, cov_excstr, cov_mix, cov_lin, cov_comp, cov_meta):
        merge_dynamic_event_coverage(totals, c_item)
    ser = serialize_dynamic_event_coverage(totals)
    loaded = json.loads(json.dumps(ser, allow_nan=False))

    assert loaded["batches_observed"] == 7
    assert loaded["batches_by_execution_fidelity"] == {
        "approx_first_order": 1,
        "exact_ode_inner_loop": 5,
        "metadata_only": 1,
    }
    assert loaded["batches_by_solver_fidelity"] == {
        "exact_symbolic_dae": 1,
        "exact_symbolic_ode": 4,
        "linear_discrete": 1,
        "metadata_only": 1,
    }
    assert sum(loaded["batches_by_solver_fidelity"].values()) == loaded["batches_observed"]
    assert set(loaded["by_solver_fidelity"].keys()) == set(PLANT_SOLVER_FIDELITIES)
    assert set(loaded["by_port_execution_mode"].keys()) == set(PORT_EXECUTION_MODES)
    assert loaded["by_port_execution_mode"]["explicit_inner_pi"]["batches"] == 1
    assert loaded["by_port_execution_mode"]["explicit_inner_pi"]["ports_observed"] == 1
    assert loaded["by_port_execution_mode"]["direct_substitution"]["batches"] == 1
    assert loaded["by_port_execution_mode"]["direct_substitution"]["ports_observed"] == 2
    assert loaded["by_port_execution_mode"]["first_order_follower_approx"]["batches"] == 2
    assert loaded["by_port_execution_mode"]["first_order_follower_approx"]["ports_observed"] == 4
    assert loaded["by_port_execution_mode"]["direct_actuator"]["batches"] == 4
    assert loaded["by_port_execution_mode"]["direct_actuator"]["ports_observed"] == 10  # qtank 2 + ph 2 + excstr 1 + comp 5
    assert loaded["by_port_execution_mode"]["unknown"]["batches"] == 1
    assert loaded["by_mechanism_group"]["mech_drift"]["by_solver_fidelity"]["exact_symbolic_dae"]["batches"] == 1
    assert loaded["by_mechanism_group"]["mech_drift"]["by_port_execution_mode"]["explicit_inner_pi"]["ports_observed"] == 1

    # 9. Seamless backward-compatible resume from legacy in-flight checkpoint `totals` lacking new keys!
    legacy_totals = {
        "batches_observed": 1,
        "batches_by_execution_fidelity": {"exact_ode_inner_loop": 1},
        "groups": {g: {"batches": 0, "fidelities": {}} for g in SHADOW_MECHANISM_GROUPS},
    }
    merge_dynamic_event_coverage(legacy_totals, cov_excstr)
    ser_leg = serialize_dynamic_event_coverage(legacy_totals)
    assert ser_leg["batches_observed"] == 2
    assert ser_leg["batches_by_solver_fidelity"]["exact_symbolic_ode"] == 1
    assert ser_leg["by_port_execution_mode"]["explicit_inner_pi"]["ports_observed"] == 1
    assert len(MECH_PORT_EXECUTION_MODES) >= 34


def test_issue_558_train_side_prev_req_clipping_parity_qtank_seed_26173() -> None:
    """#558 (15:36Z): `HflashPretrainArena.step()` and `_warmup_batch()` MUST record clipped
    `sent_clipped_norm_delta` in `row_mv[..., 3]` matching `AIOM4PublicController._clip_prev_req()`
    through boundary saturation (`0 < clipped < 1`, then `0.0` once pinned), without altering raw actions."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)
    net = DirectPolicy(cfg).eval()
    for perm in (False, True):
        env_q = HflashMechArena(
            cfg,
            b=1,
            plant_name="qtank",
            seed=26173,
            device="cpu",
            steps=20,
            history="cold_start",
            permute_slots=perm,
        )
        ctl = AIOM4PublicController(net, use_archive_after_warmup=False)
        ctl.reset(env_q._batch.public_spec(units="normalized", unpaired=False))
        a_hi = torch.ones(1, env_q.m)

        saw_fractional_clip = False
        saw_zero_pinned = False
        max_col3_err = 0.0
        for _ in range(18):
            obs_pre = hflash_observe(env_q._batch, env_q._state, env_q._sim_k, units="normalized", unpaired=False)
            ctl.observe_external_step(obs_pre, a_hi)
            env_q.step(a_hi)
            env_col3 = env_q.snap[0, env_q.c :, 3]
            ctl_col3 = ctl._prev_action[0]
            max_col3_err = max(max_col3_err, float((env_col3 - ctl_col3).abs().max().item()))
            for val in env_col3.tolist():
                if 1e-4 < val < 1.0 - 1e-4:
                    saw_fractional_clip = True
                if abs(val) < 1e-6:
                    saw_zero_pinned = True

        assert saw_fractional_clip, f"Expected fractional clipped prev_req on boundary hit (perm={perm})"
        assert saw_zero_pinned, f"Expected exact 0.0 clipped prev_req once pinned at limit (perm={perm})"
        assert max_col3_err < 1e-5, f"Train vs PublicController col3 prev_req mismatch={max_col3_err} (perm={perm})"

    # Also verify non-cold-start warmup (`history='mixed'`) stays strictly bounded in [-1, 1] and matches clipped deltas.
    env_mix = HflashMechArena(
        cfg, b=2, plant_name="qtank", seed=26173, device="cpu", steps=16, history="mixed", permute_slots=True
    )
    assert float(env_mix.hist[:, :, env_mix.c :, 3].abs().max().item()) <= 1.0 + 1e-6


def test_issue_558_chronological_violation_recovery_ordering_seed_12347_unit_23() -> None:
    """#558 (15:36Z): Exact reproducer (`seed=12347, multi_fault_stress, b=32, dims='12x5', W=640, steps=96`,
    unit 23): fault releases at 684, stays good BEFORE violating, violates for the FIRST time at 727..735,
    and never recovers after 727 -> MUST be classified `unrecovered` (NEVER `recovered_after_violation`)!"""
    cfg4 = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, archive=4, deadband=0.0)
    env_f = HflashLinearArena(
        cfg4,
        b=32,
        dims="12x5",
        seed=12347,
        device="cpu",
        steps=96,
        family="multi_fault_stress",
        prior="full",
        history="mixed",
        archive_k=4,
        allow_eval_seed=True,
    )
    assert env_f.w == 640
    assert int(env_f._sh_flt_end[23].item()) == 684
    assert not bool(env_f._sh_pre_dead[23].item())

    z_a = torch.zeros(32, env_f.m)
    for _ in range(96):
        env_f.step(z_a)

    # Unit 23 violated for the FIRST time at tick 727 and never recovered after 727!
    assert int(env_f._sh_flt_first_viol_tick[23].item()) == 727
    assert bool(env_f._sh_flt_post_viol_recovered[23].item()) is False
    assert bool(env_f._sh_flt_held_at_horizon_end[23].item()) is False
    assert bool(env_f._sh_flt_relapsed[23].item()) is False

    cov = env_f.shadow_event_coverage(updated_mask=torch.ones(32, dtype=torch.bool))
    fg = cov["by_mechanism_group"]["faults"]
    assert fg["outcome_breakdown"]["recovered_after_violation"] == 0
    assert fg["outcome_breakdown"]["unrecovered"] == 15
    assert fg["sustained_recovery"] == 0
    assert fg["task_in_spec_recovery"] == 0
    assert fg["held_at_horizon_end"] == 0
    assert sum(fg["outcome_breakdown"].values()) == fg["time_overlap"]

    # Positive chronological control: unit violates AFTER release (tick 12), THEN recovers for >=8 ticks (14..23)!
    cfg_s = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)
    env_pos = HflashLinearArena(
        cfg_s, b=2, dims=(4, 2), seed=55823, device="cpu", steps=28, family="standard_v2", quiet=True, history="cold_start", allow_eval_seed=True
    )
    yt0 = env_pos._state.yt.clone()
    env_pos._batch.c["zon"][:, 0] = 1.0
    env_pos._batch.c["trk"][:, 0] = 0.0
    env_pos._batch.c["rowm"][:, 0] = 1.0
    env_pos._batch.c["bandf"][:, :] = 0.50
    lo_a, lo_b, lo_s = env_pos._batch.tlay["lo"]
    hi_a, hi_b, hi_s = env_pos._batch.tlay["hi"]
    lo_orig = env_pos._batch.T[:, :, lo_a:lo_b].reshape(2, env_pos._batch.nseg, *lo_s).clone()
    hi_orig = env_pos._batch.T[:, :, hi_a:hi_b].reshape(2, env_pos._batch.nseg, *hi_s).clone()
    lo_orig[:, :, 0] = yt0[:, 0:1] - 0.50
    hi_orig[:, :, 0] = yt0[:, 0:1] + 0.50
    env_pos._batch.T[:, :, lo_a:lo_b] = lo_orig.reshape(2, env_pos._batch.nseg, -1)
    env_pos._batch.T[:, :, hi_a:hi_b] = hi_orig.reshape(2, env_pos._batch.nseg, -1)
    env_pos._state.lo[:, :, 0] = (yt0[:, 0:1] - 0.50).expand(-1, env_pos._state.lo.shape[1])
    env_pos._state.hi[:, :, 0] = (yt0[:, 0:1] + 0.50).expand(-1, env_pos._state.hi.shape[1])

    # Fault active [2, 8) on both units:
    # unit 0: stays good 8..11, violates at t=12, restores at t=14 -> recovers ticks 14..27 (14 >= 8) -> recovered_after_violation=1, held_at_horizon_end=1!
    # unit 1: stays good 8..21 (14 ticks BEFORE violating!), violates at t=22..27 -> unrecovered=1, held_at_horizon_end=0!
    f_both = FaultSpec.from_single(batch_size=2, ncv=4, nmv=2, kind="stick", k0=2, dur=6, mv_idx=0, active=[True, True])
    env_pos._batch = env_pos._batch.with_faults(f_both)
    env_pos._init_shadow_event_tracking()

    def _set_hi(u_i: int, val: float) -> None:
        hc = env_pos._batch.T[:, :, hi_a:hi_b].reshape(2, env_pos._batch.nseg, *hi_s).clone()
        hc[u_i, :, 0] = val
        env_pos._batch.T[:, :, hi_a:hi_b] = hc.reshape(2, env_pos._batch.nseg, -1)
        env_pos._state.hi[u_i, :, 0] = val

    for t in range(28):
        if t == 12:
            _set_hi(0, float(yt0[0, 0].item()) - 0.25)
        elif t == 14:
            _set_hi(0, float(yt0[0, 0].item()) + 0.50)
        if t == 22:
            _set_hi(1, float(yt0[1, 0].item()) - 0.25)
        env_pos.step(torch.zeros(2, 2))

    cov_pos = env_pos.shadow_event_coverage(updated_mask=torch.ones(2, dtype=torch.bool))
    fp = cov_pos["by_mechanism_group"]["faults"]
    assert int(env_pos._sh_flt_first_viol_tick[0].item()) == 12
    assert int(env_pos._sh_flt_first_viol_tick[1].item()) == 22
    assert bool(env_pos._sh_flt_post_viol_recovered[0].item()) is True
    assert bool(env_pos._sh_flt_post_viol_recovered[1].item()) is False
    assert fp["outcome_breakdown"]["recovered_after_violation"] == 1
    assert fp["outcome_breakdown"]["unrecovered"] == 1
    assert fp["sustained_recovery"] == 1
    assert fp["held_at_horizon_end"] == 1
    assert fp["relapse_count"] == 0


def test_issue_558_item2_true_per_port_fault_attribution_excstr_tsp_vs_q() -> None:
    """#558 (16:26:16Z Item 2): Exact `excstr` (`b=8`, `Tsp: explicit_inner_pi`, `q: direct_actuator`)
    per-port fault & cap attribution test!
      - `Tsp`-only 4-tick slew-degrade fault -> `explicit_inner_pi=8, direct_actuator=0`
      - `q`-only 4-tick slew-degrade fault   -> `explicit_inner_pi=0, direct_actuator=8`
      - Pure CV sensor fault                 -> `explicit_inner_pi=0, direct_actuator=0, sensor_cv_only=8`
      - `plant_background_by_port_execution_mode` preserves the plant-presence `[8, 8]` background explicitly
      - Works under per-unit `g.chan` + `mv_perm` shuffling, `fork(2)` parity, `CapSpec`, and legacy `--resume`!
    """
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)

    def _run_excstr_port_fault(
        target_port: str,
        *,
        permute_slots: bool = True,
        fork_g: int = 1,
    ) -> tuple[dict, dict]:
        env = HflashMechArena(
            cfg,
            b=8,
            plant_name="excstr",
            seed=55820,
            device="cpu",
            steps=16,
            history="cold_start",
            permute_slots=permute_slots,
            quiet=True,
        )
        g = env._batch.mech_groups[0]
        w_names = [w["name"] for w in g.m.plants[0].ws]
        tsp_w = w_names.index("Tsp")
        q_w = w_names.index("q")
        tsp_ch = g.chan[:, tsp_w]
        q_ch = g.chan[:, q_w]
        # Verify per-unit channel shuffling actually placed Tsp on different canonical slots across units!
        assert len(set(tsp_ch.tolist())) == 2

        if target_port in ("Tsp", "q"):
            ch_idx = tsp_ch if target_port == "Tsp" else q_ch
            fs = FaultSpec.from_single(
                batch_size=8,
                ncv=env.c,
                nmv=env.m,
                kind="slew_degrade",
                k0=env.w + 2,
                dur=4,
                mv_idx=ch_idx,
                param=0.25,
                active=True,
            )
        else:
            assert target_port == "sensor_cv_only"
            fs = FaultSpec.from_single(
                batch_size=8,
                ncv=env.c,
                nmv=env.m,
                kind="bad",
                k0=env.w + 2,
                dur=4,
                row_idx=0,
                active=True,
            )
        env._batch = env._batch.with_faults(fs)
        env._init_shadow_event_tracking()
        if fork_g > 1:
            env.fork(fork_g)
        n_traj = 8 * fork_g
        for _ in range(16):
            env.step(torch.zeros(n_traj, env.m))
        cov = env.shadow_event_coverage(updated_mask=torch.ones(n_traj, dtype=torch.bool))
        totals = _blank_dynamic_event_totals()
        merge_dynamic_event_coverage(totals, cov)
        ser = json.loads(json.dumps(serialize_dynamic_event_coverage(totals), allow_nan=False))
        return cov, ser

    # 1. Tsp-only 4-tick slew-degrade fault (b=8, permute_slots=True & False): [8, 0]
    for perm in (True, False):
        cov_tsp, ser_tsp = _run_excstr_port_fault("Tsp", permute_slots=perm)
        flt_aff = cov_tsp["by_mechanism_group"]["faults"]["affected_by_port_execution_mode"]
        flt_bg = cov_tsp["by_mechanism_group"]["faults"]["plant_background_by_port_execution_mode"]
        for key in ("generated", "handover_alive", "time_overlap", "triggered", "fault_slots_scheduled", "fault_slots_triggered"):
            assert flt_aff["explicit_inner_pi"][key] == 8, f"Tsp-only perm={perm} explicit_inner_pi.{key}"
            assert flt_aff["direct_actuator"][key] == 0, f"Tsp-only perm={perm} direct_actuator.{key}"
        assert "sensor_cv_only" not in flt_aff
        assert flt_bg["explicit_inner_pi"]["triggered"] == 8 and flt_bg["explicit_inner_pi"]["attribution_scope"] == "plant_background"
        assert flt_bg["direct_actuator"]["triggered"] == 8 and flt_bg["direct_actuator"]["attribution_scope"] == "plant_background"

        ser_pm = ser_tsp["by_mechanism_group"]["faults"]["by_port_execution_mode"]
        ser_bg = ser_tsp["by_mechanism_group"]["faults"]["plant_background_by_port_execution_mode"]
        assert [ser_pm["explicit_inner_pi"]["triggered"], ser_pm["direct_actuator"]["triggered"]] == [8, 0]
        assert [ser_pm["explicit_inner_pi"]["generated"], ser_pm["direct_actuator"]["generated"]] == [8, 0]
        assert [ser_pm["explicit_inner_pi"]["handover_alive"], ser_pm["direct_actuator"]["handover_alive"]] == [8, 0]
        assert [ser_pm["explicit_inner_pi"]["time_overlap"], ser_pm["direct_actuator"]["time_overlap"]] == [8, 0]
        assert ser_pm["explicit_inner_pi"]["attribution_scope"] == "affected_ports"
        assert ser_pm["direct_actuator"]["batches"] == 0 and ser_pm["direct_actuator"]["ports_observed"] == 0
        assert [ser_bg["explicit_inner_pi"]["triggered"], ser_bg["direct_actuator"]["triggered"]] == [8, 8]
        assert ser_bg["direct_actuator"]["attribution_scope"] == "plant_background"

    # 2. q-only 4-tick slew-degrade fault (b=8, permute_slots=True & False): [0, 8]
    for perm in (True, False):
        cov_q, ser_q = _run_excstr_port_fault("q", permute_slots=perm)
        flt_aff = cov_q["by_mechanism_group"]["faults"]["affected_by_port_execution_mode"]
        for key in ("generated", "handover_alive", "time_overlap", "triggered", "fault_slots_scheduled", "fault_slots_triggered"):
            assert flt_aff["explicit_inner_pi"][key] == 0, f"q-only perm={perm} explicit_inner_pi.{key}"
            assert flt_aff["direct_actuator"][key] == 8, f"q-only perm={perm} direct_actuator.{key}"
        ser_pm = ser_q["by_mechanism_group"]["faults"]["by_port_execution_mode"]
        ser_bg = ser_q["by_mechanism_group"]["faults"]["plant_background_by_port_execution_mode"]
        assert [ser_pm["explicit_inner_pi"]["triggered"], ser_pm["direct_actuator"]["triggered"]] == [0, 8]
        assert [ser_pm["explicit_inner_pi"]["generated"], ser_pm["direct_actuator"]["generated"]] == [0, 8]
        assert [ser_pm["explicit_inner_pi"]["handover_alive"], ser_pm["direct_actuator"]["handover_alive"]] == [0, 8]
        assert [ser_pm["explicit_inner_pi"]["time_overlap"], ser_pm["direct_actuator"]["time_overlap"]] == [0, 8]
        assert ser_pm["explicit_inner_pi"]["batches"] == 0 and ser_pm["explicit_inner_pi"]["ports_observed"] == 0
        assert [ser_bg["explicit_inner_pi"]["triggered"], ser_bg["direct_actuator"]["triggered"]] == [8, 8]

    # 3. Pure CV sensor fault on excstr -> NEVER fabricates an MV port fault; attributed to `sensor_cv_only`!
    cov_cv, ser_cv = _run_excstr_port_fault("sensor_cv_only", permute_slots=True)
    cv_aff = cov_cv["by_mechanism_group"]["faults"]["affected_by_port_execution_mode"]
    assert cv_aff["explicit_inner_pi"]["triggered"] == 0 and cv_aff["explicit_inner_pi"]["generated"] == 0
    assert cv_aff["direct_actuator"]["triggered"] == 0 and cv_aff["direct_actuator"]["generated"] == 0
    assert cv_aff["sensor_cv_only"]["triggered"] == 8 and cv_aff["sensor_cv_only"]["generated"] == 8
    ser_cv_pm = ser_cv["by_mechanism_group"]["faults"]["by_port_execution_mode"]
    assert ser_cv_pm["explicit_inner_pi"]["triggered"] == 0
    assert ser_cv_pm["direct_actuator"]["triggered"] == 0
    assert ser_cv_pm["sensor_cv_only"]["triggered"] == 8
    assert ser_cv_pm["sensor_cv_only"]["attribution_scope"] == "sensor_cv_only"
    assert set(ser_cv["by_port_execution_mode"].keys()).issubset(set(PORT_EXECUTION_MODES))

    # 4. fork(2) parity on Tsp-only fault -> [16, 0]
    _, ser_fork = _run_excstr_port_fault("Tsp", permute_slots=True, fork_g=2)
    sf_pm = ser_fork["by_mechanism_group"]["faults"]["by_port_execution_mode"]
    assert [sf_pm["explicit_inner_pi"]["triggered"], sf_pm["direct_actuator"]["triggered"]] == [16, 0]

    # 5. CapSpec per-port attribution on excstr: Tsp-only cap vs q-only cap -> [8, 0] vs [0, 8]
    for target_port, expected_pair in (("Tsp", [8, 0]), ("q", [0, 8])):
        env_c = HflashMechArena(
            cfg, b=8, plant_name="excstr", seed=55821, device="cpu", steps=12,
            history="cold_start", permute_slots=True, quiet=True,
        )
        g_c = env_c._batch.mech_groups[0]
        w_names = [w["name"] for w in g_c.m.plants[0].ws]
        ch_idx = g_c.chan[:, w_names.index(target_port)]
        cap_act = torch.zeros(8, env_c.m, dtype=torch.bool)
        cap_act[torch.arange(8), ch_idx] = True
        cap_k0 = torch.full((8, env_c.m), 2, dtype=torch.long)
        cap_dur = torch.full((8, env_c.m), 4, dtype=torch.long)
        cap_lo = torch.zeros(8, env_c.m, dtype=torch.float32)
        cap_hi = torch.ones(8, env_c.m, dtype=torch.float32)
        cap_hi[torch.arange(8), ch_idx] = (env_c._batch.start["un"][torch.arange(8), ch_idx] - 0.10).clamp(0.05, 0.85)
        env_c._batch = env_c._batch.with_cap(
            CapSpec(
                active=cap_act,
                k0=cap_k0,
                dur=cap_dur,
                cap_lo=cap_lo,
                cap_hi=cap_hi,
                expose_obs=torch.ones(8, dtype=torch.bool),
                narrow_lim=torch.zeros(8, dtype=torch.bool),
            )
        )
        env_c._init_shadow_event_tracking()
        for _ in range(12):
            env_c.step(torch.zeros(8, env_c.m))
        cov_c = env_c.shadow_event_coverage(updated_mask=torch.ones(8, dtype=torch.bool))
        tot_c = _blank_dynamic_event_totals()
        merge_dynamic_event_coverage(tot_c, cov_c)
        ser_c = serialize_dynamic_event_coverage(tot_c)
        c_pm = ser_c["by_mechanism_group"]["inner_loop_cap"]["by_port_execution_mode"]
        c_bg = ser_c["by_mechanism_group"]["inner_loop_cap"]["plant_background_by_port_execution_mode"]
        assert [c_pm["explicit_inner_pi"]["triggered"], c_pm["direct_actuator"]["triggered"]] == expected_pair
        assert [c_pm["explicit_inner_pi"]["generated"], c_pm["direct_actuator"]["generated"]] == expected_pair
        assert [c_bg["explicit_inner_pi"]["triggered"], c_bg["direct_actuator"]["triggered"]] == [8, 8]

    # 6. Backward-compatible --resume from legacy checkpoint totals missing `plant_background_port_execution_modes`
    legacy_totals = {
        "batches_observed": 1,
        "batches_by_execution_fidelity": {"exact_ode_inner_loop": 1},
        "groups": {gn: {"batches": 0, "fidelities": {}, "port_execution_modes": {}} for gn in SHADOW_MECHANISM_GROUPS},
    }
    cov_tsp_res, _ = _run_excstr_port_fault("Tsp", permute_slots=True)
    merge_dynamic_event_coverage(legacy_totals, cov_tsp_res)
    ser_res = json.loads(json.dumps(serialize_dynamic_event_coverage(legacy_totals), allow_nan=False))
    res_pm = ser_res["by_mechanism_group"]["faults"]["by_port_execution_mode"]
    res_bg = ser_res["by_mechanism_group"]["faults"]["plant_background_by_port_execution_mode"]
    assert [res_pm["explicit_inner_pi"]["triggered"], res_pm["direct_actuator"]["triggered"]] == [8, 0]
    assert [res_bg["explicit_inner_pi"]["triggered"], res_bg["direct_actuator"]["triggered"]] == [8, 8]
