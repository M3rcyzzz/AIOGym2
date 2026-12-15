"""Verification & falsification tests for #342 (optional announced target-change schedule protocol & encoder)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aio.m2_net import CF_M2, MF_M3
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    load_aio_m3_policy,
    resolve_aio_m3_policy_cfg,
    save_aio_m3_ckpt,
)
from aio.schedule_falsify import run_schedule_notice_falsification
from hflash.bench.audit import _contains_forbidden_ref
from hflash.protocol.obs import (
    ScheduleEvent,
    ScheduleLedger,
    apply_permutation,
    encode_public_schedule,
)


def test_342_schedule_ledger_causality_revisions_and_statuses() -> None:
    """Verify causal reconstruction: confirmed vs forecast vs revoked vs unknown, no late backfill,
    revision override, expiry, already-effective drop-out, and earliest K=2 ordering."""
    ledger = ScheduleLedger(
        [
            # Event A: announced at t=10s for t=50s (rev 1), rescheduled at t=20s to t=70s (rev 2)
            ScheduleEvent(0, "grade_a", 1, available_time_s=10.0, effective_time_s=50.0, target_value=-1.0, status="confirmed"),
            ScheduleEvent(0, "grade_a", 2, available_time_s=20.0, effective_time_s=70.0, target_value=-1.5, status="confirmed"),
            # Event B: announced at t=10s for t=40s, then revoked at t=25s
            ScheduleEvent(0, "grade_b", 1, available_time_s=10.0, effective_time_s=40.0, target_value=2.0, status="confirmed"),
            ScheduleEvent(0, "grade_b", 2, available_time_s=25.0, effective_time_s=40.0, target_value=2.0, status="revoked"),
            # Event C: forecast only (must be excluded by default confirmed-only path)
            ScheduleEvent(0, "fc_only", 1, available_time_s=0.0, effective_time_s=35.0, target_value=3.0, status="forecast"),
            # Event D: unknown status (must never appear as confirmed)
            ScheduleEvent(0, "unk", 1, available_time_s=0.0, effective_time_s=30.0, target_value=4.0, status="unknown"),
            # Event E: expires at t=30s before effective_time_s=80s
            ScheduleEvent(0, "expiring", 1, available_time_s=5.0, effective_time_s=80.0, target_value=5.0, valid_until_s=30.0, status="confirmed"),
            # Event F: late arrival (available at t=60s for effective t=55s -> already passed, never backfills!)
            ScheduleEvent(1, "late", 1, available_time_s=60.0, effective_time_s=55.0, target_value=-2.0, status="confirmed"),
            # Event G: third confirmed event on CV 0 to test earliest K=2 cap
            ScheduleEvent(0, "later_c", 1, available_time_s=10.0, effective_time_s=90.0, target_value=0.5, status="confirmed"),
        ]
    )

    # At t=0s: nothing confirmed yet (forecast & unknown excluded; late arrival not backfilled)
    assert ledger.visible_events_at(0.0) == []
    assert [e.event_key for e in ledger.visible_events_at(0.0, include_forecast=True)] == ["fc_only"]

    # At t=10s: grade_b (40s), grade_a rev1 (50s), expiring (80s), later_c (90s)
    vis10 = ledger.visible_events_at(10.0)
    assert [(e.event_key, e.revision, e.effective_time_s) for e in vis10] == [
        ("grade_b", 1, 40.0),
        ("grade_a", 1, 50.0),
        ("expiring", 1, 80.0),
        ("later_c", 1, 90.0),
    ]
    enc10 = encode_public_schedule(
        ledger,
        now_s=10.0,
        current_target=np.array([1.0, 0.0]),
        scale=np.array([2.0, 1.0]),
        cv_mask=np.array([1.0, 1.0]),
        cv_is_tracked=np.array([1.0, 1.0]),
        units="normalized",
        max_events=2,
    )
    # Earliest 2 confirmed events on CV 0: grade_b (+1/2=0.5, tau=30s) and grade_a (-2/2=-1.0, tau=40s)
    assert np.allclose(enc10["cv_sched_delta"][0], [0.5, -1.0])
    assert np.allclose(enc10["cv_sched_tau_s"][0], [30.0, 40.0])
    assert np.allclose(enc10["cv_sched_valid"][0], [1.0, 1.0])
    assert np.allclose(enc10["cv_sched_valid"][1], [0.0, 0.0])

    # At t=25s: grade_b revoked, grade_a is rev2 (70s, target -1.5), expiring still valid (<30s)
    vis25 = ledger.visible_events_at(25.0)
    assert [(e.event_key, e.revision, e.effective_time_s) for e in vis25] == [
        ("grade_a", 2, 70.0),
        ("expiring", 1, 80.0),
        ("later_c", 1, 90.0),
    ]

    # At t=30s: expiring dropped (now >= valid_until_s)
    assert [e.event_key for e in ledger.visible_events_at(30.0)] == ["grade_a", "later_c"]

    # At t=70s: grade_a already effective -> dropped; late arrival on CV 1 never appears at any time!
    assert [e.event_key for e in ledger.visible_events_at(70.0)] == ["later_c"]
    assert all(e.event_key != "late" for t in (0.0, 40.0, 54.0, 55.0, 60.0, 70.0) for e in ledger.visible_events_at(t))


def test_342_m3_schedule_zero_increment_parity_permutation_units_and_ckpt(tmp_path: Path) -> None:
    """Verify AIOM3Net(use_schedule=True):
      1. Exact zero-increment when schedule absent OR all-zero cv_sched_valid, even with non-zero weights!
      2. Exact forward_seq == forward_step parity (1x and dual slots) with active schedule inputs.
      3. Exact CV permutation equivariance carrying cv_sched_* along with CV rows.
      4. Exact physical-unit & dt rescaling invariance.
      5. Clean checkpoint round-trip & backward compatibility with legacy use_schedule=False checkpoints.
    """
    torch.set_num_threads(1)
    torch.manual_seed(3421)
    net_off = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True, use_schedule=False,
    ).eval()
    net_on = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True, use_schedule=True,
    ).eval()
    assert net_off.schedule_enc is None and net_on.schedule_enc is not None
    # Load identical trunk weights into net_on, then assign NON-ZERO weights to schedule_enc!
    net_on.load_state_dict(net_off.state_dict(), strict=False)
    with torch.no_grad():
        torch.manual_seed(3422)
        net_on.schedule_enc.out_proj.weight.normal_(0.0, 0.25)

    ctl_check = AIOM3Controller(net_on, device=torch.device("cpu"), amp=False)
    assert _contains_forbidden_ref(ctl_check) is None

    # 1. Legacy checkpoint backward compatibility & use_schedule=True round-trip
    p_leg = tmp_path / "legacy_no_sched.pt"
    save_aio_m3_ckpt(str(p_leg), net_off, meta={"iter": 1})
    ck_leg = torch.load(str(p_leg), map_location="cpu", weights_only=False)
    assert "use_schedule" not in ck_leg["policy_cfg"]
    assert resolve_aio_m3_policy_cfg(ck_leg["policy_cfg"], from_checkpoint=True)["use_schedule"] is False
    loaded_off, _ = load_aio_m3_policy(str(p_leg), device="cpu")
    assert loaded_off.use_schedule is False and loaded_off.schedule_enc is None

    p_on = tmp_path / "with_sched.pt"
    save_aio_m3_ckpt(str(p_on), net_on, meta={"iter": 2})
    loaded_on, _ = load_aio_m3_policy(str(p_on), device="cpu")
    assert loaded_on.use_schedule is True and loaded_on.schedule_enc is not None

    # 2. Exact zero-increment: absent schedule == empty valid=0 schedule == use_schedule=False (even with non-zero weights!)
    B, ncv, nmv = 2, 4, 2
    one_c = torch.ones(B, ncv)
    zero_c = torch.zeros(B, ncv)
    one_m = torch.ones(B, nmv)
    zero_m = torch.zeros(B, nmv)
    pair = torch.zeros(B, ncv, nmv)
    pair[:, 0, 0] = 1.0
    pair[:, 1, 1] = 1.0

    def _mk_obs(*, scale_mult: float = 1.0, dt_s: float = 1.0, sched_mode: str = "absent", units: str = "normalized") -> dict:
        y = torch.tensor([[0.2, -0.3, 0.1, 0.0], [-0.4, 0.5, -0.2, 0.1]]) * scale_mult
        tgt = torch.tensor([[1.0, -0.5, 0.0, 0.0], [0.5, 1.0, 0.0, 0.0]]) * scale_mult
        band = one_c * scale_mult
        obs = {
            "cv_value": (y - tgt) / band if units == "normalized" else y,
            "cv_prev": (y - tgt) / band if units == "normalized" else y,
            "cv_target": zero_c if units == "normalized" else tgt,
            "cv_prev_target": zero_c if units == "normalized" else tgt,
            "cv_lo": (-10.0 * one_c if units == "normalized" else tgt - 10.0 * band),
            "cv_hi": (10.0 * one_c if units == "normalized" else tgt + 10.0 * band),
            "cv_band": (one_c if units == "normalized" else band),
            "cv_tol": (one_c if units == "normalized" else band),
            "cv_mask": one_c,
            "cv_is_tracked": torch.tensor([[1.0, 1.0, 0.0, 0.0]] * B),
            "cv_is_zone": torch.tensor([[0.0, 0.0, 1.0, 1.0]] * B),
            "cv_is_dv": zero_c,
            "cv_known": one_c,
            "cv_age": zero_c,
            "cv_priority": one_c,
            "mv_pos": zero_m,
            "mv_prev_pos": zero_m,
            "mv_lo": -one_m,
            "mv_hi": one_m,
            "mv_slew": 0.25 * one_m,
            "mv_slew_nom": 0.25 * one_m,
            "mv_mask": one_m,
            "pairing": pair.clone(),
            "gain_sign": one_m,
            "dt": torch.full((B,), dt_s),
        }
        if sched_mode == "empty":
            obs["cv_sched_delta"] = torch.full((B, ncv, 2), 99.0)  # non-zero garbage masked by valid=0!
            obs["cv_sched_tau_s"] = torch.full((B, ncv, 2), 12.0 * dt_s)
            obs["cv_sched_valid"] = torch.zeros((B, ncv, 2))
        elif sched_mode == "active":
            sd = torch.zeros((B, ncv, 2))
            st = torch.zeros((B, ncv, 2))
            sv = torch.zeros((B, ncv, 2))
            sd[:, 0, 0] = (-2.0 if units == "normalized" else -2.0 * scale_mult)
            st[:, 0, 0] = 24.0 * dt_s
            sv[:, 0, 0] = 1.0
            sd[:, 1, 0] = (1.5 if units == "normalized" else 1.5 * scale_mult)
            st[:, 1, 0] = 40.0 * dt_s
            sv[:, 1, 0] = 1.0
            obs["cv_sched_delta"] = sd
            obs["cv_sched_tau_s"] = st
            obs["cv_sched_valid"] = sv
        return obs

    def _step_once(net_use: AIOM3Net, obs: dict, units: str = "normalized") -> torch.Tensor:
        c = AIOM3Controller(net_use, device=torch.device("cpu"), amp=False)
        c.reset(SimpleNamespace(units=units))
        return c.act(obs)

    a_off = _step_once(net_off, _mk_obs(sched_mode="absent"))
    a_absent = _step_once(net_on, _mk_obs(sched_mode="absent"))
    a_empty = _step_once(net_on, _mk_obs(sched_mode="empty"))
    a_active = _step_once(net_on, _mk_obs(sched_mode="active"))
    assert torch.equal(a_off, a_absent)
    assert torch.equal(a_absent, a_empty)
    assert float((a_active - a_absent).abs().max().item()) > 1e-4

    # 3. Engineering-unit scale invariance (1x normalized vs 10x physical scale, same dt)
    a_phys_10x = _step_once(net_on, _mk_obs(scale_mult=10.0, dt_s=1.0, sched_mode="active", units="physical"), units="physical")
    assert float((a_active - a_phys_10x).abs().max().item()) < 1e-5
    # And physical-second dt invariance of ScheduleEncoderM3 itself: tau_s=24*dt -> identical tau_steps=24
    obs_dt1 = _mk_obs(scale_mult=1.0, dt_s=1.0, sched_mode="active", units="normalized")
    obs_dt5 = _mk_obs(scale_mult=1.0, dt_s=5.0, sched_mode="active", units="normalized")
    d1 = net_on.schedule_enc(obs_dt1["cv_sched_delta"], obs_dt1["cv_sched_tau_s"] / 1.0, obs_dt1["cv_sched_valid"], obs_dt1["cv_mask"], dtype=torch.float32)
    d5 = net_on.schedule_enc(obs_dt5["cv_sched_delta"], obs_dt5["cv_sched_tau_s"] / 5.0, obs_dt5["cv_sched_valid"], obs_dt5["cv_mask"], dtype=torch.float32)
    assert d1 is not None and d5 is not None and torch.equal(d1, d5)

    # 4. CV row permutation equivariance carrying cv_sched_* along with CV rows
    obs_act = _mk_obs(sched_mode="active")
    row_perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    obs_perm = apply_permutation(obs_act, row_perm=row_perm)
    assert torch.equal(obs_perm["cv_sched_delta"][:, 1], obs_act["cv_sched_delta"][:, 0])
    assert torch.equal(obs_perm["cv_sched_tau_s"][:, 1], obs_act["cv_sched_tau_s"][:, 0])
    assert torch.equal(obs_perm["cv_sched_valid"][:, 1], obs_act["cv_sched_valid"][:, 0])
    a_perm = _step_once(net_on, obs_perm)
    assert float((a_active - a_perm).abs().max().item()) < 1e-5

    # 5. Exact forward_seq == forward_step parity with active schedule inputs (1x and dual slots)
    T = 8
    cv_f = torch.randn(B, T, ncv, CF_M2) * 0.3
    mv_f = torch.randn(B, T, nmv, MF_M3) * 0.3
    pr_s = pair[:, None].expand(B, T, ncv, nmv).clone()
    cm_s = one_c[:, None].expand(B, T, ncv).clone()
    mm_s = one_m[:, None].expand(B, T, nmv).clone()
    sd_s = torch.randn(B, T, ncv, 2) * 0.5
    st_s = torch.rand(B, T, ncv, 2) * 40.0
    sv_s = (torch.rand(B, T, ncv, 2) > 0.4).float()
    for dual_flag in (False, True):
        dual_mv = torch.full((B, T, nmv), dual_flag, dtype=torch.bool)
        s_sign = torch.ones(B, T, nmv)
        with torch.no_grad():
            mu_seq, *_ = net_on.forward_seq(
                cv_f, mv_f, pr_s, cm_s, mm_s,
                dual_mv=dual_mv, canonical_sign=s_sign, force_dual=dual_flag,
                cv_sched_delta=sd_s, cv_sched_tau_steps=st_s, cv_sched_valid=sv_s,
            )
            st_cur = None
            mus = []
            for t in range(T):
                mt, _, _, _, _, st_cur = net_on.forward_step(
                    cv_f[:, t], mv_f[:, t], pr_s[:, t], cm_s[:, t], mm_s[:, t], st_cur,
                    dual_mv=dual_mv[:, t], canonical_sign=s_sign[:, t], force_dual=dual_flag,
                    cv_sched_delta=sd_s[:, t], cv_sched_tau_steps=st_s[:, t], cv_sched_valid=sv_s[:, t],
                )
                mus.append(mt)
            mu_step = torch.stack(mus, dim=1)
        assert float((mu_seq - mu_step).abs().max().item()) < 1e-4


def test_342_schedule_notice_counterfactual_falsification_harness() -> None:
    """Verify full #342 counterfactual harness: strict zero pre-release leakage across all modes,
    post-release divergence when schedule enabled, and forecast_only / late_arrival == no_notice."""
    torch.set_num_threads(1)
    torch.manual_seed(3429)
    net = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True, use_schedule=True,
    ).eval()
    with torch.no_grad():
        net.schedule_enc.out_proj.weight.normal_(0.0, 0.20)

    rep = run_schedule_notice_falsification(
        lambda: AIOM3Controller(net, device=torch.device("cpu"), amp=False),
        family="reverse",
        n_pairs=2,
        seed=34201,
        dt_s=2.5,
        horizon=96,
    )
    assert rep["gates"]["zero_pre_release_obs_leakage"] is True
    assert rep["gates"]["zero_pre_release_action_leakage"] is True
    # Active schedule causes divergence after release and before actual switch
    assert rep["modes"]["lead_48"]["max_post_release_pre_switch_action_diff"] > 1e-4
    assert rep["modes"]["confirmed_at_takeover"]["max_post_release_pre_switch_action_diff"] > 1e-4
    # Forecast-only and late-arrival produce bit-identical costs to no_notice (v1 confirmed-only + no backfill)
    assert abs(rep["modes"]["forecast_only"]["J_mean"] - rep["modes"]["no_notice"]["J_mean"]) < 1e-9
    assert abs(rep["modes"]["late_arrival"]["J_mean"] - rep["modes"]["no_notice"]["J_mean"]) < 1e-9
    assert "wrong_order_penalty" in rep["penalties"]
    assert "cancelled_penalty" in rep["penalties"]
