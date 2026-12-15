"""Regression tests for Issue #367: unified bijection-invariant per-channel CV/MV coordinate epochs."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from aio.m3_net import AIOM3Controller, AIOM3Net, evaluate_cache_directional_interval
from hflash.protocol.obs import build_obs


def _make_tiny_net() -> AIOM3Net:
    torch.manual_seed(367)
    return AIOM3Net(
        d=32,
        n_layers=1,
        n_heads=4,
        d_pair=8,
        n_plan_iters=1,
        window=16,
        lags=(1, 2, 4),
        max_lag=4,
        use_belief=True,
    ).eval()


def _make_step_obs(
    *,
    x: torch.Tensor,
    y: torch.Tensor,
    old_target: torch.Tensor,
    unit: str,
    frame_id: torch.Tensor | None,
    has_prev_ach: bool,
    mode_e: bool,
    cv_meas_valid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    B, ncv = y.shape
    one = torch.ones((B, ncv), dtype=torch.float32)
    z = torch.zeros((B, ncv), dtype=torch.float32)
    kw = dict(
        y=y,
        prev_y=z,
        target=old_target,
        prev_target=old_target,
        lo=-one,
        hi=one,
        scale=one,
        tol=one,
        cv_mask=one,
        cv_is_tracked=one,
        cv_is_zone=z,
        cv_is_dv=z,
        cv_known=one,
        cv_age=z,
        cv_priority=one,
        u=x,
        prev_u=z,
        u_lo=-one,
        u_hi=one,
        slew=0.5 * one,
        mv_mask=one,
        pairing=one[:, :, None],
        gain_sign=one,
        dt=one[:, 0],
        units=unit,
        mv_achieved=x,
        mv_prev_achieved=z,
        mv_sat=z,
        mv_confirmed=one,
        mv_ach_known=one,
        mv_prev_ach_known=(one if has_prev_ach else z),
    )
    if frame_id is not None:
        kw["stamp_frame_ids"] = True
        kw["cv_frame_id"] = frame_id.to(dtype=torch.long)
    o = build_obs(**kw)
    if mode_e:
        o["cv_meas"] = y.clone()
        o["cv_meas_band"] = one.clone()
        if cv_meas_valid is not None:
            o["cv_meas_valid"] = cv_meas_valid.clone()
    return o


def _run_sequence(net: AIOM3Net, modes: str, frames: tuple[int | None, ...], *, unit: str = "normalized"):
    ctl = AIOM3Controller(
        net,
        device=torch.device("cpu"),
        amp=False,
        track_phys_moments=True,
        phys_decay=1.0,
        phys_fir_lags=1,
    )
    ctl.reset(SimpleNamespace(units=unit))
    one = torch.ones(1, 1)
    dx = 0.25 * one
    h = 0.375 * one
    old = 0.5 * one
    for k, m in enumerate(modes):
        x = (k == len(modes) - 1) * dx
        y = h * x
        fid = None if frames[k] is None else torch.full_like(one, int(frames[k]), dtype=torch.long)
        o = _make_step_obs(
            x=x,
            y=y,
            old_target=old,
            unit=unit,
            frame_id=fid,
            has_prev_ach=(k > 0),
            mode_e=(m == "E"),
        )
        ctl.act(o)
    s = ctl.get_phys_moments()
    assert s is not None
    a = dx.double() ** -2
    r = evaluate_cache_directional_interval(
        s,
        torch.zeros(1, 1, 1),
        one,
        one,
        a,
        a_lo=-a,
        rho=3.0,
        sigma=0.0,
        expected_epoch=s.coord_epoch,
    )
    return s, r


def test_367_verbatim_source_and_frame_switch_never_excludes_truth():
    """Issue #367 verbatim reproducer: switching N<->E or external cv_frame_id never collides with internal epoch."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        net = _make_tiny_net()
        for modes in ("NE", "EN", "NN", "EE"):
            for ids in ((77, 0), (0, 77), (77, 77), (0, 0)):
                s, r = _run_sequence(net, modes, ids)
                assert bool(r["valid"].item()) is True
                lo, hi = float(r["lo"].item()), float(r["hi"].item())
                assert lo <= 0.375 <= hi, f"Excluded truth on {modes} {ids}: [{lo}, {hi}]"
                # Unaffected MV-side evidence C_x is always preserved across CV-only switches
                assert abs(float(s.C_x.item()) - 0.0625) < 1e-12
                same_source = modes[0] == modes[1]
                same_frame = ids[0] == ids[1]
                if same_source and same_frame:
                    assert int(s.coord_epoch.item()) == 0
                    assert abs(float(s.C_xy.item()) - 0.0625) < 1e-12
                    assert abs(lo - 0.375) < 1e-12 and abs(hi - 0.375) < 1e-12
                else:
                    assert int(s.coord_epoch.item()) == 1
                    assert float(s.C_xy.item()) == 0.0
                    assert abs(lo + 3.0) < 1e-12 and abs(hi - 3.0) < 1e-12

        s1, r1 = _run_sequence(net, "NNE", (76, 77, 1))
        s2, r2 = _run_sequence(net, "NNE", (76, 77, 2))
        assert int(s1.coord_epoch.item()) == int(s2.coord_epoch.item()) == 2
        assert float(s1.C_xy.item()) == float(s2.C_xy.item()) == 0.0
        assert float(s1.C_x.item()) == float(s2.C_x.item()) == pytest.approx(0.0625)
        assert float(r1["lo"].item()) == float(r2["lo"].item()) == pytest.approx(-3.0)
        assert float(r1["hi"].item()) == float(r2["hi"].item()) == pytest.approx(3.0)
    finally:
        torch.set_num_threads(prev_threads)


def test_367_bijection_invariance_presence_toggle_mixed_batch_and_snapshot_restore():
    """Verify arbitrary frame-ID bijection invariance, None<->0 presence toggle, mixed-batch single-unit
    switch isolation, and bit-exact snapshot_state/restore_state across switches."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        net = _make_tiny_net()

        # 1. Arbitrary bijection invariance on external cv_frame_id
        bijections = (
            lambda v: v,
            lambda v: -v,
            lambda v: 10**12 - 7 * v,
            lambda v: (v ^ 0x55AA55) - (1 << 40),
        )
        for modes, base_ids in (("NNE", (76, 77, 1)), ("EEN", (10, 10, 5)), ("NEN", (3, 3, 3))):
            ref_s, ref_r = _run_sequence(net, modes, base_ids)
            for fn in bijections[1:]:
                mapped = tuple(fn(v) for v in base_ids)
                s_m, r_m = _run_sequence(net, modes, mapped)
                assert int(s_m.coord_epoch.item()) == int(ref_s.coord_epoch.item())
                assert float(s_m.C_xy.item()) == float(ref_s.C_xy.item())
                assert float(s_m.C_x.item()) == float(ref_s.C_x.item())
                assert float(r_m["lo"].item()) == float(ref_r["lo"].item())
                assert float(r_m["hi"].item()) == float(ref_r["hi"].item())

        # 2. Presence toggle (None <-> 0) bumps epoch and drops cross-segment pair
        # (a) CV-only cv_frame_id presence toggle (mv_frame_id continuously stamped) preserves MV C_x!
        for ids in ((None, 0), (0, None)):
            ctl_p = AIOM3Controller(
                net, device=torch.device("cpu"), amp=False, track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1
            )
            ctl_p.reset(SimpleNamespace(units="normalized"))
            one = torch.ones(1, 1)
            dx = 0.25 * one
            for k, fid_val in enumerate(ids):
                x = (k == 1) * dx
                y = 0.375 * x
                o = _make_step_obs(
                    x=x, y=y, old_target=0.5 * one, unit="normalized",
                    frame_id=torch.zeros_like(one, dtype=torch.long),
                    has_prev_ach=(k > 0), mode_e=True,
                )
                if fid_val is None:
                    o.pop("cv_frame_id", None)
                else:
                    o["cv_frame_id"] = torch.full_like(one, int(fid_val), dtype=torch.long)
                ctl_p.act(o)
            s_p = ctl_p.get_phys_moments()
            assert s_p is not None
            assert int(s_p.coord_epoch.item()) == 1
            assert float(s_p.C_xy.item()) == 0.0
            assert float(s_p.C_x.item()) == pytest.approx(0.0625)
        # (b) Simultaneous MV+CV frame presence toggle triggers full reset (both C_x and C_xy cleared)
        for ids in ((None, 0), (0, None)):
            s_both, r_both = _run_sequence(net, "EE", ids)
            assert int(s_both.coord_epoch.item()) == 1
            assert float(s_both.C_xy.item()) == 0.0
            assert float(s_both.C_x.item()) == 0.0
            assert float(r_both["lo"].item()) <= 0.375 <= float(r_both["hi"].item())

        # 3. Mixed batch (B=2): ONLY unit 0 switches N->E (via cv_meas_valid), unit 1 stays E->E
        ctl_mix = AIOM3Controller(
            net, device=torch.device("cpu"), amp=False, track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1
        )
        ctl_mix.reset(SimpleNamespace(units="normalized"))
        dx = torch.full((2, 1), 0.25)
        h = 0.375
        old = torch.full((2, 1), 0.5)
        # Step 0: unit 0 is N (cv_meas_valid=0), unit 1 is E (cv_meas_valid=1)
        o0 = _make_step_obs(
            x=torch.zeros(2, 1),
            y=torch.zeros(2, 1),
            old_target=old,
            unit="normalized",
            frame_id=torch.tensor([[77], [77]], dtype=torch.long),
            has_prev_ach=False,
            mode_e=True,
            cv_meas_valid=torch.tensor([[0.0], [1.0]]),
        )
        ctl_mix.act(o0)
        # Step 1: unit 0 switches to E (with colliding ext frame 0!), unit 1 stays E (frame 77)
        o1 = _make_step_obs(
            x=dx,
            y=h * dx,
            old_target=old,
            unit="normalized",
            frame_id=torch.tensor([[0], [77]], dtype=torch.long),
            has_prev_ach=True,
            mode_e=True,
            cv_meas_valid=torch.tensor([[1.0], [1.0]]),
        )
        ctl_mix.act(o1)
        sm = ctl_mix.get_phys_moments()
        assert sm is not None
        assert sm.coord_epoch.tolist() == [1, 0]
        assert float(sm.C_xy[0].item()) == 0.0
        assert float(sm.C_x[0].item()) == pytest.approx(0.0625)
        assert float(sm.C_xy[1].item()) == pytest.approx(0.0625)
        a2 = dx.double() ** -2
        rm = evaluate_cache_directional_interval(
            sm,
            torch.zeros(2, 1, 1),
            torch.ones(2, 1),
            torch.ones(2, 1),
            a2,
            a_lo=-a2,
            rho=3.0,
            sigma=0.0,
            expected_epoch=sm.coord_epoch,
        )
        # Unit 0 stayed wide [-3, 3], Unit 1 narrowed accurately to [0.375, 0.375]
        assert float(rm["lo"][0].item()) == pytest.approx(-3.0)
        assert float(rm["hi"][0].item()) == pytest.approx(3.0)
        assert float(rm["lo"][1].item()) == pytest.approx(0.375, abs=1e-12)
        assert float(rm["hi"][1].item()) == pytest.approx(0.375, abs=1e-12)

        # 4. Snapshot before switch -> run switch -> restore -> replay gives bit-exact parity
        ctl_snap = AIOM3Controller(
            net, device=torch.device("cpu"), amp=False, track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1
        )
        ctl_snap.reset(SimpleNamespace(units="normalized"))
        o_s0 = _make_step_obs(
            x=torch.zeros(1, 1),
            y=torch.zeros(1, 1),
            old_target=torch.full((1, 1), 0.5),
            unit="normalized",
            frame_id=torch.tensor([[77]], dtype=torch.long),
            has_prev_ach=False,
            mode_e=False,
        )
        ctl_snap.act(o_s0)
        snap = ctl_snap.snapshot_state()

        o_sw = _make_step_obs(
            x=torch.full((1, 1), 0.25),
            y=torch.full((1, 1), 0.375 * 0.25),
            old_target=torch.full((1, 1), 0.5),
            unit="normalized",
            frame_id=torch.tensor([[0]], dtype=torch.long),
            has_prev_ach=True,
            mode_e=True,
        )
        act_first = ctl_snap.act(o_sw)
        pm_first = ctl_snap.get_phys_moments()
        assert pm_first is not None and int(pm_first.coord_epoch.item()) == 1 and float(pm_first.C_xy.item()) == 0.0

        # Restore to pre-switch snapshot and replay BOTH the switch branch and the non-switch branch
        ctl_snap.restore_state(snap)
        act_replay = ctl_snap.act(o_sw)
        pm_replay = ctl_snap.get_phys_moments()
        assert pm_replay is not None
        assert torch.equal(act_first, act_replay)
        assert torch.equal(pm_first.coord_epoch, pm_replay.coord_epoch)
        assert torch.equal(pm_first.C_xy, pm_replay.C_xy)
        assert torch.equal(pm_first.C_x, pm_replay.C_x)

        ctl_snap.restore_state(snap)
        o_stay = _make_step_obs(
            x=torch.full((1, 1), 0.25),
            y=torch.full((1, 1), 0.375 * 0.25),
            old_target=torch.full((1, 1), 0.5),
            unit="normalized",
            frame_id=torch.tensor([[77]], dtype=torch.long),
            has_prev_ach=True,
            mode_e=False,
        )
        ctl_snap.act(o_stay)
        pm_stay = ctl_snap.get_phys_moments()
        assert pm_stay is not None
        assert int(pm_stay.coord_epoch.item()) == 0
        assert float(pm_stay.C_xy.item()) == pytest.approx(0.0625)
    finally:
        torch.set_num_threads(prev_threads)
