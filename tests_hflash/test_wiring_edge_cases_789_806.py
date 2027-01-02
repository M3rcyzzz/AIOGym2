"""Targeted regression tests for HFlash wiring & stepping issues #789, #794, #797, #798, #799, #806
and Python 3.10 / PyTorch 2.14 zero-lift history recording.

Standalone `hflash` tests only (zero `aio` imports).
"""
from __future__ import annotations

import pytest
import torch

from hflash.control.baselines import StaticMPC
from hflash.core.step import observe, reset, step
from hflash.core.types import CapSpec
from hflash.plants import prior
from hflash.wiring import (
    AUTH_EV_REVOKE,
    SETTLE_ADOPTED,
    SETTLE_EXPIRED,
    SETTLE_REJECTED_EPOCH,
    AuthScheduleSpec,
    ChannelWiringSpec,
    ReadbackSpec,
    compile_wiring_recipe,
    compute_wired_readback_same_dim,
    compute_wired_write_point_readback_same_dim,
    switch_channel_write_point,
)
from hflash.work_order import WorkOrderRecipe, compile_work_order


# ---------------------------------------------------------------------------
# Issue #789: outer_pi_sp write-point achieved must not rescale lower-layer
# actuator_pos / pid_output into SP units
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("units", ["physical", "normalized"])
def test_issue_789_outer_pi_sp_write_point_achieved_never_rescales_lower_layer_readback(
    units: str,
) -> None:
    results: dict[str, dict[str, float]] = {}
    for src in ("sp_readback", "actuator_pos", "pid_output", "none"):
        raw = prior.build(1, dims=(1, 1, 1, 0), family="standard_v2", seed=64332851)
        port = ChannelWiringSpec(
            mv_idx=0,
            physical_device_id="flow",
            write_tag="FIC.REMOTE_SP",
            role="outer_pi_sp",
            write_unit="t/h",
            write_offset=20.0,
            write_scale=80.0,
            sp_lo=23.0,
            sp_hi=97.0,
            inner_pv_idx=0,
            kp=0.18 * float(raw.c["psign"][0, 0]),
            ti=26.0,
            readback_source=src,  # type: ignore[arg-type]
        )
        b = compile_wiring_recipe(raw, [port])

        # Lower-layer actuator comparability vs upper-layer write-point comparability
        act_same = bool(compute_wired_readback_same_dim(b)[0, 0].item())
        wp_same = bool(compute_wired_write_point_readback_same_dim(b)[0, 0].item())
        assert act_same is (src in ("actuator_pos", "pid_output"))
        assert wp_same is (src == "sp_readback")

        st = reset(b, cold_start_prev_u="current")
        obs_prev = observe(b, st, 0, units=units, include_wiring_role=True)
        for k in range(10):
            st, _ = step(b, st, torch.full_like(st.u, 0.42), k)
            obs_cur = observe(b, st, k + 1, units=units, include_wiring_role=True)
            # Cross-tick continuity for both write-point pos and write-point achieved
            assert torch.equal(obs_prev["mv_write_point_pos"], obs_cur["mv_write_point_prev_pos"])
            assert torch.equal(obs_prev["mv_write_point_achieved"], obs_cur["mv_write_point_prev_achieved"])
            # For outer_pi_sp with actuator_pos / pid_output / none, mv_write_point_achieved MUST
            # fall back to mv_write_point_pos (never scaling valve position or PID output as SP!)
            assert torch.equal(obs_cur["mv_write_point_achieved"], obs_cur["mv_write_point_pos"])
            assert torch.equal(obs_cur["mv_write_point_prev_achieved"], obs_cur["mv_write_point_prev_pos"])
            obs_prev = obs_cur

        results[src] = {
            "ach_same_dim": float(obs_prev["mv_ach_same_dim"].item()),
            "sp_rb_known": float(obs_prev["mv_sp_readback_known"].item()),
            "wp_pos": float(obs_prev["mv_write_point_pos"].item()),
            "wp_ach": float(obs_prev["mv_write_point_achieved"].item()),
        }

    # Lower-layer mv_ach_same_dim contract preserved; sp_readback_known distinguishes true SP feedback
    assert results["sp_readback"]["ach_same_dim"] == 0.0
    assert results["sp_readback"]["sp_rb_known"] == 1.0
    assert results["actuator_pos"]["ach_same_dim"] == 1.0
    assert results["actuator_pos"]["sp_rb_known"] == 0.0
    assert results["pid_output"]["ach_same_dim"] == 1.0
    assert results["pid_output"]["sp_rb_known"] == 0.0
    assert results["none"]["ach_same_dim"] == 0.0
    assert results["none"]["sp_rb_known"] == 0.0

    # All 4 readback sources agree identically on effective SP & zero spurious write-point gap
    ref_pos = results["sp_readback"]["wp_pos"]
    for src in ("sp_readback", "actuator_pos", "pid_output", "none"):
        assert results[src]["wp_pos"] == pytest.approx(ref_pos, abs=1e-6)
        assert results[src]["wp_ach"] == pytest.approx(ref_pos, abs=1e-6)


def test_issue_789_outer_pi_sp_delayed_sp_readback_reflected_in_write_point_achieved() -> None:
    raw = prior.build(1, dims=(1, 1, 1, 0), family="standard_v2", seed=64332852)
    port = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="flow",
        write_tag="FIC.REMOTE_SP",
        role="outer_pi_sp",
        write_unit="t/h",
        write_offset=20.0,
        write_scale=80.0,
        sp_lo=23.0,
        sp_hi=97.0,
        inner_pv_idx=0,
        kp=0.18 * float(raw.c["psign"][0, 0]),
        ti=26.0,
        readback_source="sp_readback",
    )
    rb = ReadbackSpec.from_modes([["delayed"]], delay_ticks=[[2]], device="cpu")
    b = compile_wiring_recipe(raw, [port], readback_spec=rb)
    st = reset(b, cold_start_prev_u="current")
    obs0 = observe(b, st, 0, units="physical")
    sp0 = float(obs0["mv_write_point_pos"].item())
    st, _ = step(b, st, torch.full_like(st.u, 0.5), 0)
    obs1 = observe(b, st, 1, units="physical")
    # Effective SP moved at k=0->1, while 2-tick-delayed SP readback still holds sp0
    assert float(obs1["mv_write_point_pos"].item()) > sp0 + 1e-4
    assert float(obs1["mv_write_point_achieved"].item()) == pytest.approx(sp0, abs=1e-5)
    assert float(obs1["mv_write_point_achieved"].item()) == pytest.approx(
        float(obs1["mv_write_point_sp_readback"].item()), abs=1e-5
    )


# ---------------------------------------------------------------------------
# Issue #794: Stale-epoch SETTLE_REJECTED_EPOCH after auth re-grant must NOT
# poison current-epoch mv_confirmed / mv_issue_eligible
# ---------------------------------------------------------------------------
def test_issue_794_stale_epoch_rejection_after_regrant_does_not_lock_new_window() -> None:
    torch.set_num_threads(1)
    raw = prior.build(1, seed=77231803, dims=(1, 1, 1, 0), family="standard_v2", permute_slots=False)
    ch = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="V",
        write_tag="V",
        write_unit="%",
        role="direct_actuator",
        period_ticks=4,
        delay_ticks=3,
        zero_delta_policy="no_send",
    )
    sched = AuthScheduleSpec(
        active=torch.ones((1, 1, 1), dtype=torch.bool),
        kind=torch.tensor([[AUTH_EV_REVOKE]]),
        k0=torch.tensor([[1]]),
        dur=torch.tensor([[1]]),
    )
    b = compile_wiring_recipe(raw, [[ch]], auth_schedule=sched)

    for mode in ("gated", "static_gated", "static"):
        s = reset(b)
        ctl = StaticMPC.from_batch(b)
        ctl.reset(b.public_spec(units="physical"))
        eligible = blocked = adopted = sent = 0
        k3_status = -1
        k4_confirmed = -1
        k4_eligible = -1

        for k in range(720):
            o = observe(b, s, k, units="physical")
            e = o["mv_issue_eligible"]
            if k == 4:
                k4_confirmed = int(o["mv_confirmed"].item())
                k4_eligible = int(e.item())
            a = 0.2 * e if mode == "gated" else ctl.act(o)
            if mode == "static_gated":
                a = e * a
            s, r = step(b, s, a, k)
            w = s.wiring_state
            assert w is not None
            assert not (r.trip | r.fail).any()
            if k == 3:
                k3_status = int(w.last_settled_status.item())
            if k >= 4:
                eligible += int(e.item())
                sent += int((w.last_sent_request_id >= 0).item())
                blocked += int(((e == 0) & (w.last_sent_request_id >= 0)).item())
                adopted += int((w.last_settled_status == SETTLE_ADOPTED).item())

        assert k3_status == SETTLE_REJECTED_EPOCH
        assert int(s.wiring_state.settled_rejected_epoch_count.item()) == 1
        assert int(s.wiring_state.rejected_stale_epoch_count.item()) == 1
        assert k4_confirmed == 1
        assert k4_eligible == 1
        assert eligible == 179
        assert sent == 179
        assert blocked == 0
        assert adopted == 179


def test_issue_794_current_epoch_expiry_still_clears_confirmed() -> None:
    raw = prior.build(1, seed=77231804, dims=(1, 1, 1, 0), family="standard_v2", permute_slots=False)
    ch = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="V",
        write_tag="V",
        write_unit="%",
        role="direct_actuator",
        period_ticks=1,
        delay_ticks=2,
        zero_delta_policy="no_send",
    )
    b = compile_wiring_recipe(raw, [[ch]])
    st = reset(b, calm=True)
    # Issue a packet at k=0 whose valid_until_tick=1 expires before deliver_tick=2 (same epoch!)
    st, _ = step(b, st, torch.full_like(st.u, 0.2), 0, valid_until_tick=1, calm=True)
    st, _ = step(b, st, torch.zeros_like(st.u), 1, calm=True)
    st, _ = step(b, st, torch.zeros_like(st.u), 2, calm=True)
    assert st.wiring_state is not None
    assert int(st.wiring_state.last_settled_status.item()) == SETTLE_EXPIRED
    o3 = observe(b, st, 3, units="physical")
    assert float(o3["mv_confirmed"].item()) == 0.0
    assert float(o3["mv_issue_eligible"].item()) == 0.0


# ---------------------------------------------------------------------------
# Issue #797: mv_write_point_slew is per-request step cap relative to issue base;
# unified ordered_pipelined anchors on last_sent_target when pending so EVERY
# consecutive settlement obeys <= 1*slew (no 2x even/odd lane split!) and
# lower-layer mv_pos ALWAYS <= 1*mv_slew
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "policy,zdp,delay,expected_peak_ratio",
    [
        ("ordered_pipelined", "no_send", 1, 0.75),
        ("ordered_pipelined", "no_send", 3, 0.75),
        ("ordered_pipelined", "no_send", 0, 0.75),
        ("single_in_flight", "no_send", 1, 0.75),
        ("ordered_pipelined", "hold_last_sent", 1, 0.75),
    ],
)
@pytest.mark.parametrize("units", ["physical", "normalized"])
def test_issue_797_per_request_slew_and_pipelined_settlement_contract(
    policy: str,
    zdp: str,
    delay: int,
    expected_peak_ratio: float,
    units: str,
) -> None:
    torch.set_num_threads(1)
    p = prior.build(1, seed=776501, dims=(12, 5), family="standard_v2", permute_slots=True)
    r = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_direct",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(delay,),
        in_flight_policies=(policy,),  # type: ignore[arg-type]
        zero_delta_policy=zdp,  # type: ignore[arg-type]
        readback_modes=("normal",),
        plan_steps=60,
        fixed_nseg=max(1, int(p.nseg)),
    )
    b = compile_work_order(p, r, seed=776502).batch
    s = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed")

    peak_wp_ratio = 0.0
    max_mv_ratio = 0.0
    actions = (0.75, -0.75) + (0.0,) * (delay + 2)
    for k, v in enumerate(actions):
        o = observe(b, s, k, units=units, include_wiring_role=True)
        wp_slew = float(o["mv_write_point_slew"][0, 3].item())
        mv_slew = float(o["mv_slew"][0, 3].item())
        dw = abs(float(o["mv_write_point_pos"][0, 3].item()) - float(o["mv_write_point_prev_pos"][0, 3].item()))
        du = abs(float(o["mv_pos"][0, 3].item()) - float(o["mv_prev_pos"][0, 3].item()))
        peak_wp_ratio = max(peak_wp_ratio, dw / wp_slew)
        max_mv_ratio = max(max_mv_ratio, du / mv_slew)

        a = torch.zeros_like(o["mv_write_point_pos"])
        if float(o["mv_issue_eligible"][0, 3].item()) > 0.5:
            a[0, 3] = v
        s, _ = step(b, s, a, k)
        ws = s.wiring_state
        assert ws is not None
        # Every individual sent packet strictly obeys |target_clipped - issue_base| <= wp_slew
        if bool(ws.last_packet_sent.any().item()):
            sent_delta = (ws.last_sent_target_clipped - ws.last_sent_base).abs()
            step_eng_c = b.c["slew"] * b.wiring_spec.write_scale
            assert bool((sent_delta[ws.last_packet_sent] <= step_eng_c[ws.last_packet_sent] + 1e-6).all().item())

    assert peak_wp_ratio == pytest.approx(expected_peak_ratio, abs=1e-4)
    # Lower-layer actuator NEVER exceeds 1.0x mv_slew in any regime!
    assert max_mv_ratio <= 1.0 + 1e-5


# ---------------------------------------------------------------------------
# Issue #798: Direct write-point bounds clip strictly to advertised
# [mv_write_point_lo, mv_write_point_hi] at both enqueue and adoption
# ---------------------------------------------------------------------------
def test_issue_798_direct_write_point_clips_to_public_lo_hi_bounds() -> None:
    torch.set_num_threads(1)
    plant = prior.build(1, seed=776501, dims=(24, 10), family="standard_v2", permute_slots=True)
    recipe = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_direct",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        in_flight_policies=("ordered_pipelined",),
        zero_delta_policy="no_send",
        plan_steps=60,
        readback_modes=("normal",),
        fixed_nseg=max(1, int(plant.nseg)),
    )
    batch = compile_work_order(plant, recipe, seed=776502).batch

    # Upper bound clipping (+1.0 repeated -> both wp_pos and mv_pos stop at mv_write_point_hi=0.95)
    state = reset(batch, cold_start_prev_u="current", cold_start_held_sample="observed")
    j_hi = -1
    for k in range(4):
        o = observe(batch, state, k, units="physical", include_wiring_role=True)
        x, d, hi = o["mv_write_point_pos"], o["mv_write_point_slew_nom"], o["mv_write_point_hi"]
        ok = (o["mv_issue_eligible"] > 0.5) & (o["mv_lim_conflict"] < 0.5)
        if k == 0:
            room = (hi - x) / d.clamp_min(1e-12)
            eligible = ok & (o["wiring_role_id"] == 0) & (room > 1.0)
            j_hi = int(torch.where(eligible, room, torch.inf)[0].argmin())
        assert float(x[0, j_hi].item()) <= float(hi[0, j_hi].item()) + 1e-6
        assert float(x[0, j_hi].item()) == pytest.approx(float(o["mv_pos"][0, j_hi].item()), abs=1e-6)
        if k < 3:
            a = torch.zeros_like(x)
            a[0, j_hi] = 1.0
            state, _ = step(batch, state, a, k)
    o3 = observe(batch, state, 3, units="physical")
    assert float(o3["mv_write_point_pos"][0, j_hi].item()) == pytest.approx(0.95, abs=1e-6)
    assert float(o3["mv_pos"][0, j_hi].item()) == pytest.approx(0.95, abs=1e-6)
    assert state.wiring_state is not None
    assert bool(state.wiring_state.last_sent_clipped.any().item())
    assert bool(state.wiring_state.last_settled_clipped.any().item())

    # Symmetric lower bound clipping (-1.0 repeated -> stops at mv_write_point_lo=0.05)
    state_lo = reset(batch, cold_start_prev_u="current", cold_start_held_sample="observed")
    for k in range(10):
        o = observe(batch, state_lo, k, units="physical")
        x, lo = o["mv_write_point_pos"], o["mv_write_point_lo"]
        assert float(x[0, j_hi].item()) >= float(lo[0, j_hi].item()) - 1e-6
        assert float(x[0, j_hi].item()) == pytest.approx(float(o["mv_pos"][0, j_hi].item()), abs=1e-6)
        a = torch.zeros_like(x)
        a[0, j_hi] = -1.0
        state_lo, _ = step(batch, state_lo, a, k)
    o_end = observe(batch, state_lo, 10, units="physical")
    assert float(o_end["mv_write_point_pos"][0, j_hi].item()) == pytest.approx(0.05, abs=1e-6)
    assert float(o_end["mv_pos"][0, j_hi].item()) == pytest.approx(0.05, abs=1e-6)

    # Absolute mode & CapSpec(narrow_lim=True) also strictly clip to [mv_write_point_lo, mv_write_point_hi]
    raw1 = prior.build(1, seed=776509, dims=(4, 2), family="standard_v2", permute_slots=False)
    cap = CapSpec(
        active=torch.ones((1, 2), dtype=torch.bool),
        k0=torch.zeros((1, 2), dtype=torch.long),
        dur=torch.full((1, 2), 16, dtype=torch.long),
        cap_lo=torch.full((1, 2), 0.20),
        cap_hi=torch.full((1, 2), 0.80),
        expose_obs=torch.ones((1,), dtype=torch.bool),
        narrow_lim=torch.ones((1,), dtype=torch.bool),
    )
    b_cap = compile_wiring_recipe(
        raw1.with_cap(cap),
        [
            ChannelWiringSpec(j, f"V{j}", f"V{j}.CMD", "%", "direct_actuator", delay_ticks=0, write_scale=100.0)
            for j in range(2)
        ],
    )
    st_c = reset(b_cap, calm=True)
    o0_c = observe(b_cap, st_c, 0, units="physical")
    assert float(o0_c["mv_write_point_lo"][0, 0].item()) == pytest.approx(20.0, abs=1e-5)
    assert float(o0_c["mv_write_point_hi"][0, 0].item()) == pytest.approx(80.0, abs=1e-5)
    st_c, _ = step(b_cap, st_c, torch.tensor([[99.0, 1.0]]), 0, command_mode="absolute", calm=True)
    o1_c = observe(b_cap, st_c, 1, units="physical")
    assert st_c.wiring_state is not None
    # Enqueue & adoption strictly clip the requested target to [20.0, 80.0], while direct_actuator
    # mv_write_point_pos stays synced to post-slew mv_pos (zero hidden windup #867).
    assert float(st_c.wiring_state.last_sent_target_clipped[0, 0].item()) == pytest.approx(80.0, abs=1e-5)
    assert float(st_c.wiring_state.last_sent_target_clipped[0, 1].item()) == pytest.approx(20.0, abs=1e-5)
    assert float(st_c.wiring_state.adopted_cmd[0, 0].item()) == pytest.approx(80.0, abs=1e-5)
    assert float(st_c.wiring_state.adopted_cmd[0, 1].item()) == pytest.approx(20.0, abs=1e-5)
    assert float(o1_c["mv_write_point_pos"][0, 0].item()) == pytest.approx(float(o1_c["mv_pos"][0, 0].item()) * 100.0, abs=1e-4)
    assert float(o1_c["mv_write_point_pos"][0, 1].item()) == pytest.approx(float(o1_c["mv_pos"][0, 1].item()) * 100.0, abs=1e-4)
    for k_c in range(1, 12):
        st_c, _ = step(b_cap, st_c, torch.tensor([[99.0, 1.0]]), k_c, command_mode="absolute", calm=True)
    o_end_c = observe(b_cap, st_c, 12, units="physical")
    assert float(o_end_c["mv_write_point_pos"][0, 0].item()) == pytest.approx(80.0, abs=1e-5)
    assert float(o_end_c["mv_write_point_pos"][0, 1].item()) == pytest.approx(20.0, abs=1e-5)
    assert float(o_end_c["mv_pos"][0, 0].item()) == pytest.approx(0.80, abs=1e-5)
    assert float(o_end_c["mv_pos"][0, 1].item()) == pytest.approx(0.20, abs=1e-5)


# ---------------------------------------------------------------------------
# Issue #799: request_id type/dtype rejection (bool/float) & negative Tensor
# request_id never occupies in_flight queue; unselected -1 padding allowed
# ---------------------------------------------------------------------------
def test_issue_799_request_id_validation_and_zero_queue_occupation() -> None:
    torch.set_num_threads(1)
    p = prior.build(1, seed=776501, dims=(24, 10), family="standard_v2", permute_slots=True)
    recipe = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_direct",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(3,),
        in_flight_policies=("ordered_pipelined",),
        zero_delta_policy="no_send",
        readback_modes=("normal",),
        plan_steps=60,
        fixed_nseg=max(1, int(p.nseg)),
    )
    b = compile_work_order(p, recipe, seed=776502).batch
    j = 3

    def _run_with_rid(rid):
        s = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed")
        o0 = observe(b, s, 0, units="physical", include_wiring_role=True)
        x, d = o0["mv_write_point_pos"], o0["mv_write_point_slew_nom"]
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[0, j] = True
        assert o0["mv_issue_eligible"][0, j] > 0.5
        cmd = x + 0.8 * d
        s, _ = step(b, s, cmd, 0, command_mode="absolute", command_mask=mask, request_id=rid)
        pending = float(observe(b, s, 1, units="physical")["mv_pending_count"][0, j].item())
        sent_cnt = int(s.wiring_state.packets_sent_count.sum().item())
        for k in (1, 2, 3):
            s, _ = step(b, s, torch.zeros_like(x), k, command_mode="absolute", command_mask=torch.zeros_like(mask))
        o4 = observe(b, s, 4, units="physical")
        delta_steps = float(((o4["mv_write_point_pos"] - x) / d)[0, j].item())
        return pending, sent_cnt, delta_steps, s.wiring_state

    # 1. Valid positive Python int -> enqueues and settles
    pend, scnt, dsteps, ws_ok = _run_with_rid(19)
    assert pend == 1.0
    assert scnt == 1
    assert dsteps == pytest.approx(0.8, abs=1e-4)
    assert int(ws_ok.adopted_request_id.max().item()) == 19

    # 2. Invalid Python int, bool, float, non-integer Tensor -> immediate ValueError
    for bad_rid in (-1, True, False, 37.8, torch.tensor(37.8), torch.tensor(True)):
        with pytest.raises(ValueError):
            _run_with_rid(bad_rid)

    # 3. Negative integer Tensor shapes -> NEVER occupy in_flight queue (pending=0, sent=0, moved=0)
    for neg_t in (
        torch.tensor(-1),
        torch.tensor(-8),
        torch.tensor([-1]),
        torch.full((1, b.nmv), -1, dtype=torch.long),
    ):
        pend, scnt, dsteps, ws_neg = _run_with_rid(neg_t)
        assert pend == 0.0
        assert scnt == 0
        assert dsteps == pytest.approx(0.0, abs=1e-7)
        assert bool((ws_neg.last_sent_request_id == -1).all().item())
        assert int(ws_neg.next_request_id.item()) == 1

    # 4. Mixed 2D Tensor: unselected padding slots carry -1 while selected slot j=3 carries 19 -> succeeds!
    mixed_rid = torch.full((1, b.nmv), -1, dtype=torch.long)
    mixed_rid[0, j] = 19
    pend_m, scnt_m, dsteps_m, ws_m = _run_with_rid(mixed_rid)
    assert pend_m == 1.0
    assert scnt_m == 1
    assert dsteps_m == pytest.approx(0.8, abs=1e-4)
    assert int(ws_m.adopted_request_id.max().item()) == 19

    # 5. Atomic linked group with one negative request_id member -> entire group suppressed at enqueue
    raw_g = prior.build(1, seed=776511, dims=(2, 2), family="standard_v2", permute_slots=False)
    b_grp = compile_wiring_recipe(
        raw_g,
        [
            ChannelWiringSpec(
                mv_idx=idx,
                physical_device_id=f"G{idx}",
                write_tag=f"G{idx}.CMD",
                write_unit="%",
                role="direct_actuator",
                delay_ticks=2,
                linked_group_id="pair",
                write_scale=100.0,
            )
            for idx in (0, 1)
        ],
    )
    st_g = reset(b_grp, calm=True)
    st_g, _ = step(
        b_grp,
        st_g,
        torch.tensor([[45.0, 55.0]]),
        0,
        command_mode="absolute",
        request_id=torch.tensor([[10, -1]], dtype=torch.long),
        calm=True,
    )
    assert st_g.wiring_state is not None
    assert int(st_g.wiring_state.pending_count.sum().item()) == 0
    assert int(st_g.wiring_state.packets_sent_count.sum().item()) == 0


# ---------------------------------------------------------------------------
# Issue #806: Tiny positive write_scale (e.g. 1e-13) preserves direction,
# normalized displacement, and lower-layer drive; unsupported scales error at compile time
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("plant_dtype", [torch.float64, torch.float32])
def test_issue_806_tiny_write_scale_invariance_and_compile_time_range_guard(
    plant_dtype: torch.dtype,
) -> None:
    torch.set_num_threads(1)
    plant = prior.build(
        1,
        seed=791274137,
        dims=(12, 5),
        family="standard_v2",
        dtype=plant_dtype,
        permute_slots=False,
    )

    ref_norm_before = ref_norm_after = ref_drv_after = None
    wire_dtypes = (torch.float64, torch.float32) if plant_dtype == torch.float64 else (torch.float32,)
    for scale in (1.0, 1e-11, 1e-12, 1e-13, 1e-20):
        batch = compile_wiring_recipe(
            plant,
            [
                ChannelWiringSpec(
                    mv_idx=j,
                    physical_device_id=f"V{j}",
                    write_tag=f"V{j}.CMD",
                    write_scale=scale,
                    role="direct_actuator",
                    delay_ticks=0,
                )
                for j in range(plant.nmv)
            ],
        )
        for mode in ("absolute", "delta"):
            for wire in wire_dtypes:
                if mode == "delta" and wire != plant_dtype:
                    continue
                st = reset(batch, cold_start_prev_u="current", cold_start_held_sample="observed")
                o = observe(batch, st, 0, units="physical")
                x, d, lo, hi = (o["mv_write_point_" + key] for key in ("pos", "slew_nom", "lo", "hi"))
                cmd = (x + d / 4).to(wire)
                u = cmd.double()
                valid = (
                    (o["mv_issue_eligible"] == 1)
                    & (o["mv_lim_conflict"] == 0)
                    & (u >= lo.double())
                    & (u <= hi.double())
                    & (x.double() < u)
                    & (u - x.double() <= d.double())
                )
                j = int(torch.where(valid[0])[0][0])
                mask = torch.zeros_like(valid)
                mask[0, j] = True
                norm0 = observe(batch, st, 0, units="normalized")
                action = cmd if mode == "absolute" else torch.full_like(cmd, 0.25)
                nxt, _ = step(batch, st, action, 0, command_mode=mode, command_mask=mask)
                after = observe(batch, nxt, 1, units="physical")
                norm1 = observe(batch, nxt, 1, units="normalized")

                moved = float(((after["mv_write_point_pos"] - x) / d)[0, j].item())
                ratio = float((after["mv_write_point_pos"].double() / u)[0, j].item())
                nb = float(norm0["mv_write_point_pos"][0, j].item())
                na = float(norm1["mv_write_point_pos"][0, j].item())
                da = float(after["mv_pos"][0, j].item())

                tol = 1e-5 if (plant_dtype == torch.float32 or wire == torch.float32) else 1e-12
                assert moved == pytest.approx(0.25, abs=tol)
                assert ratio == pytest.approx(1.0, abs=tol)
                assert float(after["mv_write_point_pos"][0, j].item()) >= float(lo[0, j].item())
                if ref_norm_before is None:
                    ref_norm_before, ref_norm_after, ref_drv_after = nb, na, da
                else:
                    assert nb == pytest.approx(ref_norm_before, abs=tol)
                    assert na == pytest.approx(ref_norm_after, abs=tol)
                    assert da == pytest.approx(ref_drv_after, abs=tol)

    # Compile-time & switch-time range guards reject subnormal/underflowing scales & catastrophic offset loss
    bad_scale = 1e-40 if plant_dtype == torch.float32 else 1e-320
    with pytest.raises(ValueError, match="write_scale"):
        compile_wiring_recipe(
            plant,
            [
                ChannelWiringSpec(
                    mv_idx=j,
                    physical_device_id=f"V{j}",
                    write_tag=f"V{j}.CMD",
                    write_scale=bad_scale if j == 0 else 1.0,
                    role="direct_actuator",
                )
                for j in range(plant.nmv)
            ],
        )

    if plant_dtype == torch.float32:
        with pytest.raises(ValueError, match="precision"):
            compile_wiring_recipe(
                plant,
                [
                    ChannelWiringSpec(
                        mv_idx=j,
                        physical_device_id=f"V{j}",
                        write_tag=f"V{j}.CMD",
                        write_offset=1.0 if j == 0 else 0.0,
                        write_scale=1e-13 if j == 0 else 1.0,
                        role="direct_actuator",
                    )
                    for j in range(plant.nmv)
                ],
            )

        # switch_channel_write_point also validates dtype representability
        b_ok = compile_wiring_recipe(
            plant,
            [
                ChannelWiringSpec(j, f"V{j}", f"V{j}.CMD", "%", "direct_actuator", write_scale=1.0)
                for j in range(plant.nmv)
            ],
        )
        st_ok = reset(b_ok, calm=True)
        with pytest.raises(ValueError, match="write_scale"):
            switch_channel_write_point(
                b_ok,
                st_ok,
                0,
                ChannelWiringSpec(0, "V0", "V0.TINY", "%", "direct_actuator", write_scale=1e-40),
            )
