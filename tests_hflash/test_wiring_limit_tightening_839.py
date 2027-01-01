"""Regression test for Issue #839: dynamic write-point limit tightening between issue and settlement.

Verifies the three separate acceptance invariants under `ordered_pipelined` + `no_send` when
dynamic lower bounds tighten while a compliant idle-issued request is in flight:
  (a) issued command step satisfies `|cmd_delta| <= mv_write_point_slew` at issue time,
  (b) adoption-time re-clamping places `mv_write_point_pos` inside `[mv_write_point_lo, mv_write_point_hi]`
      and marks `WiringSimState.last_settled_clipped == True` (without adding any new `Obs` fields), and
  (c) physical actuator movement obeys `|mv_pos[t+1] - mv_pos[t]| <= mv_slew` on every tick with zero
      physical overspeed.

Standalone `hflash` test (zero `aio` imports).
"""
from __future__ import annotations

import pytest
import torch

from hflash import observe, reset, step
from hflash.plants import prior
from hflash.protocol.obs import OBS_KEYS
from hflash.wiring import SETTLE_ADOPTED
from hflash.work_order import WorkOrderRecipe, compile_work_order


def test_issue_839_dynamic_limit_tightening_in_flight_reclamp_and_three_invariants() -> None:
    """Exact #839 minimal reproduction: idle -0.03x step jumps wp_pos 4.3977x on tightened lo,
    while physical mv_pos strictly obeys 1.0x mv_slew with zero overspeed and zero new obs fields."""
    torch.set_num_threads(1)

    p = prior.build(
        5,
        seed=839631013,
        dims=(12, 5),
        family="standard_v2",
        quiet=False,
        permute_slots=True,
    )
    r = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_direct",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(5,),
        in_flight_policies=("ordered_pipelined",),
        zero_delta_policy="no_send",
        auth_event_prob=0.0,
        slow_sensor_prob=0.0,
        readback_modes=("normal",),
        plan_steps=720,
        fixed_nseg=max(1, int(p.nseg)),
        expose_role_to_policy=True,
    )
    b = compile_work_order(p, r, seed=839631187, calm_reset=False).batch.select_units(
        torch.tensor([2, 2])
    )
    assert b.mv_perm is not None
    assert b.wiring_spec is not None
    canon_mv_idx = int(b.mv_perm[0, 2].item())
    assert int(b.mv_perm[1, 2].item()) == canon_mv_idx

    s = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed")

    snaps: dict[int, dict[str, torch.Tensor]] = {}
    issue_step_ratio_467: float | None = None
    settled_clipped_pub_472: torch.Tensor | None = None
    settled_clipped_canon_472: torch.Tensor | None = None
    settled_status_canon_472: int | None = None
    sent_clipped_467: bool | None = None
    max_mv_step_ratio = 0.0
    prev_mv_pos: torch.Tensor | None = None

    for k in range(474):
        o = observe(b, s, k, units="physical")
        if k == 0:
            # #839 contract: ZERO new observation fields added
            assert len(OBS_KEYS) == 36
            assert "mv_last_settled_clipped" not in o

        v = o["mv_write_point_pos"][:, 2]
        d = o["mv_write_point_slew"][:, 2]
        lo = o["mv_write_point_lo"][:, 2]
        hi = o["mv_write_point_hi"][:, 2]
        mv_pos = o["mv_pos"]
        mv_slew = o["mv_slew"]

        # Invariant (c): physical actuator slew <= 1.0 * mv_slew on EVERY tick across all active MVs
        if prev_mv_pos is not None:
            active_mv = o["mv_mask"] > 0.5
            ratios = ((mv_pos - prev_mv_pos).abs() / mv_slew.clamp_min(1e-12))[active_mv]
            step_max_ratio = float(ratios.max().item())
            assert step_max_ratio <= 1.0 + 1e-5, (
                f"Physical actuator overspeed at tick {k}: max |du|/mv_slew = {step_max_ratio}"
            )
            max_mv_step_ratio = max(max_mv_step_ratio, step_max_ratio)
        prev_mv_pos = mv_pos.clone()

        x = torch.zeros_like(o["mv_pos"])
        if k in range(431, 467, 6):
            x[:, 2] = torch.clamp(torch.full_like(v, 0.215), v - 0.7 * d, v + 0.7 * d)
            x[abs(x[:, 2] - v) < 1e-5, 2] = 0.0
        if k == 467:
            x[0, 2] = v[0] - 0.03 * d[0]

        send = x != 0
        assert not o["mv_pending_count"][send].any()
        assert o["mv_issue_eligible"][send].all()

        if k in (467, 472, 473):
            snaps[k] = {
                "lo": lo.clone(),
                "hi": hi.clone(),
                "wp_pos": v.clone(),
                "wp_slew": d.clone(),
                "mv_pos": mv_pos[:, 2].clone(),
                "mv_slew": mv_slew[:, 2].clone(),
            }

        s, out = step(b, s, x, k, command_mode="absolute", command_mask=send)
        assert not bool((out.fail | out.trip).any())
        ws = s.wiring_state
        assert ws is not None

        if k == 467:
            # Invariant (a): issued command step strictly obeys 0.03 * wp_slew <= wp_slew with no issue-time clip
            sent_delta = float((ws.last_sent_target_clipped[0, canon_mv_idx] - ws.last_sent_base[0, canon_mv_idx]).abs().item())
            wp_slew_467 = float(d[0].item())
            issue_step_ratio_467 = sent_delta / wp_slew_467
            sent_clipped_467 = bool(ws.last_sent_clipped[0, canon_mv_idx].item())
        if k == 472:
            settled_clipped_canon_472 = ws.last_settled_clipped.clone()
            settled_clipped_pub_472 = ws.last_settled_clipped.gather(1, b.mv_perm).clone()
            settled_status_canon_472 = int(ws.last_settled_status[0, canon_mv_idx].item())

    # 1. Exact reproduction of ticks 467, 472, 473 from Issue #839
    assert snaps[467]["lo"][0].item() == pytest.approx(0.05, abs=1e-6)
    assert snaps[467]["lo"][1].item() == pytest.approx(0.05, abs=1e-6)
    assert snaps[467]["wp_pos"][0].item() == pytest.approx(0.215, abs=1e-6)
    assert snaps[467]["wp_pos"][1].item() == pytest.approx(0.215, abs=1e-6)
    assert snaps[467]["mv_pos"][0].item() == pytest.approx(0.215, abs=1e-6)
    assert snaps[467]["mv_pos"][1].item() == pytest.approx(0.215, abs=1e-6)
    wp_slew = float(snaps[467]["wp_slew"][0].item())
    mv_slew = float(snaps[467]["mv_slew"][0].item())
    assert wp_slew == pytest.approx(0.04562029, abs=1e-6)
    assert mv_slew == pytest.approx(0.04562029, abs=1e-6)

    assert snaps[472]["lo"][0].item() == pytest.approx(0.415625, abs=1e-6)
    assert snaps[472]["lo"][1].item() == pytest.approx(0.415625, abs=1e-6)
    assert snaps[472]["wp_pos"][0].item() == pytest.approx(0.215, abs=1e-6)
    assert snaps[472]["wp_pos"][1].item() == pytest.approx(0.215, abs=1e-6)
    assert snaps[472]["mv_pos"][0].item() == pytest.approx(0.215, abs=1e-6)
    assert snaps[472]["mv_pos"][1].item() == pytest.approx(0.215, abs=1e-6)

    assert snaps[473]["lo"][0].item() == pytest.approx(0.415625, abs=1e-6)
    assert snaps[473]["wp_pos"][0].item() == pytest.approx(0.415625, abs=1e-6)
    assert snaps[473]["wp_pos"][1].item() == pytest.approx(0.215, abs=1e-6)

    # A's write-point jumps ~4.3977 * wp_slew (> 2x!) purely from adoption-time dynamic limit tightening
    wp_jump_steps = abs(float(snaps[473]["wp_pos"][0].item()) - float(snaps[472]["wp_pos"][0].item())) / wp_slew
    assert wp_jump_steps == pytest.approx(4.397714, abs=1e-3)
    assert wp_jump_steps > 2.0

    # 2. Invariant (a): issued request step at tick 467 was compliant (0.03 * wp_slew <= 1.0 * wp_slew)
    assert issue_step_ratio_467 is not None
    assert issue_step_ratio_467 == pytest.approx(0.03, abs=1e-4)
    assert issue_step_ratio_467 <= 1.0 + 1e-6
    assert sent_clipped_467 is False

    # 3. Invariant (b): adoption re-clamp sets last_settled_clipped == True on A (False on B)
    #    and lands A's adopted write-point strictly inside current [mv_write_point_lo, mv_write_point_hi]
    assert settled_status_canon_472 == SETTLE_ADOPTED
    assert settled_clipped_canon_472 is not None and settled_clipped_pub_472 is not None
    assert bool(settled_clipped_canon_472[0, canon_mv_idx].item()) is True
    assert bool(settled_clipped_canon_472[1, canon_mv_idx].item()) is False
    assert bool(settled_clipped_pub_472[0, 2].item()) is True
    assert bool(settled_clipped_pub_472[1, 2].item()) is False
    assert float(snaps[473]["lo"][0].item()) - 1e-6 <= float(snaps[473]["wp_pos"][0].item()) <= float(snaps[473]["hi"][0].item()) + 1e-6

    # 4. Invariant (c): physical valve mv_pos moves by exact 1.0 * mv_slew for BOTH A and B with zero overspeed
    assert snaps[473]["mv_pos"][0].item() == pytest.approx(0.2606203, abs=1e-6)
    assert snaps[473]["mv_pos"][1].item() == pytest.approx(0.2606203, abs=1e-6)
    for u_i in (0, 1):
        mv_delta_steps = abs(float(snaps[473]["mv_pos"][u_i].item()) - float(snaps[472]["mv_pos"][u_i].item())) / mv_slew
        assert mv_delta_steps == pytest.approx(1.0, abs=1e-5)
    assert max_mv_step_ratio <= 1.0 + 1e-5
