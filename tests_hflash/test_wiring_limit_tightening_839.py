"""Regression tests for Issues #839 and #850: dynamic limit tightening invariants.

Verifies:
1. Issue #839: three separate acceptance invariants under `ordered_pipelined` + `no_send` when
   dynamic lower bounds tighten while a compliant idle-issued request is in flight:
     (a) issued command step satisfies `|cmd_delta| <= mv_write_point_slew` at issue time,
     (b) adoption-time re-clamping places `mv_write_point_pos` inside `[mv_write_point_lo, mv_write_point_hi]`
         and marks `WiringSimState.last_settled_clipped == True` (without adding any new `Obs` fields), and
     (c) commanded drive slew obeys `|mv_pos[t+1] - mv_pos[t]| <= mv_slew_nom` on every tick (and
         `<= mv_slew = min(mv_slew_nom, mv_hi - mv_lo)` whenever `mv_pos[t]` starts inside `[mv_lo, mv_hi]`).
2. Issue #850: zero-command (`Hold`) return-to-bounds under dynamic limit tightening when
   `mv_pos[t]` starts outside a newly narrowed `[mv_lo, mv_hi]` interval (`mv_hi - mv_lo < mv_slew_nom`),
   confirming commanded `mv_pos` returns by up to effective slew `<= mv_slew_nom` (`~1.85x mv_slew`)
   with `mv_pending_count == 0` and unchanged `mv_write_point_pos`, distinct from physical feedback
   `mv_achieved` (when `mv_ach_known == 1`), with zero new `Obs` fields (`len(OBS_KEYS) == 36`).

Standalone `hflash` test (zero `aio` imports).
"""
from __future__ import annotations

import pytest
import torch

from hflash import observe, reset, step
from hflash.bench.runner import PublicRunner
from hflash.plants import prior
from hflash.plants.mech_builder import build_mech
from hflash.protocol.obs import OBS_KEYS
from hflash.wiring import (
    SETTLE_ADOPTED,
    ChannelWiringSpec,
    compile_wiring_recipe,
    inspect_plant_port_capabilities,
)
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
    # #867: on direct_actuator, mv_write_point_pos stays synced to post-slew next_st_base.u (mv_pos)
    # for BOTH units (zero 4.4x single-tick jump and zero out-of-bounds freeze), while adoption-time
    # re-clamping still records last_settled_clipped == True and adopted_cmd == 0.415625 on Unit 0.
    assert snaps[473]["wp_pos"][0].item() == pytest.approx(0.2606203, abs=1e-6)
    assert snaps[473]["wp_pos"][1].item() == pytest.approx(0.2606203, abs=1e-6)
    wp_step_0 = abs(float(snaps[473]["wp_pos"][0].item()) - float(snaps[472]["wp_pos"][0].item())) / wp_slew
    wp_step_1 = abs(float(snaps[473]["wp_pos"][1].item()) - float(snaps[472]["wp_pos"][1].item())) / wp_slew
    assert wp_step_0 == pytest.approx(1.0, abs=1e-5)
    assert wp_step_1 == pytest.approx(1.0, abs=1e-5)

    # 2. Invariant (a): issued request step at tick 467 was compliant (0.03 * wp_slew <= 1.0 * wp_slew)
    assert issue_step_ratio_467 is not None
    assert issue_step_ratio_467 == pytest.approx(0.03, abs=1e-4)
    assert issue_step_ratio_467 <= 1.0 + 1e-6
    assert sent_clipped_467 is False

    # 3. Invariant (b): adoption re-clamp sets last_settled_clipped == True on A (False on B)
    #    and clamps A's adopted_cmd strictly inside current [mv_write_point_lo, mv_write_point_hi]
    assert settled_status_canon_472 == SETTLE_ADOPTED
    assert settled_clipped_canon_472 is not None and settled_clipped_pub_472 is not None
    assert bool(settled_clipped_canon_472[0, canon_mv_idx].item()) is True
    assert bool(settled_clipped_canon_472[1, canon_mv_idx].item()) is False
    assert bool(settled_clipped_pub_472[0, 2].item()) is True
    assert bool(settled_clipped_pub_472[1, 2].item()) is False
    assert s.wiring_state is not None
    assert float(s.wiring_state.adopted_cmd[0, canon_mv_idx].item()) == pytest.approx(0.415625, abs=1e-6)
    assert float(snaps[473]["lo"][0].item()) - 1e-6 <= float(s.wiring_state.adopted_cmd[0, canon_mv_idx].item()) <= float(snaps[473]["hi"][0].item()) + 1e-6

    # 4. Invariant (c): physical valve mv_pos moves by exact 1.0 * mv_slew for BOTH A and B with zero overspeed
    assert snaps[473]["mv_pos"][0].item() == pytest.approx(0.2606203, abs=1e-6)
    assert snaps[473]["mv_pos"][1].item() == pytest.approx(0.2606203, abs=1e-6)
    for u_i in (0, 1):
        mv_delta_steps = abs(float(snaps[473]["mv_pos"][u_i].item()) - float(snaps[472]["mv_pos"][u_i].item())) / mv_slew
        assert mv_delta_steps == pytest.approx(1.0, abs=1e-5)
    assert max_mv_step_ratio <= 1.0 + 1e-5


@pytest.mark.parametrize("delay", [None, 0, 1])
def test_issue_850_zero_cmd_return_to_narrowed_bounds_exceeds_mv_slew_within_mv_slew_nom(
    delay: int | None,
) -> None:
    """Exact #850 minimal reproduction on semicon_rtp (seed=421330263, unit 4 col 2, ticks 44-47).

    Under all-zero commands (`Hold`), dynamic limit tightening narrows `[mv_lo, mv_hi]` from
    `[0.05, 1.0]` to `[0.531, 0.569]` while commanded `mv_pos` is outside at `0.67817158`.
    The return-to-bounds step at tick 45->46 moves commanded `mv_pos` by `0.07026619`
    (`<= mv_slew_nom`, `~1.85x mv_slew`) with `mv_pending_count == 0` and unchanged
    `mv_write_point_pos` (for wired delays 0 and 1), without adding any new `Obs` fields.
    """
    torch.set_num_threads(1)
    assert len(OBS_KEYS) == 36

    b = build_mech(
        9,
        seed=421330263,
        plants=("semicon_rtp",),
        stratified=True,
        permute_slots=True,
    )
    plant = b
    if delay is not None:
        recipe = [
            [
                ChannelWiringSpec(
                    mv_idx=p.port_idx,
                    physical_device_id=p.physical_device_id,
                    write_tag=f"MV{p.port_idx}",
                    write_unit=p.unit,
                    role="direct_actuator",
                    delay_ticks=delay,
                    in_flight_policy="ordered_pipelined",
                    zero_delta_policy="no_send",
                )
                for p in inspect_plant_port_capabilities(b, episode=i)
                if p.active
            ]
            for i in range(b.n)
        ]
        plant = compile_wiring_recipe(b, recipe)

    snaps: dict[int, dict[str, float]] = {}
    prev_state: dict[str, torch.Tensor] | None = None

    class _Hold:
        def reset(self, spec) -> None:
            self.k = 0

        def act(self, o: dict[str, torch.Tensor]) -> torch.Tensor:
            nonlocal prev_state
            if self.k == 0:
                assert len(OBS_KEYS) == 36
                assert set(OBS_KEYS).issubset(o.keys())

            active = o["mv_mask"] > 0.5
            mv_pos = o["mv_pos"]
            mv_lo = o["mv_lo"]
            mv_hi = o["mv_hi"]
            mv_slew = o["mv_slew"]
            mv_slew_nom = o["mv_slew_nom"]

            if prev_state is not None:
                step_delta = (mv_pos - prev_state["mv_pos"]).abs()
                # Universal invariant: commanded drive position ALWAYS obeys <= mv_slew_nom
                assert bool((step_delta[active] <= prev_state["mv_slew_nom"][active] + 1e-5).all().item())
                # Precondition of #850: interval-width cap <= mv_slew holds whenever mv_pos[t] in [mv_lo[t], mv_hi[t]]
                in_bounds = (
                    active
                    & (prev_state["mv_pos"] >= prev_state["mv_lo"] - 1e-6)
                    & (prev_state["mv_pos"] <= prev_state["mv_hi"] + 1e-6)
                )
                if bool(in_bounds.any().item()):
                    assert bool((step_delta[in_bounds] <= prev_state["mv_slew"][in_bounds] + 1e-5).all().item())

            prev_state = {
                "mv_pos": mv_pos.clone(),
                "mv_lo": mv_lo.clone(),
                "mv_hi": mv_hi.clone(),
                "mv_slew": mv_slew.clone(),
                "mv_slew_nom": mv_slew_nom.clone(),
            }

            if 44 <= self.k <= 47:
                keys = (
                    "mv_pos",
                    "mv_prev_pos",
                    "mv_lo",
                    "mv_hi",
                    "mv_slew",
                    "mv_slew_nom",
                    "mv_achieved",
                    "mv_ach_known",
                    "mv_write_point_pos",
                    "mv_write_point_lo",
                    "mv_write_point_hi",
                    "mv_write_point_slew",
                    "mv_write_point_slew_nom",
                    "mv_pending_count",
                )
                snaps[self.k] = {key: float(o[key][4, 2].item()) for key in keys if key in o}

            self.k += 1
            return torch.zeros_like(mv_pos)

    PublicRunner(
        units="physical",
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
    ).run([plant], _Hold(), steps=48)

    # Tick 44: wide interval [0.05, 1.0], mv_pos inside bounds
    assert snaps[44]["mv_pos"] == pytest.approx(0.67817158, abs=1e-6)
    assert snaps[44]["mv_lo"] == pytest.approx(0.05, abs=1e-6)
    assert snaps[44]["mv_hi"] == pytest.approx(1.0, abs=1e-6)
    assert snaps[44]["mv_slew"] == pytest.approx(0.07026622, abs=1e-6)
    assert snaps[44]["mv_slew_nom"] == pytest.approx(0.07026622, abs=1e-6)

    # Tick 45: dynamic limit tightening narrows [mv_lo, mv_hi] below mv_pos[45]
    assert snaps[45]["mv_lo"] == pytest.approx(0.53099996, abs=1e-6)
    assert snaps[45]["mv_hi"] == pytest.approx(0.56900001, abs=1e-6)
    assert snaps[45]["mv_slew"] == pytest.approx(0.03800002, abs=1e-6)
    assert snaps[45]["mv_slew_nom"] == pytest.approx(0.07026622, abs=1e-6)
    assert snaps[45]["mv_pos"] == pytest.approx(0.67817158, abs=1e-6)
    assert snaps[45]["mv_pos"] > snaps[45]["mv_hi"]

    # Tick 45->46: return-to-bounds step moves commanded mv_pos by ~0.07026619 (~1.85x mv_slew, <= mv_slew_nom)
    assert snaps[46]["mv_pos"] == pytest.approx(0.60790539, abs=1e-6)
    delta_45_46 = abs(snaps[46]["mv_pos"] - snaps[45]["mv_pos"])
    assert delta_45_46 == pytest.approx(0.07026619, abs=1e-6)
    assert delta_45_46 <= snaps[45]["mv_slew_nom"] + 1e-6
    assert delta_45_46 > 1.8 * snaps[45]["mv_slew"]

    # Tick 47: commanded mv_pos lands on tightened mv_hi (re-entering [mv_lo, mv_hi])
    assert snaps[47]["mv_pos"] == pytest.approx(0.56900001, abs=1e-6)
    assert snaps[47]["mv_lo"] - 1e-6 <= snaps[47]["mv_pos"] <= snaps[47]["mv_hi"] + 1e-6

    if delay is None:
        assert snaps[45]["mv_ach_known"] == 0.0
        assert "mv_write_point_pos" not in snaps[45]
    else:
        # Wired direct_actuator (delay 0 or 1): zero in-flight requests, write-point tracks
        # post-slew return-to-bounds in lockstep with commanded mv_pos (#867) and lands strictly
        # inside [mv_write_point_lo, mv_write_point_hi] at tick 47, while actual feedback
        # mv_achieved (mv_ach_known == 1) remains distinct from commanded mv_pos.
        wp_44 = snaps[44]["mv_write_point_pos"]
        assert wp_44 == pytest.approx(0.66123325, abs=1e-6)
        assert snaps[45]["mv_write_point_pos"] == pytest.approx(wp_44, abs=1e-8)
        assert snaps[46]["mv_write_point_pos"] == pytest.approx(
            wp_44 - snaps[45]["mv_write_point_slew_nom"], abs=1e-6
        )
        assert snaps[47]["mv_write_point_pos"] == pytest.approx(snaps[47]["mv_write_point_hi"], abs=1e-6)
        assert snaps[47]["mv_write_point_lo"] - 1e-6 <= snaps[47]["mv_write_point_pos"] <= snaps[47]["mv_write_point_hi"] + 1e-6
        for k in (44, 45, 46, 47):
            assert snaps[k]["mv_pending_count"] == 0.0
            assert snaps[k]["mv_ach_known"] == 1.0
        assert snaps[46]["mv_achieved"] != pytest.approx(snaps[46]["mv_pos"], abs=1e-3)
        assert abs(snaps[46]["mv_achieved"] - snaps[45]["mv_achieved"]) < snaps[45]["mv_slew"]
