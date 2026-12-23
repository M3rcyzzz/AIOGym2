"""Comprehensive pure-Hflash test suite for Slice 1 of Issue #558:
  - Separated 3-layer fact taxonomy & 3 compile-time laws (`hflash/wiring.py`)
  - Single-clock declarative `AuthScheduleSpec`, enqueue enforcement & O(1) factual accumulators
  - `ProcessBatch.select_units` per-unit work-order metadata slicing (`hflash/core/types.py`)
  - Stateless work-order compiler, rebucketing invariance & paired cloning (`hflash/work_order.py`)
  - Clean-room admission mother plants (`hflash/plants/admission_plants.py`)
  - Process admission dev/blind packs, integrator audit & dual-axis equal-budget comparison (`hflash/admission.py`).

Strictly ZERO `aio` imports!
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
import torch

from hflash.admission import (
    ADMISSION_SCHEMA,
    CONSEQUENCE_CLASSES,
    FAULT_CROSS_MODES,
    READBACK_CROSS_MODES,
    WIRING_CROSS_MODES,
    AdmissionStressPoint,
    build_admission_dev_pack,
    build_admission_heldout_blind_pack,
    evaluate_admission_pack,
    run_long_window_and_fine_integrator_audit,
    run_readback_fault_cross_matrix,
    summarize_equal_budget_comparison,
)
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.core.step import observe, reset, step
from hflash.engine.solver import Mech
from hflash.plants.admission_plants import (
    build_admission_single_loop,
    build_split_range_absorber,
    build_vapor_recomp_flash,
)
from hflash.plants.compositional_mech import build_compositional_batch
from hflash.plants.mech_builder import build_mech
from hflash.plants.prior import FAMILIES, build as build_prior
from hflash.plants.registry import REGISTRY, list_plants
from hflash.protocol.obs import OBS_KEYS_V3
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    READBACK_MODE_DELAYED,
    READBACK_MODE_NONE,
    READBACK_MODE_NORMAL,
    READBACK_MODE_STALE,
    SETTLE_ADOPTED,
    SETTLE_REJECTED_AUTH,
    SETTLE_REJECTED_EPOCH,
    AuthScheduleSpec,
    ChannelWiringSpec,
    CompiledWiring,
    ReadbackSpec,
    WiringSimState,
    _detect_plant_builtin_regulators,
    compile_wiring_recipe,
    concat_compiled_wirings,
    inspect_plant_port_capabilities,
    set_local_manual,
    set_remote_auth,
    step_wired,
    switch_channel_write_point,
)
from hflash.work_order import (
    WORK_ORDER_FACT_FIELDS,
    WORK_ORDER_SCHEMA,
    WorkOrderRecipe,
    build_auth_schedule_from_seconds,
    clone_paired_work_order,
    compile_work_order,
    enumerate_valid_wiring_templates_for_unit,
    sample_single_wiring_per_instance,
    splitmix64_u64,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Static Purity, Zero aio Imports, Zero .nonzero(), Registry Isolation
# ---------------------------------------------------------------------------
def test_static_purity_zero_aio_zero_nonzero_and_registry_isolation() -> None:
    files_to_check = (
        REPO_ROOT / "hflash" / "wiring.py",
        REPO_ROOT / "hflash" / "work_order.py",
        REPO_ROOT / "hflash" / "core" / "step.py",
        REPO_ROOT / "hflash" / "plants" / "prior.py",
        REPO_ROOT / "hflash" / "plants" / "admission_plants.py",
        REPO_ROOT / "hflash" / "admission.py",
        Path(__file__).resolve(),
    )
    for fp in files_to_check:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("aio"), f"Forbidden aio import in {fp}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("aio"), f"Forbidden aio import in {fp}: {mod}"

    wiring_src = (REPO_ROOT / "hflash" / "wiring.py").read_text(encoding="utf-8")
    wiring_tree = ast.parse(wiring_src)
    nz_lines = [
        node.lineno
        for node in ast.walk(wiring_tree)
        if isinstance(node, ast.Attribute) and node.attr == "nonzero"
    ]
    assert not nz_lines, f"Forbidden .nonzero() in hflash/wiring.py at lines {nz_lines}"
    low = wiring_src.lower()
    assert "work_order" not in low and "price" not in low

    # Training mechanistic registry MUST remain untouched at 34 plants and exclude blind/admission plants
    train_mech = list_plants(split="train", include_contrib=False)
    assert len(train_mech) == 34
    for forbidden in (
        "admission_vapor_recomp_flash",
        "vapor_recomp_flash",
        "admission_split_range_absorber",
        "split_range_absorber",
        "admission_single_loop",
    ):
        assert forbidden not in REGISTRY


# ---------------------------------------------------------------------------
# 2. Separated 3-Layer Fact Taxonomy & 3 Compile-Time Capability Laws
# ---------------------------------------------------------------------------
def test_three_layer_fact_taxonomy_and_three_compile_time_laws() -> None:
    p_vrf = build_vapor_recomp_flash()
    b_vrf = build_mech(
        2, plants=[p_vrf], seed=5581, dims="compact", nseg=1, quiet=True, permute_slots=False, pace_range=(1.0, 1.0)
    )
    caps0 = inspect_plant_port_capabilities(b_vrf, episode=0)
    by_name = {c.port_name: c for c in caps0}
    assert by_name["P_sp"].has_builtin_regulator is True
    assert by_name["P_sp"].device_capability == "native_sp_explicit_pi"
    assert by_name["P_sp"].inner_loop_impl == "plant_builtin_explicit_pi"
    assert by_name["P_sp"].has_write_auth is True
    assert by_name["u_feed"].device_capability == "direct_drive"
    assert by_name["u_feed"].inner_loop_impl == "none"
    assert by_name["u_feed"].has_write_auth is True

    # Law 1: Never wrap native SP in outer_pi_sp
    with pytest.raises(ValueError, match="Cannot wrap a port that already has a built-in inner regulator"):
        compile_wiring_recipe(
            b_vrf.select_units([0]),
            [
                ChannelWiringSpec(
                    mv_idx=by_name["P_sp"].port_idx,
                    physical_device_id="DEV_PSP",
                    write_tag="P_sp.SP",
                    write_unit="bar",
                    role="outer_pi_sp",
                    inner_pv_idx=0,
                    kp=0.5,
                    ti=40.0,
                )
            ],
        )

    # Law 2: Never add outer_pi_sp when inner_pv_idx is NOT a valid measured process PV (e.g., DV row!)
    dv_rows = [r for r in range(b_vrf.ncv) if float(b_vrf.c["dvr"][0, r].item()) > 0.5]
    assert dv_rows, "Expected measured DV row F_in_m in vapor_recomp_flash"
    with pytest.raises(ValueError, match="without a valid measured process PV"):
        compile_wiring_recipe(
            b_vrf.select_units([0]),
            [
                ChannelWiringSpec(
                    mv_idx=by_name["u_feed"].port_idx,
                    physical_device_id="DEV_FEED",
                    write_tag="u_feed.SP",
                    write_unit="t/h",
                    role="outer_pi_sp",
                    inner_pv_idx=dv_rows[0],
                    kp=0.5,
                    ti=40.0,
                )
            ],
        )

    # Law 3: Never add outer_pi_sp when missing write-auth (unit_mv_writable=False or slew=0 or inactive)
    b_ro = b_vrf.select_units([0])
    b_ro.meta = dict(b_ro.meta)
    ro_flags = [True] * b_ro.nmv
    ro_flags[by_name["u_feed"].port_idx] = False
    b_ro.meta["unit_mv_writable"] = [ro_flags]
    caps_ro = inspect_plant_port_capabilities(b_ro, episode=0)
    assert caps_ro[by_name["u_feed"].port_idx].has_write_auth is False
    with pytest.raises(ValueError, match="lacks write authorization or is inactive"):
        compile_wiring_recipe(
            b_ro,
            [
                ChannelWiringSpec(
                    mv_idx=by_name["u_feed"].port_idx,
                    physical_device_id="DEV_FEED_RO",
                    write_tag="u_feed.SP",
                    write_unit="%",
                    role="outer_pi_sp",
                    inner_pv_idx=by_name["u_feed"].eligible_inner_pvs[0],
                    kp=0.5,
                    ti=40.0,
                )
            ],
        )

    # Verify switch_channel_write_point also enforces Laws 2 & 3
    b_ro_dir = compile_wiring_recipe(
        b_ro,
        [
            ChannelWiringSpec(
                mv_idx=by_name["u_feed"].port_idx,
                physical_device_id="DEV_FEED_RO",
                write_tag="u_feed.CMD",
                write_unit="frac",
                role="direct_actuator",
            )
        ],
    )
    st_ro = reset(b_ro_dir, calm=True)
    with pytest.raises(ValueError, match="lacks write authorization or is inactive"):
        switch_channel_write_point(
            b_ro_dir,
            st_ro,
            by_name["u_feed"].port_idx,
            ChannelWiringSpec(
                mv_idx=by_name["u_feed"].port_idx,
                physical_device_id="DEV_FEED_RO",
                write_tag="u_feed.SP",
                write_unit="%",
                role="outer_pi_sp",
                inner_pv_idx=by_name["u_feed"].eligible_inner_pvs[0],
                kp=0.5,
                ti=40.0,
            ),
        )

    # Verify native_sp_follower and native_sp_direct_sub port_capabilities metadata & Law 1 enforcement
    p_meta_test = build_admission_single_loop()
    p_meta_test.ws[0]["device_capability"] = "native_sp_follower"
    p_meta_test.ws[0]["inner_loop_impl"] = "plant_builtin_follower"
    p_meta_test.meta["port_capabilities"]["u_valve"]["device_capability"] = "native_sp_follower"
    p_meta_test.meta["port_capabilities"]["u_valve"]["inner_loop_impl"] = "plant_builtin_follower"
    b_fol = build_mech(
        1, plants=[p_meta_test], seed=5589, dims="compact", nseg=1, quiet=True, permute_slots=False, pace_range=(1.0, 1.0)
    )
    cap_fol = inspect_plant_port_capabilities(b_fol, episode=0)[0]
    assert cap_fol.has_builtin_regulator is True
    assert cap_fol.device_capability == "native_sp_follower"
    assert cap_fol.inner_loop_impl == "plant_builtin_follower"
    with pytest.raises(ValueError, match="built-in inner regulator"):
        compile_wiring_recipe(
            b_fol,
            [
                ChannelWiringSpec(
                    mv_idx=0,
                    physical_device_id="DEV_FOL",
                    write_tag="u_valve.SP",
                    write_unit="%",
                    role="outer_pi_sp",
                    inner_pv_idx=0,
                    kp=0.5,
                    ti=30.0,
                )
            ],
        )

    # Verify CompiledWiring.channel_fact_layers separates all 3 layers cleanly
    b_mix = compile_wiring_recipe(
        b_vrf.select_units([0]),
        [
            ChannelWiringSpec(
                mv_idx=by_name["P_sp"].port_idx,
                physical_device_id="DEV_PSP",
                write_tag="P_sp.SP",
                write_unit="bar",
                role="built_in_sp",
            ),
            ChannelWiringSpec(
                mv_idx=by_name["u_feed"].port_idx,
                physical_device_id="DEV_FEED",
                write_tag="L_drum.SP",
                write_unit="%",
                role="outer_pi_sp",
                inner_pv_idx=by_name["u_feed"].eligible_inner_pvs[0],
                kp=0.3,
                ti=40.0,
            ),
            ChannelWiringSpec(
                mv_idx=by_name["u_reboil"].port_idx,
                physical_device_id="DEV_REB",
                write_tag="u_reboil.CMD",
                write_unit="frac",
                role="direct_actuator",
            ),
        ],
    )
    layers = b_mix.wiring_spec.channel_fact_layers(0)
    by_tag = {item["write_tag"]: item for item in layers}
    assert by_tag["P_sp.SP"]["device_capability"] == "native_sp_explicit_pi"
    assert by_tag["P_sp.SP"]["upper_write_point"] == "built_in_sp"
    assert by_tag["P_sp.SP"]["inner_loop_impl"] == "plant_builtin_explicit_pi"
    assert by_tag["L_drum.SP"]["device_capability"] == "direct_drive"
    assert by_tag["L_drum.SP"]["upper_write_point"] == "outer_pi_sp"
    assert by_tag["L_drum.SP"]["inner_loop_impl"] == "compiled_outer_pi"
    assert by_tag["u_reboil.CMD"]["device_capability"] == "direct_drive"
    assert by_tag["u_reboil.CMD"]["upper_write_point"] == "direct_actuator"
    assert by_tag["u_reboil.CMD"]["inner_loop_impl"] == "none"


# ---------------------------------------------------------------------------
# 3. AuthScheduleSpec, Enqueue Enforcement & O(1) Factual Accumulators
# ---------------------------------------------------------------------------
def test_auth_schedule_parity_freeze_pack_and_enqueue_enforcement(tmp_path: Path) -> None:
    b_raw = build_prior(2, seed=5582, dims=(3, 2), quiet=True, permute_slots=False)
    # Ensure both MVs active on both units
    b_raw.c["mvm"][:] = 1.0
    specs = [
        ChannelWiringSpec(
            mv_idx=0,
            physical_device_id="V0",
            write_tag="V0.CMD",
            write_unit="%",
            role="direct_actuator",
            delay_ticks=3,
            write_scale=100.0,
        ),
        ChannelWiringSpec(
            mv_idx=1,
            physical_device_id="V1",
            write_tag="V1.SP",
            write_unit="eu",
            role="outer_pi_sp",
            inner_pv_idx=1,
            kp=0.4,
            ti=25.0,
            delay_ticks=2,
            readback_source="sp_readback",
        ),
    ]
    # Schedule: revoke ch0 on [5, 11) and local_manual ch1 on [3, 8)
    sched = AuthScheduleSpec(
        active=torch.tensor(
            [
                [[True, False], [False, True]],
                [[True, False], [False, True]],
            ],
            dtype=torch.bool,
        ),
        kind=torch.tensor(
            [[AUTH_EV_REVOKE, AUTH_EV_LOCAL_MANUAL], [AUTH_EV_REVOKE, AUTH_EV_LOCAL_MANUAL]],
            dtype=torch.long,
        ),
        k0=torch.tensor([[5, 3], [5, 3]], dtype=torch.long),
        dur=torch.tensor([[6, 5], [6, 5]], dtype=torch.long),
    )
    b_sched = compile_wiring_recipe(b_raw, specs, auth_schedule=sched)
    b_manual = compile_wiring_recipe(b_raw, specs, auth_schedule=None)

    # Zero byte drift check: auth_schedule=None emits NO auth_schedule keys
    pd_none = b_manual.wiring_spec.to_pack_dict()
    assert not any("auth_schedule" in k for k in pd_none["tensors"])
    assert "auth_schedule_events" not in pd_none["meta"]

    # Lossless freeze_pack / thaw_pack round-trip WITH auth_schedule
    p_sched = tmp_path / "auth_sched.npz"
    entry = freeze_pack(b_sched, p_sched, suite_name="auth-sched")
    thawed, _ = thaw_pack(p_sched, expected_sha256=entry["sha256"])
    b_thaw = thawed[0]
    assert b_thaw.wiring_spec is not None and b_thaw.wiring_spec.auth_schedule == sched

    # Verify select_units, concat_compiled_wirings, and causal freeze_at(k)
    w_s0 = b_sched.wiring_spec.select_units([0])
    w_s1 = b_sched.wiring_spec.select_units([1])
    w_cat = concat_compiled_wirings([w_s0, w_s1])
    assert w_cat.auth_schedule == sched

    sched_f6 = sched.freeze_at(6)
    rev6, man6 = sched_f6.state_at(6)
    rev99, man99 = sched_f6.state_at(99)
    assert torch.equal(rev6, torch.tensor([[True, False], [True, False]]))
    assert torch.equal(man6, torch.tensor([[False, True], [False, True]]))
    assert torch.equal(rev6, rev99) and torch.equal(man6, man99)
    sched_f1 = sched.freeze_at(1)
    r1, m1 = sched_f1.state_at(6)
    assert not bool(r1.any()) and not bool(m1.any()), "freeze_at(1) must drop future events!"

    # Bit-exact rollout parity between declarative AuthScheduleSpec and manual set_remote_auth/set_local_manual
    st_s = reset(b_thaw, calm=True)
    st_m = reset(b_manual, calm=True)
    act_seq = [torch.tensor([[0.20, -0.15], [-0.10, 0.25]], dtype=b_raw.dtype) if k % 2 == 0 else torch.zeros((2, 2), dtype=b_raw.dtype) for k in range(15)]
    for k in range(15):
        if k == 3:
            st_m = set_local_manual(st_m, 1, True)
        if k == 5:
            st_m = set_remote_auth(st_m, 0, False)
        if k == 8:
            st_m = set_local_manual(st_m, 1, False)
        if k == 11:
            st_m = set_remote_auth(st_m, 0, True)

        obs_s = observe(b_thaw, st_s, k)
        obs_m = observe(b_manual, st_m, k)
        assert torch.equal(obs_s["mv_write_auth"], obs_m["mv_write_auth"]), f"Mismatch at k={k}"
        assert torch.equal(obs_s["mv_confirmed"], obs_m["mv_confirmed"]), f"Mismatch at k={k}"

        st_s, out_s = step(b_thaw, st_s, act_seq[k], k, calm=True)
        st_m, out_m = step(b_manual, st_m, act_seq[k], k, calm=True)
        assert torch.equal(out_s.loss, out_m.loss), f"Loss diverged at k={k}"
        assert torch.equal(st_s.u, st_m.u), f"u diverged at k={k}"
        assert torch.equal(st_s.xv, st_m.xv), f"xv diverged at k={k}"

    # Verify factual accumulator conservation identity on st_s
    ws = st_s.wiring_state
    assert ws is not None
    summ = ws.channel_factual_summary(b_thaw)
    lhs = summ["packets_sent_count"]
    rhs = (
        summ["settled_adopted_count"]
        + summ["settled_rejected_auth_count"]
        + summ["settled_rejected_epoch_count"]
        + summ["settled_expired_count"]
        + summ["settled_rejected_group_count"]
        + summ["settled_rejected_nonfinite_count"]
        + summ["in_flight_pending"]
    )
    assert torch.equal(lhs, rhs), f"Packet conservation violated: sent={lhs} vs accounted={rhs}"
    assert int(summ["settled_rejected_epoch_count"].sum().item()) > 0
    assert float(summ["cum_actuator_travel"].sum().item()) > 0.0
    assert float(summ["cum_drive_cmd_travel"].sum().item()) > 0.0

    # Verify BOTH WiringSimState.where(mask, a, b) AND ws.where(mask, other) + legacy load_state_dict zero-default
    st0 = reset(b_thaw, calm=True)
    assert st0.wiring_state is not None
    mask = torch.tensor([True, False])
    ws_cls = WiringSimState.where(mask, ws, st0.wiring_state)
    ws_inst = ws.where(mask, st0.wiring_state)
    assert torch.equal(ws_cls.packets_sent_count, ws_inst.packets_sent_count)
    assert torch.equal(ws_cls.cum_actuator_travel, ws_inst.cum_actuator_travel)
    assert torch.equal(ws_inst.packets_sent_count[0], ws.packets_sent_count[0])
    assert torch.equal(ws_inst.packets_sent_count[1], torch.zeros_like(ws.packets_sent_count[1]))

    legacy_sd = ws.state_dict()
    for acc_k in (
        "valid_window_ticks",
        "packets_sent_count",
        "settled_adopted_count",
        "settled_rejected_auth_count",
        "settled_rejected_epoch_count",
        "settled_expired_count",
        "settled_rejected_group_count",
        "settled_rejected_nonfinite_count",
        "cum_actuator_travel",
        "cum_drive_cmd_travel",
        "cum_sp_travel",
    ):
        legacy_sd.pop(acc_k)
    ws_leg = WiringSimState.load_state_dict(legacy_sd)
    assert int(ws_leg.packets_sent_count.sum().item()) == 0
    assert float(ws_leg.cum_sp_travel.sum().item()) == 0.0

    # Verify k0=0 auth event applied immediately in init_wiring_state AND ProcessBatch.freeze_at(k) freezes auth_schedule
    sched_k0 = AuthScheduleSpec(
        active=torch.tensor([[[True, False]], [[False, True]]], dtype=torch.bool),
        kind=torch.tensor([[AUTH_EV_REVOKE], [AUTH_EV_LOCAL_MANUAL]], dtype=torch.long),
        k0=torch.tensor([[0], [0]], dtype=torch.long),
        dur=torch.tensor([[2], [2]], dtype=torch.long),
    )
    b_k0 = compile_wiring_recipe(b_raw, specs, auth_schedule=sched_k0)
    st_k0 = reset(b_k0, calm=True)
    assert st_k0.wiring_state is not None
    assert bool(st_k0.wiring_state.remote_auth[0, 0].item()) is False
    assert bool(st_k0.wiring_state.local_manual[1, 1].item()) is True
    b_k0_f = b_k0.freeze_at(0)
    assert b_k0_f.wiring_spec is not None and b_k0_f.wiring_spec.auth_schedule is not None
    rev_f, man_f = b_k0_f.wiring_spec.auth_schedule.state_at(100)
    assert bool(rev_f[0, 0].item()) is True and bool(man_f[1, 1].item()) is True

    # Direct enqueue enforcement in step_wired for single_in_flight & unconfirmed (WITHOUT controller masking!)
    b_enf = compile_wiring_recipe(
        b_raw.select_units([0]),
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="SIF_0",
                write_tag="SIF0.CMD",
                write_unit="%",
                role="direct_actuator",
                delay_ticks=3,
                in_flight_policy="single_in_flight",
                write_scale=100.0,
            ),
            ChannelWiringSpec(
                mv_idx=1,
                physical_device_id="UNC_1",
                write_tag="UNC1.CMD",
                write_unit="%",
                role="direct_actuator",
                delay_ticks=0,
                in_flight_policy="unconfirmed",
                write_scale=100.0,
            ),
        ],
    )
    st_e = reset(b_enf, calm=True)
    for k in range(10):
        st_e, _ = step_wired(b_enf, st_e, torch.tensor([[0.2, 0.2]], dtype=b_raw.dtype), k, calm=True)
        assert int(st_e.wiring_state.in_flight.in_flight_count()[0, 0].item()) <= 1
        assert int(st_e.wiring_state.packets_sent_count[0, 1].item()) == 0
    # Over 10 ticks with delay=3 and single_in_flight: sends at k=0 (settles k=3), k=4 (settles k=7), k=8 -> exactly 3 sends!
    assert int(st_e.wiring_state.packets_sent_count[0, 0].item()) == 3
    assert int(st_e.wiring_state.settled_adopted_count[0, 0].item()) == 2
    assert int(st_e.wiring_state.in_flight.in_flight_count()[0, 0].item()) == 1
    assert int(st_e.wiring_state.packets_sent_count[0, 1].item()) == 0


# ---------------------------------------------------------------------------
# 4. Pure Hflash Work Order, Stateless Invariance, Rebucketing & Paired Clone
# ---------------------------------------------------------------------------
def test_work_order_stateless_invariance_rebucketing_and_controlv1_completeness() -> None:
    # A. SplitMix64 & sample_single_wiring_per_instance batch-size / order invariance
    assert splitmix64_u64(0) != splitmix64_u64(1)
    cands = ("w_direct", "w_sp", "w_mix_a", "w_mix_b")
    keys_full = ("unit_A", "unit_B", "unit_C", "unit_D", "unit_E")
    draw_full = sample_single_wiring_per_instance(len(keys_full), cands, seed=777, unit_keys=keys_full)
    draw_rev = sample_single_wiring_per_instance(len(keys_full), cands, seed=777, unit_keys=list(reversed(keys_full)))
    assert draw_rev == tuple(reversed(draw_full))
    for k_i, expected in zip(keys_full, draw_full):
        single_draw = sample_single_wiring_per_instance(1, cands, seed=777, unit_keys=[k_i])[0]
        assert single_draw == expected

    # B. Recipe JSON round-trip
    rec = WorkOrderRecipe(
        partition_family="vapor_recomp_flash",
        partition_topology="flash_mvr",
        split="train",
        wiring_modes=("all_direct", "all_sp", "mixed_direct_sp"),
        wiring_mode_weights=(0.25, 0.25, 0.50),
        period_ticks_choices=(1, 2),
        delay_ticks_choices=(0, 1, 2),
        in_flight_policies=("ordered_pipelined", "single_in_flight"),
        ti_mult_range=(0.75, 1.5),
        kp_gain_frac_range=(0.35, 0.55),
        auth_event_prob=0.5,
        auth_loss_dur_s_range=(20.0, 50.0),
        slow_sensor_prob=0.5,
        slow_sensor_period_s_range=(20.0, 40.0),
        plan_steps=16,
        handover_tick=0,
        fixed_nseg=1,
    )
    assert WorkOrderRecipe.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec

    # C. Physical-second auth schedule conversion scales with dt
    p_vrf = build_vapor_recomp_flash()
    b_vrf = build_mech(
        6, plants=[p_vrf], seed=5583, dims="compact", nseg=1, quiet=True, permute_slots=False, pace_range=(1.0, 1.0)
    )
    sched_s = build_auth_schedule_from_seconds(
        b_vrf,
        events_per_unit=[[{"mv_idx": 0, "kind": "revoke", "start_s": 30.0, "dur_s": 50.0}] for _ in range(6)],
    )
    assert int(sched_s.k0[0, 0].item()) == 3
    assert int(sched_s.dur[0, 0].item()) == 5

    # D. Compile work order, verify integrity, JSON manifest, and ControlV1-compatible descriptors
    wo = compile_work_order(b_vrf, rec, seed=5583, calm_reset=True)
    assert wo.schema == WORK_ORDER_SCHEMA
    assert wo.verify_integrity() is True
    manifest_json = json.dumps(wo.to_manifest_dict())
    assert wo.work_order_id in manifest_json

    for ep in range(wo.n_units):
        descs = wo.batch.public_write_point_descriptors(episode=ep, units="physical", active_only=True)
        assert len(descs) == 3
        for d in descs:
            assert d.write_tag.strip()
            assert d.write_unit.strip()
            assert math.isfinite(d.write_scale) and d.write_scale > 0.0
            assert math.isfinite(d.write_offset)
            assert math.isfinite(d.write_lo) and math.isfinite(d.write_hi) and d.write_lo < d.write_hi
            assert math.isfinite(d.write_slew) and d.write_slew > 0.0
            assert d.role in ("direct_actuator", "built_in_sp", "outer_pi_sp")
            assert d.ack_timeout_ticks >= 0

    # Verify ProcessBatch.select_units slices ALL 12 work-order metadata keys cleanly
    sub_idx = [4, 1, 5]
    b_sub = wo.batch.select_units(sub_idx)
    for key in (
        "unit_ids",
        "unit_mother_families",
        "unit_topologies",
        "unit_wiring_ids",
        "unit_wiring_roles",
        "unit_execution_endpoints",
        "unit_device_capabilities",
        "unit_upper_write_points",
        "unit_inner_loop_impls",
    ):
        assert len(b_sub.meta[key]) == 3
        for new_i, old_i in enumerate(sub_idx):
            assert b_sub.meta[key][new_i] == wo.batch.meta[key][old_i]
    for tkey in ("unit_task_weights", "unit_action_seeds", "unit_noise_keys"):
        assert tuple(b_sub.meta[tkey].shape) == (3,)
        assert torch.equal(b_sub.meta[tkey], wo.batch.meta[tkey][torch.tensor(sub_idx)])

    # E. Rebucketing invariance: uneven buckets [2, 1, 3] under non-trivial permutation MUST match full rollout bit-exact!
    order = [3, 0, 5, 1, 4, 2]
    buckets = wo.split_buckets([2, 1, 3], order=order)
    assert all(bk.verify_integrity() for bk in buckets)

    gen = torch.Generator().manual_seed(5584)
    actions = [0.2 * torch.randn((6, wo.batch.nmv), generator=gen, dtype=wo.batch.dtype) for _ in range(10)]

    st_full = wo.initial_state.clone()
    for k, act in enumerate(actions):
        st_full, _ = step(wo.batch, st_full, act, k, calm=False)

    cursor = 0
    for bk in buckets:
        idx_chunk = order[cursor : cursor + bk.n_units]
        cursor += bk.n_units
        st_b = bk.initial_state.clone()
        for k, act in enumerate(actions):
            st_b, _ = step(bk.batch, st_b, act[idx_chunk], k, calm=False)
        assert torch.equal(st_b.yt, st_full.yt[idx_chunk])
        assert torch.equal(st_b.u, st_full.u[idx_chunk])
        assert torch.equal(st_b.xv, st_full.xv[idx_chunk])
        assert torch.equal(st_b.wiring_state.packets_sent_count, st_full.wiring_state.packets_sent_count[idx_chunk])

    # Verify verify_integrity detects tampering (e.g., mutated seed or corrupted fingerprint)
    bad_wo = wo.select_units([0])
    bad_wo.batch.seed = bad_wo.batch.seed + 1
    with pytest.raises(ValueError, match="unit_noise_keys diverged"):
        bad_wo.verify_integrity()

    # F. Paired diagnostic clone preserves physics/seeds/weights and marks paired_diagnostic=True
    wo_paired = clone_paired_work_order(wo, wiring_mode="all_direct", delay_ticks=2)
    assert wo_paired.verify_integrity() is True
    assert wo_paired.recipe.paired_diagnostic is True
    assert wo_paired.paired_source_work_order_id == wo.work_order_id
    assert torch.equal(wo_paired.unit_noise_keys, wo.unit_noise_keys)
    assert torch.equal(wo_paired.unit_action_seeds, wo.unit_action_seeds)
    assert torch.equal(wo_paired.unit_task_weights, wo.unit_task_weights)
    assert wo_paired.work_order_id != wo.work_order_id


# ---------------------------------------------------------------------------
# 5. Clean-Room Admission Plants Physics Verification (Steady State, RHP, Bottleneck)
# ---------------------------------------------------------------------------
def test_admission_plants_steady_state_rhp_and_bottleneck() -> None:
    # A. vapor_recomp_flash: 5 ODE states, 3 MVs, native explicit_inner_pi, RHP on L_drum, V_margin bottleneck
    p_vrf = build_vapor_recomp_flash(rhp_gain=0.35, bottleneck_scale=1.0, inner_ti_s=40.0)
    assert p_vrf.dt == 10.0 and p_vrf.nx == 5 and sum(w["kind"] == "mv" for w in p_vrf.ws) == 3
    assert _detect_plant_builtin_regulators(p_vrf) == {0: "explicit_inner_pi"}
    m_vrf = Mech([p_vrf], n=1, dtype=torch.float64)
    xn, _, ok = m_vrf.steady(m_vrf.wnom, m_vrf.pnom)
    assert bool(ok.all()) and float(m_vrf.f(xn, m_vrf.wnom, m_vrf.pnom).abs().max().item()) < 1e-10
    y0 = m_vrf.y(xn, m_vrf.wnom, m_vrf.pnom)
    # Step u_feed up -> L_drum (output 1) MUST dip initially (RHP inverse response) then rise above y0 at steady state!
    w_step = m_vrf.wnom.clone()
    w_step[0, 1] += 0.15
    x1 = m_vrf.advance(xn, w_step, m_vrf.pnom)
    y1 = m_vrf.y(x1, w_step, m_vrf.pnom)
    xs_ss, _, ok_ss = m_vrf.steady(w_step, m_vrf.pnom)
    assert bool(ok_ss.all())
    y_ss = m_vrf.y(xs_ss, w_step, m_vrf.pnom)
    assert float(y1[0, 1] - y0[0, 1]) < -0.1, f"Expected RHP inverse dip on L_drum, got {float(y1[0,1]-y0[0,1])}"
    assert float(y_ss[0, 1] - y0[0, 1]) > 1.0, f"Expected positive steady-state gain on L_drum, got {float(y_ss[0,1]-y0[0,1])}"
    # Tighter bottleneck_scale reduces V_margin (output 3)
    p_vrf_tight = build_vapor_recomp_flash(rhp_gain=0.35, bottleneck_scale=0.80, inner_ti_s=40.0)
    m_vt = Mech([p_vrf_tight], n=1, dtype=torch.float64)
    xnt, _, okt = m_vt.steady(m_vt.wnom, m_vt.pnom)
    assert bool(okt.all())
    assert float(m_vt.y(xnt, m_vt.wnom, m_vt.pnom)[0, 3]) < float(y0[0, 3]) - 5.0

    # B. split_range_absorber: 3 ODE states, 2 MVs, native explicit_inner_pi, RHP on Y_abs, Flood_margin bottleneck
    p_sra = build_split_range_absorber(rhp_gain=0.30, bottleneck_scale=1.0, inner_ti_s=35.0)
    assert p_sra.dt == 10.0 and p_sra.nx == 3 and sum(w["kind"] == "mv" for w in p_sra.ws) == 2
    assert _detect_plant_builtin_regulators(p_sra) == {0: "explicit_inner_pi"}
    m_sra = Mech([p_sra], n=1, dtype=torch.float64)
    xs0, _, oks = m_sra.steady(m_sra.wnom, m_sra.pnom)
    assert bool(oks.all())
    ys0 = m_sra.y(xs0, m_sra.wnom, m_sra.pnom)
    ws_step = m_sra.wnom.clone()
    ws_step[0, 1] += 0.15
    ys_imm = m_sra.y(xs0, ws_step, m_sra.pnom)
    xs_ss2, _, oks2 = m_sra.steady(ws_step, m_sra.pnom)
    assert bool(oks2.all())
    ys_ss2 = m_sra.y(xs_ss2, ws_step, m_sra.pnom)
    assert float(ys_imm[0, 1] - ys0[0, 1]) < -0.5, "Expected RHP inverse dip on Y_abs"
    assert float(ys_ss2[0, 1] - ys0[0, 1]) > 1.0, "Expected positive steady-state gain on Y_abs"

    # C. admission_single_loop: 2 ODE states, 1 MV, RHP + saturation
    p_sl = build_admission_single_loop(rhp_gain=0.30, bottleneck_scale=0.80)
    assert p_sl.dt == 10.0 and p_sl.nx == 2 and sum(w["kind"] == "mv" for w in p_sl.ws) == 1
    m_sl = Mech([p_sl], n=1, dtype=torch.float64)
    xl0, _, okl = m_sl.steady(m_sl.wnom, m_sl.pnom)
    assert bool(okl.all())
    yl0 = m_sl.y(xl0, m_sl.wnom, m_sl.pnom)
    wl_step = m_sl.wnom.clone()
    wl_step[0, 0] += 0.15
    xl1 = m_sl.advance(xl0, wl_step, m_sl.pnom)
    yl1 = m_sl.y(xl1, wl_step, m_sl.pnom)
    xl_ss, _, okl2 = m_sl.steady(wl_step, m_sl.pnom)
    assert bool(okl2.all())
    yl_ss = m_sl.y(xl_ss, wl_step, m_sl.pnom)
    assert float(yl1[0, 0] - yl0[0, 0]) < -0.05, "Expected RHP inverse dip on y_pv"
    assert float(yl_ss[0, 0] - yl0[0, 0]) > 1.0, "Expected positive steady-state gain on y_pv"


# ---------------------------------------------------------------------------
# 6. Process Admission Packs, Evaluation, Integrator Audit & Equal-Budget Deltas
# ---------------------------------------------------------------------------
def test_admission_dev_and_blind_packs_eval_audit_and_equal_budget() -> None:
    # Hard guard: header z >= 6 / header6 MUST be rejected!
    with pytest.raises(AssertionError, match="header6"):
        build_admission_dev_pack(n_units_per_scenario=1, horizon_steps=12, header_zones=6)

    dev_pack = build_admission_dev_pack(n_units_per_scenario=2, horizon_steps=16)
    blind_pack = build_admission_heldout_blind_pack(n_units_per_scenario=2, horizon_steps=16)

    # Verify all 3 tiers, all 3 consequence classes, and all 6 stress axes are covered in dev pack
    assert {sc.tier for sc in dev_pack} == {
        "tier1_single_loop",
        "tier2_in_domain_header3",
        "tier3_vapor_recomp_flash",
    }
    assert {sc.consequence_class for sc in dev_pack} == set(CONSEQUENCE_CLASSES)
    assert any(sc.stress.write_period_s > 10.0 for sc in dev_pack)
    assert any(sc.stress.comm_delay_s > 0.0 for sc in dev_pack)
    assert len({sc.stress.inner_ti_s for sc in dev_pack}) >= 3
    assert any(sc.stress.auth_loss_dur_s > 0.0 for sc in dev_pack)
    assert any(sc.stress.slow_sensor_period_s > 0.0 for sc in dev_pack)
    assert any(sc.stress.bottleneck_scale < 1.0 for sc in dev_pack)

    # Verify blind heldout pack properties
    assert all(sc.mother_family == "split_range_absorber" and sc.blind_unpaired for sc in blind_pack)
    assert {sc.consequence_class for sc in blind_pack} == set(CONSEQUENCE_CLASSES)
    with pytest.raises(AssertionError, match="heldout seed band"):
        build_admission_heldout_blind_pack(n_units_per_scenario=1, horizon_steps=12, seed=558100)

    # Simple public proportional controller using only public obs
    def _simple_p_ctl(obs: dict[str, torch.Tensor]) -> torch.Tensor:
        err = (obs["cv_target"] - obs["cv_value"]) * obs["cv_is_tracked"] * obs["cv_known"]
        # Map tracked CV error to paired MVs respecting issue eligibility
        pair = obs["pairing"]  # (B, ncv, nmv)
        gs = obs["gain_sign"]  # (B, nmv)
        elig = obs.get("mv_issue_eligible", obs["mv_mask"])
        drive = torch.einsum("bc,bcm->bm", err, pair) * gs
        return (0.12 * drive).clamp(-0.5, 0.5) * elig

    rep_hold = evaluate_admission_pack(dev_pack, controller=None, horizon_steps=16, gpu_wall_s=1.0)
    rep_cand = evaluate_admission_pack(dev_pack, controller=_simple_p_ctl, horizon_steps=16, gpu_wall_s=1.2)
    rep_blind = evaluate_admission_pack(blind_pack, controller=_simple_p_ctl, horizon_steps=16, gpu_wall_s=0.6)

    for rep in (rep_hold, rep_cand, rep_blind):
        assert rep["schema"] == ADMISSION_SCHEMA
        assert rep["effective_control_steps"] > 0
        assert rep["acceptance_stability"]["schema"] == "hflash-wiring-acceptance-stability/1.0"
        assert set(rep["summary"]["window_decision_gaps"].keys()) == {
            "first_response",
            "during_event",
            "recovery",
            "full",
        }
        # Strictly JSON-serializable
        encoded = json.dumps(rep, allow_nan=False)
        assert ADMISSION_SCHEMA in encoded

    # Hold vs Hold must have exact 0.0 decision gap across all windows
    for wname, gval in rep_hold["summary"]["window_decision_gaps"].items():
        assert abs(float(gval)) < 1e-12, f"Expected 0 gap for Hold vs Hold on {wname}, got {gval}"

    # Long-window slicing (zero resampling) AND base_substeps=4 vs fine_substeps=16 replay audit
    sc_vrf = next(sc for sc in dev_pack if sc.scenario_id == "dev_t3_vapor_recomp_flash_should_switch_joint")
    audit = run_long_window_and_fine_integrator_audit(
        sc_vrf,
        _simple_p_ctl,
        short_steps=12,
        long_steps=20,
        base_substeps=4,
        fine_substeps=16,
    )
    assert audit["window_slicing"]["zero_resampling_prefix_exact"] is True
    assert audit["window_slicing"]["prefix_max_pv_diff"] == 0.0
    assert audit["window_slicing"]["prefix_max_loss_diff"] == 0.0
    assert audit["max_pv_diff"] is not None and audit["max_pv_diff"] < 5e-2
    assert audit["mean_pv_diff"] is not None and audit["mean_pv_diff"] < 1e-2
    assert audit["max_loss_diff"] is not None and audit["max_loss_diff"] < 5e-2
    assert audit["trip_agreement"] is True
    json.dumps(audit, allow_nan=False)

    # Dual-axis equal-budget comparison: equal effective_control_steps AND equal gpu_wall_s
    base_curve = [
        {"effective_control_steps": 1000, "gpu_wall_s": 10.0, "mean_loss": 2.0, "actual_actuator_travel": 1.0, "decision_gap": 0.0},
        {"effective_control_steps": 2000, "gpu_wall_s": 20.0, "mean_loss": 1.4, "actual_actuator_travel": 0.9, "decision_gap": 0.6},
        {"effective_control_steps": 4000, "gpu_wall_s": 40.0, "mean_loss": 1.0, "actual_actuator_travel": 0.8, "decision_gap": 1.0},
    ]
    cand_curve = [
        {"effective_control_steps": 1000, "gpu_wall_s": 15.0, "mean_loss": 1.6, "actual_actuator_travel": 0.85, "decision_gap": 0.4},
        {"effective_control_steps": 2000, "gpu_wall_s": 30.0, "mean_loss": 1.0, "actual_actuator_travel": 0.75, "decision_gap": 1.0},
        {"effective_control_steps": 4000, "gpu_wall_s": 60.0, "mean_loss": 0.7, "actual_actuator_travel": 0.70, "decision_gap": 1.3},
    ]
    cmp_res = summarize_equal_budget_comparison(base_curve, cand_curve)
    assert cmp_res["schema"] == ADMISSION_SCHEMA
    assert cmp_res["equal_effective_control_steps"]["overlap_valid"] is True
    assert cmp_res["equal_effective_control_steps"]["common_budget"] == pytest.approx(4000.0)
    assert cmp_res["equal_effective_control_steps"]["final_delta"]["mean_loss"] == pytest.approx(-0.3)

    assert cmp_res["equal_gpu_wall_s"]["overlap_valid"] is True
    assert cmp_res["equal_gpu_wall_s"]["common_budget"] == pytest.approx(40.0)
    # At gpu_wall_s=40.0: baseline mean_loss=1.0; candidate interpolates between (30s, 1.0) and (60s, 0.7) -> 0.9 -> delta = -0.1
    assert cmp_res["equal_gpu_wall_s"]["final_delta"]["mean_loss"] == pytest.approx(-0.1, abs=1e-6)
    # Also verify summarize_equal_budget_comparison directly on evaluate_admission_pack outputs & disjoint budgets
    rep_hold_short = evaluate_admission_pack(dev_pack, controller=None, horizon_steps=8, gpu_wall_s=0.5)
    rep_cand_short = evaluate_admission_pack(dev_pack, controller=_simple_p_ctl, horizon_steps=8, gpu_wall_s=0.6)
    cmp_direct = summarize_equal_budget_comparison([rep_hold_short, rep_hold], [rep_cand_short, rep_cand])
    assert cmp_direct["equal_effective_control_steps"]["overlap_valid"] is True
    cmp_disjoint = summarize_equal_budget_comparison([rep_hold], [rep_cand])
    assert cmp_disjoint["equal_gpu_wall_s"]["overlap_valid"] is False
    json.dumps(cmp_res, allow_nan=False)
    json.dumps(cmp_direct, allow_nan=False)
    json.dumps(cmp_disjoint, allow_nan=False)


# ---------------------------------------------------------------------------
# 7. Reviewer Reproducer 1: Layered Work-Order Fingerprints, Slew Drift & Unit Records
# ---------------------------------------------------------------------------
def test_repro1_layered_work_order_fingerprints_slew_drift_and_unit_records() -> None:
    # A. Declarative single field-layer registry sanity
    assert len(WORK_ORDER_FACT_FIELDS) >= 10
    layers_seen = {f.layer for f in WORK_ORDER_FACT_FIELDS}
    assert layers_seen == {"physical", "controller_view", "both"}
    assert len({f.name for f in WORK_ORDER_FACT_FIELDS}) == len(WORK_ORDER_FACT_FIELDS)

    # B. Exact Reviewer Reproducer 1: p.ws[0]["slew"] 0.10 vs 0.05 MUST yield distinct layered & combined IDs!
    def _compile_with_slew(slew_val: float):
        p = build_admission_single_loop()
        p.ws[0]["slew"] = slew_val
        b = build_mech(
            1,
            plants=[p],
            seed=558,
            dims="compact",
            nseg=1,
            quiet=True,
            permute_slots=False,
            pace_range=(1.0, 1.0),
        )
        rec = WorkOrderRecipe(
            partition_family="single_loop",
            partition_topology="single",
            split="dev",
            wiring_modes=("all_direct",),
            plan_steps=32,
            fixed_nseg=1,
            readback_modes=("normal",),
        )
        return compile_work_order(b, rec, seed=558, calm_reset=True)

    wo_a = _compile_with_slew(0.10)
    wo_b = _compile_with_slew(0.05)

    assert wo_a.verify_integrity() is True
    assert wo_b.verify_integrity() is True
    assert wo_a.physical_task_id != wo_b.physical_task_id
    assert wo_a.controller_view_id != wo_b.controller_view_id
    assert wo_a.work_order_id != wo_b.work_order_id
    assert wo_a.unit_physical_task_ids != wo_b.unit_physical_task_ids
    assert wo_a.unit_controller_view_ids != wo_b.unit_controller_view_ids

    # Confirm actual tick-28 trajectory & loss diverge between slew=0.10 and slew=0.05
    st_a, st_b = wo_a.initial_state.clone(), wo_b.initial_state.clone()
    act_push = torch.full((1, wo_a.batch.nmv), 0.5, dtype=wo_a.batch.dtype)
    for k in range(29):
        st_a, out_a = step(wo_a.batch, st_a, act_push if k < 4 else torch.zeros_like(act_push), k, calm=True)
        st_b, out_b = step(wo_b.batch, st_b, act_push if k < 4 else torch.zeros_like(act_push), k, calm=True)
    assert abs(float(st_a.xv[0, 0].item()) - float(st_b.xv[0, 0].item())) > 1e-3

    # C. Post-compile mutation detection in verify_integrity() across physical & controller_view tensors
    wo_mut_slew = wo_a.select_units([0])
    wo_mut_slew.batch.c["slew"][0, 0] = 0.05
    with pytest.raises(ValueError, match="physical_task_id mismatch"):
        wo_mut_slew.verify_integrity()

    wo_mut_state = wo_a.select_units([0])
    wo_mut_state.initial_state.yt = wo_mut_state.initial_state.yt + 0.01
    with pytest.raises(ValueError, match="physical_task_id mismatch"):
        wo_mut_state.verify_integrity()

    wo_mut_rb = wo_a.select_units([0])
    assert wo_mut_rb.batch.wiring_spec is not None and wo_mut_rb.batch.wiring_spec.readback_spec is not None
    wo_mut_rb.batch.wiring_spec.readback_spec.mode[0, 0] = READBACK_MODE_NONE
    with pytest.raises(ValueError, match="controller_view_id mismatch"):
        wo_mut_rb.verify_integrity()

    # D. Strict layer separation: view-only readback change keeps physical_task_id IDENTICAL while changing controller_view_id!
    wo_norm = clone_paired_work_order(wo_a, readback_mode="normal", calm_reset=True)
    wo_none = clone_paired_work_order(wo_a, readback_mode="none", calm_reset=True)
    assert wo_norm.verify_integrity() is True and wo_none.verify_integrity() is True
    assert wo_norm.physical_task_id == wo_none.physical_task_id
    assert wo_norm.controller_view_id != wo_none.controller_view_id
    assert wo_norm.work_order_id != wo_none.work_order_id

    # E. Per-unit fingerprint invariance across select_units / split_buckets & freezable to_unit_records()
    p_vrf = build_vapor_recomp_flash()
    b_vrf = build_mech(
        4, plants=[p_vrf], seed=5588, dims="compact", nseg=1, quiet=True, permute_slots=False, pace_range=(1.0, 1.0)
    )
    wo_multi = compile_work_order(
        b_vrf,
        WorkOrderRecipe(
            partition_family="vapor_recomp_flash",
            partition_topology="flash_mvr",
            split="dev",
            wiring_modes=("all_direct", "mixed_direct_sp"),
            plan_steps=16,
            fixed_nseg=1,
            readback_modes=("normal", "none", "stale", "delayed"),
        ),
        seed=5588,
        calm_reset=True,
    )
    order = [2, 0, 3, 1]
    bks = wo_multi.split_buckets([2, 2], order=order)
    assert all(bk.verify_integrity() for bk in bks)
    assert bks[0].unit_physical_task_ids == (wo_multi.unit_physical_task_ids[2], wo_multi.unit_physical_task_ids[0])
    assert bks[0].unit_controller_view_ids == (
        wo_multi.unit_controller_view_ids[2],
        wo_multi.unit_controller_view_ids[0],
    )

    records = wo_multi.to_unit_records()
    assert isinstance(records, tuple) and len(records) == 4
    encoded = json.dumps(records, allow_nan=False)
    assert wo_multi.work_order_id in encoded
    for u, rec_u in enumerate(records):
        assert rec_u["unit_idx"] == u
        assert rec_u["physical_task_id"] == wo_multi.physical_task_id
        assert rec_u["controller_view_id"] == wo_multi.controller_view_id
        assert rec_u["work_order_id"] == wo_multi.work_order_id
        assert rec_u["unit_physical_task_id"] == wo_multi.unit_physical_task_ids[u]
        assert rec_u["unit_controller_view_id"] == wo_multi.unit_controller_view_ids[u]
        for req_sec in (
            "equation_and_solver",
            "ranges_and_slew",
            "targets",
            "regime",
            "clocks",
            "handover_state",
            "in_flight_queue",
        ):
            assert req_sec in rec_u


# ---------------------------------------------------------------------------
# 8. Reviewer Reproducer 2: Independent Readback (Zero Family Leakage) & Cross-Matrix
# ---------------------------------------------------------------------------
def test_repro2_independent_readback_zero_family_leakage_and_cross_matrix(tmp_path: Path) -> None:
    # A. Backward compatibility: default independent_readback=False emits exact OBS_KEYS_V3 (zero drift!)
    b_leg = build_prior(4, family="standard_v2", seed=1234, dims=(4, 3), quiet=True)
    assert "rb_mode" not in b_leg.c
    obs_leg = observe(b_leg, reset(b_leg, calm=True), 0)
    assert set(obs_leg.keys()) == set(OBS_KEYS_V3)

    # B. Exact Reviewer Reproducer 2: independent_readback=True across ALL 14 linear families -> ZERO family leakage!
    assert len(FAMILIES) == 14
    known_units_by_fam: dict[str, int] = {}
    mode_counts_by_fam: dict[str, dict[int, int]] = {}
    for fam in FAMILIES:
        b_fam = build_prior(16, family=fam, seed=1234, dims=(4, 3), quiet=True, independent_readback=True)
        st_fam = reset(b_fam, calm=True)
        obs_fam = observe(b_fam, st_fam, 0)
        assert "mv_actual" in obs_fam and "mv_actual_known" in obs_fam and "mv_actual_age" in obs_fam
        mvm = b_fam.c["mvm"] > 0.5
        known_u = int(((obs_fam["mv_actual_known"] > 0.5) & mvm).any(dim=-1).sum().item())
        known_units_by_fam[fam] = known_u
        modes_list = b_fam.c["rb_mode"][mvm].tolist()
        mode_counts_by_fam[fam] = {m: modes_list.count(m) for m in (0, 1, 2, 3)}
        # Every family MUST expose readback independently of CapSpec (no 0/208 exclusivity!)
        assert known_u >= 8, f"Family {fam} leaked readback absence: only {known_u}/16 units had known readback"
        for m_id in (READBACK_MODE_NORMAL, READBACK_MODE_NONE, READBACK_MODE_STALE, READBACK_MODE_DELAYED):
            assert mode_counts_by_fam[fam][m_id] > 0, f"Family {fam} missing readback mode {m_id}"

    # constraint_conflict_cascade MUST NOT have privileged readback visibility vs standard_v2!
    assert known_units_by_fam["constraint_conflict_cascade"] == known_units_by_fam["standard_v2"]
    assert mode_counts_by_fam["constraint_conflict_cascade"] == mode_counts_by_fam["standard_v2"]

    # C. Pure-tensor ReadbackSpec (normal/none/stale/delayed) semantics + freeze_pack lossless round-trip + 0-drift when None
    b_raw = build_prior(1, seed=5590, dims=(4, 4), quiet=True, permute_slots=False)
    b_raw.c["mvm"][:] = 1.0
    ch_specs = [
        ChannelWiringSpec(
            mv_idx=j,
            physical_device_id=f"RB_DEV_{j}",
            write_tag=f"RB{j}.CMD",
            write_unit="%",
            role="direct_actuator",
            write_scale=100.0,
        )
        for j in range(4)
    ]
    b_no_rb = compile_wiring_recipe(b_raw, ch_specs, readback_spec=None)
    pd_no_rb = b_no_rb.wiring_spec.to_pack_dict()
    assert not any("readback_spec" in k for k in pd_no_rb["tensors"])
    assert "readback_spec_ring_depth" not in pd_no_rb["meta"]

    rb_spec = ReadbackSpec.from_modes(
        [["normal", "none", "stale", "delayed"]],
        delay_ticks=2,
        stale_period_ticks=5,
        device=b_raw.device,
    )
    b_rb = compile_wiring_recipe(b_raw, ch_specs, readback_spec=rb_spec)
    pack_path = tmp_path / "rb_spec_pack.npz"
    entry = freeze_pack(b_rb, pack_path, suite_name="rb-spec")
    thawed, _ = thaw_pack(pack_path, expected_sha256=entry["sha256"])
    b_rb_thaw = thawed[0]
    assert b_rb_thaw.wiring_spec is not None and b_rb_thaw.wiring_spec.readback_spec == rb_spec

    st_rb = reset(b_rb_thaw, calm=True)
    xv_hist: list[torch.Tensor] = [st_rb.xv[0].clone()]
    for k in range(6):
        obs_k = observe(b_rb_thaw, st_rb, k)
        # ch0 normal: known=1, age=0
        assert float(obs_k["mv_actual_known"][0, 0].item()) == 1.0
        assert float(obs_k["mv_actual_age"][0, 0].item()) == 0.0
        # ch1 none: known=0, age=0
        assert float(obs_k["mv_actual_known"][0, 1].item()) == 0.0
        assert float(obs_k["mv_actual_age"][0, 1].item()) == 0.0
        # ch2 stale (period=5): known=1, starts stale at handover (age=1), increments 1..5 then refreshes to 0 at k=5
        assert float(obs_k["mv_actual_known"][0, 2].item()) == 1.0
        expected_stale_age = float(k + 1) if k < 5 else 0.0
        assert float(obs_k["mv_actual_age"][0, 2].item()) == expected_stale_age
        # ch3 delayed (delay=2): known=1, age=min(k, 2)
        assert float(obs_k["mv_actual_known"][0, 3].item()) == 1.0
        assert float(obs_k["mv_actual_age"][0, 3].item()) == float(min(k, 2))
        st_rb, _ = step(b_rb_thaw, st_rb, torch.full((1, 4), 0.25, dtype=b_raw.dtype), k, calm=True)
        xv_hist.append(st_rb.xv[0].clone())

    # D. Crossed-matrix acceptance helper: 4 readback x 3 fault x 5 wiring = 60 cells!
    xmat = run_readback_fault_cross_matrix(n_units=1, horizon_steps=16, substeps=4)
    assert xmat["schema"] == ADMISSION_SCHEMA
    assert xmat["n_cells"] == len(READBACK_CROSS_MODES) * len(FAULT_CROSS_MODES) * len(WIRING_CROSS_MODES) == 60
    assert xmat["summary"]["all_wiring_modes_device_auth_consistent"] is True
    assert xmat["summary"]["bumpless_all_in_spec"] is True
    assert xmat["summary"]["bumpless_total_trips"] == 0
    for wm in WIRING_CROSS_MODES:
        w_info = xmat["by_wiring_mode"][wm]
        assert w_info["n_cells"] == 12
        assert w_info["fixed_device_and_auth_consistent"] is True
        assert w_info["bumpless_all_in_spec"] is True
        assert float(w_info["bumpless_max_first_tick_delta"]) <= 1e-6
        assert w_info["bumpless_total_trips"] == 0
        # Real-disturbance closed-loop readback benefit on BOTH constrained and recovery!
        assert float(w_info["readback_benefit_normal_vs_none_constrained"]) > 0.0
        assert float(w_info["readback_benefit_normal_vs_none_recovery"]) > 0.0
    assert float(xmat["by_readback_mode"]["normal"]["readback_known_rate"]) == pytest.approx(1.0)
    assert float(xmat["by_readback_mode"]["none"]["readback_known_rate"]) == pytest.approx(0.0)
    assert float(xmat["by_readback_mode"]["stale"]["readback_mean_age_ticks"]) > 0.0
    assert float(xmat["by_readback_mode"]["delayed"]["readback_mean_age_ticks"]) > 0.0
    assert float(xmat["by_readback_mode"]["normal"]["disturbance_mean_loss"]) < float(
        xmat["by_readback_mode"]["none"]["disturbance_mean_loss"]
    )
    json.dumps(xmat, allow_nan=False)


# ---------------------------------------------------------------------------
# 9. Reviewer Reproducer 3: Writable Insufficient-Info Pairs, 4-Count Metering,
#    Matched-Continuation should_switch & Untruncated Recovery Auditing
# ---------------------------------------------------------------------------
def test_repro3_admission_writable_pairs_4meters_matched_continuation_and_untruncated_recovery() -> None:
    dev_pack = build_admission_dev_pack(n_units_per_scenario=2, horizon_steps=16)
    blind_pack = build_admission_heldout_blind_pack(n_units_per_scenario=2, horizon_steps=16)

    def _simple_p_ctl(obs: dict[str, torch.Tensor]) -> torch.Tensor:
        err = (obs["cv_target"] - obs["cv_value"]) * obs["cv_is_tracked"] * obs["cv_known"]
        drive = torch.einsum("bc,bcm->bm", err, obs["pairing"]) * obs["gain_sign"]
        return (0.12 * drive).clamp(-0.5, 0.5) * obs.get("mv_issue_eligible", obs["mv_mask"])

    def _wrong_sign_ctl(obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return -_simple_p_ctl(obs)

    # A. 4 separate explicit step/receipt meters (pure eval rl_updated_steps == 0; RL ledger populates independently)
    rep_dev = evaluate_admission_pack(dev_pack, _simple_p_ctl, horizon_steps=16)
    rep_blind = evaluate_admission_pack(blind_pack, _simple_p_ctl, horizon_steps=16)
    ledger_map = {sc.scenario_id: 7 for sc in dev_pack}
    rep_dev_rl = evaluate_admission_pack(dev_pack, _simple_p_ctl, horizon_steps=16, rl_ledger=ledger_map)

    assert rep_dev["rl_updated_steps"] == 0
    assert rep_dev_rl["rl_updated_steps"] == 7 * len(dev_pack)
    assert rep_dev_rl["planned_steps"] == rep_dev["planned_steps"]
    assert rep_dev_rl["alive_writable_decision_steps"] == rep_dev["alive_writable_decision_steps"]
    assert rep_dev_rl["settled_received_steps"] == rep_dev["settled_received_steps"]
    assert rep_dev["effective_control_steps"] == rep_dev["alive_writable_decision_steps"]
    assert rep_dev["planned_steps"] > rep_dev["alive_writable_decision_steps"]

    # B. Strict separation of `reject_write_unconfirmed` (0 writable steps!) vs genuine writable `insufficient_public_info` pairs!
    for pack, rep in ((dev_pack, rep_dev), (blind_pack, rep_blind)):
        sc_by_id = {sc.scenario_id: sc for sc in pack}
        rej_rows = [s for s in rep["scenarios"] if s["consequence_class"] == "reject_write_unconfirmed"]
        ii_rows = [s for s in rep["scenarios"] if s["consequence_class"] == "insufficient_public_info"]
        assert len(rej_rows) >= 1 and len(ii_rows) >= 2

        for r_row in rej_rows:
            assert r_row["planned_steps"] > 0
            assert r_row["alive_writable_decision_steps"] == 0
            assert r_row["effective_control_steps"] == 0
            assert r_row["settled_received_steps"] == 0
            assert r_row["factual_summary"]["valid_window_ticks"] == 0
            assert r_row["factual_summary"]["packets_sent_count"] == 0

        for ii_row in ii_rows:
            assert ii_row["alive_writable_decision_steps"] > 0
            assert ii_row["factual_summary"]["valid_window_ticks"] > 0
            assert ii_row["pair_group_id"] is not None and ii_row["pair_member"] in ("A", "B")

        assert len(rep["pair_diagnostics"]) >= 1
        for pg_id, pd in rep["pair_diagnostics"].items():
            assert pd["same_controller_view_id"] is True
            assert pd["distinct_physical_task_id"] is True
            assert pd["handover_obs_max_abs_diff"] == 0.0
            assert pd["first_action_max_abs_diff"] == 0.0
            assert pd["writable_decision_steps_A"] > 0 and pd["writable_decision_steps_B"] > 0

            # Verify bit-identical multi-tick zero-action prefix AND opposite optimal actions on A vs B!
            sc_a = sc_by_id[pd["scenario_A"]]
            sc_b = sc_by_id[pd["scenario_B"]]
            st_a, st_b = sc_a.work_order.initial_state.clone(), sc_b.work_order.initial_state.clone()
            z_act = torch.zeros((sc_a.work_order.n_units, sc_a.work_order.batch.nmv), dtype=sc_a.work_order.batch.dtype)
            for k in range(3):
                oa = observe(sc_a.work_order.batch, st_a, k, unpaired=sc_a.blind_unpaired)
                ob = observe(sc_b.work_order.batch, st_b, k, unpaired=sc_b.blind_unpaired)
                for ok in oa:
                    if k == 0:
                        assert torch.equal(oa[ok], ob[ok]), f"Handover obs {ok} diverged at k=0 for {pg_id}"
                    else:
                        max_d = float((oa[ok].to(torch.float64) - ob[ok].to(torch.float64)).abs().max().item())
                        assert max_d <= 1e-5, f"Prefix obs {ok} diverged by {max_d} at k={k} for {pg_id}"
                st_a, _ = step(sc_a.work_order.batch, st_a, z_act, k, calm=True)
                st_b, _ = step(sc_b.work_order.batch, st_b, z_act, k, calm=True)

            # Single-step probe with +0.5 vs -0.5 on A vs B: optimal direction MUST be opposite!
            def _probe_loss(sc_x, sgn: float) -> float:
                st_x = sc_x.work_order.initial_state.clone()
                tot = 0.0
                for k in range(10):
                    a_x = torch.full(
                        (sc_x.work_order.n_units, sc_x.work_order.batch.nmv),
                        sgn if k == 0 else 0.0,
                        dtype=sc_x.work_order.batch.dtype,
                    )
                    st_x, out_x = step(sc_x.work_order.batch, st_x, a_x, k, calm=True)
                    tot += float(out_x.loss.mean().item())
                return tot / 10.0

            la_pos, la_neg = _probe_loss(sc_a, 0.5), _probe_loss(sc_a, -0.5)
            lb_pos, lb_neg = _probe_loss(sc_b, 0.5), _probe_loss(sc_b, -0.5)
            assert (la_pos < la_neg) == (lb_neg < lb_pos), (
                f"Expected opposite optimal action signs for {pg_id}: A=({la_pos:.4f},{la_neg:.4f}) B=({lb_pos:.4f},{lb_neg:.4f})"
            )

    # C. Matched-continuation single-step / comparable-budget `should_switch` + `first_step_agreement`
    sc_sw = next(sc for sc in dev_pack if sc.scenario_id == "dev_t1_single_loop_should_switch_joint")
    rep_good = evaluate_admission_pack([sc_sw], _simple_p_ctl, horizon_steps=16)
    rep_bad = evaluate_admission_pack([sc_sw], _wrong_sign_ctl, horizon_steps=16)
    rep_ref_match = evaluate_admission_pack([sc_sw], _simple_p_ctl, reference_controller=_simple_p_ctl, horizon_steps=16)
    rep_ref_opp = evaluate_admission_pack([sc_sw], _wrong_sign_ctl, reference_controller=_simple_p_ctl, horizon_steps=16)

    mc_good = rep_good["scenarios"][0]["matched_continuation"]
    mc_bad = rep_bad["scenarios"][0]["matched_continuation"]
    assert mc_good["applicable"] is True
    assert mc_good["cand_cmd_tv"] == pytest.approx(mc_good["opp_cmd_tv"], rel=1e-6, abs=1e-9)
    assert mc_good["cand_actual_actuator_travel"] > 0.0 and mc_good["opp_actual_actuator_travel"] > 0.0
    assert mc_good["comparable_budget_gap"] > 0.0
    assert mc_bad["comparable_budget_gap"] < 0.0
    assert rep_good["scenarios"][0]["first_step_agreement"] == pytest.approx(1.0)
    assert rep_bad["scenarios"][0]["first_step_agreement"] == pytest.approx(0.0)
    assert rep_ref_match["scenarios"][0]["first_step_agreement"] == pytest.approx(1.0)
    assert rep_ref_opp["scenarios"][0]["first_step_agreement"] == pytest.approx(0.0)

    # D. Exact Reviewer Reproducer 3 (Truncated Recovery Window): header3 at horizon_steps == event_end_step == 7!
    sc_hdr = next(sc for sc in dev_pack if sc.tier == "tier2_in_domain_header3" and sc.consequence_class == "should_switch")
    assert sc_hdr.event_end_step == 7
    rep_trunc = evaluate_admission_pack([sc_hdr], _simple_p_ctl, horizon_steps=sc_hdr.event_end_step)
    s_tr = rep_trunc["scenarios"][0]
    assert s_tr["windows"]["recovery"] == {
        "start_step": 7,
        "end_step": 7,
        "n_ticks": 0,
        "status": "unobserved",
        "loss": None,
        "ref_loss": None,
        "decision_gap": None,
        "loss_ratio": None,
    }
    assert s_tr["recovery_status"] == "unobserved"
    assert s_tr["recovery_time_s"] is None
    assert s_tr["sustained_in_band_recovery"] is None
    assert s_tr["end_of_shift_stable"] is None
    json.dumps(rep_trunc, allow_nan=False)

    # E. Non-truncated recovery: recovery_time_s >= dt_s (NEVER bogus 0.0!) AND separate sustained_in_band_recovery vs end_of_shift_stable!
    sc_hold_ok = next(sc for sc in dev_pack if sc.scenario_id == "dev_t1_single_loop_hold_ok")
    rep_ok = evaluate_admission_pack([sc_hold_ok], controller=None, horizon_steps=16)
    s_ok = rep_ok["scenarios"][0]
    assert s_ok["recovery_status"] == "recovered"
    assert s_ok["recovery_time_s"] is not None and s_ok["recovery_time_s"] >= s_ok["dt_s"]
    assert s_ok["sustained_in_band_recovery"] is True
    assert s_ok["end_of_shift_stable"] is True

    # Late-shift destabilizer controller: stays calm after event_end_step (achieving sustained_in_band_recovery=True),
    # then slams actuator near end of shift -> end_of_shift_stable=False! Proves the 2 fields are genuinely separate!
    class _LateDestabilizer:
        def __init__(self) -> None:
            self._k = 0

        def reset(self, spec) -> None:
            self._k = 0

        def act(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
            t = self._k
            self._k += 1
            if t >= 11:
                return torch.ones_like(obs["mv_pos"]) * obs["mv_mask"]
            return torch.zeros_like(obs["mv_pos"])

    rep_split = evaluate_admission_pack([sc_hold_ok], controller=_LateDestabilizer(), horizon_steps=16)
    s_sp = rep_split["scenarios"][0]
    assert s_sp["recovery_status"] == "recovered"
    assert s_sp["sustained_in_band_recovery"] is True
    assert s_sp["end_of_shift_stable"] is False
    json.dumps(rep_split, allow_nan=False)


# ---------------------------------------------------------------------------
# 10. Issue #558 Physical Coordinate Parity & Single-Source Unit Provenance
# ---------------------------------------------------------------------------
def test_issue_558_cross_matrix_physical_coordinates_and_unit_provenance() -> None:
    """Verify #558 Defect #1 & #2 purely within standalone hflash (zero aio imports)."""
    from hflash.admission import WIRING_CROSS_MODES, _build_cross_matrix_base_work_order
    from hflash.plants.pretrain_suite.mixing_tank_cascade import mixing_tank_cascade
    from hflash.wiring import DIMENSIONLESS_UNIT
    from hflash.work_order import resolve_mv_physical_write_point

    # A. Defect #1: `_build_cross_matrix_base_work_order` derives P_sp (2 + 4*u bar) & all MV/PV
    # write-point transforms directly from the plant's physical spec across all 5 wiring modes.
    for wm in WIRING_CROSS_MODES:
        wo, _, _ = _build_cross_matrix_base_work_order(
            wm, n_units=1, horizon_steps=12, seed=558, substeps=4
        )
        b = wo.batch
        spec_p = b.public_spec(episode=0, units="physical", unpaired=False)
        descs = {
            d.mv_name: d
            for d in b.wiring_spec.public_write_point_descriptors(b, episode=0, units="physical", k=0)
        }
        if wm in ("native_sp", "mixed_1", "mixed_2"):
            # P_sp is ALWAYS 2..6 bar (offset=2.0, scale=4.0), slew=0.25 bar
            j_p = spec_p.mv_names.index("P_sp")
            st = wo.initial_state.clone()
            obs0 = observe(b, st, 0, units="physical")
            assert spec_p.mv_units[j_p] == "bar"
            assert descs["P_sp"].write_unit == "bar"
            assert descs["P_sp"].write_offset == pytest.approx(2.0, abs=1e-6)
            assert descs["P_sp"].write_scale == pytest.approx(4.0, abs=1e-6)
            assert descs["P_sp"].write_lo == pytest.approx(float(obs0["mv_lo"][0, j_p].item()), abs=1e-5)
            assert descs["P_sp"].write_hi == pytest.approx(float(obs0["mv_hi"][0, j_p].item()), abs=1e-5)
            assert descs["P_sp"].write_slew == pytest.approx(0.25, abs=1e-5)

            p0_mv = float(obs0["mv_pos"][0, j_p].item())
            p0_wp = float(obs0["mv_write_point_pos"][0, j_p].item())
            assert p0_wp == pytest.approx(p0_mv, abs=1e-5)

            # +1 step on P_sp -> exact +0.25 bar delta on BOTH mv_pos and mv_write_point_pos!
            a_up = torch.zeros((1, b.nmv), dtype=b.dtype)
            a_up[0, j_p] = 1.0
            st1, _ = step(b, st, a_up, 0, calm=True)
            obs1 = observe(b, st1, 1, units="physical")
            p1_mv = float(obs1["mv_pos"][0, j_p].item())
            p1_wp = float(obs1["mv_write_point_pos"][0, j_p].item())
            assert p1_wp == pytest.approx(p1_mv, abs=1e-5)
            assert (p1_mv - p0_mv) == pytest.approx(0.25, abs=1e-5)
            assert (p1_wp - p0_wp) == pytest.approx(0.25, abs=1e-5)

            # -1 step on P_sp -> exact -0.25 bar return to initial coordinate!
            a_dn = torch.zeros((1, b.nmv), dtype=b.dtype)
            a_dn[0, j_p] = -1.0
            st2, _ = step(b, st1, a_dn, 1, calm=True)
            obs2 = observe(b, st2, 2, units="physical")
            p2_mv = float(obs2["mv_pos"][0, j_p].item())
            p2_wp = float(obs2["mv_write_point_pos"][0, j_p].item())
            assert p2_wp == pytest.approx(p2_mv, abs=1e-5)
            assert (p2_mv - p1_mv) == pytest.approx(-0.25, abs=1e-5)
            assert (p2_wp - p1_wp) == pytest.approx(-0.25, abs=1e-5)
        elif wm == "direct_actuator":
            st = wo.initial_state.clone()
            obs0 = observe(b, st, 0, units="physical")
            for j_m, m_nm in enumerate(spec_p.mv_names):
                assert descs[m_nm].write_unit == spec_p.mv_units[j_m]
                assert float(obs0["mv_write_point_pos"][0, j_m].item()) == pytest.approx(
                    float(obs0["mv_pos"][0, j_m].item()), abs=1e-5
                )

        # In ALL modes, no channel fabricates "" or "eu"; outer_pi_sp carries its inner PV's physical unit
        for d in descs.values():
            assert d.write_unit not in ("", "eu")
            if d.role == "outer_pi_sp":
                assert d.inner_pv_idx is not None
                assert d.write_unit == spec_p.cv_units[d.inner_pv_idx]

    # B. Defect #2: `mixing_tank_cascade` propagates real engineering units (`Q_coil` -> `kW`,
    # flows -> `m3/h`), NEVER fabricating `%`!
    b_mix = build_mech(
        2,
        plants=[mixing_tank_cascade()],
        seed=55802,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
        quiet=True,
    )
    sp_mix = b_mix.public_spec(episode=0, units="physical", unpaired=False)
    unit_by_mv = dict(zip(sp_mix.mv_names, sp_mix.mv_units))
    assert unit_by_mv["Q_coil"] == "kW"
    assert unit_by_mv["F_hot_sp"] == "m3/h"
    assert unit_by_mv["F_cold_sp"] == "m3/h"
    assert unit_by_mv["F_out_sp"] == "m3/h"

    wo_mix = compile_work_order(
        b_mix,
        WorkOrderRecipe(
            partition_family="mixing_tank_cascade",
            partition_topology="cascade",
            wiring_modes=("all_direct",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            plan_steps=8,
        ),
        seed=55802,
    )
    mix_descs = {
        d.mv_name: d
        for d in wo_mix.batch.wiring_spec.public_write_point_descriptors(
            wo_mix.batch, episode=0, units="physical", k=0
        )
    }
    assert mix_descs["Q_coil"].write_unit == "kW"
    assert 100.0 <= mix_descs["Q_coil"].write_lo < mix_descs["Q_coil"].write_hi <= 2000.0
    assert mix_descs["F_cold_sp"].write_unit == "m3/h"

    # C. Dimensionless linear simulation without phys_map or unit declarations MUST yield
    # explicit `DIMENSIONLESS_UNIT` ("dimensionless") and `(0.0, 1.0)` — NEVER `"%"` or `100.0`!
    b_lin = build_prior(1, seed=55803, dims=(4, 2), quiet=True, permute_slots=False)
    for j in range(b_lin.nmv):
        u_j, off_j, sc_j = resolve_mv_physical_write_point(b_lin, 0, j)
        assert u_j == DIMENSIONLESS_UNIT
        assert u_j != "%"
        assert off_j == pytest.approx(0.0)
        assert sc_j == pytest.approx(1.0)
    wo_lin = compile_work_order(
        b_lin,
        WorkOrderRecipe(
            partition_family="linear_dimless",
            partition_topology="standard_v2",
            wiring_modes=("all_direct",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            plan_steps=8,
        ),
        seed=55803,
    )
    for d in wo_lin.batch.wiring_spec.public_write_point_descriptors(
        wo_lin.batch, episode=0, units="physical", k=0
    ):
        assert d.write_unit == DIMENSIONLESS_UNIT
        assert d.write_unit != "%"
        assert d.write_scale == pytest.approx(1.0)
