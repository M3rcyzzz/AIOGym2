"""Comprehensive tests for Hflash Compiled Wiring & SimState Core (Issue #558 Pillars A & B).

Covers:
  - Generic capability introspection (`inspect_plant_port_capabilities`, zero plant-name branching)
    across single-loop, dual-loop shared supply, `excstr` (built-in `Tsp` PI), and 13-port
    `build_compositional_plant("header", 6, "ring")`.
  - Strict compile-time validation (refuse double-wrapping `excstr.Tsp`, refuse duplicate
    `physical_device_id` / `mv_idx`, explicitly preserve `role="unknown"`).
  - Unified `compile_wiring_recipe()` + `step()` across single-loop (`direct`, `pid_sp`),
    dual-loop shared supply (all 4 wirings: `direct/direct`, `pid_sp/pid_sp`, `direct/pid_sp`,
    `pid_sp/direct`), 13-port 6-zone ring header, and `SuiteRecipe(wiring=...)`.
  - Dual write points on one `physical_device_id` (pump speed `%` vs pump flow SP `t/h`) with
    separate per-write-point histories, distinct units, and zero-jump bumpless transfer.
  - `auth_epoch` revocation-then-regrant invalidation of in-flight delayed commands.
  - Independent vs atomic linked command groups across all 5 failure modes.
  - Distinct `remote_loss_inner_auto` vs `field_local_manual` physical trajectories.
  - All 4 mandatory bit-exact equivalence checks:
      1. Snapshot/restore (`clone()` & `state_dict()`/`load_state_dict()`) with commands in flight
      2. Per-unit permutation (`select_units(perm)`)
      3. Re-bucketing (unequal chunks, independent stepping, concat)
      4. Fixed action sequence with readback masked only -> bit-identical true physics
  - Pure Control Optimizer hygiene (zero `aio` imports, zero `price`/`work_order` fields).
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from typing import Sequence

import pytest
import torch

from hflash.bench.audit import _build_audit_linear_batch
from hflash.compose import SuiteRecipe, TaskSpec, compile_batch
from hflash.core.step import observe, reset, resume, step, step_pure
from hflash.core.types import ProcessBatch, SimState
from hflash.engine.expr import maximum, minimum
from hflash.engine.solver import Plant
from hflash.plants.compositional_mech import build_compositional_batch, build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.wiring import (
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_OUTER_PI_SP,
    ROLE_UNKNOWN,
    ChannelWiringSpec,
    CompiledWiring,
    WiringSimState,
    compile_wiring_recipe,
    concat_sim_states,
    concat_wired_batches,
    concat_wiring_states,
    inspect_batch_port_capabilities,
    inspect_plant_port_capabilities,
    observe_wired,
    set_local_manual,
    set_remote_auth,
    step_wired,
    switch_channel_write_point,
)


def _build_dual_loop_shared_supply_plant() -> Plant:
    """First-principles 2-zone shared-supply header mechanistic Plant (pure control physics)."""
    P = Plant("dual_loop_shared_supply", dt=10.0, time_unit=1.0, substeps=4, refresh=True)
    u_a = P.mv("u_a", 0.05, 0.95, 0.10, 0.45)
    u_b = P.mv("u_b", 0.05, 0.95, 0.10, 0.42)
    t_amb = P.load("T_amb", 25.0, 18.0, 35.0, measured=True)
    cap_sup = P.load("F_cap", 60.0, 36.0, 75.0)

    v_a = P.state("v_a", 0.45, lo=0.0, hi=1.0, scale=0.2)
    v_b = P.state("v_b", 0.42, lo=0.0, hi=1.0, scale=0.2)
    t_a = P.state("T_a", 72.0, lo=30.0, hi=120.0, scale=10.0)
    t_b = P.state("T_b", 68.0, lo=30.0, hi=120.0, scale=10.0)

    P.der(v_a, (u_a - v_a) / 4.0)
    P.der(v_b, (u_b - v_b) / 4.0)

    f_dem_a = 60.0 * v_a
    f_dem_b = 55.0 * v_b
    f_tot = maximum(f_dem_a + f_dem_b, 1e-3)
    f_hdr = minimum(f_tot, cap_sup)
    ratio = f_hdr / f_tot
    f_a = f_dem_a * ratio
    f_b = f_dem_b * ratio

    P.der(t_a, -(t_a - t_amb) / 40.0 + 0.05 * f_a + 0.004 * (t_b - t_a))
    P.der(t_b, -(t_b - t_amb) / 45.0 + 0.045 * f_b + 0.004 * (t_a - t_b))

    P.out("T_a", t_a, range=(40.0, 110.0), band=1.0, track=True, target=(62.0, 82.0))
    P.out("T_b", t_b, range=(40.0, 110.0), band=1.0, track=True, target=(58.0, 78.0))
    P.out("F_a", f_a, range=(0.0, 60.0), band=1.5, lo=2.0, hi=55.0)
    P.out("F_b", f_b, range=(0.0, 60.0), band=1.5, lo=2.0, hi=55.0)
    P.out("T_amb_m", t_amb, range=(15.0, 40.0), band=2.0, dv=True)
    return P


def _assert_sim_states_bit_exact(a: SimState, b: SimState) -> None:
    for f in dataclasses.fields(SimState):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if va is None or vb is None:
            assert va is None and vb is None, f"Mismatch None for SimState.{f.name}"
        else:
            assert torch.equal(va, vb), f"SimState.{f.name} not bit-exact: max diff {(va.float() - vb.float()).abs().max()}"
    assert (a.wiring_state is None) == (b.wiring_state is None)
    if a.wiring_state is not None and b.wiring_state is not None:
        _assert_wiring_states_bit_exact(a.wiring_state, b.wiring_state)


def _assert_wiring_states_bit_exact(a: WiringSimState, b: WiringSimState) -> None:
    for f in dataclasses.fields(WiringSimState):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(va, torch.Tensor):
            assert torch.equal(va, vb), f"WiringSimState.{f.name} not bit-exact"
        elif f.name == "in_flight":
            for qf in dataclasses.fields(va):
                assert torch.equal(getattr(va, qf.name), getattr(vb, qf.name)), f"in_flight.{qf.name} not bit-exact"
        elif f.name == "write_point_histories":
            assert set(va.keys()) == set(vb.keys()), f"history keys mismatch: {set(va.keys())} != {set(vb.keys())}"
            for key in va:
                ha, hb = va[key], vb[key]
                assert ha.write_unit == hb.write_unit
                assert ha.physical_device_id == hb.physical_device_id
                assert torch.equal(ha.length, hb.length)
                for u in range(ha.batch_size):
                    ln = int(ha.length[u].item())
                    assert torch.equal(ha.ticks[u, :ln], hb.ticks[u, :ln])
                    assert torch.equal(ha.values[u, :ln], hb.values[u, :ln])
                    assert torch.equal(ha.adopted[u, :ln], hb.adopted[u, :ln])


# ----------------------------------------------------------------------
# 1. Pure Control Optimizer Hygiene & Zero Unwired Regression
# ----------------------------------------------------------------------
def test_pure_control_hygiene_and_unwired_compat() -> None:
    wiring_src = (Path(__file__).resolve().parents[1] / "hflash" / "wiring.py").read_text(encoding="utf-8")
    tree = ast.parse(wiring_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("aio"), f"Forbidden aio import in hflash/wiring.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("aio"), f"Forbidden aio import in hflash/wiring.py: {mod}"
    low = wiring_src.lower()
    assert "work_order" not in low
    assert "price" not in low

    # Unwired batch leaves SimState & ProcessBatch behavior untouched
    b = _build_audit_linear_batch(n=3, ncv=3, nmv=2, nd=1, nq=0, nseg=1, seed=101)
    assert b.wiring_spec is None
    st = reset(b, calm=True)
    assert st.wiring_state is None
    assert len(dataclasses.fields(SimState)) == 42
    st2, _ = step(b, st, torch.zeros(3, 2), 0, calm=True)
    assert st2.wiring_state is None


# ----------------------------------------------------------------------
# 2. Capability Introspection & Strict Compile-Time Validation
# ----------------------------------------------------------------------
def test_capability_inspection_excstr_header13_and_strict_rejections() -> None:
    # A. excstr: generic ODE introspection detects built-in Tsp PI on EVERY episode (even with shuffled MV slots!)
    b_ex = build_mech(8, seed=0, plants=["excstr"], permute_slots=False)
    all_caps = inspect_batch_port_capabilities(b_ex)
    assert len(all_caps) == 8
    seen_tsp_slots: set[int] = set()
    for ep in range(8):
        caps_ep = inspect_plant_port_capabilities(b_ex, episode=ep)
        by_name = {c.port_name: c for c in caps_ep}
        assert by_name["Tsp"].has_builtin_regulator is True
        assert by_name["Tsp"].builtin_regulator_kind == "explicit_inner_pi"
        assert by_name["Tsp"].eligible_inner_pvs == ()
        assert by_name["q"].has_builtin_regulator is False
        assert by_name["q"].builtin_regulator_kind == "none"
        assert len(by_name["q"].eligible_inner_pvs) > 0
        seen_tsp_slots.add(by_name["Tsp"].port_idx)
    assert len(seen_tsp_slots) == 2, f"Expected shuffled Tsp across episodes, saw slots {seen_tsp_slots}"

    # Refuse wrapping excstr.Tsp with outer_pi_sp!
    b_ex0 = b_ex.select_units([0])
    caps0 = inspect_plant_port_capabilities(b_ex0)
    tsp_idx = next(c.port_idx for c in caps0 if c.port_name == "Tsp")
    q_idx = next(c.port_idx for c in caps0 if c.port_name == "q")

    with pytest.raises(ValueError, match="Cannot wrap a port that already has a built-in inner regulator"):
        compile_wiring_recipe(
            b_ex0,
            [
                ChannelWiringSpec(
                    mv_idx=tsp_idx,
                    physical_device_id="EX_CSTR_JACKET",
                    write_tag="TIC101.SP",
                    write_unit="K",
                    role="outer_pi_sp",
                    inner_pv_idx=0,
                    kp=1.0,
                    ti=10.0,
                ),
                ChannelWiringSpec(
                    mv_idx=q_idx,
                    physical_device_id="EX_CSTR_FEED",
                    write_tag="FV102.CMD",
                    write_unit="L/min",
                    role="direct_actuator",
                ),
            ],
        )

    # Accepting built_in_sp on Tsp and outer_pi_sp on q succeeds cleanly!
    b_ex_ok = compile_wiring_recipe(
        b_ex0,
        [
            ChannelWiringSpec(
                mv_idx=tsp_idx,
                physical_device_id="EX_CSTR_JACKET",
                write_tag="TIC101.SP",
                write_unit="K",
                role="built_in_sp",
            ),
            ChannelWiringSpec(
                mv_idx=q_idx,
                physical_device_id="EX_CSTR_FEED",
                write_tag="FIC102.SP",
                write_unit="L/min",
                role="outer_pi_sp",
                inner_pv_idx=caps0[q_idx].eligible_inner_pvs[0],
                kp=0.5,
                ti=15.0,
            ),
        ],
    )
    assert b_ex_ok.wiring_spec is not None
    assert int(b_ex_ok.wiring_spec.role_id[0, tsp_idx].item()) == ROLE_BUILT_IN_SP
    assert int(b_ex_ok.wiring_spec.role_id[0, q_idx].item()) == ROLE_OUTER_PI_SP
    st_ex = reset(b_ex_ok, calm=True)
    st_ex, out_ex = step(b_ex_ok, st_ex, torch.zeros(1, b_ex_ok.nmv), 0, calm=True)
    assert bool(torch.isfinite(out_ex.loss).all())

    # B. Refuse duplicate physical_device_id and duplicate mv_idx
    b_lin = _build_audit_linear_batch(n=2, ncv=3, nmv=2, nd=0, nq=0, nseg=1, seed=7)
    with pytest.raises(ValueError, match="Multiple active final write sources target the same physical device/drive"):
        compile_wiring_recipe(
            b_lin,
            [
                ChannelWiringSpec(mv_idx=0, physical_device_id="VALVE_SHARED", write_tag="V1.A", write_unit="%", role="direct_actuator"),
                ChannelWiringSpec(mv_idx=1, physical_device_id="VALVE_SHARED", write_tag="V1.B", write_unit="t/h", role="direct_actuator"),
            ],
        )
    with pytest.raises(ValueError, match="Multiple active final write sources target the same physical device/drive"):
        compile_wiring_recipe(
            b_lin,
            [
                ChannelWiringSpec(mv_idx=0, physical_device_id="DEV_A", write_tag="V1.A", write_unit="%", role="direct_actuator"),
                ChannelWiringSpec(mv_idx=0, physical_device_id="DEV_B", write_tag="V1.B", write_unit="%", role="direct_actuator"),
            ],
        )

    # C. Explicit preservation of role="unknown" and expose_role_to_policy=False
    b_unk = compile_wiring_recipe(
        b_lin,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="DEV_0",
                write_tag="TAG_0",
                write_unit="%",
                role="unknown",
            ),
            ChannelWiringSpec(
                mv_idx=1,
                physical_device_id="DEV_1",
                write_tag="TAG_1",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=1,
                kp=0.8,
                ti=12.0,
                expose_role_to_policy=False,
            ),
        ],
    )
    assert b_unk.wiring_spec is not None
    assert b_unk.wiring_spec.roles(0, policy_view=False) == ("unknown", "outer_pi_sp")
    assert b_unk.wiring_spec.roles(0, policy_view=True) == ("unknown", "unknown")
    assert int(b_unk.wiring_spec.role_id[0, 0].item()) == ROLE_UNKNOWN
    obs_w = observe_wired(b_unk, reset(b_unk, calm=True), 0)
    assert obs_w["wiring_role_id"][0].tolist() == [ROLE_UNKNOWN, ROLE_UNKNOWN]

    # D. 13-port 6-zone ring header capability inspection
    p_hdr = build_compositional_plant("header", 6, "ring")
    assert sum(w["kind"] == "mv" for w in p_hdr.ws) == 13
    b_hdr = build_compositional_batch(2, "header", n_zones=6, topology="ring", seed=11, permute_slots=False)
    caps_hdr = inspect_plant_port_capabilities(b_hdr, episode=0)
    assert len(caps_hdr) == 13
    assert all(c.active and not c.has_builtin_regulator and c.builtin_regulator_kind == "none" for c in caps_hdr)
    assert all(len(c.eligible_inner_pvs) > 0 for c in caps_hdr)


# ----------------------------------------------------------------------
# 3. Single-Loop, Dual-Loop (ALL 4 Wirings), 13-Port Header & SuiteRecipe
# ----------------------------------------------------------------------
def test_unified_compile_and_step_single_dual4_header13_and_suite_recipe() -> None:
    # A. Single-loop direct vs outer_pi_sp through ONE compile_wiring_recipe + step path
    b_s = _build_audit_linear_batch(n=2, ncv=1, nmv=1, nd=0, nq=0, nseg=1, seed=21)
    b_s_dir = compile_wiring_recipe(
        b_s,
        [ChannelWiringSpec(mv_idx=0, physical_device_id="FV1", write_tag="FV1.CMD", write_unit="%", role="direct_actuator")],
    )
    b_s_pi = compile_wiring_recipe(
        b_s,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="FV1",
                write_tag="FIC1.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=0.6,
                ti=45.0,
                initial_sp=0.62,
            )
        ],
    )
    st_d, st_p = reset(b_s_dir, calm=True), reset(b_s_pi, calm=True)
    for k in range(16):
        # Hold zero supervisory move: direct stays at u0=0.5, outer_pi_sp drives valve to track initial_sp=0.62!
        st_d, _ = step(b_s_dir, st_d, torch.zeros(2, 1), k, calm=True)
        st_p, _ = step(b_s_pi, st_p, torch.zeros(2, 1), k, calm=True)
    assert float((st_d.u - 0.5).abs().max().item()) < 1e-6
    assert float((st_p.u - st_d.u).abs().max().item()) > 0.05
    assert float((st_p.yt[:, 0] - 0.62).abs().mean().item()) < 0.03
    assert float((st_p.yt[:, 0] - 0.62).abs().mean().item()) < float((st_d.yt[:, 0] - 0.62).abs().mean().item())

    # B. Dual-loop shared supply: ALL 4 wirings through ONE entry point + heterogeneous concat parity!
    p_dual = _build_dual_loop_shared_supply_plant()
    b_dual_base = build_mech(1, seed=3, plants=[p_dual], dims="compact", permute_slots=False, fast_train=True)
    spec_d = b_dual_base.public_spec(units="physical", episode=0)
    idx_ua = spec_d.mv_names.index("u_a")
    idx_ub = spec_d.mv_names.index("u_b")
    idx_fa = spec_d.row_names.index("F_a")
    idx_fb = spec_d.row_names.index("F_b")

    wirings = (
        ("direct", "direct"),
        ("pid_sp", "pid_sp"),
        ("direct", "pid_sp"),
        ("pid_sp", "direct"),
    )
    wired_batches: list[ProcessBatch] = []
    final_states: list[SimState] = []
    cmds_seq = [torch.tensor([[0.65, 0.58]], dtype=b_dual_base.dtype) if k == 1 else None for k in range(10)]

    for w_a, w_b in wirings:
        chs = []
        for loop_lbl, mv_i, pv_i, mode in (("A", idx_ua, idx_fa, w_a), ("B", idx_ub, idx_fb, w_b)):
            if mode == "direct":
                chs.append(
                    ChannelWiringSpec(
                        mv_idx=mv_i,
                        physical_device_id=f"VALVE_{loop_lbl}",
                        write_tag=f"FV_{loop_lbl}.CMD",
                        write_unit="%",
                        role="direct_actuator",
                    )
                )
            else:
                chs.append(
                    ChannelWiringSpec(
                        mv_idx=mv_i,
                        physical_device_id=f"VALVE_{loop_lbl}",
                        write_tag=f"FIC_{loop_lbl}.SP",
                        write_unit="t/h",
                        role="outer_pi_sp",
                        inner_pv_idx=pv_i,
                        kp=1.2,
                        ti=15.0,
                        anti_windup=True,
                    )
                )
        bw = compile_wiring_recipe(b_dual_base, chs)
        wired_batches.append(bw)
        st = reset(bw, calm=True)
        for k, cmd in enumerate(cmds_seq):
            st, out = step(bw, st, cmd, k, calm=True, command_mode="absolute")
            assert bool(torch.isfinite(out.loss).all())
        final_states.append(st)

    # All 4 wirings produce distinct actuator / integrator behaviors
    for i in range(4):
        for j in range(i + 1, 4):
            diff = float((final_states[i].u - final_states[j].u).abs().max().item())
            assert diff > 1e-3, f"Wirings {wirings[i]} and {wirings[j]} unexpectedly produced identical u"

    # Concatenate all 4 heterogeneous wirings into ONE batch and verify bit-exact parity!
    b_cat4 = CompiledWiring.concat_batches(wired_batches)
    assert isinstance(b_cat4, ProcessBatch)
    st_cat = reset(b_cat4, calm=True)
    for k, cmd in enumerate(cmds_seq):
        cmd4 = cmd.expand(4, -1) if cmd is not None else None
        st_cat, _ = step(b_cat4, st_cat, cmd4, k, calm=True, command_mode="absolute")
    st_expected = concat_sim_states(final_states)
    _assert_sim_states_bit_exact(st_cat, st_expected)

    # C. 13-port 6-zone ring header with mixed direct + outer_pi_sp + unknown roles
    b_hdr = build_compositional_batch(2, "header", n_zones=6, topology="ring", seed=17, permute_slots=False)
    caps_hdr = inspect_plant_port_capabilities(b_hdr, episode=0)
    hdr_specs: list[ChannelWiringSpec] = []
    for c in caps_hdr:
        if c.port_name == "u_hdr":
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_idx=c.port_idx,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.CMD",
                    write_unit="%",
                    role="direct_actuator",
                )
            )
        elif c.port_name.startswith("u_in_"):
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_idx=c.port_idx,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.SP",
                    write_unit="m3/h",
                    role="outer_pi_sp",
                    inner_pv_idx=c.eligible_inner_pvs[0],
                    kp=0.6,
                    ti=25.0,
                )
            )
        elif c.port_name in ("u_out_1", "u_out_2", "u_out_3"):
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_idx=c.port_idx,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.CMD",
                    write_unit="%",
                    role="direct_actuator",
                )
            )
        else:
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_idx=c.port_idx,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.RAW",
                    write_unit="",
                    role="unknown",
                )
            )
    b_hdr_w = compile_wiring_recipe(b_hdr, hdr_specs)
    assert b_hdr_w.nmv == 13
    assert b_hdr_w.wiring_spec is not None
    assert sum(r == "outer_pi_sp" for r in b_hdr_w.wiring_spec.roles(0)) == 6
    assert sum(r == "unknown" for r in b_hdr_w.wiring_spec.roles(0)) == 3
    st_h = reset(b_hdr_w, calm=True)
    for k in range(6):
        st_h, out_h = step(b_hdr_w, st_h, torch.full((2, 13), 0.1 if k < 3 else 0.0), k, calm=True)
        assert bool(torch.isfinite(out_h.loss).all())
    assert int(st_h.wiring_state.clock_tick[0].item()) == 6

    # D. SuiteRecipe(wiring=...) compilation through compose.compile_batch
    recipe = SuiteRecipe(
        name="wired-prior-smoke",
        kind="prior",
        dims=(3, 2, 1, 0),
        n_units=2,
        seed=5,
        task=TaskSpec(permute_slots=False),
        wiring=(
            ChannelWiringSpec(mv_idx=0, physical_device_id="DEV_A", write_tag="A.CMD", write_unit="%", role="direct_actuator"),
            ChannelWiringSpec(
                mv_idx=1,
                physical_device_id="DEV_B",
                write_tag="B.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=1,
                kp=1.0,
                ti=20.0,
            ),
        ),
    )
    batches_r, manifest_r = compile_batch(recipe)
    assert len(batches_r) == 1
    assert batches_r[0].wiring_spec is not None
    assert "wiring" in manifest_r["requested"]
    st_r = reset(batches_r[0], calm=True)
    st_r, out_r = step(batches_r[0], st_r, torch.zeros(2, 2), 0, calm=True)
    assert bool(torch.isfinite(out_r.loss).all())


# ----------------------------------------------------------------------
# 4. Pump Dual Write Points (`%` vs `t/h`) + Bumpless Transfer + Histories
# ----------------------------------------------------------------------
def test_pump_dual_write_points_bumpless_switching_and_separate_histories() -> None:
    b_base = _build_audit_linear_batch(n=2, ncv=2, nmv=1, nd=0, nq=0, nseg=1, seed=42)
    wp_speed = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="PUMP_101",
        write_tag="PUMP_101.SPEED_PCT",
        write_unit="%",
        role="direct_actuator",
        delay_ticks=1,
        write_offset=0.0,
        write_scale=100.0,
        sp_lo=0.0,
        sp_hi=100.0,
    )
    wp_flow = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="PUMP_101",
        write_tag="PUMP_101.FLOW_SP",
        write_unit="t/h",
        role="outer_pi_sp",
        inner_pv_idx=0,
        kp=1.4,
        ti=20.0,
        delay_ticks=0,
        write_offset=0.0,
        write_scale=60.0,
        sp_lo=0.0,
        sp_hi=60.0,
    )

    b = compile_wiring_recipe(b_base, [wp_speed])
    st = reset(b, calm=True)

    # Drive pump in % mode (delay_ticks=1)
    for k, pct in enumerate((54.0, 58.0, 60.0, 60.0)):
        st, _ = step_wired(b, st, torch.full((2, 1), pct), k, command_mode="absolute", calm=True)

    # Queue one more % command that will still be in-flight when we switch write points!
    st, _ = step_wired(b, st, torch.full((2, 1), 95.0), 4, command_mode="absolute", calm=True)
    assert bool(st.wiring_state.in_flight.valid.any()), "Expected 95% command still in flight"

    u_before_switch = st.u.clone()
    drive_before_switch = st.wiring_state.drive_cmd.clone()

    # Bumpless switch from direct speed (%) -> outer PI flow SP (t/h) on SAME physical_device_id!
    b, st = switch_channel_write_point(b, st, 0, wp_flow)
    assert b.wiring_spec.physical_device_ids[0][0] == "PUMP_101"
    assert b.wiring_spec.write_tags[0][0] == "PUMP_101.FLOW_SP"
    assert b.wiring_spec.write_units[0][0] == "t/h"
    assert torch.allclose(st.wiring_state.drive_cmd, drive_before_switch, atol=1e-7)
    # Integrator initialized bumplessly from adopted drive (since initial_sp=None -> sp == pv -> err == 0)
    assert torch.allclose(st.wiring_state.integrator, drive_before_switch, atol=1e-7)

    # First tick after switch with NO new command:
    #   1. Old in-flight 95% command arrives at k=5 and MUST be invalidated (never applied as 95 t/h!).
    #   2. Physical drive u MUST have zero instantaneous jump!
    st, _ = step_wired(b, st, None, 5, command_mode="absolute", calm=True)
    assert int(st.wiring_state.rejected_stale_epoch_count[0, 0].item()) == 1
    assert torch.allclose(st.u, u_before_switch, atol=1e-6), f"Unexpected jump on bumpless switch: {st.u} vs {u_before_switch}"

    # Write flow setpoints in t/h
    for k, flw in ((6, 36.0), (7, 38.0), (8, 38.0)):
        st, _ = step_wired(b, st, torch.full((2, 1), flw), k, command_mode="absolute", calm=True)

    # Switch BACK from flow SP (t/h) -> direct speed (%) cleanly with zero jump!
    u_before_back = st.u.clone()
    wp_speed_nodelay = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="PUMP_101",
        write_tag="PUMP_101.SPEED_PCT",
        write_unit="%",
        role="direct_actuator",
        delay_ticks=0,
        write_offset=0.0,
        write_scale=100.0,
        sp_lo=0.0,
        sp_hi=100.0,
    )
    b, st = switch_channel_write_point(b, st, 0, wp_speed_nodelay)
    st, _ = step_wired(b, st, None, 9, command_mode="absolute", calm=True)
    assert torch.allclose(st.u, u_before_back, atol=1e-6)

    # Verify separate per-write-point history buffers with distinct units!
    h_pct = st.wiring_state.get_write_point_history(0, "PUMP_101.SPEED_PCT", unit=0)
    h_flw = st.wiring_state.get_write_point_history(0, "PUMP_101.FLOW_SP", unit=0)
    assert h_pct["physical_device_id"] == "PUMP_101"
    assert h_flw["physical_device_id"] == "PUMP_101"
    assert h_pct["write_unit"] == "%"
    assert h_flw["write_unit"] == "t/h"
    assert h_pct["ticks"].tolist() == [0, 1, 2, 3, 4, 9]
    assert h_flw["ticks"].tolist() == [5, 6, 7, 8]
    # Adopted % values stayed in % (never polluted by 36/38 t/h) and adopted t/h values stayed in t/h (never 95%)
    pct_adopted = h_pct["values"][h_pct["adopted"]].tolist()
    flw_adopted = h_flw["values"][h_flw["adopted"]].tolist()
    assert pct_adopted == pytest.approx([54.0, 58.0, 60.0, 60.0])
    assert flw_adopted == pytest.approx([36.0, 38.0, 38.0])


# ----------------------------------------------------------------------
# 5. Auth Epoch Revocation-Then-Regrant Invalidation of In-Flight Command
# ----------------------------------------------------------------------
def test_auth_epoch_revocation_then_regrant_invalidates_in_flight_command() -> None:
    b_base = _build_audit_linear_batch(n=2, ncv=2, nmv=1, nd=0, nq=0, nseg=1, seed=55)
    b = compile_wiring_recipe(
        b_base,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="VALVE_EPOCH",
                write_tag="FV201.CMD",
                write_unit="%",
                role="direct_actuator",
                delay_ticks=3,
            )
        ],
    )
    st = reset(b, calm=True)
    init_cmd = st.wiring_state.adopted_cmd.clone()
    assert int(st.wiring_state.auth_epoch[0, 0].item()) == 0

    # Tick 0: issue command 0.85 with unexpired valid_until_tick=10 while auth=True (epoch 0 -> deliver at tick 3)
    st, _ = step_wired(b, st, torch.full((2, 1), 0.85), 0, command_mode="absolute", valid_until_tick=10, calm=True)
    assert bool(st.wiring_state.in_flight.valid.any())

    # Tick 1: revoke remote auth (epoch 0 -> 1)
    st = set_remote_auth(st, 0, False)
    assert int(st.wiring_state.auth_epoch[0, 0].item()) == 1
    st, _ = step_wired(b, st, None, 1, command_mode="absolute", calm=True)

    # Tick 2: re-grant remote auth BEFORE tick 3 arrival (epoch 1 -> 2), and issue a NEW command 0.62 (epoch 2 -> tick 5)
    st = set_remote_auth(st, 0, True)
    assert int(st.wiring_state.auth_epoch[0, 0].item()) == 2
    st, _ = step_wired(b, st, torch.full((2, 1), 0.62), 2, command_mode="absolute", valid_until_tick=10, calm=True)

    # Tick 3: tick-0 command (0.85) arrives while remote_auth==True, same write_tag, unexpired valid_until(10) -> MUST REJECT!
    st, _ = step_wired(b, st, None, 3, command_mode="absolute", calm=True)
    assert bool(st.wiring_state.remote_auth.all())
    assert not bool(st.wiring_state.adopted_mask.any()), "Stale-epoch command MUST be rejected even after auth re-grant!"
    assert torch.equal(st.wiring_state.adopted_cmd, init_cmd)
    assert int(st.wiring_state.rejected_stale_epoch_count[0, 0].item()) == 1

    # Tick 4 -> Tick 5: the new tick-2 command (0.62, epoch 2) arrives and IS accepted!
    st, _ = step_wired(b, st, None, 4, command_mode="absolute", calm=True)
    st, _ = step_wired(b, st, None, 5, command_mode="absolute", calm=True)
    assert bool(st.wiring_state.adopted_mask[:, 0].all())
    assert torch.allclose(st.wiring_state.adopted_cmd[:, 0], torch.full((2,), 0.62))

    # Also check local_manual toggle increments auth_epoch and invalidates in-flight command
    st, _ = step_wired(b, st, torch.full((2, 1), 0.75), 6, command_mode="absolute", valid_until_tick=20, calm=True)
    st = set_local_manual(st, 0, True)   # epoch 2 -> 3
    st, _ = step_wired(b, st, None, 7, command_mode="absolute", calm=True)
    st = set_local_manual(st, 0, False)  # epoch 3 -> 4
    st, _ = step_wired(b, st, None, 8, command_mode="absolute", calm=True)
    st, _ = step_wired(b, st, None, 9, command_mode="absolute", calm=True)
    assert int(st.wiring_state.auth_epoch[0, 0].item()) == 4
    assert not bool(st.wiring_state.adopted_mask[:, 0].any())
    assert int(st.wiring_state.rejected_stale_epoch_count[0, 0].item()) == 2


# ----------------------------------------------------------------------
# 6. Independent vs Linked Atomic Command Groups (all 5 failure modes)
# ----------------------------------------------------------------------
def test_independent_vs_linked_atomic_command_groups() -> None:
    b_base = _build_audit_linear_batch(n=1, ncv=2, nmv=2, nd=0, nq=0, nseg=1, seed=66)

    # A. Independent channels: failure on ch 1 does NOT block ch 0
    b_indep = compile_wiring_recipe(
        b_base,
        [
            ChannelWiringSpec(mv_idx=0, physical_device_id="D0", write_tag="T0", write_unit="%", role="direct_actuator", linked_group_id=None),
            ChannelWiringSpec(mv_idx=1, physical_device_id="D1", write_tag="T1", write_unit="%", role="direct_actuator", linked_group_id=None),
        ],
    )
    st_i = set_remote_auth(reset(b_indep, calm=True), 1, False)
    st_i, _ = step_wired(b_indep, st_i, torch.tensor([[0.65, 0.70]]), 0, command_mode="absolute", calm=True)
    assert bool(st_i.wiring_state.adopted_mask[0, 0].item()) is True
    assert bool(st_i.wiring_state.adopted_mask[0, 1].item()) is False
    assert float(st_i.wiring_state.adopted_cmd[0, 0].item()) == pytest.approx(0.65)
    assert float(st_i.wiring_state.adopted_cmd[0, 1].item()) == pytest.approx(0.50)

    # B. Linked atomic group: ALL 5 failure modes on ch 1 atomically reject BOTH ch 0 and ch 1!
    def _make_linked(delay: int = 0) -> ProcessBatch:
        return compile_wiring_recipe(
            b_base,
            [
                ChannelWiringSpec(
                    mv_idx=0,
                    physical_device_id="D0",
                    write_tag="T0",
                    write_unit="%",
                    role="direct_actuator",
                    delay_ticks=delay,
                    linked_group_id="grp_atomic",
                ),
                ChannelWiringSpec(
                    mv_idx=1,
                    physical_device_id="D1",
                    write_tag="T1",
                    write_unit="%",
                    role="direct_actuator",
                    delay_ticks=delay,
                    linked_group_id="grp_atomic",
                ),
            ],
        )

    b_lnk0 = _make_linked(delay=0)

    # Mode 1: Revoked auth on ch 1
    st = set_remote_auth(reset(b_lnk0, calm=True), 1, False)
    st, _ = step_wired(b_lnk0, st, torch.tensor([[0.65, 0.70]]), 0, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([0.5, 0.5])

    # Mode 2: Local manual on ch 1
    st = set_local_manual(reset(b_lnk0, calm=True), 1, True)
    st, _ = step_wired(b_lnk0, st, torch.tensor([[0.65, 0.70]]), 0, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([0.5, 0.5])

    # Mode 3: NaN command on ch 1
    st = reset(b_lnk0, calm=True)
    st, out_nan = step_wired(b_lnk0, st, torch.tensor([[0.65, float("nan")]]), 0, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([0.5, 0.5])
    assert bool(torch.isfinite(out_nan.loss).all())

    # Mode 4: Expired valid_until on ch 1
    b_lnk2 = _make_linked(delay=2)
    st = reset(b_lnk2, calm=True)
    st, _ = step_wired(
        b_lnk2,
        st,
        torch.tensor([[0.65, 0.70]]),
        0,
        command_mode="absolute",
        valid_until_tick=torch.tensor([[10, 1]]),  # ch 0 valid at k=2, ch 1 expired at k=2!
        calm=True,
    )
    st, _ = step_wired(b_lnk2, st, None, 1, command_mode="absolute", calm=True)
    st, _ = step_wired(b_lnk2, st, None, 2, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([0.5, 0.5])

    # Mode 5: Stale auth_epoch on ch 1 (revoked & re-granted before arrival!)
    st = reset(b_lnk2, calm=True)
    st, _ = step_wired(b_lnk2, st, torch.tensor([[0.65, 0.70]]), 0, command_mode="absolute", valid_until_tick=10, calm=True)
    st = set_remote_auth(st, 1, False)
    st, _ = step_wired(b_lnk2, st, None, 1, command_mode="absolute", calm=True)
    st = set_remote_auth(st, 1, True)
    st, _ = step_wired(b_lnk2, st, None, 2, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([0.5, 0.5])
    assert st.wiring_state.rejected_stale_epoch_count[0].tolist() == [0, 1]

    # Happy path: BOTH members valid -> BOTH accept atomically!
    st = reset(b_lnk0, calm=True)
    st, _ = step_wired(b_lnk0, st, torch.tensor([[0.65, 0.70]]), 0, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [True, True]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([0.65, 0.70])


# ----------------------------------------------------------------------
# 7. Distinct `remote_loss_inner_auto` vs `field_local_manual`
# ----------------------------------------------------------------------
def test_remote_loss_inner_auto_vs_field_local_manual_distinct_physics() -> None:
    b_base = _build_audit_linear_batch(n=1, ncv=1, nmv=1, nd=0, nq=0, nseg=1, seed=77)
    b_auto = compile_wiring_recipe(
        b_base,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="FV_A",
                write_tag="FIC_A.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=1.5,
                ti=12.0,
                fallback_on_remote_loss="inner_auto",
                initial_sp=0.68,
            )
        ],
    )
    b_man = compile_wiring_recipe(
        b_base,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="FV_A",
                write_tag="FIC_A.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=1.5,
                ti=12.0,
                fallback_on_remote_loss="field_local_manual",
                initial_sp=0.68,
            )
        ],
    )

    st_a = reset(b_auto, calm=True)
    st_m = reset(b_man, calm=True)

    # Step 2 ticks normally while remote_auth=True (identical trajectories)
    for k in range(2):
        st_a, _ = step_wired(b_auto, st_a, None, k, command_mode="absolute", calm=True)
        st_m, _ = step_wired(b_man, st_m, None, k, command_mode="absolute", calm=True)
    assert torch.allclose(st_a.u, st_m.u, atol=1e-7)

    # Revoke remote_auth on BOTH (local_manual remains False on both!)
    st_a = set_remote_auth(st_a, 0, False)
    st_m = set_remote_auth(st_m, 0, False)
    u_at_loss = st_m.u.clone()

    # Send remote write attempts (0.30) during remote loss: MUST be rejected on both!
    for k in range(2, 14):
        st_a, _ = step_wired(b_auto, st_a, torch.tensor([[0.30]]), k, command_mode="absolute", calm=True)
        st_m, _ = step_wired(b_man, st_m, torch.tensor([[0.30]]), k, command_mode="absolute", calm=True)
        assert not bool(st_a.wiring_state.adopted_mask.any())
        assert not bool(st_m.wiring_state.adopted_mask.any())
        # Field local manual fallback freezes physical drive at exact last manual command!
        assert torch.allclose(st_m.u, u_at_loss, atol=1e-7), f"Manual fallback drifted at k={k}: {st_m.u} vs {u_at_loss}"

    # Meanwhile, inner_auto kept driving the actuator to regulate PV toward last effective_sp=0.68!
    assert float((st_a.u - u_at_loss).abs().max().item()) > 0.05
    assert float((st_a.yt - st_m.yt).abs().max().item()) > 0.05
    assert float((st_a.yt[0, 0] - 0.68).abs().item()) < float((st_m.yt[0, 0] - 0.68).abs().item())

    # Explicit set_local_manual=True on inner_auto channel also freezes drive & tracks bumplessly!
    st_lm = set_local_manual(st_a, 0, True)
    u_lm = st_lm.u.clone()
    for k in range(14, 18):
        st_lm, _ = step_wired(b_auto, st_lm, None, k, command_mode="absolute", calm=True)
        assert torch.allclose(st_lm.u, u_lm, atol=1e-7)


# ----------------------------------------------------------------------
# 8. All 4 Mandatory Bit-Exact Equivalence Checks
# ----------------------------------------------------------------------
def _build_heterogeneous_wired_batch_6() -> ProcessBatch:
    """Build a 6-unit heterogeneous wired batch with mixed roles, delays, periods, and linked groups."""
    b_raw = _build_audit_linear_batch(n=6, ncv=4, nmv=2, nd=1, nq=1, nseg=2, seed=808)
    per_unit_specs: list[Sequence[ChannelWiringSpec]] = [
        # Unit 0: direct + outer_pi_sp, delayed
        (
            ChannelWiringSpec(mv_idx=0, physical_device_id="U0_D0", write_tag="U0.V0", write_unit="%", role="direct_actuator", delay_ticks=2, period_ticks=1),
            ChannelWiringSpec(mv_idx=1, physical_device_id="U0_D1", write_tag="U0.F1", write_unit="t/h", role="outer_pi_sp", inner_pv_idx=1, kp=1.1, ti=18.0, delay_ticks=3, period_ticks=2),
        ),
        # Unit 1: linked pair, delay=2
        (
            ChannelWiringSpec(mv_idx=0, physical_device_id="U1_D0", write_tag="U1.V0", write_unit="%", role="direct_actuator", delay_ticks=2, linked_group_id="g1"),
            ChannelWiringSpec(mv_idx=1, physical_device_id="U1_D1", write_tag="U1.V1", write_unit="%", role="direct_actuator", delay_ticks=2, linked_group_id="g1"),
        ),
        # Unit 2: both outer_pi_sp, delay=1 / 0
        (
            ChannelWiringSpec(mv_idx=0, physical_device_id="U2_D0", write_tag="U2.F0", write_unit="t/h", role="outer_pi_sp", inner_pv_idx=0, kp=0.9, ti=15.0, delay_ticks=1),
            ChannelWiringSpec(mv_idx=1, physical_device_id="U2_D1", write_tag="U2.F1", write_unit="t/h", role="outer_pi_sp", inner_pv_idx=1, kp=1.3, ti=20.0, delay_ticks=0),
        ),
        # Unit 3: unknown + outer_pi_sp with field_local_manual fallback
        (
            ChannelWiringSpec(mv_idx=0, physical_device_id="U3_D0", write_tag="U3.RAW0", write_unit="", role="unknown", delay_ticks=1),
            ChannelWiringSpec(mv_idx=1, physical_device_id="U3_D1", write_tag="U3.F1", write_unit="t/h", role="outer_pi_sp", inner_pv_idx=1, kp=1.0, ti=14.0, delay_ticks=2, fallback_on_remote_loss="field_local_manual"),
        ),
        # Unit 4: outer_pi_sp + direct, period=2
        (
            ChannelWiringSpec(mv_idx=0, physical_device_id="U4_D0", write_tag="U4.F0", write_unit="t/h", role="outer_pi_sp", inner_pv_idx=0, kp=1.2, ti=16.0, delay_ticks=3, period_ticks=2),
            ChannelWiringSpec(mv_idx=1, physical_device_id="U4_D1", write_tag="U4.V1", write_unit="%", role="direct_actuator", delay_ticks=1, period_ticks=1),
        ),
        # Unit 5: direct + direct, zero delay
        (
            ChannelWiringSpec(mv_idx=0, physical_device_id="U5_D0", write_tag="U5.V0", write_unit="%", role="direct_actuator", delay_ticks=0),
            ChannelWiringSpec(mv_idx=1, physical_device_id="U5_D1", write_tag="U5.V1", write_unit="%", role="direct_actuator", delay_ticks=0),
        ),
    ]
    return compile_wiring_recipe(b_raw, per_unit_specs)


def test_equivalence_1_snapshot_restore_with_commands_in_flight() -> None:
    b = _build_heterogeneous_wired_batch_6()
    gen = torch.Generator(device="cpu").manual_seed(123)
    actions = [0.25 + 0.5 * torch.rand(6, 2, generator=gen, dtype=b.dtype) for _ in range(16)]

    st = reset(b, calm=False)
    for k in range(5):
        st, _ = step_wired(b, st, actions[k], k, command_mode="absolute", calm=False)
        if k == 2:
            st = set_remote_auth(st, 1, False, unit_idx=[3])

    # Confirm delayed commands are actively in flight right at snapshot time!
    assert bool(st.wiring_state.in_flight.valid.any()), "Snapshot must capture non-empty in-flight queue"

    st_clone = st.clone()
    sd = st.state_dict()
    st_restored = SimState.load_state_dict(sd)

    # Continue stepping all 3 copies from k=5..15 (including auth re-grant at k=7)
    for k in range(5, 16):
        if k == 7:
            st = set_remote_auth(st, 1, True, unit_idx=[3])
            st_clone = set_remote_auth(st_clone, 1, True, unit_idx=[3])
            st_restored = set_remote_auth(st_restored, 1, True, unit_idx=[3])
        st, out_ref = step_wired(b, st, actions[k], k, command_mode="absolute", calm=False)
        st_clone, out_cl = step_wired(b, st_clone, actions[k], k, command_mode="absolute", calm=False)
        st_restored, out_rs = step_wired(b, st_restored, actions[k], k, command_mode="absolute", calm=False)
        assert torch.equal(out_ref.loss, out_cl.loss)
        assert torch.equal(out_ref.loss, out_rs.loss)
        assert torch.equal(out_ref.cost, out_rs.cost)

    _assert_sim_states_bit_exact(st, st_clone)
    _assert_sim_states_bit_exact(st, st_restored)


def test_equivalence_2_per_unit_permutation() -> None:
    b = _build_heterogeneous_wired_batch_6()
    perm = [4, 1, 5, 0, 3, 2]
    b_perm = b.select_units(perm)

    gen = torch.Generator(device="cpu").manual_seed(456)
    actions = [0.25 + 0.5 * torch.rand(6, 2, generator=gen, dtype=b.dtype) for _ in range(14)]

    st_ref = reset(b, calm=False)
    st_perm = reset(b_perm, calm=False)

    for k in range(14):
        if k == 4:
            # Toggle auth on original unit 3 (which is at position 4 in `perm`)
            st_ref = set_remote_auth(st_ref, 1, False, unit_idx=[3])
            st_perm = set_remote_auth(st_perm, 1, False, unit_idx=[perm.index(3)])
        st_ref, out_ref = step_wired(b, st_ref, actions[k], k, command_mode="absolute", calm=False)
        st_perm, out_perm = step_wired(b_perm, st_perm, actions[k][perm], k, command_mode="absolute", calm=False)
        assert torch.equal(out_ref.loss[perm], out_perm.loss)
        assert torch.equal(out_ref.cost[perm], out_perm.cost)

    _assert_sim_states_bit_exact(st_ref.select_units(perm), st_perm)


def test_equivalence_3_unequal_rebucketing_and_concat() -> None:
    b = _build_heterogeneous_wired_batch_6()
    c1_idx = [0, 2]
    c2_idx = [1, 3, 4, 5]
    # Reorder index to map [0, 2, 1, 3, 4, 5] back to [0, 1, 2, 3, 4, 5]
    merged_order = c1_idx + c2_idx
    inv_order = torch.tensor([merged_order.index(i) for i in range(6)], dtype=torch.long)

    b_c1 = b.select_units(c1_idx)
    b_c2 = b.select_units(c2_idx)

    # Verify batch concatenation also reconstructs wiring_spec identically
    b_rebuilt = concat_wired_batches([b_c1, b_c2], order=inv_order)
    assert torch.equal(b_rebuilt.wiring_spec.role_id, b.wiring_spec.role_id)
    assert torch.equal(b_rebuilt.wiring_spec.delay_ticks, b.wiring_spec.delay_ticks)

    gen = torch.Generator(device="cpu").manual_seed(789)
    actions = [0.25 + 0.5 * torch.rand(6, 2, generator=gen, dtype=b.dtype) for _ in range(14)]

    st_full = reset(b, calm=False)
    st_c1 = reset(b_c1, calm=False)
    st_c2 = reset(b_c2, calm=False)

    for k in range(14):
        if k == 3:
            # Revoke auth on unit 2 (c1 local idx 1) and unit 3 (c2 local idx 1)
            st_full = set_remote_auth(st_full, 0, False, unit_idx=[2, 3])
            st_c1 = set_remote_auth(st_c1, 0, False, unit_idx=[1])
            st_c2 = set_remote_auth(st_c2, 0, False, unit_idx=[1])
        st_full, out_f = step_wired(b, st_full, actions[k], k, command_mode="absolute", calm=False)
        st_c1, out_1 = step_wired(b_c1, st_c1, actions[k][c1_idx], k, command_mode="absolute", calm=False)
        st_c2, out_2 = step_wired(b_c2, st_c2, actions[k][c2_idx], k, command_mode="absolute", calm=False)
        loss_cat = torch.cat([out_1.loss, out_2.loss], dim=0)[inv_order]
        assert torch.equal(out_f.loss, loss_cat)

    st_rebuilt = concat_sim_states([st_c1, st_c2], order=inv_order)
    _assert_sim_states_bit_exact(st_full, st_rebuilt)


def test_equivalence_4_readback_mask_only_never_changes_physics() -> None:
    b = _build_heterogeneous_wired_batch_6()
    gen = torch.Generator(device="cpu").manual_seed(999)
    actions = [0.25 + 0.5 * torch.rand(6, 2, generator=gen, dtype=b.dtype) for _ in range(14)]
    partial_mask = torch.tensor([True, False], dtype=torch.bool)

    st_vis = reset(b, calm=False)
    st_msk = reset(b, calm=False)

    saw_obs_diff = False
    for k in range(14):
        ob_vis = observe_wired(b, st_vis, k, mask_readback=False)
        ob_msk = observe_wired(b, st_msk, k, mask_readback=True)
        ob_part = observe(b, st_msk, k, readback_mask=partial_mask)

        assert bool(ob_vis["wiring_readback_valid"].any())
        assert not bool(ob_msk["wiring_readback_valid"].any())
        assert float(ob_msk["mv_ach_known"].abs().max().item()) == 0.0
        assert float(ob_part["mv_ach_known"][:, 0].abs().max().item()) == 0.0
        if not torch.equal(ob_vis["wiring_readback_value"], ob_msk["wiring_readback_value"]):
            saw_obs_diff = True

        st_vis, out_v = step_wired(b, st_vis, actions[k], k, command_mode="absolute", calm=False)
        st_msk, out_m = step_wired(b, st_msk, actions[k], k, command_mode="absolute", calm=False)
        assert torch.equal(out_v.cost, out_m.cost)
        assert torch.equal(out_v.loss, out_m.loss)

    assert saw_obs_diff, "Expected masked readback observation to differ from unmasked readback"
    _assert_sim_states_bit_exact(st_vis, st_msk)


# ----------------------------------------------------------------------
# 9. Resume & Pure Step Counterfactual Transparency
# ----------------------------------------------------------------------
def test_wired_resume_and_step_pure_transparency() -> None:
    b = _build_heterogeneous_wired_batch_6()
    st0 = reset(b, calm=True)
    st_snap = st0.clone()

    # Counterfactual step_pure must never mutate st0
    st_a, _ = step_pure(b, st0, torch.full((6, 2), 0.70), 0, command_mode="absolute", calm=True)
    st_b, _ = step_pure(b, st0, torch.full((6, 2), 0.30), 0, command_mode="absolute", calm=True)
    _assert_sim_states_bit_exact(st0, st_snap)
    assert not torch.equal(st_a.u, st_b.u)

    # Resume resets ONLY failed/tripped units (including their wiring_state!) while preserving healthy units
    st_fail = st_a.clone()
    st_fail.fail[0] = True
    st_res = resume(b, st_fail, calm=True)
    assert int(st_res.wiring_state.clock_tick[0].item()) == 0
    assert int(st_res.wiring_state.clock_tick[1].item()) == 1
    assert torch.equal(st_res.wiring_state.drive_cmd[1:], st_a.wiring_state.drive_cmd[1:])
