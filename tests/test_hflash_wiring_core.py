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
    SETTLE_ADOPTED,
    SETTLE_EXPIRED,
    SETTLE_NONE,
    SETTLE_REJECTED_AUTH,
    SETTLE_REJECTED_EPOCH,
    SETTLE_REJECTED_GROUP,
    SETTLE_REJECTED_NONFINITE,
    ZERO_DELTA_HOLD_LAST_SENT,
    ZERO_DELTA_NO_SEND,
    ZERO_DELTA_RESEND_EFFECTIVE,
    ChannelWiringSpec,
    CompiledWiring,
    InFlightQueue,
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
        elif f.name == "history":
            assert va.length == vb.length, f"history.length mismatch: {va.length} != {vb.length}"
            ln = int(va.length)
            assert torch.equal(va.ticks[:ln], vb.ticks[:ln]), "history.ticks not bit-exact"
            assert torch.equal(va.values[:ln], vb.values[:ln]), "history.values not bit-exact"
            assert torch.equal(va.point_ids[:ln], vb.point_ids[:ln]), "history.point_ids not bit-exact"
            assert torch.equal(va.valid[:ln], vb.valid[:ln]), "history.valid not bit-exact"
            assert torch.equal(va.adopted[:ln], vb.adopted[:ln]), "history.adopted not bit-exact"
        elif f.name == "request_ledger":
            assert va.length == vb.length, f"request_ledger.length mismatch: {va.length} != {vb.length}"
            ln = int(va.length)
            assert torch.equal(va.ticks[:ln], vb.ticks[:ln]), "request_ledger.ticks not bit-exact"
            assert torch.equal(va.write_window_open[:ln], vb.write_window_open[:ln]), "request_ledger.write_window_open not bit-exact"
            assert torch.equal(va.packet_sent[:ln], vb.packet_sent[:ln]), "request_ledger.packet_sent not bit-exact"
            assert torch.equal(va.sent_request_id[:ln], vb.sent_request_id[:ln]), "request_ledger.sent_request_id not bit-exact"
            assert torch.equal(va.sent_clipped[:ln], vb.sent_clipped[:ln]), "request_ledger.sent_clipped not bit-exact"
            assert torch.equal(va.settled_request_id[:ln], vb.settled_request_id[:ln]), "request_ledger.settled_request_id not bit-exact"
            assert torch.equal(va.settled_status[:ln], vb.settled_status[:ln]), "request_ledger.settled_status not bit-exact"
            assert torch.equal(va.settled_clipped[:ln], vb.settled_clipped[:ln]), "request_ledger.settled_clipped not bit-exact"
        elif f.name == "point_table":
            assert va == vb, f"point_table mismatch: {va} != {vb}"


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

    # C. 13-port 6-zone ring header with mixed direct + outer_pi_sp + unknown roles (physical-name bound across episodes!)
    b_hdr = build_compositional_batch(2, "header", n_zones=6, topology="ring", seed=17, permute_slots=False)
    spec_hdr0 = b_hdr.public_spec(episode=0, units="physical")
    caps_hdr = inspect_plant_port_capabilities(b_hdr, episode=0)
    hdr_specs: list[ChannelWiringSpec] = []
    for c in caps_hdr:
        if c.port_name == "u_hdr":
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_name=c.port_name,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.CMD",
                    write_unit="%",
                    role="direct_actuator",
                )
            )
        elif c.port_name.startswith("u_in_"):
            pv_name = spec_hdr0.row_names[c.eligible_inner_pvs[0]]
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_name=c.port_name,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.SP",
                    write_unit="m3/h",
                    role="outer_pi_sp",
                    inner_pv_name=pv_name,
                    kp=0.6,
                    ti=25.0,
                )
            )
        elif c.port_name in ("u_out_1", "u_out_2", "u_out_3"):
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_name=c.port_name,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.CMD",
                    write_unit="%",
                    role="direct_actuator",
                )
            )
        else:
            hdr_specs.append(
                ChannelWiringSpec(
                    mv_name=c.port_name,
                    physical_device_id=f"HDR_{c.port_name}",
                    write_tag=f"{c.port_name}.RAW",
                    write_unit="",
                    role="unknown",
                )
            )
    b_hdr_w = compile_wiring_recipe(b_hdr, hdr_specs)
    assert b_hdr_w.nmv == 13
    assert b_hdr_w.wiring_spec is not None
    for ep in range(2):
        assert sum(r == "outer_pi_sp" for r in b_hdr_w.wiring_spec.roles(ep)) == 6
        assert sum(r == "unknown" for r in b_hdr_w.wiring_spec.roles(ep)) == 3
        # Verify 13/13 exact physical-name alignment on BOTH episodes!
        sp_ep = b_hdr_w.public_spec(episode=ep, units="physical")
        for j, nm in enumerate(sp_ep.mv_names):
            assert b_hdr_w.wiring_spec.physical_device_ids[ep][j] == f"HDR_{nm}"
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


# ----------------------------------------------------------------------
# 10. Atomic linked_group_id: Compile-Time Delay Guard & Runtime request_id Isolation
# ----------------------------------------------------------------------
def test_atomic_linked_group_async_delay_guard_and_request_id_isolation() -> None:
    from hflash.plants.prior import build as build_prior

    # A. Exact #558 (20:24:31Z) reproducer: heterogeneous delay_ticks in atomic linked_group_id MUST fail at compile time!
    a = build_prior(8, seed=7201, dims=(2, 2), quiet=True, permute_slots=False).select_units([1])
    with pytest.raises(ValueError, match="Heterogeneous delay_ticks inside atomic linked_group_id"):
        compile_wiring_recipe(
            a,
            [
                ChannelWiringSpec(
                    j,
                    f"p{j}",
                    f"u{j}",
                    "%",
                    "direct_actuator",
                    delay_ticks=1 - j,
                    linked_group_id="both",
                    write_scale=100.0,
                )
                for j in (0, 1)
            ],
        )

    # Also rejected dynamically via switch_channel_write_point!
    b_unif = compile_wiring_recipe(
        a,
        [
            ChannelWiringSpec(
                j,
                f"p{j}",
                f"u{j}",
                "%",
                "direct_actuator",
                delay_ticks=1,
                linked_group_id="both",
                write_scale=100.0,
            )
            for j in (0, 1)
        ],
    )
    st0 = reset(b_unif, calm=True)
    with pytest.raises(ValueError, match="Heterogeneous delay_ticks inside atomic linked_group_id"):
        switch_channel_write_point(
            b_unif,
            st0,
            1,
            ChannelWiringSpec(
                1,
                "p1",
                "u1_fast",
                "%",
                "direct_actuator",
                delay_ticks=0,
                linked_group_id="both",
                write_scale=100.0,
            ),
        )

    # B. Runtime request_id isolation on uniform-delay atomic linked group
    st = reset(b_unif, calm=True)
    init_cmd = st.wiring_state.adopted_cmd.clone()
    assert st.wiring_state.adopted_request_id[0].tolist() == [-1, -1]
    assert st.wiring_state.next_request_id.tolist() == [1]

    # Same explicit request_id=101 on both members -> commits atomically at k=1!
    st, _ = step_wired(b_unif, st, torch.tensor([[40.0, 41.0]]), 0, command_mode="absolute", request_id=101, calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert int(st.wiring_state.next_request_id[0].item()) == 102
    st, _ = step_wired(b_unif, st, None, 1, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [True, True]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([40.0, 41.0])
    assert st.wiring_state.adopted_request_id[0].tolist() == [101, 101]

    # Mismatched per-channel request_id=[[201, 202]] on linked group -> REJECTED atomically at k=3!
    st, _ = step_wired(
        b_unif,
        st,
        torch.tensor([[60.0, 61.0]]),
        2,
        command_mode="absolute",
        request_id=torch.tensor([[201, 202]]),
        calm=True,
    )
    st, _ = step_wired(b_unif, st, None, 3, command_mode="absolute", calm=True)
    assert st.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert st.wiring_state.adopted_cmd[0].tolist() == pytest.approx([40.0, 41.0])
    assert st.wiring_state.adopted_request_id[0].tolist() == [101, 101]
    assert st.wiring_state.rejected_count[0].tolist() == [1, 1]

    # C. Defense-in-depth: even if CompiledWiring.delay_ticks is manually mutated to async [1, 0] bypassing
    # compile_wiring_recipe, runtime request_id prevents stitching (40, 41) & (60, 61) into phantom (40, 61)!
    w_async = b_unif.wiring_spec.clone()
    w_async.delay_ticks[0, 0] = 1
    w_async.delay_ticks[0, 1] = 0
    b_async_manual = a.with_wiring(w_async)
    st_m = reset(b_async_manual, calm=True)
    st_m, _ = step_wired(b_async_manual, st_m, torch.tensor([[40.0, 41.0]]), 0, command_mode="absolute", calm=True)
    assert st_m.wiring_state.adopted_mask[0].tolist() == [False, False]
    st_m, _ = step_wired(b_async_manual, st_m, torch.tensor([[60.0, 61.0]]), 1, command_mode="absolute", calm=True)
    # At k=1, ch0 has (40, req_id=1) and ch1 has (61, req_id=2) -> MUST REJECT (never adopt phantom (40, 61))!
    assert st_m.wiring_state.adopted_mask[0].tolist() == [False, False]
    assert torch.equal(st_m.wiring_state.adopted_cmd, init_cmd)
    assert st_m.wiring_state.adopted_request_id[0].tolist() == [-1, -1]

    # D. Verify adopted_request_id, next_request_id, and in_flight.request_id round-trip via clone/state_dict/select/concat
    b2 = _build_audit_linear_batch(n=2, ncv=2, nmv=2, nd=0, nq=0, nseg=1, seed=7201)
    b2_w = compile_wiring_recipe(
        b2,
        [
            ChannelWiringSpec(j, f"p{j}", f"u{j}", "%", "direct_actuator", delay_ticks=2, linked_group_id="both", write_scale=100.0)
            for j in (0, 1)
        ],
    )
    s2 = reset(b2_w, calm=True)
    s2, _ = step_wired(b2_w, s2, torch.tensor([[45.0, 46.0], [55.0, 56.0]]), 0, command_mode="absolute", request_id=torch.tensor([10, 20]), calm=True)
    s2_sd = SimState.load_state_dict(s2.state_dict())
    _assert_sim_states_bit_exact(s2, s2_sd)
    s2_cat = concat_sim_states([s2.select_units([1]), s2.select_units([0])], order=torch.tensor([1, 0]))
    _assert_sim_states_bit_exact(s2, s2_cat)
    s2_step, _ = step_wired(b2_w, s2_sd, None, 1, command_mode="absolute", calm=True)
    s2_step, _ = step_wired(b2_w, s2_step, None, 2, command_mode="absolute", calm=True)
    assert s2_step.wiring_state.adopted_request_id.tolist() == [[10, 10], [20, 20]]


# ----------------------------------------------------------------------
# 11. Per-Unit Physical-Port-Name Binding & Heterogeneous Layout Guard
# ----------------------------------------------------------------------
def test_per_unit_physical_port_name_binding_on_13port_header() -> None:
    from hflash.wiring_acceptance import (
        HEADER6_DEFAULT_KP,
        HEADER6_DEFAULT_TI,
        HEADER6_MV_NAMES,
        HEADER6_PV_NAMES,
    )

    header_plant = build_compositional_plant("header", 6, "ring")
    b_hdr = build_mech(
        2,
        plants=[header_plant],
        seed=7301,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    spec0 = b_hdr.public_spec(episode=0, units="physical")
    spec1 = b_hdr.public_spec(episode=1, units="physical")
    assert spec0.mv_names != spec1.mv_names, "Test requires heterogeneous per-episode slot layout"
    assert spec0.row_names != spec1.row_names
    caps0 = inspect_plant_port_capabilities(b_hdr, episode=0)

    # A. Strict Safety Guard: 1D index-only spec built from episode 0 MUST raise ValueError (never silently misbind!)
    index_only_specs = [
        ChannelWiringSpec(
            mv_idx=spec0.mv_names.index(mv_nm),
            physical_device_id=f"DEV_{mv_nm}",
            write_tag=f"{mv_nm}_{'sp' if idx >= 7 else 'cmd'}",
            write_unit=caps0[spec0.mv_names.index(mv_nm)].unit,
            role="outer_pi_sp" if idx >= 7 else "direct_actuator",
            inner_pv_idx=spec0.row_names.index(HEADER6_PV_NAMES[idx]) if idx >= 7 else None,
            kp=float(HEADER6_DEFAULT_KP[idx]) if idx >= 7 else 0.0,
            ti=float(HEADER6_DEFAULT_TI[idx]) if idx >= 7 else 1e9,
        )
        for idx, mv_nm in enumerate(HEADER6_MV_NAMES)
    ]
    with pytest.raises(ValueError, match="different physical MV slot layout from episode 0"):
        compile_wiring_recipe(b_hdr, index_only_specs)

    # Strict Safety Guard also fires when mv_name IS given, but inner_pv_idx is index-only without inner_pv_name!
    mixed_missing_pv_name = [
        ChannelWiringSpec(
            mv_name=mv_nm,
            physical_device_id=f"DEV_{mv_nm}",
            write_tag=f"{mv_nm}_{'sp' if idx >= 7 else 'cmd'}",
            write_unit=caps0[spec0.mv_names.index(mv_nm)].unit,
            role="outer_pi_sp" if idx >= 7 else "direct_actuator",
            inner_pv_idx=spec0.row_names.index(HEADER6_PV_NAMES[idx]) if idx >= 7 else None,
            kp=float(HEADER6_DEFAULT_KP[idx]) if idx >= 7 else 0.0,
            ti=float(HEADER6_DEFAULT_TI[idx]) if idx >= 7 else 1e9,
        )
        for idx, mv_nm in enumerate(HEADER6_MV_NAMES)
    ]
    with pytest.raises(ValueError, match="different physical CV/PV row layout from episode 0"):
        compile_wiring_recipe(b_hdr, mixed_missing_pv_name)

    # B. 1D physical-name binding (`mv_name` + `inner_pv_name`) binds 13/13 EXACT ports & PVs on BOTH episodes!
    named_specs = [
        ChannelWiringSpec(
            mv_name=mv_nm,
            physical_device_id=f"DEV_{mv_nm}",
            write_tag=f"{mv_nm}_{'sp' if idx >= 7 else 'cmd'}",
            write_unit=caps0[spec0.mv_names.index(mv_nm)].unit,
            role="outer_pi_sp" if idx >= 7 else "direct_actuator",
            inner_pv_name=HEADER6_PV_NAMES[idx] if idx >= 7 else None,
            kp=float(HEADER6_DEFAULT_KP[idx]) if idx >= 7 else 0.0,
            ti=float(HEADER6_DEFAULT_TI[idx]) if idx >= 7 else 1e9,
        )
        for idx, mv_nm in enumerate(HEADER6_MV_NAMES)
    ]
    b_named = compile_wiring_recipe(b_hdr, named_specs)
    expected_pv_by_mv = dict(zip(HEADER6_MV_NAMES, HEADER6_PV_NAMES))
    expected_pi_mvs = set(HEADER6_MV_NAMES[7:])

    for ep in range(2):
        sp_ep = b_named.public_spec(episode=ep, units="physical")
        caps_ep = inspect_plant_port_capabilities(b_named, episode=ep)
        matched_devs = 0
        for j, mv_nm in enumerate(sp_ep.mv_names):
            assert caps_ep[j].port_name == mv_nm
            assert b_named.wiring_spec.physical_device_ids[ep][j] == f"DEV_{mv_nm}"
            matched_devs += 1
            if mv_nm in expected_pi_mvs:
                assert b_named.wiring_spec.roles(ep)[j] == "outer_pi_sp"
                pv_j = int(b_named.wiring_spec.inner_pv_idx[ep, j].item())
                assert sp_ep.row_names[pv_j] == expected_pv_by_mv[mv_nm]
                assert sp_ep.row_names[pv_j] != "P_hdr"
            else:
                assert b_named.wiring_spec.roles(ep)[j] == "direct_actuator"
                assert int(b_named.wiring_spec.inner_pv_idx[ep, j].item()) == -1
        assert matched_devs == 13

    # C. 2D per-unit specs `ch[i]` ALSO match 13/13 on BOTH episodes AND step bit-identically to 1D physical-name binding!
    per_unit_specs = []
    for ep in range(2):
        sp_ep = b_hdr.public_spec(episode=ep, units="physical")
        caps_ep = inspect_plant_port_capabilities(b_hdr, episode=ep)
        ch_ep = []
        for idx, mv_nm in enumerate(HEADER6_MV_NAMES):
            mv_i = sp_ep.mv_names.index(mv_nm)
            pv_i = sp_ep.row_names.index(HEADER6_PV_NAMES[idx])
            is_pi = idx >= 7
            ch_ep.append(
                ChannelWiringSpec(
                    mv_idx=mv_i,
                    mv_name=mv_nm,
                    physical_device_id=f"DEV_{mv_nm}",
                    write_tag=f"{mv_nm}_{'sp' if is_pi else 'cmd'}",
                    write_unit=caps_ep[mv_i].unit,
                    role="outer_pi_sp" if is_pi else "direct_actuator",
                    inner_pv_idx=pv_i if is_pi else None,
                    inner_pv_name=HEADER6_PV_NAMES[idx] if is_pi else None,
                    kp=float(HEADER6_DEFAULT_KP[idx]) if is_pi else 0.0,
                    ti=float(HEADER6_DEFAULT_TI[idx]) if is_pi else 1e9,
                )
            )
        per_unit_specs.append(ch_ep)
    b_per_unit = compile_wiring_recipe(b_hdr, per_unit_specs)
    assert torch.equal(b_named.wiring_spec.role_id, b_per_unit.wiring_spec.role_id)
    assert torch.equal(b_named.wiring_spec.inner_pv_idx, b_per_unit.wiring_spec.inner_pv_idx)
    assert b_named.wiring_spec.physical_device_ids == b_per_unit.wiring_spec.physical_device_ids
    assert b_named.wiring_spec.write_tags == b_per_unit.wiring_spec.write_tags

    st_n, st_p = reset(b_named, calm=True), reset(b_per_unit, calm=True)
    for k in range(5):
        act = torch.full((2, 13), 0.15 if k < 3 else -0.05, dtype=b_hdr.dtype)
        st_n, out_n = step(b_named, st_n, act, k, calm=True)
        st_p, out_p = step(b_per_unit, st_p, act, k, calm=True)
        assert torch.equal(out_n.loss, out_p.loss)
    _assert_sim_states_bit_exact(st_n, st_p)

    # D. Physical-name binding also resolves internal slots accurately when permute_slots=True!
    b_hdr_perm = build_compositional_batch(2, "header", n_zones=6, topology="ring", seed=29, permute_slots=True)
    assert b_hdr_perm.mv_perm is not None and b_hdr_perm.row_perm is not None
    b_perm_w = compile_wiring_recipe(b_hdr_perm, named_specs)
    for ep in range(2):
        caps_ep = inspect_plant_port_capabilities(b_perm_w, episode=ep)
        u_rnames = b_perm_w.meta["unit_row_names"][ep]
        for j in range(13):
            nm = caps_ep[j].port_name
            assert b_perm_w.wiring_spec.physical_device_ids[ep][j] == f"DEV_{nm}"
            if nm in expected_pi_mvs:
                pv_int = int(b_perm_w.wiring_spec.inner_pv_idx[ep, j].item())
                assert u_rnames[pv_int] == expected_pv_by_mv[nm]


# ----------------------------------------------------------------------
# 12. Lossless freeze_pack / thaw_pack Serialization of CompiledWiring
# ----------------------------------------------------------------------
def test_freeze_thaw_pack_preserves_compiled_wiring_linear_and_header13(tmp_path: Path) -> None:
    import json
    import numpy as np
    from types import SimpleNamespace
    from hflash.bench.pack import freeze_pack, thaw_pack
    from hflash.plants.prior import build as build_prior
    from hflash.wiring_acceptance import (
        HEADER6_DEFAULT_KP,
        HEADER6_DEFAULT_TI,
        HEADER6_MV_NAMES,
        HEADER6_PV_NAMES,
    )

    def _assert_compiled_wiring_bit_exact(wa: CompiledWiring, wb: CompiledWiring) -> None:
        for f in dataclasses.fields(CompiledWiring):
            va, vb = getattr(wa, f.name), getattr(wb, f.name)
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb), f"CompiledWiring.{f.name} mismatch after freeze/thaw"
            else:
                assert va == vb, f"CompiledWiring.{f.name} metadata mismatch after freeze/thaw"

    # A. Exact #558 linear reproducer: initial_remote_auth=False vs True MUST yield distinct SHA-256 & restore wiring_spec!
    base_lin = build_prior(4, seed=7201, dims=(2, 2), quiet=True, permute_slots=False)

    def _wire_lin(auth: bool) -> ProcessBatch:
        return compile_wiring_recipe(
            base_lin,
            [
                ChannelWiringSpec(
                    mv_idx=0,
                    physical_device_id="LIN_VALVE_0",
                    write_tag="V0.PCT",
                    write_unit="%",
                    role="direct_actuator",
                    delay_ticks=1,
                    initial_remote_auth=auth,
                    write_scale=100.0,
                ),
                ChannelWiringSpec(
                    mv_idx=1,
                    physical_device_id="LIN_VALVE_1",
                    write_tag="FIC1.SP",
                    write_unit="t/h",
                    role="outer_pi_sp",
                    inner_pv_idx=1,
                    kp=0.9,
                    ti=18.0,
                    initial_remote_auth=auth,
                    initial_sp=0.62,
                ),
            ],
        )

    b_auth_false = _wire_lin(False)
    b_auth_true = _wire_lin(True)

    p_false = tmp_path / "lin_auth_false.npz"
    p_true = tmp_path / "lin_auth_true.npz"
    e_false = freeze_pack(b_auth_false, p_false, suite_name="wired-auth-false")
    e_true = freeze_pack(b_auth_true, p_true, suite_name="wired-auth-true")
    assert e_false["sha256"] != e_true["sha256"], "Different initial_remote_auth MUST produce distinct pack SHA-256!"

    # Verify wiring keys are present inside the .npz payload
    with np.load(p_false, allow_pickle=False) as zf:
        assert "w0/wiring_meta_json" in zf.files
        assert "w0/wiring__initial_remote_auth" in zf.files

    for orig, path_p, entry_p, exp_auth in (
        (b_auth_false, p_false, e_false, False),
        (b_auth_true, p_true, e_true, True),
    ):
        thawed_list, _ = thaw_pack(path_p, expected_sha256=entry_p["sha256"])
        bt = thawed_list[0]
        assert bt.wiring_spec is not None, "thaw_pack MUST restore CompiledWiring onto batch.wiring_spec"
        _assert_compiled_wiring_bit_exact(orig.wiring_spec, bt.wiring_spec)
        assert bool(bt.wiring_spec.initial_remote_auth.all().item()) is exp_auth

        # Multi-step rollout parity between original wired batch and thawed wired batch!
        st_orig = reset(orig, calm=True)
        st_thaw = reset(bt, calm=True)
        for k in range(6):
            cmd = torch.tensor([[62.0, 0.70]] * orig.n, dtype=orig.dtype)
            st_orig, out_o = step_wired(orig, st_orig, cmd, k, command_mode="absolute", calm=True)
            st_thaw, out_t = step_wired(bt, st_thaw, cmd, k, command_mode="absolute", calm=True)
            assert torch.equal(out_o.loss, out_t.loss)
            assert torch.equal(out_o.cost, out_t.cost)
            if not exp_auth:
                assert not bool(st_thaw.wiring_state.adopted_mask.any()), "auth=False thawed batch must reject writes"
        _assert_sim_states_bit_exact(st_orig, st_thaw)
        if exp_auth:
            assert bool(st_thaw.wiring_state.adopted_mask[:, 0].any())

    # B. 13-port mechanistic 6-zone ring header wired pack round-trip (default use_mech_builder=True!)
    header_plant = build_compositional_plant("header", 6, "ring")
    b_hdr_raw = build_mech(
        2,
        plants=[header_plant],
        seed=7301,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    caps_h0 = inspect_plant_port_capabilities(b_hdr_raw, episode=0)
    sp_h0 = b_hdr_raw.public_spec(episode=0, units="physical")
    hdr_named = [
        ChannelWiringSpec(
            mv_name=mv_nm,
            physical_device_id=f"HDR_{mv_nm}",
            write_tag=f"{mv_nm}_{'sp' if idx >= 7 else 'cmd'}",
            write_unit=caps_h0[sp_h0.mv_names.index(mv_nm)].unit,
            role="outer_pi_sp" if idx >= 7 else "direct_actuator",
            inner_pv_name=HEADER6_PV_NAMES[idx] if idx >= 7 else None,
            kp=float(HEADER6_DEFAULT_KP[idx]) if idx >= 7 else 0.0,
            ti=float(HEADER6_DEFAULT_TI[idx]) if idx >= 7 else 1e9,
            initial_remote_auth=(idx % 2 == 0),
        )
        for idx, mv_nm in enumerate(HEADER6_MV_NAMES)
    ]
    b_hdr_wired = compile_wiring_recipe(b_hdr_raw, hdr_named)
    p_hdr = tmp_path / "header13_wired.npz"
    e_hdr = freeze_pack(b_hdr_wired, p_hdr, suite_name="header13-wired")
    thawed_hdr, _ = thaw_pack(p_hdr, expected_sha256=e_hdr["sha256"])
    b_hdr_t = thawed_hdr[0]
    assert b_hdr_t.wiring_spec is not None
    _assert_compiled_wiring_bit_exact(b_hdr_wired.wiring_spec, b_hdr_t.wiring_spec)

    st_ho = reset(b_hdr_wired, calm=True)
    st_ht = reset(b_hdr_t, calm=True)
    for k in range(5):
        act = torch.full((2, 13), 0.12 if k < 3 else -0.06, dtype=b_hdr_raw.dtype)
        st_ho, out_ho = step(b_hdr_wired, st_ho, act, k, calm=True)
        st_ht, out_ht = step(b_hdr_t, st_ht, act, k, calm=True)
        assert torch.equal(out_ho.loss, out_ht.loss)
        assert torch.equal(out_ho.cost, out_ht.cost)
    _assert_sim_states_bit_exact(st_ho, st_ht)

    # C. Unsupported wiring_spec lacking to_pack_dict() MUST raise ValueError (never silently drop!)
    b_bad = base_lin.select_units([0])
    b_bad.wiring_spec = SimpleNamespace(role="unsupported")
    with pytest.raises(ValueError, match="Refusing to silently drop unsupported wiring_spec"):
        freeze_pack(b_bad, tmp_path / "bad_wiring.npz")

    # D. Unwired batch has ZERO wiring keys and ZERO has_wiring key in __head__ (zero hash drift!)
    p_unwired = tmp_path / "unwired.npz"
    freeze_pack(base_lin, p_unwired, suite_name="unwired")
    with np.load(p_unwired, allow_pickle=False) as zu:
        assert not any("wiring" in k for k in zu.files)
        hd = json.loads(bytes(zu["__head__"]).decode("utf-8"))
        assert "has_wiring" not in hd["w"][0]
    thawed_unw, _ = thaw_pack(p_unwired)
    assert thawed_unw[0].wiring_spec is None


# ----------------------------------------------------------------------
# 13. Static Per-Instance Point Table: Cross-Unit Same-Tag Pumps (Issue #558 20:48:41Z)
# ----------------------------------------------------------------------
def test_cross_unit_same_tag_pump_point_table_order_and_pack_roundtrip(tmp_path: Path) -> None:
    from hflash.bench.pack import freeze_pack, thaw_pack
    from hflash.wiring import PointTable

    b_base = _build_audit_linear_batch(n=2, ncv=2, nmv=1, nd=0, nq=0, nseg=1, seed=558)
    spec_pump0 = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="pump0",
        write_tag="flow.SP",
        write_unit="t/h",
        role="outer_pi_sp",
        inner_pv_idx=0,
        kp=1.0,
        ti=20.0,
        readback_source="sp_readback",
        write_offset=0.0,
        write_scale=60.0,
    )
    spec_pump1 = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="pump1",
        write_tag="flow.SP",
        write_unit="kg/h",
        role="outer_pi_sp",
        inner_pv_idx=0,
        kp=1.0,
        ti=20.0,
        readback_source="sp_readback",
        write_offset=0.0,
        write_scale=60000.0,
    )

    b_01 = compile_wiring_recipe(b_base, [[spec_pump0], [spec_pump1]])
    b_10_sel = b_01.select_units([1, 0])
    b_10_fresh = compile_wiring_recipe(b_base.select_units([1, 0]), [[spec_pump1], [spec_pump0]])

    def _run_and_verify(batch_w: ProcessBatch, expected_order: tuple[tuple[str, str, float, float], ...]) -> None:
        assert batch_w.wiring_spec is not None
        assert isinstance(batch_w.wiring_spec.point_table, PointTable)
        st = reset(batch_w, calm=True)
        # Step 4 ticks with distinct per-unit absolute setpoints (25.489871 t/h vs 25489.871 kg/h!)
        cmds = torch.tensor([[e[3]] for e in expected_order], dtype=batch_w.dtype)
        for k in range(4):
            st, _ = step_wired(batch_w, st, cmds if k >= 1 else None, k, command_mode="absolute", calm=True)

        for u, (exp_dev, exp_unit, exp_scale, exp_val) in enumerate(expected_order):
            h = st.wiring_state.get_write_point_history(0, "flow.SP", unit=u)
            assert h["physical_device_id"] == exp_dev, f"unit={u} device mismatch: {h['physical_device_id']} != {exp_dev}"
            assert h["write_unit"] == exp_unit, f"unit={u} unit mismatch: {h['write_unit']} != {exp_unit}"
            assert h["write_scale"] == pytest.approx(exp_scale)
            assert h["readback_source"] == "sp_readback"
            assert h["role"] == "outer_pi_sp"
            assert h["ticks"].tolist() == [0, 1, 2, 3]
            # Recorded history value at final tick MUST equal adopted_cmd on that unit (zero 1000x cross-unit collision!)
            assert float(h["values"][-1].item()) == pytest.approx(float(st.wiring_state.adopted_cmd[u, 0].item()), rel=1e-6)
            assert float(h["values"][-1].item()) == pytest.approx(exp_val, rel=1e-5)
            # Also verify active-point lookup (write_tag=None) agrees identically
            h_act = st.wiring_state.get_write_point_history(0, unit=u)
            assert h_act["physical_device_id"] == exp_dev
            assert h_act["write_unit"] == exp_unit
            assert torch.equal(h_act["values"], h["values"])

    ord_01 = (
        ("pump0", "t/h", 60.0, 25.489871),
        ("pump1", "kg/h", 60000.0, 25489.871),
    )
    ord_10 = (ord_01[1], ord_01[0])

    # Direct in-memory checks under BOTH (0, 1) and (1, 0) orderings
    _run_and_verify(b_01, ord_01)
    _run_and_verify(b_10_sel, ord_10)
    _run_and_verify(b_10_fresh, ord_10)

    # Lossless freeze_pack -> thaw_pack round-trip under BOTH (0, 1) and (1, 0) orderings!
    for lbl, b_in, exp_ord in (("ord_01", b_01, ord_01), ("ord_10", b_10_sel, ord_10)):
        pack_p = tmp_path / f"same_tag_{lbl}.npz"
        entry = freeze_pack(b_in, pack_p, suite_name=f"same-tag-{lbl}")
        thawed, _ = thaw_pack(pack_p, expected_sha256=entry["sha256"])
        bt = thawed[0]
        assert bt.wiring_spec is not None
        assert bt.wiring_spec.point_table == b_in.wiring_spec.point_table
        _run_and_verify(bt, exp_ord)


# ----------------------------------------------------------------------
# 14. Continuous Cross-Tick Readback Invariant on 6-Zone Header (#558 20:48:41Z)
# ----------------------------------------------------------------------
def test_header6_cross_tick_readback_continuity_physical_v3() -> None:
    from hflash.wiring import compute_wired_readback_same_dim
    from hflash.wiring_acceptance import (
        HEADER6_DEFAULT_KP,
        HEADER6_DEFAULT_TI,
        HEADER6_MV_NAMES,
        HEADER6_PV_NAMES,
    )

    header_plant = build_compositional_plant("header", 6, "ring")
    seeds = (7411, 7531, 7663, 7777)
    n_units = 16
    n_ticks = 6

    direct_mismatches = 0
    direct_total = 0
    sp_mismatches = 0
    sp_total = 0
    same_dim_direct_ok = 0
    same_dim_sp_false = 0

    for sd in seeds:
        b_raw = build_mech(
            n_units,
            plants=[header_plant],
            seed=sd,
            dims="compact",
            nseg=1,
            canonical_order=False,
            permute_slots=False,
            quiet=True,
            add_delay=False,
            pace_range=(1.0, 1.0),
            fast_train=True,
        )
        caps0 = inspect_plant_port_capabilities(b_raw, episode=0)
        sp0 = b_raw.public_spec(episode=0, units="physical")
        specs = []
        for idx, mv_nm in enumerate(HEADER6_MV_NAMES):
            is_outflow_sp = idx >= 7  # 6 outflow channels wired as outer_pi_sp + sp_readback; 7 inlet/header direct
            specs.append(
                ChannelWiringSpec(
                    mv_name=mv_nm,
                    physical_device_id=f"HDR_{mv_nm}",
                    write_tag=f"{mv_nm}_{'sp' if is_outflow_sp else 'cmd'}",
                    write_unit=caps0[sp0.mv_names.index(mv_nm)].unit,
                    role="outer_pi_sp" if is_outflow_sp else "direct_actuator",
                    inner_pv_name=HEADER6_PV_NAMES[idx] if is_outflow_sp else None,
                    kp=float(HEADER6_DEFAULT_KP[idx]) if is_outflow_sp else 0.0,
                    ti=float(HEADER6_DEFAULT_TI[idx]) if is_outflow_sp else 1e9,
                    readback_source="sp_readback" if is_outflow_sp else "actuator_pos",
                    initial_sp=None,  # initial SP == PV bumplessly
                )
            )
        b_w = compile_wiring_recipe(b_raw, specs)
        is_sp_mask = b_w.wiring_spec.role_id == ROLE_OUTER_PI_SP
        is_dir_mask = b_w.wiring_spec.role_id == ROLE_DIRECT_ACTUATOR
        assert int(is_dir_mask.sum().item()) == n_units * 7
        assert int(is_sp_mask.sum().item()) == n_units * 6

        # Verify compute_wired_readback_same_dim helper
        same_dim = compute_wired_readback_same_dim(b_w)
        assert bool(same_dim[is_dir_mask].all().item())
        assert not bool(same_dim[is_sp_mask].any().item())
        same_dim_direct_ok += int(same_dim[is_dir_mask].sum().item())
        same_dim_sp_false += int((~same_dim[is_sp_mask]).sum().item())

        st = reset(b_w, calm=True)
        obs_prev = observe(b_w, st, 0, units="physical", obs_version="v3")
        assert float(obs_prev["mv_ach_known"].min().item()) == 1.0
        # At k=0 with initial_sp=None, physical SP readback on outflow channels equals physical F_out_j PV!
        for ep in range(n_units):
            sp_ep = b_w.public_spec(episode=ep, units="physical")
            for j in range(13):
                if bool(is_sp_mask[ep, j].item()):
                    pv_j = int(b_w.wiring_spec.inner_pv_idx[ep, j].item())
                    assert float(obs_prev["mv_achieved"][ep, j].item()) == pytest.approx(
                        float(obs_prev["cv_value"][ep, pv_j].item()), abs=1e-5
                    )

        zero_delta = torch.zeros((n_units, 13), dtype=b_w.dtype)
        for k in range(n_ticks):
            st, _ = step(b_w, st, zero_delta, k, calm=True, command_mode="delta")
            obs_cur = observe(b_w, st, k + 1, units="physical", obs_version="v3")
            assert float(obs_cur["mv_ach_known"].min().item()) == 1.0
            assert float(obs_cur["mv_prev_ach_known"].min().item()) == 1.0
            # Bit-exact cross-tick continuity: obs_prev["mv_achieved"] == obs_cur["mv_prev_achieved"]
            mismatch = obs_prev["mv_achieved"] != obs_cur["mv_prev_achieved"]
            if k == 0:
                direct_total += int(is_dir_mask.sum().item())
                sp_total += int(is_sp_mask.sum().item())
            direct_mismatches += int((mismatch & is_dir_mask).sum().item())
            sp_mismatches += int((mismatch & is_sp_mask).sum().item())
            obs_prev = obs_cur

    assert direct_total == 448 and sp_total == 384
    assert same_dim_direct_ok == 448 and same_dim_sp_false == 384
    assert direct_mismatches == 0, f"Expected 0/448 direct readback mismatches, got {direct_mismatches}"
    assert sp_mismatches == 0, f"Expected 0/384 SP readback mismatches, got {sp_mismatches}"


# ----------------------------------------------------------------------
# 15. Constant Memory Under Prefixing & Zero .nonzero() Guard (#558 20:48:41Z)
# ----------------------------------------------------------------------
def test_dense_history_constant_memory_under_prefixing_and_zero_nonzero_ast() -> None:
    from hflash.wiring_acceptance import (
        HEADER6_DEFAULT_KP,
        HEADER6_DEFAULT_TI,
        HEADER6_MV_NAMES,
        HEADER6_PV_NAMES,
    )

    # A. AST guard: ZERO `.nonzero()` calls inside step_wired / WritePointHistory (and entire hflash/wiring.py!)
    wiring_src = (Path(__file__).resolve().parents[1] / "hflash" / "wiring.py").read_text(encoding="utf-8")
    tree = ast.parse(wiring_src)
    nonzero_hits: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope_name = node.name
            if scope_name in ("step_wired", "WritePointHistory", "DenseWiringHistory"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "nonzero":
                        nonzero_hits.append((scope_name, int(sub.lineno)))
    assert not nonzero_hits, f"Forbidden .nonzero() calls found in hot wiring path: {nonzero_hits}"

    all_nonzero = [
        int(n.lineno)
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and n.attr == "nonzero"
    ]
    assert not all_nonzero, f"Unexpected .nonzero() calls in hflash/wiring.py at lines {all_nonzero}"

    # B. 16 units x 13 channels x 48 ticks: shared local tag names vs per-unit prefixed tag names
    n_units = 16
    n_ticks = 48
    header_plant = build_compositional_plant("header", 6, "ring")
    b_raw = build_mech(
        n_units,
        plants=[header_plant],
        seed=7411,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=True,
    )

    def _compile_header(prefixed: bool) -> ProcessBatch:
        per_unit_specs = []
        for u in range(n_units):
            sp_u = b_raw.public_spec(episode=u, units="physical")
            caps_u = inspect_plant_port_capabilities(b_raw, episode=u)
            ch_u = []
            for idx, mv_nm in enumerate(HEADER6_MV_NAMES):
                is_sp = idx >= 7
                mv_i = sp_u.mv_names.index(mv_nm)
                tag_base = f"{mv_nm}.{'SP' if is_sp else 'CMD'}"
                tag = f"u{u:02d}_{tag_base}" if prefixed else tag_base
                ch_u.append(
                    ChannelWiringSpec(
                        mv_idx=mv_i,
                        mv_name=mv_nm,
                        physical_device_id=f"u{u:02d}_{mv_nm}",
                        write_tag=tag,
                        write_unit=caps_u[mv_i].unit,
                        role="outer_pi_sp" if is_sp else "direct_actuator",
                        inner_pv_name=HEADER6_PV_NAMES[idx] if is_sp else None,
                        kp=float(HEADER6_DEFAULT_KP[idx]) if is_sp else 0.0,
                        ti=float(HEADER6_DEFAULT_TI[idx]) if is_sp else 1e9,
                        readback_source="sp_readback" if is_sp else "actuator_pos",
                    )
                )
            per_unit_specs.append(ch_u)
        return compile_wiring_recipe(b_raw, per_unit_specs)

    b_shared = _compile_header(prefixed=False)
    b_prefixed = _compile_header(prefixed=True)

    st_s = reset(b_shared, calm=True)
    st_p = reset(b_prefixed, calm=True)
    gen = torch.Generator(device="cpu").manual_seed(55848)
    losses_s: list[torch.Tensor] = []
    losses_p: list[torch.Tensor] = []
    for k in range(n_ticks):
        act = 0.05 * torch.randn((n_units, 13), generator=gen, dtype=b_raw.dtype)
        st_s, out_s = step(b_shared, st_s, act, k, calm=True, command_mode="delta")
        st_p, out_p = step(b_prefixed, st_p, act, k, calm=True, command_mode="delta")
        losses_s.append(out_s.loss)
        losses_p.append(out_p.loss)

    # Identical physical trajectory digest
    assert torch.equal(torch.stack(losses_s), torch.stack(losses_p))
    assert torch.equal(st_s.yt, st_p.yt)
    assert torch.equal(st_s.u, st_p.u)
    assert torch.equal(st_s.xv, st_p.xv)
    assert st_s.wiring_state.history.length == n_ticks
    assert st_p.wiring_state.history.length == n_ticks

    # CONSTANT tensor memory: 100% IDENTICAL history tensor bytes under unit prefixing!
    bytes_shared = st_s.wiring_state.history_tensor_bytes()
    bytes_prefixed = st_p.wiring_state.history_tensor_bytes()
    assert bytes_shared == bytes_prefixed, (
        f"History tensor memory inflated under per-unit prefixing: shared={bytes_shared} vs prefixed={bytes_prefixed}"
    )
    assert bytes_shared < 256 * 1024, f"Dense history block unexpectedly large: {bytes_shared} bytes"

    # Verify per-unit history lookup resolves unit-specific prefixed tags cleanly!
    sp_u7 = b_prefixed.public_spec(episode=7, units="physical")
    mv_u7_out1 = sp_u7.mv_names.index("u_out_1")
    h_u7 = st_p.wiring_state.get_write_point_history(mv_u7_out1, "u07_u_out_1.SP", unit=7)
    assert h_u7["physical_device_id"] == "u07_u_out_1"
    assert len(h_u7["ticks"]) == n_ticks


# ----------------------------------------------------------------------
# 16. zero_delta_policy, last_sent_target & Request-ID Settlement (#558 21:48:45Z)
# ----------------------------------------------------------------------
def test_zero_delta_policy_delay3_oscillation_fix_and_request_id_settlement() -> None:
    b_raw = _build_audit_linear_batch(n=2, ncv=2, nmv=1, nd=0, nq=0, nseg=1, seed=7601)

    def _run_pulse(policy: str) -> tuple[list[torch.Tensor], SimState, torch.Tensor, torch.Tensor]:
        spec = ChannelWiringSpec(
            mv_idx=0,
            physical_device_id="pump_main",
            write_tag="flow.SP",
            write_unit="t/h",
            role="outer_pi_sp",
            inner_pv_idx=0,
            kp=0.35,
            ti=25.0,
            delay_ticks=3,
            readback_source="sp_readback",
            write_scale=60.0,
            zero_delta_policy=policy,  # type: ignore[arg-type]
        )
        bw = compile_wiring_recipe(b_raw, [spec])
        st = reset(bw, calm=True)
        sp0 = st.wiring_state.adopted_cmd.clone()
        expected_moved = sp0 + 0.25 * b_raw.c["slew"] * 60.0
        trace: list[torch.Tensor] = []
        for k in range(16):
            act = torch.full((2, 1), 0.25 if k == 0 else 0.0, dtype=b_raw.dtype)
            st, _ = step(bw, st, act, k, calm=True, command_mode="delta")
            ws = st.wiring_state
            trace.append(ws.adopted_cmd.clone())
            if policy == "no_send":
                if k == 0:
                    assert bool(ws.last_packet_sent.all())
                    assert torch.equal(ws.last_sent_request_id, torch.ones((2, 1), dtype=torch.long))
                    assert not bool(ws.last_sent_clipped.any())
                    assert torch.equal(ws.last_settled_request_id, torch.full((2, 1), -1, dtype=torch.long))
                    assert torch.equal(ws.last_settled_status, torch.full((2, 1), SETTLE_NONE, dtype=torch.long))
                    assert torch.equal(InFlightQueue.in_flight_count(st), torch.ones((2, 1), dtype=torch.long))
                    assert bool(ws.has_in_flight_mask.all())
                elif k in (1, 2):
                    assert not bool(ws.last_packet_sent.any())
                    assert torch.equal(ws.last_sent_request_id, torch.full((2, 1), -1, dtype=torch.long))
                    assert torch.equal(InFlightQueue.in_flight_count(st), torch.ones((2, 1), dtype=torch.long))
                elif k == 3:
                    assert not bool(ws.last_packet_sent.any())
                    assert torch.equal(ws.last_settled_request_id, torch.ones((2, 1), dtype=torch.long))
                    assert torch.equal(ws.last_settled_status, torch.full((2, 1), SETTLE_ADOPTED, dtype=torch.long))
                    assert not bool(ws.last_settled_clipped.any())
                    assert torch.equal(InFlightQueue.in_flight_count(st), torch.zeros((2, 1), dtype=torch.long))
                    assert not bool(ws.has_in_flight_mask.any())
                else:
                    assert not bool(ws.last_packet_sent.any())
                    assert torch.equal(ws.last_settled_status, torch.full((2, 1), SETTLE_NONE, dtype=torch.long))
        return trace, st, sp0, expected_moved

    # A. Default "no_send": settles at k=3 and stays rock-steady for k=3..15!
    trace_ns, st_ns, sp0, moved = _run_pulse("no_send")
    assert torch.allclose(trace_ns[0], sp0, atol=1e-6)
    assert torch.allclose(trace_ns[2], sp0, atol=1e-6)
    for k in range(3, 16):
        assert torch.allclose(trace_ns[k], moved, atol=1e-5), f"no_send drifted at k={k}"
    summ_ns = st_ns.wiring_state.request_ledger.summary()
    assert torch.equal(summ_ns["packets_sent"], torch.ones((2, 1), dtype=torch.long))
    assert torch.equal(summ_ns["settled_adopted"], torch.ones((2, 1), dtype=torch.long))
    assert torch.equal(summ_ns["sent_clipped"], torch.zeros((2, 1), dtype=torch.long))
    assert torch.equal(summ_ns["settled_clipped"], torch.zeros((2, 1), dtype=torch.long))
    assert torch.equal(InFlightQueue.in_flight_count(st_ns), torch.zeros((2, 1), dtype=torch.long))

    # B. "hold_last_sent": holds transmitted target cleanly without reverting to sp0!
    trace_hl, st_hl, _, _ = _run_pulse("hold_last_sent")
    for k in range(3, 16):
        assert torch.allclose(trace_hl[k], moved, atol=1e-5), f"hold_last_sent drifted at k={k}"
    summ_hl = st_hl.wiring_state.request_ledger.summary()
    assert torch.equal(summ_hl["packets_sent"], torch.full((2, 1), 16, dtype=torch.long))
    assert torch.equal(summ_hl["settled_adopted"], torch.full((2, 1), 13, dtype=torch.long))
    assert torch.equal(InFlightQueue.in_flight_count(st_hl), torch.full((2, 1), 3, dtype=torch.long))

    # C. "resend_effective": explicit opt-in reproduces the periodic revert/oscillation!
    trace_re, _, _, _ = _run_pulse("resend_effective")
    assert torch.allclose(trace_re[3], moved, atol=1e-5)
    assert torch.allclose(trace_re[4], sp0, atol=1e-5), "resend_effective should revert at k=4"
    assert torch.allclose(trace_re[7], moved, atol=1e-5), "resend_effective should oscillate back at k=7"

    # D. Strict request-ID clipping attribution across delay (NEVER false-clipped on send/waiting ticks)
    slew0 = float(b_raw.c["slew"][0, 0].item())
    sp0_val = float(sp0[0, 0].item())
    tight_hi = sp0_val + 0.05 * slew0 * 60.0
    bw_clip = compile_wiring_recipe(
        b_raw.select_units([0]),
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="pump_clip",
                write_tag="flow.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=0.35,
                ti=25.0,
                delay_ticks=3,
                readback_source="sp_readback",
                write_scale=60.0,
                sp_hi=tight_hi,
                zero_delta_policy="no_send",
            )
        ],
    )
    st_c = reset(bw_clip, calm=True)
    for k in range(5):
        act = torch.tensor([[0.50 if k == 0 else 0.0]], dtype=b_raw.dtype)
        st_c, _ = step(bw_clip, st_c, act, k, calm=True, command_mode="delta")
        ws = st_c.wiring_state
        if k == 0:
            assert bool(ws.last_sent_clipped.item())
            assert not bool(ws.last_settled_clipped.item())
            assert float(ws.last_sent_target_raw.item()) > tight_hi + 1e-4
            assert abs(float(ws.last_sent_target_clipped.item()) - tight_hi) < 1e-5
        elif k in (1, 2):
            assert not bool(ws.last_sent_clipped.item())
            assert not bool(ws.last_settled_clipped.item())
        elif k == 3:
            assert int(ws.last_settled_request_id.item()) == 1
            assert int(ws.last_settled_status.item()) == SETTLE_ADOPTED
            assert bool(ws.last_settled_clipped.item())
            assert abs(float(ws.adopted_cmd.item()) - tight_hi) < 1e-5
    summ_c = st_c.wiring_state.request_ledger.summary()
    assert int(summ_c["sent_clipped"].item()) == 1
    assert int(summ_c["settled_clipped"].item()) == 1

    # E. Settlement status codes for rejection modes (AUTH, EPOCH, EXPIRED, NONFINITE, GROUP)
    b2 = _build_audit_linear_batch(n=1, ncv=2, nmv=2, nd=0, nq=0, nseg=1, seed=7609)
    bw_auth = compile_wiring_recipe(
        b2,
        [
            ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=f"dev_{j}",
                write_tag=f"u{j}.CMD",
                write_unit="%",
                role="direct_actuator",
                initial_remote_auth=False,
                write_scale=100.0,
            )
            for j in range(2)
        ],
    )
    st_a = reset(bw_auth, calm=True)
    st_a, _ = step_wired(bw_auth, st_a, torch.tensor([[40.0, 50.0]]), 0, command_mode="absolute", calm=True)
    assert torch.equal(st_a.wiring_state.last_settled_status, torch.full((1, 2), SETTLE_REJECTED_AUTH, dtype=torch.long))

    bw_ep = compile_wiring_recipe(
        b2,
        [
            ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=f"dev_{j}",
                write_tag=f"u{j}.CMD",
                write_unit="%",
                role="direct_actuator",
                delay_ticks=2,
                write_scale=100.0,
            )
            for j in range(2)
        ],
    )
    st_e = reset(bw_ep, calm=True)
    st_e, _ = step_wired(bw_ep, st_e, torch.tensor([[40.0, 50.0]]), 0, command_mode="absolute", valid_until_tick=10, calm=True)
    st_e = set_remote_auth(st_e, 0, False)
    st_e = set_remote_auth(st_e, 0, True)
    st_e, _ = step_wired(bw_ep, st_e, None, 1, calm=True)
    st_e, _ = step_wired(bw_ep, st_e, None, 2, calm=True)
    assert int(st_e.wiring_state.last_settled_status[0, 0].item()) == SETTLE_REJECTED_EPOCH
    assert int(st_e.wiring_state.last_settled_status[0, 1].item()) == SETTLE_ADOPTED

    st_x = reset(bw_ep, calm=True)
    st_x, _ = step_wired(bw_ep, st_x, torch.tensor([[40.0, float("nan")]]), 0, command_mode="absolute", valid_until_tick=1, calm=True)
    st_x, _ = step_wired(bw_ep, st_x, None, 1, calm=True)
    st_x, _ = step_wired(bw_ep, st_x, None, 2, calm=True)
    assert int(st_x.wiring_state.last_settled_status[0, 0].item()) == SETTLE_EXPIRED
    assert int(st_x.wiring_state.last_settled_status[0, 1].item()) == SETTLE_REJECTED_NONFINITE

    bw_grp = compile_wiring_recipe(
        b2,
        [
            ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=f"dev_{j}",
                write_tag=f"u{j}.CMD",
                write_unit="%",
                role="direct_actuator",
                linked_group_id="pair",
                write_scale=100.0,
            )
            for j in range(2)
        ],
    )
    st_g = reset(bw_grp, calm=True)
    st_g, _ = step_wired(
        bw_grp, st_g, torch.tensor([[45.0, 55.0]]), 0, command_mode="absolute", request_id=torch.tensor([[10, 11]]), calm=True
    )
    assert torch.equal(st_g.wiring_state.last_settled_status, torch.full((1, 2), SETTLE_REJECTED_GROUP, dtype=torch.long))


# ----------------------------------------------------------------------
# 17. Write-Period Gate & Public Causal Obs Fields (#558 21:48:45Z)
# ----------------------------------------------------------------------
def test_write_period_gate_and_public_causal_obs_fields_wired_vs_unwired() -> None:
    from hflash.bench.runner import PublicRunner
    from hflash.protocol.obs import OBS_KEYS_V3
    from hflash.wiring_acceptance import (
        HEADER6_DEFAULT_KP,
        HEADER6_DEFAULT_TI,
        HEADER6_MV_NAMES,
        HEADER6_PV_NAMES,
    )

    WIRED_PUB_KEYS = {
        "mv_write_auth",
        "mv_write_window_open",
        "mv_ach_same_dim",
        "mv_sp_readback",
        "mv_sp_readback_known",
        "mv_prev_sp_readback",
        "mv_prev_sp_readback_known",
        "mv_write_point_pos",
        "mv_write_point_prev_pos",
    }

    # A. period_ticks=4 on 2 units x 16 ticks: exact auth/window sums and gating
    b_p4_raw = _build_audit_linear_batch(n=2, ncv=2, nmv=1, nd=0, nq=0, nseg=1, seed=7701)
    b_p4 = compile_wiring_recipe(
        b_p4_raw,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="pump_p4",
                write_tag="flow.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=0.3,
                ti=20.0,
                period_ticks=4,
                readback_source="sp_readback",
                write_scale=60.0,
                initial_remote_auth=True,
            )
        ],
    )
    st_p4 = reset(b_p4, calm=True)
    sum_auth = 0.0
    sum_win = 0.0
    sum_both = 0.0
    open_ticks: list[int] = []
    for k in range(16):
        obs_k = observe(b_p4, st_p4, k, units="physical", obs_version="v3")
        assert WIRED_PUB_KEYS.issubset(obs_k.keys())
        wa = obs_k["mv_write_auth"]
        ww = obs_k["mv_write_window_open"]
        sum_auth += float(wa.sum().item())
        sum_win += float(ww.sum().item())
        sum_both += float((wa * ww).sum().item())
        if float(ww.sum().item()) > 0.0:
            open_ticks.append(k)
        st_p4, _ = step(b_p4, st_p4, torch.full((2, 1), 0.10, dtype=b_p4.dtype), k, calm=True, command_mode="delta")
        assert bool((st_p4.wiring_state.last_write_window_open == (k % 4 == 0)).all())
        assert bool((st_p4.wiring_state.last_packet_sent == (k % 4 == 0)).all())
    assert sum_auth == 32.0
    assert sum_win == 8.0
    assert sum_both == 8.0
    assert open_ticks == [0, 4, 8, 12]

    # B. Linear sp(auth=False vs auth=True) + PublicRunner passthrough check
    b_lin_raw = _build_audit_linear_batch(n=2, ncv=2, nmv=2, nd=0, nq=0, nseg=1, seed=7705)
    for auth_flag in (False, True):
        bw = compile_wiring_recipe(
            b_lin_raw,
            [
                ChannelWiringSpec(
                    mv_idx=0,
                    physical_device_id="v_dir",
                    write_tag="v0.CMD",
                    write_unit="%",
                    role="direct_actuator",
                    readback_source="actuator_pos",
                    initial_remote_auth=auth_flag,
                ),
                ChannelWiringSpec(
                    mv_idx=1,
                    physical_device_id="p_sp",
                    write_tag="p1.SP",
                    write_unit="t/h",
                    role="outer_pi_sp",
                    inner_pv_idx=1,
                    kp=0.3,
                    ti=25.0,
                    readback_source="sp_readback",
                    initial_remote_auth=auth_flag,
                ),
            ],
        )
        st = reset(bw, calm=True)
        obs_prev = observe(bw, st, 0, units="physical", obs_version="v3")
        exp_auth = 1.0 if auth_flag else 0.0
        assert torch.allclose(obs_prev["mv_write_auth"], torch.full((2, 2), exp_auth))
        assert torch.equal(obs_prev["mv_ach_same_dim"], torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
        assert torch.equal(obs_prev["mv_sp_readback_known"], torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
        assert torch.equal(obs_prev["mv_prev_sp_readback_known"], torch.zeros((2, 2)))
        for k in range(6):
            act = torch.tensor([[0.08, 0.12], [-0.05, 0.10]], dtype=bw.dtype)
            st, _ = step(bw, st, act, k, calm=True, command_mode="delta")
            obs_cur = observe(bw, st, k + 1, units="physical", obs_version="v3")
            assert torch.equal(obs_cur["mv_prev_sp_readback_known"], torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
            assert torch.equal(obs_prev["mv_sp_readback"], obs_cur["mv_prev_sp_readback"])
            assert torch.equal(obs_prev["mv_write_point_pos"], obs_cur["mv_write_point_prev_pos"])
            obs_prev = obs_cur

        # Confirm PublicRunner passes all 9 public causal write-point keys intact to controller.act(obs)
        seen_keys: list[set[str]] = []

        class _InspectCtl:
            name = "inspect_ctl"

            def reset(self, spec) -> None:
                return None

            def act(self, obs):
                seen_keys.append(set(obs.keys()))
                return torch.zeros_like(obs["mv_pos"])

        PublicRunner(obs_version="v3").run([bw], _InspectCtl(), steps=3)
        assert len(seen_keys) == 3
        for ks in seen_keys:
            assert WIRED_PUB_KEYS.issubset(ks)

    # C. 13-port mechanistic header (units="physical", obs_version="v3"): cross-tick SP & write-point continuity
    header_plant = build_compositional_plant("header", 6, "ring")
    b_hdr_raw = build_mech(
        4,
        plants=[header_plant],
        seed=7711,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=True,
    )
    hdr_specs = [
        ChannelWiringSpec(
            mv_name=mv_nm,
            physical_device_id=f"hdr_{mv_nm}",
            write_tag=f"{mv_nm}.{'SP' if idx >= 7 else 'CMD'}",
            write_unit="m3/h" if idx >= 7 else "%",
            role="outer_pi_sp" if idx >= 7 else "direct_actuator",
            inner_pv_name=HEADER6_PV_NAMES[idx] if idx >= 7 else None,
            kp=float(HEADER6_DEFAULT_KP[idx]) if idx >= 7 else 0.0,
            ti=float(HEADER6_DEFAULT_TI[idx]) if idx >= 7 else 1e9,
            period_ticks=2 if idx >= 7 else 1,
            readback_source="sp_readback" if idx >= 7 else "actuator_pos",
        )
        for idx, mv_nm in enumerate(HEADER6_MV_NAMES)
    ]
    b_hdr = compile_wiring_recipe(b_hdr_raw, hdr_specs)
    st_h = reset(b_hdr, calm=True)
    obs_h_prev = observe(b_hdr, st_h, 0, units="physical", obs_version="v3")
    # 7 direct channels (same_dim=1, sp_known=0) and 6 SP channels (same_dim=0, sp_known=1) per episode
    assert torch.equal(obs_h_prev["mv_ach_same_dim"].sum(dim=1), torch.full((4,), 7.0))
    assert torch.equal(obs_h_prev["mv_sp_readback_known"].sum(dim=1), torch.full((4,), 6.0))
    assert torch.equal(obs_h_prev["mv_write_window_open"].sum(dim=1), torch.full((4,), 13.0))
    sp_mask_h = obs_h_prev["mv_sp_readback_known"] > 0.5
    assert torch.equal(obs_h_prev["mv_sp_readback"][sp_mask_h], obs_h_prev["mv_achieved"][sp_mask_h])
    for k in range(6):
        act_h = torch.full((4, 13), 0.04 if k % 2 == 0 else -0.02, dtype=b_hdr.dtype)
        st_h, _ = step(b_hdr, st_h, act_h, k, calm=True, command_mode="delta")
        obs_h_cur = observe(b_hdr, st_h, k + 1, units="physical", obs_version="v3")
        exp_open = 13.0 if ((k + 1) % 2 == 0) else 7.0
        assert torch.equal(obs_h_cur["mv_write_window_open"].sum(dim=1), torch.full((4,), exp_open))
        assert torch.equal(obs_h_prev["mv_sp_readback"], obs_h_cur["mv_prev_sp_readback"])
        assert torch.equal(obs_h_prev["mv_write_point_pos"], obs_h_cur["mv_write_point_prev_pos"])
        assert torch.equal(obs_h_cur["mv_sp_readback"][sp_mask_h], obs_h_cur["mv_achieved"][sp_mask_h])
        obs_h_prev = obs_h_cur

    # D. Unwired batch: ZERO new wiring keys added to observe(...)!
    st_unw = reset(b_lin_raw, calm=True)
    obs_unw = observe(b_lin_raw, st_unw, 0, units="physical", obs_version="v3")
    assert set(obs_unw.keys()) == set(OBS_KEYS_V3)
    assert not (WIRED_PUB_KEYS & set(obs_unw.keys()))


# ----------------------------------------------------------------------
# 18. freeze_pack / thaw_pack Preserves zero_delta_policy (#558 21:48:45Z)
# ----------------------------------------------------------------------
def test_freeze_thaw_pack_preserves_zero_delta_policy_and_legacy_default(tmp_path: Path) -> None:
    from hflash.bench.pack import freeze_pack, thaw_pack

    b_raw = _build_audit_linear_batch(n=2, ncv=2, nmv=1, nd=0, nq=0, nseg=1, seed=7801)
    policies = (
        ("no_send", ZERO_DELTA_NO_SEND),
        ("hold_last_sent", ZERO_DELTA_HOLD_LAST_SENT),
        ("resend_effective", ZERO_DELTA_RESEND_EFFECTIVE),
    )
    digests: dict[str, str] = {}
    for pol_name, pol_id in policies:
        bw = compile_wiring_recipe(
            b_raw,
            [
                ChannelWiringSpec(
                    mv_idx=0,
                    physical_device_id="pump_zdp",
                    write_tag="flow.SP",
                    write_unit="t/h",
                    role="outer_pi_sp",
                    inner_pv_idx=0,
                    kp=0.35,
                    ti=25.0,
                    delay_ticks=3,
                    readback_source="sp_readback",
                    write_scale=60.0,
                    zero_delta_policy=pol_name,  # type: ignore[arg-type]
                )
            ],
        )
        p_path = tmp_path / f"zdp_{pol_name}.npz"
        digest = freeze_pack([bw], p_path, suite_name=f"zdp-{pol_name}")["sha256"]
        digests[pol_name] = digest

        thawed, _ = thaw_pack(p_path, expected_sha256=digest)
        bt = thawed[0]
        assert bt.wiring_spec is not None
        assert torch.equal(bt.wiring_spec.zero_delta_policy_id, torch.full((2, 1), pol_id, dtype=torch.long))
        assert bt.wiring_spec.channel_specs[0][0].zero_delta_policy == pol_name
        assert bt.wiring_spec.point_table.units[0][0].zero_delta_policy == pol_name

        # Bit-exact 12-tick rollout parity between original and thawed pack
        st_o = reset(bw, calm=True)
        st_t = reset(bt, calm=True)
        for k in range(12):
            act = torch.full((2, 1), 0.25 if k == 0 else 0.0, dtype=bw.dtype)
            st_o, out_o = step(bw, st_o, act, k, calm=True, command_mode="delta")
            st_t, out_t = step(bt, st_t, act, k, calm=True, command_mode="delta")
            assert torch.equal(out_o.loss, out_t.loss)
            _assert_sim_states_bit_exact(st_o, st_t)

    assert len(set(digests.values())) == 3, f"Expected distinct pack SHA-256 per zero_delta_policy: {digests}"

    # Backward-compatible default ("no_send") when older wired pack omits zero_delta_policy_id & metadata keys
    bw_ns = compile_wiring_recipe(
        b_raw,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="pump_legacy",
                write_tag="flow.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=0.35,
                ti=25.0,
                readback_source="sp_readback",
            )
        ],
    )
    pack_d = bw_ns.wiring_spec.to_pack_dict()
    pack_d["tensors"].pop("zero_delta_policy_id")
    for row in pack_d["meta"]["channel_specs"]:
        for item in row:
            item.pop("zero_delta_policy", None)
    for row in pack_d["meta"]["point_table"]["units"]:
        for item in row:
            item.pop("zero_delta_policy", None)
    restored = CompiledWiring.from_pack_dict(pack_d)
    assert torch.equal(restored.zero_delta_policy_id, torch.full((2, 1), ZERO_DELTA_NO_SEND, dtype=torch.long))
    assert restored.channel_specs[0][0].zero_delta_policy == "no_send"
    assert restored.point_table.units[0][0].zero_delta_policy == "no_send"
