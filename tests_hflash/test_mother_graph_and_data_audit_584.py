"""Comprehensive pure-Hflash test suite for #584 Pillar 3A:
  - Dimensional-Port Compositional Mother-Graph Engine (`hflash/plants/mother_graph.py`)
  - Exact mass / species / energy conservation + nonlinear shared utility bottleneck + recycle pipe
  - Generalization isolation: train topologies vs unseen `recycle_header_branch` vs held-out `extractive_recycle_utility`
  - Unified physical-time event clock & full 7-feature simultaneous stacking on one `HflashWorkOrder`
  - Factual 5-metric data-value audit (`hflash/bench/data_audit.py`) rejecting template/seed-count proxies
  - Standalone Hflash purity (ZERO `aio` imports, `< 1024 KB` wheel budget) & 7/7 `hflash.conform()` gates.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import io
import math
from pathlib import Path
import zipfile

import pytest
import torch

import hflash
from hflash.bench.data_audit import (
    DATA_AUDIT_SCHEMA,
    REJECTED_PROXY_METRICS,
    REQUIRED_FACTUAL_METRICS,
    SUFFICIENCY_POLICY,
    CrossConditionInversionReport,
    _build_parallel_delay_condition_batch,
    audit_batch_data_value,
    evaluate_cross_condition_strict_inversion,
    format_cross_condition_inversion_table,
    format_data_audit_table,
    run_cross_condition_inversion_benchmark_suite,
    run_parallel_fast_slow_transport_delay_case,
    validate_data_sufficiency_evidence,
)
from hflash.core.step import observe, reset, step
from hflash.core.types import FaultSpec
from hflash.engine.solver import Mech
from hflash.plants.admission_plants import build_vapor_recomp_flash
from hflash.plants.mech_builder import build_mech
from hflash.plants.mother_graph import (
    ALL_MOTHER_GRAPHS,
    HELDOUT_MOTHER_FAMILIES,
    PORT_KIND_UNITS,
    TRAIN_MOTHER_TOPOLOGIES,
    UNSEEN_MOTHER_TOPOLOGIES,
    DimensionalPort,
    MotherEvent,
    MotherGraphSpec,
    MotherUnitSpec,
    PortConnection,
    PortKind,
    UnifiedEventClock,
    audit_mother_graph_conservation,
    build_mother_graph_spec,
    build_seven_feature_stacked_work_order,
    compile_mother_graph_batch,
    compile_mother_graph_to_plant,
    compile_mother_graph_work_order,
    validate_mother_graph_spec,
    validate_port_connection,
    verify_mother_graph_isolation,
)
from hflash.plants.prior import build as build_prior
from hflash.wiring import SETTLE_ADOPTED, SETTLE_REJECTED_AUTH
from hflash.work_order import WorkOrderRecipe

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Static Purity (ZERO `aio` imports) & Standalone Wheel Budget (< 1024 KB)
# ---------------------------------------------------------------------------
def test_purity_zero_aio_imports_and_wheel_budget() -> None:
    for root_dir in (REPO_ROOT / "hflash", REPO_ROOT / "tests_hflash"):
        for py_file in sorted(root_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not (alias.name == "aio" or alias.name.startswith("aio.")), (
                            f"Forbidden aio import in {py_file}: {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not (mod == "aio" or mod.startswith("aio.")), (
                        f"Forbidden aio import in {py_file}: {mod}"
                    )

    # Check scripts/audit_584_hflash_data.py also has zero aio imports when present (omitted in standalone Hflash mirror)
    cli_path = REPO_ROOT / "scripts" / "audit_584_hflash_data.py"
    if cli_path.is_file():
        cli_tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
        for node in ast.walk(cli_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (alias.name == "aio" or alias.name.startswith("aio."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not (mod == "aio" or mod.startswith("aio."))

    # Check compressed wheel payload stays strictly under 1024 KB
    buf = io.BytesIO()
    hflash_root = REPO_ROOT / "hflash"
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(hflash_root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                zf.writestr(str(p.relative_to(REPO_ROOT)), p.read_bytes())
    compressed_kb = buf.tell() / 1024.0
    assert compressed_kb < 1024.0, f"Compressed hflash payload {compressed_kb:.1f} KB >= 1024 KB budget"


# ---------------------------------------------------------------------------
# 2. Dimensional Port Schema & Strict Connection Type Validation
# ---------------------------------------------------------------------------
def test_dimensional_port_schema_and_typed_connection_validation() -> None:
    expected_units = {
        PortKind.FLOW_KG_S: "kg/s",
        PortKind.TEMP_K: "K",
        PortKind.PRESSURE_BAR: "bar",
        PortKind.COMPOSITION_FRAC: "mol/mol",
        PortKind.INVENTORY_KG: "kg",
        PortKind.DUTY_KW: "kW",
    }
    assert PORT_KIND_UNITS == expected_units

    # Valid ports
    p_flow_out = DimensionalPort("U0", "out_flow", PortKind.FLOW_KG_S, "out", lo=0.0, hi=10.0, nominal=4.0)
    p_flow_in = DimensionalPort("U1", "in_flow", PortKind.FLOW_KG_S, "in", lo=0.0, hi=10.0, nominal=4.0)
    p_temp_in = DimensionalPort("U1", "in_temp", PortKind.TEMP_K, "in", lo=270.0, hi=450.0, nominal=330.0)
    p_duty_out = DimensionalPort("UTIL", "duty_0", PortKind.DUTY_KW, "out", lo=0.0, hi=1000.0, nominal=200.0)
    p_pres_in = DimensionalPort("U1", "util_p", PortKind.PRESSURE_BAR, "in", lo=0.5, hi=10.0, nominal=4.0)

    validate_port_connection(p_flow_out, p_flow_in)

    # Incompatible SI unit on port declaration raises TypeError
    with pytest.raises(TypeError, match="SI unit"):
        DimensionalPort("U0", "bad_unit", PortKind.FLOW_KG_S, "out", si_unit="K")

    # Composition fraction outside [0, 1] raises ValueError
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        DimensionalPort("U0", "bad_comp", PortKind.COMPOSITION_FRAC, "out", lo=0.0, hi=1.5, nominal=0.5)

    # Connecting incompatible port kinds raises TypeError
    with pytest.raises(TypeError, match="Incompatible port dimensions"):
        validate_port_connection(p_flow_out, p_temp_in)
    with pytest.raises(TypeError, match="Incompatible port dimensions"):
        validate_port_connection(p_duty_out, p_pres_in)

    # Connecting wrong direction (in -> out) raises ValueError
    with pytest.raises(ValueError, match="direction='out'"):
        validate_port_connection(p_flow_in, p_flow_out)

    # Connecting incompatible ports inside MotherGraphSpec raises TypeError
    u0 = MotherUnitSpec("U0", "cstr_vessel", (p_flow_out,))
    u1 = MotherUnitSpec("U1", "cstr_vessel", (p_temp_in,))
    with pytest.raises(TypeError, match="Incompatible port dimensions"):
        MotherGraphSpec(
            name="bad_graph",
            mother_family="test",
            topology="bad",
            split="train",
            units=(u0, u1),
            connections=(PortConnection("U0", "out_flow", "U1", "in_temp", PortKind.FLOW_KG_S),),
        )

    # Recycle ratio outside [0.1, 0.5] raises ValueError
    with pytest.raises(ValueError, match=r"\[0.1, 0.5\]"):
        build_mother_graph_spec("recycle_header_branch", recycle_ratio=0.05)
    with pytest.raises(ValueError, match=r"\[0.1, 0.5\]"):
        build_mother_graph_spec("recycle_header_branch", recycle_ratio=0.65)


# ---------------------------------------------------------------------------
# 3. Exact Conservation & t=0 Steady-State Initialization Across All 5 Graphs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("graph_name", ALL_MOTHER_GRAPHS)
def test_mother_graph_steady_init_and_exact_conservation(graph_name: str) -> None:
    cons = audit_mother_graph_conservation(graph_name, steps=40, substeps=8)
    assert cons["passed"] is True, f"Conservation audit failed for {graph_name}: {cons}"
    assert cons["zero_nonfinite"] is True
    assert cons["init_rhs_scaled"] <= 1e-12, f"Non-equilibrium t=0 init: {cons['init_rhs_scaled']}"
    assert cons["init_rhs_max_abs"] <= 1e-12, f"Non-equilibrium t=0 abs residual: {cons['init_rhs_max_abs']}"
    assert cons["mass_inst_rel_err"] < 1e-10
    assert cons["species_inst_rel_err"] < 1e-10
    assert cons["energy_inst_rel_err"] < 1e-10
    assert cons["utility_split_rel_err"] < 1e-10
    assert cons["mass_int_rel_err"] < 1e-4
    assert cons["species_int_rel_err"] < 1e-4
    assert cons["energy_int_rel_err"] < 1e-4


@pytest.mark.parametrize("recycle_ratio", (0.12, 0.30, 0.48))
def test_recycle_ratio_sweep_conservation_and_stability(recycle_ratio: float) -> None:
    spec = build_mother_graph_spec("recycle_header_branch", recycle_ratio=recycle_ratio, recycle_delay_s=30.0)
    cons = audit_mother_graph_conservation(spec, steps=30)
    assert cons["passed"] is True, f"Failed for r={recycle_ratio}: {cons}"
    assert cons["mass_int_rel_err"] < 1e-4
    assert cons["energy_int_rel_err"] < 1e-4


# ---------------------------------------------------------------------------
# 4. Causal Physics Proof: Shared Utility Bottleneck & Recycle Loop Feedback
# ---------------------------------------------------------------------------
def test_causal_shared_utility_bottleneck_and_recycle_feedback() -> None:
    # A. Shared utility bottleneck: opening consumer 0 drops header pressure P_hdr and steals duty from consumer 1!
    spec_rec = build_mother_graph_spec("recycle_header_branch", recycle_ratio=0.35, recycle_delay_s=25.0)
    P_rec = compile_mother_graph_to_plant(spec_rec)
    M_rec = Mech([P_rec], n=1, dtype=torch.float64)
    y_names = [o["name"] for o in P_rec.ys]
    w_names = [w["name"] for w in P_rec.ws]

    x_base, x_u0 = M_rec.x0.clone(), M_rec.x0.clone()
    w_base = M_rec.wnom.clone()
    w_u0 = M_rec.wnom.clone()
    w_u0[0, w_names.index("u_util_0")] += 0.30  # Open consumer 0 utility valve wide

    # Check immediate utility header pressure drop and competing consumer 1 temperature drop on parallel_header
    spec_par = build_mother_graph_spec("parallel_header")
    P_par = compile_mother_graph_to_plant(spec_par)
    M_par = Mech([P_par], n=1, dtype=torch.float64)
    py_names = [o["name"] for o in P_par.ys]
    pw_names = [w["name"] for w in P_par.ws]
    xp_b, xp_1 = M_par.x0.clone(), M_par.x0.clone()
    wp_b, wp_1 = M_par.wnom.clone(), M_par.wnom.clone()
    wp_1[0, pw_names.index("u_util_0")] += 0.32
    for _ in range(15):
        xp_b = M_par.advance(xp_b, wp_b, M_par.pnom, substeps=4, refresh=True)
        xp_1 = M_par.advance(xp_1, wp_1, M_par.pnom, substeps=4, refresh=True)
    yp_b = M_par.y(xp_b, wp_b, M_par.pnom)[0]
    yp_1 = M_par.y(xp_1, wp_1, M_par.pnom)[0]
    # Consumer 0 heats up, shared P_hdr drops, AND competing consumer 1 cools down!
    assert float(yp_1[py_names.index("T_U0")] - yp_b[py_names.index("T_U0")]) > 3.0
    assert float(yp_1[py_names.index("P_hdr")] - yp_b[py_names.index("P_hdr")]) < -0.3
    assert float(yp_1[py_names.index("T_U1")] - yp_b[py_names.index("T_U1")]) < -0.5

    # B. Recycle loop feedback: heating downstream U1 raises upstream U0 temperature T_U0 via delayed recycle pipe!
    for _ in range(25):
        x_base = M_rec.advance(x_base, w_base, M_rec.pnom, substeps=4, refresh=True)
        x_u0 = M_rec.advance(x_u0, w_u0, M_rec.pnom, substeps=4, refresh=True)
    y_b = M_rec.y(x_base, w_base, M_rec.pnom)[0]
    y_1 = M_rec.y(x_u0, w_u0, M_rec.pnom)[0]
    dT_U1 = float(y_1[y_names.index("T_U1")] - y_b[y_names.index("T_U1")])
    dT_U0 = float(y_1[y_names.index("T_U0")] - y_b[y_names.index("T_U0")])
    assert dT_U1 > 3.0, f"Expected U1 to heat up, got dT_U1={dT_U1}"
    assert dT_U0 > 0.5, f"Expected thermal recycle feedback to raise upstream T_U0, got dT_U0={dT_U0}"

    # Stronger recycle ratio (0.45 vs 0.15) produces strictly stronger upstream thermal feedback
    spec_lo = build_mother_graph_spec("recycle_header_branch", recycle_ratio=0.15, recycle_delay_s=25.0)
    spec_hi = build_mother_graph_spec("recycle_header_branch", recycle_ratio=0.45, recycle_delay_s=25.0)
    dT_vals = []
    for sp in (spec_lo, spec_hi):
        Pl = compile_mother_graph_to_plant(sp)
        Ml = Mech([Pl], n=1, dtype=torch.float64)
        yn = [o["name"] for o in Pl.ys]
        wn = [w["name"] for w in Pl.ws]
        xb, xh = Ml.x0.clone(), Ml.x0.clone()
        wb, wh = Ml.wnom.clone(), Ml.wnom.clone()
        wh[0, wn.index("u_util_0")] += 0.30
        for _ in range(25):
            xb = Ml.advance(xb, wb, Ml.pnom, substeps=4, refresh=True)
            xh = Ml.advance(xh, wh, Ml.pnom, substeps=4, refresh=True)
        dT_vals.append(float(Ml.y(xh, wh, Ml.pnom)[0, yn.index("T_U0")] - Ml.y(xb, wb, Ml.pnom)[0, yn.index("T_U0")]))
    assert dT_vals[1] > dT_vals[0] * 1.5, f"Expected stronger recycle coupling at r=0.45 vs 0.15, got {dT_vals}"


# ---------------------------------------------------------------------------
# 4B. Bug 3A: Connection-Driven Compilation, Strict Validation & Canonical Signature
# ---------------------------------------------------------------------------
def test_parallel_header_duty_swap_changes_vessel_physics_and_preserves_conservation() -> None:
    """Exact reviewer repro: swapping ONLY `dst_unit` of the two DUTY_KW edges swaps vessel heating."""
    spec_orig = build_mother_graph_spec("parallel_header")
    swapped_conns = tuple(
        replace(c, dst_unit=("U1" if c.dst_unit == "U0" else "U0")) if c.kind == PortKind.DUTY_KW else c
        for c in spec_orig.connections
    )
    spec_swap = replace(spec_orig, connections=swapped_conns)

    # Distinct wiring -> distinct topology_signature
    assert spec_swap.topology_signature() != spec_orig.topology_signature()

    def _run_24_tick_pulse(spec: MotherGraphSpec) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        batch = compile_mother_graph_batch(spec, n=1, seed=584, permute_slots=False, quiet=True)
        mvs = list(batch.meta.get("unit_mv_names", [batch.mv_names])[0])
        cvs = list(batch.row_names)
        i0, i1 = mvs.index("u_util_0"), mvs.index("u_util_1")

        def _roll(idx: int | None) -> torch.Tensor:
            st = reset(batch, calm=True)
            ys = []
            for k in range(24):
                a = torch.zeros((1, batch.nmv), dtype=batch.dtype)
                if idx is not None and k < 2:
                    a[0, idx] = 0.7
                st, _ = step(batch, st, a, k, guard_mode="adaptive", calm=True, unpermute=False)
                ys.append(st.y[0].clone())
            return torch.stack(ys, dim=0)

        y_zero = _roll(None)
        return cvs, _roll(i0) - y_zero, _roll(i1) - y_zero

    cvs, dy_u0_orig, dy_u1_orig = _run_24_tick_pulse(spec_orig)
    _, dy_u0_swap, dy_u1_swap = _run_24_tick_pulse(spec_swap)
    t0, t1 = cvs.index("T_U0"), cvs.index("T_U1")

    # Unswapped: u_util_0 heats U0 (+), cools U1 (-); u_util_1 heats U1 (+), cools U0 (-)
    assert float(dy_u0_orig[-1, t0]) > 0.005 and float(dy_u0_orig[-1, t1]) < -0.002
    assert float(dy_u1_orig[-1, t1]) > 0.005 and float(dy_u1_orig[-1, t0]) < -0.002

    # Swapped: u_util_0 MUST now heat U1 (+) and cool U0 (-); u_util_1 MUST heat U0 (+) and cool U1 (-)!
    assert float(dy_u0_swap[-1, t1]) > 0.005 and float(dy_u0_swap[-1, t0]) < -0.002
    assert float(dy_u1_swap[-1, t0]) > 0.005 and float(dy_u1_swap[-1, t1]) < -0.002
    assert not torch.allclose(dy_u0_orig, dy_u0_swap, atol=1e-4)

    # Legal rewiring preserves exact t=0 equilibrium (<= 1e-12) and mass/species/energy conservation (< 1e-4)
    cons_swap = audit_mother_graph_conservation(spec_swap, steps=40, substeps=8)
    assert cons_swap["passed"] is True, f"Conservation failed on swapped parallel_header: {cons_swap}"
    assert cons_swap["init_rhs_scaled"] <= 1e-12
    assert cons_swap["init_rhs_max_abs"] <= 1e-12
    assert cons_swap["mass_int_rel_err"] < 1e-4
    assert cons_swap["energy_int_rel_err"] < 1e-4


def test_canonical_signature_and_bit_identical_physics_under_reordering() -> None:
    """Reordering `connections` or `units` MUST preserve `topology_signature` AND produce bit-identical physics."""
    for graph_name in ALL_MOTHER_GRAPHS:
        spec = build_mother_graph_spec(graph_name)
        spec_rev_conn = replace(spec, connections=tuple(reversed(spec.connections)))
        spec_rev_unit = replace(spec, units=tuple(reversed(spec.units)))
        spec_both = replace(spec, units=tuple(reversed(spec.units)), connections=tuple(reversed(spec.connections)))

        sig = spec.topology_signature()
        assert spec_rev_conn.topology_signature() == sig
        assert spec_rev_unit.topology_signature() == sig
        assert spec_both.topology_signature() == sig

    # Verify bit-identical 24-tick trajectory under reversed connections & reversed units on parallel_header & recycle_header_branch
    for gname in ("parallel_header", "recycle_header_branch"):
        spec = build_mother_graph_spec(gname)
        spec_perm = replace(spec, units=tuple(reversed(spec.units)), connections=tuple(reversed(spec.connections)))
        b1 = compile_mother_graph_batch(spec, n=1, seed=584, permute_slots=False, quiet=True)
        b2 = compile_mother_graph_batch(spec_perm, n=1, seed=584, permute_slots=False, quiet=True)
        st1, st2 = reset(b1, calm=True), reset(b2, calm=True)
        for k in range(16):
            a = torch.full((1, b1.nmv), 0.35 if (k < 2) else 0.0, dtype=b1.dtype)
            st1, _ = step(b1, st1, a, k, guard_mode="adaptive", calm=True, unpermute=False)
            st2, _ = step(b2, st2, a, k, guard_mode="adaptive", calm=True, unpermute=False)
            assert torch.equal(st1.y, st2.y), f"Trajectory diverged at tick {k} on reordered {gname}"


def test_strict_compile_time_graph_validation_rejects_invalid_and_deleted_edges() -> None:
    """Compile-time validation MUST reject `connections=()`, deleted mandatory edges, duplicate sinks, and invalid pairings."""
    # 1. Empty connections=() rejected on every multi-unit graph
    for gname in ("parallel_header", "series_train", "recycle_header_branch"):
        spec = build_mother_graph_spec(gname)
        empty = replace(spec, connections=())
        with pytest.raises(ValueError, match="empty connections"):
            compile_mother_graph_to_plant(empty)

    # 2. Deleting a mandatory DUTY_KW edge on parallel_header raises ValueError
    par = build_mother_graph_spec("parallel_header")
    drop_duty = replace(par, connections=tuple(c for c in par.connections if not (c.kind == PortKind.DUTY_KW and c.dst_unit == "U0")))
    with pytest.raises(ValueError, match="unconnected"):
        compile_mother_graph_to_plant(drop_duty)

    # 3. Deleting a mandatory PRESSURE_BAR edge raises ValueError
    drop_p = replace(par, connections=tuple(c for c in par.connections if not (c.kind == PortKind.PRESSURE_BAR and c.dst_unit == "U1")))
    with pytest.raises(ValueError, match="unconnected"):
        compile_mother_graph_to_plant(drop_p)

    # 4. Conflicting duplicate DUTY_KW edge onto single-sink U0.util_duty raises ValueError
    dup_sink = replace(
        par,
        connections=tuple(
            replace(c, dst_unit="U0") if c.kind == PortKind.DUTY_KW else c for c in par.connections
        ),
    )
    with pytest.raises(ValueError, match="single-sink|Conflicting"):
        compile_mother_graph_to_plant(dup_sink)

    # 5. Deleting a mandatory FLOW_KG_S edge (partial stream OR full stream) on series_train raises ValueError
    ser = build_mother_graph_spec("series_train")
    drop_flow_only = replace(
        ser,
        connections=tuple(c for c in ser.connections if not (c.src_unit == "U0" and c.dst_unit == "U1" and c.kind == PortKind.FLOW_KG_S)),
    )
    with pytest.raises(ValueError, match="Incomplete material stream"):
        compile_mother_graph_to_plant(drop_flow_only)

    drop_full_stream = replace(
        ser,
        connections=tuple(c for c in ser.connections if not (c.src_unit == "U0" and c.dst_unit == "U1")),
    )
    with pytest.raises(ValueError, match="unconnected"):
        compile_mother_graph_to_plant(drop_full_stream)

    # 6. Deleting a mandatory recycle edge on recycle_header_branch raises ValueError
    rec = build_mother_graph_spec("recycle_header_branch")
    drop_rec_ret = replace(rec, connections=tuple(c for c in rec.connections if c.src_unit != "REC"))
    with pytest.raises(ValueError, match="unconnected"):
        compile_mother_graph_to_plant(drop_rec_ret)

    # 7. Unsupported port pairings: utility flow into vessel process feed, or vessel pressure into util_pressure
    bad_util_flow = replace(
        par,
        connections=par.connections + (PortConnection("UTIL", "flow_U0", "U0", "in_flow", PortKind.FLOW_KG_S),),
    )
    with pytest.raises(ValueError, match="Unsupported port pairing|utility_header"):
        validate_mother_graph_spec(bad_util_flow)

    bad_vessel_press = replace(
        par,
        connections=tuple(
            PortConnection("U0", "pressure", "U1", "util_pressure", PortKind.PRESSURE_BAR)
            if (c.kind == PortKind.PRESSURE_BAR and c.dst_unit == "U1")
            else c
            for c in par.connections
        ),
    )
    with pytest.raises(ValueError, match="Unsupported PRESSURE_BAR"):
        validate_mother_graph_spec(bad_vessel_press)

    # 8. Unknown unit / unknown port name raises ValueError
    with pytest.raises(ValueError, match="not found"):
        replace(par, connections=par.connections + (PortConnection("UTIL", "nonexistent_port", "U0", "util_duty", PortKind.DUTY_KW),))
    with pytest.raises(ValueError, match="not found"):
        replace(par, connections=par.connections + (PortConnection("NO_UNIT", "duty_U0", "U0", "util_duty", PortKind.DUTY_KW),))


# ---------------------------------------------------------------------------
# 5. Generalization Split & Registry/Frozen-Suite Isolation
# ---------------------------------------------------------------------------
def test_mother_graph_generalization_and_suite_isolation() -> None:
    iso = verify_mother_graph_isolation()
    assert iso["passed"] is True, f"Isolation check failed: {iso}"
    assert set(TRAIN_MOTHER_TOPOLOGIES) == {"series_train", "parallel_header", "split_merge_train"}
    assert "recycle_header_branch" in UNSEEN_MOTHER_TOPOLOGIES
    assert "extractive_recycle_utility" in HELDOUT_MOTHER_FAMILIES

    ho_spec = build_mother_graph_spec("extractive_recycle_utility")
    assert ho_spec.split == "heldout_mother"
    assert ho_spec.has_recycle_loop is True
    assert ho_spec.has_shared_utility_bottleneck is True


# ---------------------------------------------------------------------------
# 6. Full 7-Feature Simultaneous Stacking Proof on a Single WorkOrder
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("graph_name", ("recycle_header_branch", "extractive_recycle_utility"))
def test_seven_feature_simultaneous_stacking_on_single_work_order(graph_name: str) -> None:
    wo = build_seven_feature_stacked_work_order(graph_name, n=2, seed=5840)
    assert wo.verify_integrity() is True

    # Features 1, 2, 3: direct_actuator + built_in_sp + outer_pi_sp (mixed) simultaneously on SAME unit!
    roles_u0 = set(wo.unit_wiring_roles[0])
    assert "direct_actuator" in roles_u0, f"Missing direct_actuator in {roles_u0}"
    assert "built_in_sp" in roles_u0, f"Missing built_in_sp in {roles_u0}"
    assert "outer_pi_sp" in roles_u0, f"Missing outer_pi_sp in {roles_u0}"

    # Features 6 & 7: shared_utility_bottleneck + recycle_loop
    mg_meta = wo.batch.meta["mother_graph"]
    assert mg_meta["has_shared_utility_bottleneck"] is True
    assert mg_meta["has_recycle_loop"] is True
    assert 0.1 <= mg_meta["recycle_ratio"] <= 0.5
    assert mg_meta["recycle_delay_s"] > 0.0

    # Features 4 & 5: auth_revoked (ticks 10..14 on MVs 1,2) + readback_delay + unified event clock!
    st = wo.initial_state.clone()
    auth_before_revoke = None
    auth_during_revoke = None
    auth_after_restore = None
    rejected_during_revoke = False
    adopted_after_restore = False
    max_rb_age = 0.0

    for k in range(24):
        obs = observe(wo.batch, st, k, obs_version="v3")
        if k == 8:
            auth_before_revoke = obs["mv_write_auth"][0].detach().cpu().tolist()
        elif k == 12:
            auth_during_revoke = obs["mv_write_auth"][0].detach().cpu().tolist()
        elif k == 17:
            auth_after_restore = obs["mv_write_auth"][0].detach().cpu().tolist()
        if "mv_actual_age" in obs:
            max_rb_age = max(max_rb_age, float(obs["mv_actual_age"].max().item()))

        act = torch.full((2, wo.batch.nmv), 0.12 if (k % 2 == 0) else -0.12)
        st, out = step(wo.batch, st, act, k, guard_mode="adaptive_fast", unpermute=False)
        assert not bool(st.fail.any()), f"Unexpected failure at tick {k} on {graph_name}"
        assert not bool(st.tripped.any()), f"Unexpected trip at tick {k} on {graph_name}"
        assert bool(torch.isfinite(st.y).all()) and bool(torch.isfinite(out.loss).all())

        assert st.wiring_state is not None
        status_u0 = st.wiring_state.last_settled_status[0].detach().cpu().tolist()
        if 10 <= k < 15 and status_u0[1] == SETTLE_REJECTED_AUTH and status_u0[2] == SETTLE_REJECTED_AUTH:
            rejected_during_revoke = True
        if k >= 16 and status_u0[1] == SETTLE_ADOPTED and status_u0[2] == SETTLE_ADOPTED:
            adopted_after_restore = True

    assert auth_before_revoke == [1.0, 1.0, 1.0, 1.0]
    assert auth_during_revoke == [1.0, 0.0, 0.0, 1.0]
    assert auth_after_restore == [1.0, 1.0, 1.0, 1.0]
    assert rejected_during_revoke is True
    assert adopted_after_restore is True
    assert max_rb_age >= 2.0, f"Expected delayed readback age >= 2 ticks, got {max_rb_age}"


# ---------------------------------------------------------------------------
# 7. Factual 5-Metric Data-Value Audit & Anti-Proxy Enforcement
# ---------------------------------------------------------------------------
def test_data_audit_rejects_template_and_seed_proxies() -> None:
    with pytest.raises(ValueError, match="template count and seed count CANNOT prove"):
        validate_data_sufficiency_evidence({"template_count": 500, "seed_count": 10000})
    with pytest.raises(ValueError, match="missing required metrics"):
        validate_data_sufficiency_evidence({"actual_writable_mv_count": 100})


def test_data_audit_exact_five_metrics_behavior() -> None:
    # A. Exact Metric 1 (auth revocation & stuck valve) + Metric 3 (post-handover fault exposure) + Metric 4 (recoverable steps)
    wo_7f = build_seven_feature_stacked_work_order("recycle_header_branch", n=2, seed=5840)
    # auth_revoke is k in [10, 15) on 2 MVs (5 * 2 * 2 = 20 revoked slots out of 2 * 4 * 96 = 768)
    # fault is drift on CV 2 during k in [7, 12) -> clears at k=12 -> 96 - 12 = 84 recoverable steps!
    rep = audit_batch_data_value(wo_7f, handover_tick=0, horizon=96, n_action_probes=4, seed=584)
    assert rep.schema == DATA_AUDIT_SCHEMA
    assert rep.sufficiency_policy == SUFFICIENCY_POLICY
    assert rep.rejected_proxy_metrics == REJECTED_PROXY_METRICS
    assert validate_data_sufficiency_evidence(rep)["valid"] is True

    # Exact writable MV slot math: 768 - 20 = 748!
    assert rep.total_active_mv_slots == 768
    assert rep.actual_writable_mv_count == 748, f"Expected exact 748 writable slots, got {rep.actual_writable_mv_count}"
    assert math.isclose(rep.writable_mv_frac, 748.0 / 768.0, rel_tol=1e-6)

    # Metric 2: exact partition (pos + neg + inv == eff, eff + unresp == active)
    assert rep.positive_pair_count + rep.negative_pair_count + rep.inverse_response_pair_count == rep.effective_response_pair_count
    assert rep.effective_response_pair_count + rep.unresponsive_pair_count == rep.active_cv_mv_pairs
    assert rep.effective_response_pair_frac > 0.4

    # Metric 3: post-handover fault exposure = 2/2
    assert rep.scheduled_post_handover_fault_units == 2
    assert rep.exposed_fault_units == 2
    assert rep.unobservable_fault_units == 0
    assert rep.post_handover_fault_exposure_frac == 1.0

    # Metric 4: fault clears at k=12 -> remaining live ticks = 96 - 12 = 84 (>= 64)
    assert rep.recoverable_steps_median == pytest.approx(84.0, abs=1.0)
    assert rep.recoverable_frac_ge_threshold == 1.0

    # Metric 5: single-plant action discriminability (explicitly NOT cross-condition rank flip)
    assert "action_discriminability_rate" in REQUIRED_FACTUAL_METRICS
    assert "action_rank_flip_rate" not in REQUIRED_FACTUAL_METRICS
    assert rep.action_discriminability_rate > 0.5

    # B. Unobservable fault (drift param=0.0) MUST report scheduled=N, exposed=0!
    b_clean = compile_mother_graph_batch("series_train", n=2, seed=5841)
    f_zero = FaultSpec.from_single(batch_size=2, ncv=b_clean.ncv, nmv=b_clean.nmv, kind="drift", k0=5, dur=20, row_idx=0, param=0.0)
    rep_unobs = audit_batch_data_value(b_clean.with_faults(f_zero), handover_tick=0, horizon=80, n_action_probes=4, seed=584)
    assert rep_unobs.scheduled_post_handover_fault_units == 2
    assert rep_unobs.exposed_fault_units == 0
    assert rep_unobs.unobservable_fault_units == 2

    # C. Pre-handover fault (clears at k=10 < handover_tick=15) MUST report 0 post-handover exposure!
    f_pre = FaultSpec.from_single(batch_size=2, ncv=b_clean.ncv, nmv=b_clean.nmv, kind="bad", k0=2, dur=8, row_idx=0)
    rep_pre = audit_batch_data_value(b_clean.with_faults(f_pre), handover_tick=15, horizon=80, n_action_probes=4, seed=584)
    assert rep_pre.scheduled_post_handover_fault_units == 0
    assert rep_pre.exposed_fault_units == 0

    # D. Unrecoverable fault lasting past horizon -> recoverable_steps_median == 0.0!
    f_long = FaultSpec.from_single(batch_size=2, ncv=b_clean.ncv, nmv=b_clean.nmv, kind="bad", k0=10, dur=200, row_idx=0)
    rep_unrec = audit_batch_data_value(b_clean.with_faults(f_long), handover_tick=0, horizon=80, n_action_probes=4, seed=584)
    assert rep_unrec.exposed_fault_units == 2
    assert rep_unrec.recoverable_steps_median == 0.0
    assert rep_unrec.recoverable_frac_ge_threshold == 0.0

    # E. Permanently stuck all-MV batch -> 0 writable slots, 0 effective responses, 0.0 action_rank_flip_rate!
    f_stick_all = FaultSpec.combine(
        [
            FaultSpec.from_single(batch_size=2, ncv=b_clean.ncv, nmv=b_clean.nmv, kind="stick", k0=0, dur=200, mv_idx=j)
            for j in range(b_clean.nmv)
        ]
    )
    rep_dead = audit_batch_data_value(b_clean.with_faults(f_stick_all), handover_tick=0, horizon=64, n_action_probes=4, seed=584)
    assert rep_dead.actual_writable_mv_count == 0
    assert rep_dead.writable_mv_frac == 0.0
    assert rep_dead.effective_response_pair_count == 0
    assert rep_dead.unresponsive_pair_frac == 1.0
    assert rep_dead.action_discriminability_rate == 0.0

    # F. Inverse-response (RHP) detection on vapor_recomp_flash & long_delay_rhp
    p_vrf = build_vapor_recomp_flash(rhp_gain=0.45)
    b_vrf = build_mech(2, plants=[p_vrf], seed=5842, dims="compact", nseg=1, quiet=True, permute_slots=False, pace_range=(1.0, 1.0))
    rep_vrf = audit_batch_data_value(b_vrf, handover_tick=0, horizon=96, n_action_probes=4, seed=584)
    assert rep_vrf.inverse_response_pair_count > 0, f"Expected RHP inverse-response detection on vapor_recomp_flash: {rep_vrf}"

    # G. Table formatter produces valid Markdown table with Action Discrim label (never Action Rank Flip)
    tbl = format_data_audit_table([rep, rep_dead, rep_vrf])
    assert "| Dataset / Family |" in tbl
    assert "Action Discrim" in tbl
    assert "Action Rank Flip" not in tbl
    assert "748/768" in tbl


# ---------------------------------------------------------------------------
# 7B. Bug 3B: True Two-Condition Strict Rank Inversion (Positive + 3 Negative Controls)
# ---------------------------------------------------------------------------
def test_cross_condition_strict_inversion_positive_and_negative_controls() -> None:
    """Verify exact positive (`400`-ago & `740`-ago) and 3 mandatory negative controls + infeasible denominator."""
    reports = run_cross_condition_inversion_benchmark_suite(handover_tick=1024, eval_horizon=32, n_pairs=4, seed=584)
    by_name = {r.case_name: r for r in reports}

    # Exact disjoint partition invariant across every case
    for r in reports:
        assert isinstance(r, CrossConditionInversionReport)
        assert r.comparable_pairs == r.strict_inversion_count + r.same_order_count
        assert r.total_pairs == r.comparable_pairs + r.tie_count + r.infeasible_count

    # Positive 1: excitation 400 ticks before handover -> 100% strict inversion, 0 ties/infeas, ident F/F/T/T
    pos400 = by_name["pos:parallel_fast_slow_delay(exc=400)"]
    assert pos400.strict_inversion_rate == 1.0
    assert pos400.strict_inversion_over_all_pairs == 1.0
    assert pos400.tie_count == 0
    assert pos400.infeasible_count == 0
    assert pos400.handover_state_max_diff is not None and pos400.handover_state_max_diff <= 1e-6
    assert pos400.history_window_max_diff[256] <= 1e-6
    assert pos400.history_identifiable == {64: False, 256: False, 512: True, 1024: True}
    assert pos400.public_history_identifiable_inversion_by_window == {64: 0.0, 256: 0.0, 512: 1.0, 1024: 1.0}
    assert pos400.public_history_identifiable_inversion_rate == 1.0
    assert pos400.meta["static_prior_sign"] == ["+", "+"]
    # Half positive-first, half negative-first excitation signs
    assert sum(1 for s in pos400.meta["excitation_first_signs"] if s > 0) == 2
    assert sum(1 for s in pos400.meta["excitation_first_signs"] if s < 0) == 2

    # Positive 2: excitation 740 ticks before handover -> 100% strict inversion, ident F/F/F/T (512=False, 1024=True!)
    pos740 = by_name["pos:parallel_fast_slow_delay(exc=740)"]
    assert pos740.strict_inversion_rate == 1.0
    assert pos740.strict_inversion_over_all_pairs == 1.0
    assert pos740.tie_count == 0
    assert pos740.infeasible_count == 0
    assert pos740.handover_state_max_diff is not None and pos740.handover_state_max_diff <= 1e-6
    assert pos740.history_window_max_diff[512] <= 1e-6
    assert pos740.history_identifiable == {64: False, 256: False, 512: False, 1024: True}
    assert pos740.public_history_identifiable_inversion_by_window == {64: 0.0, 256: 0.0, 512: 0.0, 1024: 1.0}
    assert pos740.public_history_identifiable_inversion_rate == 1.0

    # Negative Control 1: equal_speed_paths (10, 10) -> all ties, 0.0 strict_inversion_rate!
    neg_eq = by_name["neg:equal_speed_paths(10,10)"]
    assert neg_eq.strict_inversion_rate == 0.0
    assert neg_eq.strict_inversion_over_all_pairs == 0.0
    assert neg_eq.comparable_pairs == 0
    assert neg_eq.tie_count == neg_eq.total_pairs
    assert neg_eq.infeasible_count == 0

    # Negative Control 2: no_history_excitation -> physical oracle 1.0, public-history identifiable 0.0 at ALL windows!
    neg_noexc = by_name["neg:no_history_excitation(2,18_vs_18,2)"]
    assert neg_noexc.strict_inversion_rate == 1.0  # physical oracle
    assert neg_noexc.history_identifiable == {64: False, 256: False, 512: False, 1024: False}
    assert neg_noexc.public_history_identifiable_inversion_rate == 0.0
    assert all(v == 0.0 for v in neg_noexc.public_history_identifiable_inversion_by_window.values())

    # Negative Control 3: duplicate_condition (cond_A vs cond_A) -> same order on all pairs, 0.0 strict_inversion_rate!
    neg_dup = by_name["neg:duplicate_condition(2,18_vs_2,18)"]
    assert neg_dup.strict_inversion_rate == 0.0
    assert neg_dup.strict_inversion_over_all_pairs == 0.0
    assert neg_dup.comparable_pairs == neg_dup.total_pairs
    assert neg_dup.same_order_count == neg_dup.total_pairs
    assert neg_dup.strict_inversion_count == 0

    # Explicit infeasible denominator test: stuck MV 0 on cond_A makes every move on MV 0 infeasible
    ba = _build_parallel_delay_condition_batch(n_units=2, delays=(2, 18), handover_tick=0)
    bb = _build_parallel_delay_condition_batch(n_units=2, delays=(18, 2), handover_tick=0)
    f_stick0 = FaultSpec.from_single(batch_size=2, ncv=ba.ncv, nmv=ba.nmv, kind="stick", k0=0, dur=64, mv_idx=0)
    ba_stuck = ba.with_faults(f_stick0)
    rep_infeas = evaluate_cross_condition_strict_inversion(
        ba_stuck,
        reset(ba_stuck, calm=True),
        bb,
        reset(bb, calm=True),
        [(torch.tensor([+1.0, -1.0], dtype=torch.float64), torch.tensor([-1.0, +1.0], dtype=torch.float64))],
        handover_tick=0,
        eval_horizon=24,
        case_name="infeasible_stuck_mv0",
    )
    assert rep_infeas.infeasible_count == rep_infeas.total_pairs == 2
    assert rep_infeas.comparable_pairs == 0
    assert rep_infeas.strict_inversion_rate == 0.0
    assert rep_infeas.strict_inversion_over_all_pairs == 0.0

    # Verify table formatting
    tbl_inv = format_cross_condition_inversion_table(reports)
    assert "pos:parallel_fast_slow_delay(exc=400)" in tbl_inv
    assert "neg:no_history_excitation" in tbl_inv


# ---------------------------------------------------------------------------
# 8. Hflash Conformance Gates (7/7 PASS)
# ---------------------------------------------------------------------------
def test_hflash_conform_seven_gates_pass() -> None:
    gates = hflash.conform(steps=16)
    assert len(gates) == 7
    failed = [(g.name, g.detail) for g in gates if not g.passed]
    assert not failed, f"hflash.conform() gates failed: {failed}"
