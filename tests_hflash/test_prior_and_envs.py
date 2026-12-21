"""Comprehensive test suite for hflash 38-plant registry, 8-family prior, mech_builder, freeze/thaw, and envs."""
from __future__ import annotations

import ast
import json
import math
import pathlib
import re
import time

import numpy as np
import pytest
import torch

from hflash.core import (
    CURVE_ASYMMETRIC_EXP,
    CURVE_GAIN_REVERSAL,
    CURVE_MONOTONE,
    CURVE_PH_SIGMOID,
    DMAX,
    F_MAX,
    FAULT_STICK,
    HORIZON,
    NSEG,
    FaultSpec,
    extract_physics_state,
    observe,
    output_curve_deriv,
    reset,
    resume,
    step,
)
from hflash.envs import (
    ENV_ALIASES,
    ActionSmoothWrapper,
    BlindPairingWrapper,
    DirectActingWrapper,
    FaultWrapper,
    FlatObsWrapper,
    SinglePlantEnv,
    VecEnv,
    flat_obs_dim,
    make,
    make_vec,
)
from hflash.plants import (
    ALL_PLANTS,
    FAMILIES,
    MIXTURES,
    REGISTRY,
    SIZES,
    VAL_SLICES_V2,
    PlantInfo,
    build,
    build_mech,
    build_val_slices_v2,
    check_operating_point,
    check_ramp_path,
    freeze_mech,
    get_plant,
    list_plants,
    next_window,
    pool,
    thaw_mech,
)
from hflash.protocol import OBS_KEYS, OBS_KEYS_V2, OBS_KEYS_V3


# ==============================================================================
# 1. Hygiene: zero aio imports & zero forbidden terminology across all hflash/
# ==============================================================================
def test_zero_aio_and_zero_forbidden_terms_across_hflash():
    root = pathlib.Path("hflash")
    py_files = sorted(root.rglob("*.py"))
    assert len(py_files) >= 35
    for path in py_files:
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "aio" and not alias.name.startswith("aio."), f"aio import in {path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "aio" and not mod.startswith("aio."), f"aio from-import in {path}: {mod}"
        assert not re.search(r"import_module\s*\(\s*['\"]aio", src), f"dynamic aio import in {path}"
        bad_word = "a" + "p" + "c"
        m = re.search(bad_word, src, re.IGNORECASE)
        assert m is None, f"forbidden term in {path}: {src[max(0, m.start() - 20) : m.end() + 20]!r}"


# ==============================================================================
# 2. Unified 38-plant registry
# ==============================================================================
def test_registry_38_plants_metadata_and_filtering():
    from hflash.bench.suites import MECH_DEV_FAMILIES, MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES
    from hflash.plants.pretrain_suite import MECH_PRETRAIN_FAMILIES

    assert len(REGISTRY) == 54
    assert len(ALL_PLANTS) == 54
    assert len(list_plants(suite="core_suite")) == 24
    assert len(list_plants(suite="modern_suite")) == 8
    assert len(list_plants(suite="pretrain_suite")) == 16
    assert len(list_plants(suite="contrib_suite")) == 6
    assert len(list_plants(include_contrib=False)) == 48

    dev_mit = list_plants(heldout=False, include_contrib=False)
    heldout_mit = list_plants(heldout=True, include_contrib=False)
    contrib = list_plants(suite="contrib_suite")
    train_plants = list_plants(split="train")
    eval_plants = list_plants(split="eval")
    assert len(train_plants) == 34
    assert len(eval_plants) == 20
    assert len(list_plants(split="eval", include_contrib=False)) == 14
    assert {p.name for p in train_plants} == set(MECH_DEV_FAMILIES) | set(MECH_PRETRAIN_FAMILIES)
    assert {p.name for p in eval_plants} == set(MECH_HELDOUT_FAMILIES) | set(MECH_INDUSTRIAL_FAMILIES)
    assert all(p.scene_kind == "mech" for p in REGISTRY.values())
    assert len(dev_mit) == 34       # 15 core_suite + 3 modern_suite + 16 pretrain_suite training mechanistic scenes
    assert len(heldout_mit) == 14   # 9 core_suite + 5 modern_suite MIT evaluation mechanistic scenes
    assert {p.name for p in dev_mit} == set(MECH_DEV_FAMILIES) | set(MECH_PRETRAIN_FAMILIES)
    assert {p.name for p in heldout_mit} == set(MECH_HELDOUT_FAMILIES)
    assert {p.name for p in contrib} == set(MECH_INDUSTRIAL_FAMILIES)
    assert {p.name for p in dev_mit}.isdisjoint({p.name for p in heldout_mit})
    assert all(p.license == "MIT" for p in list_plants(include_contrib=False))
    assert any(p.name == "fccu" for p in list_plants(tag="thermal_recycle"))
    assert any(p.name == "dc_chiller" for p in list_plants(tag="boundary_parking"))

    with pytest.raises(KeyError):
        get_plant("tep", include_contrib=False)
    assert get_plant("tep", include_contrib=True).suite == "contrib_suite"

    # Verify every registered PlantInfo's static metadata matches the actual compiled Plant
    for name, info in REGISTRY.items():
        assert isinstance(info, PlantInfo)
        p = info.build()
        nmv = sum(w["kind"] == "mv" for w in p.ws)
        ncv = sum(not o.get("dv") for o in p.ys)
        has_trip = any("trip" in o for o in p.ys)
        assert info.nx == p.nx, f"{name}: nx mismatch"
        assert info.nmv == nmv, f"{name}: nmv mismatch"
        assert info.ncv == ncv, f"{name}: ncv mismatch"
        assert info.has_trip == has_trip, f"{name}: has_trip mismatch"

    # Pool caching & split/suite expansion
    p1 = pool(("qtank", "fccu"))
    p2 = pool(("qtank", "fccu"))
    assert p1[0] is p2[0] and p1[1] is p2[1]
    assert len(pool("train")) == 34
    assert len(pool("modern_suite")) == 8
    assert len(pool("pretrain_suite")) == 16


# ==============================================================================
# 3. Prior: all 8 families pass check_operating_point (0 infeasible) + step finite
# ==============================================================================
@pytest.mark.parametrize("family", FAMILIES)
def test_all_8_prior_families_operable_and_step_finite(family: str):
    assert DMAX == 128 and NSEG == 16 and HORIZON == 720
    assert SIZES == {"12x5": (12, 5), "24x10": (24, 10), "48x20": (48, 20)}

    b = build(16, seed=101 + FAMILIES.index(family), dims="12x5", family=family, dtype=torch.float32)
    assert b.dmax == 128 and b.nseg == 16
    assert b.family_id is not None and bool((b.family_id == FAMILIES.index(family)).all())

    # Every single active operating point across all N x NSEG must pass check_operating_point (0 infeasible!)
    segs_cpu = b.meta["segs_cpu"]
    tgts_cpu = b.meta["tgts_cpu"]
    seg_k_cpu = b.seg_k.cpu()
    for e in range(b.nseg):
        active_e = seg_k_cpu[:, e] < 10**8
        if bool(active_e.any()):
            ok_e = check_operating_point(segs_cpu[e], tgts_cpu[e])
            infeasible = active_e & ~ok_e
            assert not bool(infeasible.any()), f"{family} seg {e}: {int(infeasible.sum())} infeasible operating points"

    # Run 40 simulation steps and verify finite outputs, zero NaN, zero blowup
    st = reset(b)
    for k in range(40):
        obs = observe(b, st, k)
        assert set(OBS_KEYS).issubset(set(obs.keys()))
        assert set(obs.keys()).issubset(
            set(OBS_KEYS)
            | {
                "cv_lo_active",
                "cv_hi_active",
                "mv_achieved",
                "mv_prev_achieved",
                "mv_sat",
                "mv_confirmed",
                "mv_ach_known",
                "mv_prev_ach_known",
                "mv_lim_conflict",
                "pair_sign",
            }
        )
        a = torch.zeros(b.n, b.nmv, dtype=b.dtype)
        st, out = step(b, st, a, k)
        assert torch.isfinite(out.loss).all() and torch.isfinite(out.cost).all()
        assert torch.isfinite(st.y).all() and torch.isfinite(st.yt).all()
        assert not bool(out.fail.any())


def test_prior_sizes_and_custom_dims():
    for dims in ("24x10", "48x20", (8, 3)):
        b = build(4, seed=42, dims=dims, family="standard_v2")
        st = reset(b)
        st, out = step(b, st, torch.zeros(b.n, b.nmv), 0)
        assert torch.isfinite(out.loss).all() and not bool(out.fail.any())
        if isinstance(dims, tuple):
            assert (b.ncv, b.nmv) == dims
        else:
            assert (b.ncv, b.nmv) == SIZES[dims]


# ==============================================================================
# 4. Deep family-specific physics & curriculum checks
# ==============================================================================
def test_family0_standard_v2_stock_conservation_and_integrable_zone_closure():
    b = build(24, seed=202, dims="12x5", family="standard_v2", stock_p=1.0, iz_p=1.0, quiet=True, permute_slots=True)
    # Full slot permutation active
    assert b.row_perm is not None and b.mv_perm is not None
    id_r = torch.arange(b.ncv)[None].expand(b.n, -1)
    assert not torch.equal(b.row_perm, id_r)

    # STOCK conservation & integrable zone CVs present with DOF closure n_trk + n_iz == nm
    assert bool((b.c["stock"] > 0).any())
    iz = b.c["iz"] > 0
    assert bool(iz.any()), "expected integrable zone CVs when iz_p=1.0"
    assert bool(((b.c["zon"] > 0) & (b.c["integ"] > 0) & (b.c["trk"] == 0) & (b.c["lam"] == 0))[iz].all())
    n_trk = b.c["trk"].sum(-1)
    n_iz = b.c["iz"].sum(-1)
    assert torch.allclose(n_trk + n_iz, b.c["nm"])

    # Holding steady valve position in calm mode keeps integrable zone levels strictly stationary (zero drift!)
    b64 = build(12, seed=202, dims="12x5", family="standard_v2", stock_p=1.0, iz_p=1.0, quiet=True, permute_slots=False, dtype=torch.float64)
    st = reset(b64, calm=True)
    v0 = st.v.clone()
    for k in range(15):
        st, out = step(b64, st, torch.zeros(b64.n, b64.nmv, dtype=torch.float64), k, calm=True)
    iz64 = b64.c["iz"] > 0
    drift = (st.v - v0).abs()[iz64]
    assert float(drift.max()) < 1e-10, f"integrable zone drifted at steady state: {float(drift.max())}"

    # Band decoupling & display span expansion
    b_wide = build(32, seed=203, dims="12x5", family="standard_v2")
    sband_act = b_wide.c["sband"][b_wide.c["prc"] > 0]
    assert float(sband_act.min()) < 0.01 and float(sband_act.max()) > 0.03
    t0 = b_wide.task(torch.zeros(b_wide.n, dtype=torch.long))
    spans = (t0["phi"] - t0["plo"])[b_wide.c["trk"] > 0]
    assert float(spans.max()) > 1.5


def test_family1_boundary_park_true_limits_displacement_and_switches():
    b = build(24, seed=303, dims="12x5", family="boundary_park", permute_slots=False, dtype=torch.float64)
    t0 = b.task(torch.zeros(b.n, dtype=torch.long))
    # True 0% / 100% hard limits present
    assert bool(((t0["ulo"] == 0.0) | (t0["uhi"] == 1.0)).any())
    # Start-parked episodes have initial u0 deliberately displaced inward off the boundary
    sp = b.meta["start_parked"]
    assert 0.20 <= float(sp.float().mean()) <= 0.85
    un0 = b.start["un"]
    u0 = b.start["u"]
    mvm = b.c["mvm"] > 0
    at_lim = mvm & ((un0 <= t0["ulo"] + 1e-5) | (un0 >= t0["uhi"] - 1e-5))
    assert bool(at_lim[sp].any(1).all()), "start_parked episodes must have a valve parked on ulo/uhi"
    disp = ((u0 - un0).abs() * at_lim.to(u0.dtype)).amax(-1)[sp]
    assert bool((disp >= 0.10).all()), f"start_parked initial valve was not displaced off boundary: {disp.tolist()}"

    # At least 2 parked <-> active transitions across active segments
    segs = b.meta["segs_cpu"]
    tgts = b.meta["tgts_cpu"]
    seg_k = b.seg_k.cpu()
    parked_seq = []
    for e in range(b.nseg):
        okc, infc, _, _ = (None, None, None, None)
        p_e = segs[e]
        t_e = tgts[e]
        is_p = ((p_e["rtgt"] - t_e).abs() * p_e["trk"]).amax(-1) > 1e-7
        # Also detect economic push parked directly on ulo/uhi
        from hflash.plants.prior import solve_steady
        from hflash.core.linear_kernel import valve_flow_inv

        ue_s, _, _ = solve_steady(p_e, t_e)
        un_s = valve_flow_inv(ue_s.clamp_min(0.0), p_e["gam"]) * p_e["mvm"]
        at_b = ((p_e["mvm"] > 0) & ((un_s <= p_e["ulo"] + 1e-4) | (un_s >= p_e["uhi"] - 1e-4))).any(-1)
        parked_seq.append(is_p | at_b)
    P_mat = torch.stack(parked_seq, dim=1)  # (B, nseg)
    switches = torch.zeros(b.n, dtype=torch.long)
    for e in range(1, b.nseg):
        act = seg_k[:, e] < HORIZON
        switches = switches + (act & (P_mat[:, e] != P_mat[:, e - 1])).long()
    assert int(switches.min()) >= 2, f"expected >=2 park<->active transitions per episode, got min={int(switches.min())}: {switches.tolist()}"


def test_family2_strong_nonlinear_curves_and_gain_reversal():
    nl_sub = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    b = build(len(nl_sub), seed=404, dims="12x5", family="strong_nonlinear", family_opts={"nl_subtype": nl_sub}, permute_slots=False, dtype=torch.float64)
    ck = b.c["curve_kind"]
    assert bool((ck == CURVE_ASYMMETRIC_EXP).any())
    assert bool((ck == CURVE_GAIN_REVERSAL).any())
    assert bool((ck == CURVE_PH_SIGMOID).any())

    # Paired MV to any curve_kind == 2 row MUST publish gain_sign == 0!
    paired_ck = (b.c["link"] * ck[:, :, None].to(b.dtype)).sum(1).round().long()
    rev_mvs = (paired_ck == CURVE_GAIN_REVERSAL) & (b.c["mvm"] > 0)
    assert bool(rev_mvs.any())
    assert bool((b.c["psign"][rev_mvs] == 0.0).all()), "gain_reversal MV must publish gain_sign == 0"

    # Verify actual derivative sign flip across fold v* = wb on curve_kind == 2 rows
    p0 = b.params(torch.zeros(b.n, dtype=torch.long))
    rev_rows = ck == CURVE_GAIN_REVERSAL
    wb_r = p0["wb"][rev_rows]
    wa_r = p0["wa"][rev_rows]
    wc_r = p0["wc"][rev_rows]
    ck_r = ck[rev_rows]
    d_lo = output_curve_deriv(wb_r - 0.2, wa_r, ck_r, wb_r, wc_r)
    d_hi = output_curve_deriv(wb_r + 0.2, wa_r, ck_r, wb_r, wc_r)
    assert bool((d_lo * d_hi < 0).all())


def test_family3_long_delay_rhp_deadtime_rhp_and_variable_delay():
    strata = torch.arange(18, dtype=torch.long) % 3
    b = build(18, seed=505, dims="12x5", family="long_delay_rhp", family_opts={"dd_strata": strata}, permute_slots=False, dtype=torch.float64)
    p0 = b.params(torch.zeros(b.n, dtype=torch.long))
    paired_dd = (p0["dead"][:, :, : b.nmv] * b.c["link"]).sum(1)
    mvm = b.c["mvm"] > 0
    dd_vals = paired_dd[mvm]
    assert float(dd_vals.min()) >= 28.0 and float(dd_vals.max()) <= 64.0
    assert float(dd_vals.max()) >= 53.0  # upper stratum [53, 64] reached
    assert float(p0["dead"].max()) <= DMAX

    # Strong RHP zeros present (`c1r` non-zero where `beta > 0`, i.e., `c0r < 0` or `c1r > 1` overshoot/undershoot)
    segs0 = b.meta["segs_cpu"][0]
    assert bool((segs0["beta"] > 0).any()), "expected explicit strong RHP zeros in long_delay_rhp"
    # Variable throughput warp present
    assert bool((b.c["warp"] > 0).any())


def test_family4_grade_transition_ramps_and_drift():
    b = build(12, seed=606, dims="12x5", family="grade_transition", permute_slots=False, dtype=torch.float64)
    assert b.tgt_ramp is not None
    has_tr = b.tgt_ramp > 0
    assert bool(has_tr.any(1).all()), "every grade_transition episode must have reachable target ramp events"
    # Verify synchronized ramp == tgt_ramp on grade events & check_ramp_path PASSES
    segs = b.meta["segs_cpu"]
    tgts = b.meta["tgts_cpu"]
    for e in range(1, b.nseg):
        g_ev = b.kinds[:, e] == 14  # GRADE event code
        if bool(g_ev.any()):
            assert torch.equal(b.ramp[g_ev, e].long(), b.tgt_ramp[g_ev, e])
            ok_rp = check_ramp_path(segs[e - 1], tgts[e - 1], segs[e], tgts[e], b.tgt_ramp[:, e].cpu())
            assert bool(ok_rp[g_ev.cpu()].all()), f"grade_transition seg {e} failed check_ramp_path"


def test_family5_turndown_low_load_and_c_seat():
    b = build(16, seed=707, dims="12x5", family="turndown", permute_slots=False, dtype=torch.float64)
    assert bool((b.c["c_seat"][b.c["mvm"] > 0] >= 0.8).all())
    assert bool((b.c["warp"] == 1.0).all())
    st = reset(b, calm=True)
    # Check low-load phi stretch on episodes that start in turndown
    low_start = (b.start["un"].amax(-1) <= 0.25)
    assert bool(low_start.any())
    assert bool((st.phi[low_start] <= 0.62).all()), f"turndown phi did not stretch: {st.phi[low_start].tolist()}"


def test_family6_periodic_disturbance_and_next_window_phase_continuity():
    b1 = build(8, seed=808, dims="12x5", family="periodic_disturbance", permute_slots=False, dtype=torch.float64)
    assert float(b1.c["per_amp"].abs().max()) > 0.0
    assert float(b1.c["pulse_amp"].abs().max()) > 0.0

    # Roll out window 1 then chain next_window -> verify lossless phase continuity!
    st = reset(b1, calm=True)
    d_hist = []
    for k in range(30):
        st, _ = step(b1, st, torch.zeros(b1.n, b1.nmv, dtype=torch.float64), k, calm=True)
        d_hist.append(st.d.clone())
    d_stack = torch.stack(d_hist, dim=0)
    assert float((d_stack.max(0).values - d_stack.min(0).values).max()) > 1e-3

    b2 = next_window(b1)
    expected_per_ph = torch.remainder(b1.c["per_ph"] + b1.c["per_w"] * HORIZON, 2.0 * math.pi)
    expected_pulse_ph = torch.remainder(b1.c["pulse_ph"] + b1.c["pulse_w"] * HORIZON, 2.0 * math.pi)
    assert torch.allclose(b2.c["per_ph"], expected_per_ph, atol=1e-10)
    assert torch.allclose(b2.c["pulse_ph"], expected_pulse_ph, atol=1e-10)
    st2 = resume(b2, st, calm=True)
    st2, out2 = step(b2, st2, torch.zeros(b2.n, b2.nmv, dtype=torch.float64), 0, calm=True)
    assert torch.isfinite(out2.loss).all()


def test_family7_multi_fault_stress_compound_and_single_mv_guardrail():
    b = build(32, seed=909, dims="12x5", family="multi_fault_stress", permute_slots=False)
    assert b.faults is not None
    assert b.faults.n_slots == F_MAX == 3
    assert bool(b.faults.active.any(1).all())
    # Compound faults (2+ active slots) must be present
    assert bool((b.faults.active.sum(1) >= 2).any())
    # Single-MV guardrail: nm == 1 never gets stick fault!
    single_mv = b.c["nm"] == 1
    if bool(single_mv.any()):
        stick_on_single = b.faults.active[single_mv] & (b.faults.kind[single_mv] == FAULT_STICK)
        assert not bool(stick_on_single.any()), "single-MV plant must not receive stick fault"

    # Also test custom single-MV dims directly
    b1 = build(16, seed=910, dims=(4, 1), family="multi_fault_stress")
    assert b1.faults is not None
    assert not bool((b1.faults.active & (b1.faults.kind == FAULT_STICK)).any())


def test_family8_step_load_shock_pure_unmeasured_and_operable():
    from hflash.plants.prior import LOAD, check_operating_point

    b = build(24, seed=1111, dims="12x5", family="step_load_shock", permute_slots=False, dtype=torch.float64)
    segs = b.meta["segs_cpu"]
    tgts = b.meta["tgts_cpu"]
    # Zero setpoint changes across all active segments!
    for e in range(1, b.nseg):
        act = b.seg_k[:, e].cpu() < HORIZON
        if bool(act.any()):
            assert torch.allclose(tgts[e][act], tgts[0][act], atol=1e-12), f"seg {e} changed setpoint in step_load_shock"
            # All accepted active events are pure unmeasured LOAD shocks (zero ramp); -1 denotes skipped retry
            assert bool(((b.kinds[act, e] == LOAD) | (b.kinds[act, e] == -1)).all()), f"non-LOAD event in step_load_shock: {b.kinds[act, e].tolist()}"
            assert bool((b.ramp[act, e] == 0).all()), "step_load_shock must have pure step (zero ramp)"
            ok_op = check_operating_point(segs[e], tgts[e])
            assert bool(ok_op[act].all()), f"seg {e} failed operability check"

    # At least one genuine unmeasured load jump occurs per episode, with co-directional double-kick present across batch
    has_load_jump = torch.zeros(b.n, dtype=torch.bool)
    has_short_kick = torch.zeros(b.n, dtype=torch.bool)
    for e in range(1, b.nseg):
        act = b.seg_k[:, e].cpu() < HORIZON
        d_diff = (segs[e]["dlev"] - segs[e - 1]["dlev"]).abs().amax(-1)
        has_load_jump |= act & (d_diff > 1e-3)
        if e >= 2:
            gap = b.seg_k[:, e].cpu() - b.seg_k[:, e - 1].cpu()
            has_short_kick |= act & (gap >= 5) & (gap <= 15)
    assert bool(has_load_jump.all()), "every step_load_shock episode must have at least one load jump"
    assert bool(has_short_kick.any()), "expected co-directional short-gap second kick in step_load_shock batch"

    # Verify rollout & next_window continuation stay 100% finite
    st = reset(b, calm=True)
    for k in range(30):
        st, out = step(b, st, torch.zeros(b.n, b.nmv, dtype=torch.float64), k, calm=True)
        assert torch.isfinite(out.loss).all()
    b2 = next_window(b)
    st2 = resume(b2, st, calm=True)
    _, out2 = step(b2, st2, torch.zeros(b2.n, b2.nmv, dtype=torch.float64), 0, calm=True)
    assert torch.isfinite(out2.loss).all()


def test_nodiff_curriculum_mixture_and_standard_mixtures_preserved():
    assert "step_load_shock" in FAMILIES
    assert "nodiff_curriculum" in MIXTURES
    assert abs(sum(MIXTURES["nodiff_curriculum"].values()) - 1.0) < 1e-9
    assert MIXTURES["nodiff_curriculum"]["step_load_shock"] > 0.0
    # Existing mixtures must stay untouched (no step_load_shock injected into frozen v1 mixtures)
    for old in ("core_anchor", "full_curriculum", "hard_frontier", "stress_ftc"):
        assert "step_load_shock" not in MIXTURES[old]
    from hflash.plants.prior import FAMILY_IDS

    b = build(24, seed=1212, dims="12x5", mixture="nodiff_curriculum")
    assert b.family_id is not None and bool((b.family_id == FAMILY_IDS["step_load_shock"]).any())
    st = reset(b)
    _, out = step(b, st, torch.zeros(b.n, b.nmv), 0)
    assert torch.isfinite(out.loss).all()


@pytest.mark.slow
def test_mixtures_and_val_slices_v2():
    for mname in ("core_anchor", "full_curriculum", "hard_frontier", "stress_ftc", "nodiff_curriculum"):
        assert mname in MIXTURES
        b = build(16, seed=1000, dims="12x5", mixture=mname)
        st = reset(b)
        st, out = step(b, st, torch.zeros(b.n, b.nmv), 0)
        assert torch.isfinite(out.loss).all()
        b2 = next_window(b)
        st2 = resume(b2, st)
        st2, out2 = step(b2, st2, torch.zeros(b2.n, b2.nmv), 0)
        assert torch.isfinite(out2.loss).all()

    slices = build_val_slices_v2(seed=2_000_000, n_per_slice=6, n_blind=8)
    assert set(slices.keys()) == set(VAL_SLICES_V2.keys())
    assert slices["blind_pairing"].meta.get("unpaired") is True
    for sname, sb in slices.items():
        st = reset(sb)
        _, out = step(sb, st, torch.zeros(sb.n, sb.nmv), 0)
        assert torch.isfinite(out.loss).all(), f"slice {sname} produced non-finite loss"


# ==============================================================================
# 5. Deterministic pure no_grad forward rollouts on prior-generated batches
# ==============================================================================
@pytest.mark.parametrize("family", ["standard_v2", "strong_nonlinear", "periodic_disturbance"])
def test_prior_batches_run_deterministically_under_no_grad(family: str):
    kw = dict(stock_p=1.0, iz_p=1.0) if family == "standard_v2" else {}
    b = build(
        2,
        seed=4242,
        dims=(6, 2),
        family=family,
        quiet=True,
        permute_slots=True,
        dtype=torch.float64,
        **kw,
    )
    a_seq = torch.tensor(
        [
            [[0.15, -0.10], [-0.12, 0.18]],
            [[-0.08, 0.14], [0.10, -0.15]],
            [[0.12, 0.09], [-0.05, 0.11]],
        ],
        dtype=torch.float64,
    )
    st_a = reset(b, calm=True)
    st_b = reset(b, calm=True)
    for k in range(3):
        st_a, out_a = step(b, st_a, a_seq[k], k=k, calm=True)
        st_b, out_b = step(b, st_b, a_seq[k], k=k, calm=True)
        assert torch.equal(out_a.loss, out_b.loss) and torch.isfinite(out_a.loss).all()
        assert not out_a.loss.requires_grad and not st_a.u.requires_grad


# ==============================================================================
# 6. build_mech across core + modern + contrib suites & freeze_mech / thaw_mech
# ==============================================================================
@pytest.mark.parametrize(
    "plant_name",
    [
        "qtank",
        "ph",
        pytest.param("fccu", marks=pytest.mark.slow),
        "dc_chiller",
        "interacting_tanks",
        "refrig",
        pytest.param("tep", marks=pytest.mark.slow),
    ],
)
def test_build_mech_across_all_three_suites(plant_name: str):
    b = build_mech(2, seed=77, plants=(plant_name,), nseg=4, include_contrib=True)
    st = reset(b)
    ps = extract_physics_state(b, st, 0)
    assert ps.mech_x is not None and bool(ps.is_mech.all())
    for k in range(5):
        obs_n = observe(b, st, k, units="normalized")
        obs_p = observe(b, st, k, units="physical")
        assert set(obs_n.keys()) == set(OBS_KEYS_V3) and set(obs_p.keys()) == set(OBS_KEYS_V3)
        st, out = step(b, st, torch.zeros(b.n, b.nmv, dtype=b.dtype), k)
        assert torch.isfinite(out.loss).all() and not bool(out.fail.any())

    b2 = next_window(b)
    st2 = resume(b2, st)
    st2, out2 = step(b2, st2, torch.zeros(b2.n, b2.nmv, dtype=b2.dtype), 0)
    assert torch.isfinite(out2.loss).all()


@pytest.mark.slow
def test_freeze_mech_and_thaw_mech_size_speed_determinism_and_sha1(tmp_path: pathlib.Path):
    # 64 plants x 8 segments spanning core_suite + modern_suite
    b = build_mech(
        64,
        seed=123,
        plants=("qtank", "vdv", "excstr", "fccu", "dc_chiller", "interacting_tanks", "heat_rxn", "pem_elec"),
        dims="12x5",
        nseg=8,
        dtype=torch.float32,
    )
    archive = tmp_path / "mech_64x8.npz"
    freeze_mech(b, archive)

    size_mb = archive.stat().st_size / (1024.0 * 1024.0)
    assert size_mb < 1.5, f"frozen 64x8 mech archive exceeded 1.5 MB: {size_mb:.3f} MB"

    t0 = time.perf_counter()
    b_a = thaw_mech(archive, device="cpu")
    dt_load = time.perf_counter() - t0
    b_b = thaw_mech(archive, device="cpu")
    assert dt_load < 1.0, f"thaw_mech took {dt_load:.3f}s (>= 1.0s)"
    assert isinstance(b_a, type(b)) and isinstance(b_b, type(b))

    # Bit-for-bit deterministic rollout between two independent thaws AND original batch
    st0, sta, stb = reset(b), reset(b_a), reset(b_b)
    act = torch.linspace(-0.2, 0.2, b.n * b.nmv, dtype=torch.float32).reshape(b.n, b.nmv)
    for k in range(6):
        st0, out0 = step(b, st0, act, k)
        sta, outa = step(b_a, sta, act, k)
        stb, outb = step(b_b, stb, act, k)
        assert torch.equal(sta.y, stb.y) and torch.equal(outa.loss, outb.loss)
        assert torch.equal(st0.y, sta.y) and torch.equal(out0.loss, outa.loss)

    # Corrupted SHA-1 fingerprint MUST fail loud with ValueError
    bad_archive = tmp_path / "mech_bad_sha1.npz"
    with np.load(archive, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    hdr = json.loads(data["__header__"].tobytes().decode("utf-8"))
    first_plant = next(iter(hdr["plant_fingerprints"]))
    hdr["plant_fingerprints"][first_plant] = "0" * 40
    data["__header__"] = np.frombuffer(json.dumps(hdr, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(bad_archive, **data)
    with pytest.raises(ValueError, match="SHA-1 mismatch"):
        thaw_mech(bad_archive)


# ==============================================================================
# 7. Two-layer hflash/envs/: make, make_vec(tensors=True)+resume_next_window, wrappers
# ==============================================================================
@pytest.mark.parametrize(
    "env_id",
    [
        "QTank-v1",
        "ColumnA-v1",
        "FCCU-v1",
        "DCChiller-v1",
        "PEMElectrolyzer-v1",
        "HeatRxn-v1",
        "Headbox-v1",
        "FedBatchBio-v1",
        "MultiDelayCol-v1",
        "InteractingTanks-v1",
        "BSM1-v1",
        "TEP-v1",
        "fccu",
        "column",
    ],
)
def test_single_env_aliases_and_physical_vs_normalized(env_id: str):
    env_p = make(env_id, units="physical", seed=11, nseg=3)
    obs_p, info_p = env_p.reset()
    assert set(obs_p.keys()) == set(OBS_KEYS_V3)
    assert env_p.observation_space.contains(obs_p)
    a = np.zeros(env_p.action_space.shape, dtype=np.float32)
    obs_p2, rew_p, term_p, trunc_p, info_p2 = env_p.step(a)
    assert math.isfinite(rew_p) and isinstance(term_p, bool) and isinstance(trunc_p, bool)
    assert set(obs_p2.keys()) == set(OBS_KEYS_V3)
    assert env_p.observation_space.contains(obs_p2)

    # Check physical vs normalized units actually differ cleanly for QTank-v1 (cm/V vs dimensionless [-1, 1])
    if env_id == "QTank-v1":
        env_n = make("QTank-v1", units="normalized", seed=11, nseg=3)
        obs_n, _ = env_n.reset()
        assert np.allclose(obs_n["mv_lo"], -1.0) and np.allclose(obs_n["mv_hi"], 1.0)
        assert float(obs_p["cv_value"].max()) > 2.0  # physical tank height in cm (> 2 cm)
        assert float(obs_p["mv_hi"].max()) > 2.0     # physical pump voltage (> 2 V)

    assert len(ENV_ALIASES) == 48


@pytest.mark.slow
def test_make_all_38_registered_plants_reset_and_step_zero_crash():
    """Regression guard for P0-1: all 38 registered plants (including nd=0,nq=0 qtank/bio) reset and step cleanly."""
    # Exact default-arg reproducers for nd=0, nq=0 plants (full nseg=16 exercises constrained excursions)
    expected_env_keys = set(OBS_KEYS_V3)
    for zero_load_id in ("QTank-v1", "bio"):
        env0 = make(zero_load_id, seed=0)
        obs0, _ = env0.reset()
        assert set(obs0.keys()) == expected_env_keys
        a0 = np.zeros(env0.nmv, dtype=np.float32)
        for _ in range(3):
            obs0, rew0, _, _, _ = env0.step(a0)
            assert math.isfinite(rew0) and np.all(np.isfinite(obs0["cv_value"]))

    # Sweep ALL 38 registered plants across core_suite, modern_suite, and contrib_suite
    for name in REGISTRY:
        env = make(name, seed=0, nseg=2)
        obs, _ = env.reset()
        assert set(obs.keys()) == expected_env_keys, f"{name}: bad obs keys"
        assert np.all(np.isfinite(obs["cv_value"])), f"{name}: non-finite initial cv_value"
        a = np.zeros(env.nmv, dtype=np.float32)
        for _ in range(3):
            obs, rew, _, _, _ = env.step(a)
            assert math.isfinite(rew), f"{name}: non-finite reward"
            assert np.all(np.isfinite(obs["cv_value"])), f"{name}: non-finite cv_value"


def test_observe_and_public_runner_physical_units_true_engineering_scale():
    """Regression guard for P0-3: hflash.observe(..., units='physical') and PublicRunner(units='physical')
    apply phys_map cleanly (with and without slot permutations) on mechanistic plants."""
    from hflash.bench.runner import PublicRunner
    from hflash.control.baselines import StaticMPC
    from hflash.envs.single_env import observe_with_units

    for pname, min_cv_phys in (("fccu", 900.0), ("qtank", 2.0)):
        for perm in (False, True):
            b = build_mech(2, seed=21, plants=(pname,), dims="compact", nseg=2, permute_slots=perm)
            st = reset(b)
            obs_p = observe(b, st, 0, units="physical")
            obs_alias = observe_with_units(b, st, 0, units="physical")
            for key in OBS_KEYS:
                assert torch.equal(obs_p[key], obs_alias[key]), f"{pname} perm={perm}: observe vs alias mismatch on {key}"
            assert float(obs_p["cv_value"].max()) > min_cv_phys, (
                f"{pname} perm={perm}: expected engineering units > {min_cv_phys}, got max={float(obs_p['cv_value'].max())}"
            )

        # Verify PublicRunner(units='physical') delivers real engineering units to ctl.act(obs)
        b_run = build_mech(2, seed=22, plants=(pname,), dims="compact", nseg=2, permute_slots=True)
        seen_max: list[float] = []

        class _SpyHold:
            PRIVILEGED = False

            def reset(self, spec):
                assert spec.units == "physical"

            def act(self, obs):
                seen_max.append(float(obs["cv_value"].max().item()))
                return torch.zeros_like(obs["mv_pos"])

        res_spy = PublicRunner(units="physical").run([b_run], _SpyHold(), steps=4)
        assert res_spy.safe_pct == 100.0
        assert max(seen_max) > min_cv_phys

        # StaticMPC must achieve identical losses under physical vs normalized units
        res_n = PublicRunner(units="normalized").run([b_run], StaticMPC.from_batch(b_run, horizon=20), steps=8)
        res_p = PublicRunner(units="physical").run([b_run], StaticMPC.from_batch(b_run, horizon=20), steps=8)
        assert torch.allclose(res_n.unit_losses, res_p.unit_losses, atol=1e-4, rtol=1e-4)


def test_vec_env_batched_tensors_and_resume_next_window():
    env = make_vec("nodiff_curriculum", num_envs=4, seed=55, device="cpu", tensors=True, obs_mode="dict", reward_mode="huber")
    obs, _ = env.reset()
    assert isinstance(obs["cv_value"], torch.Tensor) and not obs["cv_value"].requires_grad

    a0 = torch.zeros(4, env.nmv, dtype=torch.float32)
    obs1, r0, term0, trunc0, info0 = env.step(a0)
    assert isinstance(r0, torch.Tensor) and torch.isfinite(r0).all() and not r0.requires_grad
    ps = env.physics_state()
    assert ps.delay_buffer.shape[0] == 4 and not ps.delay_buffer.requires_grad

    # Seamless multi-window continuation on the exact same plants
    obs_w1, win_info = env.resume_next_window()
    assert win_info["window"] == 1
    assert set(obs_w1.keys()) == set(OBS_KEYS_V3)
    _, r1, _, _, _ = env.step(a0)
    assert torch.isfinite(r1).all()

    # Also test mechanistic VecEnv with zero-copy PyTorch tensors
    venv_m = make_vec("QTank-v1", num_envs=2, seed=7, tensors=True, nseg=3)
    venv_m.reset()
    am = torch.zeros(2, venv_m.nmv, dtype=torch.float32)
    _, rm, _, _, _ = venv_m.step(am)
    assert isinstance(rm, torch.Tensor) and torch.isfinite(rm).all() and not rm.requires_grad


def test_all_five_wrappers():
    # 1. FlatObsWrapper (inherits locked obs_version; v1 keeps exact 26-key frozen layout, v3 preserves all 34 keys)
    base_v1 = make("QTank-v1", units="normalized", seed=12, nseg=3, obs_version="v1")
    w_flat_v1 = FlatObsWrapper(base_v1)
    fobs_v1, _ = w_flat_v1.reset()
    assert fobs_v1.shape == (flat_obs_dim(base_v1.ncv, base_v1.nmv, obs_version="v1"),)
    assert w_flat_v1.observation_space.contains(fobs_v1)
    assert set(w_flat_v1.feature_slices.keys()) == set(OBS_KEYS)

    base = make("QTank-v1", units="normalized", seed=12, nseg=3)
    w_flat = FlatObsWrapper(base)
    fobs, _ = w_flat.reset()
    assert fobs.shape == (flat_obs_dim(base.ncv, base.nmv, obs_version="v3"),)
    assert w_flat.observation_space.contains(fobs)
    assert set(w_flat.feature_slices.keys()) == set(OBS_KEYS_V3)
    fobs2, _, _, _, _ = w_flat.step(np.zeros(base.nmv, dtype=np.float32))
    assert fobs2.shape == fobs.shape

    # 2. DirectActingWrapper (flips negative gain_sign to +1 and negates action cleanly)
    venv = make_vec("standard_v2", num_envs=4, seed=19, tensors=True)
    w_da = DirectActingWrapper(venv)
    obs_da, _ = w_da.reset()
    assert bool((obs_da["gain_sign"] >= 0).all())
    a_da = torch.full((4, venv.nmv), 0.25)
    obs_da2, r_da, _, _, _ = w_da.step(a_da)
    assert bool((obs_da2["gain_sign"] >= 0).all()) and torch.isfinite(r_da).all()

    # 3. BlindPairingWrapper
    w_bp = BlindPairingWrapper(make("QTank-v1", units="normalized", seed=12, nseg=3))
    obs_bp, _ = w_bp.reset()
    assert np.all(obs_bp["pairing"] == 0.0) and np.all(obs_bp["gain_sign"] == 0.0)
    obs_bp2, _, _, _, _ = w_bp.step(np.zeros(w_bp.nmv, dtype=np.float32))
    assert np.all(obs_bp2["pairing"] == 0.0) and np.all(obs_bp2["gain_sign"] == 0.0)

    # 4. FaultWrapper (declarative FaultSpec attached on reset)
    def make_bad_fault(batch):
        return FaultSpec.from_single(batch_size=batch.n, ncv=batch.ncv, nmv=batch.nmv, kind="bad", k0=1, dur=10, row_idx=0)

    w_flt = FaultWrapper(make("standard_v2", units="normalized", seed=15, permute_slots=False), make_bad_fault)
    w_flt.reset()
    w_flt.step(np.zeros(w_flt.nmv, dtype=np.float32))  # k=0
    obs_f, _, _, _, _ = w_flt.step(np.zeros(w_flt.nmv, dtype=np.float32))  # k=1 -> row 0 bad
    assert float(obs_f["cv_known"][0]) == 0.0

    # 5. ActionSmoothWrapper (exponential + delta clamp)
    venv2 = make_vec("standard_v2", num_envs=2, seed=21, tensors=True)
    w_sm = ActionSmoothWrapper(venv2, alpha=0.5, max_delta=0.4)
    w_sm.reset()
    a_sm = torch.ones(2, venv2.nmv)
    _, r_sm, _, _, _ = w_sm.step(a_sm)
    assert torch.isfinite(r_sm).all()


def test_pr3_realism_families_and_builder_speedups():
    from hflash.bench.suites import MECH_INDUSTRIAL_DRIFT_VALVES
    from hflash.plants.mech_builder import next_mech_window
    from hflash.plants.prior import Menu

    # 1. All 4 new industrial physics families + universal_v3 mixture build cleanly and roll out finite
    for fam in ("ill_conditioned_rga", "split_range_cascade", "async_lab_fouling", "safety_trip_unstable"):
        b = build(6, seed=901, dims="12x5", family=fam, device="cpu", dtype=torch.float32)
        st = reset(b)
        a = torch.zeros(6, 5)
        for kk in range(5):
            st, out = step(b, st, a, kk)
            assert torch.isfinite(out.loss).all() and torch.isfinite(st.y).all()
        if fam == "async_lab_fouling":
            assert bool((b.c["an_T"] > 0).any(-1).all()), "async_lab_fouling must have >=1 analyzer row per episode"
            assert b.faults is not None and bool(b.faults.active.any())
        if fam == "safety_trip_unstable":
            assert bool((b.c["lam"] > 0).any(-1).all()), "safety_trip_unstable must include positive-feedback unstable modes"

    b_u3 = build(13, seed=902, dims="12x5", mixture="universal_v3", device="cpu", dtype=torch.float32)
    assert b_u3.n == 13
    # Continuation window k_first must NOT collapse to 0 when seg_k[:, s0+1] > 0
    b_w2 = next_window(b_u3)
    assert bool((b_w2.k_first >= 0).all()) and bool((b_w2.k_first > 0).any())

    # 2. excstr exposes its trip-protected temperature output `T` as a visible zone CV
    b_ex = build_mech(2, seed=903, plants=("excstr",), dims="compact", canonical_order=True, permute_slots=False)
    assert "T" in b_ex.row_names, f"excstr trip output T must be exposed in row_names, got {b_ex.row_names}"

    # 3. heavy_drift q_anchor preserved continuously across next_mech_window + fast_train builds cleanly
    menu_drift = Menu(rate=(1.0, 0.6, 1.0, 1.4, 0.5), heavy=1.0, shift=1.0)
    bm0 = build_mech(
        2,
        seed=904,
        plants=("qtank",),
        dims="12x5",
        menu=menu_drift,
        valve_cfg=dict(MECH_INDUSTRIAL_DRIFT_VALVES),
        faults_prob=0.5,
        periodic_disturbance=True,
        fast_train=True,
    )
    bm1 = next_mech_window(bm0)
    assert torch.allclose(bm0.c["q_anchor"], bm1.c["q_anchor"]), "q_anchor must stay continuous across windows!"
    assert torch.allclose(bm0.c["u_anchor"], bm1.c["u_anchor"]), "u_anchor must stay continuous across windows!"
    assert bool((bm1.k_first > 0).any()), "next_mech_window k_first must use seg_k[:, s0+1]!"


def test_issue_520_locked_obs_versions_peer_invariance_flat_roundtrip_and_capabilities():
    """#520: obs_version locks DictSpace, observe(), and flat layout across solo/mixed, normal/conflict,
    limit-activation, terminal, and post-reset ticks with zero peer dependence and explicit capabilities."""
    from hflash.envs.wrappers import flatten_obs, unflatten_obs

    # 1. ordinary & constraint_conflict_cascade x solo (n=1) & vec (n=4) x v1/v2/v3 -> contains() ALWAYS True!
    for ver, exp_keys in (("v1", OBS_KEYS), ("v2", OBS_KEYS_V2), ("v3", OBS_KEYS_V3)):
        for fam in ("standard_v2", "constraint_conflict_cascade"):
            for n in (1, 4):
                vector = n > 1
                env = (
                    make_vec(fam, num_envs=n, seed=2, dims=(12, 5), device="cpu", units="normalized", tensors=False, obs_version=ver)
                    if vector
                    else make(fam, seed=2, dims=(12, 5), device="cpu", units="normalized", obs_version=ver)
                )
                obs, info = env.reset()
                assert info["obs_version"] == ver
                assert set(env.observation_space.spaces.keys()) == set(exp_keys)
                assert set(obs.keys()) == set(exp_keys)
                assert env.observation_space.contains(obs)

                a0 = np.zeros((n, 5) if vector else (5,), np.float32)
                for _ in range(4):
                    obs_s, _, _, _, _ = env.step(a0)
                    assert set(obs_s.keys()) == set(exp_keys)
                    assert env.observation_space.contains(obs_s)

                # Trigger terminal tick with NaN action & verify post-reset preserves identical contract
                a_nan = np.full_like(a0, np.nan)
                obs_term, _, term, _, _ = env.step(a_nan)
                assert bool(np.all(term))
                assert set(obs_term.keys()) == set(exp_keys)
                assert env.observation_space.contains(obs_term)
                obs_re, _ = env.reset()
                assert set(obs_re.keys()) == set(exp_keys)
                assert env.observation_space.contains(obs_re)

    # 2. First limit-conflict tick (`k == cap.k0` with `narrow_lim=True`) preserves exact locked 34 keys!
    b_conf = build(4, seed=2, family="constraint_conflict_cascade", dims=(12, 5), device="cpu")
    assert b_conf.cap is not None
    b_conf.cap.narrow_lim[:] = True
    b_conf.cap.expose_obs[:] = True
    b_conf.cap.k0[:, 0] = 2
    b_conf.cap.cap_lo[:, 0] = 0.85
    b_conf.cap.cap_hi[:, 0] = 0.90
    env_conf = make_vec(b_conf, device="cpu", tensors=False, obs_version="v3")
    o0, _ = env_conf.reset()
    assert env_conf.observation_space.contains(o0)
    for _ in range(4):
        ok, _, _, _, _ = env_conf.step(np.zeros((4, 5), np.float32))
        assert set(ok.keys()) == set(OBS_KEYS_V3) and env_conf.observation_space.contains(ok)

    # 3. Solo vs mixed batch invariance: unexposed unit gets identical 34 keys & values regardless of peers!
    checked_peer = False
    for sd in (2, 1, 3, 4, 5):
        bm = build(8, seed=sd, family="constraint_conflict_cascade", dims=(12, 5), device="cpu")
        if bm.cap is None or bool(bm.cap.expose_obs.all()) or not bool(bm.cap.expose_obs.any()):
            continue
        ix = int((~bm.cap.expose_obs).nonzero()[0].item())
        solo = bm.select_units(torch.tensor([ix]))
        x_mix = observe(bm, reset(bm), 0, obs_version="v3")
        y_solo = observe(solo, reset(solo), 0, obs_version="v3")
        assert set(x_mix.keys()) == set(y_solo.keys()) == set(OBS_KEYS_V3)
        assert float(x_mix["mv_ach_known"][ix].sum().item()) == 0.0
        for k in OBS_KEYS_V3:
            assert torch.equal(x_mix[k][ix], y_solo[k][0]), f"solo vs mixed mismatch on {k}"
        checked_peer = True
        break
    assert checked_peer

    # 4. Frozen v1 flat width (12x5 == 293) vs v3 lossless flatten_obs / unflatten_obs roundtrip
    assert flat_obs_dim(12, 5) == 293
    assert flat_obs_dim(12, 5, obs_version="v1") == 293
    assert flat_obs_dim(12, 5, obs_version="v3") == 18 * 12 + 14 * 5 + 12 * 5 + 1
    obs_rt = observe(b_conf, reset(b_conf), 2, obs_version="v3")
    flat_v3, slices_v3 = flatten_obs(obs_rt, batched=True, obs_version="v3")
    assert set(slices_v3.keys()) == set(OBS_KEYS_V3)
    restored = unflatten_obs(flat_v3, 12, 5, obs_version="v3", batched=True)
    for k in OBS_KEYS_V3:
        assert torch.allclose(restored[k], obs_rt[k].float(), atol=0.0, rtol=0.0), f"v3 roundtrip drift on {k}"

    # 5. Capability requirement fails loud instead of silently downgrading on v1/v2
    with pytest.raises(ValueError, match="lacks required capabilities"):
        make("constraint_conflict_cascade", obs_version="v1", require_capabilities=("mv_feedback",))
    with pytest.raises(ValueError, match="lacks required capabilities"):
        make_vec("constraint_conflict_cascade", num_envs=2, obs_version="v2", require_capabilities=("mv_feedback",))
    ok_env = make("constraint_conflict_cascade", obs_version="v3", require_capabilities=("bound_active", "mv_feedback", "mv_lim_conflict"))
    assert ok_env.obs_capabilities == {"bound_active": True, "mv_feedback": True, "mv_lim_conflict": True}


def test_issue_521_strict_mixture_validation_and_mechanism_realization():
    """#521: reject unknown/typo/negative/NaN/zero-sum mixture weights everywhere and separate
    requested family counts from actually realized mechanism counts (degenerate vs scheduled)."""
    from hflash.core.rng import Rng
    from hflash.plants import summarize_mechanism_funnel, validate_mixture

    # 1. Strict mixture rejection (typo, negative, NaN, inf, bool, empty, zero-sum)
    for bad_mix in (
        {"standard_v2": 0.01, "long_delay_rph": 0.99},
        {"standard_v2": 2.0, "long_delay_rhp": -1.0},
        {"standard_v2": float("nan")},
        {"standard_v2": float("inf")},
        {"standard_v2": True},
        {},
        {"standard_v2": 0.0},
        "nonexistent_mixture_name",
    ):
        with pytest.raises((ValueError, TypeError)):
            validate_mixture(bad_mix)
        with pytest.raises((ValueError, TypeError)):
            build(4, seed=41, mixture=bad_mix, dims=(12, 5), device="cpu")

    # Rng.cat itself also rejects negative / non-finite / zero-sum weights
    rng = Rng(7)
    with pytest.raises(ValueError):
        rng.cat(4, [2.0, -1.0])
    with pytest.raises(ValueError):
        rng.cat(4, [0.0, 0.0])

    # 2. Valid mixture succeeds and logs raw + normalized weights
    b_ok = build(16, seed=41, mixture={"standard_v2": 0.01, "long_delay_rhp": 0.99}, dims=(12, 5), device="cpu")
    assert b_ok.meta["recipe"]["raw_weights"] == {"standard_v2": 0.01, "long_delay_rhp": 0.99}
    assert math.isclose(b_ok.meta["recipe"]["normalized_weights"]["long_delay_rhp"], 0.99, rel_tol=1e-9)

    # 3. Realized mechanism accounting on constraint_conflict_cascade across (4,1), (4,2), (12,5)
    b41 = build(16, seed=41, mixture={"constraint_conflict_cascade": 1.0}, dims=(4, 1), device="cpu")
    m41 = b41.meta["mechanism_summary"]["mechanisms"]["inner_loop_cap"]
    assert m41["requested"] == 16 and m41["scheduled"] == 0 and m41["degenerate"] == 16
    assert m41["degenerate_reasons"].get("nmv_lt_2") == 16
    with pytest.raises(ValueError, match="dims >="):
        build(16, seed=41, mixture={"constraint_conflict_cascade": 1.0}, dims=(4, 1), device="cpu", require_mechanisms=True)

    b42 = build(16, seed=41, mixture={"constraint_conflict_cascade": 1.0}, dims=(4, 2), device="cpu")
    m42 = b42.meta["mechanism_summary"]["mechanisms"]["inner_loop_cap"]
    assert m42["requested"] == 16 and 0 < m42["scheduled"] < 16 and m42["degenerate"] == 16 - m42["scheduled"]
    with pytest.raises(ValueError, match="require_mechanisms=True rejected degenerate"):
        build(16, seed=41, mixture={"constraint_conflict_cascade": 1.0}, dims=(4, 2), device="cpu", require_mechanisms=True)

    b125 = build(16, seed=41, mixture={"constraint_conflict_cascade": 1.0}, dims=(12, 5), device="cpu", require_mechanisms=True)
    m125 = b125.meta["mechanism_summary"]["mechanisms"]["inner_loop_cap"]
    assert m125["requested"] == 16 and m125["scheduled"] == 16 and m125["degenerate"] == 0

    funnel = summarize_mechanism_funnel(
        b42,
        triggered_mask=torch.ones(16, dtype=torch.bool),
        scored_mask=torch.ones(16, dtype=torch.bool),
    )
    assert funnel["funnel_inner_loop_cap"]["mechanism_present"] == m42["scheduled"]
    assert funnel["funnel_inner_loop_cap"]["degenerate"] == m42["degenerate"]
    assert funnel["funnel_inner_loop_cap"]["triggered"] == m42["scheduled"]

