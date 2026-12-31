"""Regression tests for Hflash reachability, interlock audit, CPU pow determinism & pure-control mode (#792, #793, #795, #796, #807)."""
from __future__ import annotations

import ast
from copy import deepcopy
import pathlib
import re
from types import SimpleNamespace

import pytest
import torch

import hflash
from hflash.bench.audit import (
    InterlockAuditAccumulator,
    audit_unstable_reachability,
    compute_interlock_audit,
)
from hflash.bench.replay import export_replay
from hflash.bench.runner import PublicRunner
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset, step
from hflash.plants import (
    F_PURE_SPEC,
    PhysicalField,
    PureControlArena,
    legacy_score_basis,
    make_pure_control_arena,
    next_window,
    prior,
)
from hflash.plants.compositional import (
    COMPOSITIONAL_CLASSES,
    ParallelUtilityNetwork,
    QualityInventoryNet,
)


# ===========================================================================
# Issue #792: Interlock audit vs one-sided work orders & replay attribution
# ===========================================================================
def test_792_interlock_audit_distinguishes_disabled_side_trips_and_replay() -> None:
    """Post-eval interlock audit & replay report exact row, direction, work-order side, viol, cv_known & margin."""
    torch.set_num_threads(1)
    b = prior.build(
        96,
        seed=402151164,
        dims="12x5",
        permute_slots=False,
        mixture={"safety_trip_unstable": 1.0},
    )
    res = PublicRunner(
        units="physical",
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
        include_cv_limit_semantics=True,
    ).run([b], Hold(), steps=360)

    aud = res.interlock_audit
    assert aud is not None
    assert aud["zero_leakage_preserved"] is True
    assert aud["n_units"] == 96
    assert aud["n_tripped_units"] > 0
    assert (
        aud["n_first_trip_work_order_side"]
        + aud["n_first_trip_independent_interlock"]
        + aud["n_first_trip_mechanistic"]
        == aud["n_tripped_units"]
    )
    assert aud["n_first_trip_independent_interlock"] >= 1
    assert aud["n_first_trip_silent_known_zone"] >= 1

    # Verify per-unit record on a silent-side known zone trip (including unit 56, row 2 from #792)
    by_unit = {rec["unit"]: rec for rec in aud["first_trips"]}
    assert 56 in by_unit
    rec56 = by_unit[56]
    assert rec56["source"] == "synthetic"
    assert rec56["classification"] == "independent_interlock_trip"
    assert rec56["primary_row"] == 2
    assert rec56["primary_direction"] == "hi"
    assert rec56["primary_role"] == "zone"
    assert rec56["has_work_order_on_side"] is False
    assert rec56["ever_had_work_order_on_side"] is False
    assert rec56["work_order_viol"] == 0.0
    assert rec56["work_order_violated"] is False
    assert rec56["cv_known"] is True
    assert rec56["interlock_margin"] < 0.0

    # Verify compute_interlock_audit helper matches runner audit
    aud2 = compute_interlock_audit(
        b,
        Hold(),
        steps=360,
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
    )
    assert aud2["n_tripped_units"] == aud["n_tripped_units"]
    assert aud2["n_first_trip_independent_interlock"] == aud["n_first_trip_independent_interlock"]

    # Verify replay export exposes first_trip attribution and per-step trip_dir + viol
    rep = export_replay(b, {"Hold": Hold()}, index=56, steps=60)
    ctrl_rep = rep["controllers"]["Hold"]
    assert ctrl_rep["tripped"] is True
    ft = ctrl_rep["first_trip"]
    assert ft is not None
    assert ft["unit"] == 56
    assert ft["classification"] == "independent_interlock_trip"
    assert ft["primary_row"] == 2
    assert ft["primary_direction"] == "hi"
    assert ft["work_order_viol"] == 0.0
    assert len(ctrl_rep["trip_dir"]) == 60
    assert len(ctrl_rep["viol"]) == 60
    k_trip = ft["k"]
    assert ctrl_rep["trip_dir"][k_trip][2] == "hi"
    assert ctrl_rep["viol"][k_trip][2] == 0.0


def test_792_interlock_audit_permuted_slots_and_active_work_order_mode() -> None:
    """Slot permutation maps primary_public_slot accurately; active_work_order eliminates silent disabled-side trips."""
    torch.set_num_threads(1)

    # 1) Permuted slots: verify canonical row -> public slot mapping matches obs cv_lo_active/cv_hi_active
    b_perm = prior.build(
        32,
        seed=402151164,
        dims="12x5",
        permute_slots=True,
        mixture={"safety_trip_unstable": 1.0},
    )
    res_p = PublicRunner(
        units="physical",
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
        include_cv_limit_semantics=True,
    ).run([b_perm], Hold(), steps=180)
    aud_p = res_p.interlock_audit
    assert aud_p is not None and aud_p["n_tripped_units"] > 0
    for rec in aud_p["first_trips"]:
        if rec["source"] != "synthetic":
            continue
        ui = rec["unit"]
        can_r = rec["primary_row"]
        pub_s = rec["primary_public_slot"]
        assert b_perm.row_perm is not None
        assert int(b_perm.row_perm[ui, pub_s].item()) == can_r

    # 2) Opt-in interlock_sides="active_work_order": zero independent disabled-side zone trips + preserved in next_window
    b_wo = prior.build(
        96,
        seed=402151164,
        dims="12x5",
        permute_slots=False,
        mixture={"safety_trip_unstable": 1.0},
        interlock_sides="active_work_order",
    )
    aud_wo = compute_interlock_audit(
        b_wo,
        Hold(),
        steps=360,
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
    )
    assert aud_wo["n_first_trip_independent_interlock"] == 0
    assert aud_wo["n_first_trip_silent_known_zone"] == 0
    assert aud_wo["n_tripped_units"] == aud_wo["n_first_trip_work_order_side"]

    # next_window preserves interlock_sides="active_work_order"
    b_wo_next = next_window(b_wo)
    zon_m = b_wo_next.c["zon"] > 0
    t_all = [b_wo_next.task(torch.full((b_wo_next.n,), s, dtype=torch.long)) for s in range(b_wo_next.nseg)]
    fin_lo = torch.stack([tk["lo"] for tk in t_all], dim=0).amin(dim=0) > -1e4
    fin_hi = torch.stack([tk["hi"] for tk in t_all], dim=0).amax(dim=0) < 1e4
    assert bool(torch.isinf(b_wo_next.c["trip_lo"][zon_m & (~fin_lo)]).all().item())
    assert bool(torch.isinf(b_wo_next.c["trip_hi"][zon_m & (~fin_hi)]).all().item())

    with pytest.raises(ValueError, match="interlock_sides"):
        prior.build(4, seed=1, dims="12x5", family="safety_trip_unstable", interlock_sides="invalid")


# ===========================================================================
# Issue #793: safety_trip_unstable dynamic recoverability & reachability audit
# ===========================================================================
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_793_safety_trip_unstable_siso_dynamically_recoverable(dtype: torch.dtype) -> None:
    """Generated safety_trip_unstable SISO episodes (incl. #793 seed 739503011 unit 205) are dynamically recoverable."""
    torch.set_num_threads(1)
    b = prior.build(
        256,
        seed=739503011,
        dims=(1, 1, 1, 0),
        mixture={"safety_trip_unstable": 1.0},
        permute_slots=False,
        dtype=dtype,
    )
    rep = audit_unstable_reachability(b, horizon=60)
    assert rep["n_unstable_units"] == 256
    assert rep["n_checked_linear"] > 0
    assert rep["n_steady_gain_sufficient"] == 256
    assert rep["n_provably_unrecoverable"] == 0, f"Found unrecoverable units: {rep['unrecoverable_units']}"

    # Explicitly confirm unit 205 now survives >= 60 ticks under simple position-to-velocity PD feedback
    p0 = b.params(b.seg_at(0), 0)
    assert float(p0["p1r"][205, 0, 0].item()) <= -0.15 + 1e-6
    assert float(p0["p2r"][205, 0, 0].item()) <= -0.225 + 1e-6
    b205 = b.select_units([205])
    st = reset(b205)
    vc = float(b205.c["vc"][0, 0].item())
    un = float(b205.start["un"][0, 0].item())
    slew = float(b205.c["slew"][0, 0].item())
    sgn_k = 1.0 if float(p0["K"][205, 0, 0].item()) > 0.0 else -1.0
    prev_err = float(vc - st.v[0, 0].item())
    for k in range(60):
        err = float(vc - st.v[0, 0].item())
        d_err = err - prev_err
        prev_err = err
        u_des = max(0.05, min(0.95, un + sgn_k * (1.2 * err + 6.0 * d_err)))
        cmd = max(-1.0, min(1.0, (u_des - float(st.u[0, 0].item())) / max(slew, 1e-6)))
        st, out = step(b205, st, torch.tensor([[cmd]], dtype=dtype), k)
        assert not bool(out.trip[0].item()), f"Unit 205 tripped at k={k}, v={st.v[0, 0].item():.4f}"
        assert not bool(out.fail[0].item())


def test_793_reachability_audit_certifies_frozen_unrecoverable_counterexample() -> None:
    """audit_unstable_reachability distinguishes steady-state gain sufficiency from dynamic unrecoverability."""
    torch.set_num_threads(1)
    b = prior.build(
        256,
        seed=739503011,
        dims=(1, 1, 1, 0),
        mixture={"safety_trip_unstable": 1.0},
        permute_slots=False,
        dtype=torch.float64,
    ).select_units([205])

    # Re-inject the frozen slow-pole counterexample parameters from #793 (tau1=tau2=349.3 ticks)
    P_mut = b.P.clone()
    for fld, val in (
        ("p1r", -0.0028630783781409264),
        ("p1i", 0.006020566914230585),
        ("p2r", -0.0028630783781409264),
        ("p2i", -0.006020566914230585),
        ("c0r", 0.5),
        ("c0i", -0.2377748191356659),
        ("c1r", 0.5),
        ("c1i", 0.2377748191356659),
    ):
        a_i, b_i, shp = b.lay[fld]
        P_mut[:, :, a_i:b_i].reshape(1, b.nseg, *shp)[:, :, 0, 0] = val
    b.P = P_mut

    rep = audit_unstable_reachability(b, horizon=60)
    assert rep["n_provably_unrecoverable"] == 1
    assert rep["unrecoverable_units"] == [0]
    u0 = rep["unit_reports"][0]
    assert u0["steady_state_gain_sufficient"] is True
    assert u0["dynamic_convolution_checked"] is True
    assert u0["provably_unrecoverable"] is True
    cert = u0["certificate"]
    assert cert is not None
    assert cert["first_impossible_k"] == 43
    assert cert["side"] == "hi"
    assert cert["v_min"] > cert["trip_hi"]
    assert cert["shortfall"] == pytest.approx(0.00892, abs=1e-4)


# ===========================================================================
# Issue #795: compute_phi CPU SIMD/scalar batch-size invariance
# ===========================================================================
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_795_compute_phi_batch_size_and_row_index_invariance(dtype: torch.dtype) -> None:
    """Duplicating 21 rows or comparing B=1 vs B=5 vs B=21 vs B=32 produces bit-exact public CV & loss."""
    torch.set_num_threads(1)
    b_orig = prior.build(
        5,
        seed=1881841440,
        dims=(48, 20, 8, 8),
        mixture={"long_delay_rhp": 1.0},
        permute_slots=True,
        dtype=dtype,
    )

    def _run_probe(batch):
        trace_mv: list[torch.Tensor] = []
        trace_cv: list[torch.Tensor] = []

        class _Probe(Hold):
            def act(self, o):
                t = len(trace_mv)
                trace_mv.append(o["mv_pos"].clone())
                trace_cv.append(o["cv_value"].clone())
                phase = torch.arange(1, 21, dtype=dtype)
                return 0.45 * torch.sin(phase * (t + 1) * 0.41) * o["mv_mask"]

        runner = PublicRunner(
            units="physical",
            cold_start_prev_u="current",
            cold_start_held_sample="observed",
        )
        res = runner.run([batch], _Probe(), steps=200)
        return torch.stack(trace_mv), torch.stack(trace_cv), res

    mv21, cv21, res21 = _run_probe(b_orig.select_units([2] * 21))
    assert res21.task_audit is not None and res21.task_audit["batch_size"] == 21
    # Exact bit-for-bit equality across all 21 duplicated rows (especially row 0 vs rows 16..20)
    assert torch.equal(mv21, mv21[:, :1].expand_as(mv21))
    assert torch.equal(cv21, cv21[:, :1].expand_as(cv21))
    assert torch.equal(res21.unit_losses, res21.unit_losses[:1].expand_as(res21.unit_losses))

    # Cross-batch-size invariance: B=1, B=5 (row 2), B=21, B=32 must all match bit-for-bit!
    mv1, cv1, res1 = _run_probe(b_orig.select_units([2]))
    mv5, cv5, res5 = _run_probe(b_orig)
    mv32, cv32, res32 = _run_probe(b_orig.select_units([2] * 32))
    assert torch.equal(cv21[:, 0], cv1[:, 0])
    assert torch.equal(cv21[:, 0], cv5[:, 2])
    assert torch.equal(cv21[:, 0], cv32[:, 0])
    assert float(res21.unit_losses[0].item()) == float(res1.unit_losses[0].item())
    assert float(res21.unit_losses[0].item()) == float(res5.unit_losses[2].item())
    assert float(res21.unit_losses[0].item()) == float(res32.unit_losses[0].item())


# ===========================================================================
# Issue #796: PhysicalField handover attribution, latch & clean_handover
# ===========================================================================
def test_796_physical_field_handover_attribution_latch_and_clean_handover() -> None:
    """PhysicalField distinguishes prehistory, unavoidable in-flight, and controllable trips while preserving raw metrics."""
    torch.set_num_threads(1)
    cfg = SimpleNamespace(window=103, archive=0)
    kw = dict(
        cfg=cfg,
        b=6,
        c=7,
        m=4,
        seed=893284568,
        device="cpu",
        regime="long_deadtime_64",
        history="pi",
        prior="none",
        steps=720,
    )

    # 1) Default legacy mode: preserves exact raw dead/cost/metrics while exposing 3-way handover attribution
    e_leg = PhysicalField(**kw)
    assert e_leg.prehistory_trip_count.tolist() == [5, 0, 0, 0, 0, 0]
    assert e_leg.prehistory_had_trip.tolist() == [True, False, False, False, False, False]
    assert e_leg.prehistory_tripped_at_handover.tolist() == [True, False, False, False, False, False]
    assert e_leg.handover_min_delay_sub.tolist() == [96, 96, 112, 96, 84, 108]
    assert e_leg.handover_first_controllable_tick.tolist() == [25, 25, 29, 25, 22, 28]
    assert not bool(e_leg.dead.any().item())

    for k in range(1, 5):
        e_leg.step(torch.zeros(6, 4))
        # Disjoint & exhaustive 3-way partition of last_new_process_trip
        parts = e_leg.last_new_prehistory_trip + e_leg.last_new_inflight_trip + e_leg.last_new_controllable_trip
        assert torch.equal(parts, e_leg.last_new_process_trip)
        if k == 1:
            assert e_leg.last_new_prehistory_trip.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            assert e_leg.last_new_inflight_trip.sum().item() == 0.0
        if k == 4:
            assert e_leg.last_new_inflight_trip.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    aud = e_leg.handover_safety_audit()
    assert aud["raw_safe_rate"] == pytest.approx(4.0 / 6.0)
    assert aud["controllable_safe_rate"] == pytest.approx(1.0)
    assert aud["n_prehistory_trip"] == 1
    assert aud["n_inflight_uncontrollable_trip"] == 1
    assert aud["n_controllable_trip"] == 0
    assert aud["first_trip_step"] == [1, -1, 4, -1, -1, -1]
    assert aud["first_trip_category"] == ["prehistory", "safe", "inflight_uncontrollable", "safe", "safe", "safe"]

    # fork(2) preserves attribution tensors identically
    e_fork = PhysicalField(**kw)
    e_fork.fork(2)
    assert e_fork.prehistory_had_trip.shape == (12,)
    assert e_fork.handover_min_delay_sub.shape == (12,)
    e_fork.step(torch.zeros(12, 4))
    assert e_fork.last_new_prehistory_trip[:2].tolist() == [1.0, 1.0]

    # 2) Opt-in latch_prehistory_trips=True: already-tripped unit 0 starts dead and does not blame takeover at step 1
    e_lat = PhysicalField(**kw, latch_prehistory_trips=True)
    assert e_lat.dead.tolist() == [True, False, False, False, False, False]
    e_lat.step(torch.zeros(6, 4))
    assert e_lat.last_new_process_trip[0].item() == 0.0
    aud_lat = e_lat.handover_safety_audit()
    assert aud_lat["first_trip_step"][0] == 0
    assert aud_lat["first_trip_category"][0] == "prehistory"

    # 3) Opt-in clean_handover=True: zero prehistory trips and zero unavoidable in-flight trips
    e_cln = PhysicalField(**kw, clean_handover=True)
    assert not bool(e_cln.prehistory_had_trip.any().item())
    assert not bool(e_cln.prehistory_tripped_at_handover.any().item())
    assert not bool(e_cln._probe_inflight_uncontrollable_trips().any().item())
    for _ in range(30):
        e_cln.step(torch.zeros(6, 4))
    aud_cln = e_cln.handover_safety_audit()
    assert aud_cln["n_prehistory_trip"] == 0
    assert aud_cln["n_inflight_uncontrollable_trip"] == 0
    assert aud_cln["raw_safe_rate"] == pytest.approx(1.0)


# ===========================================================================
# Issue #807: Pure process-control entrypoint decoupling commercial prices
# ===========================================================================
@pytest.mark.parametrize("cls", (PhysicalField, ParallelUtilityNetwork, QualityInventoryNet))
def test_807_pure_control_arena_price_invariance_all_three_legacy_envs(cls) -> None:
    """PureControlArena strips prices from spec and makes step() score & metrics bit-invariant to price changes."""
    torch.set_num_threads(1)
    common = dict(
        cfg=SimpleNamespace(window=64, archive=0),
        b=8,
        device="cpu",
        steps=720,
        prior="none",
        seed=97531530,
    )
    if cls is PhysicalField:
        raw = cls(**common, c=4, m=3, regime="econ_dispatch", history="random")
    else:
        raw = cls(**common, z=3, mode="mixed", topology="tree")

    assert legacy_score_basis(raw) == "process_plus_economic"
    a = make_pure_control_arena(raw)
    assert isinstance(a, PureControlArena)
    assert a.score_basis == "pure_process_control"
    assert a.legacy_score_basis == "process_plus_economic"
    assert a.spec.shape == (8, a.c + a.m, F_PURE_SPEC)
    pub = a.public_observation()
    assert pub["spec"].shape == (8, a.c + a.m, F_PURE_SPEC)
    assert pub["score_basis"] == "pure_process_control"
    assert "price" not in pub and "mv_price" not in pub and "cv_price" not in pub

    # Clone and heavily perturb commercial price metadata (including NaN on a third copy)
    b_zero = deepcopy(a)
    b_huge = deepcopy(a)
    b_nan = deepcopy(a)
    for key in ("price", "mv_price", "cv_price"):
        if hasattr(b_zero.env, key):
            getattr(b_zero.env, key).zero_()
            getattr(b_huge.env, key).mul_(500.0).add_(42.0)
            getattr(b_nan.env, key).fill_(float("nan"))

    assert torch.equal(a.hist, b_zero.hist)
    assert torch.equal(a.spec, b_zero.spec)
    assert torch.equal(a.spec, b_huge.spec)

    changed = 0
    for _ in range(24):
        u = torch.zeros_like(a.rate)
        c_a, m_a = a.step(u)
        c_z, m_z = b_zero.step(u)
        c_h, m_h = b_huge.step(u)
        c_n, m_n = b_nan.step(u)
        assert torch.isfinite(c_a).all()
        assert torch.equal(c_a, c_z) and torch.equal(c_a, c_h) and torch.equal(c_a, c_n)
        assert torch.equal(m_a, m_z) and torch.equal(m_a, m_h) and torch.equal(m_a, m_n)
        for key in ("snap", "phys", "dead", "last_spec_in_band_frac", "last_any_viol", "last_process_cost"):
            assert torch.equal(getattr(a, key), getattr(b_zero, key))
            assert torch.equal(getattr(a, key), getattr(b_huge, key))
            assert torch.equal(getattr(a, key), getattr(b_nan, key))
        assert torch.equal(a.last_econ_cost, torch.zeros_like(a.last_econ_cost))
        changed += int((c_a != c_z).sum().item())

    assert changed == 0
    summary = a.eval_summary()
    assert summary["score_basis"] == "pure_process_control"
    assert summary["legacy_econ_excluded"] is True
    assert summary["steps_elapsed"] == 24
    assert summary["unit_mean_process_cost"] == b_huge.eval_summary()["unit_mean_process_cost"]


def test_807_pure_control_fork_work_order_v2_and_physical_field_flag() -> None:
    """Verify fork(G), F_SPEC_V2 work-order preservation, strip_price_col=False, and PhysicalField(pure_control=True)."""
    torch.set_num_threads(1)

    # 1) PhysicalField(..., pure_control=True) directly
    cfg = SimpleNamespace(window=32, archive=0)
    pf_a = PhysicalField(
        cfg, b=4, c=4, m=3, seed=97531530, device="cpu",
        regime="econ_dispatch", history="random", steps=48, pure_control=True,
    )
    assert pf_a.score_basis == "pure_process_control"
    assert legacy_score_basis(pf_a) == "pure_process_control"
    assert bool((pf_a.spec[..., 5] == 0.0).all().item())
    pf_b = deepcopy(pf_a)
    pf_b.price.fill_(100.0)
    for _ in range(12):
        u = torch.zeros_like(pf_a.rate)
        ca, ma = pf_a.step(u)
        cb, mb = pf_b.step(u)
        assert torch.equal(ca, cb) and torch.equal(ma, mb)
        assert torch.equal(ca, pf_a.last_process_cost)
        assert bool((pf_a.last_econ_cost == 0.0).all().item())

    # 2) PureControlArena with F_SPEC_V2 (work_order_input=True) strips ONLY col 5 (price) and preserves col 6
    cfg_wo = SimpleNamespace(window=16, archive=0, work_order_input=True)
    qn = QualityInventoryNet(cfg_wo, b=4, z=3, seed=101, device="cpu", steps=20, work_order="strict_delivery")
    assert qn.spec.shape[-1] == 7
    col6_ref = qn.spec[..., 6].clone()
    pc_wo = PureControlArena(qn, strip_price_col=True)
    assert pc_wo.spec.shape[-1] == 6  # cols 0..4 + col 6 (strict_delivery)
    assert torch.equal(pc_wo.spec[..., 5], col6_ref)

    # 3) strip_price_col=False keeps 6-col shape with col 5 zeroed, and fork(2) works seamlessly
    pu = make_pure_control_arena(
        "parallel_utility", cfg, b=3, z=2, seed=202, device="cpu", steps=20, strip_price_col=False
    )
    assert pu.spec.shape[-1] == 6
    assert bool((pu.spec[..., 5] == 0.0).all().item())
    pu.fork(2)
    assert pu.groups == 2 and pu.spec.shape[0] == 6
    c_f, _ = pu.step(torch.zeros(6, pu.m))
    assert torch.equal(c_f.view(3, 2)[:, 0], c_f.view(3, 2)[:, 1])


def test_new_pure_control_module_standalone_hygiene() -> None:
    """Ensure new hflash/plants/pure_control.py has zero monorepo imports and zero forbidden terms."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    path = repo_root / "hflash" / "plants" / "pure_control.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    mono_prefix = "a" + "i" + "o"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (alias.name == mono_prefix or alias.name.startswith(mono_prefix + "."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not (mod == mono_prefix or mod.startswith(mono_prefix + "."))
    bad_word = "a" + "p" + "c"
    assert re.search(bad_word, src, re.IGNORECASE) is None
