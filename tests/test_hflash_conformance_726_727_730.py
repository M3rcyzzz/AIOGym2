"""Conformance & auditability regression tests for GitHub Issues #726, #727, and #730.

Covers:
  - Issue #726: Wiring-complete versioned batch digests for both H5 (`compute_batch_sha256` /
    `compute_wired_batch_sha256`) and Bench v2 (`compute_track_batch_sha256` /
    `compute_wired_track_batch_sha256`):
      * Exact repro (`ordered_pipelined` vs `unconfirmed` -> different digests on BOTH H5 & Bench v2),
      * Mutation sensitivity across confirmation policy, auth events, zero-delta policy,
        readback spec (mode, delay, stale period, ring depth), ack timeout, role exposure,
        fallback, initial auth/manual flags, point table, and certified gain signs,
      * Completeness guard asserting every tensor field on `CompiledWiring` is hashed,
      * Identical digests across `freeze_pack` / `thaw_pack` roundtrips on wired work orders,
      * 100% bit-exact backward compatibility for unwired batches (`hflash-batch-v2` /
        `aiogym-bench-v2-batch-canonical-v1`) and read-only verification of untouched locked
        `aio/bench_v2_refs.json` and `aio/m4/dev_bench_refs.json`.
  - Issue #727: Clean audit separation between official reachable-reference tracking
    (`StepOut.erc` / H5 `J`) and literal public work-order tracking (`cv_target`) on resting
    (`rst`) rows:
      * Exact repro matching the 52,956 steady-target valid row-ticks, 15,055 divergent `rst`
        row-ticks (0 non-`rst`), 3,515 sign-opposed `rst` row-ticks, and peak `(k=243, unit=10, cv=3)`,
      * Zero leakage of `rst` / `rhist` / `rtgt` into `observe()` and zero mutation to official `J`,
      * `PublicRunner` / `RolloutResult.work_order_audit` parity & permutation invariance.
  - Issue #730: Backward-compatible cold-start tick-0 `mv_prev_pos` semantics via
    `reset(..., cold_start_prev_u=...)`:
      * Default `"equilibrium"` preserves 100% bit-exact legacy behavior (91 active MVs, 60 nonzero
        delta, 24 > 1x slew, max 6.124151x, `mv_prev_pos == b.start["un"]`),
      * Opt-in `"current"` sets `prev_u = (s["u"] * c["mvm"]).clone()` so at `k=0`
        `mv_prev_pos == mv_pos`, 0 MVs exceed 1x nominal slew, zero `b.start["un"]` leakage,
        and `k >= 1` executes bit-identically under identical actions,
      * Validation on invalid `cold_start_prev_u` values and propagation through `resume()` & runners.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

import hflash
from aio.bench_v2 import (
    BENCH_V2_BATCH_DIGEST_V1,
    BENCH_V2_BATCH_DIGEST_V2,
    build_invariance_adaptation_cases,
    build_scale_invariance_n48_cases,
    build_siso_1x1_units,
    build_wired_cascade_12x5_batch,
    compute_track_batch_sha256,
    compute_wired_track_batch_sha256,
    load_bench_v2_refs,
    track_batch_digest_version,
)
from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER, build_dev_diag_batch, load_dev_bench_refs
from hflash.bench.audit import (
    PublicWorkOrderAuditAccumulator,
    audit_ref_identity,
    compute_public_work_order_audit,
)
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.bench.runner import PublicRunner
from hflash.bench.suites import build_suite_batches
from hflash.control.baselines import Hold
from hflash.control.oracle import (
    BATCH_DIGEST_V2,
    BATCH_DIGEST_V3,
    _WIRING_TENSOR_FIELDS,
    batch_digest_version,
    compute_batch_sha256,
    compute_wired_batch_sha256,
)
from hflash.core.step import observe, reset, resume, step
from hflash.plants.prior import build
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    IN_FLIGHT_SINGLE,
    READBACK_MODE_DELAYED,
    READBACK_MODE_NONE,
    READBACK_MODE_STALE,
    ZERO_DELTA_HOLD_LAST_SENT,
    ZERO_DELTA_RESEND_EFFECTIVE,
    AuthScheduleSpec,
    CompiledWiring,
    ReadbackSpec,
)
from hflash.work_order import WorkOrderRecipe, compile_work_order


def _make_726_pair():
    base = build(8, seed=924300000)

    def _make(policy: str):
        recipe = WorkOrderRecipe(
            wiring_modes=("all_direct",),
            in_flight_policies=(policy,),
            fixed_nseg=base.nseg,
        )
        return compile_work_order(base, recipe, seed=311).batch

    return base, _make("ordered_pipelined"), _make("unconfirmed")


# ==============================================================================
# Issue #726: Wiring-Complete Versioned Batch Digests
# ==============================================================================
def test_726_exact_repro_in_flight_policy_changes_both_digests_and_freeze_thaw(tmp_path: Path) -> None:
    base, a, b = _make_726_pair()

    # Exact #726 repro: both H5 and Bench v2 default & explicit wired digests MUST distinguish a vs b!
    assert batch_digest_version([a]) == BATCH_DIGEST_V3
    assert batch_digest_version([b]) == BATCH_DIGEST_V3
    assert batch_digest_version([base]) == BATCH_DIGEST_V2
    assert track_batch_digest_version([a]) == BENCH_V2_BATCH_DIGEST_V2
    assert track_batch_digest_version([base]) == BENCH_V2_BATCH_DIGEST_V1

    assert compute_batch_sha256([a]) != compute_batch_sha256([b])
    assert compute_wired_batch_sha256([a]) != compute_wired_batch_sha256([b])
    assert compute_batch_sha256([a]) == compute_wired_batch_sha256([a])
    assert compute_batch_sha256([b]) == compute_wired_batch_sha256([b])

    assert compute_track_batch_sha256([a]) != compute_track_batch_sha256([b])
    assert compute_wired_track_batch_sha256([a]) != compute_wired_track_batch_sha256([b])
    assert compute_track_batch_sha256([a]) == compute_wired_track_batch_sha256([a])
    assert compute_track_batch_sha256([b]) == compute_wired_track_batch_sha256([b])

    # Verify the physical / public-obs divergence documented in #726 still holds
    elig_counts = []
    losses_at_10 = []
    for x in (a, b):
        s = reset(x)
        o = observe(x, s, 0)
        elig_counts.append(int(o["mv_issue_eligible"].sum().item()))
        for k in range(10):
            s, r = step(x, s, torch.full_like(s.u, 0.1), k)
        losses_at_10.append(float(r.loss.mean().item()))
    assert elig_counts == [18, 0]
    assert losses_at_10[0] == pytest.approx(2.803953, abs=1e-4)
    assert losses_at_10[1] == pytest.approx(2.105939, abs=1e-4)

    # Freeze/thaw roundtrip of the SAME wired work order produces IDENTICAL digests on BOTH H5 & Bench v2
    for label, x in (("ordered_pipelined", a), ("unconfirmed", b)):
        fp = tmp_path / f"wo_{label}.npz"
        entry = freeze_pack([x], fp, suite_name=f"wo-{label}")
        thawed, _ = thaw_pack(fp, expected_sha256=entry["sha256"])
        assert compute_batch_sha256(thawed) == compute_batch_sha256([x])
        assert compute_wired_batch_sha256(thawed) == compute_wired_batch_sha256([x])
        assert compute_track_batch_sha256(thawed, tag="wo-test") == compute_track_batch_sha256([x], tag="wo-test")
        assert compute_wired_track_batch_sha256(thawed, tag="wo-test") == compute_wired_track_batch_sha256(
            [x], tag="wo-test"
        )

    # Legacy read-only versions remain explicitly callable (matching unwired counterpart bit-for-bit)
    assert compute_batch_sha256([a], version="v2") == compute_batch_sha256([a.with_wiring(None)])
    assert compute_batch_sha256([a], include_wiring=False) == compute_batch_sha256([b], version="v2")
    assert compute_track_batch_sha256([a], version="v1") == compute_track_batch_sha256([b], version="v1")


def test_726_wiring_digest_covers_all_execution_and_obs_fields_and_schema_guard(tmp_path: Path) -> None:
    # Schema completeness guard: every torch.Tensor field on CompiledWiring must be in _WIRING_TENSOR_FIELDS
    _, a, _ = _make_726_pair()
    assert a.wiring_spec is not None
    actual_tensor_fields = {
        f.name for f in dataclasses.fields(CompiledWiring) if isinstance(getattr(a.wiring_spec, f.name), torch.Tensor)
    }
    assert actual_tensor_fields == set(_WIRING_TENSOR_FIELDS), (
        f"CompiledWiring tensor fields out of sync with _WIRING_TENSOR_FIELDS: "
        f"missing={actual_tensor_fields - set(_WIRING_TENSOR_FIELDS)}, "
        f"extra={set(_WIRING_TENSOR_FIELDS) - actual_tensor_fields}"
    )

    h5_base = compute_batch_sha256([a])
    v2_base = compute_track_batch_sha256([a], tag="mut-test")

    def _assert_mut_detected(b_mut, label: str) -> None:
        assert compute_batch_sha256([b_mut]) != h5_base, f"H5 digest missed mutation: {label}"
        assert compute_track_batch_sha256([b_mut], tag="mut-test") != v2_base, f"Bench v2 digest missed mutation: {label}"

    # 1. in_flight_policy_id
    w1 = a.wiring_spec.clone()
    w1.in_flight_policy_id[0, 0] = IN_FLIGHT_SINGLE
    _assert_mut_detected(a.with_wiring(w1), "in_flight_policy_id")

    # 2. zero_delta_policy_id
    w2 = a.wiring_spec.clone()
    w2.zero_delta_policy_id[0, 0] = ZERO_DELTA_HOLD_LAST_SENT
    _assert_mut_detected(a.with_wiring(w2), "zero_delta_policy_id")
    w2b = a.wiring_spec.clone()
    w2b.zero_delta_policy_id[0, 0] = ZERO_DELTA_RESEND_EFFECTIVE
    assert compute_batch_sha256([a.with_wiring(w2)]) != compute_batch_sha256([a.with_wiring(w2b)])
    assert compute_track_batch_sha256([a.with_wiring(w2)]) != compute_track_batch_sha256([a.with_wiring(w2b)])

    # 3. ack_timeout_ticks
    w3 = a.wiring_spec.clone()
    w3.ack_timeout_ticks[0, 0] = 5
    _assert_mut_detected(a.with_wiring(w3), "ack_timeout_ticks")

    # 4. auth_schedule (presence, event kind, k0, dur, active) + freeze/thaw invariance
    sched_rev = AuthScheduleSpec.empty(a.n, a.nmv, slots=1)
    sched_rev.active[0, 0, 0] = True
    sched_rev.kind[0, 0] = AUTH_EV_REVOKE
    sched_rev.k0[0, 0] = 10
    sched_rev.dur[0, 0] = 20
    w4 = a.wiring_spec.clone()
    w4.auth_schedule = sched_rev
    b4 = a.with_wiring(w4)
    _assert_mut_detected(b4, "auth_schedule added")

    sched_man = sched_rev.clone()
    sched_man.kind[0, 0] = AUTH_EV_LOCAL_MANUAL
    w4b = a.wiring_spec.clone()
    w4b.auth_schedule = sched_man
    b4b = a.with_wiring(w4b)
    assert compute_batch_sha256([b4]) != compute_batch_sha256([b4b])
    assert compute_track_batch_sha256([b4]) != compute_track_batch_sha256([b4b])

    # 5. readback_spec (presence, mode, delay_ticks, stale_period_ticks, ring_depth)
    rb1 = ReadbackSpec.normal(a.n, a.nmv, ring_depth=8)
    rb1.mode[0, 0] = READBACK_MODE_DELAYED
    rb1.delay_ticks[0, 0] = 3
    w5 = a.wiring_spec.clone()
    w5.readback_spec = rb1
    b5 = a.with_wiring(w5)
    _assert_mut_detected(b5, "readback_spec added")

    rb2 = rb1.clone()
    rb2.ring_depth = 12
    w5b = a.wiring_spec.clone()
    w5b.readback_spec = rb2
    assert compute_batch_sha256([b5]) != compute_batch_sha256([a.with_wiring(w5b)])
    assert compute_track_batch_sha256([b5]) != compute_track_batch_sha256([a.with_wiring(w5b)])

    rb3 = rb1.clone()
    rb3.mode[0, 0] = READBACK_MODE_STALE
    rb3.stale_period_ticks[0, 0] = 5
    w5c = a.wiring_spec.clone()
    w5c.readback_spec = rb3
    assert compute_batch_sha256([b5]) != compute_batch_sha256([a.with_wiring(w5c)])

    rb4 = rb1.clone()
    rb4.mode[0, 0] = READBACK_MODE_NONE
    w5d = a.wiring_spec.clone()
    w5d.readback_spec = rb4
    assert compute_batch_sha256([b5]) != compute_batch_sha256([a.with_wiring(w5d)])

    # Freeze/thaw roundtrip with BOTH auth_schedule AND readback_spec attached
    w_combo = a.wiring_spec.clone()
    w_combo.auth_schedule = sched_rev.clone()
    w_combo.readback_spec = rb1.clone()
    w_combo.zero_delta_policy_id[0, 0] = ZERO_DELTA_RESEND_EFFECTIVE
    w_combo.ack_timeout_ticks[0, 0] = 4
    b_combo = a.with_wiring(w_combo)
    fp_combo = tmp_path / "wo_combo.npz"
    freeze_pack([b_combo], fp_combo, suite_name="wo-combo")
    b_combo_th, _ = thaw_pack(fp_combo)
    assert compute_batch_sha256(b_combo_th) == compute_batch_sha256([b_combo])
    assert compute_track_batch_sha256(b_combo_th, tag="combo") == compute_track_batch_sha256([b_combo], tag="combo")

    # 6. expose_role_to_policy, initial_remote_auth, initial_local_manual, write_point_prior_known, certified_gain_sign
    for fld, mut_fn in (
        ("expose_role_to_policy", lambda w: w.expose_role_to_policy.__setitem__((0, 0), not bool(w.expose_role_to_policy[0, 0]))),
        ("initial_remote_auth", lambda w: w.initial_remote_auth.__setitem__((0, 0), not bool(w.initial_remote_auth[0, 0]))),
        ("initial_local_manual", lambda w: w.initial_local_manual.__setitem__((0, 0), not bool(w.initial_local_manual[0, 0]))),
        ("fallback_id", lambda w: w.fallback_id.__setitem__((0, 0), int(w.fallback_id[0, 0]) + 1)),
        ("write_point_prior_known", lambda w: w.write_point_prior_known.__setitem__((0, 0), not bool(w.write_point_prior_known[0, 0]))),
        ("certified_gain_sign", lambda w: w.certified_gain_sign.__setitem__((0, 0), -1.0)),
    ):
        wm = a.wiring_spec.clone()
        mut_fn(wm)
        _assert_mut_detected(a.with_wiring(wm), fld)

    # 7. Validation of conflicting or unknown version args
    with pytest.raises(ValueError):
        compute_batch_sha256([a], version="v2", include_wiring=True)
    with pytest.raises(ValueError):
        compute_batch_sha256([a], version="v3", include_wiring=False)
    with pytest.raises(ValueError):
        compute_batch_sha256([a], version="v99")
    with pytest.raises(ValueError):
        compute_track_batch_sha256([a], version="v99")


def test_726_backward_compatibility_with_locked_h5_bench_v2_and_dev_refs() -> None:
    # 1. Unwired H5 frozen benchmarks keep 100% bit-exact hflash-batch-v2 digests
    expected_h5 = {
        "synth-12x5": "a4523fc1fa53973facd9f8def1b972708382b5ac3e8bcdabda7efd35067c4b02",
        "shift-12x5": "64bccf8bf093185b26a4635e048679475aa9b7fe3bd5963bed85883b86b50648",
        "fault-12x5": "646068e1e80a3c7d7d5f05d24b1b02bb2b02b4673824668681af72093b2e95d0",
    }
    for name, exp_sha in expected_h5.items():
        bs = build_suite_batches(name, n_units=4, n_windows=1)
        assert batch_digest_version(bs) == BATCH_DIGEST_V2
        assert compute_batch_sha256(bs) == exp_sha
        assert compute_batch_sha256(bs, version="v2") == exp_sha

    # 2. Locked aio/bench_v2_refs.json (v1) remains 100% bit-exact verifiable read-only
    refs_v2 = load_bench_v2_refs()
    assert refs_v2["batch_digest_version"] == BENCH_V2_BATCH_DIGEST_V1
    _, live_siso_sha = build_siso_1x1_units(device="cpu")
    _, live_wired_sha = build_wired_cascade_12x5_batch(device="cpu")
    _, live_scale_sha = build_scale_invariance_n48_cases(device="cpu")
    _, _, live_inv_sha = build_invariance_adaptation_cases(device="cpu")
    assert refs_v2["tracks"]["siso-1x1"]["batch_sha256"] == live_siso_sha
    assert refs_v2["tracks"]["wired-cascade-12x5"]["batch_sha256"] == live_wired_sha
    assert refs_v2["tracks"]["scale-invariance-n48"]["batch_sha256"] == live_scale_sha
    assert refs_v2["tracks"]["invariance-adaptation"]["batch_sha256"] == live_inv_sha

    # 3. Locked aio/m4/dev_bench_refs.json (legacy hflash-batch-v2) remains 100% bit-exact verifiable read-only
    dev_refs = load_dev_bench_refs()
    mref = dev_refs["modes"]["screen_384"]
    for sname in DEFAULT_SUITE_ORDER:
        if sname == "dev-mech-train6":
            continue
        b_dev = build_dev_diag_batch(sname, n_scale=0.5, steps=384, device="cpu")
        sref = mref["suites"][sname]
        ref_ver = str(sref.get("batch_digest", BATCH_DIGEST_V2))
        assert sref["batch_sha256"] == compute_batch_sha256([b_dev], version=ref_ver)

    # 4. audit_ref_identity supports both legacy hflash-batch-v2 and new hflash-batch-v3 (rejecting policy mismatch)
    _, a, b = _make_726_pair()
    base_ref = {
        "version": "H5",
        "suite": "wired-audit",
        "n_units": a.n,
        "n_windows": 1,
        "frozen": True,
        "hold_losses": [1.0] * a.n,
        "oracle_losses": [0.5] * a.n,
        "hold_failed": [False] * a.n,
        "hold_tripped": [False] * a.n,
    }
    ref_v3 = {**base_ref, "batch_digest": BATCH_DIGEST_V3, "batch_sha256": compute_batch_sha256([a])}
    assert audit_ref_identity(ref_v3, [a], "wired-audit").passed is True
    assert audit_ref_identity(ref_v3, [b], "wired-audit").passed is False
    ref_v2_legacy = {**base_ref, "batch_digest": BATCH_DIGEST_V2, "batch_sha256": compute_batch_sha256([a], version="v2")}
    assert audit_ref_identity(ref_v2_legacy, [a], "wired-audit").passed is True


# ==============================================================================
# Issue #727: `rst` Reachable-Reference vs Public Work-Order Tracking Semantics
# ==============================================================================
def test_727_exact_repro_audit_separation_and_zero_leakage() -> None:
    b = build(16, seed=924300010, dims=(24, 10, 4, 4), permute_slots=False)

    # 1. Exact #727 repro via compute_public_work_order_audit (default Hold)
    audit = compute_public_work_order_audit([b], steps=720, units="physical")
    assert audit["semantics"] == "reachable_ref_for_rst_rows_in_official_J"
    assert audit["zero_leakage_preserved"] is True

    sw = audit["steady_target_window"]
    assert sw["min_k"] == 130
    assert sw["valid_row_ticks"] == 52956
    assert sw["divergent_row_ticks"] == 15055
    assert sw["divergent_rst_row_ticks"] == 15055
    assert sw["divergent_non_rst_row_ticks"] == 0
    assert sw["sign_opposed_row_ticks"] == 3515
    assert sw["sign_opposed_rst_row_ticks"] == 3515

    pk = sw["peak_sign_opposed"]
    assert pk is not None
    assert (pk["k"], pk["unit"], pk["cv"]) == (243, 10, 3)
    assert pk["cv_target"] == pytest.approx(0.936739, abs=1e-5)
    assert pk["cv_priority"] == pytest.approx(1.0, abs=1e-6)
    assert pk["cv_tol"] == pytest.approx(0.058782, abs=1e-5)
    assert pk["y_true"] == pytest.approx(0.721780, abs=1e-5)
    assert pk["public_track_err"] == pytest.approx(-3.656888, abs=1e-4)
    assert pk["reachable_ref_erc"] == pytest.approx(1.556404, abs=1e-4)
    assert pk["public_track_err"] * pk["reachable_ref_erc"] < 0.0

    # Both reachable-ref and literal public work-order metrics are cleanly populated and distinct
    assert audit["n_rst_rows"] > 0
    assert 0.0 < audit["rst_row_fraction"] <= 1.0
    assert audit["reachable_ref"]["mean_abs_err"] != audit["public_work_order"]["mean_abs_err"]
    assert audit["reachable_ref"]["rmse"] > 0.0
    assert audit["public_work_order"]["rmse"] > 0.0
    assert audit["rst_divergence"]["sign_opposed_row_ticks"] >= 3515

    # 2. Verify PublicRunner produces bit-exact official J and matching work_order_audit
    res = PublicRunner(units="physical").run([b], Hold(), steps=720)
    assert res.work_order_audit is not None
    assert res.work_order_audit["steady_target_window"]["sign_opposed_row_ticks"] == 3515
    assert res.work_order_audit["official_unit_losses"] == pytest.approx(res.unit_losses.tolist(), abs=1e-12)
    assert res.work_order_audit["official_mean_loss"] == pytest.approx(float(res.unit_losses.mean().item()), abs=1e-12)

    # 3. Verify ZERO leakage of `rst` / `rhist` / `rtgt` into `observe()`
    st0 = reset(b)
    o_clean_phys = observe(b, st0, 0, units="physical")
    o_clean_norm = observe(b, st0, 0, units="normalized")
    assert not any(k for k in o_clean_phys if "rst" in k or "rhist" in k or "rtgt" in k)

    st_scr = st0.clone()
    st_scr.rhist = st_scr.rhist + 4.25
    b_scr = b.select_units(list(range(b.n)))
    b_scr.c["rst"] = 1.0 - b_scr.c["rst"]
    a_rt, b_rt, _ = b_scr.tlay["rtgt"]
    b_scr.T[:, :, a_rt:b_rt] = b_scr.T[:, :, a_rt:b_rt] + 7.5
    o_scr_phys = observe(b_scr, st_scr, 0, units="physical")
    o_scr_norm = observe(b_scr, st_scr, 0, units="normalized")
    for k_obs in o_clean_phys:
        assert torch.equal(o_clean_phys[k_obs], o_scr_phys[k_obs]), f"Leakage in physical obs[{k_obs!r}]"
        assert torch.equal(o_clean_norm[k_obs], o_scr_norm[k_obs]), f"Leakage in normalized obs[{k_obs!r}]"

    # 4. Verify slot-permutation invariance of PublicWorkOrderAuditAccumulator
    b_perm = build(8, seed=924300010, dims=(24, 10, 4, 4), permute_slots=True)
    b_unp = build(8, seed=924300010, dims=(24, 10, 4, 4), permute_slots=False)
    aud_p = compute_public_work_order_audit([b_perm], steps=200, units="physical")
    aud_u = compute_public_work_order_audit([b_unp], steps=200, units="physical")
    assert aud_p["steady_target_window"]["valid_row_ticks"] == aud_u["steady_target_window"]["valid_row_ticks"]
    assert aud_p["steady_target_window"]["divergent_rst_row_ticks"] == aud_u["steady_target_window"]["divergent_rst_row_ticks"]
    assert aud_p["steady_target_window"]["sign_opposed_row_ticks"] == aud_u["steady_target_window"]["sign_opposed_row_ticks"]
    assert aud_p["public_work_order"]["mean_abs_err"] == pytest.approx(aud_u["public_work_order"]["mean_abs_err"], abs=1e-9)
    assert isinstance(PublicWorkOrderAuditAccumulator.from_batch(b_perm), PublicWorkOrderAuditAccumulator)


# ==============================================================================
# Issue #730: Cold-Start Tick-0 `mv_prev_pos` Mode (`cold_start_prev_u`)
# ==============================================================================
def test_730_exact_repro_cold_start_prev_u_modes_and_compatibility() -> None:
    b = build(32, seed=924300000, dims=(12, 5, 2, 2), permute_slots=False)

    # 1. Default (`cold_start_prev_u="equilibrium"`) reproduces legacy #730 numbers bit-for-bit
    s_def = reset(b)
    s_eq = reset(b, cold_start_prev_u="equilibrium")
    assert torch.equal(s_def.prev_u, s_eq.prev_u)
    assert torch.equal(s_def.u, s_eq.u)

    eq_rows = []
    eq_states = []
    eq_losses = []
    for k in range(3):
        o = observe(b, s_eq, k, units="physical")
        m = o["mv_mask"] > 0
        delta = ((o["mv_pos"] - o["mv_prev_pos"]) / o["mv_slew_nom"].clamp_min(1e-6)).abs()
        err = (o["mv_prev_pos"] - b.start["un"]).abs()
        eq_rows.append(
            (k, int(m.sum()), int((delta[m] > 1e-6).sum()), int((delta[m] > 1.00001).sum()), float(delta[m].max()), float(err[m].max()))
        )
        s_eq, r_eq = step(b, s_eq, torch.ones_like(s_eq.u), k)
        eq_states.append(s_eq.clone())
        eq_losses.append(r_eq.loss.clone())

    assert eq_rows[0][:4] == (0, 91, 60, 24)
    assert eq_rows[0][4] == pytest.approx(6.124151, abs=1e-4)
    assert eq_rows[0][5] == 0.0
    assert eq_rows[1][3] == 0 and eq_rows[2][3] == 0

    # 2. Opt-in `cold_start_prev_u="current"`: zero >1x jump & zero `un` leakage at k=0; identical k=1, 2
    s_cur = reset(b, cold_start_prev_u="current")
    for k in range(3):
        o_phys = observe(b, s_cur, k, units="physical")
        o_norm = observe(b, s_cur, k, units="normalized")
        m = o_phys["mv_mask"] > 0
        delta = ((o_phys["mv_pos"] - o_phys["mv_prev_pos"]) / o_phys["mv_slew_nom"].clamp_min(1e-6)).abs()
        err_un = (o_phys["mv_prev_pos"] - b.start["un"]).abs()
        if k == 0:
            assert int(m.sum()) == 91
            assert int((delta[m] > 1e-6).sum()) == 0
            assert int((delta[m] > 1.00001).sum()) == 0
            assert float(delta[m].max()) == 0.0
            assert torch.equal(o_phys["mv_prev_pos"], o_phys["mv_pos"])
            assert torch.equal(o_norm["mv_prev_pos"], o_norm["mv_pos"])
            # Does NOT leak pre-perturbation steady equilibrium `b.start["un"]`
            assert float(err_un[m].max()) > 0.1
        else:
            assert int((delta[m] > 1.00001).sum()) == 0
            # Real executed transitions match legacy bit-for-bit on k >= 1
            assert torch.equal(o_phys["mv_prev_pos"], eq_states[k - 1].prev_u)
        s_cur, r_cur = step(b, s_cur, torch.ones_like(s_cur.u), k)
        assert torch.equal(s_cur.u, eq_states[k].u)
        assert torch.equal(s_cur.prev_u, eq_states[k].prev_u)
        assert torch.equal(s_cur.yt, eq_states[k].yt)
        assert torch.equal(r_cur.loss, eq_losses[k])

    # 3. `resume()` forwards `cold_start_prev_u="current"` on restarted failed episodes
    st_fail = reset(b, cold_start_prev_u="current")
    st_fail.fail[0] = True
    st_res = resume(b, st_fail, cold_start_prev_u="current")
    assert torch.equal(st_res.prev_u[0], (b.start["u"][0] * b.c["mvm"][0]))

    # 4. `PublicRunner(cold_start_prev_u="current")` propagates cleanly and keeps Hold J bit-exact
    res_eq = PublicRunner(units="physical", cold_start_prev_u="equilibrium").run([b], Hold(), steps=16)
    res_cur = PublicRunner(units="physical", cold_start_prev_u="current").run([b], Hold(), steps=16)
    assert res_cur.task_audit is not None and res_cur.task_audit["cold_start_prev_u"] == "current"
    assert torch.equal(res_eq.unit_losses, res_cur.unit_losses)

    # 5. Invalid `cold_start_prev_u` raises ValueError cleanly
    with pytest.raises(ValueError, match="cold_start_prev_u"):
        reset(b, cold_start_prev_u="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_prev_u"):
        resume(b, st_fail, cold_start_prev_u="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_prev_u"):
        PublicRunner(cold_start_prev_u="invalid")  # type: ignore[arg-type]


# ==============================================================================
# Mandatory Conformance Gate Guard (`hflash.conform()` 7/7)
# ==============================================================================
def test_hflash_conform_all_7_gates_pass() -> None:
    gates = hflash.conform()
    assert len(gates) == 7
    assert all(g.passed for g in gates), [g for g in gates if not g.passed]
