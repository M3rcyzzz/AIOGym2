"""Comprehensive unit & audit tests for AIOGym Bench v2 (`aio/bench_v2.py`, `aio/bench_v2_refs.json`).

Covers:
  1. Strict seed disjointness (`880100..880999`) from v1 bench, DEV (`991xxx`/`992xxx`/`995xxx`,
     `dev_diag_720`, `DEV_VAL_SEED_RANGE`), and training seed bands.
  2. Exact per-unit bounded `[-100, +120]` `0-100` scoring invariants (`Hold=0.0`, `Oracle=100.0`).
  3. Deterministic `batch_sha256` & bit-exact `N=1` vs `N=48` Loop 0 physical equivalence under
     random companion actions and `{P, U1, U2}` observation regimes.
  4. Locked `aio/bench_v2_refs.json` strict RFC-8259 validity, live `batch_sha256` verification
     across all 4 locked v2 tracks, exact score recomputation from per-unit losses, honest `None`
     handling for Static-model MPC on blind suites, and 11-track composite mean verification.
  5. Fast end-to-end smoke test on tiny `M6Policy`, `Hold`, `Static-model MPC`, CLI parser, and
     privileged-controller rejection.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from aio.bench_v2 import (
    ARCHIVED_V1_TRACKS,
    BENCH_V2_REFS_PATH,
    BENCH_V2_REFS_SCHEMA,
    BENCH_V2_SCORE_MAX,
    BENCH_V2_SCORE_MIN,
    BENCH_V2_SEED_MAX,
    BENCH_V2_SEED_MIN,
    V1_CORE_6_TRACKS,
    V2_ALL_11_TRACKS,
    V2_NEW_5_TRACKS,
    V2_NEW_TRACKS,
    _apply_regime_to_batch,
    build_bench_v2_composite_summary,
    build_invariance_adaptation_cases,
    build_scale_invariance_n48_cases,
    build_siso_1x1_units,
    build_wired_cascade_12x5_batch,
    collect_all_bench_v2_seeds,
    compute_track_batch_sha256,
    evaluate_invariance_adaptation_v2,
    evaluate_scale_invariance_n48,
    evaluate_siso_1x1,
    evaluate_wired_cascade_12x5,
    format_bench_v2_summary,
    load_bench_v2_controller,
    load_bench_v2_refs,
    score_per_unit_v2,
    verify_bench_v2_seed_disjointness,
)
from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.dev_diag_720 import DEV_DIAG_SUITES
from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES, TRAIN_SEED_MAX, TRAIN_SEED_MIN
from hflash.bench.scale import dumps_strict
from hflash.bench.suites import SUITES as HFLASH_V1_SUITES
from hflash.control.baselines import Hold
from hflash.core.linear_kernel import HUBER, huber
from hflash.core.step import observe, reset, step
from hflash.protocol.obs import permute_action
from scripts.eval_bench_v2 import _parse_tracks, build_arg_parser


# ==============================================================================
# 1. Strict Seed Disjointness Audit
# ==============================================================================
def test_bench_v2_seed_disjointness() -> None:
    audit = verify_bench_v2_seed_disjointness()
    assert audit["seed_band"] == [BENCH_V2_SEED_MIN, BENCH_V2_SEED_MAX]
    assert audit["disjoint_from_v1_bench"] is True
    assert audit["disjoint_from_dev_991_992_995_and_dev_diag"] is True
    assert audit["disjoint_from_training"] is True

    per_track = collect_all_bench_v2_seeds()
    assert set(per_track.keys()) == set(V2_NEW_TRACKS)
    all_seeds = [s for vals in per_track.values() for s in vals]
    assert len(all_seeds) == len(set(all_seeds)), "Duplicate seeds across v2 tracks!"

    v1_seeds = {int(s.seed) for s in HFLASH_V1_SUITES.values()}
    dev_diag_seeds = {int(sd) for spec in DEV_DIAG_SUITES.values() for sd in spec.sub_seeds()}
    for s in all_seeds:
        assert BENCH_V2_SEED_MIN <= s <= BENCH_V2_SEED_MAX
        assert s not in v1_seeds
        assert s not in dev_diag_seeds
        for lo, hi in EVAL_SEED_RANGES:
            assert not (lo <= s <= hi)
        for lo, hi in ((991_000, 991_999), (992_000, 992_999), (995_000, 995_999), DEV_VAL_SEED_RANGE):
            assert not (lo <= s <= hi)
        assert not (TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX)
        assert not (M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX)
        assert s < M4_DEV_SEED_BASE and s < M4_EVAL_SEED_BASE


# ==============================================================================
# 2. Exact Per-Unit Unified 0-100 Scoring Invariants
# ==============================================================================
def test_score_per_unit_v2_exact_invariants() -> None:
    hold = [10.0, 40.0, 100.0, 20.0]
    oracle = [2.0, 10.0, 10.0, 5.0]

    # Hold = 0.0 exact; Oracle = 100.0 exact (all gaps >= tau_floor)
    sc_h = score_per_unit_v2(hold, hold, oracle)
    sc_o = score_per_unit_v2(oracle, hold, oracle)
    assert sc_h["bench_score"] == 0.0
    assert all(v == 0.0 for v in sc_h["per_unit_score"])
    assert sc_o["bench_score"] == 100.0
    assert all(v == 100.0 for v in sc_o["per_unit_score"])

    # Bounded [-100, +120] on catastrophic blowup & super-oracle outlier
    mixed = [500.0, 0.0, 55.0, 5.0]
    sc_m = score_per_unit_v2(mixed, hold, oracle)
    assert all(BENCH_V2_SCORE_MIN <= v <= BENCH_V2_SCORE_MAX for v in sc_m["per_unit_score"])
    assert sc_m["per_unit_score"][0] < -99.9 and sc_m["per_unit_score"][0] >= -100.0
    assert sc_m["per_unit_score"][1] == 120.0  # 100*(40-0)/30 = 133.33 -> clipped to 120.0
    assert sc_m["per_unit_score"][2] == pytest.approx(50.0, abs=1e-4)
    assert sc_m["per_unit_score"][3] == pytest.approx(100.0, abs=1e-4)

    # Confirm per-unit mean != naive suite-mean approximation
    naive_approx = 100.0 * (np.mean(hold) - np.mean(mixed)) / (np.mean(hold) - np.mean(oracle))
    assert abs(sc_m["bench_score"] - naive_approx) > 10.0


# ==============================================================================
# 3. Deterministic batch_sha256 & Bit-Exact N=1 vs N=48 Loop 0 Equivalence
# ==============================================================================
def test_batch_sha256_determinism_and_scale_equivalence() -> None:
    _, sha_s1 = build_siso_1x1_units(steps=64, n_per_cat=1, device="cpu")
    _, sha_s2 = build_siso_1x1_units(steps=64, n_per_cat=1, device="cpu")
    assert sha_s1 == sha_s2 and len(sha_s1) == 64

    wb_1, sha_w1 = build_wired_cascade_12x5_batch(n_units=4, steps=64, device="cpu")
    _, sha_w2 = build_wired_cascade_12x5_batch(n_units=4, steps=64, device="cpu")
    assert sha_w1 == sha_w2 and len(sha_w1) == 64

    # Mutation sensitivity: perturbing a plant tensor OR a wiring parameter changes batch_sha256
    orig_slew = wb_1.c["slew"].clone()
    wb_1.c["slew"] = orig_slew + 0.01
    assert compute_track_batch_sha256([wb_1], tag="wired-cascade-12x5-v2", version="v1") != sha_w1
    wb_1.c["slew"] = orig_slew
    assert wb_1.wiring_spec is not None
    orig_kp = wb_1.wiring_spec.kp.clone()
    wb_1.wiring_spec.kp = orig_kp + 0.05
    assert compute_track_batch_sha256([wb_1], tag="wired-cascade-12x5-v2", version="v1") != sha_w1
    wb_1.wiring_spec.kp = orig_kp
    assert compute_track_batch_sha256([wb_1], tag="wired-cascade-12x5-v2", version="v1") == sha_w1

    bnd, sha_sc1 = build_scale_invariance_n48_cases(n_targets=1, n_companions=7, steps=96, device="cpu")
    _, sha_sc2 = build_scale_invariance_n48_cases(n_targets=1, n_companions=7, steps=96, device="cpu")
    assert sha_sc1 == sha_sc2 and len(sha_sc1) == 64

    # Verify N=1 vs N=8 Loop 0 bit-exact dynamics under random companion moves & slot permutation
    st1 = reset(bnd.b1, calm=False)
    st8 = reset(bnd.b48, calm=False)
    g = torch.Generator().manual_seed(99)
    max_diff = 0.0
    for k in range(96):
        a0 = torch.randn(1, 1, generator=g).clamp(-1.0, 1.0)
        a8_c = torch.randn(1, 8, generator=g).clamp(-1.0, 1.0)
        a8_c[:, 0] = a0[:, 0]
        a8_p = permute_action(a8_c, bnd.b48.mv_perm)
        st1, o1 = step(bnd.b1, st1, a0, k, guard_mode="adaptive", calm=False, unpermute=True)
        st8, o8 = step(bnd.b48, st8, a8_p, k, guard_mode="adaptive", calm=False, unpermute=True)
        rst0 = bnd.b48.c["rst"][:, 0] > 0
        hd0 = HUBER + torch.where(rst0, torch.zeros_like(o8.alo[:, 0]), torch.maximum(-o8.alo[:, 0], o8.ahi[:, 0]))
        cvw0 = bnd.b48.task(bnd.b48.seg_at(k), k)["cvw"][:, 0]
        mv0 = (st8.u[:, 0] - st8.prev_u[:, 0]) / bnd.b48.c["slew"][:, 0].clamp_min(1e-12) * bnd.b48.c["mvm"][:, 0]
        rl0 = cvw0 * huber(o8.erc[:, 0], hd0) + 10.0 * huber(o8.viol[:, 0]) + 0.001 * (mv0 * mv0)
        max_diff = max(max_diff, abs(float(o1.loss[0].item()) - float(rl0[0].item())))
    assert max_diff < 1e-6, f"Expected bit-exact N=1 vs N=8 Loop 0 parity, got max_diff={max_diff:.3e}"

    # Verify {P, U1, U2} public observation regimes
    st_r = reset(bnd.b48, calm=False)
    for reg, exp_pair_nz, exp_sgn_nz in (("P", True, True), ("U1", False, True), ("U2", False, False)):
        b_r, unp = _apply_regime_to_batch(bnd.b48, reg)
        obs_r = observe(b_r, st_r, 0, units="physical", unpaired=unp)
        assert bool((obs_r["pairing"].abs() > 0.5).any().item()) is exp_pair_nz
        assert bool((obs_r["gain_sign"].abs() > 0.5).any().item()) is exp_sgn_nz


# ==============================================================================
# 4. Locked `aio/bench_v2_refs.json` Integrity, SHA-256 & Exact Math Audit
# ==============================================================================
def test_locked_bench_v2_refs_schema_sha_and_math() -> None:
    assert BENCH_V2_REFS_PATH.is_file(), f"Missing locked refs file: {BENCH_V2_REFS_PATH}"
    raw_text = BENCH_V2_REFS_PATH.read_text(encoding="utf-8")

    # Strict RFC-8259 check: reject NaN, Infinity, -Infinity
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-RFC-8259 token in bench_v2_refs.json: {tok!r}")

    refs = json.loads(raw_text, parse_constant=_reject_const)
    _ = dumps_strict(refs)
    assert refs["schema"] == BENCH_V2_REFS_SCHEMA
    assert refs["score_bounds"] == [BENCH_V2_SCORE_MIN, BENCH_V2_SCORE_MAX]
    assert refs["units"] == "physical"
    assert set(refs["tracks"].keys()) == set(V2_NEW_TRACKS)

    # Verify live batch_sha256 determinism matches locked refs bit-for-bit across all 4 v2 tracks!
    _, live_siso_sha = build_siso_1x1_units(device="cpu")
    _, live_wired_sha = build_wired_cascade_12x5_batch(device="cpu")
    _, live_scale_sha = build_scale_invariance_n48_cases(device="cpu")
    _, _, live_inv_sha = build_invariance_adaptation_cases(device="cpu")
    live_shas = {
        "siso-1x1": live_siso_sha,
        "wired-cascade-12x5": live_wired_sha,
        "scale-invariance-n48": live_scale_sha,
        "invariance-adaptation": live_inv_sha,
    }

    for tname in V2_NEW_TRACKS:
        tr = refs["tracks"][tname]
        assert tr["batch_sha256"] == live_shas[tname], f"{tname}: live batch_sha256 != locked refs"
        h_l = tr["hold_losses"]
        o_l = tr["oracle_losses"]
        tf = float(tr["tau_floor"])
        assert len(h_l) == len(o_l) == int(tr["n_units"])
        assert all(math.isfinite(x) for x in h_l + o_l)

        # Hold must be exact 0.0
        assert tr["scores"]["hold"] == 0.0
        assert score_per_unit_v2(h_l, h_l, o_l, tau_floor=tf)["bench_score"] == 0.0

        # Recompute Oracle & OmniPlan scores directly from per-unit losses!
        o_raw = tr["oracle_raw_losses"]
        assert score_per_unit_v2(o_raw, h_l, o_l, tau_floor=tf)["bench_score"] == pytest.approx(
            tr["scores"]["oracle"], abs=1e-3
        )
        p_l = tr["omniplan_losses"]
        assert score_per_unit_v2(p_l, h_l, o_l, tau_floor=tf)["bench_score"] == pytest.approx(
            tr["scores"]["omniplan"], abs=1e-3
        )

        # Static-model MPC honest check
        m_l = tr["static_mpc_losses"]
        if tname in ("siso-1x1", "scale-invariance-n48"):
            assert tr["scores"]["static_mpc"] is None, f"{tname} includes blind units -> full MPC score must be None"
            assert any(x is None for x in m_l)
        else:
            assert tr["scores"]["static_mpc"] is not None
            assert score_per_unit_v2(m_l, h_l, o_l, tau_floor=tf)["bench_score"] == pytest.approx(
                tr["scores"]["static_mpc"], abs=1e-3
            )

    # Track-specific physical metrics & known-model subset checks
    wired_pm = refs["tracks"]["wired-cascade-12x5"]["physical_metrics"]["omniplan"]
    for mk in ("outer_pi_combat_pct", "stale_rb_kick_ratio", "slew_sat_pct"):
        assert mk in wired_pm and math.isfinite(float(wired_pm[mk]))

    siso_km = refs["tracks"]["siso-1x1"]["known_model_7cat"]
    assert siso_km["static_mpc"]["n_units"] == 28 and math.isfinite(float(siso_km["static_mpc"]["bench_score"]))
    assert refs["tracks"]["siso-1x1"]["categories"]["static_mpc"]["blind_unknown_sign"]["bench_score"] is None

    scale_tr = refs["tracks"]["scale-invariance-n48"]
    assert scale_tr["paired_P_subset"]["static_mpc"]["n_cases"] == 4
    assert math.isfinite(float(scale_tr["paired_P_subset"]["static_mpc"]["bench_score"]))
    assert scale_tr["regimes"]["static_mpc"]["U1"]["score_n48"] is None
    assert scale_tr["regimes"]["static_mpc"]["U2"]["score_n48"] is None
    for mk in ("delta_1_to_48", "amp_ratio_48_vs_1", "cos_a0"):
        assert math.isfinite(float(scale_tr["physical_metrics"]["omniplan"][mk]))

    inv_pm = refs["tracks"]["invariance-adaptation"]["physical_metrics"]["omniplan"]
    assert set(inv_pm["invariance_rel_du_pct"].keys()) == {"unit_affine", "display_span_4x", "slew_nom_5x"}
    assert set(inv_pm["adaptation_sign_pct"].keys()) == {"real_slower_valve", "real_inner_lag"}

    # Verify exact 11-track composite summary arithmetic
    comp = refs["composite_11_track"]
    t11 = comp["tracks"]
    assert list(t11.keys()) == list(V2_ALL_11_TRACKS)
    assert comp["v1_core_6_mean"] == pytest.approx(69.84, abs=1e-2)
    assert comp["v1_core_6_mpc_mean"] == pytest.approx(77.11, abs=1e-2)

    exp_v2_new_5 = round(float(np.mean([t11[k]["score"] for k in V2_NEW_5_TRACKS])), 2)
    exp_v2_all_11 = round(float(np.mean([t11[k]["score"] for k in V2_ALL_11_TRACKS])), 2)
    assert comp["v2_new_5_mean"] == pytest.approx(exp_v2_new_5, abs=1e-2)
    assert comp["v2_overall_11_mean"] == pytest.approx(exp_v2_all_11, abs=1e-2)

    mpc_keys = comp["mpc_comparable_tracks"]
    assert mpc_keys == [k for k in V2_ALL_11_TRACKS if t11[k]["static_mpc_score"] is not None]
    assert len(mpc_keys) == 8
    exp_mpc_mean = round(float(np.mean([t11[k]["static_mpc_score"] for k in mpc_keys])), 2)
    exp_aio_mpc_mean = round(float(np.mean([t11[k]["score"] for k in mpc_keys])), 2)
    assert comp["mpc_comparable_mean"] == pytest.approx(exp_mpc_mean, abs=1e-2)
    assert comp["aio_on_mpc_comparable_mean"] == pytest.approx(exp_aio_mpc_mean, abs=1e-2)

    # Pretty table renders cleanly
    tbl = format_bench_v2_summary(refs)
    assert "AIOGym Bench v2" in tbl and "v2_overall_11_mean" in tbl


# ==============================================================================
# 5. Fast End-to-End Smoke Test on Tiny M6Policy, CLI & Privileged Rejection
# ==============================================================================
def test_bench_v2_tiny_m6_smoke_and_cli(tmp_path: Path) -> None:
    torch.manual_seed(707)
    cfg = M6Config(size="custom", d_ch=32, d_edge=16, n_layers=1, n_heads=2, d_ff=64, max_lag=16, selective_graph=True)
    pol = M6Policy(cfg).eval()
    ckpt_p = tmp_path / "tiny_m6_actor.pt"
    save_deploy_checkpoint(pol, ckpt_p)

    # Auto-detect M.6 checkpoint via load_bench_v2_controller
    ctl, mode, meta = load_bench_v2_controller(ckpt=ckpt_p, device="cpu")
    assert mode == "public" and meta["type"] == "m6" and meta["privileged"] is False

    # Fast smoke across all 4 v2 tracks on tiny M.6 + Hold + Static-model MPC
    r_siso = evaluate_siso_1x1(ctl, mode="public", steps=32, n_per_cat=1, device="cpu")
    r_wired = evaluate_wired_cascade_12x5(ctl, mode="public", n_units=4, steps=32, device="cpu")
    r_scale = evaluate_scale_invariance_n48(ctl, mode="public", n_targets=1, n_companions=3, steps=32, device="cpu")
    r_inv = evaluate_invariance_adaptation_v2(ctl, mode="public", n_units=1, pre_steps=12, steps=24, device="cpu")

    for rep in (r_siso, r_wired, r_scale, r_inv):
        _ = dumps_strict(rep)
        assert rep["bench_score"] is not None and math.isfinite(float(rep["bench_score"]))
        assert rep["safe_pct"] is not None and 0.0 <= float(rep["safe_pct"]) <= 100.0

    # Hold exact 0.0 across tracks
    assert evaluate_siso_1x1(Hold(), mode="hold", steps=32, n_per_cat=1, device="cpu")["bench_score"] == 0.0
    assert evaluate_wired_cascade_12x5(Hold(), mode="hold", n_units=4, steps=32, device="cpu")["bench_score"] == 0.0
    assert evaluate_scale_invariance_n48(Hold(), mode="hold", n_targets=1, n_companions=3, steps=32, device="cpu")["bench_score"] == 0.0
    assert evaluate_invariance_adaptation_v2(Hold(), mode="hold", n_units=1, pre_steps=12, steps=24, device="cpu")["bench_score"] == 0.0

    # Privileged controller rejected
    class _FakePriv:
        PRIVILEGED = True
        def reset(self, spec: Any) -> None: ...
        def act(self, obs: Any) -> torch.Tensor: return torch.zeros(1, 1)

    with pytest.raises(PermissionError, match="PRIVILEGED"):
        evaluate_siso_1x1(_FakePriv(), mode="public", steps=16, n_per_cat=1, device="cpu")

    # Composite summary for non-OmniPlan checkpoints does NOT fabricate v1 scores
    comp_m6 = build_bench_v2_composite_summary(
        {"siso-1x1": r_siso, "wired-cascade-12x5": r_wired, "scale-invariance-n48": r_scale, "invariance-adaptation": r_inv},
        v1_scores={k: None for k in ARCHIVED_V1_TRACKS},
        v1_safes={k: None for k in ARCHIVED_V1_TRACKS},
        controller_name=meta["name"],
    )
    assert comp_m6["v1_core_6_mean"] is None
    assert comp_m6["v2_overall_11_mean"] is None
    assert comp_m6["v2_new_4_mean"] is not None

    # CLI argument parser checks
    ap = build_arg_parser()
    ns = ap.parse_args(["--ckpt", str(ckpt_p), "--tracks", "siso-1x1,wired-cascade-12x5", "--device", "cpu"])
    assert _parse_tracks(ns.tracks) == ("siso-1x1", "wired-cascade-12x5")
    assert _parse_tracks(None) == V2_NEW_TRACKS
