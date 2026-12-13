"""Tests for anti-overfitting training hygiene, dev-split model selection, and sealed external blind audit."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import hflash
from aio.blind_audit import assert_fresh_audit_seed, run_blind_release_audit
from aio.dev_val import (
    DEV_VAL_PROTOCOL,
    DEV_VAL_SCORE_MAX,
    DEV_VAL_SCORE_MIN,
    DEV_VAL_SPECS,
    DEV_VAL_TAU_FLOOR_MIN,
    DevValCache,
    dev_eval_id,
    dev_val_scoring_spec,
    evaluate_dev_validation,
    rescore_dev_candidates,
)
from aio.frozen_eval import eval_id
from aio.m2_net import AIOM2Net, save_aio_m2_ckpt
from aio.m2_train import (
    _read_last_metrics_phase,
    _resolve_initial_phase2,
    _resume_dev_selection_state,
)
from aio.nodiff_env import (
    DEV_VAL_SEED_RANGE,
    EVAL_SEED_RANGES,
    TRAIN_SEED_MAX,
    TRAIN_SEED_MIN,
    sample_train_mech_drift_config,
)
from hflash.bench.suites import MECH_INDUSTRIAL_DRIFT_FAULT_PROB, MECH_INDUSTRIAL_DRIFT_VALVES
from hflash.control.baselines import Hold


def test_training_envs_decoupled_from_exam_drift_hyperparams():
    """Training env modules must NEVER import or reuse frozen exam drift constants."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("aio/m2_env.py", "aio/nodiff_env.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "MECH_INDUSTRIAL_DRIFT_VALVES" not in src, f"{rel} still references MECH_INDUSTRIAL_DRIFT_VALVES"
        assert "MECH_INDUSTRIAL_DRIFT_FAULT_PROB" not in src, f"{rel} still references MECH_INDUSTRIAL_DRIFT_FAULT_PROB"


def test_train_mech_drift_sampler_spans_milder_and_harsher_than_exam():
    """Broad 3-tier domain randomization must cover both milder and harsher-than-exam regimes."""
    rng = torch.Generator(device="cpu").manual_seed(12345)
    samples = [sample_train_mech_drift_config(rng, include_sensor_faults=True) for _ in range(80)]

    for key, exam_val in MECH_INDUSTRIAL_DRIFT_VALVES.items():
        vals = [s["valve_cfg"][key] for s in samples]
        assert min(vals) < exam_val * 0.85, f"{key} min={min(vals):.3f} did not cover milder than exam {exam_val}"
        assert max(vals) > min(0.98, exam_val * 1.20), f"{key} max={max(vals):.3f} did not cover harsher than exam {exam_val}"

    act_ps = [s["actuator_fault_prob"] for s in samples]
    assert min(act_ps) < MECH_INDUSTRIAL_DRIFT_FAULT_PROB * 0.6
    assert max(act_ps) > MECH_INDUSTRIAL_DRIFT_FAULT_PROB * 1.4

    stick_scales = [s["valve_cfg"]["stick_scale"] for s in samples]
    lag_scales = [s["valve_cfg"]["lag_scale"] for s in samples]
    gain_scales = [s["valve_cfg"]["gain_drift_scale"] for s in samples]
    assert min(stick_scales) < 0.9 and max(stick_scales) > 1.8
    assert min(lag_scales) < 0.9 and max(lag_scales) > 1.8
    assert min(gain_scales) < 0.8 and max(gain_scales) > 1.5

    # Verify hflash.build_mech builds cleanly with a harsh Tier-C sample
    harsh_cfg = max(samples, key=lambda s: s["valve_cfg"]["stick_scale"])
    b = hflash.build_mech(
        4,
        seed=20_269_001,
        plants=("qtank", "evap"),
        dims="12x5",
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        include_contrib=False,
        fast_train=True,
        **harsh_cfg,
    )
    st = hflash.reset(b)
    st2, out = hflash.step(b, st, torch.zeros(4, 5), 0, guard_mode="adaptive_fast")
    assert torch.isfinite(out.loss).all() and torch.isfinite(st2.yt).all()


def test_dev_validation_isolation_and_smoke():
    """Dev-val uses strictly reserved dev seeds (disjoint from train/bench) and train-only plants."""
    lo, hi = DEV_VAL_SEED_RANGE
    for spec in DEV_VAL_SPECS:
        s = int(spec["seed"])
        assert lo <= s <= hi
        for elo, ehi in EVAL_SEED_RANGES:
            assert not (elo <= s <= ehi)
        assert not (TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX)

    dev = torch.device("cpu")
    cache = DevValCache(steps=16)
    res, dev_main = evaluate_dev_validation(
        lambda: Hold(),
        dev,
        steps=16,
        cache=cache,
        specs=(DEV_VAL_SPECS[0], DEV_VAL_SPECS[-1]),
        unit_scale=0.15,
        sim_device="cpu",
        verbose=False,
    )
    assert "dev-mimo-12x5" in res and "dev-mech-harsh" in res
    assert -100.0 <= dev_main <= 120.0
    for tr_stats in res.values():
        assert -100.0 <= tr_stats["score"] <= 120.0


def test_blind_release_audit_seed_guard_and_harness_smoke():
    """Blind audit rejects train/dev/bench seeds and runs cleanly with a dummy controller (no checkpoint peeking)."""
    for bad_seed in (0, -5, 500_001, 550_000, 900_101, 2_005_000, 20_261_301):
        with pytest.raises(ValueError):
            assert_fresh_audit_seed(bad_seed)
    assert assert_fresh_audit_seed(777_001) == 777_001

    class _DummyPureHold:
        def reset(self, spec):
            self.nmv = spec.nmv

        def act(self, obs):
            mv = obs["mv_mask"]
            return torch.zeros_like(mv)

    rep = run_blind_release_audit(
        lambda: _DummyPureHold(),
        model_name="DummyPureHold",
        audit_seed=777_001,
        device=torch.device("cpu"),
        scipy_steps=18,
        scipy_episodes=1,
        mimo_steps=18,
        mimo_units=2,
        check_purity=True,
    )
    assert rep["deployment_purity"]["zero_formula_passed"] is True
    assert set(rep["blind_external_scipy_ode"]["plants"].keys()) == {
        "ext_cascade_exothermic_cstr",
        "ext_coupled_steam_header",
        "ext_fouling_multi_evap",
    }
    assert set(rep["blind_extreme_mimo"]["tracks"].keys()) == {
        "extreme-6x3-told",
        "extreme-18x8-told",
        "extreme-36x15-told",
        "extreme-18x8-blind",
    }


def test_dev_eval_id_binds_scoring_contract_and_rejects_legacy_scores(tmp_path):
    """Issue #160: dev_eval_id must version formula/floor/clip/window/weights and reject all cross-version thresholds."""
    scoring = dev_val_scoring_spec(steps=360, specs=DEV_VAL_SPECS)
    assert scoring["protocol"] == DEV_VAL_PROTOCOL
    assert scoring["tau_floor_min"] == DEV_VAL_TAU_FLOOR_MIN
    assert scoring["score_clip"] == [DEV_VAL_SCORE_MIN, DEV_VAL_SCORE_MAX]
    assert scoring["window_steps"] == 360
    assert abs(sum(scoring["track_weights"].values()) - 1.0) < 1e-9

    base_id = dev_eval_id(steps=360, specs=DEV_VAL_SPECS, sim_device="cpu", eval_device="cpu", amp=False)
    legacy_v2_id = eval_id("dev-main-v2", 360, DEV_VAL_SPECS, "cpu", "cpu", False)
    assert base_id != legacy_v2_id

    # Sensitive to window, track weights, protocol, unit_scale, device, amp
    assert dev_eval_id(steps=180, specs=DEV_VAL_SPECS, sim_device="cpu", eval_device="cpu", amp=False) != base_id
    custom_w = {s["name"]: (2.0 if i == 0 else 1.0) for i, s in enumerate(DEV_VAL_SPECS)}
    assert dev_eval_id(steps=360, specs=DEV_VAL_SPECS, track_weights=custom_w, sim_device="cpu", eval_device="cpu", amp=False) != base_id
    assert dev_eval_id(steps=360, specs=DEV_VAL_SPECS, unit_scale=0.5, sim_device="cpu", eval_device="cpu", amp=False) != base_id
    assert dev_eval_id(steps=360, specs=DEV_VAL_SPECS, sim_device="cuda", eval_device="cuda", amp=False) != base_id
    assert dev_eval_id(steps=360, specs=DEV_VAL_SPECS, sim_device="cpu", eval_device="cpu", amp=True) != base_id
    assert dev_eval_id(steps=360, specs=DEV_VAL_SPECS, protocol="dev-main-v99", sim_device="cpu", eval_device="cpu", amp=False) != base_id

    tiny_pol = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=4)
    # Cross-version legacy scores (54.36, 124.71, 150.0) must ALL be rejected as thresholds and preserved for audit
    for old_score in (54.36, 124.71, 150.0):
        meta_old = {
            "iter": 180,
            "best_dev": old_score,
            "best_dev_id": legacy_v2_id,
            "dev_val_steps": 360,
        }
        best_dev, hist, rows = _resume_dev_selection_state(
            meta_old,
            best_dev_id=base_id,
            reset_best=False,
            start_iter=180,
            out_dir=tmp_path,
            select_by="dev",
            dev_val_every=60,
            dev_val_steps=360,
            policy_template=tiny_pol,
            device=torch.device("cpu"),
            amp=False,
            eval_ema=True,
            sim_device="cpu",
            dev_val_cache=DevValCache(steps=360),
            run_name="test-run",
            rescore_legacy_candidates=False,
            verbose=False,
        )
        assert best_dev == -1e9
        assert 120.0 > best_dev and 40.0 > best_dev
        assert rows == []
        assert len(hist) == 1 and hist[0]["best_dev"] == old_score and hist[0]["best_dev_id"] == legacy_v2_id

    # Same-version valid record must continue to resume normally
    meta_same = {
        "iter": 240,
        "best_dev": 66.69,
        "best_dev_id": base_id,
        "dev_protocol": DEV_VAL_PROTOCOL,
        "dev_val_steps": 360,
    }
    best_same, hist_same, rows_same = _resume_dev_selection_state(
        meta_same,
        best_dev_id=base_id,
        reset_best=False,
        start_iter=240,
        out_dir=tmp_path,
        select_by="dev",
        dev_val_every=60,
        dev_val_steps=360,
        policy_template=tiny_pol,
        device=torch.device("cpu"),
        amp=False,
        eval_ema=True,
        sim_device="cpu",
        dev_val_cache=DevValCache(steps=360),
        run_name="test-run",
        rescore_legacy_candidates=True,
        verbose=False,
    )
    assert best_same == pytest.approx(66.69)
    assert hist_same == []
    assert rows_same == []


def test_dev_val_audit_records_and_candidate_rescoring():
    """Re-scoring candidates shares one dev-val cache and saves Hold, Oracle, candidate losses, and batch digests."""
    class _GentleProbe:
        def reset(self, spec):
            self.k = 0

        def act(self, obs):
            mv = obs["mv_mask"]
            act = torch.full_like(mv, -0.004) * mv if self.k < 4 else torch.zeros_like(mv)
            self.k += 1
            return act

    mini_specs = (DEV_VAL_SPECS[0], DEV_VAL_SPECS[4])
    report = rescore_dev_candidates(
        [("hold", lambda: Hold()), ("gentle_probe", lambda: _GentleProbe())],
        torch.device("cpu"),
        steps=16,
        specs=mini_specs,
        unit_scale=0.15,
        sim_device="cpu",
        amp=False,
        verbose=False,
    )
    assert report["protocol"] == DEV_VAL_PROTOCOL
    assert len(report["candidates"]) == 2
    assert DEV_VAL_SCORE_MIN <= report["best_dev"] <= DEV_VAL_SCORE_MAX

    a0 = report["candidates"][0]["audit"]["tracks"]
    a1 = report["candidates"][1]["audit"]["tracks"]
    for spec in mini_specs:
        nm = spec["name"]
        assert len(a0[nm]["batch_sha256"]) == 64
        assert a0[nm]["batch_sha256"] == a1[nm]["batch_sha256"]
        assert a0[nm]["hold_losses"] == a1[nm]["hold_losses"]
        assert a0[nm]["oracle_losses"] == a1[nm]["oracle_losses"]
        assert a0[nm]["tau_floor"] >= DEV_VAL_TAU_FLOOR_MIN
        assert len(a0[nm]["candidate_losses"]) == a0[nm]["n_units"]
        assert all(DEV_VAL_SCORE_MIN <= s <= DEV_VAL_SCORE_MAX for s in a1[nm]["unit_scores"])


def test_phase2_state_preserved_across_dev_metric_migration(tmp_path):
    """Metric-version migration resetting best_dev must NEVER revert an already-entered Phase-2 run back to Phase 1."""
    # Case 1: explicit meta['in_phase2'] = True preserved even when best_anchor resets to -1e9
    in_p2, ema = _resolve_initial_phase2(
        start_iter=90,
        reset_iter=False,
        meta={"in_phase2": True, "phase": "P2", "pol_score_ema": 52.4},
        best_anchor=-1e9,
        phase2_min_iter=65,
        phase2_max_iter=180,
        tree_start_iter=12,
        phase2_score_thresh=38.0,
    )
    assert in_p2 is True
    assert ema == pytest.approx(52.4)

    # Case 2: legacy checkpoint lacking in_phase2 in meta falls back to metrics.jsonl at matching iter
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps({"iter": 89, "phase": "P2"}) + "\n" + json.dumps({"iter": 90, "phase": "P2"}) + "\n",
        encoding="utf-8",
    )
    last_ph = _read_last_metrics_phase(tmp_path, expected_iter=90)
    assert last_ph == "P2"
    in_p2_leg, _ = _resolve_initial_phase2(
        start_iter=90,
        reset_iter=False,
        meta={"iter": 90},
        best_anchor=-1e9,
        phase2_min_iter=65,
        phase2_max_iter=180,
        tree_start_iter=12,
        phase2_score_thresh=38.0,
        metrics_last_phase=last_ph,
    )
    assert in_p2_leg is True

    # Case 3: Phase-1 checkpoint stays Phase 1 when best_anchor is -1e9
    in_p2_p1, _ = _resolve_initial_phase2(
        start_iter=90,
        reset_iter=False,
        meta={"in_phase2": False, "phase": "P1"},
        best_anchor=-1e9,
        phase2_min_iter=65,
        phase2_max_iter=180,
        tree_start_iter=12,
        phase2_score_thresh=38.0,
    )
    assert in_p2_p1 is False

    # Case 4: reset_iter=True clears previous Phase-2 flag
    in_p2_reset, ema_reset = _resolve_initial_phase2(
        start_iter=0,
        reset_iter=True,
        meta={"in_phase2": True, "phase": "P2", "pol_score_ema": 60.0},
        best_anchor=-1e9,
        phase2_min_iter=65,
        phase2_max_iter=180,
        tree_start_iter=12,
        phase2_score_thresh=38.0,
        metrics_last_phase="P2",
    )
    assert in_p2_reset is False
    assert ema_reset is None


def test_resume_dev_migration_rescores_legacy_checkpoint_and_persists_new_version(tmp_path):
    """When migrating from legacy dev-main-v2 (e.g. best_dev=124.71), local best_dev.pt is re-scored on dev-main-v3."""
    torch.manual_seed(7)
    mini_specs = (DEV_VAL_SPECS[0], DEV_VAL_SPECS[4])
    pol = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=4)
    legacy_v2_id = eval_id("dev-main-v2", 16, mini_specs, "cpu", "cpu", False)
    new_v3_id = dev_eval_id(steps=16, specs=mini_specs, unit_scale=0.15, sim_device="cpu", eval_device="cpu", amp=False)

    legacy_meta = {
        "iter": 90,
        "phase": "P2",
        "in_phase2": True,
        "best_dev": 124.71,
        "best_dev_id": legacy_v2_id,
        "dev_val_steps": 16,
        "eval_source": "policy_ema",
    }
    save_aio_m2_ckpt(str(tmp_path / "best_dev.pt"), pol, policy_ema=pol, meta=legacy_meta)
    save_aio_m2_ckpt(str(tmp_path / "best.pt"), pol, policy_ema=pol, meta=legacy_meta)

    cache = DevValCache(steps=16)
    best_dev, hist, rows = _resume_dev_selection_state(
        legacy_meta,
        best_dev_id=new_v3_id,
        reset_best=False,
        start_iter=90,
        out_dir=tmp_path,
        select_by="dev",
        dev_val_every=60,
        dev_val_steps=16,
        policy_template=pol,
        device=torch.device("cpu"),
        amp=False,
        eval_ema=True,
        sim_device="cpu",
        dev_val_cache=cache,
        run_name="migration-test",
        rescore_legacy_candidates=True,
        specs=mini_specs,
        unit_scale=0.15,
        verbose=False,
    )
    # Identical best_dev.pt & best.pt deduplicated -> scored once; old 124.71 archived and replaced by clipped v3 score
    assert len(rows) == 1
    assert rows[0]["kind"] == "dev_val_rescore"
    assert DEV_VAL_SCORE_MIN <= best_dev <= DEV_VAL_SCORE_MAX
    assert best_dev != pytest.approx(124.71)
    assert any(h["best_dev"] == pytest.approx(124.71) and h["best_dev_id"] == legacy_v2_id for h in hist)
    for spec in mini_specs:
        tr_aud = rows[0]["dev_audit"]["tracks"][spec["name"]]
        assert len(tr_aud["batch_sha256"]) == 64
        assert len(tr_aud["hold_losses"]) == tr_aud["n_units"]
        assert len(tr_aud["oracle_losses"]) == tr_aud["n_units"]
        assert len(tr_aud["candidate_losses"]) == tr_aud["n_units"]

    # Second resume reads the newly stamped best_dev.pt metadata and resumes directly without re-scoring
    ck_updated = torch.load(str(tmp_path / "best_dev.pt"), map_location="cpu", weights_only=False)
    assert ck_updated["meta"]["best_dev_id"] == new_v3_id
    assert ck_updated["meta"]["dev_protocol"] == DEV_VAL_PROTOCOL
    best_dev_2, _, rows_2 = _resume_dev_selection_state(
        ck_updated["meta"],
        best_dev_id=new_v3_id,
        reset_best=False,
        start_iter=90,
        out_dir=tmp_path,
        select_by="dev",
        dev_val_every=60,
        dev_val_steps=16,
        policy_template=pol,
        device=torch.device("cpu"),
        amp=False,
        eval_ema=True,
        sim_device="cpu",
        dev_val_cache=cache,
        run_name="migration-test",
        rescore_legacy_candidates=True,
        specs=mini_specs,
        unit_scale=0.15,
        verbose=False,
    )
    assert best_dev_2 == pytest.approx(round(best_dev, 2))
    assert rows_2 == []
