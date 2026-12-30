"""Tests for anti-overfitting training hygiene, dev-split model selection, and sealed external blind audit."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np
import pytest
import torch

import hflash
import aio.blind_audit as blind_audit
from aio.blind_audit import (
    _build_static_linear_mpc_step_matrix,
    _make_ext_cascade_exothermic_cstr,
    _make_ext_coupled_steam_header,
    _make_ext_fouling_multi_evap,
    assert_fresh_audit_seed,
    canonical_tensor_sha256,
    run_blind_release_audit,
    run_external_scipy_audit,
)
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
from aio.m2_net import AIOM2Controller, AIOM2Net, save_aio_m2_ckpt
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
    for bad_seed in (
        0,
        -5,
        500_001,
        550_000,
        880_101,
        900_101,
        991_101,
        2_005_000,
        20_261_301,
        184_001_433,
        799_999_999,
        850_901_001,
        950_000_001,
    ):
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
        check_isolation=True,
    )
    assert rep["audit_version"] == "blind-release-audit-v3"
    assert "deployment_purity" not in rep
    assert rep["simulator_isolation"]["no_sim_internal_ref"] is True
    assert rep["simulator_isolation"]["checked_stages"] == ["fresh", "after_reset", "after_act"]
    assert rep["policy_provenance"]["control_law_audit"] == "unverified"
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


def test_rescore_checkpoint_paths_and_cli_m2_m3_ema_and_legacy_fallback(tmp_path):
    """Issue #170: file rescore & CLI must work for M.2/M.3, EMA vs --no-ema, policy-only fallback, and match direct eval."""
    import copy
    from aio.dev_val import _cli_main, rescore_checkpoint_paths
    from aio.m2_net import AIOM2Controller
    from aio.m3_net import AIOM3Controller, AIOM3Net, save_aio_m3_ckpt

    dev = torch.device("cpu")
    mini_specs = (DEV_VAL_SPECS[0],)
    torch.manual_seed(900202)

    for key, net_cls, ctl_cls, save_fn in (
        ("m2", AIOM2Net, AIOM2Controller, save_aio_m2_ckpt),
        ("m3", AIOM3Net, AIOM3Controller, save_aio_m3_ckpt),
    ):
        pol = net_cls(
            d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 16, 24, 32, 48), max_lag=48
        ).to(dev)
        with torch.no_grad():
            pol.planner.mu_init[-1].weight.normal_(0.0, 0.25)
        ema = copy.deepcopy(pol)
        with torch.no_grad():
            for w in ema.parameters():
                w.add_(0.08 * torch.randn_like(w))
        pol.eval()
        ema.eval()

        ckpt_path = tmp_path / f"{key}.pt"
        save_fn(str(ckpt_path), pol, policy_ema=ema, meta={"iter": 42})

        shared_cache = DevValCache(steps=16)
        rep_ema = rescore_checkpoint_paths(
            [ckpt_path], dev, steps=16, cache=shared_cache, specs=mini_specs, unit_scale=0.10, sim_device="cpu", use_ema=True, verbose=False
        )
        rep_pol = rescore_checkpoint_paths(
            [ckpt_path], dev, steps=16, cache=shared_cache, specs=mini_specs, unit_scale=0.10, sim_device="cpu", use_ema=False, verbose=False
        )
        c_ema = rep_ema["candidates"][0]
        c_pol = rep_pol["candidates"][0]
        assert c_ema["weight_source"] == "policy_ema" and c_ema["fallback_from_missing_ema"] is False
        assert c_pol["weight_source"] == "policy" and c_pol["fallback_from_missing_ema"] is False
        assert len(c_ema["weight_sha256"]) == 64 and len(c_pol["weight_sha256"]) == 64
        assert c_ema["weight_sha256"] != c_pol["weight_sha256"]

        # Verify each branch reproduces direct controller evaluation on the shared cache
        for expected_mod, cand_entry in ((ema, c_ema), (pol, c_pol)):
            evaluate_dev_validation(
                lambda m=expected_mod, c=ctl_cls: c(m, device=dev, amp=False),
                dev,
                steps=16,
                cache=shared_cache,
                specs=mini_specs,
                unit_scale=0.10,
                sim_device="cpu",
                verbose=False,
            )
            tr_name = mini_specs[0]["name"]
            assert cand_entry["audit"]["tracks"][tr_name]["candidate_losses"] == pytest.approx(
                shared_cache.last_audit["tracks"][tr_name]["candidate_losses"], rel=1e-5, abs=1e-5
            )

    # Verify CLI entrypoint writes JSON report cleanly for both default (EMA) and --no-ema
    out_ema = tmp_path / "cli_m3_ema.json"
    out_pol = tmp_path / "cli_m3_pol.json"
    assert _cli_main(["--ckpt", str(tmp_path / "m3.pt"), "--device", "cpu", "--sim-device", "cpu", "--steps", "12", "--unit-scale", "0.08", "--out", str(out_ema)]) == 0
    assert _cli_main(["--ckpt", str(tmp_path / "m3.pt"), "--device", "cpu", "--sim-device", "cpu", "--steps", "12", "--unit-scale", "0.08", "--no-ema", "--out", str(out_pol)]) == 0
    j_ema = json.loads(out_ema.read_text(encoding="utf-8"))
    j_pol = json.loads(out_pol.read_text(encoding="utf-8"))
    assert j_ema["candidates"][0]["weight_source"] == "policy_ema"
    assert j_pol["candidates"][0]["weight_source"] == "policy"
    assert j_ema["candidates"][0]["weight_sha256"] != j_pol["candidates"][0]["weight_sha256"]

    # Legacy policy-only checkpoint (no policy_ema): explicit fallback vs --strict-ema rejection
    legacy_only = tmp_path / "m2_policy_only.pt"
    pol_only = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8), max_lag=8)
    save_aio_m2_ckpt(str(legacy_only), pol_only, policy_ema=None, meta={"iter": 10})
    rep_fb = rescore_checkpoint_paths(
        [legacy_only], dev, steps=12, specs=mini_specs, unit_scale=0.10, sim_device="cpu", use_ema=True, strict_ema=False, verbose=False
    )
    assert rep_fb["candidates"][0]["weight_source"] == "policy"
    assert rep_fb["candidates"][0]["fallback_from_missing_ema"] is True
    with pytest.raises(KeyError, match="policy_ema"):
        rescore_checkpoint_paths(
            [legacy_only], dev, steps=12, specs=mini_specs, unit_scale=0.10, sim_device="cpu", use_ema=True, strict_ema=True, verbose=False
        )


def test_frozen_eval_three_layer_preflight_raw_only_and_missing_main_mean(tmp_path):
    """Issue #161: separate identity, raw runnability, and normalization; fail fast for bench selection; keep all units."""
    from aio.frozen_eval import (
        format_bench_summary_line,
        load_eval_track,
        load_eval_track_detailed,
        preflight_bench_suites,
        require_selectable_bench_preflight,
        summarize_bench_eval,
        summarize_raw_track_result,
    )
    from hflash.bench.pack import freeze_pack
    from hflash.bench.runner import PublicRunner
    from hflash.bench.scale import BENCH_VERSION, dumps_strict
    from hflash.control.oracle import compute_batch_sha256

    packs_dir = tmp_path / "packs"
    refs_dir = tmp_path / "refs"
    packs_dir.mkdir()
    refs_dir.mkdir()

    # Build two small verified frozen packs: one normalizable ("synth-12x5"), one with Hold tripped on 2 units ("mech-heldout")
    b_ok = hflash.build(4, seed=500_001, dims="12x5", device="cpu", dtype=torch.float32)
    b_ht = hflash.build(4, seed=500_002, dims="12x5", device="cpu", dtype=torch.float32)
    freeze_pack([b_ok], packs_dir / "synth-12x5_n4_w1.npz", suite_name="synth-12x5")
    freeze_pack([b_ht], packs_dir / "mech-heldout_n4_w1.npz", suite_name="mech-heldout")

    steps = 16
    refs_ok = {
        "version": BENCH_VERSION,
        "frozen": True,
        "suite": "synth-12x5",
        "steps": steps,
        "n_units": 4,
        "n_windows": 1,
        "unpaired": False,
        "batch_sha256": compute_batch_sha256([b_ok]),
        "hold_losses": [10.0, 12.0, 8.0, 9.0],
        "oracle_losses": [1.0, 2.0, 1.5, 1.0],
        "hold_failed": [False, False, False, False],
        "hold_tripped": [False, False, False, False],
    }
    refs_ht = {
        "version": BENCH_VERSION,
        "frozen": True,
        "suite": "mech-heldout",
        "steps": steps,
        "n_units": 4,
        "n_windows": 1,
        "unpaired": False,
        "batch_sha256": compute_batch_sha256([b_ht]),
        "hold_losses": [500.0, 10.0, 500.0, 12.0],
        "oracle_losses": [2.0, 1.0, 3.0, 1.5],
        "hold_failed": [False, False, False, False],
        "hold_tripped": [True, False, True, False],
    }
    (refs_dir / "synth-12x5_n4_w1_s16.refs.json").write_text(dumps_strict(refs_ok), encoding="utf-8")
    (refs_dir / "mech-heldout_n4_w1_s16.refs.json").write_text(dumps_strict(refs_ht), encoding="utf-8")

    suites = (
        ("synth-12x5", 4, "synth-12x5_n4_w1_s16.refs.json"),
        ("mech-heldout", 4, "mech-heldout_n4_w1_s16.refs.json"),
    )
    cache: dict = {}
    # Backward-compatible strict loader still rejects the Hold-tripped track
    assert load_eval_track(refs_dir, "mech-heldout", 4, "mech-heldout_n4_w1_s16.refs.json", steps, cache) is None

    # Detailed 3-layer loader separates identity+runnability from normalization
    tr_ht = load_eval_track_detailed(refs_dir, "mech-heldout", 4, "mech-heldout_n4_w1_s16.refs.json", steps, cache)
    assert tr_ht.identity_ok is True
    assert tr_ht.runnable is True
    assert tr_ht.normalizable is False
    assert tr_ht.hold_tripped_indices == [0, 2]
    assert tr_ht.batches is not None and tr_ht.batches[0].n == 4

    # Startup preflight reports 2/2 identity, 2/2 runnable, 1/2 normalizable, selection_ready=False
    pf = preflight_bench_suites(refs_dir, suites, steps=steps, cached_batches=cache, verbose=False)
    assert pf["selection_ready"] is False
    assert pf["n_identity_ok"] == 2 and pf["n_runnable"] == 2 and pf["n_normalizable"] == 1
    assert pf["raw_only_tracks"] == ["mech-heldout"]
    assert pf["blocking_tracks"] == ["mech-heldout"]

    # Default --select-by bench MUST fail fast before training; --select-by dev continues cleanly
    with pytest.raises(SystemExit, match="mech-heldout"):
        require_selectable_bench_preflight(pf, select_by="bench", run_name="test-run")
    require_selectable_bench_preflight(pf, select_by="dev", run_name="test-run")
    require_selectable_bench_preflight(pf, select_by="bench", run_name="test-run", allow_unselectable=True)

    # Raw-only rollout preserves ALL 4 units, reports first_event_steps/in_spec_pct/action_tv, and gives score=None
    raw_res = PublicRunner().run(tr_ht.batches, Hold(), steps=steps)
    assert raw_res.first_event_step is not None and raw_res.first_event_step.shape == (4,)
    raw_dict = summarize_raw_track_result(raw_res, tr_ht)
    assert raw_dict["status"] == "raw_only"
    assert raw_dict["score"] is None and raw_dict["med"] is None
    assert raw_dict["n_units"] == 4 and len(raw_dict["unit_losses"]) == 4
    assert raw_dict["hold_tripped_units"] == [0, 2]
    assert "in_spec_pct" in raw_dict and "action_tv" in raw_dict and len(raw_dict["first_event_steps"]) == 4

    # Incomplete bench writes main_mean=None (never -1e9 or a partial average pretending to be complete!)
    ev = {
        "synth-12x5": {"status": "scored", "score": 61.5, "med": 70.0, "loss": 3.0, "safe": 100.0},
        "mech-heldout": raw_dict,
    }
    meta_inc = summarize_bench_eval(ev, suites)
    assert meta_inc["complete"] is False
    assert meta_inc["main_mean"] is None
    assert meta_inc["partial_main_mean"] == pytest.approx(61.5)
    assert meta_inc["raw_only_tracks"] == ["mech-heldout"]
    assert "mech-heldout=RAW(" in format_bench_summary_line(ev)

    # Complete bench writes exact float main_mean
    meta_ok = summarize_bench_eval(ev, suites[:1])
    assert meta_ok["complete"] is True
    assert meta_ok["main_mean"] == pytest.approx(61.5)

    # End-to-end trainer CLI startup fails fast on default --select-by bench when frozen refs are incomplete
    from aio.m2_train import main as m2_train_main

    with pytest.raises(SystemExit, match="Aborting before training"):
        m2_train_main([
            "--out", str(tmp_path / "run_abort"),
            "--refs-dir", str(refs_dir),
            "--select-by", "bench",
            "--eval-every", "10",
            "--no-eval-full",
            "--d", "32",
            "--layers", "2",
            "--heads", "2",
            "--d-pair", "8",
            "--plan-iters", "1",
        ])


def test_resume_dev_migration_honors_ckpt_policy_cfg_lags_and_reload_parity(tmp_path):
    """Issue #179: trainer dev-selection migration must build each candidate from its own checkpoint
    `policy_cfg` (not `policy_template`), deduplicate on `(arch, policy_cfg, weights)`, verify reload
    parity before replacing files, and explicitly reject heterogeneous candidates when disallowed."""
    from aio.dev_val import rescore_checkpoint_paths
    from aio.m3_net import AIOM3Net, save_aio_m3_ckpt

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        mini_specs = (DEV_VAL_SPECS[0],)
        tr_name = mini_specs[0]["name"]
        custom_lags = (1, 3, 7, 11, 15, 23, 31, 47, 63, 79, 103, 128)
        new_id = dev_eval_id(steps=72, specs=mini_specs, unit_scale=0.125, sim_device="cpu", eval_device="cpu", amp=False)

        # 1. Exact M.2 & M.3 mismatched-lags repro: before == migrated == disk-reloaded on every unit!
        for tag, net_cls, save_fn in (
            ("m2", AIOM2Net, save_aio_m2_ckpt),
            ("m3", AIOM3Net, save_aio_m3_ckpt),
        ):
            torch.manual_seed(900202)
            run_dir = tmp_path / f"repro_{tag}"
            run_dir.mkdir()
            pol_ckpt = net_cls(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, lags=custom_lags)
            pol_tmpl = net_cls(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2)
            assert pol_ckpt.lags != pol_tmpl.lags

            leg_meta = {"best_dev": 91.0, "best_dev_id": "legacy", "iter": 66, "eval_source": "policy"}
            ckpt_p = run_dir / "best_dev.pt"
            save_fn(str(ckpt_p), pol_ckpt, policy_ema=None, meta=leg_meta)

            shared_cache = DevValCache(steps=72)
            rep_before = rescore_checkpoint_paths(
                [ckpt_p], dev, steps=72, cache=shared_cache, specs=mini_specs, unit_scale=0.125,
                sim_device="cpu", amp=False, use_ema=False, verbose=False,
            )
            c_before = rep_before["candidates"][0]

            best_dev, _, rows = _resume_dev_selection_state(
                dict(leg_meta),
                best_dev_id=new_id,
                reset_best=False,
                start_iter=66,
                out_dir=run_dir,
                select_by="bench",
                dev_val_every=60,
                dev_val_steps=72,
                policy_template=pol_tmpl,
                device=dev,
                amp=False,
                eval_ema=False,
                sim_device="cpu",
                dev_val_cache=shared_cache,
                run_name=f"repro-{tag}",
                rescore_legacy_candidates=True,
                specs=mini_specs,
                unit_scale=0.125,
                allow_cross_config=True,
                verbose=False,
            )
            rep_after = rescore_checkpoint_paths(
                [ckpt_p], dev, steps=72, cache=shared_cache, specs=mini_specs, unit_scale=0.125,
                sim_device="cpu", amp=False, use_ema=False, verbose=False,
            )
            c_after = rep_after["candidates"][0]

            assert len(rows) == 1
            assert round(best_dev, 2) == c_before["dev_main"] == c_after["dev_main"]
            assert rows[0]["policy_cfg_sha256"] == c_before["policy_cfg_sha256"] == c_after["policy_cfg_sha256"]
            assert rows[0]["weight_sha256"] == c_before["weight_sha256"] == c_after["weight_sha256"]
            assert rows[0]["weight_source"] == "policy" == c_after["weight_source"]
            loss_before = c_before["audit"]["tracks"][tr_name]["candidate_losses"]
            loss_migrated = rows[0]["dev_audit"]["tracks"][tr_name]["candidate_losses"]
            loss_after = c_after["audit"]["tracks"][tr_name]["candidate_losses"]
            assert loss_before == pytest.approx(loss_migrated, rel=1e-6, abs=1e-6)
            assert loss_after == pytest.approx(loss_migrated, rel=1e-6, abs=1e-6)

        # 2. Same weights + DIFFERENT lags across best_dev.pt & best.pt MUST NOT be falsely deduplicated!
        torch.manual_seed(900202)
        dual_dir = tmp_path / "dual_lags"
        dual_dir.mkdir()
        pol_a = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, lags=custom_lags)
        pol_b = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2)
        pol_b.load_state_dict(pol_a.state_dict(), strict=True)  # identical parameter bytes, different non-persistent lags!
        leg_meta = {"best_dev": 91.0, "best_dev_id": "legacy", "iter": 66, "eval_source": "policy"}
        save_aio_m2_ckpt(str(dual_dir / "best_dev.pt"), pol_a, policy_ema=None, meta=leg_meta)
        save_aio_m2_ckpt(str(dual_dir / "best.pt"), pol_b, policy_ema=None, meta=leg_meta)

        dual_cache = DevValCache(steps=48)
        dual_id = dev_eval_id(steps=48, specs=mini_specs, unit_scale=0.125, sim_device="cpu", eval_device="cpu", amp=False)
        best_dual, _, dual_rows = _resume_dev_selection_state(
            dict(leg_meta),
            best_dev_id=dual_id,
            reset_best=False,
            start_iter=66,
            out_dir=dual_dir,
            select_by="dev",
            dev_val_every=60,
            dev_val_steps=48,
            policy_template=pol_b,
            device=dev,
            amp=False,
            eval_ema=False,
            sim_device="cpu",
            dev_val_cache=dual_cache,
            run_name="dual-lags",
            rescore_legacy_candidates=True,
            specs=mini_specs,
            unit_scale=0.125,
            allow_cross_config=True,
            verbose=False,
        )
        assert len(dual_rows) == 2
        assert dual_rows[0]["weight_sha256"] == dual_rows[1]["weight_sha256"]
        assert dual_rows[0]["policy_cfg_sha256"] != dual_rows[1]["policy_cfg_sha256"]
        assert round(best_dual, 2) == max(r["dev_main"] for r in dual_rows)

        # 3. When allow_cross_config=False, heterogeneous candidate is explicitly rejected & original file preserved!
        strict_dir = tmp_path / "strict_cfg"
        strict_dir.mkdir()
        strict_ckpt = strict_dir / "best_dev.pt"
        save_aio_m2_ckpt(str(strict_ckpt), pol_a, policy_ema=None, meta=leg_meta)
        orig_bytes = strict_ckpt.read_bytes()
        best_strict, _, strict_rows = _resume_dev_selection_state(
            dict(leg_meta),
            best_dev_id=dual_id,
            reset_best=False,
            start_iter=66,
            out_dir=strict_dir,
            select_by="bench",
            dev_val_every=60,
            dev_val_steps=48,
            policy_template=pol_b,
            device=dev,
            amp=False,
            eval_ema=False,
            sim_device="cpu",
            dev_val_cache=dual_cache,
            run_name="strict-cfg",
            rescore_legacy_candidates=True,
            specs=mini_specs,
            unit_scale=0.125,
            allow_cross_config=False,
            verbose=False,
        )
        assert best_strict < -1e8
        assert len(strict_rows) == 1 and strict_rows[0]["kind"] == "dev_val_rescore_rejected"
        assert strict_rows[0]["reason"] == "incompatible_policy_cfg"
        assert strict_ckpt.read_bytes() == orig_bytes
    finally:
        torch.set_num_threads(prev_threads)


def test_blind_audit_364_static_mpc_matched_nominal_calibration_and_telemetry(monkeypatch):
    """Issue #364: StaticLinearMPC step matrix must cancel nominal drift via matched-time differences,
    raise on calibration ODE failure, and expose per-episode trips & invalid-reference status."""
    steam = _make_ext_coupled_steam_header()
    S_def = _build_static_linear_mpc_step_matrix(steam, horizon=24)
    S_one = _build_static_linear_mpc_step_matrix(steam, horizon=24, eps=1e-3, central_diff=False)
    S_1e4 = _build_static_linear_mpc_step_matrix(steam, horizon=24, eps=1e-4, central_diff=True)
    S_1e5 = _build_static_linear_mpc_step_matrix(steam, horizon=24, eps=1e-5, central_diff=True)

    # Exact closed-form analytical step-24 response of feedwater -> apparent drum level (T = 24 * 0.4 = 9.6)
    T = 24.0 * steam.dt
    analytic_fw_to_level = (
        (0.45 * 0.85 / 0.03) * (1.0 - math.exp(-0.03 * T))
        - 0.42 * 0.48 * (1.0 - math.exp(-T / 1.8))
    )
    assert abs(S_def[-1, 2, 1] - analytic_fw_to_level) < 2e-4
    # Letdown valve (col 2) and attemperator spray (col 3) have zero causal path to apparent drum level
    assert abs(S_def[-1, 2, 2]) < 1e-5
    assert abs(S_def[-1, 2, 3]) < 1e-5
    # Central difference, one-sided matched-nominal, and eps=1e-4/1e-5 all agree closely
    assert float(np.max(np.abs(S_def - S_one))) < 2e-3
    assert float(np.max(np.abs(S_def - S_1e4))) < 5e-4
    assert float(np.max(np.abs(S_def - S_1e5))) < 5e-4

    # Actuator-bound one-sided fallback (both lower and upper boundary) works without leaving [u_lo, u_hi]
    u_lo_pin = steam.u0.copy()
    u_lo_pin[0] = steam.u_lo[0]
    u_hi_pin = steam.u0.copy()
    u_hi_pin[1] = steam.u_hi[1]
    S_lo = _build_static_linear_mpc_step_matrix(replace(steam, u0=u_lo_pin), horizon=4)
    S_hi = _build_static_linear_mpc_step_matrix(replace(steam, u0=u_hi_pin), horizon=4)
    assert np.all(np.isfinite(S_lo)) and np.all(np.isfinite(S_hi))

    # Solver failure during calibration must raise explicitly (never silently consume a failed solve_ivp)
    class _FailSol:
        success = False
        message = "injected BDF failure"
        y = np.zeros((steam.nx, 1), dtype=np.float64)

    monkeypatch.setattr(blind_audit, "solve_ivp", lambda *a, **kw: _FailSol())
    with pytest.raises(RuntimeError, match="calibration ODE solver failed"):
        _build_static_linear_mpc_step_matrix(steam, horizon=4)
    monkeypatch.undo()

    # Invalid StaticLinearMPC reference (loss >= Hold) must be flagged and NEVER fabricated into clipped 150.0
    class _BrokenRefMPC:
        def __init__(self, spec):
            self.spec = spec
        def reset(self):
            pass
        def act_du(self, y_meas, sp):
            return self.spec.slew.copy()  # drives actuators to rail -> trips / worse than Hold

    class _ZeroCtl:
        def reset(self, spec):
            pass
        def act(self, obs):
            return torch.zeros_like(obs["mv_mask"])

    monkeypatch.setattr(blind_audit, "_ExternalStaticLinearMPC", _BrokenRefMPC)
    ext = run_external_scipy_audit(_ZeroCtl, audit_seed=888_123, steps=40, episodes_per_plant=1)
    monkeypatch.undo()

    assert ext["calibration"]["method"] == "matched_nominal_central_diff"
    assert ext["total_episodes"] == 3
    assert ext["static_mpc_worse_than_hold_episodes"] >= 1
    assert ext["static_mpc_reference_invalid_episodes"] >= 1
    for pdata in ext["plants"].values():
        assert len(pdata["episodes"]) == 1
        ep = pdata["episodes"][0]
        assert set(ep["hold"].keys()) >= {"loss", "safe", "first_trip_step", "trip_reason"}
        assert set(ep["static_mpc"].keys()) >= {"loss", "safe", "first_trip_step", "trip_reason"}
        assert set(ep["model"].keys()) >= {"loss", "safe", "first_trip_step", "trip_reason"}
        if not ep["static_mpc_reference_valid"]:
            assert ep["recovery_vs_static_mpc"] is None


def test_blind_audit_365_isolation_lifecycle_and_three_way_semantics():
    """Issue #365: Preserve simulator-object isolation checks across fresh/reset/act stages,
    never mislabel them as zero_formula_passed, and verify 3-way semantic contrast."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # 1) Explicit hand-written Proportional controller (zero neural parameters)
        class _Proportional:
            def reset(self, spec):
                pass
            def act(self, obs):
                z = obs["cv_target"] - obs["cv_value"]
                u = (obs["pairing"].transpose(-2, -1) @ z.unsqueeze(-1)).squeeze(-1)
                return (0.12 * obs["gain_sign"] * u).clamp(-1.0, 1.0)

        # 2) Pure public-input explicit MPC-like damped multi-variable gain law (no sim internals, no NN)
        class _PublicLinearLaw:
            def reset(self, spec):
                self._prev_u = None
            def act(self, obs):
                err = obs["cv_target"] - obs["cv_value"]
                de = obs["cv_value"] - obs["cv_prev"]
                P = obs["pairing"]
                cmd = (P.transpose(-2, -1) @ (0.20 * err - 0.08 * de).unsqueeze(-1)).squeeze(-1)
                act = (obs["gain_sign"] * cmd).clamp(-1.0, 1.0)
                self._prev_u = act.detach().clone()
                return act

        # 3) Real neural AIOM2Controller
        tiny_pol = AIOM2Net(d=16, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1, window=8, lags=(1, 2), max_lag=2)
        tiny_pol.eval()

        for label, factory in (
            ("explicit-P", _Proportional),
            ("public-linear-law", _PublicLinearLaw),
            ("neural-m2", lambda: AIOM2Controller(tiny_pol, device=torch.device("cpu"), amp=False)),
        ):
            rep = run_blind_release_audit(
                factory,
                model_name=label,
                audit_seed=1_184_001_433,
                device=torch.device("cpu"),
                scipy_steps=16,
                scipy_episodes=1,
                mimo_steps=16,
                mimo_units=2,
                check_isolation=True,
            )
            assert rep["audit_version"] == "blind-release-audit-v3"
            assert "deployment_purity" not in rep
            assert "zero_formula_passed" not in rep["simulator_isolation"]
            assert rep["simulator_isolation"]["no_sim_internal_ref"] is True
            assert rep["simulator_isolation"]["forbidden_ref"] is None
            assert rep["simulator_isolation"]["checked_stages"] == ["fresh", "after_reset", "after_act"]
            for st in ("fresh", "after_reset", "after_act"):
                assert rep["simulator_isolation"]["stage_results"][st]["checked"] is True
                assert rep["simulator_isolation"]["stage_results"][st]["passed"] is True
            assert rep["policy_provenance"]["control_law_audit"] == "unverified"

        # Build real forbidden simulator objects for lifecycle leak tests
        sim_batch = hflash.build(2, seed=20_269_101, dims=(4, 2), device=torch.device("cpu"))
        sim_state = hflash.reset(sim_batch)
        ext_spec = _make_ext_fouling_multi_evap()

        # Leak stage A: forbidden reference already present at fresh construction
        class _LeakFresh:
            def __init__(self):
                self.leaked = ext_spec
            def reset(self, spec):
                pass
            def act(self, obs):
                return torch.zeros_like(obs["mv_mask"])

        rep_fresh = run_blind_release_audit(
            _LeakFresh,
            model_name="leak-fresh",
            audit_seed=1_184_001_434,
            device=torch.device("cpu"),
            scipy_steps=8,
            scipy_episodes=1,
            mimo_steps=8,
            mimo_units=2,
            check_isolation=True,
        )
        assert rep_fresh["verdict"] == "FAIL_ISOLATION"
        assert rep_fresh["simulator_isolation"]["no_sim_internal_ref"] is False
        assert rep_fresh["simulator_isolation"]["forbidden_ref"] == "fresh:ExternalPlantSpec"

        # Leak stage B: clean at fresh init, attaches SimState during reset()
        class _LeakAfterReset:
            def reset(self, spec):
                self.leaked = sim_state
            def act(self, obs):
                return torch.zeros_like(obs["mv_mask"])

        rep_reset = run_blind_release_audit(
            _LeakAfterReset,
            model_name="leak-reset",
            audit_seed=1_184_001_435,
            device=torch.device("cpu"),
            scipy_steps=8,
            scipy_episodes=1,
            mimo_steps=8,
            mimo_units=2,
            check_isolation=True,
        )
        assert rep_reset["verdict"] == "FAIL_ISOLATION"
        assert rep_reset["simulator_isolation"]["stage_results"]["fresh"]["passed"] is True
        assert rep_reset["simulator_isolation"]["stage_results"]["after_reset"]["passed"] is False
        assert rep_reset["simulator_isolation"]["forbidden_ref"] == "after_reset:SimState"

        # Leak stage C: clean at fresh & reset, hides ProcessBatch in __slots__ during act()
        class _LeakAfterActSlotted:
            __slots__ = ("_hidden",)
            def __init__(self):
                self._hidden = None
            def reset(self, spec):
                self._hidden = None
            def act(self, obs):
                self._hidden = sim_batch
                return torch.zeros_like(obs["mv_mask"])

        rep_act = run_blind_release_audit(
            _LeakAfterActSlotted,
            model_name="leak-act",
            audit_seed=1_184_001_436,
            device=torch.device("cpu"),
            scipy_steps=8,
            scipy_episodes=1,
            mimo_steps=8,
            mimo_units=2,
            check_isolation=True,
        )
        assert rep_act["verdict"] == "FAIL_ISOLATION"
        assert rep_act["simulator_isolation"]["stage_results"]["fresh"]["passed"] is True
        assert rep_act["simulator_isolation"]["stage_results"]["after_reset"]["passed"] is True
        assert rep_act["simulator_isolation"]["stage_results"]["after_act"]["passed"] is False
        assert rep_act["simulator_isolation"]["forbidden_ref"] == "after_act:ProcessBatch"
    finally:
        torch.set_num_threads(prev_threads)


def test_blind_audit_368_static_mpc_free_response_tail_and_saturated_du_accounting():
    """Issue #368: StaticLinearMPC must include full constant-tail free-response increments up to N-1,
    separate proposal from applied-command history under position saturation, and support N > H."""
    Original = blind_audit._ExternalStaticLinearMPC

    def _step_fn(spec, horizon):
        if horizon == 3:
            return np.array([0.25, 1.0, 1.0], dtype=np.float64)[:, None, None]
        if horizon == 5:
            return np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)[:, None, None]
        raise AssertionError(f"Unexpected horizon {horizon}")

    f = Original.__init__

    class _KnownMPC(Original):
        __init__ = FunctionType(
            f.__code__,
            dict(f.__globals__, _build_static_linear_mpc_step_matrix=_step_fn),
            f.__name__,
            f.__defaults__,
            f.__closure__,
        )

    spec = SimpleNamespace(
        ncv=1,
        nmv=1,
        band=np.ones(1),
        slew=np.ones(1),
        u_lo=np.zeros(1),
        u_hi=np.ones(1),
    )

    # 1. Exact DMC free-response tail (Bug 1): H=3, S=[0.25, 1, 1], past move=+1 -> y_free=[1, 1, 1]
    a = _KnownMPC(spec, horizon=3, ctrl_h=1, move_w=0.8)
    assert a.act_du(np.array([0.0]), np.array([1.5]))[0] == pytest.approx(1.0)
    y = np.array([0.25])
    sp = np.array([0.85])
    np.testing.assert_allclose(a.free_response(y)[:, 0], np.array([1.0, 1.0, 1.0]), atol=1e-12)
    u = a.act_du(y, sp)
    exact = a.K_gain @ (sp - np.ones(3))
    assert float(u.item()) == pytest.approx(float(exact.item()), abs=1e-12)
    assert float(u.item()) < 0.0  # exact negative pullback (-0.124884), NOT buggy +0.152636

    # 2. Separate proposal & applied-command accounting under position saturation (Bug 2)
    b = _KnownMPC(spec, horizon=3, ctrl_h=1, move_w=0.8)
    asked = b.propose_du(np.array([1.0]), np.array([1.8]))
    assert float(asked.item()) > 0.5
    assert float(b.du_hist[0].item()) == 0.0  # propose_du does not mutate du_hist
    actual = np.clip(1.0 + asked, spec.u_lo, spec.u_hi) - 1.0
    b.record_applied_du(actual)
    assert float(b.du_hist[0].item()) == pytest.approx(0.0, abs=1e-12)
    next_after_sat = b.propose_du(np.array([1.0]), np.array([1.1]))
    fresh_next = _KnownMPC(spec, horizon=3, ctrl_h=1, move_w=0.8).propose_du(np.array([1.0]), np.array([1.1]))
    assert float(next_after_sat.item()) == pytest.approx(float(fresh_next.item()), abs=1e-12)
    assert float(next_after_sat.item()) > 0.0  # holds at upper bound (+0.083256), NOT spurious -0.147797

    # Also verify act_du(..., u_cmd=...) clips and records applied command directly
    b2 = _KnownMPC(spec, horizon=3, ctrl_h=1, move_w=0.8)
    applied = b2.act_du(np.array([1.0]), np.array([1.8]), u_cmd=np.array([1.0]))
    assert float(applied.item()) == pytest.approx(0.0, abs=1e-12)
    assert float(b2.du_hist[0].item()) == pytest.approx(0.0, abs=1e-12)

    # 3. Decoupled step_horizon N > H (slow dynamics): H=3, N=5, S=[0.2,0.4,0.6,0.8,1.0]
    c = _KnownMPC(spec, horizon=3, ctrl_h=1, move_w=0.8, step_horizon=5)
    c.record_applied_du(np.array([1.0]))
    # Measured y=0.2 (1 step after +1 move) -> next 3 free-response steps are [0.4, 0.6, 0.8]
    np.testing.assert_allclose(c.free_response(np.array([0.2]))[:, 0], np.array([0.4, 0.6, 0.8]), atol=1e-12)
    c.record_applied_du(np.array([0.0]))
    # Now 2 steps after +1 move, measured y=0.4 -> next 3 free-response steps are [0.6, 0.8, 1.0]
    np.testing.assert_allclose(c.free_response(np.array([0.4]))[:, 0], np.array([0.6, 0.8, 1.0]), atol=1e-12)

    # 4. End-to-end episode reports pos_sat_steps and records clipped du_applied in run_external_scipy_audit
    class _ZeroCtl:
        def reset(self, spec):
            pass
        def act(self, obs):
            return torch.zeros_like(obs["mv_mask"])

    ext = run_external_scipy_audit(_ZeroCtl, audit_seed=888_234, steps=60, episodes_per_plant=1, mpc_step_horizon=24)
    assert ext["calibration"]["free_response_tail"] == "constant_plateau_full_N"
    assert ext["calibration"]["du_history_accounting"] == "applied_clipped_command"
    assert ext["calibration"]["step_horizon"] == 24
    assert "static_mpc_pos_sat_episodes" in ext and "static_mpc_pos_sat_steps" in ext
    for pdata in ext["plants"].values():
        assert "pos_sat_steps" in pdata["episodes"][0]["static_mpc"]
        assert "pos_sat_steps" in pdata["episodes"][0]["model"]


def test_blind_audit_371_provenance_tensor_sha_and_zero_evidence_split():
    """Issue #371: Canonical FP32 tensor SHA256 must be container/order-independent, reports must carry
    runtime provenance, and paired vs. zero-directional-evidence blind episodes must be reported separately."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        t1 = torch.tensor([[1.0, -2.5], [0.25, 3.0]], dtype=torch.float32)
        t2 = torch.tensor([0.5, -0.75, 4.0], dtype=torch.float32)
        sha_a, n_a, p_a = canonical_tensor_sha256({"b": t2, "a": t1})
        sha_b, n_b, p_b = canonical_tensor_sha256({"a": t1.to(torch.float64), "b": t2.clone()})
        assert sha_a == sha_b and len(sha_a) == 64
        assert n_a == n_b == 2 and p_a == p_b == 7

        # Odd-equivariant AIOM2Controller on centered zero-evidence blind steam_header outputs exact 0
        # at threads=1, whereas a controlled non-centered offset or weak prior breaks symmetry cleanly.
        torch.manual_seed(371)
        tiny_pol = AIOM2Net(d=16, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1, window=8, lags=(1, 2), max_lag=2).eval()
        steam = _make_ext_coupled_steam_header()
        r_sym = blind_audit._run_external_episode(
            steam,
            "model",
            ctl=AIOM2Controller(tiny_pol, device=torch.device("cpu"), amp=False),
            mpc_ref=None,
            rng_seed=99903086479,
            steps=24,
            unpaired=True,
        )
        assert r_sym["max_abs_action"] == 0.0
        assert r_sym["first_any_nonzero_step"] is None
        assert r_sym["first_nonzero_action_step"] is None

        # Controlled small offset breaks reflection symmetry cleanly (u0 != midpoint -> moves at step 0!)
        u_off = steam.u0.copy()
        u_off[0] = 0.55
        r_off = blind_audit._run_external_episode(
            replace(steam, u0=u_off),
            "model",
            ctl=AIOM2Controller(tiny_pol, device=torch.device("cpu"), amp=False),
            mpc_ref=None,
            rng_seed=99903086479,
            steps=12,
            unpaired=True,
        )
        assert r_off["first_nonzero_action_step"] == 0 and r_off["max_abs_action"] > 1e-4

        # Full audit report emits runtime provenance and explicit paired / unpaired / zero_directional_evidence splits
        rep = run_blind_release_audit(
            lambda: AIOM2Controller(tiny_pol, device=torch.device("cpu"), amp=False),
            model_name="tiny-m2-371",
            audit_seed=1_184_001_371,
            device=torch.device("cpu"),
            scipy_steps=16,
            scipy_episodes=2,
            mimo_steps=16,
            mimo_units=2,
            check_isolation=True,
        )
        assert rep["runtime"]["cpu_threads"] == 1
        assert rep["runtime"]["torch_version"] == torch.__version__
        assert "AIOM2Controller" in rep["runtime"]["controller_class"]
        ext = rep["blind_external_scipy_ode"]
        assert ext["paired_summary"]["episodes"] == 3
        assert ext["unpaired_summary"]["episodes"] == 3
        assert ext["zero_directional_evidence_summary"]["episodes"] == 3
        for pdata in ext["plants"].values():
            assert pdata["episodes"][0]["zero_directional_evidence"] is False
            assert pdata["episodes"][1]["zero_directional_evidence"] is True
            assert "first_nonzero_action_step" in pdata["episodes"][1]["model"]
    finally:
        torch.set_num_threads(prev_threads)
