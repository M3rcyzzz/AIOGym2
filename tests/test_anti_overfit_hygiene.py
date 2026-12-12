"""Tests for anti-overfitting training hygiene, dev-split model selection, and sealed external blind audit."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

import hflash
from aio.blind_audit import assert_fresh_audit_seed, run_blind_release_audit
from aio.dev_val import DEV_VAL_SPECS, DevValCache, evaluate_dev_validation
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
