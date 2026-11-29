"""End-to-end integration tests across all hflash modules: facade, suites, packs, runners, baselines, and FrozenScale."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest
import torch

import hflash
from hflash.bench.scale import BENCH_VERSION, SCORECARD_SCHEMA, dumps_strict
from hflash.envs.single_env import observe_with_units


# ==============================================================================
# 1. Top-level facade (`hflash/__init__.py`) completeness check
# ==============================================================================
def test_top_level_facade_exports_all_high_frequency_apis():
    required = [
        "__version__",
        "make",
        "make_vec",
        "DiffEnv",
        "build",
        "build_mech",
        "build_val_slices_v2",
        "next_window",
        "reset",
        "resume",
        "observe",
        "step",
        "step_pure",
        "physics_state",
        "detach_state",
        "freeze_mech",
        "thaw_mech",
        "get_plant",
        "list_plants",
        "FAMILIES",
        "MIXTURES",
        "GradConfig",
        "FaultSpec",
        "ProcessBatch",
        "SimState",
        "PublicSpec",
        "Hold",
        "SIMCPI",
        "StaticMPC",
        "StepTestMPC",
        "AdaptiveMPC",
        "OracleNMPC",
        "ExactLinearNow",
        "TeacherSidecar",
        "FrozenScale",
        "PublicRunner",
        "PrivilegedRunner",
        "conform",
        "list_suites",
        "get_suite",
        "build_suite_batches",
    ]
    for name in required:
        assert hasattr(hflash, name), f"Missing top-level export hflash.{name}"
        assert name in hflash.__all__, f"hflash.{name} missing from hflash.__all__"

    assert isinstance(hflash.__version__, str) and len(hflash.__version__) >= 5
    assert len(hflash.FAMILIES) == 8
    assert len(hflash.MIXTURES) == 4
    assert len(hflash.list_plants()) == 38
    assert len(hflash.list_suites()) == 10


# ==============================================================================
# 2. Cross-module `build_suite_batches` + `freeze_pack`/`thaw_pack` (linear & mech)
# ==============================================================================
@pytest.mark.parametrize(
    "suite_name,n_units,n_windows,steps",
    [
        ("synth-12x5", 4, 2, 16),
        pytest.param("mech-dev", 3, 2, 10, marks=pytest.mark.slow),
        pytest.param("mech-heldout", 3, 2, 10, marks=pytest.mark.slow),
        ("shift-12x5", 4, 2, 16),
        ("fault-12x5", 4, 1, 16),
        ("unpaired-12x5", 4, 1, 16),
    ],
)
def test_build_suite_batches_freeze_thaw_and_rollout_determinism(
    tmp_path: pathlib.Path,
    suite_name: str,
    n_units: int,
    n_windows: int,
    steps: int,
):
    spec = hflash.get_suite(suite_name)
    batches = hflash.build_suite_batches(suite_name, n_units=n_units, n_windows=n_windows, seed=spec.seed)
    assert len(batches) == n_windows
    for b in batches:
        assert isinstance(b, hflash.ProcessBatch)
        assert b.n == n_units

    if suite_name == "fault-12x5":
        assert batches[0].faults is not None and bool(batches[0].faults.active.any())
    if suite_name == "unpaired-12x5":
        assert batches[0].meta.get("unpaired") is True
    if suite_name in ("mech-dev", "mech-heldout"):
        assert len(batches[0].mech_groups) >= 1
        # Multi-window continuation must preserve the EXACT same plant names across windows
        assert batches[0].meta["plant_names"] == batches[1].meta["plant_names"]

    # Freeze and thaw through unified `freeze_pack` / `thaw_pack`
    pack_path = tmp_path / f"{suite_name}.npz"
    entry = hflash.freeze_pack(batches, pack_path, suite_name=suite_name)
    assert pack_path.exists() and entry["windows"] == n_windows and entry["n"] == n_units
    thawed, _ = hflash.thaw_pack(pack_path)
    assert len(thawed) == n_windows

    # Bit-for-bit identical rollout between original and thawed batches under PublicRunner
    runner = hflash.PublicRunner(unpaired=spec.unpaired)
    res_orig = runner.run(batches, hflash.Hold(), steps=steps)
    res_thaw = runner.run(thawed, hflash.Hold(), steps=steps)
    assert torch.equal(res_orig.window_losses, res_thaw.window_losses)
    assert torch.equal(res_orig.unit_losses, res_thaw.unit_losses)
    assert torch.isfinite(res_orig.unit_losses).all()

    # For mechanistic suites, also verify built-in pack serializer (use_mech_builder=False) preserves phys_map
    if suite_name == "mech-dev":
        pack_native = tmp_path / "mech_dev_native.npz"
        hflash.freeze_pack(batches, pack_native, suite_name=suite_name, use_mech_builder=False)
        thawed_native, _ = hflash.thaw_pack(pack_native)
        assert "phys_map" in thawed_native[0].meta
        st_m = hflash.reset(thawed_native[0])
        obs_p = hflash.observe(thawed_native[0], st_m, 0, units="physical")
        obs_alias = observe_with_units(thawed_native[0], st_m, 0, units="physical")
        assert torch.isfinite(obs_p["cv_value"]).all()
        assert torch.equal(obs_p["cv_value"], obs_alias["cv_value"])
        res_native = runner.run(thawed_native, hflash.Hold(), steps=steps)
        assert torch.equal(res_orig.window_losses, res_native.window_losses)


@pytest.mark.slow
def test_distillation_columns_btcol_meoh_debut_build_and_freeze_thaw(tmp_path: pathlib.Path):
    """Regression guard: flow.column outputs (notably Qc range/band) must be plain floats, not E nodes."""
    batch = hflash.build_mech(3, plants=["btcol", "meoh", "debut"], seed=12345)
    assert batch.n == 3
    pack = tmp_path / "distill_cols.npz"
    hflash.freeze_mech(batch, pack)
    thawed = hflash.thaw_mech(pack)
    res_a = hflash.PublicRunner().run([batch], hflash.Hold(), steps=8)
    res_b = hflash.PublicRunner().run([thawed], hflash.Hold(), steps=8)
    assert torch.equal(res_a.unit_losses, res_b.unit_losses)


# ==============================================================================
# 3. Full end-to-end AIOGym-Bench H5 evaluation across suites, controllers, & FrozenScale
# ==============================================================================
@pytest.mark.slow
@pytest.mark.parametrize(
    "suite_name,n_units,steps,nmpc_every",
    [
        ("synth-12x5", 4, 80, 3),
        ("mech-dev", 3, 28, 4),
        ("mech-heldout", 3, 28, 4),
        ("shift-12x5", 4, 80, 3),
        ("fault-12x5", 4, 80, 3),
        ("unpaired-12x5", 4, 80, 3),
    ],
)
def test_end_to_end_suites_runners_baselines_and_scorecards(
    tmp_path: pathlib.Path,
    suite_name: str,
    n_units: int,
    steps: int,
    nmpc_every: int,
):
    spec = hflash.get_suite(suite_name)
    batches = hflash.build_suite_batches(suite_name, n_units=n_units, n_windows=1, seed=spec.seed + 17)

    # Freeze & thaw before evaluation (mirroring official frozen-pack workflow)
    pack_path = tmp_path / f"{suite_name}_eval.npz"
    entry = hflash.freeze_pack(batches, pack_path, suite_name=suite_name)
    eval_batches, _ = hflash.thaw_pack(pack_path, expected_sha256=entry["sha256"])

    # Compute causal 100-point Oracle-Anchor (`min(OracleNMPC, ExactLinearNow)`) + 0-point Hold anchor
    refs = hflash.compute_frozen_oracle_anchor(
        eval_batches,
        steps=steps,
        oracle_cfg=dict(horizon=10, iters=3, every=nmpc_every),
        exact_cfg=dict(horizon=20),
        include_hold=True,
        suite_name=suite_name,
    )
    scale = hflash.FrozenScale.from_refs_dict(refs)

    pub = hflash.PublicRunner(unpaired=spec.unpaired)
    priv = hflash.PrivilegedRunner(unpaired=spec.unpaired)

    # Run all public reference controllers + privileged ExactLinearNow
    controllers = [
        ("hold", hflash.Hold(), pub, False),
        ("simc_pi", hflash.SIMCPI.from_batch(eval_batches[0], horizon=30), pub, False),
        ("static_mpc", hflash.StaticMPC.from_batch(eval_batches[0], horizon=30), pub, False),
        ("adaptive_mpc", hflash.AdaptiveMPC.from_batch(eval_batches[0], horizon=30), pub, False),
        ("exact_linear_now", hflash.ExactLinearNow(horizon=20), priv, True),
    ]

    scorecards: dict[str, dict] = {}
    for name, ctl, runner, is_priv in controllers:
        res = runner.run(eval_batches, ctl, steps=steps)
        assert res.privileged is is_priv
        assert torch.isfinite(res.unit_losses).all()
        card = scale.scorecard(
            res.unit_losses,
            safe_pct=res.safe_pct,
            in_spec_pct=res.in_spec_pct,
            controller=name,
            privileged=res.privileged,
            official=True,
            is_integrating=res.is_integrating,
            pre_event_losses=res.pre_event_losses,
            post_event_losses=res.post_event_losses,
        )
        # Strict JSON roundtrip (rejects NaN / Infinity)
        encoded = dumps_strict(card)
        decoded = json.loads(encoded)
        assert decoded["schema"] == SCORECARD_SCHEMA
        assert decoded["version"] == BENCH_VERSION
        assert decoded["suite"] == suite_name
        assert decoded["privileged"] is is_priv
        assert decoded["official"] is True
        for key in ("aiogym_score", "worst10", "safe_pct", "in_spec_pct", "mean_loss", "iqm", "ci95"):
            assert key in decoded
        scorecards[name] = decoded

    # Hold anchor always scores exact 0.0; Oracle-Anchor scores exact tau_floor-regularized recovery
    # (exact 100.0 on every unit whose Hold-Oracle gap >= tau_floor)
    oracle_card = scale.scorecard(
        refs["oracle_losses"],
        safe_pct=refs["oracle_safe_pct"],
        in_spec_pct=refs["oracle_in_spec_pct"],
        controller="oracle_anchor",
        privileged=True,
        official=True,
    )
    assert 0.0 <= refs["oracle_in_spec_pct"] <= 100.0
    assert math.isclose(scorecards["hold"]["aiogym_score"], 0.0, abs_tol=1e-4)
    gaps = scale.hold_losses - scale.oracle_losses
    expected_oracle_score = float(np.mean(100.0 * gaps / np.maximum(gaps, scale.tau_floor)))
    assert math.isclose(oracle_card["aiogym_score"], expected_oracle_score, abs_tol=1e-4)
    assert oracle_card["mean_loss"] <= scorecards["hold"]["mean_loss"] + 1e-9
    # Every excited unit (gap >= tau_floor) achieves exact 100.0 under Oracle-Anchor
    raw_s = np.asarray(oracle_card["per_unit_raw_score"], dtype=np.float64)
    shaped_s = np.asarray(oracle_card["per_unit_score"], dtype=np.float64)
    excited = gaps >= scale.tau_floor
    if bool(excited.any()):
        assert np.allclose(raw_s[excited], 100.0, atol=1e-4)
        assert np.allclose(shaped_s[excited], 100.0, atol=1e-4)

    # On unpaired-12x5, SIMC-PI must transparently fall back to Hold (0.0) without cheating
    if suite_name == "unpaired-12x5":
        assert math.isclose(scorecards["simc_pi"]["aiogym_score"], 0.0, abs_tol=1e-4)
