"""Authoritative isolation & integrity unit tests for `experiments/external_dynamics`.

Runs cleanly in standard CI with ZERO JVM / .NET / NeqSim / DWSIM runtime dependency:
  1. AST anti-leakage gate: asserts NOTHING under `aio/`, `hflash/`, or `release/` imports
     `experiments.external_dynamics`, `neqsim`, `dwsim`, `jpype`, or `pythonnet`.
  2. Tamper-evident manifest hashing: any config, setpoint, band, trip, or seed edit changes SHA-256.
  3. Built-in 5-gate referee physics/determinism audit detects hold drift, sign flips, and leaky resets.
  4. Scoring & safety latch: hard interlock trips and non-finite actions latch `L_FAIL = 500.0`;
     `strict_json_dumps` rejects NaN / Infinity.
  5. Regression gate evaluation (`evaluate_gates`): enforces 100% safety, beats-Hold, and non-regression.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from hflash.control.baselines import Hold, StaticMPC
from hflash.core.types import L_FAIL

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {
    "experiments.external_dynamics",
    "external_dynamics",
    "neqsim",
    "dwsim",
    "jpype",
    "pythonnet",
    "clr",
}


def _imported_roots(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.add(node.module.split(".")[0])
            parts = node.module.split(".")
            if len(parts) >= 2:
                found.add(".".join(parts[:2]))
    return found


def test_zero_training_leakage_into_aio_hflash_and_release():
    """Hard AST gate: external dynamic benchmarks MUST NEVER be imported by training, prior, or release code."""
    violations: list[str] = []
    for root_name in ("aio", "hflash", "release"):
        root = REPO_ROOT / root_name
        if not root.is_dir():
            continue
        for py in sorted(root.rglob("*.py")):
            imports = _imported_roots(py)
            bad = sorted(imports & FORBIDDEN_IMPORTS)
            if bad:
                violations.append(f"{py.relative_to(REPO_ROOT)}: imports {bad}")
    assert not violations, "External dynamic validation leaked into core/training packages:\n" + "\n".join(violations)


@pytest.fixture(scope="module")
def external():
    """Keep the referee out of collection and out of subsequent training runs."""
    import experiments

    package = "experiments.external_dynamics"
    previous = set(sys.modules)
    try:
        from experiments.external_dynamics import harness, regress

        yield harness, regress
    finally:
        # Unload only our own imports. Pre-existing leaks must remain visible to the trainer.
        for name in set(sys.modules) - previous:
            if name == package or name.startswith(package + "."):
                del sys.modules[name]
        if package not in previous and hasattr(experiments, "external_dynamics"):
            del experiments.external_dynamics


@pytest.fixture(scope="module")
def toy_env(external):
    harness, _ = external

    class ToyExternalEnv(harness.ExternalEnv):
        """Deterministic 2x2 first-order linear toy env for testing the referee harness without JVM/.NET."""

        def __init__(self, *, drift: float = 0.0, leaky_reset: bool = False, flip_sign: bool = False):
            self.drift = drift
            self.leaky_reset = leaky_reset
            self.flip_sign = flip_sign
            self._resets = 0
            self.y = np.array([10.0, 20.0], dtype=np.float64)
            self.dist = np.zeros(2, dtype=np.float64)
            self.config = harness.PlantConfig(
                name="Toy_2x2",
                simulator="In-memory unit test plant",
                dt=5.0,
                cv_names=("CV0", "CV1"),
                cv_units=("u", "u"),
                mv_names=("MV0", "MV1"),
                mv_units=("%", "%"),
                y0=np.array([10.0, 20.0], dtype=np.float64),
                u0=np.array([50.0, 50.0], dtype=np.float64),
                cv_band=np.array([0.5, 0.5], dtype=np.float64),
                cv_lo=np.array([7.0, 17.0], dtype=np.float64),
                cv_hi=np.array([13.0, 23.0], dtype=np.float64),
                cv_tracked=np.array([1.0, 1.0], dtype=np.float64),
                cv_zone=np.array([1.0, 1.0], dtype=np.float64),
                cv_integ=np.array([False, False], dtype=bool),
                cv_priority=np.array([1.0, 1.0], dtype=np.float64),
                cv_noise_std=np.array([0.02, 0.02], dtype=np.float64),
                cv_trip_lo=np.array([4.0, 14.0], dtype=np.float64),
                cv_trip_hi=np.array([16.0, 26.0], dtype=np.float64),
                mv_lo=np.array([0.0, 0.0], dtype=np.float64),
                mv_hi=np.array([100.0, 100.0], dtype=np.float64),
                mv_slew=np.array([5.0, 5.0], dtype=np.float64),
                pairing=(0, 1),
                gain_sign=np.array([+1.0, -1.0], dtype=np.float64),
            )

        def reset(self) -> np.ndarray:
            self._resets += 1
            offset = 0.01 * self._resets if self.leaky_reset else 0.0
            self.y = self.config.y0.copy() + offset
            self.dist = np.zeros(2, dtype=np.float64)
            return self.y.copy()

        def step(self, u: np.ndarray) -> tuple[np.ndarray, bool, str]:
            g0 = -0.25 if self.flip_sign else +0.25
            du = np.asarray(u, dtype=np.float64) - self.config.u0
            y_ss = self.config.y0 + np.array([g0 * du[0] + 0.05 * du[1], -0.25 * du[1] + 0.05 * du[0]]) + self.dist
            self.y = 0.7 * self.y + 0.3 * y_ss + self.drift
            return self.y.copy(), False, ""

    return ToyExternalEnv


class _ConstMoveCtl:
    def __init__(self, move: np.ndarray):
        self.move = np.asarray(move, dtype=np.float64)

    def reset(self, cfg) -> None:
        pass

    def act(self, y_meas, y_prev, sp, sp_prev, u, u_prev) -> np.ndarray:
        return self.move.copy()


def test_manifest_fingerprint_detects_any_schedule_or_config_tampering(external, toy_env):
    h, _ = external
    env = toy_env()
    ep_a = h.EpisodeSpec("ep1", 20, 5, 101, lambda k, y0: y0 + (1.0 if k >= 5 else 0.0), lambda k, e: None, "base")
    ep_b = h.EpisodeSpec("ep1", 20, 5, 102, lambda k, y0: y0 + (1.0 if k >= 5 else 0.0), lambda k, e: None, "base")
    ep_c = h.EpisodeSpec("ep1", 20, 5, 101, lambda k, y0: y0 + (1.1 if k >= 5 else 0.0), lambda k, e: None, "base")

    sha_a = h.manifest_sha256(h.plant_manifest(env.config, [ep_a]))
    sha_b = h.manifest_sha256(h.plant_manifest(env.config, [ep_b]))
    sha_c = h.manifest_sha256(h.plant_manifest(env.config, [ep_c]))
    assert sha_a != sha_b, "Changing noise seed must change manifest SHA-256"
    assert sha_a != sha_c, "Changing setpoint schedule must change manifest SHA-256"

    env2 = toy_env()
    env2.config.cv_band = np.array([0.6, 0.5], dtype=np.float64)
    sha_d = h.manifest_sha256(h.plant_manifest(env2.config, [ep_a]))
    assert sha_a != sha_d, "Changing tolerance band must change manifest SHA-256"


def test_referee_audit_passes_clean_env_and_catches_flaws(external, toy_env):
    h, _ = external
    # Clean plant passes all 5 checks
    make_clean = lambda: toy_env()
    _, diag = h.identify_nominal_model_from_step_tests(make_clean, horizon=20)
    res = h.audit_external_env(make_clean, diag)
    assert res["passed"] is True

    # Hold drift caught
    make_drift = lambda: toy_env(drift=0.05)
    _, diag_d = h.identify_nominal_model_from_step_tests(make_drift, horizon=20)
    res_d = h.audit_external_env(make_drift, diag_d)
    assert res_d["passed"] is False
    assert any(c["name"] == "steady_state_hold_drift" and not c["passed"] for c in res_d["checks"])

    # Sign mismatch caught
    make_flip = lambda: toy_env(flip_sign=True)
    _, diag_f = h.identify_nominal_model_from_step_tests(make_flip, horizon=20)
    res_f = h.audit_external_env(make_flip, diag_f)
    assert res_f["passed"] is False
    assert any(c["name"] == "paired_sign_consistency" and not c["passed"] for c in res_f["checks"])

    # Non-deterministic reset caught
    make_leak = lambda: toy_env(leaky_reset=True)
    _, diag_l = h.identify_nominal_model_from_step_tests(make_leak, horizon=20)
    res_l = h.audit_external_env(make_leak, diag_l)
    assert res_l["passed"] is False
    assert any(c["name"] == "reset_determinism" and not c["passed"] for c in res_l["checks"])


def test_trip_and_nonfinite_action_latch_l_fail_and_strict_json_rejects_nan(external, toy_env):
    h, _ = external
    make_env = lambda: toy_env()
    ep = h.EpisodeSpec("trip_test", 25, 5, 7, lambda k, y0: y0.copy(), lambda k, e: None, "")

    # 1. Non-finite action immediately latches L_FAIL = 500.0 for all scored steps
    r_nan = h.run_episode(make_env, _ConstMoveCtl([np.nan, 0.0]), ep)
    assert r_nan["safe"] is False and r_nan["failed"] is True
    assert r_nan["mean_loss"] == pytest.approx(L_FAIL)

    # 2. Driving valve full open trips CV0 > 16.0 and latches L_FAIL = 500.0
    r_trip = h.run_episode(make_env, _ConstMoveCtl([1.0, 0.0]), ep)
    assert r_trip["safe"] is False and r_trip["tripped"] is True
    assert r_trip["mean_loss"] > 100.0

    # 3. strict_json_dumps rejects NaN / Infinity
    with pytest.raises(ValueError):
        h.strict_json_dumps({"bad": float("nan")})
    with pytest.raises(ValueError):
        h.strict_json_dumps({"bad": float("-inf")})
    assert json.loads(h.strict_json_dumps({"ok": 1.25})) == {"ok": 1.25}


def test_evaluate_gates_enforces_safety_and_non_regression(external):
    _, regress = external
    base = {
        "plants": {
            "neqsim": {
                "manifest_sha256": "abc123",
                "audit": {"passed": True, "checks": []},
                "summary": {
                    "hold": {"mean_loss": 20.0, "loss_reduction_vs_hold_pct": 0.0, "in_spec_pct": 40.0, "zone_viol_pct": 5.0, "safe_pct": 100.0, "per_episode": []},
                    "aio1": {"mean_loss": 4.0, "loss_reduction_vs_hold_pct": 80.0, "in_spec_pct": 66.0, "zone_viol_pct": 0.0, "safe_pct": 100.0, "per_episode": []},
                },
            }
        }
    }
    # Improved candidate passes
    good_plants = {
        "neqsim": {
            "manifest_sha256": "abc123",
            "audit": {"passed": True, "checks": []},
            "summary": {
                "hold": base["plants"]["neqsim"]["summary"]["hold"],
                "aio1": {"mean_loss": 3.5, "loss_reduction_vs_hold_pct": 82.5, "in_spec_pct": 70.0, "zone_viol_pct": 0.0, "safe_pct": 100.0, "per_episode": []},
            },
        }
    }
    assert regress.evaluate_gates(good_plants, ["aio1"], compare_blob=base)["passed"] is True

    # Regressed (>10%) or unsafe (<100%) candidate fails
    bad_plants = {
        "neqsim": {
            "manifest_sha256": "abc123",
            "audit": {"passed": True, "checks": []},
            "summary": {
                "hold": base["plants"]["neqsim"]["summary"]["hold"],
                "aio1": {"mean_loss": 6.0, "loss_reduction_vs_hold_pct": 70.0, "in_spec_pct": 55.0, "zone_viol_pct": 1.0, "safe_pct": 83.3, "per_episode": []},
            },
        }
    }
    verdict = regress.evaluate_gates(bad_plants, ["aio1"], compare_blob=base, max_regress_pct=10.0)
    assert verdict["passed"] is False
    failed = {g["gate"] for g in verdict["gates"] if not g["passed"]}
    assert "neqsim:aio1:safety_100pct" in failed
    assert "neqsim:aio1:non_regression" in failed


def test_external_oracle_anchor_and_h5_0_100_scale(external, toy_env):
    """Verify causal ExternalOracleMPC (100-pt) + Hold (0-pt) + StaticMPC <= 100 on FrozenScale."""
    h, _ = external
    class _ToyDistEnv(toy_env):
        disturbance_dim: int = 1

        def current_disturbance(self) -> np.ndarray:
            return np.array([self.dist[0]], dtype=np.float64)

        def apply_disturbance_step(self, idx: int, step_val: float = 1.0) -> None:
            assert idx == 0
            self.dist = np.array([float(step_val), -0.5 * float(step_val)], dtype=np.float64)

    make_env = lambda: _ToyDistEnv()
    nom, _ = h.identify_nominal_model_from_step_tests(make_env, horizon=20)
    eps = [
        h.EpisodeSpec(
            "ep_dist",
            40,
            5,
            301,
            lambda k, y0: y0.copy(),
            lambda k, e: e.apply_disturbance_step(0, 1.5) if k == 8 else None,
            "step disturbance",
        ),
        h.EpisodeSpec(
            "ep_sp",
            40,
            5,
            302,
            lambda k, y0: y0 + (np.array([1.2, -1.0]) if k >= 8 else 0.0),
            lambda k, e: None,
            "setpoint step",
        ),
    ]
    hold_eps = [h.run_episode(make_env, h.HflashBaselineWrapper(Hold()), ep) for ep in eps]
    mpc_eps = [h.run_episode(make_env, h.HflashBaselineWrapper(StaticMPC(nom, horizon=20, move_suppression=1.0, use_dv_ff=False)), ep) for ep in eps]
    oracle_eps, ometa = h.compute_external_oracle_anchor(make_env, nom, eps, static_mpc_eps=mpc_eps, hold_eps=hold_eps, horizon=20)
    assert ometa["anchor_audit"]["passed"] is True

    summ = h.summarize_benchmark({"hold": hold_eps, "static_mpc": mpc_eps, "oracle": oracle_eps})
    assert "recovery_vs_static_mpc_pct" not in summ["static_mpc"]
    assert summ["hold"]["aiogym_score"] == pytest.approx(0.0, abs=1e-6)
    assert summ["oracle"]["aiogym_score"] == pytest.approx(100.0, abs=1e-6)
    assert 0.0 < summ["static_mpc"]["aiogym_score"] < 100.0 + 1e-6
    assert summ["oracle"]["mean_loss"] < summ["static_mpc"]["mean_loss"]


def test_manifest_v4_binds_disturbance_schedule_order_args_dtypes_and_rejects_legacy_v3(external, toy_env):
    """Issue #176: manifest v4 must materialize & hash ordered `(k, setter, args, kwargs)` disturbance/drift
    events (preserving exact dtypes/values/order), execute the materialized schedule in `run_episode`,
    reject non-deterministic closures in `time_schedule` mode, and forbid silent reuse of legacy v3 anchors."""
    from dataclasses import fields, replace
    from experiments.external_dynamics.neqsim_plant import neqsim_episodes

    h, regress = external

    # 1. Exact #176 NeqSim repro (no JVM needed): zeroing ep 3's 23 disturbance calls MUST change SHA-256!
    anchors_p = REPO_ROOT / "experiments" / "external_dynamics" / "anchors.json"
    ref_neq = json.loads(anchors_p.read_text(encoding="utf-8"))["plants"]["neqsim"]
    m_v3 = ref_neq["manifest"]
    cfg_neq = h.PlantConfig(**{
        f.name: np.asarray(m_v3[f.name]) if isinstance(m_v3[f.name], list) else m_v3[f.name]
        for f in fields(h.PlantConfig)
    })
    eps_a = list(neqsim_episodes(steps=180))
    eps_b = list(eps_a)
    eps_b[3] = replace(eps_b[3], disturbance_fn=lambda k, env: None)

    man_a = h.plant_manifest(cfg_neq, eps_a)
    man_b = h.plant_manifest(cfg_neq, eps_b)
    sha_a = h.manifest_sha256(man_a)
    sha_b = h.manifest_sha256(man_b)
    assert man_a["schema_version"] == h.MANIFEST_SCHEMA_VERSION == 4
    assert man_a["episodes"][3]["disturbance_event_count"] == 23
    assert man_b["episodes"][3]["disturbance_event_count"] == 0
    assert sha_a != sha_b
    assert sha_a != ref_neq["manifest_sha256"]
    assert sha_b != ref_neq["manifest_sha256"]

    # 2. Single-event mutation suite (identical PlantConfig, target_fn, seed, description!):
    env = toy_env()
    sp_fn = lambda k, y0: y0.copy()

    def _mk_ep(dist_fn, **kw):
        return h.EpisodeSpec("ep_mut", 30, 5, 42, sp_fn, dist_fn, "same desc", **kw)

    def _d_base(k, e):
        if k == 10:
            e.set_wellhead(choke_pct=68.0)
            e.set_equipment_drift(
                mv_eff=np.array([2.0, 0.5], dtype=np.float64),
                mv_delay=np.array([3, 1], dtype=np.int64),
            )

    def _d_time(k, e):
        if k == 11:
            e.set_wellhead(choke_pct=68.0)
            e.set_equipment_drift(
                mv_eff=np.array([2.0, 0.5], dtype=np.float64),
                mv_delay=np.array([3, 1], dtype=np.int64),
            )

    def _d_arg(k, e):
        if k == 10:
            e.set_wellhead(choke_pct=68.0001)
            e.set_equipment_drift(
                mv_eff=np.array([2.0, 0.5], dtype=np.float64),
                mv_delay=np.array([3, 1], dtype=np.int64),
            )

    def _d_dtype(k, e):
        if k == 10:
            e.set_wellhead(choke_pct=68.0)
            e.set_equipment_drift(
                mv_eff=np.array([2.0, 0.5], dtype=np.float64),
                mv_delay=np.array([3.0, 1.0], dtype=np.float64),  # float64 instead of int64!
            )

    def _d_order(k, e):
        if k == 10:
            e.set_equipment_drift(
                mv_eff=np.array([2.0, 0.5], dtype=np.float64),
                mv_delay=np.array([3, 1], dtype=np.int64),
            )
            e.set_wellhead(choke_pct=68.0)

    shas = {
        name: h.manifest_sha256(h.plant_manifest(env.config, [_mk_ep(fn)]))
        for name, fn in (
            ("base", _d_base),
            ("time", _d_time),
            ("arg", _d_arg),
            ("dtype", _d_dtype),
            ("order", _d_order),
        )
    }
    assert len(set(shas.values())) == 5, f"Expected 5 distinct manifest hashes, got {shas}"

    # 3. Direct materialized schedule execution & disturbance_audit in run_episode
    class _AuditToyEnv(toy_env):
        def set_feed(self, delta: float) -> None:
            self.dist = np.array([float(delta), 0.0], dtype=np.float64)

    ep_exec = _mk_ep(lambda k, e: e.set_feed(0.75) if k == 8 else None)
    man_exec = h.plant_manifest(env.config, [ep_exec])
    res_exec = h.run_episode(lambda: _AuditToyEnv(), h.HflashBaselineWrapper(Hold()), ep_exec)
    assert res_exec["disturbance_audit"]["mode"] == "time_schedule"
    assert res_exec["disturbance_audit"]["event_count"] == 1
    assert res_exec["disturbance_audit"]["executed_event_count"] == 1
    assert res_exec["disturbance_audit"]["schedule_sha256"] == man_exec["episodes"][0]["disturbance_schedule_sha256"]

    # 4. Non-deterministic closure rejected in time_schedule; state_dependent requires rule version & audits live calls
    counter = [0]

    def _nondet(k, e):
        if k == 5:
            counter[0] += 1
            e.set_feed(float(counter[0]))

    with pytest.raises(ValueError, match="non-deterministic"):
        h.materialize_disturbance_schedule(_mk_ep(_nondet))

    with pytest.raises(ValueError, match="disturbance_rule_version"):
        _mk_ep(lambda k, e: None, disturbance_mode="state_dependent")

    ep_state = _mk_ep(
        lambda k, e: e.set_feed(0.25) if (k == 6 and float(e.y[0]) > 0.0) else None,
        disturbance_mode="state_dependent",
        disturbance_rule_version="threshold_v1",
        disturbance_exogenous_sha256="0" * 64,
    )
    man_state = h.plant_manifest(env.config, [ep_state])
    assert man_state["episodes"][0]["disturbance_mode"] == "state_dependent"
    assert man_state["episodes"][0]["disturbance_rule_version"] == "threshold_v1"
    assert man_state["episodes"][0]["disturbance_schedule_sha256"] is None
    res_state = h.run_episode(lambda: _AuditToyEnv(), h.HflashBaselineWrapper(Hold()), ep_state)
    assert res_state["disturbance_audit"]["mode"] == "state_dependent"
    assert res_state["disturbance_audit"]["executed_event_count"] == 1
    assert len(res_state["disturbance_audit"]["runtime_schedule_sha256"]) == 64

    # 5. Legacy v3 manifest blob is rejected by evaluate_gates even if manifest_sha256 string matches
    v3_sha = h.manifest_sha256(m_v3)
    v3_blob = {
        "plants": {
            "neqsim": {
                "manifest": m_v3,
                "manifest_sha256": v3_sha,
                "audit": {"passed": True, "checks": []},
                "summary": {
                    "hold": {"mean_loss": 20.0, "loss_reduction_vs_hold_pct": 0.0, "in_spec_pct": 40.0, "zone_viol_pct": 5.0, "safe_pct": 100.0, "per_episode": []},
                    "aio1": {"mean_loss": 4.0, "loss_reduction_vs_hold_pct": 80.0, "in_spec_pct": 66.0, "zone_viol_pct": 0.0, "safe_pct": 100.0, "per_episode": []},
                },
            }
        }
    }
    verdict_v3 = regress.evaluate_gates(v3_blob["plants"], ["aio1"], compare_blob=v3_blob)
    assert verdict_v3["diffs"]["neqsim:aio1"]["manifest_match"] is False
    assert verdict_v3["passed"] is False
