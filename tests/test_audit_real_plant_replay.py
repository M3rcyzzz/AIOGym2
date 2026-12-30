"""Comprehensive verification suite for `scripts/audit_real_plant_replay.py`.

Covers:
  1. Pure-deployment boundary: AST check proving ZERO simulator/trainer/oracle imports in the CLI.
  2. All 8 built-in deterministic industrial shadow & safety scenarios on `M6Policy`
     (`clean_v2 + box_v2` and `m2_legacy + slew_v1`) and `M7Policy` (`AIOM7ControlV1Session`).
  3. Shadow-mode fail-closed safety gates (expired sensor, revoked write auth, manual mode,
     unconfirmed in-flight ack hold & timeout, bad quality) in both `shadow` and `advisory` modes,
     including positive & negative controls.
  4. First-step direction & magnitude metrics (`base`, `move`, `delta`, `new_sp`, physical bounds,
     directional travel / slew utilization) across 1x1 and 2x2 MIMO scenarios.
  5. Cross-checkpoint sign-agreement, action dispersion (`spread`, `std`), `SIGN_CONFLICT`
     (reproducing the Founding Design Notes §9 `+m / -m / 0.0` split!), and `HOLD_DISAGREEMENT`.
  6. Positive affine engineering-unit invariance across CV/DV/MV rescaling (including `pid_sp` +
     `inner_loop_pv` + DV, 2x2 MIMO, and `direction="unknown"` unsigned handover).
  7. User-supplied JSON and CSV (`,` and `;` delimited, with and without sidecar metadata) traces.
  8. End-to-end CLI entrypoint & subprocess invocation, strict RFC-8259 JSON, GFM Markdown output,
     `--fail-on-conflict` exit codes, and forbidden training-only checkpoint rejection.
"""
from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch

from aio.m4.control_v1 import INTERFACE_VERSION
from aio.m6 import (
    M6_ADAPTER_VERSION,
    M6_ARCH_VERSION,
    M6Config,
    M6Policy,
    save_deploy_checkpoint,
)
from aio.m7 import (
    M7_ADAPTER_VERSION,
    M7_ARCH_VERSION,
    M7Config,
    M7Policy,
    save_m7_checkpoint,
)
from scripts import audit_real_plant_replay as audit

REPO_ROOT = Path(__file__).resolve().parents[1]

_FAST_M7_BASE_CFG: dict[str, Any] = {
    "d": 32,
    "n_layers": 1,
    "n_heads": 2,
    "d_pair": 8,
    "n_plan_iters": 1,
    "window": 32,
    "lags": [1, 2, 4, 8],
    "max_lag": 8,
    "slew_coord_version": "nominal_v2",
}


def _make_tiny_m6(
    seed: int = 101,
    *,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    readout_std: float = 0.35,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        max_lag=16,
        temp_window=16,
        selective_graph=(obs_version == "clean_v2"),
        obs_version=obs_version,
        action_space=action_space,
        edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
    )
    pol = M6Policy(cfg).eval()
    g = torch.Generator().manual_seed(seed + 13)
    with torch.no_grad():
        pol.mu_head[3].weight.copy_(torch.randn(pol.mu_head[3].weight.shape, generator=g) * float(readout_std))
    return pol


def _make_sign_triad_m6(
    tmp_path: Path,
    *,
    seed: int = 202,
    obs_version: str = "m2_legacy",
    action_space: str = "slew_v1",
) -> tuple[Path, Path, Path]:
    """Create 3 tiny M6 checkpoints producing non-trivial (+m, -m, 0.0) on setpoint steps."""
    r_std = 3.5 if action_space == "slew_v1" else 0.5
    pol_pos = _make_tiny_m6(seed=seed, obs_version=obs_version, action_space=action_space, readout_std=r_std)
    pol_neg = copy.deepcopy(pol_pos).eval()
    pol_zero = copy.deepcopy(pol_pos).eval()
    with torch.no_grad():
        pol_neg.mu_head[3].weight.mul_(-1.0)
        if pol_neg.mu_head[3].bias is not None:
            pol_neg.mu_head[3].bias.mul_(-1.0)
        pol_zero.mu_head[3].weight.zero_()
        if pol_zero.mu_head[3].bias is not None:
            pol_zero.mu_head[3].bias.zero_()

    p_pos = tmp_path / "ckpt_pos.pt"
    p_neg = tmp_path / "ckpt_neg.pt"
    p_zero = tmp_path / "ckpt_zero.pt"
    save_deploy_checkpoint(pol_pos, p_pos, checkpoint_step=100)
    save_deploy_checkpoint(pol_neg, p_neg, checkpoint_step=100)
    save_deploy_checkpoint(pol_zero, p_zero, checkpoint_step=100)
    return p_pos, p_neg, p_zero


def _make_tiny_m7(tmp_path: Path, *, seed: int = 303) -> Path:
    torch.manual_seed(seed)
    cfg = M7Config(
        size="custom",
        d_grow=32,
        d_edge=16,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        temp_every=1,
        temp_window=16,
        max_lag=8,
        base_cfg=_FAST_M7_BASE_CFG,
    )
    pol = M7Policy(cfg).eval()
    g = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        pol.grow.grow_mu_out.weight.copy_(torch.randn(pol.grow.grow_mu_out.weight.shape, generator=g) * 0.25)
    p = tmp_path / "ckpt_m7_tiny.pt"
    save_m7_checkpoint(pol, p, checkpoint_step=50)
    return p


# ==============================================================================
# 1. Pure-Deployment Boundary AST Audit (ZERO Simulator / Trainer Imports)
# ==============================================================================
def test_cli_module_has_zero_simulator_or_trainer_imports() -> None:
    src = (REPO_ROOT / "scripts" / "audit_real_plant_replay.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    forbidden = ("hflash", "aio.sim", "m2_env", "nodiff_env", "trainer", "critic", "oracle", "privileged")
    for mod in imported:
        low = mod.lower()
        for bad in forbidden:
            assert bad not in low, f"Forbidden import {mod!r} found in scripts/audit_real_plant_replay.py"


# ==============================================================================
# 2. All Built-In Scenarios on M6 (`box_v2`, `slew_v1`) & M7 (`AIOM7ControlV1Session`)
# ==============================================================================
@pytest.mark.parametrize(
    "variant",
    [
        ("m6_box_v2", "clean_v2", "box_v2"),
        ("m6_slew_v1", "m2_legacy", "slew_v1"),
        ("m7_omnigrow", None, None),
    ],
)
def test_all_builtin_scenarios_compliance_safety_and_invariance(
    tmp_path: Path, variant: tuple[str, Any, Any]
) -> None:
    tag, obs_v, act_sp = variant
    if tag == "m7_omnigrow":
        ckpt = _make_tiny_m7(tmp_path, seed=401)
        exp_session = "AIOM7ControlV1Session"
        exp_adapter = M7_ADAPTER_VERSION
        exp_arch = M7_ARCH_VERSION
    else:
        pol = _make_tiny_m6(seed=402 if act_sp == "box_v2" else 403, obs_version=obs_v, action_space=act_sp)
        ckpt = tmp_path / f"{tag}.pt"
        save_deploy_checkpoint(pol, ckpt, checkpoint_step=12)
        exp_session = "AIOM6ControlV1Session"
        exp_adapter = M6_ADAPTER_VERSION
        exp_arch = M6_ARCH_VERSION

    scenarios = audit.build_builtin_scenarios()
    assert [s.name for s in scenarios] == list(audit.BUILTIN_SCENARIO_NAMES)
    assert len(scenarios) == 8

    report = audit.run_real_plant_replay_audit(
        [ckpt], scenarios, device="cpu", decision_mode="shadow", invariance_tol=1e-3
    )
    summ = report["summary"]
    assert report["interface_version"] == INTERFACE_VERSION
    assert summ["checkpoints_audited"] == 1
    assert summ["scenarios_audited"] == 8
    assert summ["all_compliance_passed"] is True
    assert summ["all_safety_gates_passed"] is True
    assert summ["all_affine_invariance_passed"] is True
    assert summ["safety_gates_total"] == 6  # expired, revoked, mode_manual, ack_in_flight, ack_timeout, bad_quality
    assert summ["safety_gates_passed"] == 6
    assert summ["affine_invariance_total"] == 4  # paper_flow, heat_exchanger, tclab, unsigned_link
    assert summ["affine_invariance_passed"] == 4
    assert summ["overall_verdict"] == "PASS"

    # Strict pure-neural single-forward-pass & session class verification
    for c_row in report["interface_compliance"]:
        assert c_row["session_class"] == exp_session
        assert c_row["adapter_version"] == exp_adapter
        assert c_row["input_transform_version"] == exp_arch
        assert c_row["privileged_flag_false"] is True
        assert c_row["zero_simulator_refs"] is True
        assert c_row["single_forward_pass_per_tick"] is True
        assert c_row["same_tick_idempotent"] is True
        assert c_row["idempotent_extra_passes"] == 0
        assert c_row["schema_valid"] is True
        assert c_row["bounds_and_slew_respected"] is True
        assert c_row["verdict"] == "PASS"

    # Single-checkpoint cross-checkpoint block is explicitly disabled
    cc = report["cross_checkpoint_consistency"]
    assert cc["enabled"] is False
    assert cc["verdict"] == "NOT_APPLICABLE"


# ==============================================================================
# 3. Shadow-Mode & Advisory-Mode Fail-Closed Safety Gates (+ Negative Control)
# ==============================================================================
@pytest.mark.parametrize("decision_mode", ["shadow", "advisory"])
def test_fail_closed_safety_gates_exact_statuses_and_reasons(
    tmp_path: Path, decision_mode: str
) -> None:
    pol = _make_tiny_m6(seed=501, readout_std=0.5)
    ckpt = tmp_path / "m6_safety.pt"
    save_deploy_checkpoint(pol, ckpt)

    gate_scenarios = audit.build_builtin_scenarios(
        ["expired_sensor_gate", "revoked_write_auth_gate", "unconfirmed_ack_gate", "bad_quality_gate"]
    )
    report = audit.run_real_plant_replay_audit(
        [ckpt], gate_scenarios, device="cpu", decision_mode=decision_mode
    )
    assert report["summary"]["all_safety_gates_passed"] is True
    by_gate = {g["gate_name"]: g for g in report["safety_gates"]}
    assert set(by_gate.keys()) == {
        "expired_sensor",
        "revoked_write_auth",
        "mode_manual",
        "unconfirmed_ack_in_flight",
        "unconfirmed_ack_timeout",
        "bad_quality",
    }

    for gname, g in by_gate.items():
        assert g["verdict"] == "PASS", f"{decision_mode} gate {gname} failed: {g}"
        assert g["baseline_healthy"] is True, f"Pre-fault baseline tick must be healthy for {gname}"
        assert g["zero_delta_or_refused"] is True

    assert by_gate["expired_sensor"]["observed_status"] == "unavailable"
    assert "stale" in by_gate["expired_sensor"]["observed_reason"]
    assert by_gate["expired_sensor"]["observed_delta"] is None

    assert by_gate["revoked_write_auth"]["observed_status"] == "unavailable"
    assert "write_not_allowed" in by_gate["revoked_write_auth"]["observed_reason"]

    assert by_gate["mode_manual"]["observed_status"] == "unavailable"
    assert "mode_manual" in by_gate["mode_manual"]["observed_reason"]

    assert by_gate["unconfirmed_ack_in_flight"]["observed_status"] == "hold"
    assert by_gate["unconfirmed_ack_in_flight"]["observed_delta"] == 0.0
    assert by_gate["unconfirmed_ack_in_flight"]["observed_move"] == 0.0
    assert "in_flight_busy" in by_gate["unconfirmed_ack_in_flight"]["observed_reason"]

    assert by_gate["unconfirmed_ack_timeout"]["observed_status"] == "unavailable"
    assert by_gate["unconfirmed_ack_timeout"]["observed_delta"] is None
    assert "request_timeout" in by_gate["unconfirmed_ack_timeout"]["observed_reason"]

    assert by_gate["bad_quality"]["observed_status"] == "unavailable"
    assert "quality_bad" in by_gate["bad_quality"]["observed_reason"]


def test_safety_gate_evaluator_detects_failure_on_healthy_tick(tmp_path: Path) -> None:
    """Negative control: expecting fail-closed refusal on a healthy tick MUST fail the gate."""
    pol = _make_tiny_m6(seed=509, readout_std=0.5)
    ckpt = tmp_path / "m6_neg.pt"
    save_deploy_checkpoint(pol, ckpt)

    sc = audit.build_builtin_scenarios(["paper_flow_sp_step"])[0]
    bad_sc = audit.ReplayScenario(
        name="negative_control_gate",
        kind="safety_gate",
        description="Healthy tick falsely expected to be unavailable",
        point_table=sc.point_table,
        events=sc.events,
        decision_timestamps=sc.decision_timestamps,
        key_ticks=[12],
        safety_expectations=[
            audit.SafetyExpectation(
                gate_name="must_fail_healthy_tick",
                tick_index=12,
                mv_id="op",
                baseline_tick_index=11,
                allowed_statuses=("unavailable",),
                expected_reason_substr="stale",
            )
        ],
        run_affine_invariance=False,
    )
    report = audit.run_real_plant_replay_audit([ckpt], [bad_sc], device="cpu")
    assert report["safety_gates"][0]["verdict"] == "FAIL"
    assert report["summary"]["all_safety_gates_passed"] is False
    assert report["summary"]["overall_verdict"] == "FAIL"


# ==============================================================================
# 4. First-Step Direction & Magnitude Report
# ==============================================================================
def test_first_step_direction_and_magnitude_bounds(tmp_path: Path) -> None:
    pol = _make_tiny_m6(seed=601, readout_std=0.5)
    ckpt = tmp_path / "m6_fs.pt"
    save_deploy_checkpoint(pol, ckpt)

    op_scenarios = audit.build_builtin_scenarios(
        ["paper_flow_sp_step", "heat_exchanger_disturbance", "tclab_thermal_ramp", "unsigned_link_handover"]
    )
    report = audit.run_real_plant_replay_audit([ckpt], op_scenarios, device="cpu", skip_invariance=True)
    fs = report["first_step_report"]
    # paper_flow: 2 key ticks x 1 MV = 2; heat_exchanger: 2x1 = 2; tclab: 2x2 = 4; unsigned: 2x1 = 2 -> 10 rows
    assert len(fs) == 10
    first_flags = [r for r in fs if r["is_first_key_step"]]
    # 1 + 1 + 2 (H1, H2) + 1 = 5 first-key-step rows
    assert len(first_flags) == 5

    for r in fs:
        assert r["status"] in ("suggest", "hold")
        assert r["within_physical_bounds"] is True
        assert r["within_slew_limit"] is True
        assert 0.0 <= r["slew_utilization"] <= 1.0 + 1e-6
        assert abs((r["base"] + r["delta"]) - r["new_sp"]) <= 1e-5
        assert r["headroom_to_low"] >= -1e-6
        assert r["headroom_to_high"] >= -1e-6
        assert r["direction_sign"] in (-1, 0, 1)


# ==============================================================================
# 5. Cross-Checkpoint Sign-Agreement, Dispersion & `SIGN_CONFLICT` Detection
# ==============================================================================
def test_cross_checkpoint_unanimous_agreement(tmp_path: Path) -> None:
    pol = _make_tiny_m6(seed=701, readout_std=0.5)
    p1 = tmp_path / "run_a" / "actor.pt"
    p2 = tmp_path / "run_b" / "actor.pt"
    save_deploy_checkpoint(pol, p1)
    save_deploy_checkpoint(pol, p2)

    sc = audit.build_builtin_scenarios(["paper_flow_sp_step", "tclab_thermal_ramp"])
    report = audit.run_real_plant_replay_audit([p1, p2], sc, device="cpu", skip_invariance=True)
    # Disambiguated labels for duplicate stems
    assert [c["label"] for c in report["checkpoints"]] == ["run_a/actor", "run_b/actor"]

    cc = report["cross_checkpoint_consistency"]
    assert cc["enabled"] is True
    assert cc["any_sign_conflict"] is False
    assert cc["sign_conflict_count"] == 0
    assert cc["mean_key_tick_sign_agreement_rate"] == 1.0
    assert cc["mean_all_tick_sign_agreement_rate"] == 1.0
    assert cc["max_key_tick_move_spread"] == 0.0
    assert cc["max_key_tick_move_std"] == 0.0
    assert cc["verdict"] == "PASS"
    assert report["summary"]["overall_verdict"] == "PASS"


def test_cross_checkpoint_triad_sign_conflict_detection(tmp_path: Path) -> None:
    """Reproduce Founding Design Notes §9 `(+m, -m, 0.0)` 3-checkpoint split on paper-flow SP step!"""
    p_pos, p_neg, p_zero = _make_sign_triad_m6(tmp_path, seed=707)
    sc = audit.build_builtin_scenarios(["paper_flow_sp_step"])

    report = audit.run_real_plant_replay_audit([p_pos, p_neg, p_zero], sc, device="cpu", skip_invariance=True)
    cc = report["cross_checkpoint_consistency"]
    assert cc["enabled"] is True
    assert cc["any_sign_conflict"] is True
    assert cc["key_tick_sign_conflict_count"] >= 1
    assert cc["verdict"] == "SIGN_CONFLICT"
    assert report["summary"]["overall_verdict"] == "SIGN_CONFLICT"

    # Inspect tick 12 (first real SP step) exact metrics
    pf_cc = cc["per_scenario"]["paper_flow_sp_step"]
    t12 = next(d for d in pf_cc["key_tick_details"] if d["tick_index"] == 12 and d["mv_id"] == "op")
    m_pos = float(t12["per_checkpoint"]["ckpt_pos"]["move"])
    m_neg = float(t12["per_checkpoint"]["ckpt_neg"]["move"])
    m_zero = float(t12["per_checkpoint"]["ckpt_zero"]["move"])

    assert abs(m_pos) > 0.05, f"Expected strong non-trivial policy output on tick 12, got {m_pos}"
    assert m_neg == pytest.approx(-m_pos, abs=1e-5)
    assert m_zero == 0.0
    assert t12["sign_conflict"] is True
    assert t12["flag"] == "SIGN_CONFLICT"
    assert t12["sign_counts"] == {"pos": 1, "neg": 1, "zero": 1, "unavailable": 0}
    assert t12["pairwise_sign_agreement_rate"] == 0.0
    assert t12["majority_sign_agreement_rate"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert t12["move_spread"] == pytest.approx(2.0 * abs(m_pos), abs=1e-5)
    expected_std = math.sqrt((m_pos ** 2 + m_neg ** 2) / 3.0)
    assert t12["move_std"] == pytest.approx(expected_std, abs=1e-5)

    # Also verify box_v2 triad triggers SIGN_CONFLICT cleanly
    b_dir = tmp_path / "box_triad"
    bp_pos, bp_neg, bp_zero = _make_sign_triad_m6(
        b_dir, seed=709, obs_version="clean_v2", action_space="box_v2"
    )
    rep_box = audit.run_real_plant_replay_audit([bp_pos, bp_neg, bp_zero], sc, device="cpu", skip_invariance=True)
    assert rep_box["cross_checkpoint_consistency"]["any_sign_conflict"] is True
    assert rep_box["cross_checkpoint_consistency"]["verdict"] == "SIGN_CONFLICT"


def test_cross_checkpoint_hold_disagreement_without_sign_conflict(tmp_path: Path) -> None:
    p_pos, _, p_zero = _make_sign_triad_m6(tmp_path, seed=711)
    sc = audit.build_builtin_scenarios(["paper_flow_sp_step"])

    report = audit.run_real_plant_replay_audit([p_pos, p_zero], sc, device="cpu", skip_invariance=True)
    cc = report["cross_checkpoint_consistency"]
    assert cc["any_sign_conflict"] is False
    pf_cc = cc["per_scenario"]["paper_flow_sp_step"]
    t12 = next(d for d in pf_cc["key_tick_details"] if d["tick_index"] == 12 and d["mv_id"] == "op")
    assert t12["sign_conflict"] is False
    assert t12["hold_disagreement"] is True
    assert t12["flag"] == "HOLD_DISAGREEMENT"
    assert t12["pairwise_sign_agreement_rate"] == 0.0


def test_cross_checkpoint_mixed_m6_and_m7_audit(tmp_path: Path) -> None:
    pol_m6 = _make_tiny_m6(seed=731)
    p_m6 = tmp_path / "m6_seed.pt"
    save_deploy_checkpoint(pol_m6, p_m6)
    p_m7 = _make_tiny_m7(tmp_path, seed=732)

    sc = audit.build_builtin_scenarios(["paper_flow_sp_step", "expired_sensor_gate"])
    report = audit.run_real_plant_replay_audit([p_m6, p_m7], sc, device="cpu")
    assert report["summary"]["all_compliance_passed"] is True
    assert report["summary"]["all_safety_gates_passed"] is True
    assert report["summary"]["all_affine_invariance_passed"] is True
    assert report["cross_checkpoint_consistency"]["enabled"] is True
    families = {c["label"]: c["family"] for c in report["checkpoints"]}
    assert families == {"m6_seed": "m6", "ckpt_m7_tiny": "m7"}


# ==============================================================================
# 6. Positive Affine Engineering-Unit Invariance (Extreme Scales + Negative Control)
# ==============================================================================
@pytest.mark.parametrize(
    "cv_tf,mv_tf",
    [
        ((1.8, 32.0), (3.7, -125.0)),          # degC -> degF & shifted MV
        ((1000.0, 50000.0), (0.005, -12.3)),   # extreme 10^3x CV & 5e-3x MV
    ],
)
def test_affine_engineering_unit_invariance_exact_on_m6(
    tmp_path: Path, cv_tf: tuple[float, float], mv_tf: tuple[float, float]
) -> None:
    pol = _make_tiny_m6(seed=801, obs_version="clean_v2", action_space="box_v2", readout_std=0.5)
    ckpt = tmp_path / "m6_inv.pt"
    save_deploy_checkpoint(pol, ckpt)
    loaded = audit.load_control_v1_checkpoint(ckpt, device="cpu")

    for sc_name in ("paper_flow_sp_step", "heat_exchanger_disturbance", "unsigned_link_handover"):
        sc = audit.build_builtin_scenarios([sc_name])[0]
        base_rep = audit.replay_checkpoint_on_scenario(loaded, sc, device="cpu")
        cid = next(iter(sc.point_table["cv"]))
        mid = next(iter(sc.point_table["mv"]))
        # Verify the checkpoint emits genuinely non-trivial moves on the scenario
        max_mv = max(
            abs(float(t["moves"][mid]["move"]))
            for t in base_rep["tick_records"]
            if t["moves"][mid]["move"] is not None
        )
        assert max_mv > 0.05, f"Expected non-trivial actions on {sc_name}, got max |move|={max_mv}"
        inv = audit.run_affine_invariance_check(
            loaded,
            sc,
            base_rep,
            device="cpu",
            invariance_tol=1e-5,
            cv_transforms={cid: cv_tf},
            mv_transforms={mid: mv_tf},
        )
        assert inv["verdict"] == "PASS", f"{sc_name} failed affine invariance: {inv}"
        assert inv["status_exact_match"] is True
        assert inv["max_abs_move_diff"] <= 1e-5
        assert inv["max_norm_delta_diff"] <= 1e-5


def test_affine_invariance_with_zone_cv_directional_step_and_quantization(tmp_path: Path) -> None:
    """Verify affine invariance holds with zone CV, asymmetric `{down, up}` max_step, and MV resolution."""
    pol = _make_tiny_m6(seed=807, obs_version="clean_v2", action_space="box_v2", readout_std=0.45)
    ckpt = tmp_path / "m6_zone_quant.pt"
    save_deploy_checkpoint(pol, ckpt)
    loaded = audit.load_control_v1_checkpoint(ckpt, device="cpu")

    pt = {
        "version": INTERFACE_VERSION,
        "id": "zone_dir_quant_site",
        "revision": "1",
        "period_s": 5.0,
        "max_age_s": 12.5,
        "ttl_s": 5.0,
        "cv": {
            "level": {
                "unit": "%",
                "range": [0.0, 100.0],
                "limits": {"low": 10.0, "high": 90.0},
                "zone": {"low": 40.0, "high": 60.0},
                "tolerance": 2.0,
            }
        },
        "mv": {
            "pump": {
                "kind": "direct",
                "command": "P101.OP",
                "unit": "L/s",
                "range": [0.0, 50.0],
                "limits": {"low": 5.0, "high": 45.0},
                "max_step": {"down": 1.5, "up": 3.0},
                "resolution": 0.1,
                "actual_source": "valve_position",
            }
        },
        "links": [{"from": "pump", "to": "level", "connected": True, "direction": "negative"}],
    }
    events = []
    dts = []
    for k in range(6):
        t_s = 5.0 * k
        dts.append(audit._ts(t_s))
        lv = 50.0 if k < 4 else 68.0
        events.extend([
            audit._ev("level.pv", lv, t_s),
            audit._ev("pump.applied", 25.0, t_s),
            audit._ev("pump.actual", 25.0, t_s),
        ])
    sc = audit.ReplayScenario(
        name="zone_dir_quant",
        kind="operational",
        description="Zone CV + directional max_step + quantization grid",
        point_table=pt,
        events=events,
        decision_timestamps=dts,
        key_ticks=[4],
        run_affine_invariance=True,
    )
    base_rep = audit.replay_checkpoint_on_scenario(loaded, sc, device="cpu")
    assert base_rep["compliance"]["verdict"] == "PASS"
    inv = audit.run_affine_invariance_check(loaded, sc, base_rep, device="cpu", invariance_tol=1e-4)
    assert inv["verdict"] == "PASS", f"Zone/quantized affine invariance failed: {inv}"


def test_causal_non_leakage_of_unarrived_future_events(tmp_path: Path) -> None:
    """Late-arriving events (`available_at > t_k`) MUST NOT alter decisions at `t_k`."""
    pol = _make_tiny_m6(seed=809, readout_std=0.5)
    ckpt = tmp_path / "m6_causal.pt"
    save_deploy_checkpoint(pol, ckpt)
    loaded = audit.load_control_v1_checkpoint(ckpt, device="cpu")

    sc_clean = audit.build_builtin_scenarios(["paper_flow_sp_step"])[0]
    rep_clean = audit.replay_checkpoint_on_scenario(loaded, sc_clean, device="cpu")

    # Append an extreme future/unarrived lab event with sampled_at=t12, available_at=t16
    extra_events = list(sc_clean.events) + [
        audit._ev("flow.pv", 175.0, sampled_s=12.0, available_s=16.0),
    ]
    sc_late = audit.ReplayScenario(
        name="paper_flow_with_late_event",
        kind="operational",
        description=sc_clean.description,
        point_table=sc_clean.point_table,
        events=extra_events,
        decision_timestamps=sc_clean.decision_timestamps,
        key_ticks=sc_clean.key_ticks,
        run_affine_invariance=False,
    )
    rep_late = audit.replay_checkpoint_on_scenario(loaded, sc_late, device="cpu")
    # Every tick 0..15 MUST be bit-exact identical because available_at == t16!
    for k in range(16):
        assert rep_late["tick_records"][k]["moves"] == rep_clean["tick_records"][k]["moves"]


def test_affine_invariance_negative_control_catches_mismatch(tmp_path: Path) -> None:
    """Corrupting baseline recorded moves proves the invariance check genuinely fails on drift."""
    pol = _make_tiny_m6(seed=811, readout_std=0.5)
    ckpt = tmp_path / "m6_inv_neg.pt"
    save_deploy_checkpoint(pol, ckpt)
    loaded = audit.load_control_v1_checkpoint(ckpt, device="cpu")
    sc = audit.build_builtin_scenarios(["paper_flow_sp_step"])[0]
    base_rep = audit.replay_checkpoint_on_scenario(loaded, sc, device="cpu")
    # Artificially corrupt baseline move on tick 12
    base_rep["tick_records"][12]["moves"]["op"]["move"] = (
        float(base_rep["tick_records"][12]["moves"]["op"]["move"]) + 0.25
    )
    inv = audit.run_affine_invariance_check(loaded, sc, base_rep, device="cpu", invariance_tol=1e-3)
    assert inv["verdict"] == "FAIL"
    assert inv["max_abs_move_diff"] >= 0.24


# ==============================================================================
# 7. User-Supplied JSON & CSV Trace Loading (`--trace`)
# ==============================================================================
def test_user_json_trace_with_safety_expectation(tmp_path: Path) -> None:
    pol = _make_tiny_m6(seed=901)
    ckpt = tmp_path / "m6_json_trace.pt"
    save_deploy_checkpoint(pol, ckpt)

    sc_src = audit.build_builtin_scenarios(["paper_flow_sp_step"])[0]
    # Add a revoked write_allowed tick at the end of the trace
    t_last_s = float(len(sc_src.decision_timestamps))
    extra_ts = audit._ts(t_last_s)
    events = list(sc_src.events) + [
        audit._ev("flow.pv", 112.0, t_last_s),
        audit._ev("flow.target", 130.0, t_last_s),
        audit._ev("op.applied", 50.0, t_last_s),
        audit._ev("op.actual", 50.0, t_last_s),
        audit._ev("op.write_allowed", False, t_last_s),
        audit._ev("op.mode", "remote", t_last_s),
        audit._ev("op.ack", "accepted", t_last_s),
    ]
    bundle = {
        "name": "custom_paper_json",
        "description": "Custom JSON trace bundle with revoked last tick",
        "point_table": sc_src.point_table,
        "events": events,
        "safety_expectations": [
            {
                "gate_name": "custom_revoked",
                "tick_index": len(sc_src.decision_timestamps),
                "mv_id": "op",
                "baseline_tick_index": len(sc_src.decision_timestamps) - 1,
                "expected_status": "unavailable",
                "expected_reason_substr": "write_not_allowed",
            }
        ],
    }
    tr_path = tmp_path / "custom_trace.json"
    tr_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    loaded_sc = audit.load_user_trace(tr_path)
    assert loaded_sc.name == "custom_paper_json"
    assert loaded_sc.kind == "user_trace"
    assert 12 in loaded_sc.key_ticks  # auto-detected SP step!

    report = audit.run_real_plant_replay_audit([ckpt], [loaded_sc], device="cpu")
    assert report["summary"]["all_compliance_passed"] is True
    assert report["summary"]["all_safety_gates_passed"] is True
    assert report["summary"]["all_affine_invariance_passed"] is True


def test_user_csv_traces_comma_and_semicolon_with_sidecar(tmp_path: Path) -> None:
    pol = _make_tiny_m6(seed=902)
    ckpt = tmp_path / "m6_csv_trace.pt"
    save_deploy_checkpoint(pol, ckpt)

    # 1. Comma-delimited dotted aio.control/v1 CSV with bad quality on final tick
    csv_dotted = tmp_path / "plant_dotted.csv"
    csv_dotted.write_text(
        "\n".join(
            [
                "time_s,cv.flow.pv,cv.flow.target,cv.flow.quality,mv.op.applied,mv.op.actual,mv.op.write_allowed",
                "0,100.0,100.0,good,40.0,40.0,true",
                "1,100.2,100.0,good,40.0,40.0,true",
                "2,100.1,108.0,good,40.0,40.0,true",
                "3,101.0,108.0,good,41.0,40.8,true",
                "4,101.5,108.0,bad,41.0,41.0,true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sc_dotted = audit.load_user_trace(csv_dotted, default_link_direction="positive")
    assert sc_dotted.key_ticks == [2]  # auto-detected target step 100 -> 108
    rep_d = audit.run_real_plant_replay_audit([ckpt], [sc_dotted], device="cpu")
    assert rep_d["summary"]["all_compliance_passed"] is True
    assert rep_d["summary"]["all_affine_invariance_passed"] is True
    # Confirm tick 4 bad-quality failed closed to unavailable!
    loaded = audit.load_control_v1_checkpoint(ckpt, device="cpu")
    raw_d = audit.replay_checkpoint_on_scenario(loaded, sc_dotted, device="cpu")
    assert raw_d["tick_records"][4]["moves"]["op"]["status"] == "unavailable"
    assert "quality_bad" in str(raw_d["tick_records"][4]["moves"]["op"]["reason"])

    # 2. Semicolon-delimited historian CSV (`time;sp;pv;op`) + sidecar `.meta.json`
    csv_semi = tmp_path / "historian_semi.csv"
    csv_semi.write_text(
        "\n".join(
            [
                "time;sp;pv;op",
                "0;110.0;110.0;50.0",
                "1;110.0;110.1;50.2",
                "2;118.0;110.0;50.2",
                "3;118.0;111.5;51.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    meta_semi = tmp_path / "historian_semi.meta.json"
    meta_semi.write_text(
        json.dumps(
            {
                "name": "paper_semi_csv",
                "point_table": {
                    "version": INTERFACE_VERSION,
                    "id": "paper_semi",
                    "revision": "1",
                    "period_s": 1.0,
                    "max_age_s": 3.0,
                    "ttl_s": 1.0,
                    "cv": {
                        "cv0": {
                            "unit": "m3/h",
                            "range": [0.0, 200.0],
                            "limits": {"low": 20.0, "high": 180.0},
                            "tolerance": 4.0,
                        }
                    },
                    "mv": {
                        "mv0": {
                            "kind": "direct",
                            "command": "FIC.OP",
                            "unit": "%",
                            "range": [0.0, 100.0],
                            "limits": {"low": 5.0, "high": 95.0},
                            "max_step": 2.0,
                            "actual_source": "none_unobserved",
                        }
                    },
                    "links": [{"from": "mv0", "to": "cv0", "connected": True, "direction": "positive"}],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    sc_semi = audit.load_user_trace(csv_semi)
    assert sc_semi.name == "paper_semi_csv"
    assert sc_semi.key_ticks == [2]
    rep_s = audit.run_real_plant_replay_audit([ckpt], [sc_semi], device="cpu")
    assert rep_s["summary"]["all_compliance_passed"] is True
    assert rep_s["summary"]["all_affine_invariance_passed"] is True


# ==============================================================================
# 8. CLI Entrypoint, Subprocess, RFC-8259 JSON, GFM Markdown & Rejections
# ==============================================================================
def test_cli_outputs_strict_rfc8259_json_and_gfm_markdown_and_exit_codes(tmp_path: Path) -> None:
    p_pos, p_neg, p_zero = _make_sign_triad_m6(tmp_path, seed=1001)
    json_out = tmp_path / "out" / "audit.json"
    md_out = tmp_path / "out" / "audit.md"

    # 1. Default run with SIGN_CONFLICT exits 0 (audit succeeds, conflict reported clearly)
    rc_default = audit.main(
        [
            "--ckpts",
            str(p_pos),
            str(p_neg),
            str(p_zero),
            "--builtin-scenarios",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--quiet",
        ]
    )
    assert rc_default == 0
    assert json_out.is_file() and md_out.is_file()

    # Verify strict RFC-8259 JSON (no NaN / Infinity tokens)
    raw_json = json_out.read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["interface_version"] == INTERFACE_VERSION
    assert parsed["summary"]["all_safety_gates_passed"] is True
    assert parsed["summary"]["all_affine_invariance_passed"] is True
    assert parsed["summary"]["any_sign_conflict"] is True
    assert parsed["summary"]["overall_verdict"] == "SIGN_CONFLICT"

    # Verify GFM Markdown contains all 5 sections + SIGN_CONFLICT table
    md_text = md_out.read_text(encoding="utf-8")
    for heading in (
        "## 1. Shadow-Mode Fail-Closed Safety Gates",
        "## 2. First-Step Direction & Magnitude Report",
        "## 3. Cross-Checkpoint Sign-Agreement & Dispersion",
        "### Flagged `SIGN_CONFLICT` Events",
        "## 4. Scale / Engineering-Unit Affine Invariance Check",
        "## 5. `aio.control/v1` Pure-Neural Deployment Compliance",
    ):
        assert heading in md_text, f"Missing Markdown heading {heading!r}"
    assert "SIGN_CONFLICT" in md_text
    assert "`+0`" not in md_text

    # 2. `--fail-on-conflict` returns exit code 3 when conflict is present, 0 when unanimous!
    rc_conflict = audit.main(
        [
            "--ckpts",
            str(p_pos),
            str(p_neg),
            "--scenarios",
            "paper_flow_sp_step",
            "--fail-on-conflict",
            "--quiet",
        ]
    )
    assert rc_conflict == 3

    rc_agree = audit.main(
        [
            "--ckpts",
            str(p_pos),
            str(p_pos),
            "--scenarios",
            "paper_flow_sp_step",
            "--fail-on-conflict",
            "--quiet",
        ]
    )
    assert rc_agree == 0

    # 3. Real subprocess invocation verifying standalone CLI script execution
    sub_json = tmp_path / "sub_audit.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_real_plant_replay.py"),
            "--ckpts",
            str(p_pos),
            "--scenarios",
            "paper_flow_sp_step",
            "expired_sensor_gate",
            "--json-out",
            str(sub_json),
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    sub_doc = json.loads(sub_json.read_text(encoding="utf-8"))
    assert sub_doc["summary"]["overall_verdict"] == "PASS"


def test_forbidden_training_checkpoint_rejected(tmp_path: Path) -> None:
    pol = _make_tiny_m6(seed=1101)
    good_p = tmp_path / "good.pt"
    bad_p = tmp_path / "corrupted_critic.pt"
    save_deploy_checkpoint(pol, good_p)
    raw = torch.load(good_p, map_location="cpu", weights_only=True)
    raw["state_dict"]["critic.v_head.weight"] = torch.zeros(1)
    torch.save(raw, bad_p)

    with pytest.raises(ValueError, match="forbidden"):
        audit.load_control_v1_checkpoint(bad_p, device="cpu")
