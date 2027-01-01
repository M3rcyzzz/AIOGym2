"""Comprehensive unit & end-to-end tests for the Official Go/No-Go Release Certification Harness (`scripts/certify_release.py`).

Covers:
  1. Checkpoint purity audit: pure M.6 (slew_v1 & clean_v2/box_v2), M.7, and M.2 checkpoints pass,
     while tainted pickle globals (pre-load fail-closed without executing payload), embedded simulator
     objects (`ProcessBatch`/`SimState`), forbidden train-only sections/keys, and non-finite tensors
     are rejected fail-closed.
  2. Static AST zero-formula audit & runtime controller attribute isolation (`PRIVILEGED`, forbidden
     formula/simulator refs, single-forward-pass compliance, write-authority clipping, `aio.control/v1`).
  3. Gate 2 (`hflash.conform()` 7/7 + locked reference file SHA-256 tamper detection).
  4. `evaluate_go_no_go()` complete fail-closed truth table:
     all-pass GO, lower-score NO-GO, tie-score NO-GO, safety-regression NO-GO, per-track safety NO-GO,
     missing-official-bench NO-GO, conform-fail NO-GO, purity-fail NO-GO, catastrophic-tail NO-GO,
     quiet33-blowup NO-GO, blind-audit-missing/fail NO-GO, and malformed empty report NO-GO.
  5. `--preflight-only` / `--dry-run` end-to-end CLI execution on a synthetic tiny `M6Policy` checkpoint
     emitting strict RFC-8259 `certification_report.json` + neutral bilingual `certification_summary.md`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aio.bench_v2 import BENCH_V2_REFS_PATH, V2_ALL_11_TRACKS
from aio.blind_audit import ExternalPlantSpec
from aio.m2_net import AIOM2Net, save_aio_m2_ckpt
from aio.m4.dev_diag_720 import DEV_BENCH_REFS_PATH
from aio.m4.dev_v2 import DEV_V2_SCORED_TRACKS
from aio.m6.controller import AIOM6PublicController
from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from aio.m7.model import M7Config, M7Policy, save_m7_checkpoint
from hflash.bench.audit import _build_audit_linear_batch
from hflash.control.baselines import StaticMPC
from hflash.core.step import reset

import scripts.certify_release as cr


# ==============================================================================
# Helpers
# ==============================================================================
def _make_tiny_m6(
    seed: int = 11,
    *,
    obs_version: str = "m2_legacy",
    action_space: str = "slew_v1",
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=64,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=16,
        obs_version=obs_version,
        action_space=action_space,
    )
    pol = M6Policy(cfg)
    with torch.no_grad():
        pol.mu_head[-1].weight.normal_(0.0, 0.05)
    return pol.eval()


def _make_all_pass_report() -> dict[str, Any]:
    """Build a canonical complete 5-gate certification report that satisfies every Go/No-Go gate."""
    dev_tracks = {
        t: {
            "group": "legacy_v1" if i < 6 else "new3_v2",
            "bench_score": 68.5,
            "safe_pct": 100.0,
            "mean_raw_loss": 8.2,
            "worst_10pct_raw_recovery": -15.0,
            "n_units": 16,
        }
        for i, t in enumerate(DEV_V2_SCORED_TRACKS)
    }
    bench_tracks = {
        t: {
            "track": t,
            "label": t,
            "era": "v1_archived" if i < 7 else "v2_locked",
            "n_units": 16,
            "steps": 720,
            "score": 66.0,
            "mean_raw_loss": 9.5,
            "worst_10pct_raw_recovery": -22.5,
            "safe_pct": 100.0,
            "static_mpc_score": 66.77 if t not in ("unpaired-12x5", "siso-1x1", "scale-invariance-n48") else None,
            "static_mpc_safe_pct": 100.0 if t not in ("unpaired-12x5", "siso-1x1", "scale-invariance-n48") else None,
        }
        for i, t in enumerate(V2_ALL_11_TRACKS)
    }
    return {
        "schema": cr.CERTIFICATION_SCHEMA,
        "metadata": {
            "mode": "full_certification",
            "model_name": "AIO M.6.250M.Candidate",
            "controller_type": "m6",
            "checkpoint": "/tmp/candidate.pt",
            "checkpoint_sha256": "a" * 64,
            "canonical_tensor_sha256": "b" * 64,
            "device": "cuda",
            "git_commit": "abcdef123456",
            "generated_at_utc": "2026-12-30T09:00:00Z",
            "official_exam_touched": True,
            "elapsed_total_s": 120.0,
        },
        "preflight_passed": True,
        "gates": {
            "gate1_purity_and_contract": {
                "gate": "gate1_purity_and_contract",
                "status": "PASS",
                "passed": True,
                "checkpoint_provided": True,
                "ast_zero_formula": {"passed": True, "violations": []},
                "checkpoint_purity": {"passed": True, "violations": []},
                "controller_contract": {
                    "passed": True,
                    "single_forward_pass_ok": True,
                    "violations": [],
                },
                "violations": [],
            },
            "gate2_conform_and_refs": {
                "gate": "gate2_conform_and_refs",
                "status": "PASS",
                "passed": True,
                "conform": {"passed": True, "passed_count": 7, "total_count": 7, "gates": []},
                "references": {"passed": True, "violations": []},
                "violations": [],
            },
            "gate3_pure_dev": {
                "gate": "gate3_pure_dev",
                "status": "PASS",
                "passed": True,
                "mode": "full",
                "pure_dev_only": True,
                "frozen_eval_touched": False,
                "dev_v1_score": 68.5,
                "dev_v2_new3_score": 68.5,
                "dev_v2_score": 68.5,
                "safe_pct": 100.0,
                "legacy_refs": {"omniplan_safe_full720": 97.62},
                "tracks": dev_tracks,
                "quiet33": {
                    "n": 33,
                    "knocked_out": 2,
                    "pre32_in_band_pct": 98.4,
                    "pre32_cmd_tv": 0.011,
                    "pre32_loss": 0.14,
                },
            },
            "gate4_official_bench_v2": {
                "gate": "gate4_official_bench_v2",
                "status": "COMPLETED",
                "opted_in": True,
                "passed": True,
                "complete_11_tracks": True,
                "baselines": {
                    "omniplan_overall_11": 58.54,
                    "omniplan_safe_pct": 100.0,
                    "omniplan_paired_8": 62.64,
                    "static_mpc_paired_8": 66.77,
                },
                "composite_11_track": {
                    "controller": "AIO M.6.250M.Candidate",
                    "n_tracks_total": 11,
                    "v2_overall_11_mean": 66.0,
                    "aio_on_mpc_comparable_mean": 69.5,
                    "mpc_comparable_mean": 66.77,
                    "mean_safe_pct": 100.0,
                    "tracks": bench_tracks,
                },
                "score_vs_j_divergent_tracks": [],
                "mech_heldout_footnote": {
                    "track": "mech-heldout",
                    "status": "raw_only",
                    "n_units": 14,
                    "mean_raw_loss": 4.2,
                    "safe_pct": 100.0,
                    "omniplan_mean_loss": 15.0,
                    "static_mpc_mean_loss": 2.56,
                },
                "violations": [],
            },
            "gate5_blind_audit": {
                "gate": "gate5_blind_audit",
                "status": "COMPLETED",
                "opted_in": True,
                "passed": True,
                "audit_seed": 1_187_654_321,
                "verdict": "PASS",
                "simulator_isolation_passed": True,
            },
        },
    }


class _MaliciousPicklePayload:
    """Test helper that serializes an `os.system` global into pickle bytecode (never executed)."""

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        import os

        return (os.system, ("echo SHOULD_NEVER_EXECUTE",))


# ==============================================================================
# 1. Checkpoint Purity Audit Tests (Pure Pass vs Tainted Fail-Closed)
# ==============================================================================
def test_checkpoint_purity_passes_pure_m6_m7_m2(tmp_path: Path) -> None:
    # M.6 slew_v1
    p_m6 = tmp_path / "m6_pure.pt"
    pol_m6 = _make_tiny_m6(seed=1)
    save_deploy_checkpoint(pol_m6, p_m6, checkpoint_step=5)
    r6 = cr.audit_checkpoint_purity(p_m6, controller_type="m6")
    assert r6["passed"] is True, r6
    assert r6["weights_only_load_ok"] is True
    assert r6["sha256"] and len(r6["sha256"]) == 64
    assert r6["canonical_tensor_sha256"] and len(r6["canonical_tensor_sha256"]) == 64
    assert r6["n_params"] > 0 and r6["violations"] == []

    # M.6 clean_v2 + box_v2
    p_m6b = tmp_path / "m6_box.pt"
    pol_m6b = _make_tiny_m6(seed=2, obs_version="clean_v2", action_space="box_v2")
    save_deploy_checkpoint(pol_m6b, p_m6b, checkpoint_step=6)
    r6b = cr.audit_checkpoint_purity(p_m6b, controller_type="m6")
    assert r6b["passed"] is True, r6b

    # M.7 tiny
    p_m7 = tmp_path / "m7_pure.pt"
    base_cfg = {"d": 32, "n_layers": 2, "n_heads": 4, "d_pair": 16, "n_plan_iters": 2, "window": 16, "lags": [1, 2, 4], "max_lag": 8}
    pol_m7 = M7Policy(
        M7Config(size="custom", d_grow=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64, temp_every=2, temp_window=16, max_lag=16, base_cfg=base_cfg)
    ).eval()
    save_m7_checkpoint(pol_m7, p_m7, checkpoint_step=3)
    r7 = cr.audit_checkpoint_purity(p_m7, controller_type="m7")
    assert r7["passed"] is True, r7

    # M.2 pure deploy
    p_m2 = tmp_path / "m2_pure.pt"
    pol_m2 = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4), max_lag=8).eval()
    save_aio_m2_ckpt(str(p_m2), pol_m2, policy_ema=pol_m2, meta={"iter": 7})
    r2 = cr.audit_checkpoint_purity(p_m2, controller_type="m2")
    assert r2["passed"] is True, r2


def test_checkpoint_purity_rejects_disallowed_pickle_global_before_load(tmp_path: Path) -> None:
    # A. Raw pickle with os.system global
    raw_bad = tmp_path / "evil_raw.pt"
    raw_bad.write_bytes(pickle.dumps({"evil": _MaliciousPicklePayload()}, protocol=4))
    res_raw = cr.audit_checkpoint_purity(raw_bad)
    assert res_raw["passed"] is False
    assert res_raw["weights_only_load_ok"] is False
    assert any("disallowed_pickle_global" in v for v in res_raw["violations"]), res_raw["violations"]

    # B. PyTorch zip checkpoint embedding a simulator ProcessBatch object
    sim_bad = tmp_path / "tainted_sim.pt"
    batch = _build_audit_linear_batch(n=2, nseg=1, seed=9001)
    torch.save({"config": {}, "state_dict": {"w": torch.zeros(2)}, "leaked_batch": batch}, sim_bad)
    res_sim = cr.audit_checkpoint_purity(sim_bad)
    assert res_sim["passed"] is False
    assert res_sim["weights_only_load_ok"] is False
    assert any("disallowed_pickle_global" in v for v in res_sim["violations"]), res_sim["violations"]


def test_checkpoint_purity_rejects_forbidden_keys_and_nonfinite_weights(tmp_path: Path) -> None:
    base_p = tmp_path / "clean.pt"
    pol = _make_tiny_m6(seed=3)
    save_deploy_checkpoint(pol, base_p)
    clean_raw = torch.load(base_p, map_location="cpu", weights_only=True)

    # 1. Forbidden top-level sections (optimizer, critic, aux, work_order)
    for bad_sec in ("optimizer", "aux", "critic_state", "privileged_teacher", "work_order"):
        p_bad = tmp_path / f"bad_top_{bad_sec}.pt"
        d_bad = copy.deepcopy(clean_raw)
        d_bad[bad_sec] = {"x": 1}
        torch.save(d_bad, p_bad)
        r = cr.audit_checkpoint_purity(p_bad)
        assert r["passed"] is False, f"Expected rejection for top key {bad_sec}"
        assert any("forbidden" in v for v in r["violations"]), r["violations"]

    # 2. Forbidden state_dict key (aux / critic / oracle / sysid)
    for bad_k in ("aux.head.weight", "critic.value.weight", "oracle_gain.weight", "sysid.proj.weight"):
        p_bad = tmp_path / f"bad_sd_{bad_k.split('.')[0]}.pt"
        d_bad = copy.deepcopy(clean_raw)
        d_bad["state_dict"][bad_k] = torch.zeros(2)
        torch.save(d_bad, p_bad)
        r = cr.audit_checkpoint_purity(p_bad)
        assert r["passed"] is False, f"Expected rejection for state_dict key {bad_k}"
        assert any("forbidden_key_fragment" in v for v in r["violations"]), r["violations"]

    # 3. Non-finite NaN / Inf tensor weight
    p_nan = tmp_path / "bad_nan.pt"
    d_nan = copy.deepcopy(clean_raw)
    first_k = next(iter(d_nan["state_dict"]))
    d_nan["state_dict"][first_k] = d_nan["state_dict"][first_k].clone()
    d_nan["state_dict"][first_k].view(-1)[0] = float("nan")
    torch.save(d_nan, p_nan)
    r_nan = cr.audit_checkpoint_purity(p_nan)
    assert r_nan["passed"] is False
    assert any("non_finite_tensor" in v for v in r_nan["violations"]), r_nan["violations"]

    # 4. Missing file fails closed
    r_miss = cr.audit_checkpoint_purity(tmp_path / "does_not_exist.pt")
    assert r_miss["passed"] is False
    assert any("checkpoint_not_found" in v for v in r_miss["violations"])


# ==============================================================================
# 2. Zero-Formula AST, Controller Attribute Isolation & Single-Forward-Pass Tests
# ==============================================================================
def test_deploy_ast_audit_passes_repo_and_rejects_tainted_module(tmp_path: Path) -> None:
    clean = cr.audit_deploy_ast(controller_type="auto")
    assert clean["passed"] is True, clean
    assert "aio/m6/controller.py" in clean["audited_files"]
    assert "aio/m4/control_v1.py" in clean["audited_files"]

    # Build a fake mini repo root with a tainted controller importing scipy.optimize & StaticMPC
    for rel in ("aio/m6/model.py", "aio/m6/controller.py", "aio/m4/control_v1.py"):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "aio/m6/controller.py").write_text(
        "import scipy.optimize\nfrom hflash.control.baselines import StaticMPC\nprice = electricity_price\n",
        encoding="utf-8",
    )
    bad = cr.audit_deploy_ast(controller_type="m6", repo_root=tmp_path)
    assert bad["passed"] is False
    assert any("scipy.optimize" in v for v in bad["violations"])
    assert any("StaticMPC" in v for v in bad["violations"])
    assert any("electricity_price" in v for v in bad["violations"])


def test_controller_attribute_isolation_and_single_pass_compliance() -> None:
    pol = _make_tiny_m6(seed=17)
    ctl = AIOM6PublicController(pol, device="cpu", units="physical")

    # Clean controller passes attribute isolation & full runtime contract (including aio.control/v1)
    attr_ok = cr.audit_controller_attributes(ctl)
    assert attr_ok["passed"] is True, attr_ok
    contract_ok = cr.audit_controller_contract(ctl, controller_type="m6", device="cpu")
    assert contract_ok["passed"] is True, contract_ok
    assert contract_ok["single_forward_pass_ok"] is True
    assert contract_ok["write_auth_zeroed_ok"] is True
    assert contract_ok["control_v1"]["passed"] is True
    assert contract_ok["control_v1"]["forbidden_economic_fields_rejected"] is True
    assert contract_ok["control_v1"]["idempotent"] is True
    assert contract_ok["control_v1"]["write_revoke_enforced"] is True
    assert contract_ok["control_v1"]["forward_passes_per_suggest"] == [1, 0, 1]

    # Taint 1: PRIVILEGED = True
    ctl_priv = AIOM6PublicController(_make_tiny_m6(seed=18), device="cpu")
    ctl_priv.PRIVILEGED = True
    r_priv = cr.audit_controller_attributes(ctl_priv)
    assert r_priv["passed"] is False
    assert any("privileged_flag_not_false" in v for v in r_priv["violations"])

    # Taint 2: Attached ProcessBatch / SimState / ExternalPlantSpec reference
    batch = _build_audit_linear_batch(n=2, nseg=1, seed=9001)
    st = reset(batch)
    import numpy as np

    ext_plant = ExternalPlantSpec(
        name="synthetic_ext",
        ncv=1,
        nmv=1,
        nx=1,
        dt=1.0,
        x0=np.zeros(1),
        u0=np.zeros(1),
        y0=np.zeros(1),
        u_lo=np.zeros(1),
        u_hi=np.ones(1),
        slew=np.ones(1),
        band=np.ones(1),
        trip_lo=-np.ones(1),
        trip_hi=np.ones(1),
        pairing=np.ones((1, 1)),
        gain_sign=np.ones(1),
        rhs=lambda t, x, u, d, f: x,
        measure=lambda x, u, f: x,
    )
    for bad_obj in (batch, st, ext_plant):
        ctl_sim = AIOM6PublicController(_make_tiny_m6(seed=19), device="cpu")
        ctl_sim._cache = bad_obj
        r_sim = cr.audit_controller_attributes(ctl_sim)
        assert r_sim["passed"] is False
        assert r_sim["forbidden_sim_ref"] is not None

    # Taint 3: Forbidden formula / privileged attribute names (PID / MPC / oracle / critic)
    for bad_attr in ("pid_gain", "mpc_solver", "oracle_ref", "critic_net", "smith_predictor"):
        ctl_f = AIOM6PublicController(_make_tiny_m6(seed=20), device="cpu")
        setattr(ctl_f, bad_attr, 1.0)
        r_f = cr.audit_controller_attributes(ctl_f)
        assert r_f["passed"] is False, f"Expected rejection for attribute {bad_attr}"
        assert any("forbidden_controller_attr" in v for v in r_f["violations"]), r_f["violations"]

    # Taint 4: Embedded StaticMPC object under a benign attribute name
    ctl_mpc_obj = AIOM6PublicController(_make_tiny_m6(seed=21), device="cpu")
    ctl_mpc_obj._helper = StaticMPC.from_batch(batch)
    r_mpc = cr.audit_controller_attributes(ctl_mpc_obj)
    assert r_mpc["passed"] is False
    assert any("StaticMPC" in v or "hflash.control" in v for v in r_mpc["violations"]), r_mpc["violations"]

    # Taint 5: Multi-forward-pass violation (controller calls policy.step twice per act)
    class _DoublePassController(AIOM6PublicController):
        def act(self, obs: Any) -> torch.Tensor:
            _ = super().act(obs)
            return super().act(obs)

    ctl_2x = _DoublePassController(_make_tiny_m6(seed=22), device="cpu")
    r_2x = cr.audit_controller_contract(ctl_2x, controller_type="m6", device="cpu")
    assert r_2x["passed"] is False
    assert r_2x["single_forward_pass_ok"] is False
    assert any("single_forward_pass_violated" in v for v in r_2x["violations"])


# ==============================================================================
# 3. Gate 2: Locked Reference Integrity & Tamper Detection
# ==============================================================================
def test_locked_references_verify_and_detect_tampering(tmp_path: Path) -> None:
    clean = cr.verify_locked_references()
    assert clean["passed"] is True, clean
    assert clean["bench_v2_anchors"]["omniplan_overall_11"] == pytest.approx(58.54, abs=1e-2)
    assert clean["bench_v2_anchors"]["static_mpc_paired_8"] == pytest.approx(66.77, abs=1e-2)
    assert clean["dev_refs_anchors"]["quiet33_count"] == 33
    assert clean["dev_refs_anchors"]["active25_count"] == 25

    # Tamper 1 byte of bench_v2_refs.json -> fail closed!
    tampered_bv2 = tmp_path / "bench_v2_refs.json"
    tampered_bv2.write_text(BENCH_V2_REFS_PATH.read_text(encoding="utf-8") + " ", encoding="utf-8")
    res_tamp = cr.verify_locked_references(
        bench_v2_refs_path=tampered_bv2,
        dev_bench_refs_path=DEV_BENCH_REFS_PATH,
    )
    assert res_tamp["passed"] is False
    assert any("ref_sha256_mismatch:aio/bench_v2_refs.json" in v for v in res_tamp["violations"])


# ==============================================================================
# 4. `evaluate_go_no_go()` Fail-Closed Truth Table Tests
# ==============================================================================
def test_evaluate_go_no_go_all_pass_returns_go() -> None:
    rep = _make_all_pass_report()
    dec = cr.evaluate_go_no_go(rep)
    assert dec["verdict"] == "GO", dec
    assert dec["go"] is True
    assert dec["fail_closed"] is True
    assert dec["reasons"] == []
    assert all(c["passed"] for c in dec["checks"].values())
    assert dec["metrics"]["delta_vs_omniplan_overall_11"] == pytest.approx(66.0 - 58.54, abs=1e-2)

    # Bilingual Markdown summary renders cleanly for GO
    rep["decision"] = dec
    md = cr.render_certification_summary_md(rep)
    assert "`GO`" in md
    assert "AIOGym Bench v2" in md
    assert "Quiet-33" in md
    assert "58.54" in md and "66.77" in md


@pytest.mark.parametrize(
    "case_name,mutator,expected_reason",
    [
        (
            "lower_score_than_omniplan",
            lambda r: r["gates"]["gate4_official_bench_v2"]["composite_11_track"].__setitem__("v2_overall_11_mean", 56.90),
            "failed_to_beat_omniplan_overall",
        ),
        (
            "tie_score_equals_omniplan_must_fail_closed",
            lambda r: r["gates"]["gate4_official_bench_v2"]["composite_11_track"].__setitem__("v2_overall_11_mean", 58.54),
            "failed_to_beat_omniplan_overall",
        ),
        (
            "overall_safety_regression",
            lambda r: r["gates"]["gate4_official_bench_v2"]["composite_11_track"].__setitem__("mean_safe_pct", 98.2),
            "safety_regression",
        ),
        (
            "single_track_safety_collapse",
            lambda r: r["gates"]["gate4_official_bench_v2"]["composite_11_track"]["tracks"]["mech-industrial"].__setitem__("safe_pct", 83.3),
            "safety_regression",
        ),
        (
            "track_marked_official_false",
            lambda r: r["gates"]["gate4_official_bench_v2"]["composite_11_track"]["tracks"]["shift-12x5"].__setitem__("official", False),
            "incomplete_11_track_bench_v2",
        ),
        (
            "missing_official_bench_v2_skipped",
            lambda r: r["gates"]["gate4_official_bench_v2"].update({"status": "SKIPPED", "passed": False}),
            "missing_or_incomplete_official_bench_v2",
        ),
        (
            "missing_official_bench_v2_key_deleted",
            lambda r: r["gates"].pop("gate4_official_bench_v2"),
            "missing_or_incomplete_official_bench_v2",
        ),
        (
            "conform_6_of_7_fail",
            lambda r: r["gates"]["gate2_conform_and_refs"]["conform"].update({"passed": False, "passed_count": 6}),
            "gate2_conform_or_refs_failed",
        ),
        (
            "ref_hash_mismatch_fail",
            lambda r: r["gates"]["gate2_conform_and_refs"]["references"].__setitem__("passed", False),
            "gate2_conform_or_refs_failed",
        ),
        (
            "gate1_purity_fail",
            lambda r: r["gates"]["gate1_purity_and_contract"]["checkpoint_purity"].__setitem__("passed", False),
            "gate1_purity_or_contract_failed",
        ),
        (
            "catastrophic_worst10_tail_collapse",
            lambda r: r["gates"]["gate4_official_bench_v2"]["composite_11_track"]["tracks"]["wired-cascade-12x5"].__setitem__("worst_10pct_raw_recovery", -950.0),
            "catastrophic_tail_collapse",
        ),
        (
            "catastrophic_track_score_collapse",
            lambda r: r["gates"]["gate4_official_bench_v2"]["composite_11_track"]["tracks"]["scale-invariance-n48"].__setitem__("score", -35.0),
            "catastrophic_tail_collapse",
        ),
        (
            "quiet33_in_band_blowup",
            lambda r: r["gates"]["gate3_pure_dev"]["quiet33"].__setitem__("pre32_in_band_pct", 70.0),
            "quiet33_blowup",
        ),
        (
            "quiet33_loss_blowup",
            lambda r: r["gates"]["gate3_pure_dev"]["quiet33"].__setitem__("pre32_loss", 12.5),
            "quiet33_blowup",
        ),
        (
            "quiet33_knocked_out_blowup",
            lambda r: r["gates"]["gate3_pure_dev"]["quiet33"].__setitem__("knocked_out", 24),
            "quiet33_blowup",
        ),
        (
            "missing_blind_audit",
            lambda r: r["gates"]["gate5_blind_audit"].update({"status": "SKIPPED", "passed": False}),
            "missing_or_incomplete_blind_audit",
        ),
        (
            "failed_blind_audit_isolation",
            lambda r: r["gates"]["gate5_blind_audit"].update({"verdict": "FAIL_ISOLATION", "simulator_isolation_passed": False, "passed": False}),
            "blind_audit_failed",
        ),
    ],
)
def test_evaluate_go_no_go_truth_table_fail_closed(
    case_name: str,
    mutator: Any,
    expected_reason: str,
) -> None:
    rep = _make_all_pass_report()
    mutator(rep)
    dec = cr.evaluate_go_no_go(rep)
    assert dec["verdict"] == "NO-GO", f"Case {case_name} unexpectedly returned GO: {dec}"
    assert dec["go"] is False
    assert expected_reason in dec["reasons"], f"Case {case_name}: expected {expected_reason!r} in {dec['reasons']}"


def test_evaluate_go_no_go_empty_report_fails_closed() -> None:
    dec = cr.evaluate_go_no_go({})
    assert dec["verdict"] == "NO-GO"
    assert dec["go"] is False
    assert len(dec["reasons"]) >= 4


# ==============================================================================
# 5. End-to-End `--preflight-only` / `--dry-run` on Synthetic Tiny `M6Policy`
# ==============================================================================
def test_preflight_only_end_to_end_on_tiny_m6_checkpoint(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "tiny_m6_candidate.pt"
    out_dir = tmp_path / "cert_out"
    pol = _make_tiny_m6(seed=42)
    save_deploy_checkpoint(pol, ckpt_path, checkpoint_step=100)

    rc = cr.main([
        "--checkpoint", str(ckpt_path),
        "--out-dir", str(out_dir),
        "--preflight-only",
        "--device", "cpu",
        "--quiet",
    ])
    assert rc == 0

    rep_json = out_dir / "certification_report.json"
    sum_md = out_dir / "certification_summary.md"
    assert rep_json.is_file()
    assert sum_md.is_file()

    report = json.loads(rep_json.read_text(encoding="utf-8"))
    assert report["schema"] == cr.CERTIFICATION_SCHEMA
    assert report["metadata"]["mode"] == "preflight_only"
    assert report["metadata"]["official_exam_touched"] is False
    assert report["preflight_passed"] is True
    assert report["gates"]["gate1_purity_and_contract"]["passed"] is True
    assert report["gates"]["gate1_purity_and_contract"]["controller_contract"]["single_forward_pass_ok"] is True
    assert report["gates"]["gate2_conform_and_refs"]["passed"] is True
    assert report["gates"]["gate2_conform_and_refs"]["conform"]["passed_count"] == 7
    assert report["gates"]["gate2_conform_and_refs"]["conform"]["total_count"] == 7
    assert report["gates"]["gate3_pure_dev"]["status"] == "SKIPPED"
    assert report["gates"]["gate4_official_bench_v2"]["status"] == "SKIPPED"
    assert report["gates"]["gate5_blind_audit"]["status"] == "SKIPPED"
    # Fail-closed release verdict MUST remain NO-GO until full certification passes
    assert report["decision"]["verdict"] == "NO-GO"
    assert report["decision"]["go"] is False

    md_text = sum_md.read_text(encoding="utf-8")
    assert "AIO Release Certification Report" in md_text
    assert "`NO-GO`" in md_text
    assert "conform=7/7" in md_text


def test_dry_run_rejects_tainted_checkpoint_and_blind_seed_guards(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "tainted.pt"
    bad_ckpt.write_bytes(pickle.dumps({"payload": _MaliciousPicklePayload()}, protocol=4))
    out_dir = tmp_path / "bad_out"

    rc = cr.main([
        "--checkpoint", str(bad_ckpt),
        "--out-dir", str(out_dir),
        "--dry-run",
        "--device", "cpu",
        "--quiet",
    ])
    assert rc == 1
    rep = json.loads((out_dir / "certification_report.json").read_text(encoding="utf-8"))
    assert rep["preflight_passed"] is False
    assert rep["gates"]["gate1_purity_and_contract"]["passed"] is False
    assert rep["decision"]["verdict"] == "NO-GO"

    # Blind audit without --audit-seed or with colliding training/M4-eval seeds must fail closed
    good_ckpt = tmp_path / "good.pt"
    save_deploy_checkpoint(_make_tiny_m6(seed=43), good_ckpt)
    with pytest.raises(ValueError, match="audit-seed"):
        cr.certify_release(checkpoint=good_ckpt, include_blind_audit=True, audit_seed=None)
    with pytest.raises(ValueError, match="collides"):
        cr.certify_release(checkpoint=good_ckpt, include_blind_audit=True, audit_seed=500_001)
    with pytest.raises(ValueError, match="collides"):
        cr.certify_release(checkpoint=good_ckpt, include_blind_audit=True, audit_seed=987_654_321)
    assert cr.assert_fresh_audit_seed(1_187_654_321) == 1_187_654_321


def test_gate4_fails_fast_on_unreadable_archived_v1_packs_without_running_bench_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 4 MUST preflight archived frozen-v1 packs BEFORE running V2_NEW_TRACKS and fail fast if unreadable."""
    def _forbid_run_bench_v2(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("run_bench_v2 must NOT execute when archived v1 packs fail preflight!")

    monkeypatch.setattr(cr, "run_bench_v2", _forbid_run_bench_v2)
    gate4 = cr.run_gate4_official_bench_v2(
        ctl=object(),
        controller_meta={"name": "test_candidate"},
        v1_refs_dir=tmp_path,
    )
    assert gate4["passed"] is False
    assert gate4["status"] == "INCOMPLETE"
    assert gate4["complete_11_tracks"] is False
    assert "archived_v1_packs_unreadable_or_superseded" in gate4["violations"]
    pf = gate4["archived_v1_preflight"]
    assert pf is not None
    assert pf["runnable_count"] == 0
    assert pf["total_count"] == 8
    assert pf["runnable_tracks"] == []
    assert len(pf["missing_or_superseded_tracks"]) == 8
    assert all(isinstance(r, str) and len(r) > 0 for r in pf["missing_or_superseded_tracks"].values())


def test_failed_audit_track_preserves_breakdown_without_shrinking_overall_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When any suite fails its frozen pack+refs audit, keep per-suite raw breakdown and never alter official denominators."""
    from aio.bench_v2 import V1_CORE_6_TRACKS, V2_NEW_TRACKS
    from aio.frozen_eval import CANONICAL_8_TRACK_NAMES, summarize_bench_eval

    # 1. summarize_bench_eval MUST exclude official=False / anchor_audit_failed tracks from official means
    suites_8 = [(nm, 16, f"{nm}.refs.json") for nm in CANONICAL_8_TRACK_NAMES]
    ev_with_fail: dict[str, dict[str, Any]] = {
        nm: {"status": "scored", "official": True, "score": 70.0, "safe": 100.0, "loss": 5.0}
        for nm in CANONICAL_8_TRACK_NAMES
    }
    ev_with_fail["shift-12x5"] = {
        "status": "anchor_audit_failed",
        "official": False,
        "audit_status": "failed",
        "score": 68.0,
        "safe": 100.0,
        "loss": 9.1234,
        "official_failure_reasons": ["suite_anchors_failed: below_floor=3 [17,18,59]"],
    }
    summary = summarize_bench_eval(ev_with_fail, suites_8, required_suites=CANONICAL_8_TRACK_NAMES)
    assert summary["complete"] is False
    assert summary["complete_8_tracks"] is False
    assert summary["main_mean"] is None
    assert summary["main_7_mean"] is None
    assert summary["all_8_mean"] is None
    assert "shift-12x5" not in summary["scored_tracks"]
    assert summary["audit_failed_tracks"] == ["shift-12x5"]

    # 2. Gate 4 preserves raw per-suite breakdown on composite['tracks']['shift-12x5'] while keeping official
    #    11-track / 6-track / paired-8 means as None (never silently dividing by 10 or 5)
    v1_eval_p = tmp_path / "v1_eval.json"
    v1_payload = {
        "tracks": {
            k: (
                {
                    "status": "anchor_audit_failed",
                    "official": False,
                    "audit_status": "failed",
                    "score": 64.2,
                    "safe": 100.0,
                    "loss": 8.75,
                    "worst_10pct_raw_recovery": -12.5,
                    "official_failure_reasons": ["suite_anchors_failed: below_floor=3 [17,18,59]"],
                }
                if k == "shift-12x5"
                else {
                    "status": "scored",
                    "official": True,
                    "audit_status": "passed",
                    "score": 66.0,
                    "safe": 100.0,
                    "loss": 4.2,
                    "worst_10pct_raw_recovery": -5.0,
                }
            )
            for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)
        }
    }
    v1_eval_p.write_text(json.dumps(v1_payload), encoding="utf-8")

    monkeypatch.setattr(cr, "verify_frozen_eval_manifest", lambda doc: {"official_comparable": True, "reasons": []})
    monkeypatch.setattr(
        cr,
        "run_bench_v2",
        lambda **kwargs: {
            "tracks": {
                t: {
                    "n_units": 16,
                    "steps": 720,
                    "bench_score": 65.0,
                    "mean_raw_loss": 6.0,
                    "worst_10pct_raw_recovery": -8.0,
                    "safe_pct": 100.0,
                }
                for t in V2_NEW_TRACKS
            }
        },
    )

    gate4 = cr.run_gate4_official_bench_v2(
        ctl=object(),
        controller_meta={"name": "test_candidate"},
        v1_eval_json=v1_eval_p,
    )
    assert gate4["passed"] is False
    assert "track_not_official:shift-12x5" in gate4["violations"]
    comp = gate4["composite_11_track"]
    assert comp["v2_overall_11_mean"] is None
    assert comp["v1_core_6_mean"] is None
    assert comp["aio_on_mpc_comparable_mean"] is None
    assert comp["mean_safe_pct"] is None
    tr_shift = comp["tracks"]["shift-12x5"]
    assert tr_shift["score"] is None
    assert tr_shift["official"] is False
    assert tr_shift["audit_status"] == "failed"
    assert tr_shift["mean_raw_loss"] == pytest.approx(8.75)
    assert tr_shift["raw_safe_pct"] == pytest.approx(100.0)
    assert tr_shift["diagnostic_score"] == pytest.approx(64.2)
    assert tr_shift["official_failure_reasons"] == ["suite_anchors_failed: below_floor=3 [17,18,59]"]
