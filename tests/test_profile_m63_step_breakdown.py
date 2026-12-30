"""Tests for `scripts/profile_m63_step_breakdown.py` (AIO M.6.3 `s6209` step breakdown profiler)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import aio.m6.trainer as m6_tr
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import AIOM2Controller
import scripts.profile_m63_step_breakdown as prof_mod


def test_op_counter_tracks_scalar_reads_and_nonzero_with_stages() -> None:
    stage = {"name": "stage_a"}
    with prof_mod._OpCounter(stage_getter=lambda: stage["name"], trace_callsites=True) as ctr:
        x = torch.tensor([0.0, 1.0, 2.0])
        _ = x.sum().item()
        _ = bool((x > 0).any().item())
        stage["name"] = "stage_b"
        _ = torch.nonzero(x > 0, as_tuple=False)
        _ = int((x > 0).sum().item())

    assert ctr.counts["scalar_read"] == 3
    assert ctr.counts["nonzero"] == 1
    assert ctr.by_stage["stage_a"]["scalar_read"] == 2
    assert ctr.by_stage["stage_b"]["scalar_read"] == 1
    assert ctr.by_stage["stage_b"]["nonzero"] == 1
    assert sum(ctr.scalar_callsites.values()) == 3
    assert sum(ctr.nonzero_callsites.values()) == 1
    assert any("test_profile_m63_step_breakdown.py" in loc for loc in ctr.scalar_callsites)


def test_profiler_restores_all_patches_cleanly_including_on_error(tmp_path: Path) -> None:
    t_sampler, b_builder, use_hc, pm_ovr = prof_mod._make_scenario_ticket_and_builder(
        "12x5", batch_size=3, prehistory=2, seed=6209
    )
    t_net = prof_mod._build_synthetic_omniplan("small", seed=6209)
    cfg = m6_tr.M6TrainConfig(
        size="small",
        obs_version="clean_v2",
        action_space="box_v2",
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        compact_ms=True,
        out_dir=str(tmp_path),
        seed=6209,
        device="cpu",
        bf16=False,
        compile_model=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<synthetic_omniplan>",
        phase1_best_of_3=True,
        handover_curriculum=use_hc,
        handover_prior_mix=pm_ovr,
        handover_continuous_scale_prob=0.0,
        phase1_iters=1,
        phase1_batch_size=3,
        episode_steps=4,
        max_prehistory=2,
        updates_per_iter=1,
        oracle_horizon=12,
        env_workers=0,
    )
    tr = m6_tr.M6Trainer(
        cfg,
        ticket_sampler=t_sampler,
        batch_builder=b_builder,
        phase1_teacher_policy=t_net,
    )

    watched = [
        (tr, "_load_phase1_episode"),
        (tr.policy, "step"),
        (tr.ema_policy, "step"),
        (tr, "_forward_seq_fn"),
        (tr.optimizer, "step"),
        (m6_tr, "hflash_observe"),
        (m6_tr, "hflash_step"),
        (m6_tr, "extract_m6_step_features"),
        (AIOM2Controller, "act"),
        (AdaptiveCausalOracleM2, "query"),
        (torch.Tensor, "backward"),
    ]
    before = [
        (owner, attr, getattr(owner, attr), hasattr(owner, "__dict__") and (attr in owner.__dict__))
        for owner, attr in watched
    ]

    with prof_mod.StepBreakdownProfiler(tr):
        assert getattr(m6_tr, "hflash_observe") != before[5][2]
        assert getattr(torch.Tensor, "backward") != before[10][2]

    for owner, attr, orig, had_in_dict in before:
        assert getattr(owner, attr) == orig, f"{attr} was not restored after normal exit"
        if hasattr(owner, "__dict__"):
            assert (attr in owner.__dict__) == had_in_dict, f"{attr} leaked into __dict__ after normal exit"

    with pytest.raises(RuntimeError, match="boom"):
        with prof_mod.StepBreakdownProfiler(tr):
            raise RuntimeError("boom")

    for owner, attr, orig, had_in_dict in before:
        assert getattr(owner, attr) == orig, f"{attr} was not restored after exception"
        if hasattr(owner, "__dict__"):
            assert (attr in owner.__dict__) == had_in_dict, f"{attr} leaked into __dict__ after exception"


@pytest.mark.parametrize(
    ("scenario", "exp_c", "exp_m"),
    [
        ("12x5", 12, 5),
        ("24x10", 24, 10),
        ("wired", 12, 5),
        ("cont_n37x30", 37, 30),
        ("quiet_12x5", 12, 5),
        ("partial_both_12x5", 12, 5),
    ],
)
def test_profile_scenario_canonical_suite_and_reconciliation(scenario: str, exp_c: int, exp_m: int) -> None:
    rec = prof_mod.profile_scenario(
        scenario,
        size="small",
        device="cpu",
        episode_steps=6,
        prehistory=2,
        batch_size=3,
        updates_per_iter=1,
        oracle_horizon=16,
        seed=6209,
        run_sync_audit=True,
    )
    si = rec["shape_info"]
    assert si["C"] == exp_c
    assert si["M"] == exp_m
    assert si["pre_steps"] == 2
    assert si["T_total"] == 8

    hw = rec["timing"]["headline_wall_ms"]
    required_keys = (
        "a_env_batch_build_ms",
        "b_prehistory_replay_ms",
        "c_student_step_ms",
        "d_omniplan_step_ms",
        "e_wcl_oracle_ms",
        "f_hflash_step_ms",
        "g_obs_feature_pack_ms",
        "rollout_other_ms",
        "h_phase1_update_ms",
        "collect_total_ms",
        "step_total_ms",
    )
    for k in required_keys:
        assert k in hw
        assert hw[k] >= 0.0

    assert hw["b_prehistory_replay_ms"] > 0.0
    assert hw["h_phase1_update_ms"] > 0.0

    reconciled = (
        hw["a_env_batch_build_ms"]
        + hw["b_prehistory_replay_ms"]
        + hw["c_student_step_ms"]
        + hw["d_omniplan_step_ms"]
        + hw["e_wcl_oracle_ms"]
        + hw["f_hflash_step_ms"]
        + hw["g_obs_feature_pack_ms"]
        + hw["rollout_other_ms"]
        + hw["h_phase1_update_ms"]
    )
    tol = max(3.0, 0.05 * hw["step_total_ms"])
    assert abs(reconciled - hw["step_total_ms"]) <= tol, (
        f"reconciled={reconciled:.3f} vs step_total={hw['step_total_ms']:.3f} on {scenario}"
    )

    sa = rec["sync_audit"]
    assert sa["audited"] is True
    assert sa["total_scalar_reads"] > 0
    assert sa["rollout_update_scalar_reads"] > 0
    assert sa["rollout_update_scalar_reads"] <= sa["total_scalar_reads"]
    assert len(sa["top_scalar_callsites"]) > 0
    assert len(sa["top_rollout_scalar_callsites"]) > 0
    assert len(sa["by_stage"]) > 0

    sub = rec["timing"]["sub_stages"]
    if scenario == "quiet_12x5":
        assert si["ora_eligible_frac"] == 0.0
        assert si["quiet_ora_blocked"] == 1
        assert "wcl_oracle_query" not in sub
        # Confirms Branch 2 aux_oracle & hflash_step STILL ran on dead quiet rows (3x expansion)
        assert sub["hflash_step_linear"]["calls"] == 6
        assert sub["aux_oracle_linearize"]["calls"] == 6
    elif scenario == "wired":
        assert sub["hflash_step_wired"]["calls"] == 6
        assert sa["total_scalar_reads"] >= 100
    elif scenario == "partial_both_12x5":
        assert si["prior_mode"] == "partial_both"
        assert sub["prior_mask"]["calls"] >= 6
        assert any("handover_curriculum.py" in row["callsite"] for row in sa["top_scalar_callsites"])


def test_audit_handover_shape_cardinality_deterministic() -> None:
    a1 = prof_mod.audit_handover_shape_cardinality(steps=50, seed=6209)
    a2 = prof_mod.audit_handover_shape_cardinality(steps=50, seed=6209)
    assert a1 == a2
    assert a1["steps"] == 50
    assert a1["cont_steps"] > 0
    assert a1["unique_cont_cm_count"] >= 10
    assert a1["unique_total_shape_count"] > a1["unique_cont_cm_count"]
    assert a1["unique_b_shape_pre_count"] >= a1["unique_total_shape_count"]
    assert [37, 30] in a1["unique_cont_cm"]


def test_cli_main_writes_valid_json_and_renders_table(tmp_path: Path) -> None:
    out_path = tmp_path / "m63_breakdown.json"
    report = prof_mod.main(
        [
            "--device",
            "cpu",
            "--size",
            "small",
            "--scenarios",
            "12x5",
            "--episode-steps",
            "4",
            "--prehistory",
            "2",
            "--batch-size",
            "3",
            "--updates-per-iter",
            "1",
            "--oracle-horizon",
            "12",
            "--shape-audit-steps",
            "10",
            "--out",
            str(out_path),
        ]
    )
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["schema"] == "aio.m63.step_breakdown_profile/v1"
    assert len(loaded["scenarios"]) == 1
    assert loaded["scenarios"][0]["scenario"] == "12x5"
    assert loaded["shape_cardinality"]["steps"] == 10

    tbl = prof_mod.format_breakdown_table(report)
    assert "12x5" in tbl
    assert "(a)Env" in tbl
    assert "(h)Upd" in tbl
    assert "(i)Roll" in tbl
