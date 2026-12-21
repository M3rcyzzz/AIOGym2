"""End-to-end wiring migration acceptance test for Issue #558 (2026-12-21T19:17:01Z).

Verifies that ONE compiled wiring entry point (`compile_wiring_recipe` / `SuiteRecipe`)
drives Training, Replay, and Bench directly with ZERO new plant-name branching in AIO across:
  1. Single-loop direct actuator & outer-PI setpoint
  2. Dual-loop shared supply across all 4 wirings (`direct/direct`, `pid_sp/pid_sp`,
     `direct/pid_sp`, `pid_sp/direct`)
  3. 13-port 6-zone ring header (`build_compositional_plant("header", 6, "ring")`)
     in both complementary mixed wirings (6 outflow PI + 7 direct, and swapped 7 PI + 6 direct)
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aio.m4.core import M4Config
from aio.m4.hflash_arena import HflashPretrainArena
from aio.m4.problem_slice import (
    WiringCoverageLedger,
    compare_policies_on_problem,
    freeze_arena_problem,
    record_adopted_replay,
    slice_problem_arena,
)
from aio.m4.train import BumplessPI, hold_policy, roll
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.plants.prior import build as build_prior
from hflash.wiring import (
    ChannelWiringSpec,
    compile_wiring_recipe,
    concat_wired_batches,
    inspect_plant_port_capabilities,
)
from hflash.wiring_acceptance import (
    HEADER6_DEFAULT_KP,
    HEADER6_DEFAULT_TI,
    HEADER6_MV_NAMES,
    HEADER6_PV_NAMES,
    build_header6_action_menus,
    evaluate_acceptance_stability,
    run_header6_wiring_sensitivity,
)


def _make_channel_specs(batch, roles: list[str], *, kp: list[float] | None = None, ti: list[float] | None = None):
    caps = inspect_plant_port_capabilities(batch)
    specs = []
    for j, role in enumerate(roles):
        cap = caps[j]
        if role == "outer_pi_sp":
            pv_idx = cap.eligible_inner_pvs[min(j, len(cap.eligible_inner_pvs) - 1)] if cap.eligible_inner_pvs else 0
            specs.append(
                ChannelWiringSpec(
                    mv_idx=j,
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"{cap.port_name}_sp",
                    write_unit=cap.unit,
                    role="outer_pi_sp",
                    inner_pv_idx=pv_idx,
                    kp=float(kp[j]) if kp is not None else 0.25,
                    ti=float(ti[j]) if ti is not None else 45.0,
                    readback_source="sp_readback",
                    fallback_on_remote_loss="inner_auto",
                )
            )
        else:
            specs.append(
                ChannelWiringSpec(
                    mv_idx=j,
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"{cap.port_name}_cmd",
                    write_unit=cap.unit,
                    role=role,
                    readback_source="actuator_pos",
                    fallback_on_remote_loss="field_local_manual",
                )
            )
    return specs


def _run_train_replay_bench_pipeline(batch, cfg: M4Config, ledger: WiringCoverageLedger, *, horizon: int = 8):
    """Run Training (`HflashPretrainArena.from_batch` + `roll` with fork) AND Replay/Comparison
    (`freeze_arena_problem` + `record_adopted_replay` + `slice_problem_arena` + `compare_policies_on_problem`)
    strictly from the compiled `ProcessBatch` with zero plant-name branching."""
    arena = HflashPretrainArena.from_batch(
        cfg,
        batch,
        steps=horizon,
        plan_steps=horizon,
        seed=(int(batch.seed[0].item()) if isinstance(batch.seed, torch.Tensor) else int(batch.seed)),
        device="cpu",
        prior="full",
        history="cold_start",
        archive_k=0,
        quiet=True,
    )
    problem = freeze_arena_problem(arena, plan_steps=horizon)
    assert problem.verify_integrity()

    # 1. Training path: G=2 forked rollout directly on the wired arena
    ep_train = roll(
        SimpleNamespace(cfg=cfg),
        slice_problem_arena(problem, horizon=horizon),
        horizon,
        2,
        12345,
        0.0,
        amp=False,
        baseline=BumplessPI(0.35, 0.08),
    )
    assert ep_train["scores"].shape[:2] == (batch.n * 2, horizon)
    assert torch.isfinite(ep_train["scores"]).all()

    # 2. Replay path: record adopted commands separately from requested actions & verify horizon-slicing invariance
    rep_short = record_adopted_replay(problem, BumplessPI(0.35, 0.08), horizon=horizon // 2)
    rep_full = record_adopted_replay(problem, BumplessPI(0.35, 0.08), horizon=horizon)
    assert rep_short.requested_actions.shape[1] == horizon // 2
    assert rep_short.adopted_commands.shape == rep_short.requested_actions.shape
    assert torch.equal(rep_short.scores, rep_full.scores[:, : horizon // 2])
    assert torch.equal(rep_short.adopted_commands, rep_full.adopted_commands[:, : horizon // 2])
    for ek, ev in rep_short.events.items():
        assert torch.equal(ev, rep_full.events[ek][:, : horizon // 2])

    # 3. Independent policy comparison on the exact same frozen handover state
    cmp = compare_policies_on_problem(
        problem,
        {"hold": hold_policy, "pi": BumplessPI(0.35, 0.08)},
        horizon=horizon // 2,
    )
    assert set(cmp.replays.keys()) == {"hold", "pi"}
    assert problem.verify_integrity()

    # 4. Accumulate 3-axis coverage (execution endpoint / writable time / effective updates)
    ledger.record_replay(
        rep_full,
        problem,
        rl_updated_mask=[True] * problem.n_units,
        rl_gradient_steps=1,
    )
    return problem, rep_full


def test_e2e_single_loop_dual_loop_and_13port_header_unified_migration():
    """All three tiers (single-loop, dual-loop 4-wiring, 13-port header) run through
    the exact same compiled wiring -> Training / Replay / Coverage pipeline."""
    cfg = M4Config(size="tiny", window=16, archive=0)
    ledger = WiringCoverageLedger()

    # Tier 1: Single-loop direct and outer_pi_sp
    b_single_base = build_prior(2, seed=7101, dims=(1, 1), quiet=True, permute_slots=False)
    b_single_dir = compile_wiring_recipe(b_single_base, _make_channel_specs(b_single_base, ["direct_actuator"]))
    b_single_pi = compile_wiring_recipe(b_single_base, _make_channel_specs(b_single_base, ["outer_pi_sp"]))
    p_s_dir, _ = _run_train_replay_bench_pipeline(b_single_dir, cfg, ledger, horizon=8)
    p_s_pi, _ = _run_train_replay_bench_pipeline(b_single_pi, cfg, ledger, horizon=8)
    assert all(ep == "direct_actuator" for ep in p_s_dir.execution_endpoints)
    assert all(ep == "outer_pi_sp" for ep in p_s_pi.execution_endpoints)

    # Tier 2: Dual-loop shared supply across ALL 4 wirings (heterogeneous batch concat!)
    b_dual_base = build_prior(2, seed=7201, dims=(2, 2), quiet=True, permute_slots=False)
    four_batches = [
        compile_wiring_recipe(b_dual_base, _make_channel_specs(b_dual_base, list(roles)))
        for roles in (
            ("direct_actuator", "direct_actuator"),
            ("outer_pi_sp", "outer_pi_sp"),
            ("direct_actuator", "outer_pi_sp"),
            ("outer_pi_sp", "direct_actuator"),
        )
    ]
    b_dual_all4 = concat_wired_batches(four_batches)
    p_dual, _ = _run_train_replay_bench_pipeline(b_dual_all4, cfg, ledger, horizon=8)
    assert set(p_dual.execution_endpoints) == {"direct_actuator", "outer_pi_sp", "mixed"}

    # Tier 3: 13-port 6-zone ring header in both complementary mixed wirings
    header_plant = build_compositional_plant("header", 6, "ring")
    b_hdr_base = build_mech(
        2,
        plants=[header_plant],
        seed=7301,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    spec0 = b_hdr_base.public_spec(episode=0, units="physical")
    mv_order = [spec0.mv_names.index(nm) for nm in HEADER6_MV_NAMES]
    pv_order = [spec0.row_names.index(nm) for nm in HEADER6_PV_NAMES]
    caps_hdr = inspect_plant_port_capabilities(b_hdr_base)

    def _compile_header_wiring(pi_on_outflow: bool):
        ch = []
        for canonical_pos, mv_idx in enumerate(mv_order):
            is_pi = (canonical_pos >= 7) if pi_on_outflow else (canonical_pos < 7)
            cap = caps_hdr[mv_idx]
            ch.append(
                ChannelWiringSpec(
                    mv_idx=mv_idx,
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"{cap.port_name}_{'sp' if is_pi else 'cmd'}",
                    write_unit=cap.unit,
                    role="outer_pi_sp" if is_pi else "direct_actuator",
                    inner_pv_idx=pv_order[canonical_pos] if is_pi else None,
                    kp=float(HEADER6_DEFAULT_KP[canonical_pos]) if is_pi else 0.0,
                    ti=float(HEADER6_DEFAULT_TI[canonical_pos]) if is_pi else 1e9,
                    readback_source="sp_readback" if is_pi else "actuator_pos",
                    fallback_on_remote_loss="inner_auto" if is_pi else "field_local_manual",
                )
            )
        ch.sort(key=lambda s: s.mv_idx)
        return compile_wiring_recipe(b_hdr_base, ch)

    b_hdr_a = _compile_header_wiring(pi_on_outflow=True)
    b_hdr_b = _compile_header_wiring(pi_on_outflow=False)
    p_hdr_a, _ = _run_train_replay_bench_pipeline(b_hdr_a, cfg, ledger, horizon=8)
    p_hdr_b, _ = _run_train_replay_bench_pipeline(b_hdr_b, cfg, ledger, horizon=8)
    assert p_hdr_a.nmv == 13 and p_hdr_b.nmv == 13
    assert all(ep == "mixed" for ep in p_hdr_a.execution_endpoints)
    assert all(ep == "mixed" for ep in p_hdr_b.execution_endpoints)

    # Verify 3-axis coverage ledger populated across all endpoints
    snap = ledger.to_dict()
    for ep in ("direct_actuator", "outer_pi_sp", "mixed"):
        assert snap["by_execution_endpoint"][ep]["instances"] > 0
        assert snap["writable_time"][ep]["writable_ticks"] > 0
        assert snap["effective_updates"][ep]["rl_gradient_updates"] > 0

    # Bench stability gate integration on 13-port header (1-seed smoke for speed)
    menus = build_header6_action_menus()
    assert tuple(len(menus[k]) for k in ("sparse_single", "coordinated_group", "refined_magnitude")) == (53, 341, 775)
    report = run_header6_wiring_sensitivity(
        seeds=(6291,),
        n_episodes=2,
        menus=("sparse_single", "coordinated_group"),
        correction_horizons=(1,),
        chunk_size=36,
    )
    assert all(c["first_tick_parity_ok"] for c in report["cells"])
    assert report["stability"]["status"] in ("stable", "diagnostic_only")
    assert "allow_training_mix_change" in report["stability"]


def test_zero_new_plant_name_branching_in_aio_problem_slice():
    """Guardrail from #558: AIO problem-slicing / wiring dispatch must not branch on plant names."""
    src = Path(__file__).resolve().parents[1] / "aio" / "m4" / "problem_slice.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    forbidden_literals = {"header", "exothermic_cstr_direct", "excstr", "qtank", "district_cooling", "mixing_tank_cascade"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in forbidden_literals, f"Forbidden plant-name literal {node.value!r} in problem_slice.py"
