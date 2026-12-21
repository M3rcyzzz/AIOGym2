"""Comprehensive tests for Issue #558 Pillar C: Problem-Generation vs Horizon-Slicing Decoupling.

Covers:
  1. Exact #558 (19:17:01Z) `exothermic_cstr_direct` diagnostic (8 batches x 8 units = 64 units,
     `seed=850710106 + 1000*i`, `history="cold_start"`, `industrial_drift=True`, `BumplessPI(0.42, 0.09)`):
     - Legacy coupled `steps=96` vs `steps=384` reproduces the 4/64 unit trip divergence.
     - Decoupled `FrozenProblem(plan_steps=96)` viewed at `horizon=96`, `192`, `384`,
       `HflashPretrainArena.from_frozen_problem(...)`, `HflashPretrainArena(..., frozen_problem=...)`,
       and `HflashPretrainArena(..., steps=h, plan_steps=96)` ALL yield 0/64 divergences and
       bit-identical scores, events, in-spec, adopted commands, and loss breakdowns on shared prefixes.
  2. Non-cold-start history + archive (`history="mixed"`, `archive_k=1`), linear (`HflashLinearArena`),
     compositional (`HflashCompositionalArena`), custom wired `ProcessBatch` (`from_batch`),
     chunked rollouts, `slew_per_s` invariance, SHA-256 fingerprints, and immutability checks.
  3. Hardware re-bucketing (`8` units vs `3+5` / `4+4` / `1*8`) and arbitrary unit permutations
     via `bucket_without_resampling` + `sample_single_wiring_per_instance` with bit-exact per-unit
     trajectories and zero resampling.
  4. Separated replay recording (`AdoptedCommandReplay`, `record_adopted_replay`) distinguishing
     `requested_actions` from plant-realized `adopted_commands` under saturation, slew degradation,
     revoked write authority, and trips, plus order-independent & mutation-free
     `compare_policies_on_problem`.
  5. Three-axis `WiringCoverageLedger` cleanly separating `by_execution_endpoint`, `writable_time`,
     and `effective_updates`, plus JSON serialization, merge additivity, and zero plant-name branching
     in `aio/m4/problem_slice.py`.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import inspect
import json
from pathlib import Path

import pytest
import torch

from aio.m4.core import M4Config
from aio.m4.eval_envs import BumplessPI, hold_policy
from aio.m4.hflash_arena import (
    HFLASH_TRAIN_MECH_PLANTS,
    HflashCompositionalArena,
    HflashLinearArena,
    HflashPretrainArena,
)
import aio.m4.problem_slice as ps_mod
from aio.m4.problem_slice import (
    EXECUTION_ENDPOINTS,
    AdoptedCommandReplay,
    FrozenProblem,
    WiringCoverageLedger,
    bucket_without_resampling,
    compare_policies_on_problem,
    generate_frozen_problem,
    record_adopted_replay,
    sample_single_wiring_per_instance,
    slice_problem_arena,
)
from hflash.core.types import FAULT_SLEW_DEGRADE, CapSpec, FaultSpec
from hflash.engine.solver import Plant
from hflash.plants.mech_builder import build_mech


def _assert_replay_prefix_bit_identical(
    short_rep: AdoptedCommandReplay,
    long_rep: AdoptedCommandReplay,
    prefix_h: int,
) -> None:
    assert short_rep.problem_fingerprint == long_rep.problem_fingerprint
    assert short_rep.schedule_fingerprint == long_rep.schedule_fingerprint
    assert torch.equal(short_rep.scores[:, :prefix_h], long_rep.scores[:, :prefix_h])
    assert torch.equal(short_rep.requested_actions[:, :prefix_h], long_rep.requested_actions[:, :prefix_h])
    assert torch.equal(short_rep.adopted_commands[:, :prefix_h], long_rep.adopted_commands[:, :prefix_h])
    assert torch.equal(short_rep.adopted_u[:, :prefix_h], long_rep.adopted_u[:, :prefix_h])
    assert torch.equal(short_rep.achieved_xv[:, :prefix_h], long_rep.achieved_xv[:, :prefix_h])
    assert torch.equal(short_rep.write_authority[:, :prefix_h], long_rep.write_authority[:, :prefix_h])
    assert torch.equal(short_rep.command_clipped_mask[:, :prefix_h], long_rep.command_clipped_mask[:, :prefix_h])
    assert set(short_rep.events.keys()) == set(long_rep.events.keys())
    for k in short_rep.events:
        assert torch.equal(short_rep.events[k][:, :prefix_h], long_rep.events[k][:, :prefix_h]), f"events[{k!r}] mismatch"
    assert set(short_rep.loss_breakdown.keys()) == set(long_rep.loss_breakdown.keys())
    for k in short_rep.loss_breakdown:
        assert torch.equal(
            short_rep.loss_breakdown[k][:, :prefix_h],
            long_rep.loss_breakdown[k][:, :prefix_h],
        ), f"loss_breakdown[{k!r}] mismatch"
    assert set(short_rep.in_spec.keys()) == set(long_rep.in_spec.keys())
    for k in short_rep.in_spec:
        assert torch.equal(short_rep.in_spec[k][:, :prefix_h], long_rep.in_spec[k][:, :prefix_h]), f"in_spec[{k!r}] mismatch"


# ---------------------------------------------------------------------------
# 1. Exact #558 (19:17:01Z) diagnostic: 64 exothermic_cstr_direct units
# ---------------------------------------------------------------------------
def test_558_cstr_64_unit_legacy_divergence_and_decoupled_zero_divergence() -> None:
    """Reproduce exact 4/64 legacy trip flip on `exothermic_cstr_direct`, and prove 0/64 divergence
    and bit-identical prefix trajectories across horizons 96 / 192 / 384 under decoupled generation."""
    cfg = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)

    legacy_96_dead: list[torch.Tensor] = []
    legacy_384_dead: list[torch.Tensor] = []
    frozen_96_dead: list[torch.Tensor] = []
    frozen_192_dead: list[torch.Tensor] = []
    frozen_384_dead: list[torch.Tensor] = []
    plan_96_dead: list[torch.Tensor] = []
    plan_384_dead: list[torch.Tensor] = []

    for i in range(8):
        seed = 850710106 + 1000 * i

        # (a) Legacy coupled default (backward compatibility preserved; still reproduces the 4/64 flip!)
        e_leg_96 = HflashPretrainArena(
            cfg, 8, "exothermic_cstr_direct", seed, "cpu", steps=96, history="cold_start", industrial_drift=True
        )
        e_leg_384 = HflashPretrainArena(
            cfg, 8, "exothermic_cstr_direct", seed, "cpu", steps=384, history="cold_start", industrial_drift=True
        )
        assert e_leg_96._batch.nseg != e_leg_384._batch.nseg
        pi_l96 = BumplessPI(0.42, 0.09)
        pi_l384 = BumplessPI(0.42, 0.09)
        leg_scores_96 = torch.empty(8, 96, 7)
        for t in range(96):
            c96, m96 = e_leg_96.step(pi_l96(e_leg_96, t))
            leg_scores_96[:, t, 0] = c96
            leg_scores_96[:, t, 1:] = m96
            e_leg_384.step(pi_l384(e_leg_384, t))
        legacy_96_dead.append(e_leg_96.dead.clone())
        legacy_384_dead.append(e_leg_384.dead.clone())

        # (b) Decoupled FrozenProblem(plan_steps=96) viewed at horizon=96, 192, 384
        prob = generate_frozen_problem(
            cfg,
            8,
            "exothermic_cstr_direct",
            seed,
            "cpu",
            plan_steps=96,
            history="cold_start",
            industrial_drift=True,
        )
        assert prob.verify_integrity()
        assert prob.plan_steps == 96
        assert prob.fixed_nseg == e_leg_96._batch.nseg
        assert len(prob.problem_sha256) == 64
        assert len(prob.schedule_fingerprint) == 64
        assert prob.metadata["problem_sha256"] == prob.problem_sha256
        assert prob.metadata["schedule_fingerprint"] == prob.schedule_fingerprint

        rep_96 = record_adopted_replay(prob, BumplessPI(0.42, 0.09), horizon=96)
        rep_192 = record_adopted_replay(prob, BumplessPI(0.42, 0.09), horizon=192)
        rep_384 = record_adopted_replay(prob, BumplessPI(0.42, 0.09), horizon=384)

        _assert_replay_prefix_bit_identical(rep_96, rep_192, 96)
        _assert_replay_prefix_bit_identical(rep_96, rep_384, 96)
        _assert_replay_prefix_bit_identical(rep_192, rep_384, 192)
        # Bit-exact backward parity with legacy steps=96
        assert torch.equal(rep_96.scores, leg_scores_96)
        assert prob.verify_integrity()

        frozen_96_dead.append(rep_96.events["dead"][:, 95].clone())
        frozen_192_dead.append(rep_192.events["dead"][:, 95].clone())
        frozen_384_dead.append(rep_384.events["dead"][:, 95].clone())

        # (c) Decoupled HflashPretrainArena(..., steps=h, plan_steps=96) directly
        e_p96 = HflashPretrainArena(
            cfg, 8, "exothermic_cstr_direct", seed, "cpu", steps=96, plan_steps=96, history="cold_start", industrial_drift=True
        )
        e_p384 = HflashPretrainArena(
            cfg, 8, "exothermic_cstr_direct", seed, "cpu", steps=384, plan_steps=96, history="cold_start", industrial_drift=True
        )
        assert e_p96._batch.nseg == e_p384._batch.nseg == prob.fixed_nseg
        pi_p96 = BumplessPI(0.42, 0.09)
        pi_p384 = BumplessPI(0.42, 0.09)
        p96_scores = torch.empty(8, 96, 7)
        p384_scores = torch.empty(8, 96, 7)
        for t in range(96):
            cp1, mp1 = e_p96.step(pi_p96(e_p96, t))
            cp2, mp2 = e_p384.step(pi_p384(e_p384, t))
            p96_scores[:, t, 0] = cp1
            p96_scores[:, t, 1:] = mp1
            p384_scores[:, t, 0] = cp2
            p384_scores[:, t, 1:] = mp2
        assert torch.equal(p96_scores, p384_scores)
        assert torch.equal(p96_scores, rep_96.scores)
        plan_96_dead.append(e_p96.dead.clone())
        plan_384_dead.append(e_p384.dead.clone())

    a_leg = torch.cat(legacy_96_dead)
    b_leg = torch.cat(legacy_384_dead)
    assert int((a_leg != b_leg).sum().item()) == 4, (
        f"Expected exact 4/64 legacy divergence from #558 (19:17:01Z), got {int((a_leg != b_leg).sum().item())}"
    )

    a_fp96 = torch.cat(frozen_96_dead)
    b_fp192 = torch.cat(frozen_192_dead)
    c_fp384 = torch.cat(frozen_384_dead)
    a_ps96 = torch.cat(plan_96_dead)
    b_ps384 = torch.cat(plan_384_dead)

    assert int((a_fp96 != b_fp192).sum().item()) == 0
    assert int((a_fp96 != c_fp384).sum().item()) == 0
    assert int((a_ps96 != b_ps384).sum().item()) == 0
    assert int((a_fp96 != a_ps96).sum().item()) == 0
    assert int((a_fp96 != a_leg).sum().item()) == 0


# ---------------------------------------------------------------------------
# 2. FrozenProblem contract, chunking, non-cold-start archive, linear & compositional
# ---------------------------------------------------------------------------
def test_frozen_problem_contract_immutability_chunking_and_arena_hooks() -> None:
    """Verify FrozenProblem immutability, slew_per_s, fingerprints, chunked rollouts, and
    HflashPretrainArena.from_frozen_problem / frozen_problem= / fixed_nseg= hooks."""
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    prob = generate_frozen_problem(
        cfg,
        8,
        "exothermic_cstr_direct",
        850710106,
        "cpu",
        plan_steps=48,
        fixed_nseg=5,
        history="mixed",
        industrial_drift=True,
        wrong_archive_prob=0.5,
    )

    # Immutable dataclass + JSON-serializable metadata
    with pytest.raises(FrozenInstanceError):
        prob.plan_steps = 999  # type: ignore[misc]
    meta_json = json.dumps(prob.metadata)
    assert prob.problem_sha256 in meta_json
    assert prob.schedule_fingerprint in meta_json
    assert prob.handover_tick == 64
    assert prob.fixed_nseg == 5
    assert prob.batch.nseg == 5
    assert prob.handover_archive is not None
    expected_slew_per_s = (
        prob.batch.c["slew"].to(torch.float64) / prob.batch.c["dt"].to(torch.float64)[:, None]
    ).to(prob.batch.c["slew"].dtype)
    assert torch.equal(prob.slew_per_s, expected_slew_per_s)
    assert torch.equal(prob.row_key, prob.batch._rng_row_key)
    assert prob.verify_integrity()

    # All three arena construction paths (slice_problem_arena, from_frozen_problem, frozen_problem=) match bit-for-bit
    e_slice = slice_problem_arena(prob, horizon=48)
    e_cls = HflashPretrainArena.from_frozen_problem(prob, horizon=96)
    e_init = HflashPretrainArena(cfg, 8, "exothermic_cstr_direct", 0, "cpu", steps=64, frozen_problem=prob)
    assert e_slice.steps == 48 and e_cls.steps == 96 and e_init.steps == 64
    assert e_slice.plan_steps == e_cls.plan_steps == e_init.plan_steps == 48
    assert e_slice._batch.nseg == e_cls._batch.nseg == e_init._batch.nseg == 5

    # Chunked rollout (16 + 16 + 16 on e_cls with horizon=96) vs monolithic 48 steps on e_slice & e_init
    pi_s, pi_c, pi_i = BumplessPI(0.30, 0.06), BumplessPI(0.30, 0.06), BumplessPI(0.30, 0.06)
    sc_s = torch.empty(8, 48, 7)
    sc_c = torch.empty(8, 48, 7)
    sc_i = torch.empty(8, 48, 7)
    for chunk_start in (0, 16, 32):
        for t in range(chunk_start, chunk_start + 16):
            cs, ms = e_slice.step(pi_s(e_slice, t))
            cc, mc = e_cls.step(pi_c(e_cls, t))
            ci, mi = e_init.step(pi_i(e_init, t))
            sc_s[:, t, 0], sc_s[:, t, 1:] = cs, ms
            sc_c[:, t, 0], sc_c[:, t, 1:] = cc, mc
            sc_i[:, t, 0], sc_i[:, t, 1:] = ci, mi
    assert torch.equal(sc_s, sc_c)
    assert torch.equal(sc_s, sc_i)
    assert e_slice.shadow_event_coverage()["by_mechanism_group"] == e_cls.shadow_event_coverage()["by_mechanism_group"]
    assert prob.verify_integrity()

    # Integrity verification MUST catch direct tensor tampering
    prob_copy = prob.slice_units(list(range(prob.n_units)))
    assert prob_copy.verify_integrity()
    prob_copy.handover_state.u[0, 0] += 0.123
    assert not prob_copy.verify_integrity()


def test_linear_compositional_and_custom_batch_horizon_decoupling() -> None:
    """Horizon slicing decoupling works across HflashLinearArena, HflashCompositionalArena, and
    arbitrary pre-built wired ProcessBatch (`HflashPretrainArena.from_batch`) with zero plant-name branching."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)

    # 1. Linear MIMO (constraint_conflict_cascade with CapSpec)
    p_lin = generate_frozen_problem(
        cfg,
        8,
        dims="12x5",
        seed=12345,
        device="cpu",
        plan_steps=32,
        history="mixed",
        arena_kwargs=dict(family="constraint_conflict_cascade"),
    )
    e_lin_32 = slice_problem_arena(p_lin, horizon=32)
    assert isinstance(e_lin_32, HflashLinearArena)
    r_lin_32 = record_adopted_replay(p_lin, BumplessPI(0.25, 0.05), horizon=32)
    r_lin_96 = record_adopted_replay(p_lin, BumplessPI(0.25, 0.05), horizon=96)
    _assert_replay_prefix_bit_identical(r_lin_32, r_lin_96, 32)

    # Direct HflashLinearArena(..., steps=h, plan_steps=32) also decouples cleanly
    el_a = HflashLinearArena(cfg, 8, "12x5", 12345, "cpu", steps=32, plan_steps=32, family="constraint_conflict_cascade", history="mixed")
    el_b = HflashLinearArena(cfg, 8, "12x5", 12345, "cpu", steps=96, plan_steps=32, family="constraint_conflict_cascade", history="mixed")
    assert el_a._batch.nseg == el_b._batch.nseg
    pa, pb = BumplessPI(0.25, 0.05), BumplessPI(0.25, 0.05)
    for t in range(32):
        ca, ma = el_a.step(pa(el_a, t))
        cb, mb = el_b.step(pb(el_b, t))
        assert torch.equal(ca, cb) and torch.equal(ma, mb)

    # 2. Compositional conservation network
    p_comp = generate_frozen_problem(
        cfg,
        6,
        comp_family="header",
        n_zones=3,
        topology="line",
        seed=42,
        device="cpu",
        plan_steps=24,
        history="mixed",
        industrial_drift=True,
    )
    e_comp_24 = slice_problem_arena(p_comp, horizon=24)
    assert isinstance(e_comp_24, HflashCompositionalArena)
    r_c24 = record_adopted_replay(p_comp, BumplessPI(0.25, 0.05), horizon=24)
    r_c72 = record_adopted_replay(p_comp, BumplessPI(0.25, 0.05), horizon=72)
    _assert_replay_prefix_bit_identical(r_c24, r_c72, 24)

    # 3. Custom pre-built ProcessBatch with metadata-declared outer_pi_sp wiring (ZERO plant-name lookup)
    P_custom = Plant("custom_wired_surge_tank", dt=10.0, time_unit=60.0, substeps=2)
    u0 = P_custom.mv("u_sp_flow", 0.0, 1.0, 0.1, 0.5)
    u1 = P_custom.mv("u_trim", 0.0, 1.0, 0.1, 0.5)
    x0 = P_custom.state("level", 0.5, lo=0.0, hi=1.0, scale=0.2)
    x1 = P_custom.state("temp", 0.5, lo=0.0, hi=1.0, scale=0.2)
    P_custom.der(x0, 0.7 * u0 + 0.15 * u1 - 0.85 * x0)
    P_custom.der(x1, 0.15 * u0 + 0.7 * u1 - 0.85 * x1)
    P_custom.out("level", x0, range=(0.0, 1.0), band=0.05, track=True, target=(0.25, 0.75))
    P_custom.out("temp", x1, range=(0.0, 1.0), band=0.05, track=True, target=(0.25, 0.75))

    b_custom = build_mech(4, seed=99, plants=[P_custom], dims="compact", nseg=4, fast_train=True)
    b_custom.meta["unit_wiring_ids"] = ("w_outer_a", "w_outer_b", "w_direct", "w_mixed")
    b_custom.meta["unit_wiring_roles"] = (
        {"u_sp_flow": "outer_pi_sp", "u_trim": "outer_pi_sp"},
        {"u_sp_flow": "outer_pi_sp", "u_trim": "outer_pi_sp"},
        {"u_sp_flow": "direct_actuator", "u_trim": "direct_actuator"},
        {"u_sp_flow": "outer_pi_sp", "u_trim": "direct_actuator"},
    )
    p_custom = generate_frozen_problem(
        cfg,
        batch=b_custom,
        seed=99,
        device="cpu",
        plan_steps=20,
        history="cold_start",
    )
    assert p_custom.wiring_id == ("w_outer_a", "w_outer_b", "w_direct", "w_mixed")
    assert p_custom.execution_endpoints == ("outer_pi_sp", "outer_pi_sp", "direct_actuator", "mixed")
    r_k20 = record_adopted_replay(p_custom, BumplessPI(0.25, 0.05), horizon=20)
    r_k60 = record_adopted_replay(p_custom, BumplessPI(0.25, 0.05), horizon=60)
    _assert_replay_prefix_bit_identical(r_k20, r_k60, 20)


# ---------------------------------------------------------------------------
# 3. Re-bucketing (`8` vs `3+5`), unit permutation & single-wiring-per-instance
# ---------------------------------------------------------------------------
def test_rebucketing_permutation_and_single_wiring_without_resampling() -> None:
    """Re-bucketing (8 units vs 3+5 split, 1*8 split) and permuting execution order yield
    bit-identical per-unit trajectories and preserve each unit's single sampled wiring."""
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    valid_wirings = ("wiring_direct_v1", "wiring_outer_pi_v1", "wiring_mixed_v1")
    role_by_wiring = {
        "wiring_direct_v1": "direct_actuator",
        "wiring_outer_pi_v1": "outer_pi_sp",
        "wiring_mixed_v1": {"F_cw": "outer_pi_sp", "F_in": "direct_actuator", "F_out": "direct_actuator", "F_trim": "direct_actuator"},
    }

    sampled_8 = sample_single_wiring_per_instance(8, valid_wirings, seed=202612)
    sampled_16 = sample_single_wiring_per_instance(16, valid_wirings, seed=202612)
    assert len(sampled_8) == 8
    assert all(w in valid_wirings for w in sampled_8)
    # Stateless per-instance hashing: first 8 units get identical wirings regardless of n_units!
    assert sampled_8 == sampled_16[:8]
    # Covers multiple wirings across 16 instances
    assert len(set(sampled_16)) >= 2

    roles_8 = [role_by_wiring[w] for w in sampled_8]
    prob = generate_frozen_problem(
        cfg,
        8,
        "exothermic_cstr_direct",
        850710106,
        "cpu",
        plan_steps=40,
        history="mixed",
        industrial_drift=True,
        wrong_archive_prob=0.5,
        wiring_id=sampled_8,
        wiring_roles=roles_8,
    )
    assert prob.wiring_id == sampled_8

    full_rep = record_adopted_replay(prob, BumplessPI(0.42, 0.09), horizon=40)

    # Split 8 units into 3 + 5 in a non-trivial permuted order
    perm = [5, 1, 7, 3, 0, 6, 2, 4]
    buckets = bucket_without_resampling(prob, [3, 5], horizon=40, order=perm)
    assert len(buckets) == 2
    assert buckets[0].unit_indices == (5, 1, 7)
    assert buckets[1].unit_indices == (3, 0, 6, 2, 4)

    reassembled_scores = torch.empty_like(full_rep.scores)
    reassembled_adopted = torch.empty_like(full_rep.adopted_commands)
    reassembled_dead = torch.empty_like(full_rep.events["dead"])
    reassembled_in_spec = torch.empty_like(full_rep.in_spec["spec_in_band_frac"])
    reassembled_trk = torch.empty_like(full_rep.loss_breakdown["track_loss"])
    seen_units: set[int] = set()

    for bk in buckets:
        assert bk.problem_fingerprint == prob.problem_sha256
        assert bk.wiring_ids == tuple(prob.wiring_id[i] for i in bk.unit_indices)
        assert bk.execution_endpoints == tuple(prob.execution_endpoints[i] for i in bk.unit_indices)
        # Verify frozen slew_per_s and row_key were sliced without resampling
        bk_slew_per_s = (
            bk.arena._batch.c["slew"].to(torch.float64) / bk.arena._batch.c["dt"].to(torch.float64)[:, None]
        ).to(prob.slew_per_s.dtype)
        assert torch.equal(bk_slew_per_s, prob.slew_per_s[list(bk.unit_indices)])
        assert torch.equal(bk.arena._batch._rng_row_key, prob.row_key[list(bk.unit_indices)])

        seen_units.update(bk.unit_indices)
        pi_bk = BumplessPI(0.42, 0.09)
        idx_list = list(bk.unit_indices)
        for t in range(40):
            c, m = bk.arena.step(pi_bk(bk.arena, t))
            reassembled_scores[idx_list, t, 0] = c
            reassembled_scores[idx_list, t, 1:] = m
            reassembled_adopted[idx_list, t, :] = bk.arena.last_adopted_command
            reassembled_dead[idx_list, t] = bk.arena.dead
            reassembled_in_spec[idx_list, t] = bk.arena.last_spec_in_band_frac
            reassembled_trk[idx_list, t] = bk.arena.last_trk_term

    assert seen_units == set(range(8))
    assert torch.equal(reassembled_scores, full_rep.scores)
    assert torch.equal(reassembled_adopted, full_rep.adopted_commands)
    assert torch.equal(reassembled_dead, full_rep.events["dead"])
    assert torch.equal(reassembled_in_spec, full_rep.in_spec["spec_in_band_frac"])
    assert torch.equal(reassembled_trk, full_rep.loss_breakdown["track_loss"])

    # Also verify single-unit buckets (1*8) yield bit-exact parity
    solo_buckets = bucket_without_resampling(prob, [1] * 8, horizon=16, order=list(reversed(range(8))))
    for bk in solo_buckets:
        u_i = bk.unit_indices[0]
        rep_u = record_adopted_replay(prob, BumplessPI(0.42, 0.09), horizon=16, unit_indices=[u_i])
        assert torch.equal(rep_u.scores[0], full_rep.scores[u_i, :16])
        assert torch.equal(rep_u.adopted_commands[0], full_rep.adopted_commands[u_i, :16])

    # Invalid bucket_sizes / duplicate order must fail loudly
    with pytest.raises(ValueError, match="sum\\(bucket_sizes\\)"):
        bucket_without_resampling(prob, [3, 3])
    with pytest.raises(ValueError, match="permutation"):
        bucket_without_resampling(prob, [4, 4], order=[0, 0, 1, 2, 3, 4, 5, 6])


# ---------------------------------------------------------------------------
# 4. Separated Replay Recording & Order-Independent Policy Comparison
# ---------------------------------------------------------------------------
def test_record_adopted_replay_separates_requested_vs_adopted_commands() -> None:
    """`AdoptedCommandReplay` strictly separates raw `requested_actions` from plant-adopted
    `adopted_commands` across saturation, slew degradation, revoked write-auth, and dead ticks."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)

    # Case A: Aggressive out-of-range & limit-saturating policy on exothermic_cstr_direct
    base_batch = build_mech(4, seed=77, plants=["exothermic_cstr_direct"], dims="compact", nseg=4, fast_train=True, permute_slots=True)
    # Attach explicit FAULT_SLEW_DEGRADE (param=0.25) on unit 0 and disjoint CapSpec narrow_lim conflict on unit 1
    flt = FaultSpec.from_single(
        batch_size=4,
        ncv=base_batch.ncv,
        nmv=base_batch.nmv,
        kind=FAULT_SLEW_DEGRADE,
        k0=0,
        dur=20,
        mv_idx=0,
        param=0.25,
        active=[True, False, False, False],
    )
    cap_act = torch.zeros((4, base_batch.nmv), dtype=torch.bool)
    cap_act[1, :] = True
    # Force cap_hi < ulo (0.01 < 0.05) with narrow_lim=True to trigger limit-conflict -> write_auth == 0 on unit 1!
    cap = CapSpec(
        active=cap_act,
        k0=torch.zeros((4, base_batch.nmv), dtype=torch.long),
        dur=torch.full((4, base_batch.nmv), 20, dtype=torch.long),
        cap_lo=torch.zeros((4, base_batch.nmv), dtype=torch.float32),
        cap_hi=torch.full((4, base_batch.nmv), 0.01, dtype=torch.float32),
        expose_obs=torch.tensor([False, True, False, False]),
        narrow_lim=torch.tensor([False, True, False, False]),
    )
    batch_ev = base_batch.with_faults(flt).with_cap(cap)
    prob = generate_frozen_problem(cfg, batch=batch_ev, seed=77, device="cpu", plan_steps=16, history="cold_start")

    # Request +1.5 on every MV on every tick (out of [-1, 1], hits slew degradation, hits revoked auth, hits uhi)
    def push_policy(env, tick: int) -> torch.Tensor:
        return torch.full_like(env.q, 1.5)

    rep = record_adopted_replay(prob, push_policy, horizon=16, policy_name="push_1p5")
    assert rep.requested_actions.shape == (4, 16, base_batch.nmv)
    assert rep.adopted_commands.shape == (4, 16, base_batch.nmv)
    assert rep.adopted_u.shape == (4, 16, base_batch.nmv)
    assert rep.achieved_xv.shape == (4, 16, base_batch.nmv)

    # Requested stays 1.5 everywhere while adopted is strictly bounded in [-1, 1]
    assert torch.allclose(rep.requested_actions, torch.full_like(rep.requested_actions, 1.5))
    assert float(rep.adopted_commands.abs().max().item()) <= 1.0 + 1e-5
    assert bool(rep.command_clipped_mask.all().item())

    # Unit 1 had revoked write authority (`mob == 0`) on tick 0 -> adopted_commands == 0 despite requested == 1.5!
    assert float(rep.write_authority[1, 0].abs().max().item()) == 0.0
    assert float(rep.adopted_commands[1, 0].abs().max().item()) == 0.0
    assert not bool(rep.events["writable"][1, 0].item())

    # Unit 0 had FAULT_SLEW_DEGRADE (param=0.25) on canonical MV 0 -> find its public slot and check <= 0.25!
    mv_perm_u0 = prob.batch.mv_perm[0].tolist() if prob.batch.mv_perm is not None else list(range(base_batch.nmv))
    pub_slot_mv0 = mv_perm_u0.index(0)
    assert abs(float(rep.adopted_commands[0, 0, pub_slot_mv0].item())) <= 0.25 + 1e-4
    assert bool(rep.events["fault_active"][0, 0].item())
    assert bool(rep.events["cap_active"][1, 0].item())

    # Verify loss_breakdown sums consistently: raw_op_cost == track + zone + travel + cmd on live ticks
    lb = rep.loss_breakdown
    live_m = rep.events["alive_pre"]
    recon = lb["track_loss"] + lb["zone_loss"] + lb["travel_penalty"] + lb["cmd_penalty"]
    assert torch.allclose(lb["raw_op_cost"][live_m], recon[live_m], atol=1e-5)


def test_compare_policies_on_problem_order_independent_and_unmutated() -> None:
    """`compare_policies_on_problem` runs each policy from isolated deep clones of the frozen
    handover state, is strictly order-independent, and leaves `FrozenProblem` unmutated."""
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    prob = generate_frozen_problem(
        cfg,
        6,
        "exothermic_cstr_direct",
        850710106,
        "cpu",
        plan_steps=32,
        history="mixed",
        industrial_drift=True,
    )
    fp_before = prob.problem_sha256
    sched_before = prob.schedule_fingerprint
    u_before = prob.handover_state.u.clone()
    y_before = prob.handover_state.y.clone()

    policies_fwd = {
        "hold": hold_policy,
        "pi_gentle": BumplessPI(0.12, 0.025),
        "pi_firm": BumplessPI(0.42, 0.09),
    }
    policies_rev = {
        "pi_firm": BumplessPI(0.42, 0.09),
        "pi_gentle": BumplessPI(0.12, 0.025),
        "hold": hold_policy,
    }

    cmp_fwd = compare_policies_on_problem(prob, policies_fwd, horizon=32)
    cmp_rev = compare_policies_on_problem(prob, policies_rev, horizon=32)

    assert cmp_fwd.problem_integrity_verified
    assert cmp_rev.problem_integrity_verified
    assert cmp_fwd.problem_fingerprint == cmp_rev.problem_fingerprint == fp_before
    assert cmp_fwd.schedule_fingerprint == cmp_rev.schedule_fingerprint == sched_before
    assert cmp_fwd.ranking == cmp_rev.ranking

    # Every policy's replay is bit-identical regardless of evaluation order
    for pname in ("hold", "pi_gentle", "pi_firm"):
        _assert_replay_prefix_bit_identical(cmp_fwd.replays[pname], cmp_rev.replays[pname], 32)
        assert cmp_fwd.summary[pname] == cmp_rev.summary[pname]
        # Dict-style lookup also works cleanly
        assert cmp_fwd[pname] is cmp_fwd.replays[pname]

    # Policies actually differ in behavior (Hold has 0 adopted commands while PI moves)
    assert float(cmp_fwd.replays["hold"].adopted_commands.abs().max().item()) == 0.0
    assert float(cmp_fwd.replays["pi_firm"].adopted_commands.abs().max().item()) > 0.0
    assert not torch.equal(cmp_fwd.replays["hold"].scores, cmp_fwd.replays["pi_firm"].scores)

    # FrozenProblem completely unmutated
    assert prob.verify_integrity()
    assert torch.equal(prob.handover_state.u, u_before)
    assert torch.equal(prob.handover_state.y, y_before)


# ---------------------------------------------------------------------------
# 5. Three-Axis Coverage Ledger (`WiringCoverageLedger`) & Zero Plant-Name Branching
# ---------------------------------------------------------------------------
def test_wiring_coverage_ledger_three_orthogonal_axes() -> None:
    """`WiringCoverageLedger` cleanly separates (1) by_execution_endpoint, (2) writable_time,
    and (3) effective_updates without conflating presence, write authority, or RL gradient updates."""
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)

    # 1. direct_actuator (exothermic_cstr_direct) — run with Hold (writable, 0 accepted interventions, 0 RL updates)
    p_direct = generate_frozen_problem(
        cfg, 4, "exothermic_cstr_direct", 101, "cpu", plan_steps=12, history="cold_start", wiring_id="w_direct_0"
    )
    assert p_direct.execution_endpoints == ("direct_actuator",) * 4
    r_direct_hold = record_adopted_replay(p_direct, hold_policy, horizon=12, policy_name="hold")

    # 2. mixed (excstr has Tsp=explicit_inner_pi -> built_in_sp AND q=direct_actuator -> unit endpoint "mixed")
    p_mixed = generate_frozen_problem(
        cfg, 2, "excstr", 202, "cpu", plan_steps=12, history="cold_start", wiring_id="w_excstr_mix"
    )
    assert p_mixed.execution_endpoints == ("mixed", "mixed")
    r_mixed_pi = record_adopted_replay(p_mixed, BumplessPI(0.25, 0.05), horizon=12, policy_name="pi")

    # 3. built_in_sp (mixing_tank_cascade has direct_substitution + first_order_follower_approx -> all built_in_sp)
    p_builtin = generate_frozen_problem(
        cfg, 2, "mixing_tank_cascade", 303, "cpu", plan_steps=12, history="cold_start", wiring_id="w_builtin_0"
    )
    assert p_builtin.execution_endpoints == ("built_in_sp", "built_in_sp")
    r_builtin_pi = record_adopted_replay(p_builtin, BumplessPI(0.25, 0.05), horizon=12, policy_name="pi")

    # 4. outer_pi_sp + unknown via metadata-dispatched custom batch (one unit with revoked write auth!)
    P_c = Plant("custom_ledger_unit", dt=5.0, time_unit=60.0, substeps=2)
    u = P_c.mv("u_cmd", 0.0, 1.0, 0.1, 0.5)
    x = P_c.state("x_lvl", 0.5, lo=0.0, hi=1.0, scale=0.2)
    P_c.der(x, 0.8 * u - 0.8 * x)
    P_c.out("x_lvl", x, range=(0.0, 1.0), band=0.05, track=True, target=(0.2, 0.8))
    b_c = build_mech(3, seed=404, plants=[P_c], dims="compact", nseg=2, fast_train=True)
    # Revoke write authority on unit 0 (outer_pi_sp) for all 12 ticks via disjoint narrow_lim cap
    cap_c = CapSpec(
        active=torch.tensor([[True], [False], [False]]),
        k0=torch.zeros((3, 1), dtype=torch.long),
        dur=torch.full((3, 1), 12, dtype=torch.long),
        cap_lo=torch.zeros((3, 1)),
        cap_hi=torch.full((3, 1), 0.005),
        expose_obs=torch.tensor([True, False, False]),
        narrow_lim=torch.tensor([True, False, False]),
    )
    b_c = b_c.with_cap(cap_c)
    p_custom = generate_frozen_problem(
        cfg,
        batch=b_c,
        seed=404,
        device="cpu",
        plan_steps=12,
        history="cold_start",
        wiring_id=("w_outer_locked", "w_outer_open", "w_unknown"),
        wiring_roles=("outer_pi_sp", "outer_pi_sp", "unknown"),
    )
    assert p_custom.execution_endpoints == ("outer_pi_sp", "outer_pi_sp", "unknown")

    def nonzero_push(env, tick: int) -> torch.Tensor:
        return torch.full_like(env.q, 0.3)

    r_custom = record_adopted_replay(p_custom, nonzero_push, horizon=12, policy_name="push")

    ledger_a = WiringCoverageLedger()
    # direct_actuator: Hold policy -> writable ticks > 0, accepted interventions == 0, rl_updates == 0
    ledger_a.record_replay(r_direct_hold, p_direct, rl_updated_mask=[False, False, False, False], rl_gradient_steps=0)
    # mixed: PI policy -> 1 of 2 trajectories entered RL update
    ledger_a.record_replay(r_mixed_pi, p_mixed, rl_updated_mask=[True, False], rl_gradient_steps=1)

    ledger_b = WiringCoverageLedger()
    # built_in_sp: PI policy -> both entered RL update
    ledger_b.record_replay(r_builtin_pi, p_builtin, rl_updated_mask=[True, True], rl_gradient_steps=2)
    # custom: unit 0 (outer_pi_sp, locked) has 0 writable ticks & 0 accepted interventions; unit 1 (outer_pi_sp, open) has 12 writable & 12 accepted; unit 2 (unknown) has 12 writable & 12 accepted
    ledger_b.record_replay(r_custom, p_custom, rl_updated_mask=[False, True, False], rl_gradient_steps=1)

    ledger = ledger_a.merge(ledger_b)
    d = ledger.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert set(d["by_execution_endpoint"].keys()) == set(EXECUTION_ENDPOINTS)
    assert set(d["writable_time"].keys()) == set(EXECUTION_ENDPOINTS)
    assert set(d["effective_updates"].keys()) == set(EXECUTION_ENDPOINTS)

    # Axis 1: by_execution_endpoint
    assert d["by_execution_endpoint"]["direct_actuator"]["instances"] == 4
    assert d["by_execution_endpoint"]["mixed"]["instances"] == 2
    assert d["by_execution_endpoint"]["built_in_sp"]["instances"] == 2
    assert d["by_execution_endpoint"]["outer_pi_sp"]["instances"] == 2
    assert d["by_execution_endpoint"]["unknown"]["instances"] == 1
    assert d["by_execution_endpoint"]["outer_pi_sp"]["unique_wiring_ids"] == ["w_outer_locked", "w_outer_open"]

    # Axis 2: writable_time separates locked outer_pi_sp (0/12) from open outer_pi_sp (12/12) -> 12/24 = 0.5!
    assert d["writable_time"]["outer_pi_sp"]["writable_ticks"] == 12
    assert d["writable_time"]["outer_pi_sp"]["total_ticks"] == 24
    assert d["writable_time"]["outer_pi_sp"]["writable_fraction_of_total"] == pytest.approx(0.5)
    assert d["writable_time"]["direct_actuator"]["writable_ticks"] > 0

    # Axis 3: effective_updates separates writable-but-Hold (0 accepted) from active interventions & RL updates!
    assert d["effective_updates"]["direct_actuator"]["accepted_interventions"] == 0
    assert d["effective_updates"]["direct_actuator"]["rl_gradient_updates"] == 0
    assert d["effective_updates"]["mixed"]["rl_gradient_updates"] == 1
    assert d["effective_updates"]["built_in_sp"]["rl_gradient_updates"] == 2
    assert d["effective_updates"]["outer_pi_sp"]["requested_interventions"] == 24
    assert d["effective_updates"]["outer_pi_sp"]["accepted_interventions"] < 24  # unit 0 rejected all 12!
    assert d["effective_updates"]["outer_pi_sp"]["accepted_interventions"] > 0
    assert d["effective_updates"]["outer_pi_sp"]["rl_gradient_updates"] == 1
    assert d["effective_updates"]["unknown"]["rl_gradient_updates"] == 0
    assert d["effective_updates"]["unknown"]["accepted_interventions"] > 0

    # Conservation across all 5 endpoints == totals
    assert d["totals"]["instances"] == sum(d["by_execution_endpoint"][ep]["instances"] for ep in EXECUTION_ENDPOINTS)
    assert d["totals"]["writable_ticks"] == sum(d["writable_time"][ep]["writable_ticks"] for ep in EXECUTION_ENDPOINTS)
    assert d["totals"]["total_ticks"] == sum(d["writable_time"][ep]["total_ticks"] for ep in EXECUTION_ENDPOINTS)
    assert d["totals"]["accepted_interventions"] == sum(
        d["effective_updates"][ep]["accepted_interventions"] for ep in EXECUTION_ENDPOINTS
    )
    assert d["totals"]["rl_gradient_updates"] == sum(
        d["effective_updates"][ep]["rl_gradient_updates"] for ep in EXECUTION_ENDPOINTS
    )


def test_compiled_wiring_batch_decoupling_rebucketing_and_ledger_integration() -> None:
    """End-to-end Pillar A (`hflash.wiring.compile_wiring_recipe`) + Pillar C (`FrozenProblem`)
    integration: horizon slicing, permuted re-bucketing, policy comparison, and 3-axis ledger
    all preserve `CompiledWiring` and `WiringSimState` bit-for-bit with zero plant-name branching."""
    from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe

    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)
    raw_batch = build_mech(
        4,
        seed=55801,
        plants=["qtank"],
        dims="compact",
        nseg=4,
        fast_train=True,
        permute_slots=False,
    )
    # Unit 0 & 1: both MVs outer_pi_sp; Unit 2: both direct_actuator; Unit 3: mixed (outer_pi_sp + direct_actuator)
    per_unit_specs = [
        [
            ChannelWiringSpec(
                mv_idx=0, physical_device_id="pump_0", write_tag="LIC0.SP", write_unit="norm",
                role="outer_pi_sp", inner_pv_idx=0, kp=0.35, ti=12.0, period_ticks=2,
            ),
            ChannelWiringSpec(
                mv_idx=1, physical_device_id="pump_1", write_tag="LIC1.SP", write_unit="norm",
                role="outer_pi_sp", inner_pv_idx=1, kp=0.35, ti=12.0, period_ticks=1,
            ),
        ],
        [
            ChannelWiringSpec(
                mv_idx=0, physical_device_id="pump_0", write_tag="LIC0.SP", write_unit="norm",
                role="outer_pi_sp", inner_pv_idx=0, kp=0.40, ti=10.0, delay_ticks=1,
            ),
            ChannelWiringSpec(
                mv_idx=1, physical_device_id="pump_1", write_tag="LIC1.SP", write_unit="norm",
                role="outer_pi_sp", inner_pv_idx=1, kp=0.40, ti=10.0, delay_ticks=0,
            ),
        ],
        [
            ChannelWiringSpec(
                mv_idx=0, physical_device_id="pump_0", write_tag="PUMP0.OP", write_unit="norm",
                role="direct_actuator",
            ),
            ChannelWiringSpec(
                mv_idx=1, physical_device_id="pump_1", write_tag="PUMP1.OP", write_unit="norm",
                role="direct_actuator",
            ),
        ],
        [
            ChannelWiringSpec(
                mv_idx=0, physical_device_id="pump_0", write_tag="LIC0.SP", write_unit="norm",
                role="outer_pi_sp", inner_pv_idx=0, kp=0.30, ti=15.0,
            ),
            ChannelWiringSpec(
                mv_idx=1, physical_device_id="pump_1", write_tag="PUMP1.OP", write_unit="norm",
                role="direct_actuator",
            ),
        ],
    ]
    wired_batch = compile_wiring_recipe(raw_batch, per_unit_specs)
    assert wired_batch.wiring_spec is not None

    prob = generate_frozen_problem(
        cfg,
        batch=wired_batch,
        seed=55801,
        device="cpu",
        plan_steps=20,
        history="cold_start",
    )
    assert prob.batch.wiring_spec is not None
    assert prob.handover_state.wiring_state is not None
    assert prob.execution_endpoints == ("outer_pi_sp", "outer_pi_sp", "direct_actuator", "mixed")
    assert all(w.startswith("compiled_wiring:") for w in prob.wiring_id)
    assert prob.verify_integrity()

    # Horizon slicing 20 vs 48 must be bit-identical on 0..19
    r20 = record_adopted_replay(prob, BumplessPI(0.25, 0.05), horizon=20)
    r48 = record_adopted_replay(prob, BumplessPI(0.25, 0.05), horizon=48)
    _assert_replay_prefix_bit_identical(r20, r48, 20)

    # Permuted re-bucketing [2, 2] must preserve WiringSimState & yield bit-exact trajectories
    buckets = bucket_without_resampling(prob, [2, 2], horizon=20, order=[3, 0, 2, 1])
    re_scores = torch.empty_like(r20.scores)
    for bk in buckets:
        assert bk.arena._state.wiring_state is not None
        pi = BumplessPI(0.25, 0.05)
        for t in range(20):
            c, m = bk.arena.step(pi(bk.arena, t))
            re_scores[list(bk.unit_indices), t, 0] = c
            re_scores[list(bk.unit_indices), t, 1:] = m
    assert torch.equal(re_scores, r20.scores)

    # Fork parity on a sliced wired arena
    e_fork = slice_problem_arena(prob, horizon=12)
    e_fork.fork(2)
    assert e_fork._state.wiring_state is not None
    assert e_fork._state.wiring_state.batch_size == 8
    c_f, _ = e_fork.step(torch.zeros(8, e_fork.m))
    assert torch.isfinite(c_f).all()

    # 3-axis ledger captures outer_pi_sp / direct_actuator / mixed from CompiledWiring cleanly
    ledger = WiringCoverageLedger()
    ledger.record_replay(r20, prob, rl_updated_mask=[True, False, True, True], rl_gradient_steps=1)
    d = ledger.to_dict()
    assert d["by_execution_endpoint"]["outer_pi_sp"]["instances"] == 2
    assert d["by_execution_endpoint"]["direct_actuator"]["instances"] == 1
    assert d["by_execution_endpoint"]["mixed"]["instances"] == 1
    assert d["effective_updates"]["outer_pi_sp"]["rl_gradient_updates"] == 1
    assert prob.verify_integrity()


def test_problem_slice_module_has_zero_plant_name_branching() -> None:
    """Constitutional check (#558 Pillar C): `aio/m4/problem_slice.py` dispatches strictly via
    `ProcessBatch` metadata/specs and contains ZERO hardcoded plant-name branching."""
    src = Path(inspect.getsourcefile(ps_mod) or "").read_text(encoding="utf-8")
    assert "if plant_name ==" not in src
    assert "if self.plant_name ==" not in src
    for pname in HFLASH_TRAIN_MECH_PLANTS:
        assert f'"{pname}"' not in src and f"'{pname}'" not in src, (
            f"Hardcoded plant name {pname!r} found in aio/m4/problem_slice.py!"
        )
