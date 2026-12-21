"""End-to-end wiring migration acceptance test for Issue #558 (2026-12-21T20:24:31Z).

Verifies that ONE compiled wiring entry point (`compile_wiring_recipe`) drives Training,
Replay, and Bench directly with ZERO new plant-name branching in AIO across:
  1. Single-loop direct actuator & outer-PI setpoint
  2. Dual-loop shared supply across all 4 wirings (`direct/direct`, `pid_sp/pid_sp`,
     `direct/pid_sp`, `pid_sp/direct`)
  3. 13-port 6-zone ring header (`build_compositional_plant("header", 6, "ring")`)
     with heterogeneous per-episode slot layouts bound by per-unit physical port names
     (`mv_name`/`inner_pv_name`, asserting 13/13 exact physical alignment on every episode)
  4. Single-evidence frozen wired pack -> Training / Replay / Thawed-Pack Bench tick-by-tick
     parity on BOTH dual-loop mixed wiring AND 13-port 6-zone ring header
  5. Real `DirectPolicy` + `AdamW` stochastic policy sampling (`aio.m4.rl.roll`) and policy
     gradient optimization (`aio.m4.rl.update`) driving `WiringCoverageLedger` (ZERO hand-filled
     RL masks)
  6. 100%-wired `run_header6_wiring_sensitivity` (`batch.wiring_spec is not None` on every
     single `step()` call).
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest
import torch

from aio.m4.core import DirectPolicy, M4Config
from aio.m4.hflash_arena import HflashPretrainArena, _BAND_TO_FIELD, _HUBER_DELTA, _huber_sq
from aio.m4.problem_slice import (
    WiringCoverageLedger,
    compare_policies_on_problem,
    derive_rl_participation_mask,
    freeze_arena_problem,
    record_adopted_replay,
    record_rl_training_step,
    slice_problem_arena,
)
from aio.m4.rl import roll as rl_roll, update as rl_update
from aio.m4.train import BumplessPI, hold_policy
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.core.step import reset, step
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.plants.prior import build as build_prior
from hflash.wiring import (
    ROLE_OUTER_PI_SP,
    ChannelWiringSpec,
    compile_wiring_recipe,
    concat_wired_batches,
    inspect_plant_port_capabilities,
)
import hflash.wiring_acceptance as wa
from hflash.wiring_acceptance import (
    HEADER6_DEFAULT_KP,
    HEADER6_DEFAULT_TI,
    HEADER6_MV_NAMES,
    HEADER6_PV_NAMES,
    build_header6_action_menus,
    run_header6_wiring_sensitivity,
)


def _make_channel_specs(
    batch,
    roles: list[str],
    *,
    kp: list[float] | None = None,
    ti: list[float] | None = None,
    initial_remote_auth: bool | list[bool] = True,
):
    caps = inspect_plant_port_capabilities(batch)
    spec0 = batch.public_spec(episode=0, units="physical")
    specs = []
    for j, role in enumerate(roles):
        cap = caps[j]
        auth_j = (
            bool(initial_remote_auth[j])
            if isinstance(initial_remote_auth, (list, tuple))
            else bool(initial_remote_auth)
        )
        if role == "outer_pi_sp":
            pv_idx = (
                cap.eligible_inner_pvs[min(j, len(cap.eligible_inner_pvs) - 1)]
                if cap.eligible_inner_pvs
                else 0
            )
            specs.append(
                ChannelWiringSpec(
                    mv_idx=j,
                    mv_name=spec0.mv_names[j],
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"{cap.port_name}_sp",
                    write_unit=cap.unit,
                    role="outer_pi_sp",
                    inner_pv_idx=pv_idx,
                    inner_pv_name=spec0.row_names[pv_idx],
                    kp=float(kp[j]) if kp is not None else 0.25,
                    ti=float(ti[j]) if ti is not None else 45.0,
                    readback_source="sp_readback",
                    fallback_on_remote_loss="inner_auto",
                    initial_remote_auth=auth_j,
                )
            )
        else:
            specs.append(
                ChannelWiringSpec(
                    mv_idx=j,
                    mv_name=spec0.mv_names[j],
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"{cap.port_name}_cmd",
                    write_unit=cap.unit,
                    role=role,
                    readback_source="actuator_pos",
                    fallback_on_remote_loss="field_local_manual",
                    initial_remote_auth=auth_j,
                )
            )
    return specs


def _compile_header6_named_wiring(
    b_hdr_base,
    *,
    pi_on_outflow: bool,
    remote_auth_by_mv: dict[str, bool] | None = None,
):
    """Compile 13-port 6-zone ring header wiring strictly via per-unit physical port names
    (`mv_name` / `inner_pv_name`) so heterogeneous per-episode slot orders align 13/13."""
    spec0 = b_hdr_base.public_spec(episode=0, units="physical")
    caps0 = inspect_plant_port_capabilities(b_hdr_base, episode=0)
    ch = []
    for canonical_pos, mv_nm in enumerate(HEADER6_MV_NAMES):
        pv_nm = HEADER6_PV_NAMES[canonical_pos]
        is_pi = (canonical_pos >= 7) if pi_on_outflow else (canonical_pos < 7)
        cap0 = caps0[spec0.mv_names.index(mv_nm)]
        auth_v = True if remote_auth_by_mv is None else bool(remote_auth_by_mv.get(mv_nm, True))
        ch.append(
            ChannelWiringSpec(
                mv_idx=None,
                mv_name=mv_nm,
                physical_device_id=f"HDR_{mv_nm}",
                write_tag=f"{mv_nm}_{'sp' if is_pi else 'cmd'}",
                write_unit=cap0.unit,
                role="outer_pi_sp" if is_pi else "direct_actuator",
                inner_pv_idx=None,
                inner_pv_name=pv_nm if is_pi else None,
                kp=float(HEADER6_DEFAULT_KP[canonical_pos]) if is_pi else 0.0,
                ti=float(HEADER6_DEFAULT_TI[canonical_pos]) if is_pi else 1e9,
                readback_source="sp_readback" if is_pi else "actuator_pos",
                fallback_on_remote_loss="inner_auto" if is_pi else "field_local_manual",
                initial_remote_auth=auth_v,
            )
        )
    return compile_wiring_recipe(b_hdr_base, ch)


def _assert_header6_13of13_physical_alignment(
    wired_batch,
    *,
    pi_on_outflow: bool,
    remote_auth_by_mv: dict[str, bool] | None = None,
) -> None:
    """Assert 13/13 exact physical port/device/inner-PV/auth alignment on EVERY episode."""
    expected_pv_by_mv = dict(zip(HEADER6_MV_NAMES, HEADER6_PV_NAMES))
    expected_pi_mvs = set(HEADER6_MV_NAMES[7:] if pi_on_outflow else HEADER6_MV_NAMES[:7])
    assert wired_batch.wiring_spec is not None
    for ep in range(wired_batch.n):
        sp_ep = wired_batch.public_spec(episode=ep, units="physical")
        caps_ep = inspect_plant_port_capabilities(wired_batch, episode=ep)
        matched = 0
        for j, mv_nm in enumerate(sp_ep.mv_names):
            assert caps_ep[j].port_name == mv_nm
            assert wired_batch.wiring_spec.physical_device_ids[ep][j] == f"HDR_{mv_nm}"
            exp_auth = True if remote_auth_by_mv is None else bool(remote_auth_by_mv.get(mv_nm, True))
            assert bool(wired_batch.wiring_spec.initial_remote_auth[ep, j].item()) is exp_auth
            if mv_nm in expected_pi_mvs:
                assert wired_batch.wiring_spec.roles(ep)[j] == "outer_pi_sp"
                pv_j = int(wired_batch.wiring_spec.inner_pv_idx[ep, j].item())
                assert 0 <= pv_j < len(sp_ep.row_names)
                assert sp_ep.row_names[pv_j] == expected_pv_by_mv[mv_nm]
            else:
                assert wired_batch.wiring_spec.roles(ep)[j] == "direct_actuator"
                assert int(wired_batch.wiring_spec.inner_pv_idx[ep, j].item()) == -1
            matched += 1
        assert matched == 13, f"Episode {ep} aligned {matched}/13 ports (expected 13/13)"


def _run_train_replay_bench_pipeline(
    batch,
    cfg: M4Config,
    policy: DirectPolicy,
    opt: torch.optim.Optimizer,
    ledger: WiringCoverageLedger,
    *,
    horizon: int = 8,
):
    """Run Training (`HflashPretrainArena.from_batch` + real `DirectPolicy` `rl_roll` + `rl_update`)
    AND Replay/Comparison (`freeze_arena_problem` + `record_adopted_replay` + `slice_problem_arena`
    + `compare_policies_on_problem`) strictly from the compiled `ProcessBatch` with ZERO hand-filled
    RL masks and ZERO plant-name branching."""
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

    # 1. Training path: G=2 forked stochastic rollout + real optimizer update on the wired arena
    ep_train = rl_roll(
        policy,
        slice_problem_arena(problem, horizon=horizon),
        steps=horizon,
        groups=2,
        seed=12345,
        sigma=0.2,
        amp=False,
    )
    assert ep_train["scores"].shape[:2] == (batch.n * 2, horizon)
    assert torch.isfinite(ep_train["scores"]).all()
    stats = rl_update(policy, ep_train, opt, amp=False)
    adv_rms = float(stats[3].item())
    grad_norm = float(stats[4].item())
    assert adv_rms > 0.0 and grad_norm > 0.0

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

    # 4. Accumulate 3-axis coverage strictly from real optimizer-driven RL participation (ZERO hand-filled masks!)
    rl_mask = record_rl_training_step(
        ledger,
        problem,
        ep_train,
        optimizer_step_applied=True,
        adv_rms=adv_rms,
        grad_norm=grad_norm,
        replay=rep_full,
    )
    assert bool(rl_mask.all().item())
    return problem, rep_full


def test_e2e_single_loop_dual_loop_and_13port_header_unified_migration(monkeypatch):
    """All three tiers (single-loop, dual-loop 4-wiring, 13-port header with per-unit physical-name
    binding) run through the exact same compiled wiring -> Training / Replay / Coverage pipeline,
    and `run_header6_wiring_sensitivity` executes 100% through wired `step()` (`counts[False] == 0`)."""
    cfg = M4Config(size="tiny", window=16, archive=0)
    torch.manual_seed(55801)
    policy = DirectPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    ledger = WiringCoverageLedger()

    # Tier 1: Single-loop direct and outer_pi_sp
    b_single_base = build_prior(2, seed=7101, dims=(1, 1), quiet=True, permute_slots=False)
    b_single_dir = compile_wiring_recipe(b_single_base, _make_channel_specs(b_single_base, ["direct_actuator"]))
    b_single_pi = compile_wiring_recipe(b_single_base, _make_channel_specs(b_single_base, ["outer_pi_sp"]))
    p_s_dir, _ = _run_train_replay_bench_pipeline(b_single_dir, cfg, policy, opt, ledger, horizon=8)
    p_s_pi, _ = _run_train_replay_bench_pipeline(b_single_pi, cfg, policy, opt, ledger, horizon=8)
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
    p_dual, _ = _run_train_replay_bench_pipeline(b_dual_all4, cfg, policy, opt, ledger, horizon=8)
    assert set(p_dual.execution_endpoints) == {"direct_actuator", "outer_pi_sp", "mixed"}

    # Tier 3: 13-port 6-zone ring header in both complementary mixed wirings (per-unit physical-name binding!)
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
    spec1 = b_hdr_base.public_spec(episode=1, units="physical")
    assert spec0.mv_names != spec1.mv_names, "Test requires heterogeneous per-episode slot layout"
    assert spec0.row_names != spec1.row_names

    b_hdr_a = _compile_header6_named_wiring(b_hdr_base, pi_on_outflow=True)
    b_hdr_b = _compile_header6_named_wiring(b_hdr_base, pi_on_outflow=False)
    _assert_header6_13of13_physical_alignment(b_hdr_a, pi_on_outflow=True)
    _assert_header6_13of13_physical_alignment(b_hdr_b, pi_on_outflow=False)

    p_hdr_a, _ = _run_train_replay_bench_pipeline(b_hdr_a, cfg, policy, opt, ledger, horizon=8)
    p_hdr_b, _ = _run_train_replay_bench_pipeline(b_hdr_b, cfg, policy, opt, ledger, horizon=8)
    assert p_hdr_a.nmv == 13 and p_hdr_b.nmv == 13
    assert all(ep == "mixed" for ep in p_hdr_a.execution_endpoints)
    assert all(ep == "mixed" for ep in p_hdr_b.execution_endpoints)

    # Verify 3-axis coverage ledger populated across all endpoints via real optimizer updates
    snap = ledger.to_dict()
    for ep in ("direct_actuator", "outer_pi_sp", "mixed"):
        assert snap["by_execution_endpoint"][ep]["instances"] > 0
        assert snap["writable_time"][ep]["writable_ticks"] > 0
        assert snap["effective_updates"][ep]["rl_gradient_updates"] > 0

    # Bench stability gate integration on 13-port header + #558 step-counter check (ZERO unwired steps!)
    menus = build_header6_action_menus()
    assert tuple(len(menus[k]) for k in ("sparse_single", "coordinated_group", "refined_magnitude")) == (53, 341, 775)
    orig_step = wa.step
    step_counts: Counter[bool] = Counter()

    def _counting_step(b, *args, **kwargs):
        step_counts[b.wiring_spec is not None] += 1
        return orig_step(b, *args, **kwargs)

    monkeypatch.setattr(wa, "step", _counting_step)
    report = run_header6_wiring_sensitivity(
        seeds=(6291,),
        n_episodes=2,
        menus=("sparse_single", "coordinated_group"),
        correction_horizons=(1,),
        chunk_size=36,
    )
    assert step_counts[False] == 0, f"Expected ZERO unwired step() calls, got {step_counts}"
    assert step_counts[True] > 0, f"Expected wired step() calls > 0, got {step_counts}"
    assert report["wired_execution"] is True
    assert all(c["first_tick_parity_ok"] for c in report["cells"])
    assert report["stability"]["status"] in ("stable", "diagnostic_only")
    assert "allow_training_mix_change" in report["stability"]


def _bench_arena_equiv_cost(
    batch,
    st_prev,
    st_next,
    step_out,
    *,
    k: int,
    dead_prev: torch.Tensor,
) -> torch.Tensor:
    """Compute the exact Arena Field-scaled scalar step cost from raw Bench `(st_prev, st_next, step_out)`."""
    f32 = torch.float32
    bc = batch.c
    seg = batch.seg_at(k)
    task_cur = batch.task(seg, k)
    trk_mask = bc["trk"].to(f32)
    zon_mask = bc["zon"].to(f32)
    ctrl_mask = (trk_mask + zon_mask).clamp(0.0, 1.0)
    n_ctrl = ctrl_mask.sum(dim=1).clamp_min(1.0)
    cvw = task_cur["cvw"].to(f32)
    mvm = bc["mvm"].to(f32)
    n_mv = mvm.sum(dim=1).clamp_min(1.0)
    slew_nom = bc["slew"].to(f32).clamp_min(1e-6)

    e_trk = (step_out.erc.to(f32) * _BAND_TO_FIELD) * trk_mask
    e_zon = (step_out.viol.to(f32) * _BAND_TO_FIELD) * ctrl_mask
    trk_term = (_huber_sq(e_trk, _HUBER_DELTA) * cvw).sum(dim=1) / n_ctrl
    zon_term = (10.0 * _huber_sq(e_zon, _HUBER_DELTA)).sum(dim=1) / n_ctrl
    du_cmd = (st_next.u - st_prev.u).abs().to(f32) * mvm
    dxv_act = (st_next.xv - st_prev.xv).abs().to(f32) * mvm
    travel_pen = 0.0012 * (dxv_act / slew_nom).square().sum(dim=1) / n_mv
    cmd_pen = 0.0005 * (du_cmd / slew_nom).sum(dim=1) / n_mv
    loss = trk_term + zon_term + travel_pen + cmd_pen

    raw_bad = (step_out.trip | step_out.fail).to(torch.bool)
    num_fail_now = step_out.fail.to(torch.bool) | (~torch.isfinite(loss))
    bad = raw_bad | num_fail_now
    newtrip = bad & (~dead_prev)
    dead_next = dead_prev | bad
    active = (~dead_prev).to(f32)
    post_ev = 0.5 * newtrip.to(f32) + 3.0 * dead_next.to(f32)
    return torch.nan_to_num(loss * active + post_ev, nan=3.0, posinf=3.0, neginf=0.0)


def test_single_evidence_frozen_wired_pack_train_replay_bench_parity(tmp_path: Path) -> None:
    """Issue #558 (20:24:31Z) Single-Evidence E2E Parity Proof across ALL 3 paths:
      Path 1 (Training)          : `HflashPretrainArena.from_batch(thawed)` stepping directly
      Path 2 (Replay)            : `freeze_arena_problem` -> `record_adopted_replay`
      Path 3 (Thawed-Pack Bench) : `thaw_pack` -> `reset` -> `step(..., request_id=...)`

    Verified tick-by-tick on BOTH:
      (a) dual-loop mixed wiring (`direct_actuator` + `outer_pi_sp`), AND
      (b) 13-port 6-zone ring header (heterogeneous per-episode layout, per-unit physical-name
          binding, mixed authorized/unauthorized `direct_actuator` + `outer_pi_sp` channels).
    """
    cfg = M4Config(size="tiny", window=16, archive=0)
    horizon = 8

    # Case (a): Dual-loop mixed wiring (ch0 = direct_actuator, ch1 = outer_pi_sp)
    b_dual_raw = build_prior(2, seed=7201, dims=(2, 2), quiet=True, permute_slots=False)
    b_dual_wired = compile_wiring_recipe(
        b_dual_raw,
        _make_channel_specs(
            b_dual_raw,
            ["direct_actuator", "outer_pi_sp"],
            kp=[0.0, 0.5],
            ti=[1e9, 20.0],
            initial_remote_auth=[True, True],
        ),
    )

    # Case (b): 13-port 6-zone ring header (heterogeneous ep0 != ep1, mixed auth + mixed direct/outer_pi_sp)
    header_plant = build_compositional_plant("header", 6, "ring")
    b_hdr_raw = build_mech(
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
    assert b_hdr_raw.public_spec(episode=0, units="physical").mv_names != b_hdr_raw.public_spec(episode=1, units="physical").mv_names
    hdr_auth_map = {"u_in_6": False, "u_out_6": False}
    b_hdr_wired = _compile_header6_named_wiring(
        b_hdr_raw,
        pi_on_outflow=True,
        remote_auth_by_mv=hdr_auth_map,
    )
    _assert_header6_13of13_physical_alignment(b_hdr_wired, pi_on_outflow=True, remote_auth_by_mv=hdr_auth_map)

    cases = [
        ("dual_loop_mixed", b_dual_wired, 7201, False),
        ("header13_ring_mixed", b_hdr_wired, 7301, True),
    ]

    for case_name, wired_batch, seed_val, is_header13 in cases:
        # 1. Freeze -> Thaw verified pack and confirm CompiledWiring round-trips intact
        pack_path = tmp_path / f"{case_name}_wired.npz"
        entry = freeze_pack(wired_batch, pack_path, suite_name=f"single-evidence-{case_name}")
        thawed_list, _ = thaw_pack(pack_path, expected_sha256=entry["sha256"])
        bt = thawed_list[0]
        assert bt.wiring_spec is not None, f"{case_name}: thawed pack dropped wiring_spec"
        assert torch.equal(bt.wiring_spec.role_id, wired_batch.wiring_spec.role_id)
        assert torch.equal(bt.wiring_spec.inner_pv_idx, wired_batch.wiring_spec.inner_pv_idx)
        assert torch.equal(bt.wiring_spec.initial_remote_auth, wired_batch.wiring_spec.initial_remote_auth)
        if is_header13:
            _assert_header6_13of13_physical_alignment(bt, pi_on_outflow=True, remote_auth_by_mv=hdr_auth_map)

        b_n, nmv, ncv = bt.n, bt.nmv, bt.ncv
        # 2. ONE deterministic external command trajectory with monotonic request_ids:
        #    k=0 non-zero initial move (+0.25), k=1..3 zero-delta hold ticks,
        #    k=4 mid-episode command update (-0.15), k=5..7 zero-delta hold ticks.
        actions_seq = torch.zeros((b_n, horizon, nmv), dtype=torch.float32)
        actions_seq[:, 0, :] = 0.25
        actions_seq[:, 4, :] = -0.15
        request_ids = [100 + k for k in range(horizon)]

        # ---- Path 1 (Training): HflashPretrainArena.from_batch stepping directly ----
        arena_train = HflashPretrainArena.from_batch(
            cfg,
            bt,
            steps=horizon,
            plan_steps=horizon,
            seed=seed_val,
            device="cpu",
            prior="full",
            history="cold_start",
            archive_k=0,
            guard_mode="adaptive",
            quiet=True,
        )
        p1_auth = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_writable = torch.empty((b_n, horizon), dtype=torch.bool)
        p1_adopted_mask = torch.empty((b_n, horizon, nmv), dtype=torch.bool)
        p1_eff_sp = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_eff_sp_delta = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_inner_pv = torch.empty((b_n, horizon, ncv), dtype=torch.float32)
        p1_drive_cmd = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_u = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_lower_delta = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_xv = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_actual_pos = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p1_dead = torch.empty((b_n, horizon), dtype=torch.bool)
        p1_scores = torch.empty((b_n, horizon, 7), dtype=torch.float32)

        for k in range(horizon):
            alive_pre = ~arena_train.dead
            p1_auth[:, k, :] = arena_train.mob
            p1_writable[:, k] = alive_pre & (arena_train.mob > 0.5).any(dim=1)
            cost_k, met_k = arena_train.step(actions_seq[:, k, :])
            p1_scores[:, k, 0] = cost_k
            p1_scores[:, k, 1:] = met_k
            p1_adopted_mask[:, k, :] = arena_train.last_upper_adopted_mask
            p1_eff_sp[:, k, :] = arena_train.last_effective_sp
            p1_eff_sp_delta[:, k, :] = arena_train.last_effective_sp_delta
            p1_inner_pv[:, k, :] = arena_train.last_inner_pv
            p1_drive_cmd[:, k, :] = arena_train._state.wiring_state.drive_cmd.detach().cpu().to(torch.float32)
            p1_u[:, k, :] = arena_train.last_adopted_u
            p1_lower_delta[:, k, :] = arena_train.last_lower_drive_delta
            p1_xv[:, k, :] = arena_train.last_achieved_xv
            p1_actual_pos[:, k, :] = arena_train._state.wiring_state.actual_pos.detach().cpu().to(torch.float32)
            p1_dead[:, k] = arena_train.dead

        # ---- Path 2 (Replay): freeze_arena_problem -> record_adopted_replay ----
        arena_for_prob = HflashPretrainArena.from_batch(
            cfg,
            bt,
            steps=horizon,
            plan_steps=horizon,
            seed=seed_val,
            device="cpu",
            prior="full",
            history="cold_start",
            archive_k=0,
            guard_mode="adaptive",
            quiet=True,
        )
        problem = freeze_arena_problem(arena_for_prob, plan_steps=horizon)
        assert problem.verify_integrity()

        def _det_policy(_env, tick: int) -> torch.Tensor:
            return actions_seq[:, tick, :]

        rep = record_adopted_replay(problem, _det_policy, horizon=horizon, policy_name=f"det_{case_name}")
        assert problem.verify_integrity()

        # ---- Path 3 (Thawed-Pack Bench): thaw_pack -> reset -> step(..., request_id=...) ----
        st_b = reset(bt, calm=True)
        mvm_b = bt.c["mvm"] > 0.5
        slew_nom = bt.c["slew"].to(torch.float32).clamp_min(1e-6)
        p3_auth = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p3_writable = torch.empty((b_n, horizon), dtype=torch.bool)
        p3_adopted_mask = torch.empty((b_n, horizon, nmv), dtype=torch.bool)
        p3_eff_sp = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p3_inner_pv = torch.empty((b_n, horizon, ncv), dtype=torch.float32)
        p3_drive_cmd = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p3_u = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p3_lower_delta = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p3_xv = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p3_actual_pos = torch.empty((b_n, horizon, nmv), dtype=torch.float32)
        p3_dead = torch.empty((b_n, horizon), dtype=torch.bool)
        p3_equiv_cost = torch.empty((b_n, horizon), dtype=torch.float32)
        p3_raw_loss = torch.empty((b_n, horizon), dtype=torch.float32)

        dead_b = st_b.tripped | st_b.fail
        for k in range(horizon):
            t_k = bt.task(bt.seg_at(k), k)
            movable = mvm_b & ((t_k["uhi"] - t_k["ulo"]) > 1e-12)
            ws_pre = st_b.wiring_state
            assert ws_pre is not None
            auth_k = (movable & ws_pre.remote_auth & (~ws_pre.local_manual)).to(torch.float32)
            p3_auth[:, k, :] = auth_k
            p3_writable[:, k] = (~dead_b) & (auth_k > 0.5).any(dim=1)

            st_prev = st_b
            req_k = actions_seq[:, k, :] * (~dead_b).to(torch.float32)[:, None] * auth_k
            st_b, out_b = step(
                bt,
                st_b,
                req_k,
                k,
                guard_mode="adaptive",
                calm=True,
                unpermute=True,
                request_id=request_ids[k],
            )
            ws_post = st_b.wiring_state
            assert ws_post is not None

            # Verify monotonic request_id stamping on accepted vs unauthorized channels!
            acc_k = ws_post.adopted_mask & mvm_b & (~dead_b)[:, None]
            if bool(acc_k.any().item()):
                assert torch.all(ws_post.adopted_request_id[acc_k] == request_ids[k])
            unauth_k = mvm_b & (~ws_pre.remote_auth)
            if bool(unauth_k.any().item()):
                assert not bool(ws_post.adopted_mask[unauth_k].any().item())
                assert torch.all(ws_post.adopted_request_id[unauth_k] == -1)

            p3_adopted_mask[:, k, :] = acc_k
            p3_eff_sp[:, k, :] = ws_post.effective_sp.to(torch.float32) * mvm_b.to(torch.float32)
            p3_inner_pv[:, k, :] = st_b.yt.to(torch.float32)
            p3_drive_cmd[:, k, :] = ws_post.drive_cmd.to(torch.float32)
            p3_u[:, k, :] = st_b.u.to(torch.float32)
            p3_lower_delta[:, k, :] = (
                ((st_b.u - st_prev.u).to(torch.float32) / slew_nom)
                * mvm_b.to(torch.float32)
                * (~dead_b).to(torch.float32)[:, None]
            )
            p3_xv[:, k, :] = st_b.xv.to(torch.float32)
            p3_actual_pos[:, k, :] = ws_post.actual_pos.to(torch.float32)
            p3_equiv_cost[:, k] = _bench_arena_equiv_cost(
                bt, st_prev, st_b, out_b, k=k, dead_prev=dead_b
            )
            p3_raw_loss[:, k] = out_b.loss.to(torch.float32)
            dead_b = dead_b | st_b.tripped | st_b.fail
            p3_dead[:, k] = dead_b

        # ---- 4. Assert tick-by-tick parity across ALL THREE paths ----
        # (i) Decision eligibility & remote write authority
        assert torch.equal(p1_auth, rep.write_authority), f"{case_name}: Train vs Replay write_auth mismatch"
        assert torch.equal(p1_auth, p3_auth), f"{case_name}: Train vs Bench write_auth mismatch"
        assert torch.equal(p1_writable, rep.events["writable"]), f"{case_name}: Train vs Replay writable mismatch"
        assert torch.equal(p1_writable, p3_writable), f"{case_name}: Train vs Bench writable mismatch"

        # (ii) Upper-layer adopted mask & effective_sp (separated from lower-layer drive!)
        assert torch.equal(p1_adopted_mask, rep.upper_adopted_mask), f"{case_name}: Train vs Replay adopted_mask mismatch"
        assert torch.equal(p1_adopted_mask, p3_adopted_mask), f"{case_name}: Train vs Bench adopted_mask mismatch"
        assert torch.equal(p1_eff_sp, rep.effective_sp), f"{case_name}: Train vs Replay effective_sp mismatch"
        assert torch.equal(p1_eff_sp, p3_eff_sp), f"{case_name}: Train vs Bench effective_sp mismatch"

        # Verify upper-layer SP vs lower-layer PI drive separation on authorized outer_pi_sp channels:
        # SP changes at k=0 and k=4, stays strictly constant on zero-delta hold ticks k=1..3 & k=5..7,
        # while the inner PI continues adjusting lower-layer physical drive on hold ticks!
        auth_outer = (bt.wiring_spec.role_id == ROLE_OUTER_PI_SP) & bt.wiring_spec.initial_remote_auth & mvm_b
        assert bool(auth_outer.any().item())
        hold_ticks = [1, 2, 3, 5, 6, 7]
        assert float(p1_eff_sp_delta[:, hold_ticks, :][auth_outer[:, None, :].expand(-1, len(hold_ticks), -1)].abs().max().item()) == 0.0
        assert float(p1_eff_sp_delta[:, [0, 4], :][auth_outer[:, None, :].expand(-1, 2, -1)].abs().min().item()) > 1e-4
        assert float(p1_lower_delta[:, [1, 2, 3], :][auth_outer[:, None, :].expand(-1, 3, -1)].abs().max().item()) > 1e-4

        # (iii) Inner-loop PV (`yt` / `inner_pv`)
        assert torch.equal(p1_inner_pv, rep.inner_pv), f"{case_name}: Train vs Replay inner_pv mismatch"
        assert torch.equal(p1_inner_pv, p3_inner_pv), f"{case_name}: Train vs Bench inner_pv mismatch"

        # (iv) Lower-layer drive output (`drive_cmd` / `u` / `lower_drive_delta`)
        assert torch.equal(p1_u, rep.adopted_u), f"{case_name}: Train vs Replay adopted_u mismatch"
        assert torch.equal(p1_u, p3_u), f"{case_name}: Train vs Bench adopted_u mismatch"
        assert torch.equal(p1_drive_cmd, p3_drive_cmd), f"{case_name}: Train vs Bench drive_cmd mismatch"
        assert torch.equal(p1_lower_delta, rep.lower_drive_delta), f"{case_name}: Train vs Replay lower_drive_delta mismatch"
        assert torch.equal(p1_lower_delta, p3_lower_delta), f"{case_name}: Train vs Bench lower_drive_delta mismatch"

        # (v) Actual actuator position (`xv` / `actual_pos`)
        assert torch.equal(p1_xv, rep.achieved_xv), f"{case_name}: Train vs Replay achieved_xv mismatch"
        assert torch.equal(p1_xv, p3_xv), f"{case_name}: Train vs Bench achieved_xv mismatch"
        assert torch.equal(p1_actual_pos, p3_actual_pos), f"{case_name}: Train vs Bench actual_pos mismatch"
        assert torch.equal(p3_xv, p3_actual_pos), f"{case_name}: Bench xv vs wiring_state.actual_pos mismatch"

        # (vi) Termination (`dead` / `tripped | fail`)
        assert torch.equal(p1_dead, rep.events["dead"]), f"{case_name}: Train vs Replay dead mismatch"
        assert torch.equal(p1_dead, p3_dead), f"{case_name}: Train vs Bench dead mismatch"

        # (vii) Loss / score consistency across Training, Replay, and Bench
        assert torch.equal(p1_scores, rep.scores), f"{case_name}: Train vs Replay scores mismatch"
        assert torch.allclose(p1_scores[:, :, 0], p3_equiv_cost, rtol=0.0, atol=1e-6), (
            f"{case_name}: Train vs Bench cost mismatch"
        )
        assert torch.allclose(rep.loss_breakdown["total_cost"], p3_equiv_cost, rtol=0.0, atol=1e-6), (
            f"{case_name}: Replay vs Bench cost mismatch"
        )
        assert torch.isfinite(p3_raw_loss).all(), f"{case_name}: non-finite Bench StepOut.loss"


def test_real_direct_policy_sampling_and_optimizer_driven_coverage_ledger() -> None:
    """Real tiny `DirectPolicy` + `AdamW` driving `aio.m4.rl.roll(..., sigma=0.2)` and
    `aio.m4.rl.update(...)` on `initial_remote_auth=True` vs `initial_remote_auth=False`,
    populating `WiringCoverageLedger` strictly from optimizer-driven participation (ZERO
    hand-filled `[True] * N` masks)."""
    cfg = M4Config(size="tiny", window=16, archive=0)
    horizon = 16
    base = build_prior(2, seed=7401, dims=(2, 2), quiet=True, permute_slots=False)

    b_auth_true = compile_wiring_recipe(
        base,
        _make_channel_specs(
            base,
            ["direct_actuator", "outer_pi_sp"],
            kp=[0.0, 0.45],
            ti=[1e9, 25.0],
            initial_remote_auth=True,
        ),
    )
    b_auth_false = compile_wiring_recipe(
        base,
        _make_channel_specs(
            base,
            ["direct_actuator", "outer_pi_sp"],
            kp=[0.0, 0.45],
            ti=[1e9, 25.0],
            initial_remote_auth=False,
        ),
    )

    prob_true = freeze_arena_problem(
        HflashPretrainArena.from_batch(
            cfg, b_auth_true, steps=horizon, plan_steps=horizon, seed=7401, device="cpu", history="cold_start", quiet=True
        ),
        plan_steps=horizon,
    )
    prob_false = freeze_arena_problem(
        HflashPretrainArena.from_batch(
            cfg, b_auth_false, steps=horizon, plan_steps=horizon, seed=7401, device="cpu", history="cold_start", quiet=True
        ),
        plan_steps=horizon,
    )
    assert prob_true.execution_endpoints == ("mixed", "mixed")
    assert prob_false.execution_endpoints == ("mixed", "mixed")

    torch.manual_seed(55802)
    policy = DirectPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=0.0)

    # 1. initial_remote_auth=True -> real sampling + real policy-gradient step changes weights!
    ep_true = rl_roll(
        policy,
        slice_problem_arena(prob_true, horizon=horizon),
        steps=horizon,
        groups=2,
        seed=55811,
        sigma=0.2,
        amp=False,
    )
    assert int(ep_true["ok"].sum().item()) == 2 * 2 * horizon * 2
    params_before = [p.detach().clone() for p in policy.parameters()]
    param_norm_before = torch.cat([p.reshape(-1) for p in params_before]).norm().item()

    stats_true = rl_update(policy, ep_true, opt, amp=False)
    adv_t = float(stats_true[3].item())
    grad_t = float(stats_true[4].item())
    param_delta_t = max(
        float((a - b.detach()).abs().max().item()) for a, b in zip(params_before, policy.parameters())
    )
    param_norm_after = torch.cat([p.detach().reshape(-1) for p in policy.parameters()]).norm().item()
    grad_applied_t = bool(grad_t > 0.0 and param_delta_t > 0.0)
    assert grad_applied_t is True
    assert param_norm_after != param_norm_before
    assert adv_t > 0.0 and grad_t > 0.0

    mask_true = derive_rl_participation_mask(
        ep_true,
        optimizer_step_applied=grad_applied_t,
        adv_rms=adv_t,
        grad_norm=grad_t,
    )
    assert mask_true.tolist() == [True, True]

    ledger_true = WiringCoverageLedger()
    rec_mask_t = record_rl_training_step(
        ledger_true,
        prob_true,
        ep_true,
        optimizer_step_applied=grad_applied_t,
        adv_rms=adv_t,
        grad_norm=grad_t,
    )
    assert rec_mask_t.tolist() == [True, True]
    snap_t = ledger_true.to_dict()
    assert snap_t["by_execution_endpoint"]["mixed"]["instances"] == 2
    assert snap_t["writable_time"]["mixed"]["writable_ticks"] == 2 * 2 * horizon
    assert snap_t["effective_updates"]["mixed"]["rl_gradient_updates"] == 2
    assert snap_t["effective_updates"]["mixed"]["rl_gradient_update_steps"] == 1

    # 2. initial_remote_auth=False -> ep["ok"].sum() == 0, zero grad, zero param drift, zero writable ticks, zero RL updates!
    torch.manual_seed(55802)
    policy_false = DirectPolicy(cfg)
    opt_false = torch.optim.AdamW(policy_false.parameters(), lr=1e-3, weight_decay=0.0)
    ep_false = rl_roll(
        policy_false,
        slice_problem_arena(prob_false, horizon=horizon),
        steps=horizon,
        groups=2,
        seed=55811,
        sigma=0.2,
        amp=False,
    )
    assert int(ep_false["ok"].sum().item()) == 0
    params_before_f = [p.detach().clone() for p in policy_false.parameters()]
    stats_false = rl_update(policy_false, ep_false, opt_false, amp=False)
    adv_f = float(stats_false[3].item())
    grad_f = float(stats_false[4].item())
    assert grad_f == 0.0
    param_delta_f = max(
        float((a - b.detach()).abs().max().item()) for a, b in zip(params_before_f, policy_false.parameters())
    )
    assert param_delta_f == 0.0

    mask_false = derive_rl_participation_mask(
        ep_false,
        optimizer_step_applied=True,
        adv_rms=adv_f,
        grad_norm=grad_f,
    )
    assert mask_false.tolist() == [False, False]

    ledger_false = WiringCoverageLedger()
    rec_mask_f = record_rl_training_step(
        ledger_false,
        prob_false,
        ep_false,
        optimizer_step_applied=True,
        adv_rms=adv_f,
        grad_norm=grad_f,
    )
    assert rec_mask_f.tolist() == [False, False]
    snap_f = ledger_false.to_dict()
    assert snap_f["by_execution_endpoint"]["mixed"]["instances"] == 2
    assert snap_f["writable_time"]["mixed"]["writable_ticks"] == 0
    assert snap_f["effective_updates"]["mixed"]["rl_gradient_updates"] == 0
    assert snap_f["effective_updates"]["mixed"]["rl_gradient_update_steps"] == 0


def test_zero_new_plant_name_branching_in_aio_problem_slice():
    """Guardrail from #558: AIO problem-slicing / wiring dispatch must not branch on plant names."""
    src = Path(__file__).resolve().parents[1] / "aio" / "m4" / "problem_slice.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    forbidden_literals = {
        "header",
        "exothermic_cstr_direct",
        "excstr",
        "qtank",
        "district_cooling",
        "mixing_tank_cascade",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in forbidden_literals, f"Forbidden plant-name literal {node.value!r} in problem_slice.py"
