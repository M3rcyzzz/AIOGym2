"""Issue #558 Slice 2+3 End-to-End Work-Order, Factual Ledger & Admission Acceptance Suite.

Covers all 8 Slice 2+3 acceptance invariants:
  1. Import-time plant-name barrier removed + capability-driven port modes (legacy >= 34 intact).
  2. Reviewer `v46_hflash100` reproducer: 60/60 compositional + 34/34 mech + linear wired through
     BOTH `build_env` AND `_prefetch_build_env` BytesIO roundtrip, zero double-wrapped native SP,
     zero invalid `outer_pi_sp`, quiet zero-drift `< 1e-4`, and `v45_*` untouched.
  3. `test_zero_per_tick_cpu_sync_in_wired_step_observe_arena_and_rl_roll`: monkeypatches
     `torch.Tensor.item`, `.cpu`, `.tolist` inside wired tick loops -> asserts `0` calls per tick.
  4. `_build_prehistory()` calm-fallback merge via `WiringSimState.where` preserves `in_flight`,
     `history`, `request_ledger`, `point_table`, and cumulative counters on recovered units.
  5. Split-batch / reorder / resume conservation (`1x64`, `2x32`, `4x16`, reversed, split-resume):
     bit-identical 6-axis `WiringCoverageLedger` totals + exact RL trajectory/grad parity with
     locked `randn_stateless` noise & `unit_task_weights` + legacy unweighted `_score_coeff` parity.
  6. Real `train()` on `v46_hflash100` (`--stop-after 3` + `--resume`) vs uninterrupted 6-step run:
     `coverage_ledger.json` carries `coverage_authority == "wiring_coverage"`, 6 axes,
     `effective_control_steps`, `gpu_wall_s`, preserved legacy `dynamic_event_coverage`, and exact
     resume equivalence.
  7. Independent mother plant `vapor_recomp_flash` via `family="hflash_plant"` & `from_work_order`
     -> `FrozenProblem` -> `record_adopted_replay` -> `ControlV1Session` proposed-absolute parity
     `< 1e-5` (zero fake `sent`/`ack`, `single_in_flight` + auth-loss/recovery, exact travel) +
     AST scan of ALL `aio/**/*.py` asserting `0` references to `"vapor_recomp_flash"` or
     `"split_range_absorber"`.
  8. New-process admission protocol E2E (`build_admission_dev_pack`, `build_admission_heldout_blind_pack`,
     `evaluate_admission_pack`, `run_long_window_and_fine_integrator_audit`,
     `summarize_equal_budget_comparison`) with `AIOM4PublicController`.
"""
from __future__ import annotations

import ast
import copy
import io
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m4.arena import HFLASH_PRETRAIN_PLANTS, build_env, sample_ticket
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.hflash_arena import MECH_PORT_EXECUTION_MODES, HflashPretrainArena
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.obs_contract import build_obs_contract
from aio.m4.problem_slice import (
    WiringCoverageLedger,
    freeze_arena_problem,
    record_adopted_replay,
    slice_problem_arena,
)
from aio.m4.rl import _score_coeff, advantages, roll as rl_roll, update as rl_update
from aio.m4.train import _prefetch_build_env, parse_args as parse_train_args, train as m4_train
from hflash.admission import (
    ADMISSION_DEV_SEED_DEFAULT,
    ADMISSION_HELDOUT_SEED_DEFAULT,
    FAULT_CROSS_MODES,
    READBACK_CROSS_MODES,
    WIRING_CROSS_MODES,
    build_admission_dev_pack,
    build_admission_heldout_blind_pack,
    evaluate_admission_pack,
    run_long_window_and_fine_integrator_audit,
    run_readback_fault_cross_matrix,
    summarize_equal_budget_comparison,
)
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.engine.solver import Plant
from hflash.plants.admission_plants import build_split_range_absorber, build_vapor_recomp_flash
from hflash.plants.mech_builder import build_mech
from hflash.plants.prior import FAMILIES as LINEAR_FAMILIES
from hflash.work_order import WorkOrderRecipe, compile_work_order
from scripts.verify_558_work_order_e2e import (
    _audit_wired_arena_channels,
    _run_3entry_closed_loop_parity,
    _scan_aio_ast_for_forbidden_plants,
)


def _tiny_cfg(*, archive: int = 0, deadband: float = 0.0) -> M4Config:
    return M4Config(
        size="tiny",
        window=16,
        patch=8,
        refresh=8,
        fast=5,
        deadband=deadband,
        archive=archive,
        rel_cv_encode=True,
    )


def _make_active_policy(cfg: M4Config, seed: int = 5581) -> DirectPolicy:
    torch.manual_seed(seed)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.22)
        net.out[-1].weight.normal_(0.0, 0.22)
    return net


# ---------------------------------------------------------------------------
# 1. Import-Time Plant-Name Barrier Removed + Capability-Driven Port Modes
# ---------------------------------------------------------------------------
def test_import_time_barrier_removed_and_capability_driven_port_modes() -> None:
    assert len(MECH_PORT_EXECUTION_MODES) >= 34
    cfg = _tiny_cfg()

    # Legacy unwired plant retains exact legacy MECH_PORT_EXECUTION_MODES mapping
    unwired_legacy = HflashPretrainArena(
        cfg,
        b=2,
        plant_name="mixing_tank_cascade",
        seed=42,
        device="cpu",
        steps=8,
        history="cold_start",
        archive_k=0,
    )
    assert unwired_legacy._shadow_port_execution_modes() == dict(
        MECH_PORT_EXECUTION_MODES["mixing_tank_cascade"]
    )

    # Dynamic brand-new unregistered Plant with 1 native SP + 1 direct drive works with ZERO plant-name branching
    P_dyn = Plant("dynamic_unregistered_custom_558", dt=10.0, time_unit=1.0, substeps=2, refresh=True)
    u_sp = P_dyn.mv("T_sp", 20.0, 80.0, 3.0, 50.0)
    u_dr = P_dyn.mv("u_valve", 0.1, 0.9, 0.08, 0.5)
    x_t = P_dyn.state("T_pv", 50.0, lo=10.0, hi=90.0, scale=10.0)
    x_l = P_dyn.state("L_pv", 50.0, lo=10.0, hi=90.0, scale=10.0)
    P_dyn.der(x_t, (u_sp - x_t) / 30.0)
    P_dyn.der(x_l, (50.0 * (u_dr - 0.5) - (x_l - 50.0)) / 40.0)
    P_dyn.out("T_pv", x_t, range=(20.0, 80.0), band=1.5, track=True, target=(35.0, 65.0), unit="C")
    P_dyn.out("L_pv", x_l, range=(20.0, 80.0), band=2.0, track=True, target=(35.0, 65.0), unit="%")
    P_dyn.ws[0].update(
        unit="C",
        writable=True,
        has_builtin_regulator=True,
        builtin_regulator_kind="first_order_follower_approx",
        device_capability="native_sp_follower",
        inner_loop_impl="plant_builtin_follower",
    )
    P_dyn.ws[1].update(
        unit="frac",
        writable=True,
        device_capability="direct_drive",
        inner_loop_impl="none",
    )

    assert P_dyn.name not in MECH_PORT_EXECUTION_MODES
    env_dyn = build_env(
        cfg,
        {
            "family": "hflash_plant",
            "plant": P_dyn,
            "seed": 5582,
            "history": "cold_start",
            "work_order_cfg": {
                "partition_family": "custom_dyn",
                "partition_topology": "2x2",
                "wiring_modes": ["mixed_direct_sp", "all_sp", "all_direct"],
                "period_ticks_choices": [1],
                "delay_ticks_choices": [0],
                "auth_event_prob": 0.0,
            },
        },
        batch=4,
        steps=8,
        device="cpu",
        archive_k=0,
    )
    assert env_dyn._batch.wiring_spec is not None
    pm_dyn = env_dyn._shadow_port_execution_modes()
    assert pm_dyn["T_sp"] == "first_order_follower_approx"
    assert pm_dyn["u_valve"] in ("direct_actuator", "explicit_inner_pi")

    # Both independent admission plants build via generic `family="hflash_plant"` with zero AIO branching
    for plant_fn in (build_vapor_recomp_flash, build_split_range_absorber):
        env_p = build_env(
            cfg,
            {
                "family": "hflash_plant",
                "plant_factory": plant_fn,
                "seed": 5583,
                "history": "cold_start",
                "work_order_cfg": {
                    "partition_family": "generic_test",
                    "partition_topology": "generic",
                    "wiring_modes": ["mixed_direct_sp"],
                    "period_ticks_choices": [1],
                    "delay_ticks_choices": [0],
                    "auth_event_prob": 0.0,
                },
            },
            batch=2,
            steps=8,
            device="cpu",
            archive_k=0,
        )
        assert env_p._batch.wiring_spec is not None
        layers = env_p._batch.wiring_spec.channel_fact_layers(0)
        caps0 = env_p._batch.wiring_spec.port_capabilities[0]
        # Native SP port on both admission plants is NEVER double-wrapped (slot-permutation invariant)
        native_hits = [
            ly for ly, cp in zip(layers, caps0)
            if cp.active and ly["device_capability"] == "native_sp_explicit_pi"
        ]
        assert len(native_hits) == 1
        assert native_hits[0]["upper_write_point"] == "built_in_sp"
        assert native_hits[0]["inner_loop_impl"] == "plant_builtin_explicit_pi"


# ---------------------------------------------------------------------------
# 2. Reviewer v46_hflash100 60/60 Comp + 34/34 Mech + Linear + Prefetch + Quiet
# ---------------------------------------------------------------------------
def test_v46_hflash100_reviewer_reproducer_60_comp_34_mech_linear_and_prefetch() -> None:
    cfg = _tiny_cfg()
    comp_tickets: dict[tuple[str, int, str], dict[str, Any]] = {}
    mech_tickets: dict[str, dict[str, Any]] = {}
    linear_by_cat: dict[str, dict[str, Any]] = {}
    quiet_tickets: list[dict[str, Any]] = []

    for i in range(1, 5001):
        desc, _ = sample_ticket(570, i, 5000, mix_profile="v46_hflash100")
        assert desc.get("work_order_cfg") is not None
        fam = desc["family"]
        if fam == "hflash_comp":
            key = (str(desc["comp_family"]), int(desc["z"]), str(desc["topology"]))
            comp_tickets.setdefault(key, desc)
        elif fam == "hflash_mech":
            mech_tickets.setdefault(str(desc["plant_name"]), desc)
        elif fam == "hflash_linear":
            linear_by_cat.setdefault(str(desc.get("category", "hflash_linear")), desc)
        if bool(desc.get("quiet", False)):
            woc = desc["work_order_cfg"]
            assert float(woc["auth_event_prob"]) == 0.0
            assert list(woc["delay_ticks_choices"]) == [0]
            assert list(woc["period_ticks_choices"]) == [1]
            if len(quiet_tickets) < 4:
                quiet_tickets.append(desc)

    assert len(comp_tickets) == 60
    assert len(mech_tickets) == len(HFLASH_PRETRAIN_PLANTS)
    assert len(linear_by_cat) >= 4

    fact_counts: dict[str, dict[str, int]] = {
        "device_capability": {},
        "upper_write_point": {},
        "inner_loop_impl": {},
    }
    for key in sorted(comp_tickets):
        env = build_env(cfg, comp_tickets[key], batch=2, steps=16, device="cpu", archive_k=0)
        dw, inv = _audit_wired_arena_channels(env, fact_counts)
        assert dw == 0 and inv == 0

    for pn in sorted(mech_tickets):
        env = build_env(cfg, mech_tickets[pn], batch=2, steps=16, device="cpu", archive_k=0)
        dw, inv = _audit_wired_arena_channels(env, fact_counts)
        assert dw == 0 and inv == 0

    for cat in sorted(linear_by_cat):
        env = build_env(cfg, linear_by_cat[cat], batch=2, steps=16, device="cpu", archive_k=0)
        dw, inv = _audit_wired_arena_channels(env, fact_counts)
        assert dw == 0 and inv == 0

    # _EnvPrefetcher / _prefetch_build_env BytesIO roundtrip preserves CompiledWiring + WiringSimState + WorkOrder
    for p_desc in (
        comp_tickets[sorted(comp_tickets)[0]],
        mech_tickets[sorted(mech_tickets)[0]],
        linear_by_cat[sorted(linear_by_cat)[0]],
    ):
        _, _, raw_bytes = _prefetch_build_env(cfg.to_dict(), p_desc, 2, 16, 0)
        env_pf = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
        env_pf.to("cpu")
        assert env_pf._batch.wiring_spec is not None
        assert env_pf._state.wiring_state is not None
        assert env_pf.work_order is not None and env_pf.work_order.verify_integrity()
        assert env_pf._cached_same_dim_pub is not None

    # Quiet tickets satisfy bumpless zero-drift (< 1e-4)
    for q_desc in quiet_tickets:
        env_q = build_env(cfg, q_desc, batch=2, steps=16, device="cpu", archive_k=0)
        yt0 = env_q._state.yt.clone()
        zero_a = torch.zeros((env_q.b, env_q.m), dtype=torch.float32)
        for _ in range(8):
            env_q.step(zero_a)
            rowm_b = env_q._batch.c["rowm"] > 0.5
            drift = float(((env_q._state.yt - yt0).abs() * rowm_b).max().item())
            assert drift < 1e-4, f"Quiet ticket zero-drift violated: {drift}"

    # v45_* profiles remain completely untouched (no work_order_cfg injected)
    for prof in ("v45_control", "v45_universal"):
        for i in range(1, 25):
            d_v45, _ = sample_ticket(570, i, 100, mix_profile=prof)
            assert "work_order_cfg" not in d_v45


# ---------------------------------------------------------------------------
# 2b. Reviewer Repro 2: All 14 Linear Families Balanced Independent Readback
# ---------------------------------------------------------------------------
def test_reviewer_repro2_14_linear_families_balanced_independent_readback() -> None:
    cfg = _tiny_cfg()
    d, _ = sample_ticket(570, 2, 5000, mix_profile="v46_hflash100")
    assert d["family"] == "hflash_linear"
    assert d.get("independent_readback") is True
    assert set(d["work_order_cfg"]["readback_modes"]) == {"normal", "none", "stale", "delayed"}

    counts_by_fam: dict[str, int] = {}
    has_cap_by_fam: dict[str, bool] = {}
    for fam in LINEAR_FAMILIES:
        e = build_env(cfg, dict(d, linear_family=fam, history="cold_start"), 16, 192, "cpu", archive_k=0)
        assert e._batch.wiring_spec is not None
        assert e._batch.wiring_spec.readback_spec is not None
        known_cnt = int((e.snap[:, e.c :, 5] > 0.5).sum().item())
        active_mvs = int((e._batch.c["mvm"] > 0.5).sum().item())
        active_frac = float(known_cnt) / float(max(active_mvs, 1))
        assert known_cnt > 0, f"Zero mv_actual_known on family {fam!r}"
        assert 0.20 <= active_frac <= 0.90, f"Unbalanced mv_actual_known on {fam!r}: {active_frac}"
        counts_by_fam[fam] = known_cnt
        has_cap_by_fam[fam] = e._batch.cap is not None

    assert len(counts_by_fam) == 14
    non_cap = [counts_by_fam[f] for f, hc in has_cap_by_fam.items() if not hc]
    with_cap = [counts_by_fam[f] for f, hc in has_cap_by_fam.items() if hc]
    assert len(non_cap) >= 13 and len(with_cap) >= 1
    assert min(non_cap) > 0 and max(non_cap) == max(with_cap)


# ---------------------------------------------------------------------------
# 3. Zero Per-Tick CPU Sync in Wired step, observe, Arena.step, and rl.roll
# ---------------------------------------------------------------------------
def test_zero_per_tick_cpu_sync_in_wired_step_observe_arena_and_rl_roll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg()
    net = _make_active_policy(cfg, seed=55830)

    raw = build_mech(
        4,
        plants=[build_vapor_recomp_flash()],
        seed=55830,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
    )
    wo = compile_work_order(
        raw,
        WorkOrderRecipe(
            partition_family="vapor_recomp_flash",
            partition_topology="flash_mvr",
            wiring_modes=("mixed_direct_sp", "all_sp", "all_direct"),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1, 2),
            in_flight_policies=("ordered_pipelined", "single_in_flight"),
            auth_event_prob=0.5,
            plan_steps=16,
        ),
        seed=55830,
    )

    # Part A: Raw wired hflash_observe + hflash_step tick loop (0 syncs)
    st = wo.initial_state.clone()
    act = torch.full((wo.n_units, wo.batch.nmv), 0.15, dtype=wo.batch.dtype)
    # Warm solver lazy cache (if any) on tick 0 outside assertion, then assert 0 syncs across all subsequent ticks
    _ = hflash_observe(wo.batch, st, 0, units="normalized", unpaired=False)
    st, _ = hflash_step(wo.batch, st, act, 0, guard_mode="adaptive", calm=False, unpermute=True)

    counts: dict[str, int] = {"item": 0, "cpu": 0, "tolist": 0}
    orig_item, orig_cpu, orig_tolist = torch.Tensor.item, torch.Tensor.cpu, torch.Tensor.tolist

    def _wrap(name: str, orig: Any):
        def _fn(self: torch.Tensor, *a: Any, **kw: Any):
            counts[name] += 1
            return orig(self, *a, **kw)

        return _fn

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _wrap("item", orig_item))
        mp.setattr(torch.Tensor, "cpu", _wrap("cpu", orig_cpu))
        mp.setattr(torch.Tensor, "tolist", _wrap("tolist", orig_tolist))
        for k in range(1, 16):
            _ = hflash_observe(wo.batch, st, k, units="normalized", unpaired=False)
            st, _ = hflash_step(wo.batch, st, act, k, guard_mode="adaptive", calm=False, unpermute=True)
    assert counts == {"item": 0, "cpu": 0, "tolist": 0}, f"Per-tick sync in hflash observe/step: {counts}"

    # Part B: Wired HflashPretrainArena.step + rl.roll tick loop (0 syncs!)
    arena = HflashPretrainArena.from_work_order(
        cfg, wo, steps=16, device="cpu", history="cold_start", archive_k=0
    )
    arena.fork(2)
    counts = {"item": 0, "cpu": 0, "tolist": 0}
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _wrap("item", orig_item))
        mp.setattr(torch.Tensor, "cpu", _wrap("cpu", orig_cpu))
        mp.setattr(torch.Tensor, "tolist", _wrap("tolist", orig_tolist))
        ep = rl_roll(net, arena, steps=16, groups=1, seed=55831, sigma=0.2, amp=False)
    assert counts == {"item": 0, "cpu": 0, "tolist": 0}, f"Per-tick sync in arena.step / rl.roll: {counts}"
    assert ep["scores"].shape[:2] == (8, 16)
    assert torch.isfinite(ep["scores"]).all()


# ---------------------------------------------------------------------------
# 4. _build_prehistory() Calm-Fallback Merge Preserves WiringSimState
# ---------------------------------------------------------------------------
def test_prehistory_calm_fallback_merges_wiring_sim_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg()
    raw = build_mech(
        4,
        plants=[build_vapor_recomp_flash()],
        seed=55840,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
    )
    wo = compile_work_order(
        raw,
        WorkOrderRecipe(
            partition_family="vapor_recomp_flash",
            partition_topology="flash_mvr",
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(2,),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.0,
            plan_steps=16,
            handover_tick=cfg.window,
        ),
        seed=55840,
    )

    orig_warmup = HflashPretrainArena._warmup_batch
    call_log: list[bool] = []
    saved_ws_first: dict[str, Any] = {}

    def _inject_subset_trip(self: HflashPretrainArena, batch: Any, gen: Any, *, calm_fallback: bool = False):
        res = orig_warmup(self, batch, gen, calm_fallback=calm_fallback)
        call_log.append(bool(calm_fallback))
        if not calm_fallback:
            st_pre = res[0]
            # Force units [1, 3] to require calm-fallback while units [0, 2] survive
            st_pre.tripped[1] = True
            st_pre.tripped[3] = True
            assert st_pre.wiring_state is not None
            saved_ws_first["u0_req_id"] = st_pre.wiring_state.next_request_id[0].clone()
            saved_ws_first["u2_req_id"] = st_pre.wiring_state.next_request_id[2].clone()
            saved_ws_first["u0_valid_ticks"] = st_pre.wiring_state.valid_window_ticks[0].clone()
        return res

    monkeypatch.setattr(HflashPretrainArena, "_warmup_batch", _inject_subset_trip)
    arena = HflashPretrainArena.from_work_order(
        cfg, wo, steps=16, device="cpu", history="mixed", archive_k=0
    )

    assert call_log == [False, True], f"Expected primary + calm_fallback warmup, got {call_log}"
    assert int(arena.pre_recovered_count) == 2
    assert not bool(arena.dead.any().item())
    ws_final = arena._state.wiring_state
    assert ws_final is not None
    # Surviving units [0, 2] preserved their original prehistory WiringSimState exactly
    assert torch.equal(ws_final.next_request_id[0], saved_ws_first["u0_req_id"])
    assert torch.equal(ws_final.next_request_id[2], saved_ws_first["u2_req_id"])
    assert torch.equal(ws_final.valid_window_ticks[0], saved_ws_first["u0_valid_ticks"])
    # Recovered units [1, 3] have valid finite point_table, history, in_flight, and counters
    assert ws_final.in_flight.valid.shape[0] == 4
    assert ws_final.history.length == cfg.window
    assert ws_final.history.values.shape[1] == 4
    assert ws_final.history.valid.shape[1] == 4
    assert len(ws_final.point_table.units) == 4
    assert ws_final.request_ledger.length == cfg.window
    assert ws_final.request_ledger.sent_request_id.shape[1] == 4
    assert ws_final.request_ledger.settled_status.shape[1] == 4
    assert torch.isfinite(ws_final.effective_sp).all()
    assert torch.isfinite(ws_final.cum_actuator_travel).all()
    # Stepping forward after merge works cleanly and produces finite factual summary
    for _ in range(4):
        arena.step(torch.full((4, arena.m), 0.1))
    fact = arena.extract_wiring_factual_summary()
    assert fact["wired"] is True
    assert len(fact["per_trajectory_channels"]) == 4


# ---------------------------------------------------------------------------
# 5. Split-Batch / Reorder / Resume Conservation & Exact RL Trajectory/Grad Parity
# ---------------------------------------------------------------------------
def test_split_batch_reorder_resume_conservation_and_rl_grad_parity() -> None:
    cfg = _tiny_cfg()
    net = _make_active_policy(cfg, seed=55850)

    raw64 = build_mech(
        64,
        plants=[build_vapor_recomp_flash()],
        seed=55850,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
    )
    tw = [0.5 + (i % 7) * 0.25 for i in range(64)]
    wo64 = compile_work_order(
        raw64,
        WorkOrderRecipe(
            partition_family="vapor_recomp_flash",
            partition_topology="flash_mvr",
            wiring_modes=("all_direct", "all_sp", "mixed_direct_sp"),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1, 2),
            in_flight_policies=("ordered_pipelined", "single_in_flight"),
            auth_event_prob=0.35,
            plan_steps=16,
        ),
        seed=55850,
        unit_task_weights=tw,
    )
    arena64 = HflashPretrainArena.from_work_order(
        cfg, wo64, steps=16, device="cpu", history="cold_start", archive_k=0
    )
    prob = freeze_arena_problem(arena64, plan_steps=16)
    assert prob.verify_integrity()
    assert prob.work_order_id == wo64.work_order_id

    ep_full = rl_roll(
        net,
        slice_problem_arena(prob, horizon=16),
        steps=16,
        groups=2,
        seed=55851,
        sigma=0.2,
        amp=False,
        ctx_chunk=16,
    )
    denom_total = float((ep_full["unit_task_weights"] * ep_full["started_live"].float()).sum().item())

    # Legacy unweighted _score_coeff bit-identity check when unit_task_weights is None
    ep_unw = dict(ep_full)
    ep_unw["unit_task_weights"] = None
    adv_unw = advantages(ep_unw)
    c_new = _score_coeff(ep_unw, adv_unw)
    sl_f = ep_unw["started_live"].to(dtype=adv_unw.dtype).sum().clamp_min(1.0)
    c_legacy = -(ep_unw["noise"] * ep_unw["ok"]) * adv_unw[..., None] / (
        float(ep_unw["sigma"]) * sl_f * int(ep_unw["scores"].shape[1])
    )
    assert torch.equal(c_new, c_legacy)

    def _run_chunks(chunks: list[list[int]], *, split_resume: bool = False):
        ledger = WiringCoverageLedger()
        net_c = copy.deepcopy(net)
        acc_grads = [torch.zeros_like(p) for p in net_c.parameters()]
        scores_u: dict[int, torch.Tensor] = {}
        mu_u: dict[int, torch.Tensor] = {}
        cmd_u: dict[int, torch.Tensor] = {}

        for ci, idxs in enumerate(chunks):
            sub = slice_problem_arena(prob, horizon=16, unit_indices=idxs)
            ep = rl_roll(net_c, sub, steps=16, groups=2, seed=55851, sigma=0.2, amp=False, ctx_chunk=16)
            opt0 = torch.optim.SGD(net_c.parameters(), lr=0.0)
            st = rl_update(
                net_c,
                ep,
                opt0,
                amp=False,
                micro=16,
                clip=1e9,
                weight_denom_override=denom_total,
            )
            for p, ag in zip(net_c.parameters(), acc_grads):
                if p.grad is not None:
                    ag.add_(p.grad.detach())
            ledger.record_training_step(
                sub,
                ep,
                optimizer_step_applied=True,
                adv_rms=float(st[3].item()),
                grad_norm=float(st[4].item()),
                rl_gradient_steps=(1 if ci == 0 else 0),
            )
            for loc_i, orig_u in enumerate(idxs):
                scores_u[orig_u] = ep["scores"][2 * loc_i : 2 * loc_i + 2].clone()
                mu_u[orig_u] = ep["mu"][2 * loc_i : 2 * loc_i + 2].clone()
                cmd_u[orig_u] = ep["cmd"][2 * loc_i : 2 * loc_i + 2].clone()
            if split_resume and ci == 0:
                buf = io.BytesIO()
                torch.save(ledger.state_dict(), buf)
                buf.seek(0)
                ledger = WiringCoverageLedger.from_state_dict(
                    torch.load(buf, map_location="cpu", weights_only=True)
                )
        return ledger.to_dict(), scores_u, mu_u, cmd_u, acc_grads

    d64, sc64, mu64, cm64, g64 = _run_chunks([list(range(64))])
    for name, chunks, do_res in (
        ("2x32", [list(range(0, 32)), list(range(32, 64))], False),
        ("4x16", [list(range(i, i + 16)) for i in range(0, 64, 16)], False),
        ("reversed_64", [list(range(63, -1, -1))], False),
        ("split_resume_32_32", [list(range(0, 32)), list(range(32, 64))], True),
    ):
        d_cur, sc_cur, mu_cur, cm_cur, g_cur = _run_chunks(chunks, split_resume=do_res)
        assert d_cur == d64, f"6-axis WiringCoverageLedger mismatch on {name}"
        for u in range(64):
            assert torch.equal(sc_cur[u], sc64[u]), f"scores mismatch on {name} unit {u}"
            assert torch.equal(mu_cur[u], mu64[u]), f"mu mismatch on {name} unit {u}"
            assert torch.equal(cm_cur[u], cm64[u]), f"cmd mismatch on {name} unit {u}"
        max_gd = max(float((a - b).abs().max().item()) for a, b in zip(g64, g_cur))
        assert max_gd < 1e-5, f"Gradient parity exceeded 1e-5 on {name}: {max_gd}"


# ---------------------------------------------------------------------------
# 6. Real train() v46_hflash100 --stop-after 3 + --resume Equivalence
# ---------------------------------------------------------------------------
def test_train_v46_stop_after_resume_coverage_ledger_and_resume_equivalence(tmp_path: Path) -> None:
    def _argv(out_dir: Path) -> list[str]:
        return [
            "--out",
            str(out_dir),
            "--mix-profile",
            "v46_hflash100",
            "--steps",
            "16",
            "--iters",
            "6",
            "--batch",
            "4",
            "--groups",
            "2",
            "--size",
            "tiny",
            "--window",
            "16",
            "--patch",
            "8",
            "--refresh",
            "8",
            "--fast",
            "5",
            "--archive",
            "0",
            "--eval-every",
            "0",
            "--shapes",
            "micro",
            "--device",
            "cpu",
            "--save",
            "3",
            "--log",
            "3",
            "--seed",
            "871",
        ]

    dir_split = tmp_path / "split_resume"
    dir_full = tmp_path / "uninterrupted"

    r1 = m4_train(parse_train_args(_argv(dir_split) + ["--stop-after", "3"]))
    assert int(r1["step"]) == 3
    assert int(r1["effective_control_steps"]) > 0
    assert float(r1["gpu_wall_s"]) > 0.0

    r2 = m4_train(parse_train_args(_argv(dir_split) + ["--resume", "--stop-after", "0"]))
    assert int(r2["step"]) == 6
    assert int(r2["effective_control_steps"]) > int(r1["effective_control_steps"])

    r_full = m4_train(parse_train_args(_argv(dir_full)))
    assert int(r_full["step"]) == 6

    cov_split = json.loads((dir_split / "coverage_ledger.json").read_text(encoding="utf-8"))
    cov_full = json.loads((dir_full / "coverage_ledger.json").read_text(encoding="utf-8"))

    assert cov_split["coverage_authority"] == "wiring_coverage"
    assert cov_split["effective_control_steps"] == cov_full["effective_control_steps"]
    assert cov_split["wiring_coverage"] == cov_full["wiring_coverage"]
    assert cov_split["dynamic_event_coverage"] == cov_full["dynamic_event_coverage"]
    assert "legacy_dynamic_event_coverage_note" in cov_split
    assert float(cov_split["gpu_wall_s"]) > 0.0
    assert int(cov_split["wiring_coverage"]["rl_and_termination"]["rl_updated_steps"]) > 0

    # Policy weights match between uninterrupted and stop-after+resumed runs
    a_split = torch.load(dir_split / "actor.pt", map_location="cpu", weights_only=True)["policy"]
    a_full = torch.load(dir_full / "actor.pt", map_location="cpu", weights_only=True)["policy"]
    for k in a_full:
        assert torch.allclose(a_split[k], a_full[k], atol=1e-6), f"Resume weight drift on {k}"


# ---------------------------------------------------------------------------
# 7. Independent Mother Plant (`vapor_recomp_flash`) Delivery Parity + AST Scan
# ---------------------------------------------------------------------------
def test_vapor_recomp_flash_zero_aio_branch_control_v1_delivery_and_ast_scan() -> None:
    ast_res = _scan_aio_ast_for_forbidden_plants()
    assert ast_res["forbidden_reference_count"] == 0
    assert ast_res["aio_files_scanned"] >= 10

    cfg = _tiny_cfg(deadband=0.0)
    net = _make_active_policy(cfg, seed=55870)

    raw = build_mech(
        2,
        plants=[build_vapor_recomp_flash()],
        seed=55870,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
        quiet=True,
    )
    dt_s = float(raw.c["dt"][0].item())
    auth_events = [
        [
            {"mv_idx": 0, "kind": "revoke", "start_s": 3.0 * dt_s, "dur_s": 3.0 * dt_s},
            {"mv_idx": 1, "kind": "local_manual", "start_s": 5.0 * dt_s, "dur_s": 2.0 * dt_s},
        ],
        [
            {"mv_idx": 1, "kind": "revoke", "start_s": 4.0 * dt_s, "dur_s": 3.0 * dt_s},
        ],
    ]
    wo = compile_work_order(
        raw,
        WorkOrderRecipe(
            partition_family="admission_vrf",
            partition_topology="flash_mvr",
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(2,),
            in_flight_policies=("single_in_flight",),
            zero_delta_policy="no_send",
            auth_event_prob=0.0,
            slow_sensor_prob=0.0,
            plan_steps=16,
        ),
        seed=55870,
        auth_events_per_unit=auth_events,
    )
    proof = _run_3entry_closed_loop_parity(wo, net, steps=16, name="pytest_vrf")
    assert proof["parity_lt_1e5"] is True
    assert proof["zero_fake_events"] is True
    assert proof["sent_while_blocked"] == 0
    assert proof["packets_sent"] > 0
    assert proof["settled_adopted"] > 0
    assert (proof["settled_rejected_epoch"] + proof["settled_rejected_auth"]) >= 1
    assert proof["actual_actuator_travel_diff"] < 1e-5
    assert proof["work_order_id"] == wo.work_order_id
    assert proof["physical_task_id"] == wo.physical_task_id
    assert proof["controller_view_id"] == wo.controller_view_id
    assert proof["unit_records_count"] == 2
    assert "fact_fields_registry" in proof["unit_records_keys"]


# ---------------------------------------------------------------------------
# 8. New-Process Admission Protocol E2E with AIOM4PublicController
# ---------------------------------------------------------------------------
def test_process_admission_protocol_dev_heldout_audit_and_equal_budget() -> None:
    cfg = _tiny_cfg(deadband=0.0)
    net = _make_active_policy(cfg, seed=55880)
    contract = build_obs_contract(cfg, use_archive_after_warmup=False)

    def _make_ctl() -> AIOM4PublicController:
        return AIOM4PublicController(
            net,
            device="cpu",
            obs_contract=contract,
            use_archive_after_warmup=False,
            require_wired_contract=True,
        )

    dev_pack = build_admission_dev_pack(
        n_units_per_scenario=2,
        horizon_steps=16,
        seed=ADMISSION_DEV_SEED_DEFAULT,
        substeps=4,
    )
    heldout_pack = build_admission_heldout_blind_pack(
        n_units_per_scenario=2,
        horizon_steps=16,
        seed=ADMISSION_HELDOUT_SEED_DEFAULT,
        substeps=4,
    )
    assert len(dev_pack) == 11
    assert len(heldout_pack) == 5
    assert all(sc.blind_unpaired for sc in heldout_pack)
    expected_classes = {
        "should_switch",
        "hold_ok",
        "reject_write_unconfirmed",
        "insufficient_public_info",
    }
    assert {sc.consequence_class for sc in dev_pack} == expected_classes
    assert {sc.consequence_class for sc in heldout_pack} == expected_classes

    ev_base_8 = evaluate_admission_pack(dev_pack, controller=None, horizon_steps=8, rl_ledger=0)
    ev_base_16 = evaluate_admission_pack(dev_pack, controller=None, horizon_steps=16, rl_ledger=0)
    ev_cand_8 = evaluate_admission_pack(dev_pack, controller=_make_ctl(), horizon_steps=8, rl_ledger=256)
    ev_cand_16 = evaluate_admission_pack(dev_pack, controller=_make_ctl(), horizon_steps=16, rl_ledger=512)
    ev_blind_8 = evaluate_admission_pack(heldout_pack, controller=_make_ctl(), horizon_steps=8, rl_ledger=256)
    ev_blind_16 = evaluate_admission_pack(heldout_pack, controller=_make_ctl(), horizon_steps=16, rl_ledger=512)

    # Verify all 4 explicit meters, writable insufficient_public_info pairs, and unobserved truncated recovery
    for ev_check in (ev_cand_16, ev_blind_16):
        assert int(ev_check["planned_steps"]) > 0
        assert int(ev_check["alive_writable_decision_steps"]) > 0
        assert "settled_received_steps" in ev_check
        assert int(ev_check["rl_updated_steps"]) == 512
        assert len(ev_check["pair_diagnostics"]) >= 1
        for pinfo in ev_check["pair_diagnostics"].values():
            assert pinfo["same_controller_view_id"] is True
            assert pinfo["distinct_physical_task_id"] is True
            assert float(pinfo["handover_obs_max_abs_diff"]) == 0.0
            assert int(pinfo["writable_decision_steps_A"]) > 0
            assert int(pinfo["writable_decision_steps_B"]) > 0
    assert any(sc["recovery_status"] == "unobserved" for sc in ev_cand_8["scenarios"])
    assert any(sc["recovery_status"] == "unobserved" for sc in ev_blind_8["scenarios"])

    assert ev_cand_16["planned_steps"] == ev_base_16["planned_steps"]
    assert ev_cand_16["effective_control_steps"] == ev_cand_16["alive_writable_decision_steps"]
    assert ev_cand_16["settled_received_steps"] > ev_base_16["settled_received_steps"]
    assert ev_blind_16["n_scenarios"] == 5
    assert ev_cand_16["summary"]["actual_actuator_travel"] > 0.0

    # Verify 60-cell Readback x Fault x Wiring Cross Matrix (Hold bumpless invariance + active AIOM4PublicController)
    cm_hold = run_readback_fault_cross_matrix(controller=None, n_units=1, horizon_steps=12)
    assert int(cm_hold["n_cells"]) == 60
    assert cm_hold["summary"]["all_wiring_modes_device_auth_consistent"] is True
    assert cm_hold["summary"]["bumpless_all_in_spec"] is True
    assert int(cm_hold["summary"]["bumpless_total_trips"]) == 0

    cm = run_readback_fault_cross_matrix(controller=_make_ctl(), n_units=1, horizon_steps=12)
    assert int(cm["n_cells"]) == 60
    assert cm["summary"]["all_wiring_modes_device_auth_consistent"] is True
    assert int(cm["summary"]["bumpless_total_trips"]) == 0
    assert set(cm["by_readback_mode"].keys()) == set(READBACK_CROSS_MODES)
    assert set(cm["by_wiring_mode"].keys()) == set(WIRING_CROSS_MODES)
    assert set(cm["by_fault_mode"].keys()) == set(FAULT_CROSS_MODES)

    vrf_sc = next(sc for sc in dev_pack if sc.tier == "tier3_vapor_recomp_flash" and sc.consequence_class == "should_switch")
    audit = run_long_window_and_fine_integrator_audit(
        vrf_sc,
        _make_ctl(),
        short_steps=10,
        long_steps=20,
        base_substeps=4,
        fine_substeps=16,
    )
    assert audit["window_slicing"]["zero_resampling_prefix_exact"] is True
    assert audit["trip_agreement"] is True

    cmp = summarize_equal_budget_comparison([ev_base_8, ev_base_16], [ev_cand_8, ev_cand_16])
    assert cmp["equal_effective_control_steps"]["overlap_valid"] is True
    assert "equal_gpu_wall_s" in cmp
