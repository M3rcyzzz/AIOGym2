"""Unit & integration tests for W29 Next-Gen Phase 1 Surgical Fixes.

Covers all 4 targeted structural improvements:
  1. Same-Plant Matched Wiring-Mode Swapping (`build_matched_wiring_swap_linear_batch`):
     bit-identical physical plants across `(direct, outer_pi_sp, mixed)` triplets under
     identical batch budget `B`, zero leakage, seamless Best-of-3 rollout compatibility.
  2. `l_sprof` symlog conditioning (`compute_aux_physics_loss(..., sprof_symlog=True)`):
     eliminates `box_v2` stroke-scale explosion (`O(40) -> O(2)`), odd symmetry, zero-sync parity.
  3. `latent_readout.delta_a_head.` in `_READOUT_MU_PFX` & `_MUON_EXCLUDE`:
     exact μP `readout_lr_mult`, `weight_decay=0.0`, and isolated `is_readout=True` grad clipping
     for BOTH `M7DeepPolicy` (245M deep + small) and `M6Policy(use_latent_coord_v2=True)`.
  4. `exothermic_cstr_direct` & open-loop unstable Phase 1 supervision:
     non-quiet + prehistory cap (`k0 in {0, 8, 12}`) keeps unstable plants alive at handoff
     for 100%-safe Oracle supervision, PLUS toggleable Best-of-3 all-trip survival-time tie-break
     with crash-tail masking and strict Art. 3 anti-leak quiet/blind Oracle blocking.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from aio.dense_apc import symlog
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.b3_fastpath import (
    SparseB3BranchCompactor,
    run_fast_best_of_3_rollout,
    scatter_b3_outcomes,
)
from aio.m6.curriculum_defs import (
    SearchTicket,
    build_batch_for_search_ticket,
    build_matched_wiring_swap_linear_batch,
)
from aio.m6.day1_curriculum import (
    DAY1_NON_QUIET_FAMILIES,
    DAY1_OPEN_LOOP_UNSTABLE_FAMILIES,
    sample_day1_wired_rich_ticket,
)
from aio.m6.dual_rollout import (
    compute_best_of_3_outcomes_and_weights,
    mask_survival_crash_tail,
)
from aio.m6.model import (
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    compute_aux_physics_loss,
)
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _MUON_EXCLUDE,
    _READOUT_MU_PFX,
    _clip_m6_grads,
    build_m6_optimizer,
    build_phase2_optimizer,
)
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.warm_history import WarmHistoryGenerator
from hflash.wiring import ROLE_BUILT_IN_SP, ROLE_DIRECT_ACTUATOR, ROLE_OUTER_PI_SP

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 1. Same-Plant Matched Wiring-Mode Swapping
# ==============================================================================
@pytest.mark.parametrize("batch_size", [9, 10])
def test_matched_wiring_swap_same_plant_triplets_and_budget(batch_size: int) -> None:
    tkt = SearchTicket(
        iter_idx=3_000_001,
        domain="hflash_linear",
        domain_draw_idx=1,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=False,
        use_work_order=True,
        batch_size=batch_size,
        env_seed=12_345_678,
        wo_seed=23_456_789,
        search_seed=34_567_890,
        outer_pi_certified_dir_prob=0.50,
        wiring_mode_weights=(0.20, 0.40, 0.40),
        outer_pi_cross_pv_cascade_prob=0.45,
        inner_pi_mistune_prob=0.15,
        matched_wiring_swap=True,
    )
    batch, state, wo_meta = build_batch_for_search_ticket(tkt, steps=32, device="cpu")
    assert batch.n == batch_size, "Must preserve exact batch size / travel budget"
    assert batch.wiring_spec is not None
    assert wo_meta["matched_wiring_swap"] is True
    n_groups = batch_size // 3
    n_roots = n_groups + (batch_size % 3)
    assert wo_meta["matched_wiring_groups"] == n_groups
    assert wo_meta["matched_wiring_matched_roots"] == n_groups
    assert wo_meta["matched_wiring_physical_roots"] == n_roots
    assert wo_meta["matched_wiring_trajectories"] == batch_size
    assert len(wo_meta["matched_wiring_root_ids"]) == batch_size
    assert batch.meta["matched_wiring_physical_roots"] == n_roots
    assert batch.meta["matched_wiring_trajectories"] == batch_size

    ws = batch.wiring_spec
    mvm = batch.c["mvm"] > 0.5
    saw_2way_or_3way_mixed = False
    for g in range(n_groups):
        u_d, u_o, u_m = 3 * g + 0, 3 * g + 1, 3 * g + 2
        # Bit-identical physical plant dynamics, perms, schedules, and initial states across all 3 clones
        for u_other in (u_o, u_m):
            assert torch.equal(batch.P[u_d], batch.P[u_other])
            assert torch.equal(batch.T[u_d], batch.T[u_other])
            assert torch.equal(batch.c["slew"][u_d], batch.c["slew"][u_other])
            assert torch.equal(batch.c["bias"][u_d], batch.c["bias"][u_other])
            assert torch.equal(batch.c["mvm"][u_d], batch.c["mvm"][u_other])
            assert torch.equal(batch.start["ue"][u_d], batch.start["ue"][u_other])
            assert torch.equal(batch.seg_k[u_d], batch.seg_k[u_other])
            assert torch.equal(batch.kinds[u_d], batch.kinds[u_other])
            if batch.row_perm is not None:
                assert torch.equal(batch.row_perm[u_d], batch.row_perm[u_other])
            if batch.mv_perm is not None:
                assert torch.equal(batch.mv_perm[u_d], batch.mv_perm[u_other])
            if ws.auth_schedule is not None:
                assert torch.equal(ws.auth_schedule.active[u_d], ws.auth_schedule.active[u_other])
                assert torch.equal(ws.auth_schedule.k0[u_d], ws.auth_schedule.k0[u_other])

        # Exact distinct wiring roles across the matched triplet
        act_mvs = [j for j in range(batch.nmv) if bool(mvm[u_d, j].item())]
        roles_d = {int(ws.role_id[u_d, j].item()) for j in act_mvs}
        roles_o = {int(ws.role_id[u_o, j].item()) for j in act_mvs}
        roles_m = {int(ws.role_id[u_m, j].item()) for j in act_mvs}
        assert roles_d == {ROLE_DIRECT_ACTUATOR}
        assert ROLE_OUTER_PI_SP in roles_o
        if len(act_mvs) >= 2:
            assert len(roles_m) >= 2, f"Expected heterogeneous mixed roles on group {g}, got {roles_m}"
            assert ROLE_DIRECT_ACTUATOR in roles_m or ROLE_BUILT_IN_SP in roles_m
            saw_2way_or_3way_mixed = True
    assert saw_2way_or_3way_mixed

    # Seamless end-to-end Best-of-3 rollout compatibility
    m6_cfg = M6Config(
        size="small", d_ch=16, d_edge=16, n_layers=1, n_heads=2, d_ff=32,
        obs_version="clean_v3", action_space="box_v2",
    )
    pol = M6Policy(m6_cfg)
    ema = M6Policy(m6_cfg)
    prior_b = torch.ones((batch.n, batch.ncv, batch.nmv, 3), dtype=torch.float32)
    traj, tel, _ = run_fast_best_of_3_rollout(
        batch=batch,
        state=state,
        pre_steps=0,
        t_ctrl=6,
        prior_b=prior_b,
        prior_mode="full",
        prehistory_mode="cold_start",
        quiet=False,
        policy=pol,
        m6_cfg=m6_cfg,
        device=torch.device("cpu"),
        use_omni=False,
        ema_policy=ema,
        compact_ms=False,
        need_aux=True,
        wcl_aux=True,
        oracle_horizon=16,
    )
    assert traj["cv_feat"].shape[1] == 6
    assert torch.isfinite(traj["oracle_a_can"]).all()
    assert math.isfinite(float(tel["b3_op_stu"]))


def test_matched_wiring_swap_preserves_exogenous_clocks_readback_and_roots() -> None:
    """Exact #827 regression test: matched triplets share bit-identical clocks, readback, and seeds per root/port."""
    for step_idx in (5, 0, 1, 9):
        tkt = sample_day1_wired_rich_ticket(
            step_idx,
            base_seed=7301,
            batch_size=6,
            max_batch_24=6,
            max_batch_48=6,
            max_batch_mech=6,
            matched_wiring_swap_prob=1.0,
        )
        if not tkt.matched_wiring_swap:
            continue
        batch, _state, wo_meta = build_batch_for_search_ticket(tkt, steps=192, device="cpu")
        ws = batch.wiring_spec
        assert ws is not None
        n_groups = batch.n // 3
        n_roots = n_groups + (batch.n % 3)
        assert wo_meta["matched_wiring_physical_roots"] == n_roots
        assert wo_meta["matched_wiring_matched_roots"] == n_groups
        assert wo_meta["matched_wiring_trajectories"] == batch.n
        assert wo_meta["matched_wiring_root_ids"] == [0, 0, 0, 1, 1, 1]

        mvm = batch.c["mvm"] > 0.5
        saw_shared_direct = False
        for g in range(n_groups):
            u_d, u_o, u_m = 3 * g + 0, 3 * g + 1, 3 * g + 2
            # Bit-identical per-root disturbance/noise seed
            assert isinstance(batch.seed, torch.Tensor)
            assert int(batch.seed[u_d].item()) == int(batch.seed[u_o].item()) == int(batch.seed[u_m].item())
            # Bit-identical exogenous write clock tensors & readback spec across ALL 3 wiring modes
            assert torch.equal(ws.period_ticks[u_d], ws.period_ticks[u_o])
            assert torch.equal(ws.period_ticks[u_d], ws.period_ticks[u_m])
            assert torch.equal(ws.delay_ticks[u_d], ws.delay_ticks[u_o])
            assert torch.equal(ws.delay_ticks[u_d], ws.delay_ticks[u_m])
            assert torch.equal(ws.in_flight_policy_id[u_d], ws.in_flight_policy_id[u_o])
            assert torch.equal(ws.in_flight_policy_id[u_d], ws.in_flight_policy_id[u_m])
            if ws.readback_spec is not None:
                assert torch.equal(ws.readback_spec.mode[u_d], ws.readback_spec.mode[u_o])
                assert torch.equal(ws.readback_spec.mode[u_d], ws.readback_spec.mode[u_m])
                assert torch.equal(ws.readback_spec.delay_ticks[u_d], ws.readback_spec.delay_ticks[u_o])
                assert torch.equal(ws.readback_spec.delay_ticks[u_d], ws.readback_spec.delay_ticks[u_m])
                assert torch.equal(ws.readback_spec.stale_period_ticks[u_d], ws.readback_spec.stale_period_ticks[u_o])
                assert torch.equal(ws.readback_spec.stale_period_ticks[u_d], ws.readback_spec.stale_period_ticks[u_m])

            # On every shared direct port across `direct` and `mixed`, the entire ChannelWiringSpec is identical!
            for j in range(batch.nmv):
                if not bool(mvm[u_d, j].item()):
                    continue
                ch_d = ws.channel_specs[u_d][j]
                ch_o = ws.channel_specs[u_o][j]
                ch_m = ws.channel_specs[u_m][j]
                assert ch_d.period_ticks == ch_o.period_ticks == ch_m.period_ticks
                assert ch_d.delay_ticks == ch_o.delay_ticks == ch_m.delay_ticks
                assert ch_d.in_flight_policy == ch_o.in_flight_policy == ch_m.in_flight_policy
                assert ch_d.zero_delta_policy == ch_o.zero_delta_policy == ch_m.zero_delta_policy
                if ch_d.role == "direct_actuator" and ch_m.role == "direct_actuator":
                    assert ch_d == ch_m
                    saw_shared_direct = True
        assert saw_shared_direct


def test_day1_ticket_matched_wiring_swap_toggle() -> None:
    # Default matched_wiring_swap_prob=0.0 never activates swapping
    for step_idx in range(16):
        t_off = sample_day1_wired_rich_ticket(
            step_idx, base_seed=7301, batch_size=24, max_batch_24=12, max_batch_48=6, max_batch_mech=12,
        )
        assert t_off.matched_wiring_swap is False

    # matched_wiring_swap_prob=1.0 enables swapping on multi-MV wired linear tickets (never on 1x1 or unwired)
    saw_swapped = False
    for step_idx in range(24):
        t_on = sample_day1_wired_rich_ticket(
            step_idx, base_seed=7301, batch_size=24, max_batch_24=12, max_batch_48=6, max_batch_mech=12,
            matched_wiring_swap_prob=1.0,
        )
        if t_on.domain == "hflash_linear" and t_on.use_work_order and t_on.dims is not None and t_on.dims[1] >= 2:
            assert t_on.matched_wiring_swap is True
            saw_swapped = True
        else:
            assert t_on.matched_wiring_swap is False
    assert saw_swapped


# ==============================================================================
# 2. `l_sprof` Symlog Aux Conditioning
# ==============================================================================
def test_compute_aux_physics_loss_sprof_symlog_scale_symmetry_and_parity() -> None:
    torch.manual_seed(42)
    B, T, C, M = 2, 16, 4, 3
    aux_heads = M6AuxPhysicsHeads(d_ch=32, d_edge=16)
    h_cv = torch.randn(B, T, C, 32, requires_grad=True)
    h_mv = torch.randn(B, T, M, 32, requires_grad=True)
    e_cm = torch.randn(B, T, C, M, 16, requires_grad=True)
    preds = aux_heads(h_cv, h_mv, e_cm)

    # Realistic box_v2 stroke-scaled step-response profile (e.g. excstr / wired up to +-150)
    keff = torch.full((B, T, C, M), 45.0)
    sprof_pos = torch.tensor([12.0, 40.0, 95.0, 150.0]).view(1, 1, 1, 1, 4).expand(B, T, C, M, 4).clone()
    targets = {
        "keff": keff,
        "dead_norm": torch.full((B, T, C, M), 0.2),
        "sprof": sprof_pos,
        "is_rhp": torch.zeros(B, T, C, M),
        "is_frozen": torch.zeros(B, T, C),
        "err_true": torch.zeros(B, T, C),
        "in_flight_eff": torch.zeros(B, T, C),
        "dist_eff": torch.zeros(B, T, C),
        "is_stuck": torch.zeros(B, T, M),
    }
    masks = {
        "alive": torch.ones(B, T),
        "cv_mask": torch.ones(B, T, C),
        "mv_mask": torch.ones(B, T, M),
        "t_rel": torch.arange(T),
        "is_unpub": torch.ones(B, T, C, M, dtype=torch.bool),
        "has_linear": torch.ones(B),
    }

    l_sym, d_sym = compute_aux_physics_loss(preds, targets, masks, plan_coef=0.0, sprof_symlog=True, return_metrics=True)
    l_raw, d_raw = compute_aux_physics_loss(preds, targets, masks, plan_coef=0.0, sprof_symlog=False, return_metrics=True)

    # Raw un-symlogged l_sprof explodes (~70+), while symlog brings it cleanly to O(3.5) matching l_logk!
    assert d_raw["l_sprof"] > 50.0
    assert d_sym["l_sprof"] < 5.0
    assert d_sym["l_sprof"] < 0.1 * d_raw["l_sprof"]

    # Exact zero-sync parity between return_metrics=True and return_metrics=False
    l_sym_fast, d_fast = compute_aux_physics_loss(preds, targets, masks, plan_coef=0.0, sprof_symlog=True, return_metrics=False)
    assert torch.allclose(l_sym, l_sym_fast, atol=1e-6, rtol=1e-6)
    assert "unpub_sgn_acc_t" in d_fast

    # Exact odd symmetry: flipping pred[..., 4:8] and sprof leaves l_sprof invariant
    preds_neg = {
        "pair_pred": preds["pair_pred"].clone(),
        "cv_pred": preds["cv_pred"],
        "mv_pred": preds["mv_pred"],
    }
    preds_neg["pair_pred"][..., 4:8] = -preds["pair_pred"][..., 4:8]
    targets_neg = {**targets, "sprof": -sprof_pos}
    _, d_neg = compute_aux_physics_loss(preds_neg, targets_neg, masks, plan_coef=0.0, sprof_symlog=True, return_metrics=True)
    assert d_neg["l_sprof"] == pytest.approx(d_sym["l_sprof"], rel=1e-6, abs=1e-6)

    # Finite gradients flow back into aux heads and inputs
    l_sym.backward()
    assert h_cv.grad is not None and torch.isfinite(h_cv.grad).all()
    assert e_cm.grad is not None and torch.isfinite(e_cm.grad).all()


# ==============================================================================
# 3. `latent_readout.delta_a_head.` Optimizer Readout Group Audit
# ==============================================================================
def test_latent_readout_delta_a_head_in_readout_mu_pool_m7_and_m6() -> None:
    assert "latent_readout.delta_a_head." in _READOUT_MU_PFX
    assert "latent_readout.delta_a_head." in _MUON_EXCLUDE

    # 3a. M7DeepPolicy (real small + 245M deep on meta device)
    pol_small = M7DeepPolicy(M7DeepConfig.from_preset("small", obs_version="clean_v3", action_space="box_v2"))
    with torch.device("meta"):
        pol_deep = M7DeepPolicy(M7DeepConfig.from_preset("deep", obs_version="clean_v3", action_space="box_v2"))
    # 3b. M6Policy with latent_coord_v2=True
    pol_m6_v2 = M6Policy(M6Config(size="small", obs_version="clean_v3", action_space="box_v2", use_latent_coord_v2=True))

    for pol in (pol_small, pol_deep, pol_m6_v2):
        opt1 = build_m6_optimizer(pol, lr=1.5e-4, muon_lr_mult=1.5, routing_lr_mult=2.0, readout_lr_mult=0.5, weight_decay=0.01)
        opt2 = build_phase2_optimizer(pol, lr=3e-5, weight_decay=0.01)

        p2g1 = {id(p): g for g in opt1.param_groups for p in g["params"]}
        p2g2 = {id(p): g for g in opt2.param_groups for p in g["params"]}
        named = dict(pol.named_parameters())

        for key in ("mu_head.3.weight", "mu_head.3.bias", "latent_readout.delta_a_head.weight"):
            p = named[key]
            g1 = p2g1[id(p)]
            g2 = p2g2[id(p)]
            assert g1["kind"] == "adamw", f"{key} must use AdamW in Phase 1"
            assert g1["lr_mult"] == pytest.approx(0.5), f"{key} must receive phase1_readout_lr_mult=0.5"
            assert g1["weight_decay"] == 0.0, f"{key} must have weight_decay=0.0 in Phase 1"
            assert g1.get("is_readout") is True, f"{key} must be in isolated readout clip pool in Phase 1"
            assert g2["lr_mult"] == pytest.approx(0.5), f"{key} must receive 0.5 readout lr_mult in Phase 2"
            assert g2["weight_decay"] == 0.0, f"{key} must have weight_decay=0.0 in Phase 2"
            assert g2.get("is_readout") is True, f"{key} must be in isolated readout clip pool in Phase 2"

        # 100% parameter coverage with zero duplicates
        tot_pol = sum(1 for p in pol.parameters() if p.requires_grad)
        assert len(p2g1) == tot_pol and len(p2g2) == tot_pol

    # Verify independent readout grad clipping includes delta_a_head.weight
    opt_clip = build_m6_optimizer(pol_small, lr=1e-4, readout_lr_mult=0.5)
    named_s = dict(pol_small.named_parameters())
    named_s["mu_head.3.weight"].grad = torch.full_like(named_s["mu_head.3.weight"], 10.0)
    named_s["latent_readout.delta_a_head.weight"].grad = torch.full_like(named_s["latent_readout.delta_a_head.weight"], 10.0)
    _clip_m6_grads(opt_clip, clip=1.0)
    ro_norm = math.sqrt(
        float(named_s["mu_head.3.weight"].grad.square().sum().item())
        + float(named_s["latent_readout.delta_a_head.weight"].grad.square().sum().item())
    )
    assert ro_norm == pytest.approx(1.0, rel=1e-4)


# ==============================================================================
# 4. `exothermic_cstr_direct` Unstable Prehistory + Best-of-3 Survival Tie-Break
# ==============================================================================
def test_day1_open_loop_unstable_non_quiet_and_cstr_alive_at_handoff() -> None:
    assert "exothermic_cstr_direct" in DAY1_NON_QUIET_FAMILIES
    assert "exothermic_cstr_direct" in DAY1_OPEN_LOOP_UNSTABLE_FAMILIES
    assert "safety_trip_unstable" in DAY1_OPEN_LOOP_UNSTABLE_FAMILIES

    cstr_tickets = []
    for step_idx in range(600):
        tkt = sample_day1_wired_rich_ticket(
            step_idx, base_seed=7301, batch_size=32, max_batch_24=16, max_batch_48=8,
            max_batch_mech=16, max_prehistory=128, use_work_order=True,
        )
        if tkt.family in DAY1_OPEN_LOOP_UNSTABLE_FAMILIES:
            assert tkt.quiet is False, f"{tkt.family} must never be quiet=True"
            assert tkt.prehistory_steps <= 12, f"{tkt.family} prehistory {tkt.prehistory_steps} exceeds safe cap 12"
        if tkt.family == "exothermic_cstr_direct":
            cstr_tickets.append(tkt)
    assert len(cstr_tickets) >= 4

    # Verify an unwired CSTR ticket with capped warm prehistory arrives 100% alive and Oracle stays safe!
    tkt_cstr = next((t for t in cstr_tickets if not t.use_work_order), cstr_tickets[0])
    tkt_small = replace(tkt_cstr, batch_size=2, use_work_order=False)
    batch, state, _ = build_batch_for_search_ticket(tkt_small, steps=64, device="cpu")
    pre = int(tkt_small.prehistory_steps)
    st = state.clone()
    if pre > 0:
        whg = WarmHistoryGenerator(batch.n, batch.nmv, steps=pre, seed=tkt_small.search_seed, quiet_mask=False, device=torch.device("cpu"))
        for k in range(pre):
            obs = hflash_observe(batch, st, k, units="normalized")
            _, ae = compute_public_write_auth_and_clip(obs, whg.act(obs, k), device=torch.device("cpu"), unbatched=False, use_fp64=True)
            st, _ = hflash_step(batch, st, ae, k, guard_mode="adaptive_fast", calm=False, unpermute=True)
    assert not bool((st.fail | st.tripped).any().item()), "CSTR must arrive alive at handoff"

    ora = AdaptiveCausalOracleM2(horizon=80, replan_every=2, fast_linear_kernels=True, wired_closed_loop=True)
    ora.reset(batch)
    for t in range(48):
        k = pre + t
        obs = hflash_observe(batch, st, k, units="normalized")
        mm = obs["mv_mask"]
        s_sign = torch.where(obs["gain_sign"] < 0, -1.0, 1.0)
        a_can, _ = ora.query(batch, st, k, s_sign, mm)
        a_pub = (a_can * s_sign).clamp(-1.0, 1.0) * 0.85
        _, ae = compute_public_write_auth_and_clip(obs, a_pub, device=torch.device("cpu"), unbatched=False, use_fp64=True)
        st, _ = hflash_step(batch, st, ae, k, guard_mode="adaptive_fast", calm=False, unpermute=True)
    assert not bool((st.fail | st.tripped).any().item()), "Oracle must stabilize live-handoff CSTR"


def test_best_of_3_all_trip_survival_tiebreak_anti_leak_and_crash_tail_mask() -> None:
    # 7 all-tripped units + 1 safe Oracle win unit:
    #   u=0: S=20, O=45, Ora=150 (elig) -> Ora wins survival tie-break!
    #   u=1: S=20, O=120, Ora=60 (elig) -> OmniPlan wins survival tie-break!
    #   u=2: S=20, O=30, Ora=150 (QUIET!) -> Ora BLOCKED! O gain=10 < margin 16 -> remains all_trip (w=0)!
    #   u=3: S=20, O=90, Ora=150 (BLIND!) -> Ora BLOCKED! O wins survival tie-break (90 >= 32 and 90-20 >= 16)!
    #   u=4: S=0, O=10, Ora=20 (all < min_steps=32, dead near handoff) -> remains all_trip (w=0)!
    #   u=5: S=100, O=108, Ora=112 (margin < 16) -> remains all_trip (w=0)!
    #   u=6: S=20, O=80, Ora=80 (tie between O & Ora) -> public OmniPlan preferred!
    #   u=7: Normal safe Oracle win (safe_ora=True) -> normal w_max=3.0, is_survival_win=False!
    T = 192
    cost_stu = torch.full((8, T), 400.0)
    cost_omni = torch.full((8, T), 350.0)
    cost_ora = torch.full((8, T), 250.0)
    safe_stu = torch.zeros(8, dtype=torch.bool)
    safe_omni = torch.zeros(8, dtype=torch.bool)
    safe_ora = torch.tensor([False, False, False, False, False, False, False, True])
    quiet_mask = torch.tensor([False, False, True, False, False, False, False, False])
    blind_mask = torch.tensor([False, False, False, True, False, False, False, False])
    ora_elig = torch.ones(8, dtype=torch.bool)

    al_stu = torch.tensor([20, 20, 20, 20, 0, 100, 20, 20], dtype=torch.long)
    al_omni = torch.tensor([45, 120, 30, 90, 10, 108, 80, 40], dtype=torch.long)
    al_ora = torch.tensor([150, 60, 150, 150, 20, 112, 80, 192], dtype=torch.long)

    # Toggle OFF: bit-exact legacy behavior (all 7 tripped units stay winner=-1, w=0)
    sel_off = compute_best_of_3_outcomes_and_weights(
        cost_stu, safe_stu, cost_omni, safe_omni, cost_ora, safe_ora,
        quiet_mask=quiet_mask, ora_eligible=ora_elig, blind_mask=blind_mask,
        alive_steps_stu=al_stu, alive_steps_omni=al_omni, alive_steps_ora=al_ora,
        all_trip_survival_tiebreak=False,
    )
    assert sel_off.winner.tolist() == [-1, -1, -1, -1, -1, -1, -1, 2]
    assert sel_off.telemetry["b3_surv_win_rate"] == 0.0
    assert sel_off.is_survival_win is not None and not bool(sel_off.is_survival_win.any().item())

    # Toggle ON: survival tie-break rescues u=0 (Ora), u=1 (O), u=3 (O, blind blocked Ora), u=6 (O tie)
    # while preserving raw `b3_all_trip_rate` and safe win rates 100% UNTOUCHED!
    sel_on = compute_best_of_3_outcomes_and_weights(
        cost_stu, safe_stu, cost_omni, safe_omni, cost_ora, safe_ora,
        quiet_mask=quiet_mask, ora_eligible=ora_elig, blind_mask=blind_mask,
        alive_steps_stu=al_stu, alive_steps_omni=al_omni, alive_steps_ora=al_ora,
        all_trip_survival_tiebreak=True,
        survival_margin_steps=16,
        survival_min_steps=32,
        survival_weight_cap=0.25,
    )
    # Raw failure status and safe win metrics are NEVER hidden or conflated!
    assert sel_on.winner.tolist() == [-1, -1, -1, -1, -1, -1, -1, 2]
    assert sel_on.telemetry["b3_all_trip_rate"] == pytest.approx(sel_off.telemetry["b3_all_trip_rate"])
    assert sel_on.telemetry["b3_all_trip_rate"] == pytest.approx(7.0 / 8.0)
    assert sel_on.telemetry["b3_omni_win"] == pytest.approx(sel_off.telemetry["b3_omni_win"])
    assert sel_on.telemetry["b3_ora_win"] == pytest.approx(sel_off.telemetry["b3_ora_win"])
    assert sel_on.telemetry["b3_surv_win_rate"] == pytest.approx(4.0 / 8.0)

    # Role flags stay mutually exclusive (role_sum == 1 on every kept row) and `is_all_trip` stays True on all 7 tripped units
    role_sum = (
        sel_on.is_stu_win.int()
        + sel_on.is_omni_win.int()
        + sel_on.is_ora_win.int()
        + sel_on.is_stu_dagger.int()
        + sel_on.is_all_trip.int()
    )
    assert torch.equal(role_sum, torch.ones_like(role_sum))
    assert int(sel_on.is_all_trip.sum().item()) == 7
    assert int(sel_on.is_ora_win.sum().item()) == 1
    assert int(sel_on.is_omni_win.sum().item()) == 0
    assert sel_on.is_survival_win is not None
    assert int(sel_on.is_survival_win.sum().item()) == 4
    assert torch.equal(sel_on.is_survival_win & sel_on.is_all_trip, sel_on.is_survival_win)

    # Kept row identities match exact survival winners: u=0 -> Ora(2), u=1 -> O(4), u=3 -> O(10), u=6 -> O(19)
    assert (3 * 0 + 2) in sel_on.keep_rows[sel_on.is_survival_win].tolist()
    assert (3 * 1 + 1) in sel_on.keep_rows[sel_on.is_survival_win].tolist()
    assert (3 * 3 + 1) in sel_on.keep_rows[sel_on.is_survival_win].tolist()
    assert (3 * 6 + 1) in sel_on.keep_rows[sel_on.is_survival_win].tolist()

    # Survival weights strictly bounded in (0, survival_weight_cap=0.25] < 1.0!
    surv_ws = sel_on.unit_w[sel_on.is_survival_win]
    assert bool(((surv_ws >= 0.05 - 1e-6) & (surv_ws <= 0.25 + 1e-6)).all().item())
    # u=7 safe Oracle win gets full w_max=3.0 and is_survival_win=False
    u7_pos = (sel_on.keep_rows == 3 * 7 + 2).nonzero(as_tuple=False).item()
    assert float(sel_on.unit_w[u7_pos].item()) == pytest.approx(3.0)
    assert bool(sel_on.is_survival_win[u7_pos].item()) is False

    # Quiet (u=2 -> row 8) and blind (u=3 -> row 11) NEVER emit Oracle rows
    assert (3 * 2 + 2) not in sel_on.keep_rows.tolist()
    assert (3 * 3 + 2) not in sel_on.keep_rows.tolist()

    # Exact parity with compacted `scatter_b3_outcomes`
    ora_eff_elig = ora_elig & (~quiet_mask) & (~blind_mask)
    comp = SparseB3BranchCompactor.from_eligibility(ora_eff_elig)
    costs_comp = torch.cat((cost_stu, cost_omni, cost_ora[comp.ora_elig_units]), dim=0)
    trip_comp = torch.cat((~safe_stu, ~safe_omni, ~safe_ora[comp.ora_elig_units]), dim=0)
    alive_comp = torch.cat((al_stu, al_omni, al_ora[comp.ora_elig_units]), dim=0)
    b3_comp = scatter_b3_outcomes(
        comp,
        costs_comp=costs_comp,
        trip_comp=trip_comp,
        quiet_mask=quiet_mask,
        blind_mask=blind_mask,
        alive_steps_comp=alive_comp,
        all_trip_survival_tiebreak=True,
        survival_margin_steps=16,
        survival_min_steps=32,
        survival_weight_cap=0.25,
    )
    assert torch.equal(b3_comp.selection.keep_rows, sel_on.keep_rows)
    assert torch.equal(b3_comp.selection.winner, sel_on.winner)
    assert torch.allclose(b3_comp.selection.unit_w, sel_on.unit_w)
    assert b3_comp.selection.is_survival_win is not None
    assert torch.equal(b3_comp.selection.is_survival_win, sel_on.is_survival_win)
    assert b3_comp.selection.telemetry == sel_on.telemetry

    # Crash-tail masking strictly masks final 16 pre-trip ticks on survival-win rows ONLY
    act_mask = torch.ones((24, T, 4), dtype=torch.bool)
    alive_ctrl = torch.zeros((24, T), dtype=torch.bool)
    for u in range(8):
        alive_ctrl[3 * u + 0, : int(al_stu[u])] = True
        alive_ctrl[3 * u + 1, : int(al_omni[u])] = True
        alive_ctrl[3 * u + 2, : int(al_ora[u])] = True
    act_mask = act_mask & alive_ctrl[:, :, None]
    mask_survival_crash_tail(act_mask, alive_ctrl, sel_on.keep_rows, sel_on.is_survival_win, crash_tail_steps=16)

    # u=0 Ora survival win (alive=150): [0..133] kept, [134..149] masked!
    assert bool(act_mask[3 * 0 + 2, :134].all().item())
    assert not bool(act_mask[3 * 0 + 2, 134:].any().item())
    # u=7 normal safe Oracle win (alive=192): untouched (all 192 kept!)
    assert bool(act_mask[3 * 7 + 2, :192].all().item())


def test_b3_balanced_survival_tiebreak_downweight_does_not_cancel(tmp_path: Path) -> None:
    """Exact #827 regression test: in `b3_balanced` mode, down-weighting a pure tie-break batch must NOT cancel."""
    torch.manual_seed(9901)
    tcfg = M6TrainConfig(
        out_dir=str(tmp_path),
        device="cpu",
        size="small",
        obs_version="clean_v3",
        action_space="box_v2",
        phase1_best_of_3=True,
        phase1_b3_balanced=True,
        aux_coef=0.0,
        sel_bce_coef=0.0,
        updates_per_iter=1,
        bf16=False,
        compile_model=False,
        shape_bucketing=False,
        grad_clip=1e6,
    )
    ref_trainer = M6Trainer(tcfg)
    base_state = {k: v.clone() for k, v in ref_trainer.policy.state_dict().items()}
    cv_dim = int(ref_trainer.policy.cv_proj.in_features)
    mv_dim = int(ref_trainer.policy.mv_proj.in_features)

    B, T, C, M, pre = 4, 12, 4, 3, 2
    t_ctrl = T - pre
    cv_feat = torch.randn(B, T, C, cv_dim)
    mv_feat = torch.randn(B, T, M, mv_dim)
    pair_prior = torch.zeros(B, T, C, M, 3)
    pair_prior[..., 0] = 1.0
    pair_prior[..., 1] = 1.0
    pair_prior[..., 2] = 1.0
    base_traj = {
        "cv_feat": cv_feat,
        "mv_feat": mv_feat,
        "pair_prior": pair_prior,
        "cv_mask": torch.ones(B, T, C),
        "mv_mask": torch.ones(B, T, M),
        "s_sign": torch.ones(B, T, M),
        "dual_mv": torch.zeros(B, T, M, dtype=torch.bool),
        "pre_steps": pre,
        "dir_known": torch.ones(B, M, dtype=torch.bool),
        "outer_pi_bm": torch.zeros(B, M, dtype=torch.bool),
        "oracle_a_can": torch.full((B, t_ctrl, M), 0.35),
        "action_mask": torch.ones(B, t_ctrl, M, dtype=torch.bool),
        "alive_ctrl": torch.ones(B, t_ctrl, dtype=torch.bool),
        "has_linear": torch.ones(B),
        "aux_targets": {},
        "rma_targets": {},
        "is_survival_win": torch.ones(B, dtype=torch.bool),
    }

    losses: dict[float, float] = {}
    gnorms: dict[float, float] = {}
    for w_val in (0.25, 0.50, 1.0):
        trainer = M6Trainer(tcfg)
        trainer.policy.load_state_dict(base_state)
        traj = dict(base_traj)
        traj["unit_w"] = torch.full((B,), float(w_val), dtype=torch.float32)
        trainer.recent_ring.clear()
        trainer.recent_ring.append(traj)
        res = trainer.phase1_update(lr_now=1e-4)
        losses[w_val] = float(res["loss_pi"])
        gnorms[w_val] = float(res["grad_norm"])

    # Pure survival-tie-break batch with equal weights: scalar weight MUST scale loss & grad linearly (ZERO cancellation!)
    assert losses[0.25] > 0.0
    assert losses[0.25] / losses[0.50] == pytest.approx(0.50, rel=1e-4)
    assert losses[0.25] / losses[1.00] == pytest.approx(0.25, rel=1e-4)
    assert gnorms[0.25] / gnorms[0.50] == pytest.approx(0.50, rel=1e-4)
    assert gnorms[0.25] / gnorms[1.00] == pytest.approx(0.25, rel=1e-4)

    # Mixed batch (2 safe rows + 2 survival rows): safe loss stays intact while survival contribution shrinks cleanly!
    mix_losses: dict[float, float] = {}
    for sw_val in (0.10, 0.50):
        trainer = M6Trainer(tcfg)
        trainer.policy.load_state_dict(base_state)
        traj = dict(base_traj)
        traj["is_survival_win"] = torch.tensor([False, False, True, True], dtype=torch.bool)
        traj["unit_w"] = torch.tensor([1.0, 1.0, sw_val, sw_val], dtype=torch.float32)
        trainer.recent_ring.clear()
        trainer.recent_ring.append(traj)
        res = trainer.phase1_update(lr_now=1e-4)
        mix_losses[sw_val] = float(res["loss_pi"])
    assert mix_losses[0.10] < mix_losses[0.50]


def test_train_m6_cli_exposes_w29_flags() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/train_m6.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in (
        "--aux-sprof-symlog",
        "--matched-wiring-swap-prob",
        "--b3-all-trip-survival-tiebreak",
        "--b3-survival-margin-steps",
        "--b3-survival-min-steps",
        "--b3-survival-crash-tail-steps",
        "--b3-survival-weight-cap",
    ):
        assert flag in proc.stdout, f"Missing CLI flag {flag}"
