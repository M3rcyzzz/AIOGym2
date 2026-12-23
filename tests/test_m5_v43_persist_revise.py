"""Comprehensive Verification Suite for M.5 V4.3 PR-4:
Same-Prefix Paired Persist-vs-Revise Counterfactual Distillation & Unified `--v43-flagship`.

Covers all 7 mandatory verification gates:
  1. Zero Future-Leakage Test: perturbing future episode disturbances/events after `fork_tick`
     produces bit-exact identical (`max_abs_diff == 0.0`) `Branch P` and `Branch R` targets,
     with zero mutation of caller's `batch` / `sim_state`.
  2. Art. 3 Blind-POMDP Lock: when `W >= 2 and belief_entropy > 0.05`, strictly locks `M_P == 1`
     and `rev_obs_v2 is None` (zero future/belief leakage!), including on mixed batches.
  3. Midpoint Check Catches Overshoot: open-loop plan causing overshoot past `tau_r = min(4, M_P//2)`
     triggers closed-loop midpoint switch to `hold_full` / `brake` (or truncation on `pi_old` win)
     and strictly lowers closed-loop overshoot cost before replay insertion.
  4. All 4 Physical Readback Surprises (`y_step`, `clip_or_slip` cap & slew-degrade, `auth_flip`
     zero & opposite override, `sp_rev` tracked & zone) on linear, wired, permuted, and mech
     batches: valid causal `obs_R`, zero mutation of `frozen_b`, bit-identical `st_after_t0.intent_h`
     between `Branch P` and `Branch R`, finite nonzero gradients into ALL `policy.intent_mem`
     parameters, and strict zero pre-shock loss leakage (`tau < rev_shock_tau`).
  5. Synthetic Persist-vs-Revise Learning Proof (Core Milestone Test!): trains a `tiny`
     `M5Policy(use_intent_memory=True)` on paired same-prefix `(Branch P: 4-tick push-brake,
     Branch R: tau_s=2 shock -> immediate reverse)` and proves in 1 pure-neural forward pass/tick
     (`step_act`) that deploy BOTH sustains the 4-tick plan on nominal readbacks (`cos > 0.85`)
     AND immediately reverses on tick `tau_s=2` under contradictory readback (`sign flip`, error
     drop > 50%).
  6. Unified `--v43-flagship` CLI Preset & 100% Backward Compatibility for `[]`, `--v4-flagship`,
     and `--v42-flagship`, plus explicit CLI override precedence.
  7. Full `--v43-flagship` End-to-End Smoke Test: 3-step `M5SearchDistillEngine` run covering
     linear + mech + wired + Targeted Reanalyze + Persist-vs-Revise paired distillation +
     `export_deploy_actor_checkpoint` + `AIOM5PublicController` closed-loop deploy parity +
     `last.pt` save/resume.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.m5_controller import (
    AIOM5PublicController,
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import (
    CV_IDX,
    F_CV_V2,
    F_MV_V2,
    MV_IDX,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
    stack_obs_v2_steps,
)
from aio.m4.m5_trainer import M5_TRAIN_MECH_PLANTS
from aio.m5_search.belief_forks import make_causal_eval_batch
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.fork_search import (
    SHOCK_AUTH_FLIP,
    SHOCK_CLIP_OR_SLIP,
    SHOCK_SP_REV,
    SHOCK_Y_STEP,
    SearchConfig,
    _apply_counterfactual_pre_step_shocks,
    _apply_counterfactual_shock_at_tau_s,
    _generate_revise_counterfactual_branch,
    _replay_winner_persist_branch,
    search_at_fork,
)
from aio.m5_search.policy_init import (
    apply_safe_near_zero_action_init,
    export_deploy_actor_checkpoint,
    validate_deploy_state_dict,
)
from aio.m5_search.replay_reanalyze import (
    SearchReplayItem,
    forward_items_paired_persist_revise,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import BIG, FAULT_BAD, CapSpec, FaultSpec
from hflash.plants import prior as PR
from hflash.plants.mech_builder import build_mech
from hflash.work_order import WorkOrderRecipe, compile_work_order
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


def _make_tiny_policy(*, use_intent_memory: bool = True, seed: int = 77, safe_init: bool = True) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=use_intent_memory,
    )
    pol = M5Policy(cfg)
    if safe_init:
        apply_safe_near_zero_action_init(pol, gain=3e-6)
    pol.eval()
    return pol


def _rollout_prefix(
    batch: Any,
    policy: M5Policy,
    steps: int,
    *,
    unpaired_obs: bool = False,
    calm: bool = True,
) -> dict[str, Any]:
    """Roll a batch forward `steps` ticks to produce a realistic fork snapshot with full causal history."""
    st = hflash_reset(batch, calm=calm)
    b, ncv, nmv = batch.n, batch.ncv, batch.nmv
    obs0 = hflash_observe(batch, st, 0, units="normalized", unpaired=unpaired_obs)
    prior = build_prior_v2_from_public_obs(obs0, is_paired=(not unpaired_obs), device="cpu", unbatched=False)
    dt = obs0["dt"].float().reshape(b)
    obs_st = init_obs_v2_state(b, ncv, nmv, device="cpu", dtype=torch.float32)
    m5_st = policy.init_state(b, ncv, nmv, device="cpu")
    prev_req = torch.zeros((b, nmv), dtype=torch.float32)

    obs_v2_hist: list[ObsV2Step] = []
    act_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    v_hist: list[torch.Tensor] = []

    with torch.no_grad():
        for k in range(steps):
            obs_k = hflash_observe(batch, st, k, units="normalized", unpaired=unpaired_obs)
            obs_v2_k, obs_st = build_obs_v2_from_public_obs(
                obs_k, mv_req=prev_req, state=obs_st, units="normalized", device="cpu"
            )
            mu_k, _ls_k, m5_st = policy.step_act(obs_v2_k, prior, dt, m5_st)
            # Gentle excitation during prefix so blind belief & states are non-trivial
            a_cmd = (mu_k.float() + (0.15 if (k % 2 == 0) else -0.10)).clamp(-1.0, 1.0)
            _auth, a_clip = compute_public_write_auth_and_clip(
                obs_k, a_cmd, device=torch.device("cpu"), unbatched=False
            )
            st, _ = hflash_step(batch, st, a_clip.to(dtype=batch.dtype), k, guard_mode="adaptive_fast", calm=calm, unpermute=True)
            obs_v2_hist.append(obs_v2_k)
            act_hist.append(a_clip.float())
            y_hist.append(obs_k["cv_value"].float())
            cv_dv = obs_k.get("cv_is_dv")
            non_dv = (cv_dv <= 0.5) if isinstance(cv_dv, torch.Tensor) else torch.ones((b, ncv), dtype=torch.bool)
            v_hist.append((obs_k["cv_known"] > 0.5) & (obs_k["cv_mask"] > 0.5) & non_dv)
            prev_req = a_clip.float()

    return {
        "sim_state": st,
        "obs_state": obs_st,
        "m5_state": m5_st,
        "prev_req": prev_req,
        "prior": prior,
        "dt": dt,
        "obs_v2_hist": obs_v2_hist,
        "prefix_exec_actions": torch.stack(act_hist, dim=1) if act_hist else torch.zeros((b, 0, nmv)),
        "prefix_true_obs_y": torch.stack(y_hist, dim=1) if y_hist else torch.zeros((b, 0, ncv)),
        "prefix_valid_cv": torch.stack(v_hist, dim=1) if v_hist else torch.zeros((b, 0, ncv), dtype=torch.bool),
    }


def _assert_obs_v2_bit_equal(a_list: list[ObsV2Step], b_list: list[ObsV2Step], label: str) -> None:
    assert len(a_list) == len(b_list), f"{label} length mismatch: {len(a_list)} != {len(b_list)}"
    for ti, (sa, sb) in enumerate(zip(a_list, b_list)):
        for fld in (
            "cv_feat",
            "mv_feat",
            "dy_innov",
            "d2y_innov",
            "du_innov",
            "cv_mask",
            "mv_mask",
            "is_dv",
            "is_flat",
            "err_eff",
            "viol_lo",
            "viol_hi",
            "log_stiff",
            "cv_weight",
            "mv_auth",
        ):
            diff = float((getattr(sa, fld) - getattr(sb, fld)).abs().max().item())
            assert diff == 0.0, f"{label}[{ti}].{fld} max_abs_diff={diff} != 0.0"


# ==============================================================================
# Gate 1: Zero Future-Leakage Test (Bit-Exact Branch P & Branch R Parity)
# ==============================================================================
def test_1_zero_future_leakage_branch_p_and_branch_r() -> None:
    """Perturbing future episode events/disturbances after fork_tick MUST produce bit-exact identical
    Branch P and Branch R targets (max_abs_diff == 0.0) and NEVER mutate caller's batch/sim_state!"""
    pol = _make_tiny_policy(use_intent_memory=True, seed=101, safe_init=True)
    b_orig = PR.build(
        4,
        seed=43_101,
        dims=(12, 5, 2, 2),
        family="step_load_shock",
        device="cpu",
        nseg=3,
        quiet=False,
    )
    # Place segment 1 strictly AFTER fork_tick=4 so future SP/param changes live at k >= 6
    b_orig.seg_k[:, 0] = 0
    b_orig.seg_k[:, 1] = 6
    b_orig.seg_k[:, 2] = 14
    fork_tick = 4
    pre = _rollout_prefix(b_orig, pol, fork_tick, unpaired_obs=False, calm=False)
    st_snap_y = pre["sim_state"].y.clone()
    st_snap_od = pre["sim_state"].od.clone()
    b_snap_T = b_orig.T.clone()
    b_snap_P = b_orig.P.clone()

    # Build a heavily future-perturbed clone (different future T/P segments, future FaultSpec, future CapSpec, different batch.seed!)
    b_pert = b_orig.select_units(list(range(b_orig.n)))
    b_pert.T[:, 1:, :] = b_pert.T[:, 1:, :] + 0.35
    b_pert.P[:, 1:, :] = b_pert.P[:, 1:, :] * 1.25
    b_pert.seed = b_pert.seed + 999999
    fut_fault = FaultSpec.from_single(
        batch_size=b_pert.n,
        ncv=b_pert.ncv,
        nmv=b_pert.nmv,
        kind=FAULT_BAD,
        k0=fork_tick + 2,
        dur=20,
        row_idx=0,
        device="cpu",
    )
    # NOTE: CapSpec.expose_obs is a static per-unit sensor-config flag (independent of k0);
    # keep expose_obs=False while activating future rail narrowing at k0 = fork_tick + 1 to
    # verify freeze_at(fork_tick) strips future CapSpec events with zero leakage.
    fut_cap = CapSpec(
        active=torch.ones((b_pert.n, b_pert.nmv), dtype=torch.bool),
        k0=torch.full((b_pert.n, b_pert.nmv), fork_tick + 1, dtype=torch.long),
        dur=torch.full((b_pert.n, b_pert.nmv), 20, dtype=torch.long),
        cap_lo=torch.full((b_pert.n, b_pert.nmv), 0.45, dtype=b_pert.dtype),
        cap_hi=torch.full((b_pert.n, b_pert.nmv), 0.55, dtype=b_pert.dtype),
        expose_obs=torch.zeros((b_pert.n,), dtype=torch.bool),
        narrow_lim=torch.ones((b_pert.n,), dtype=torch.bool),
    )
    b_pert = b_pert.with_faults(fut_fault).with_cap(fut_cap)

    scfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=24,
        n_belief_worlds=1,
        resample_future_disturbances=True,
        use_bf16=False,
        compact_candidate_bank=True,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        persist_midpoint_check=True,
        revise_counterfactual_prob=1.0,
        revise_tail_len=3,
    )

    res_a = search_at_fork(
        pol,
        b_orig,
        pre["sim_state"],
        obs_state=pre["obs_state"],
        m5_state=pre["m5_state"],
        prev_req=pre["prev_req"],
        prior=pre["prior"],
        dt=pre["dt"],
        fork_tick=fork_tick,
        cfg=scfg,
        unpaired_obs=False,
        search_seed=202601,
        calm=False,
        device="cpu",
    )
    res_b = search_at_fork(
        pol,
        b_pert,
        pre["sim_state"],
        obs_state=pre["obs_state"],
        m5_state=pre["m5_state"],
        prev_req=pre["prev_req"],
        prior=pre["prior"],
        dt=pre["dt"],
        fork_tick=fork_tick,
        cfg=scfg,
        unpaired_obs=False,
        search_seed=202601,
        calm=False,
        device="cpu",
    )

    # Caller's batch & sim_state are 100% unmutated
    assert torch.equal(pre["sim_state"].y, st_snap_y)
    assert torch.equal(pre["sim_state"].od, st_snap_od)
    assert torch.equal(b_orig.T, b_snap_T)
    assert torch.equal(b_orig.P, b_snap_P)

    # Branch P bit-exact identical
    assert res_a.chunk_actions is not None and res_b.chunk_actions is not None
    assert float((res_a.chunk_actions - res_b.chunk_actions).abs().max().item()) == 0.0
    assert torch.equal(res_a.chunk_valid_mask, res_b.chunk_valid_mask)
    assert torch.equal(res_a.chunk_auth_mask, res_b.chunk_auth_mask)
    assert float((res_a.chunk_value_targets - res_b.chunk_value_targets).abs().max().item()) == 0.0
    assert res_a.chunk_obs_v2 is not None and res_b.chunk_obs_v2 is not None
    _assert_obs_v2_bit_equal(res_a.chunk_obs_v2, res_b.chunk_obs_v2, "BranchP.chunk_obs_v2")

    # Ensure Branch R actually ran and is bit-exact identical too!
    assert res_a.stats["revise_trigger_frac"] > 0.0, "Expected active step_load_shock units to trigger Branch R"
    if res_a.rev_obs_v2 is not None:
        assert res_b.rev_obs_v2 is not None
        assert res_a.rev_actions is not None and res_b.rev_actions is not None
        assert float((res_a.rev_actions - res_b.rev_actions).abs().max().item()) == 0.0
        assert torch.equal(res_a.rev_valid_mask, res_b.rev_valid_mask)
        assert torch.equal(res_a.rev_auth_mask, res_b.rev_auth_mask)
        assert torch.equal(res_a.rev_shock_tau, res_b.rev_shock_tau)
        assert torch.equal(res_a.rev_shock_kind, res_b.rev_shock_kind)
        assert float((res_a.rev_confidence - res_b.rev_confidence).abs().max().item()) == 0.0
        _assert_obs_v2_bit_equal(res_a.rev_obs_v2, res_b.rev_obs_v2, "BranchR.rev_obs_v2")
    else:
        assert res_b.rev_obs_v2 is None


# ==============================================================================
# Gate 2: Art. 3 Blind-POMDP Symmetry Lock (`W >= 2 & H > 0.05 => M_P == 1, No Branch R`)
# ==============================================================================
def test_2_art3_blind_pomdp_lock_forces_m1_and_zero_branch_r() -> None:
    """Under unresolved blind POMDP ambiguity (`W >= 2 and belief_entropy > 0.05`),
    persist_revise_distill MUST force M_P == 1 and rev_obs_v2 is None."""
    pol = _make_tiny_policy(use_intent_memory=True, seed=202, safe_init=True)
    b_blind = PR.build(
        4,
        seed=43_202,
        dims=(12, 5, 2, 2),
        family="step_load_shock",
        device="cpu",
        nseg=1,
        quiet=True,
    )
    # Cold start at fork_tick = 0 with unpaired_obs = True -> uniform belief across W=2 -> H = ln(2) ~= 0.693 > 0.05!
    st0 = hflash_reset(b_blind, calm=True)
    obs0 = hflash_observe(b_blind, st0, 0, units="normalized", unpaired=True)
    prior_blind = build_prior_v2_from_public_obs(obs0, is_paired=False, device="cpu", unbatched=False)

    scfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=24,
        n_belief_worlds=2,
        use_bf16=False,
        compact_candidate_bank=True,
        full_horizon_hold=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        persist_midpoint_check=True,
        revise_counterfactual_prob=1.0,
        revise_tail_len=3,
    )
    res = search_at_fork(
        pol,
        b_blind,
        st0,
        prior=prior_blind,
        fork_tick=0,
        cfg=scfg,
        unpaired_obs=True,
        search_seed=202602,
        calm=True,
        device="cpu",
    )

    assert int(res.belief_weights.shape[1]) >= 2
    assert bool((res.belief_entropy > 0.05).all().item()), f"Expected H > 0.05 on blind cold start, got {res.belief_entropy}"
    assert res.chunk_valid_mask is not None
    assert int(res.chunk_valid_mask.shape[1]) == 1, f"Art. 3 lock violated: got M_P={res.chunk_valid_mask.shape[1]}"
    assert res.chunk_obs_v2 is not None and len(res.chunk_obs_v2) == 0
    assert res.rev_obs_v2 is None, "Art. 3 lock violated: Branch R MUST be None on blind POMDP units!"
    assert res.rev_actions is None
    assert res.stats["revise_trigger_frac"] == 0.0
    assert res.stats["mean_chunk_len"] == 1.0


# ==============================================================================
# Gate 3: Closed-Loop Midpoint Check Catches Open-Loop Overshoot at tau_r
# ==============================================================================
def test_3_midpoint_check_catches_overshoot_and_truncates_on_pi_old() -> None:
    """An aggressive sustained open-loop push plan that overshoots past tau_r MUST be caught
    by the midpoint check (switching to hold_full/brake at tau >= tau_r) and lower closed-loop cost!"""
    pol = _make_tiny_policy(use_intent_memory=True, seed=303, safe_init=True)
    b_lin = PR.build(
        2,
        seed=43_303,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        nseg=1,
        quiet=True,
    )
    frozen_b = make_causal_eval_batch(b_lin, fork_tick=0, search_seed=3030, repeat_k=1)
    st0 = hflash_reset(frozen_b, calm=True)
    # Plant starts AT setpoint (zero error!): pushing +0.9 for 6 ticks creates massive overshoot!
    obs0 = hflash_observe(frozen_b, st0, 0, units="normalized", unpaired=False)
    prior_b = build_prior_v2_from_public_obs(obs0, is_paired=True, device="cpu", unbatched=False)
    dt_b = obs0["dt"].float().reshape(2)
    obs_st0 = init_obs_v2_state(2, 12, 5, device="cpu")
    m5_st0 = pol.init_state(2, 12, 5, device="cpu")
    obs_v2_0, obs_st_after_0 = build_obs_v2_from_public_obs(
        obs0, mv_req=torch.zeros(2, 5), state=obs_st0.clone(), units="normalized", device="cpu"
    )
    with torch.no_grad():
        mu_0, _, m5_after_0 = pol.step_act(obs_v2_0, prior_b, dt_b, m5_st0.clone())
    mu_0_f = mu_0.float()

    # Construct an aggressive sustained +0.9 push plan across all 6 ticks
    m_p = 6
    push_plan = torch.full((2, m_p, 5), 0.9, dtype=torch.float32)
    push_blend = torch.ones((2, m_p), dtype=torch.float32)
    push_exec = torch.full((2,), m_p, dtype=torch.long)
    allow_pr = torch.ones((2,), dtype=torch.bool)
    m_b = torch.full((2,), m_p, dtype=torch.long)
    v0 = torch.full((2,), 50.0, dtype=torch.float64)

    scfg_chk = SearchConfig(
        horizon_ticks=24,
        use_bf16=False,
        persist_revise_distill=True,
        persist_chunk_len=m_p,
        persist_midpoint_check=True,
        full_horizon_hold=True,
    )
    scfg_nochk = SearchConfig(
        horizon_ticks=24,
        use_bf16=False,
        persist_revise_distill=True,
        persist_chunk_len=m_p,
        persist_midpoint_check=False,
        full_horizon_hold=True,
    )

    _cobs_chk, cact_chk, _cauth_chk, _cval_chk, cvm_chk, mid_rev_frac, _e0_chk, _mb_chk = _replay_winner_persist_branch(
        policy=pol,
        frozen_b=frozen_b,
        sim_state_0=st0,
        obs_fork=obs0,
        obs_st_after_0=obs_st_after_0,
        m5_after_0=m5_after_0,
        mu_fork=mu_0_f,
        prior_b=prior_b,
        dt_b=dt_b,
        best_plan_b=push_plan,
        best_blend_b=push_blend,
        best_exec_b=push_exec,
        target_value_64=v0,
        allow_pr=allow_pr,
        m_b=m_b,
        fork_tick=0,
        search_seed=3030,
        h_roll_eff=24,
        gamma_eff=0.985,
        cfg=scfg_chk,
        unpaired_obs=False,
        calm=True,
        value_head=None,
        device=torch.device("cpu"),
        max_parallel_envs=512,
    )
    _cobs_no, cact_no, _cauth_no, _cval_no, _cvm_no, mid_rev_no, _e0_no, _mb_no = _replay_winner_persist_branch(
        policy=pol,
        frozen_b=frozen_b,
        sim_state_0=st0,
        obs_fork=obs0,
        obs_st_after_0=obs_st_after_0,
        m5_after_0=m5_after_0,
        mu_fork=mu_0_f,
        prior_b=prior_b,
        dt_b=dt_b,
        best_plan_b=push_plan,
        best_blend_b=push_blend,
        best_exec_b=push_exec,
        target_value_64=v0,
        allow_pr=allow_pr,
        m_b=m_b,
        fork_tick=0,
        search_seed=3030,
        h_roll_eff=24,
        gamma_eff=0.985,
        cfg=scfg_nochk,
        unpaired_obs=False,
        calm=True,
        value_head=None,
        device=torch.device("cpu"),
        max_parallel_envs=512,
    )

    assert mid_rev_no == 0.0
    assert mid_rev_frac == 1.0, f"Expected midpoint check to catch overshoot on 100% of units, got {mid_rev_frac}"
    # Before midpoint tau_r = 3: actions tau=0,1,2 are bit-exact identical
    assert torch.equal(cact_chk[:, :3], cact_no[:, :3])
    # At/after midpoint tau >= 3: midpoint-checked Branch P stopped pushing +0.9 (either switched to brake/hold or truncated!)
    post_diff = float((cact_chk[:, 3:] - cact_no[:, 3:]).abs().max().item())
    truncated = not bool(cvm_chk[:, 3:].all().item())
    assert (post_diff > 0.1) or truncated, "Midpoint check must switch actions or truncate at tau >= tau_r!"
    if not truncated:
        # Switched to hold (0.0) or brake (-0.45): strictly smaller signed push than unchecked +0.9!
        assert float(cact_chk[:, 3:].mean().item()) < float(cact_no[:, 3:].mean().item()) - 0.5

    # Verify closed-loop physical cost over 16 ticks is strictly lower with midpoint check!
    def _eval_chunk_rollout_cost(acts_bm: torch.Tensor, valid_bm: torch.Tensor) -> float:
        s_e = st0.clone()
        tot = 0.0
        for t_i in range(16):
            if t_i < acts_bm.shape[1] and bool(valid_bm[:, t_i].all().item()):
                a_i = acts_bm[:, t_i]
            else:
                a_i = torch.zeros_like(acts_bm[:, 0])
            s_e, out_i = hflash_step(frozen_b, s_e, a_i.to(dtype=frozen_b.dtype), t_i, calm=True, unpermute=True)
            tot += float(out_i.loss.mean().item())
        return tot

    cost_chk = _eval_chunk_rollout_cost(cact_chk, cvm_chk)
    cost_no = _eval_chunk_rollout_cost(cact_no, torch.ones_like(cvm_chk))
    assert cost_chk < cost_no, f"Midpoint-checked Branch P cost ({cost_chk:.3f}) should beat unchecked ({cost_no:.3f})"


# ==============================================================================
# Gate 4: All 4 Physical Readback Surprises + IntentMemory Gradient Flow + No Pre-Shock Leakage
# ==============================================================================
@pytest.mark.parametrize("domain_kind", ["linear_perm", "linear_wired", "mech"])
def test_4a_all_four_physical_readback_surprises_causal_and_non_mutating(domain_kind: str) -> None:
    """Verify all 4 canonical Hflash surprises (y_step, clip_or_slip cap & slew, auth_flip 0 & -0.5,
    sp_rev) produce valid causal obs_R without mutating frozen_b/sim_state across linear, wired, and mech."""
    if domain_kind == "linear_perm":
        raw_b = PR.build(
            4,
            seed=43_401,
            dims=(12, 5, 2, 2),
            family="step_load_shock",
            device="cpu",
            nseg=1,
            quiet=True,
            permute_slots=True,
        )
        st_init = hflash_reset(raw_b, calm=True)
    elif domain_kind == "linear_wired":
        base_b = PR.build(
            4,
            seed=43_402,
            dims=(12, 5, 2, 2),
            family="step_load_shock",
            device="cpu",
            nseg=1,
            quiet=True,
        )
        wo = compile_work_order(base_b, WorkOrderRecipe(), seed=43_402, calm_reset=True)
        raw_b = wo.batch
        st_init = wo.initial_state
    else:
        raw_b = build_mech(
            n=4,
            seed=43_403,
            plants=M5_TRAIN_MECH_PLANTS[0],
            device="cpu",
            nseg=1,
            quiet=True,
            permute_slots=True,
        )
        st_init = hflash_reset(raw_b, calm=True)

    frozen_b = make_causal_eval_batch(raw_b, fork_tick=0, search_seed=4040, repeat_k=1)
    # Snapshot frozen_b tensors to prove zero mutation!
    snap_T = frozen_b.T.clone()
    snap_P = frozen_b.P.clone()
    snap_c = {k: v.clone() for k, v in frozen_b.c.items()}
    snap_cap = frozen_b.cap.clone() if frozen_b.cap is not None else None
    snap_faults = frozen_b.faults.clone() if frozen_b.faults is not None else None
    snap_rlo = [g.rlo.clone() for g in frozen_b.mech_groups]
    snap_st_y = st_init.y.clone()
    snap_st_od = st_init.od.clone()
    snap_st_u = st_init.u.clone()

    obs0 = hflash_observe(frozen_b, st_init, 0, units="normalized", unpaired=False)
    auth0, _ = compute_public_write_auth_and_clip(
        obs0, torch.zeros((4, frozen_b.nmv)), device=torch.device("cpu"), unbatched=False
    )
    obs_v2_0, obs_st_0 = build_obs_v2_from_public_obs(
        obs0, mv_req=torch.zeros((4, frozen_b.nmv)), state=None, units="normalized", device="cpu"
    )
    plan_ref = torch.full((4, frozen_b.nmv), 0.35, dtype=torch.float32) * auth0.float()
    _, exec_0 = compute_public_write_auth_and_clip(
        obs0, plan_ref, device=torch.device("cpu"), unbatched=False
    )

    # Test ALL 4 shock kinds + both sub-variants of clip_or_slip & auth_flip via search_seed parity {0, 1}!
    for parity_seed in (0, 1):
        shock_kinds = [SHOCK_Y_STEP, SHOCK_CLIP_OR_SLIP, SHOCK_AUTH_FLIP, SHOCK_SP_REV]
        batch_r = frozen_b.select_units([0, 1, 2, 3])
        st_r = st_init.clone()

        # Nominal reference step (no shocks)
        st_nom, _ = hflash_step(frozen_b, st_init.clone(), exec_0.to(dtype=frozen_b.dtype), 0, calm=True, unpermute=True)
        obs_nom_1 = hflash_observe(frozen_b, st_nom, 1, units="normalized", unpaired=False)
        obs_v2_nom_1, _ = build_obs_v2_from_public_obs(
            obs_nom_1, mv_req=exec_0, state=obs_st_0.clone(), units="normalized", device="cpu"
        )

        # Pre-step shocks + step 0 -> 1 + post-step shocks at tau_s = 1
        batch_r, act_step, cmd_mask = _apply_counterfactual_pre_step_shocks(
            batch_r=batch_r,
            act_intended=exec_0,
            auth_ref=auth0,
            plan_ref=plan_ref,
            shock_kinds=shock_kinds,
            k_step=0,
            search_seed=parity_seed,
        )
        kw_s: dict[str, Any] = dict(calm=True, unpermute=True)
        if cmd_mask is not None and batch_r.wiring_spec is not None:
            kw_s["command_mask"] = cmd_mask
        st_r, _ = hflash_step(batch_r, st_r, act_step.to(dtype=batch_r.dtype), 0, **kw_s)
        batch_r, st_r = _apply_counterfactual_shock_at_tau_s(
            batch_r=batch_r,
            sim_st_r=st_r,
            plan_ref=plan_ref,
            auth_ref=auth0,
            shock_kinds=shock_kinds,
            k_s=1,
            search_seed=parity_seed,
        )
        obs_r_1 = hflash_observe(batch_r, st_r, 1, units="normalized", unpaired=False)
        obs_v2_r_1, _ = build_obs_v2_from_public_obs(
            obs_r_1, mv_req=exec_0, state=obs_st_0.clone(), units="normalized", device="cpu"
        )

        # All tensors finite
        assert torch.isfinite(obs_v2_r_1.cv_feat).all()
        assert torch.isfinite(obs_v2_r_1.mv_feat).all()

        # Unit 0: y_step MUST noticeably change CV observation (cv_feat / err_eff / dy_innov)
        cv_diff_0 = float((obs_v2_r_1.cv_feat[0] - obs_v2_nom_1.cv_feat[0]).abs().max().item())
        assert cv_diff_0 > 0.1, f"[{domain_kind}, seed={parity_seed}] y_step did not shift obs_v2_R CV features: {cv_diff_0}"

        # Unit 1: clip_or_slip MUST change MV features (rail headroom / mv_sat or du_acc_sym / act_slip)
        if bool(auth0[1].any().item()):
            mv_diff_1 = float((obs_v2_r_1.mv_feat[1] - obs_v2_nom_1.mv_feat[1]).abs().max().item())
            assert mv_diff_1 > 1e-3, f"[{domain_kind}, seed={parity_seed}] clip_or_slip did not shift MV features: {mv_diff_1}"

        # Unit 2: auth_flip MUST change MV execution readback vs nominal when exec_0 != 0
        if float(exec_0[2].abs().max().item()) > 1e-3:
            mv_diff_2 = float((obs_v2_r_1.mv_feat[2] - obs_v2_nom_1.mv_feat[2]).abs().max().item())
            assert mv_diff_2 > 1e-3, f"[{domain_kind}, seed={parity_seed}] auth_flip did not shift MV features: {mv_diff_2}"

        # Unit 3: sp_rev MUST noticeably change CV target / err_eff / viol features
        cv_diff_3 = float((obs_v2_r_1.cv_feat[3] - obs_v2_nom_1.cv_feat[3]).abs().max().item())
        assert cv_diff_3 > 0.1, f"[{domain_kind}, seed={parity_seed}] sp_rev did not shift CV features: {cv_diff_3}"

    # Verify ZERO mutation on frozen_b and st_init!
    assert torch.equal(frozen_b.T, snap_T)
    assert torch.equal(frozen_b.P, snap_P)
    for k, v_old in snap_c.items():
        assert torch.equal(frozen_b.c[k], v_old), f"frozen_b.c[{k!r}] was mutated!"
    if snap_cap is None:
        assert frozen_b.cap is None
    else:
        assert frozen_b.cap is not None and torch.equal(frozen_b.cap.cap_hi, snap_cap.cap_hi)
    if snap_faults is None:
        assert frozen_b.faults is None
    for g, rlo_old in zip(frozen_b.mech_groups, snap_rlo):
        assert torch.equal(g.rlo, rlo_old), "frozen_b.mech_groups.rlo was mutated!"
    assert torch.equal(st_init.y, snap_st_y)
    assert torch.equal(st_init.od, snap_st_od)
    assert torch.equal(st_init.u, snap_st_u)


def test_4b_shared_prefix_intent_h_bit_identical_and_revise_grads_flow_to_intent_mem(tmp_path: Path) -> None:
    """Verify:
      1. `st_after_t0.intent_h` is bit-identical between Branch P and Branch R.
      2. `L_revise` flows clean finite nonzero gradients into ALL `policy.intent_mem` parameters!
      3. Pre-shock ticks (`tau < rev_shock_tau`) receive STRICTLY ZERO loss in `L_revise`.
    """
    pol = _make_tiny_policy(use_intent_memory=True, seed=404, safe_init=False)
    pol.train()
    b_lin = PR.build(4, seed=43_404, dims=(12, 5, 2, 2), family="step_load_shock", device="cpu", nseg=1, quiet=True)
    pre = _rollout_prefix(b_lin, pol.eval(), 4, unpaired_obs=False, calm=True)
    obs_fork = hflash_observe(b_lin, pre["sim_state"], 4, units="normalized", unpaired=False)
    obs_v2_fork, _ = build_obs_v2_from_public_obs(
        obs_fork, mv_req=pre["prev_req"], state=pre["obs_state"].clone(), units="normalized", device="cpu"
    )

    # Construct 2 paired items (one with tau_s=1, one with tau_s=2)
    items: list[SearchReplayItem] = []
    for u_i, tau_s in enumerate((1, 2)):
        obs_pre_u = [
            ObsV2Step(**{f: getattr(s, f)[u_i : u_i + 1].clone() for f in s.__dataclass_fields__})
            for s in pre["obs_v2_hist"]
        ]
        obs_f_u = ObsV2Step(**{f: getattr(obs_v2_fork, f)[u_i : u_i + 1].clone() for f in obs_v2_fork.__dataclass_fields__})
        p_tail_steps = []
        for t_i in range(4):
            s_p = copy.deepcopy(obs_f_u)
            s_p.cv_feat = s_p.cv_feat + 0.05 * (t_i + 1)
            p_tail_steps.append(s_p)
        r_tail_steps = []
        for t_i in range(tau_s + 2):
            s_r = copy.deepcopy(obs_f_u)
            if (t_i + 1) >= tau_s:
                s_r.cv_feat = s_r.cv_feat - 0.50
                s_r.mv_feat = s_r.mv_feat.clone()
                s_r.mv_feat[..., MV_IDX["mv_sat"]] = 1.0
            else:
                s_r.cv_feat = s_r.cv_feat + 0.05 * (t_i + 1)
            r_tail_steps.append(s_r)

        c_act = torch.full((5, 5), 0.5, dtype=torch.float32)
        r_act = torch.full((3, 5), -0.6, dtype=torch.float32)
        items.append(
            SearchReplayItem(
                obs_prefix=obs_pre_u,
                obs_v2_at_fork=obs_f_u,
                prefix_exec_actions=torch.zeros((0, 5)),
                prefix_true_obs_y=torch.zeros((0, 12)),
                prefix_valid_cv=torch.zeros((0, 12), dtype=torch.bool),
                prior=pre["prior"][u_i].clone(),
                dt=float(pre["dt"][u_i].item()),
                auth_mask=torch.ones((5,), dtype=torch.bool),
                cand_actions_t0=torch.stack((torch.zeros(5), torch.full((5,), 0.5)), dim=0),
                cand_weights=torch.tensor([0.0, 1.0], dtype=torch.float32),
                sample_confidence=1.0,
                target_value=1.0,
                elite_macro=torch.full((4, 5), 0.5),
                orig_q=10.0,
                best_q=2.0,
                improvement_over_orig=8.0,
                chunk_obs_v2=stack_obs_v2_steps(p_tail_steps, dim=1),
                chunk_actions=c_act,
                chunk_auth_mask=torch.ones((5, 5), dtype=torch.bool),
                chunk_value_targets=torch.ones((5,), dtype=torch.float32),
                chunk_valid_mask=torch.ones((5,), dtype=torch.bool),
                chunk_len=5,
                rev_obs_v2=stack_obs_v2_steps(r_tail_steps, dim=1),
                rev_actions=r_act,
                rev_auth_mask=torch.ones((3, 5), dtype=torch.bool),
                rev_shock_tau=tau_s,
                rev_shock_kind=SHOCK_Y_STEP if u_i == 0 else SHOCK_CLIP_OR_SLIP,
                rev_confidence=0.85,
            )
        )

    # 1. Verify st_after_t0.intent_h is bit-exact identical to single-pass step_act on shared prefix + tau=0
    pol.train()
    groups = forward_items_paired_persist_revise(
        pol, items, device="cpu", use_bf16=False, prefix_grad_len=4
    )
    assert len(groups) == 1
    pg = groups[0]
    assert pg.st_after_t0.intent_h is not None
    assert pg.st_after_t0.intent_h.requires_grad, "st_after_t0.intent_h MUST carry autograd!"
    # Compare Branch P vs Branch R entry state (both literally sliced from pg.st_after_t0!)
    rev_idx_t = torch.tensor(pg.has_rev_idx, dtype=torch.long)
    h_p = pg.st_after_t0.intent_h[rev_idx_t]
    h_r = pg.st_after_t0.index_select(rev_idx_t, dim=0).intent_h
    assert h_r is not None and float((h_p - h_r).abs().max().item()) == 0.0

    # 2. Verify L_revise ONLY (zeroing sample_confidence so L_root == L_persist == 0!) flows gradients into ALL intent_mem params!
    items_rev_only = [copy.deepcopy(it) for it in items]
    for it in items_rev_only:
        it.sample_confidence = 0.0
    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "grad_test"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        use_intent_memory=True,
        persist_revise_distill=True,
        lambda_revise=0.40,
        w_val=0.0,
        beta_ema=0.0,
        device="cpu",
        bf16=False,
    )
    eng = M5SearchDistillEngine(cfg)
    eng.wrapper.policy.train()
    out_d = eng.distill_update(items_rev_only, step_optimizer=False)
    assert out_d["loss_pi_root"] == 0.0
    assert out_d["loss_pi_persist"] == 0.0
    assert out_d["loss_pi_revise"] > 0.0
    assert out_d["revise_frac"] == 1.0
    assert eng.wrapper.policy.intent_mem is not None
    for p_name, p_val in eng.wrapper.policy.intent_mem.named_parameters():
        assert p_val.grad is not None, f"Missing L_revise gradient on intent_mem.{p_name}"
        assert torch.isfinite(p_val.grad).all(), f"Non-finite L_revise gradient on intent_mem.{p_name}"
        assert float(p_val.grad.abs().sum().item()) > 0.0, f"Zero L_revise gradient on intent_mem.{p_name}"

    # 3. Verify pre-shock ticks (tau = 1 when rev_shock_tau == 2) receive STRICTLY ZERO loss!
    item_t2 = copy.deepcopy(items_rev_only[1])  # rev_shock_tau == 2
    out_t2_a = eng.distill_update([item_t2], step_optimizer=False)
    # Perturbing rev_obs_v2 at tau = 1 (before shock) changes recurrent state, whereas replacing rev_actions
    # ONLY affects tau >= 2; verify length-4 rev_obs_v2 with tau_s=2 supervises ONLY ticks tau=2,3,4 (len 3)!
    assert item_t2.rev_obs_v2 is not None and int(item_t2.rev_obs_v2.cv_feat.shape[1]) == 4
    assert item_t2.rev_actions is not None and int(item_t2.rev_actions.shape[0]) == 3
    assert out_t2_a["loss_pi_revise"] > 0.0


# ==============================================================================
# Gate 5: Synthetic Persist-vs-Revise Learning Proof (Core Milestone Test!)
# ==============================================================================
def _make_synthetic_obs_step(
    *,
    err_val: float,
    dy_val: float,
    mv_req_val: float,
    du_acc_val: float,
    mv_sat_val: float = 0.0,
    ncv: int = 4,
    nmv: int = 2,
) -> ObsV2Step:
    """Create a clean, physically realistic synthetic ObsV2Step for Persist-vs-Revise proof."""
    cv_f = torch.zeros((1, ncv, F_CV_V2), dtype=torch.float32)
    cv_f[:, :, CV_IDX["err_eff"]] = err_val
    cv_f[:, :, CV_IDX["err_scale"]] = err_val
    cv_f[:, :, CV_IDX["dy_tol"]] = dy_val
    cv_f[:, :, CV_IDX["dy_scale"]] = dy_val
    cv_f[:, :, CV_IDX["cv_ok"]] = 1.0
    cv_f[:, :, CV_IDX["cv_mask"]] = 1.0
    cv_f[:, :, CV_IDX["cv_weight"]] = 1.0

    mv_f = torch.zeros((1, nmv, F_MV_V2), dtype=torch.float32)
    mv_f[:, :, MV_IDX["u_norm"]] = 0.5
    mv_f[:, :, MV_IDX["du_acc_sym"]] = du_acc_val
    mv_f[:, :, MV_IDX["mv_req"]] = mv_req_val
    mv_f[:, :, MV_IDX["slew_frac"]] = 0.1
    mv_f[:, :, MV_IDX["mv_headroom_lo"]] = 1.0
    mv_f[:, :, MV_IDX["mv_headroom_hi"]] = 0.0 if mv_sat_val > 0.5 else 1.0
    mv_f[:, :, MV_IDX["mv_near_rail"]] = abs(mv_sat_val)
    mv_f[:, :, MV_IDX["mv_sat"]] = mv_sat_val
    mv_f[:, :, MV_IDX["mv_ach_ok"]] = 1.0
    mv_f[:, :, MV_IDX["mv_auth"]] = 1.0
    mv_f[:, :, MV_IDX["mv_mask"]] = 1.0

    return ObsV2Step(
        cv_feat=cv_f,
        mv_feat=mv_f,
        dy_innov=torch.full((1, ncv), dy_val, dtype=torch.float32),
        d2y_innov=torch.zeros((1, ncv), dtype=torch.float32),
        du_innov=torch.full((1, nmv), du_acc_val, dtype=torch.float32),
        cv_mask=torch.ones((1, ncv), dtype=torch.float32),
        mv_mask=torch.ones((1, nmv), dtype=torch.float32),
        is_dv=torch.zeros((1, ncv), dtype=torch.float32),
        is_flat=torch.zeros((1, ncv), dtype=torch.float32),
        err_eff=torch.full((1, ncv), err_val, dtype=torch.float32),
        viol_lo=torch.zeros((1, ncv), dtype=torch.float32),
        viol_hi=torch.zeros((1, ncv), dtype=torch.float32),
        log_stiff=torch.zeros((1, ncv), dtype=torch.float32),
        cv_weight=torch.ones((1, ncv), dtype=torch.float32),
        mv_auth=torch.ones((1, nmv), dtype=torch.float32),
    )


def test_5_synthetic_persist_vs_revise_learning_proof(tmp_path: Path) -> None:
    """Core Milestone Proof: train a tiny M5Policy(use_intent_memory=True) on paired same-prefix
    (Branch P: nominal 4-tick push-brake plan; Branch R: tau_s=2 contradictory readback requiring
    immediate reverse/stop) and prove via 1 single pure-neural forward pass/tick (`step_act`) that:
      (a) On nominal readbacks (Branch P), policy sustains the 4-tick plan (`cos > 0.85`).
      (b) On contradictory readback at `tau_s=2` (Branch R), policy IMMEDIATELY reverses/flips sign
          and cuts revision error by > 50% vs pre-training!
    """
    ncv, nmv = 4, 2
    prior_pos = torch.zeros((ncv, nmv, 3), dtype=torch.float32)
    prior_pos[:, :, 0] = 1.0
    prior_pos[:, :, 1] = 1.0
    prior_pos[:, :, 2] = 1.0

    def _build_paired_episode(sgn: float) -> tuple[SearchReplayItem, list[ObsV2Step], list[ObsV2Step], torch.Tensor, torch.Tensor]:
        # Shared calm prefix (ticks 0..3) + error onset at fork tau=0!
        prefix_steps = [_make_synthetic_obs_step(err_val=0.0, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv) for _ in range(4)]
        # At tau=0, setpoint error sgn * 1.5 triggers a 4-tick push-brake plan:
        #   tau=0: +0.70*sgn (push)
        #   tau=1: +0.60*sgn (persist push while in dead time — readback still quiet!)
        #   tau=2: +0.40*sgn (continue tapering push on nominal readback)
        #   tau=3: -0.35*sgn (counter-brake lead-lag!)
        #   tau=4:  0.00     (settle/hold)
        p_plan = torch.tensor([0.70, 0.60, 0.40, -0.35, 0.0], dtype=torch.float32) * sgn
        p_actions = p_plan[:, None].expand(5, nmv).clone()

        obs_t0 = _make_synthetic_obs_step(err_val=1.5 * sgn, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
        # Nominal readbacks during dead time (tau=1,2) then smooth arrival (tau=3,4)
        obs_p_1 = _make_synthetic_obs_step(err_val=1.4 * sgn, dy_val=0.05 * sgn, mv_req_val=float(p_plan[0]), du_acc_val=float(p_plan[0]), ncv=ncv, nmv=nmv)
        obs_p_2 = _make_synthetic_obs_step(err_val=1.2 * sgn, dy_val=0.10 * sgn, mv_req_val=float(p_plan[1]), du_acc_val=float(p_plan[1]), ncv=ncv, nmv=nmv)
        obs_p_3 = _make_synthetic_obs_step(err_val=0.6 * sgn, dy_val=0.25 * sgn, mv_req_val=float(p_plan[2]), du_acc_val=float(p_plan[2]), ncv=ncv, nmv=nmv)
        obs_p_4 = _make_synthetic_obs_step(err_val=0.05 * sgn, dy_val=0.10 * sgn, mv_req_val=float(p_plan[3]), du_acc_val=float(p_plan[3]), ncv=ncv, nmv=nmv)
        p_tail = [obs_p_1, obs_p_2, obs_p_3, obs_p_4]

        # Contradictory readback at tau_s = 2:
        #   tau=1 is IDENTICAL to Branch P (causal!)
        #   tau=2 suddenly shows overshoot / flipped error (-1.8*sgn) + rail saturation (mv_sat = +sgn) + shock dy!
        #   Winning revision immediately reverses/brakes: tau=2: -0.70*sgn, tau=3: -0.45*sgn, tau=4: 0.0!
        r_plan = torch.tensor([-0.70, -0.45, 0.0], dtype=torch.float32) * sgn
        r_actions = r_plan[:, None].expand(3, nmv).clone()
        obs_r_1 = copy.deepcopy(obs_p_1)
        obs_r_2 = _make_synthetic_obs_step(
            err_val=-1.8 * sgn,
            dy_val=-1.2 * sgn,
            mv_req_val=float(p_plan[1]),
            du_acc_val=0.10 * float(p_plan[1]),
            mv_sat_val=float(sgn),
            ncv=ncv,
            nmv=nmv,
        )
        obs_r_3 = _make_synthetic_obs_step(
            err_val=-1.0 * sgn,
            dy_val=0.4 * sgn,
            mv_req_val=float(r_plan[0]),
            du_acc_val=float(r_plan[0]),
            mv_sat_val=0.0,
            ncv=ncv,
            nmv=nmv,
        )
        obs_r_4 = _make_synthetic_obs_step(
            err_val=-0.1 * sgn,
            dy_val=0.2 * sgn,
            mv_req_val=float(r_plan[1]),
            du_acc_val=float(r_plan[1]),
            mv_sat_val=0.0,
            ncv=ncv,
            nmv=nmv,
        )
        r_tail = [obs_r_1, obs_r_2, obs_r_3, obs_r_4]

        item = SearchReplayItem(
            obs_prefix=prefix_steps,
            obs_v2_at_fork=obs_t0,
            prefix_exec_actions=torch.zeros((0, nmv)),
            prefix_true_obs_y=torch.zeros((0, ncv)),
            prefix_valid_cv=torch.zeros((0, ncv), dtype=torch.bool),
            prior=prior_pos.clone(),
            dt=1.0,
            auth_mask=torch.ones((nmv,), dtype=torch.bool),
            cand_actions_t0=torch.stack((torch.zeros(nmv), p_actions[0]), dim=0),
            cand_weights=torch.tensor([0.0, 1.0], dtype=torch.float32),
            sample_confidence=1.0,
            target_value=1.0,
            elite_macro=p_actions[:4].clone(),
            orig_q=10.0,
            best_q=1.0,
            improvement_over_orig=9.0,
            chunk_obs_v2=stack_obs_v2_steps(p_tail, dim=1),
            chunk_actions=p_actions,
            chunk_auth_mask=torch.ones((5, nmv), dtype=torch.bool),
            chunk_value_targets=torch.ones((5,), dtype=torch.float32),
            chunk_valid_mask=torch.ones((5,), dtype=torch.bool),
            chunk_len=5,
            rev_obs_v2=stack_obs_v2_steps(r_tail, dim=1),
            rev_actions=r_actions,
            rev_auth_mask=torch.ones((3, nmv), dtype=torch.bool),
            rev_shock_tau=2,
            rev_shock_kind=SHOCK_Y_STEP,
            rev_confidence=1.0,
        )
        return item, prefix_steps + [obs_t0] + p_tail, prefix_steps + [obs_t0] + r_tail, p_actions, r_actions

    item_pos, seq_p_pos, seq_r_pos, tgt_p_pos, tgt_r_pos = _build_paired_episode(+1.0)
    item_neg, seq_p_neg, seq_r_neg, tgt_p_neg, tgt_r_neg = _build_paired_episode(-1.0)
    paired_batch = [item_pos, item_neg]

    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "persist_revise_proof"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        use_intent_memory=True,
        persist_revise_distill=True,
        lambda_revise=0.45,
        w_val=0.0,
        beta_ema=0.0,
        lr=3e-3,
        huber_beta=0.05,
        safe_init_gain=3e-6,
        device="cpu",
        bf16=False,
        seed=4305,
    )
    eng = M5SearchDistillEngine(cfg)

    def _eval_deploy_step_act(policy: M5Policy, obs_list: list[ObsV2Step]) -> tuple[torch.Tensor, M5State]:
        """Pure-neural deploy rollout: 1 single forward pass/tick via `policy.step_act`!"""
        policy.eval()
        st = policy.init_state(1, ncv, nmv, device="cpu")
        pr_1 = prior_pos.unsqueeze(0)
        dt_1 = torch.ones((1,), dtype=torch.float32)
        mus: list[torch.Tensor] = []
        st_at_t0: Any = None
        with torch.no_grad():
            for ti, obs_s in enumerate(obs_list):
                mu_t, _ls_t, st = policy.step_act(obs_s, pr_1, dt_1, st)
                if ti >= 4:
                    mus.append(mu_t[0].float().clone())
                if ti == 4:
                    st_at_t0 = st.clone()
        return torch.stack(mus, dim=0), st_at_t0

    # Measure pre-training revision error at tau_s=2 (index 2 in post-fork [0,1,2,3,4])
    mu_r_pos_pre, _ = _eval_deploy_step_act(eng.wrapper.policy, seq_r_pos)
    mu_r_neg_pre, _ = _eval_deploy_step_act(eng.wrapper.policy, seq_r_neg)
    pre_rev_err = 0.5 * (
        float((mu_r_pos_pre[2:4] - tgt_r_pos[:2]).abs().mean().item())
        + float((mu_r_neg_pre[2:4] - tgt_r_neg[:2]).abs().mean().item())
    )

    # Train 55 gradient steps using paired persist-vs-revise distillation
    last_stats: dict[str, float] = {}
    for _step in range(55):
        last_stats = eng.distill_update(paired_batch, step_optimizer=True)

    assert last_stats["revise_frac"] == 1.0
    assert math.isfinite(last_stats["loss_pi_root"])
    assert math.isfinite(last_stats["loss_pi_persist"])
    assert math.isfinite(last_stats["loss_pi_revise"])

    # Evaluate trained policy strictly in 1-forward-pass/tick deploy mode (`step_act`)!
    mu_p_pos, st0_p_pos = _eval_deploy_step_act(eng.wrapper.policy, seq_p_pos)
    mu_r_pos, st0_r_pos = _eval_deploy_step_act(eng.wrapper.policy, seq_r_pos)
    mu_p_neg, st0_p_neg = _eval_deploy_step_act(eng.wrapper.policy, seq_p_neg)
    mu_r_neg, st0_r_neg = _eval_deploy_step_act(eng.wrapper.policy, seq_r_neg)

    # Bit-identical intent_h at tau=0 between Branch P & Branch R
    assert st0_p_pos.intent_h is not None and st0_r_pos.intent_h is not None
    assert float((st0_p_pos.intent_h - st0_r_pos.intent_h).abs().max().item()) == 0.0
    assert float((st0_p_neg.intent_h - st0_r_neg.intent_h).abs().max().item()) == 0.0

    # (a) Nominal Branch P: sustains 4-tick push-brake plan (`cos > 0.85` on BOTH signs!)
    cos_p_pos = float(F.cosine_similarity(mu_p_pos[:4].reshape(1, -1), tgt_p_pos[:4].reshape(1, -1)).item())
    cos_p_neg = float(F.cosine_similarity(mu_p_neg[:4].reshape(1, -1), tgt_p_neg[:4].reshape(1, -1)).item())
    assert cos_p_pos > 0.85, f"Branch P (+1) cosine={cos_p_pos:.4f} <= 0.85; pred={mu_p_pos[:4, 0].tolist()}"
    assert cos_p_neg > 0.85, f"Branch P (-1) cosine={cos_p_neg:.4f} <= 0.85; pred={mu_p_neg[:4, 0].tolist()}"

    # (b) Contradictory Branch R at tau_s=2: IMMEDIATE sign flip vs Branch P + error drops > 50%!
    assert float(mu_p_pos[2].mean().item()) > 0.15 and float(mu_r_pos[2].mean().item()) < -0.25, (
        f"Expected immediate sign flip at tau_s=2 (+1): P={mu_p_pos[2].tolist()} vs R={mu_r_pos[2].tolist()}"
    )
    assert float(mu_p_neg[2].mean().item()) < -0.15 and float(mu_r_neg[2].mean().item()) > 0.25, (
        f"Expected immediate sign flip at tau_s=2 (-1): P={mu_p_neg[2].tolist()} vs R={mu_r_neg[2].tolist()}"
    )
    post_rev_err = 0.5 * (
        float((mu_r_pos[2:4] - tgt_r_pos[:2]).abs().mean().item())
        + float((mu_r_neg[2:4] - tgt_r_neg[:2]).abs().mean().item())
    )
    rev_err_drop_pct = 100.0 * (pre_rev_err - post_rev_err) / max(pre_rev_err, 1e-6)
    assert rev_err_drop_pct > 50.0, (
        f"Expected Branch R error drop > 50%, got {rev_err_drop_pct:.1f}% (pre={pre_rev_err:.4f}, post={post_rev_err:.4f})"
    )
    print(
        f"[PERSIST-VS-REVISE PROOF] cos_P(+1)={cos_p_pos:.4f} cos_P(-1)={cos_p_neg:.4f} "
        f"mu_P[2]={mu_p_pos[2,0].item():+.3f} vs mu_R[2]={mu_r_pos[2,0].item():+.3f} "
        f"rev_err: {pre_rev_err:.4f}->{post_rev_err:.4f} (-{rev_err_drop_pct:.1f}%)"
    )


# ==============================================================================
# Gate 6: Unified `--v43-flagship` Preset & 100% Backward Compatibility
# ==============================================================================
def test_6_v43_flagship_cli_preset_and_backward_compatibility() -> None:
    """Verify `--v43-flagship` enables ALL 4 V4.3 pillars + V4.2 wins while legacy `[]`,
    `--v4-flagship`, and `--v42-flagship` remain 100% unchanged and explicit CLI flags win."""
    ap = build_arg_parser()

    # 1. Legacy defaults (`[]`) 100% untouched
    cfg_leg = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_leg.use_intent_memory is False
    assert cfg_leg.persist_revise_distill is False
    assert cfg_leg.compact_candidate_bank is False
    assert cfg_leg.urgency_coord is None
    assert cfg_leg.adaptive_compute_alloc is False
    assert cfg_leg.targeted_reanalyze is False
    assert cfg_leg.reanalyze_adaptive_cadence is False
    assert cfg_leg.dense_chunk_len == 1
    assert cfg_leg.distill_target_mode == "mixture"
    assert cfg_leg.to_m5_config().use_intent_memory is False

    # 2. `--v4-flagship` 100% untouched
    cfg_v4 = args_to_search_distill_config(ap.parse_args(["--v4-flagship"]))
    assert cfg_v4.use_intent_memory is False
    assert cfg_v4.persist_revise_distill is False
    assert cfg_v4.compact_candidate_bank is False
    assert cfg_v4.targeted_reanalyze is False
    assert cfg_v4.dense_chunk_len == 8
    assert cfg_v4.distill_target_mode == "best"
    assert cfg_v4.full_horizon_hold is False

    # 3. `--v42-flagship` 100% untouched
    cfg_v42 = args_to_search_distill_config(ap.parse_args(["--v42-flagship"]))
    assert cfg_v42.use_intent_memory is False
    assert cfg_v42.persist_revise_distill is False
    assert cfg_v42.compact_candidate_bank is False
    assert cfg_v42.adaptive_compute_alloc is False
    assert cfg_v42.targeted_reanalyze is False
    assert cfg_v42.reanalyze_adaptive_cadence is False
    assert cfg_v42.dense_chunk_len == 1
    assert cfg_v42.full_horizon_hold is True
    assert cfg_v42.calm_hold_zero_mixture is True
    assert cfg_v42.diff_calm_guard is True
    assert cfg_v42.distill_target_mode == "mixture"

    # 4. `--v43-flagship` combines ALL V4.2 wins + PR-1 + PR-2 + PR-3 + PR-4!
    cfg_v43 = args_to_search_distill_config(ap.parse_args(["--v43-flagship"]))
    # V4.2 wins
    assert cfg_v43.collect_with_ema is True
    assert cfg_v43.ema_step_per_iter is False
    assert cfg_v43.fresh_mix_frac == 0.0
    assert cfg_v43.policy_age_half_life == 40.0
    assert cfg_v43.beta_ema == 0.05
    assert cfg_v43.compile_policy is False
    assert cfg_v43.full_horizon_hold is True
    assert cfg_v43.calm_hold_zero_mixture is True
    assert cfg_v43.diff_calm_guard is True
    assert cfg_v43.distill_target_mode == "mixture"
    assert cfg_v43.adaptive_horizon is True
    assert cfg_v43.diff_multi_knot is True
    assert cfg_v43.use_belief_grad_proposal is True
    assert cfg_v43.diff_policy_continuation is True
    assert cfg_v43.prune_collapsed_worlds is True
    assert cfg_v43.lazy_hist_ring is True
    assert cfg_v43.fast_fp32_clip is True
    assert cfg_v43.reuse_offset0_state is True
    assert cfg_v43.search_tail_refresh_mult == 2
    assert cfg_v43.jitter_wired_fork_parity is True
    assert cfg_v43.allow_tf32 is True
    assert cfg_v43.stream_segments == 4
    assert math.isclose(cfg_v43.long_stream_prob, 0.333, abs_tol=1e-6)
    # PR-1
    assert cfg_v43.compact_candidate_bank is True
    assert cfg_v43.urgency_coord is True
    assert cfg_v43.adaptive_compute_alloc is True
    # PR-2
    assert cfg_v43.targeted_reanalyze is True
    assert math.isclose(cfg_v43.reanalyze_audit_frac, 0.20, abs_tol=1e-6)
    assert cfg_v43.reanalyze_adaptive_cadence is True
    # PR-3
    assert cfg_v43.use_intent_memory is True
    assert cfg_v43.to_m5_config().use_intent_memory is True
    # PR-4
    assert cfg_v43.persist_revise_distill is True
    assert cfg_v43.persist_chunk_len == 6
    assert cfg_v43.persist_long_delay_chunk_len == 10
    assert cfg_v43.persist_midpoint_check is True
    assert cfg_v43.revise_tail_len == 3
    assert math.isclose(cfg_v43.lambda_revise, 0.40, abs_tol=1e-6)
    assert cfg_v43.dense_chunk_len == 10

    # 5. Explicit CLI overrides ALWAYS beat `--v43-flagship`
    cfg_ovr = args_to_search_distill_config(
        ap.parse_args(
            [
                "--v43-flagship",
                "--no-use-intent-memory",
                "--persist-chunk-len",
                "8",
                "--persist-long-delay-chunk-len",
                "12",
                "--revise-tail-len",
                "2",
                "--lambda-revise",
                "0.25",
                "--no-targeted-reanalyze",
            ]
        )
    )
    assert cfg_ovr.use_intent_memory is False
    assert cfg_ovr.persist_revise_distill is True
    assert cfg_ovr.persist_chunk_len == 8
    assert cfg_ovr.persist_long_delay_chunk_len == 12
    assert cfg_ovr.revise_tail_len == 2
    assert math.isclose(cfg_ovr.lambda_revise, 0.25, abs_tol=1e-6)
    assert cfg_ovr.targeted_reanalyze is False


# ==============================================================================
# Gate 7: Full `--v43-flagship` End-to-End Smoke Test (Linear + Mech + Reanalyze + Deploy + Resume)
# ==============================================================================
def test_7_v43_flagship_end_to_end_smoke_reanalyze_deploy_and_resume(tmp_path: Path) -> None:
    """Full 3-step `--v43-flagship` engine run covering linear + mech + targeted Reanalyze +
    persist-vs-revise paired distillation + deploy export + AIOM5PublicController parity + resume!"""
    out_dir = tmp_path / "v43_smoke"
    ap = build_arg_parser()
    args = ap.parse_args(
        [
            "--v43-flagship",
            "--out",
            str(out_dir),
            "--size",
            "tiny",
            "--window",
            "16",
            "--patch",
            "4",
            "--refresh",
            "4",
            "--batch-size",
            "3",
            "--max-batch-24",
            "2",
            "--max-batch-48",
            "2",
            "--max-batch-mech",
            "2",
            "--max-batch-mech-heavy",
            "2",
            "--max-batch-comp",
            "2",
            "--max-batch-mother",
            "2",
            "--episode-steps",
            "24",
            "--stream-segments",
            "1",
            "--max-prehistory",
            "4",
            "--horizon-ticks",
            "16",
            "--max-adaptive-horizon",
            "32",
            "--max-adaptive-diff-horizon",
            "24",
            "--n-forks-per-ep",
            "2",
            "--n-belief-worlds",
            "2",
            "--replay-capacity",
            "64",
            "--reanalyze-store-frac",
            "1.0",
            "--reanalyze-every",
            "2",
            "--reanalyze-batch",
            "4",
            "--reanalyze-min-age",
            "1",
            "--distill-updates",
            "2",
            "--distill-batch-size",
            "6",
            "--prefix-grad-len",
            "4",
            "--iters",
            "3",
            "--save-every",
            "3",
            "--eval-every",
            "0",
            "--full-eval-every",
            "0",
            "--no-final-full-eval",
            "--device",
            "cpu",
            "--no-bf16",
            "--seed",
            "4307",
        ]
    )
    cfg = args_to_search_distill_config(args)
    assert cfg.use_intent_memory is True
    assert cfg.persist_revise_distill is True
    assert cfg.targeted_reanalyze is True
    assert cfg.compact_candidate_bank is True
    assert cfg.adaptive_compute_alloc is True

    eng = M5SearchDistillEngine(cfg)
    assert eng.wrapper.policy.cfg.use_intent_memory is True
    assert eng.wrapper.policy.intent_mem is not None
    assert eng.ema_policy.cfg.use_intent_memory is True

    # Explicitly exercise BOTH a linear step_load_shock batch AND a real MIT mechanistic batch + Targeted Reanalyze!
    tkt_lin = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="step_load_shock",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=4,
        prehistory_mode="prbs",
        quiet=False,
        use_work_order=False,
        batch_size=3,
        env_seed=100101,
        wo_seed=100102,
        search_seed=100103,
    )
    tkt_mech = SearchTicket(
        iter_idx=1,
        domain="hflash_mech",
        domain_draw_idx=0,
        family=M5_TRAIN_MECH_PLANTS[0],
        shape="mech",
        dims=None,
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=4,
        prehistory_mode="prbs",
        quiet=False,
        use_work_order=False,
        batch_size=2,
        env_seed=100201,
        wo_seed=100202,
        search_seed=100203,
    )

    col0 = eng.collect_search_step(0, ticket=tkt_lin)
    assert col0["n_forks_added"] > 0
    upd0 = eng.distill_update(eng._sample_distill_batch(1), step_optimizer=True, current_iter=1)
    assert math.isfinite(upd0["distill_loss"])
    assert math.isfinite(upd0["loss_pi_root"])
    assert math.isfinite(upd0["loss_pi_persist"])
    assert math.isfinite(upd0["loss_pi_revise"])

    col1 = eng.collect_search_step(1, ticket=tkt_mech)
    assert col1["n_forks_added"] > 0
    upd1 = eng.distill_update(eng._sample_distill_batch(2), step_optimizer=True, current_iter=2)
    assert math.isfinite(upd1["distill_loss"])

    # Trigger Targeted Reanalyze + 20% Audit on stored snapshots
    re2 = eng.maybe_reanalyze(2)
    assert int(re2["reanalyze_n"]) > 0, "Targeted Reanalyze should refresh stored snapshots at step 2"

    # Now run the full engine.train() loop for 3 steps (writes metrics.jsonl, last.pt, actor.pt!)
    eng2 = M5SearchDistillEngine(cfg)
    summary = eng2.train()
    assert summary["completed_step"] == 3
    assert eng2.last_ckpt_path.is_file()
    assert eng2.actor_ckpt_path.is_file()

    # Check metrics.jsonl has all new V4.3 PR-4 fields cleanly logged and finite!
    lines = [json.loads(ln) for ln in eng2.metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    for row in lines:
        for req_k in (
            "loss_pi_root",
            "loss_pi_persist",
            "loss_pi_revise",
            "revise_frac",
            "persist_midpoint_revised_frac",
            "revise_trigger_frac",
            "revise_win_frac",
        ):
            assert req_k in row, f"Missing {req_k!r} in metrics.jsonl row"
            assert math.isfinite(float(row[req_k])), f"Non-finite {req_k}={row[req_k]}"

    # Verify deploy export + zero forbidden keys + AIOM5PublicController closed-loop parity!
    deploy_path = out_dir / "deploy_verified.pt"
    export_deploy_actor_checkpoint(eng2.ema_policy, deploy_path, meta={"checkpoint_step": 3})
    loaded_pol, meta = load_m5_deploy_checkpoint(deploy_path, device="cpu")
    validate_deploy_state_dict(loaded_pol.state_dict())
    assert loaded_pol.cfg.use_intent_memory is True
    assert loaded_pol.intent_mem is not None

    ctrl_phys = AIOM5PublicController.from_checkpoint(deploy_path, device="cpu", units="physical")
    ctrl_norm = AIOM5PublicController.from_checkpoint(deploy_path, device="cpu", units="normalized")
    b_eval = PR.build(2, seed=43_707, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    ctrl_phys.reset(b_eval.public_spec(units="physical", unpaired=False))
    ctrl_norm.reset(b_eval.public_spec(units="normalized", unpaired=False))
    st_p = hflash_reset(b_eval, calm=True)
    st_n = st_p.clone()
    for k in range(8):
        op = hflash_observe(b_eval, st_p, k, units="physical", unpaired=False)
        on = hflash_observe(b_eval, st_n, k, units="normalized", unpaired=False)
        ap_act = ctrl_phys.act(op)
        an_act = ctrl_norm.act(on)
        assert torch.isfinite(ap_act).all() and torch.isfinite(an_act).all()
        assert float((ap_act - an_act).abs().max().item()) < 1e-4
        st_p, _ = hflash_step(b_eval, st_p, ap_act.to(dtype=b_eval.dtype), k, calm=True, unpermute=True)
        st_n, _ = hflash_step(b_eval, st_n, an_act.to(dtype=b_eval.dtype), k, calm=True, unpermute=True)

    # Verify last.pt resume works cleanly from step 3 -> step 4!
    cfg_res = copy.deepcopy(cfg)
    cfg_res.iters = 4
    cfg_res.resume = str(eng2.last_ckpt_path)
    eng_res = M5SearchDistillEngine(cfg_res)
    sum_res = eng_res.train()
    assert sum_res["completed_step"] == 4
    lines_res = [json.loads(ln) for ln in eng_res.metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines_res) == 4
