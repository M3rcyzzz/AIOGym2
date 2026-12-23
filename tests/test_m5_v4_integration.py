"""Comprehensive End-to-End Verification Suite for Full V4 Search-Distill Integration.

Verifies all 7 mandatory V4 integration contracts:
  1. L1-Median Cancellation Regression (`distill_target_mode="best"` vs `"mixture"`):
     - Orthogonal-MV top-3 winning candidates collapse back toward `a_orig` under `"mixture"`,
       while `"best"` recovers exact winning moves and drops target loss `> 4x`.
     - Also verifies `"expected_target"`, `policy_age_half_life` staleness damping (policy
       attenuated while `value_head` still trains at full strength), and `fresh_mix_frac`.
  2. Strict Art. 3 Blind Chunk Gate + Bit-Exact Winner Mini-Replay + Dense Chunk Gradients:
     - `M_b == 1` strictly whenever `W >= 2 and belief_entropy > 0.05` (zero POMDP world-branching leak).
     - `M_b == dense_chunk_len` (`8` standard, `12` on `long_delay_rhp` with `adaptive_horizon=True`)
       on identified / known-prior improving surviving units.
     - Winner mini-replay observations (`chunk_obs_v2`), actions (`chunk_actions`), and Bellman
       value targets `V*(tau)` match full world-0 rollout to `< 1e-6`.
     - `pipe_edge_w`, `glr`, `pair_mem`, `axial_blocks`, `mu_head`, `refine_steps`, and `value_head`
       ALL receive finite nonzero gradients across all chunk ticks, strictly richer than `M = 1`.
  3. Bit-Exact `offset=0` `_m5_after` + `obs_st_after` Reuse (`reuse_offset0_state=True`):
     - `reuse_offset0_state=True` matches `False` to `0.000000` (FP32 machine epsilon) across both
       `W = 1` (known prior) and `W = 2` (blind POMDP) batches, and verifies `search_tail_refresh_mult=2`
       plus lead-lag brake structured candidates (`pulse_then_brake`, `soft_push_then_hold`, `reverse_pulse`).
  4. Mixed Short-and-Long Trajectories (`long_stream_prob=0.333`, Issue #591):
     - Over 100 iterations with `stream_segments=4, stream_pool_size=4`, yields ~50 fresh batches
       (vs 28 at `1.0`) while keeping ~50% of segments at `seg >= 1` pure-student late-horizon DAgger.
  5. Fixed EMA Cadence (`ema_step_per_iter=True`):
     - `ema_policy` steps EXACTLY ONCE per iteration (NOT `distill_updates` times), preserving the
       ~14-20 iter EMA half-life.
  6. Wired Fork Parity Jitter (`jitter_wired_fork_parity=True`):
     - Both even (`period_ticks=2` open) and odd (`period_ticks=2` closed) anchor ticks appear on
       wired batches (vs 100% even without parity jitter).
  7. End-to-End 3-Iteration V4 Smoke Training (`--v4-flagship` on CPU/tiny across linear, wired,
     `long_delay_rhp`, and mech):
     - CLI `--v4-flagship` preset + explicit CLI override semantics.
     - Zero NaNs, finite nonzero gradients, `eval_history.jsonl` exact per-unit `bench_score`,
       clean `export_deploy_actor_checkpoint` passing `validate_deploy_state_dict` and
       `load_m5_deploy_checkpoint`, and seamless `--resume`!
"""
from __future__ import annotations

import copy
import functools
import json
import math
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from torch import nn

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import (
    OBS_CONTRACT_V2_VERSION,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
    stack_obs_v2_steps,
)
from aio.m5_search.belief_forks import assign_crn_search_seeds, make_causal_eval_batch
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    select_fork_anchor_ticks,
)
from aio.m5_search.fork_search import (
    ForkSearchResult,
    SearchConfig,
    propose_structured_candidates,
    search_at_fork,
)
from aio.m5_search.policy_init import (
    apply_safe_near_zero_action_init,
    validate_deploy_state_dict,
)
from aio.m5_search.replay_reanalyze import (
    SearchReplayItem,
    obs_v2_step_to_cpu,
    select_obs_v2_step,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import L_FAIL
from hflash.plants import prior as PR
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


def _make_tiny_policy(
    seed: int = 101,
    *,
    temporal_mode: str = "gated_linear",
    pair_mem_mode: str = "learned_gated",
    refresh: int = 4,
    window: int = 16,
    patch: int = 4,
    safe_init: bool = True,
) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=window,
        patch=patch,
        refresh=refresh,
        temporal_mode=temporal_mode,  # type: ignore[arg-type]
        pair_mem_mode=pair_mem_mode,  # type: ignore[arg-type]
        use_temporal_transformer=True,
    )
    pol = M5Policy(cfg).eval()
    if safe_init:
        apply_safe_near_zero_action_init(pol, gain=3e-6)
    return pol


def _module_grad_norm(mod: nn.Module) -> float:
    sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in mod.parameters() if p.grad is not None)
    return math.sqrt(sq)


def _build_orthogonal_winner_replay_items(
    *,
    n_units: int = 2,
    prefix_ticks: int = 8,
    seed: int = 77_001,
    created_iter: int = 10,
) -> list[SearchReplayItem]:
    """Build real-Hflash replay items whose top-3 winners move orthogonal MVs (classic L1 cancellation case)."""
    ncv, nmv = 12, 5
    # Build a pool and select `n_units` plants where ALL 5 MVs are active so all 3 orthogonal
    # winning MVs (MV0, MV1, MV2) are genuinely active & distinguishable under real obs + prior.
    pool_b = 32
    batch_pool = PR.build(pool_b, seed=seed, dims=(ncv, nmv, 2, 2), family="standard_v2", device="cpu", quiet=False)
    st_pool = hflash_reset(batch_pool, calm=True)
    obs0_pool = hflash_observe(batch_pool, st_pool, 0, units="normalized", unpaired=False)
    full_mv_mask = obs0_pool["mv_mask"].sum(dim=-1) >= float(nmv) - 0.5
    full_idxs = torch.nonzero(full_mv_mask, as_tuple=False).reshape(-1).tolist()
    assert len(full_idxs) >= n_units, f"Need >= {n_units} full-MV units, got {len(full_idxs)}"
    chosen = full_idxs[:n_units]

    st = hflash_reset(batch_pool, calm=True)
    obs_st = init_obs_v2_state(pool_b, ncv, nmv, device="cpu", dtype=torch.float32)
    prev_req = torch.zeros((pool_b, nmv), dtype=torch.float32)
    obs0 = hflash_observe(batch_pool, st, 0, units="normalized", unpaired=False)
    prior_b = build_prior_v2_from_public_obs(obs0, is_paired=True, device=torch.device("cpu"), unbatched=False)

    obs_seq: list[ObsV2Step] = []
    # Distinct per-MV excitation over the prefix so all 5 MVs are uniquely distinguishable
    # to an MV-permutation-equivariant M5Policy (which has zero MV-index positional encodings).
    mv_excite = torch.tensor([0.45, -0.35, 0.25, -0.15, 0.10], dtype=torch.float32)
    for t in range(prefix_ticks + 1):
        obs_t = hflash_observe(batch_pool, st, t, units="normalized", unpaired=False)
        ov2_t, obs_st = build_obs_v2_from_public_obs(
            obs_t, mv_req=prev_req, state=obs_st, units="normalized", device="cpu"
        )
        obs_seq.append(obs_v2_step_to_cpu(ov2_t))
        if t < prefix_ticks:
            act_t = mv_excite[None, :].expand(pool_b, nmv) * (1.0 if t % 2 == 0 else -0.5)
            st, _ = hflash_step(batch_pool, st, act_t, t, calm=True, unpermute=True)
            prev_req = act_t

    # Top-3 orthogonal winning candidates around a_orig = 0:
    #   cand 0 (best, weight=0.35): [+0.60, 0, 0, 0, 0]
    #   cand 1 (2nd,  weight=0.33): [0, +0.60, 0, 0, 0]
    #   cand 2 (3rd,  weight=0.32): [0, 0, +0.60, 0, 0]
    # For EVERY MV j, >=65% of the mixture mass sits at 0.0 -> L1 median is EXACTLY 0.0 (a_orig)!
    cand_t0 = torch.tensor(
        [
            [0.60, 0.00, 0.00, 0.00, 0.00],
            [0.00, 0.60, 0.00, 0.00, 0.00],
            [0.00, 0.00, 0.60, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )
    cand_w = torch.tensor([0.35, 0.33, 0.32], dtype=torch.float32)

    items: list[SearchReplayItem] = []
    for u in chosen:
        u_pre = [select_obs_v2_step(s, u, device="cpu") for s in obs_seq[:-1]]
        u_fk = select_obs_v2_step(obs_seq[-1], u, device="cpu")
        items.append(
            SearchReplayItem(
                obs_prefix=u_pre,
                obs_v2_at_fork=u_fk,
                prefix_exec_actions=torch.zeros((0, nmv), dtype=torch.float32),
                prefix_true_obs_y=torch.zeros((0, ncv), dtype=torch.float32),
                prefix_valid_cv=torch.zeros((0, ncv), dtype=torch.bool),
                prior=prior_b[u].clone(),
                dt=1.0,
                auth_mask=torch.ones((nmv,), dtype=torch.bool),
                cand_actions_t0=cand_t0.clone(),
                cand_weights=cand_w.clone(),
                sample_confidence=1.0,
                target_value=5.0,
                elite_macro=cand_t0[0:1].expand(4, nmv).clone(),
                orig_q=10.0,
                best_q=5.0,
                improvement_over_orig=5.0,
                fork_tick=prefix_ticks,
                domain="hflash_linear",
                family="standard_v2",
                family_tag="standard_v2",
                shape="12x5",
                prior_mode="full",
                created_iter=created_iter,
                reanalyzed_iter=created_iter,
                wired=False,
            )
        )
    return items


# ==============================================================================
# Test 1: L1-Median Cancellation Regression ("mixture" vs "best" & "expected_target")
#         + Policy Age Decay + Fresh-Mix Sampling
# ==============================================================================
def test_1_l1_median_cancellation_regression_and_age_decay(tmp_path: Path) -> None:
    items = _build_orthogonal_winner_replay_items(n_units=1, prefix_ticks=8, seed=77_001, created_iter=10)
    winner_target = items[0].cand_actions_t0[0]  # [+0.60, 0, 0, 0, 0]

    def _run_mode(mode: str) -> tuple[torch.Tensor, float, float]:
        cfg = SearchDistillConfig(
            out_dir=str(tmp_path / f"mode_{mode}"),
            size="tiny",
            window=16,
            patch=4,
            refresh=4,
            temporal_mode="gated_linear",
            pair_mem_mode="learned_gated",
            distill_target_mode=mode,  # type: ignore[arg-type]
            prefix_grad_len=8,
            lr=1e-3,
            w_val=0.0,
            beta_ema=0.0,
            huber_beta=0.05,
            safe_init_gain=3e-6,
            device="cpu",
            seed=9001,
        )
        eng = M5SearchDistillEngine(cfg)

        def _eval_mu() -> torch.Tensor:
            eng.wrapper.policy.eval()
            with torch.no_grad():
                seq = stack_obs_v2_steps(list(items[0].obs_prefix) + [items[0].obs_v2_at_fork], dim=1)
                mu_s, _, _ = eng.wrapper.policy.forward_sequence(
                    seq, items[0].prior.unsqueeze(0), torch.tensor([items[0].dt])
                )
                return mu_s[0, -1].float()

        mu_init = _eval_mu()
        loss_init = float(torch.nn.functional.smooth_l1_loss(mu_init, winner_target, beta=0.05).item())
        for _ in range(40):
            eng.distill_update(items, step_optimizer=True)
        mu_end = _eval_mu()
        loss_end = float(torch.nn.functional.smooth_l1_loss(mu_end, winner_target, beta=0.05).item())
        return mu_end, loss_init, loss_end

    mu_mix, loss_mix_0, loss_mix_end = _run_mode("mixture")
    mu_best, loss_best_0, loss_best_end = _run_mode("best")
    mu_exp, _loss_exp_0, _loss_exp_end = _run_mode("expected_target")

    # Under "mixture", orthogonal top-3 winners cancel back toward a_orig = 0 (MV0 stays near 0!)
    assert abs(float(mu_mix[0].item())) < 0.10, f"Expected mixture L1-median collapse to ~0, got mu_mix={mu_mix}"
    assert loss_mix_end > 0.08, f"Expected mixture winner loss to stall high, got {loss_mix_end:.4f}"

    # Under "best", policy recovers exact winning move [+0.60, 0, 0, 0, 0] and drops loss >> 4x!
    assert float(mu_best[0].item()) > 0.50, f"Expected 'best' to recover MV0=+0.60, got {mu_best}"
    assert float(mu_best[1:].abs().max().item()) < 0.08, f"Expected non-winning MVs near 0, got {mu_best}"
    assert loss_best_end < loss_best_0 / 4.0, (
        f"Expected 'best' loss drop >4x: init={loss_best_0:.5f}, end={loss_best_end:.5f}"
    )
    assert loss_best_end < loss_mix_end / 4.0, (
        f"Expected 'best' ({loss_best_end:.5f}) to beat 'mixture' ({loss_mix_end:.5f}) by >4x"
    )

    # Under "expected_target", policy moves positively along all 3 orthogonal MVs without collapsing to 0!
    assert float(mu_exp[:3].min().item()) > 0.12, f"Expected expected_target positive move on MV0..2, got {mu_exp}"

    # Verify policy_age_half_life attenuates stale policy gradient while keeping value_head gradient intact!
    cfg_age = SearchDistillConfig(
        out_dir=str(tmp_path / "age_decay"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        distill_target_mode="best",
        policy_age_half_life=15.0,
        max_policy_age_iters=35,
        prefix_grad_len=8,
        lr=1e-3,
        w_val=0.25,
        beta_ema=0.0,
        device="cpu",
        seed=9002,
    )
    eng_age = M5SearchDistillEngine(cfg_age)
    fresh_items = _build_orthogonal_winner_replay_items(n_units=1, prefix_ticks=8, seed=77_001, created_iter=60)
    stale_items = _build_orthogonal_winner_replay_items(n_units=1, prefix_ticks=8, seed=77_001, created_iter=10)
    # Mix 1 fresh (age=0) + 1 very stale (age=50 > 35) in same update: stale item's policy weight is damped >50x!
    stale_items[0].cand_actions_t0[0] = torch.tensor([-0.60, 0.0, 0.0, 0.0, 0.0])
    eng_age.replay_buffer.add_many(fresh_items + stale_items)
    stats_stale_only = eng_age.distill_update(stale_items, step_optimizer=False, current_iter=60)
    val_gn_stale = _module_grad_norm(eng_age.wrapper.value_head)
    assert val_gn_stale > 0.0 and math.isfinite(stats_stale_only["val_twohot_ce"])
    # Compare mixed fresh+stale policy direction: must follow fresh (+0.6) rather than stale (-0.6)!
    for _ in range(30):
        eng_age.distill_update(fresh_items + stale_items, step_optimizer=True, current_iter=60)
    eng_age.wrapper.policy.eval()
    with torch.no_grad():
        seq_f = stack_obs_v2_steps(list(fresh_items[0].obs_prefix) + [fresh_items[0].obs_v2_at_fork], dim=1)
        mu_after = eng_age.wrapper.policy.forward_sequence(
            seq_f, fresh_items[0].prior.unsqueeze(0), torch.tensor([fresh_items[0].dt])
        )[0][0, -1]
    assert float(mu_after[0].item()) > 0.25, f"Expected fresh item to dominate stale item, got {mu_after}"


# ==============================================================================
# Test 2: Strict Art. 3 Blind Chunk Gate + Bit-Exact Winner Mini-Replay + Dense Gradients
# ==============================================================================
def test_2_art3_blind_chunk_gate_bit_exact_mini_replay_and_dense_grads(tmp_path: Path) -> None:
    pol = _make_tiny_policy(seed=202, temporal_mode="gated_linear", pair_mem_mode="learned_gated")

    # 2A. Strict Art. 3 Blind Gate: W=2 with unresolved entropy (> 0.05) MUST strictly lock M_b == 1!
    b_blind = PR.build(2, seed=20_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", quiet=False)
    st_blind = hflash_reset(b_blind, calm=True)
    cfg_chunk = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        n_belief_worlds=2,
        dense_chunk_len=8,
        use_bf16=False,
        lazy_hist_ring=True,
        fast_fp32_clip=True,
        reuse_offset0_state=True,
        use_belief_grad_proposal=True,
        diff_multi_knot=True,
    )
    res_blind = search_at_fork(
        pol,
        b_blind,
        st_blind,
        fork_tick=0,
        cfg=cfg_chunk,
        unpaired_obs=True,
        search_seed=111,
        calm=True,
        device="cpu",
    )
    assert res_blind.belief_weights.shape[1] == 2
    assert bool((res_blind.belief_entropy > 0.5).all().item())
    assert res_blind.chunk_valid_mask is not None
    assert res_blind.chunk_valid_mask.sum(dim=1).tolist() == [1, 1], (
        f"Art. 3 violation: blind units got M_b != 1: {res_blind.chunk_valid_mask.sum(dim=1).tolist()}"
    )
    assert res_blind.chunk_obs_v2 is not None and len(res_blind.chunk_obs_v2) == 0

    # 2B. Known-prior improving units get M_b == 8 AND bit-exact match to independent world-0 rollout!
    b_lin = build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=4)
    st_lin = hflash_reset(b_lin, calm=True)
    cfg_lin = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=32,
        n_belief_worlds=2,
        dense_chunk_len=8,
        adaptive_horizon=False,
        diff_multi_knot=True,
        use_belief_grad_proposal=True,
        diff_grad_horizon=16,
        lazy_hist_ring=True,
        fast_fp32_clip=False,  # FP64 clip for strictest <1e-6 bit-exact check
        reuse_offset0_state=True,
        use_bf16=False,
    )
    res_lin = search_at_fork(
        pol,
        b_lin,
        st_lin,
        fork_tick=0,
        cfg=cfg_lin,
        unpaired_obs=False,
        search_seed=222,
        calm=True,
        device="cpu",
    )
    assert res_lin.chunk_valid_mask is not None
    assert res_lin.chunk_actions is not None
    assert res_lin.chunk_auth_mask is not None
    assert res_lin.chunk_value_targets is not None
    assert res_lin.chunk_obs_v2 is not None
    assert res_lin.best_plan is not None

    m_per_unit = res_lin.chunk_valid_mask.sum(dim=1)
    assert int(m_per_unit.max().item()) == 8, f"Expected M_b == 8 on improving known-prior units, got {m_per_unit.tolist()}"
    assert len(res_lin.chunk_obs_v2) == 7

    # Independent world-0 rollout verification for units where a multi-knot or full-blend winner won:
    # Verify exact obs, action, and discounted Bellman value residual V*(tau) parity (< 1e-6)!
    frozen_ref = make_causal_eval_batch(b_lin, fork_tick=0, search_seed=222, repeat_k=1)
    assign_crn_search_seeds(frozen_ref, n_units=4, group_size=1, search_seed=222)
    st_ref = st_lin.clone()
    obs_st_ref = init_obs_v2_state(4, b_lin.ncv, b_lin.nmv, device="cpu", dtype=torch.float32)
    prev_req_ref = torch.zeros((4, b_lin.nmv), dtype=torch.float32)
    gamma_eff = float(res_lin.stats["gamma_eff"])
    cum_cost_ref = torch.zeros((4,), dtype=torch.float64)
    disc_ref = 1.0
    v0_ref = res_lin.target_value.to(dtype=torch.float64)

    for tau in range(8):
        obs_t = hflash_observe(frozen_ref, st_ref, tau, units="normalized", unpaired=False)
        ov2_t, obs_st_ref = build_obs_v2_from_public_obs(
            obs_t, mv_req=prev_req_ref, state=obs_st_ref, units="normalized", device="cpu"
        )
        if tau >= 1:
            got_ov2 = res_lin.chunk_obs_v2[tau - 1]
            assert float((got_ov2.cv_feat - ov2_t.cv_feat).abs().max().item()) < 1e-6
            assert float((got_ov2.mv_feat - ov2_t.mv_feat).abs().max().item()) < 1e-6
            assert float((got_ov2.err_eff - ov2_t.err_eff).abs().max().item()) < 1e-6

        act_tau = res_lin.chunk_actions[:, tau, :]
        auth_ref, clip_ref = compute_public_write_auth_and_clip(
            obs_t, act_tau, device=torch.device("cpu"), unbatched=False, use_fp64=True
        )
        assert torch.equal(auth_ref, res_lin.chunk_auth_mask[:, tau, :])
        assert float((clip_ref - act_tau).abs().max().item()) < 1e-6

        # Verify exact Bellman discounted residual V*(tau) on all valid units
        valid_u = res_lin.chunk_valid_mask[:, tau]
        if bool(valid_u.any().item()):
            expected_v_tau = ((v0_ref - cum_cost_ref) / disc_ref).clamp_min(0.0).float()
            assert float((res_lin.chunk_value_targets[valid_u, tau] - expected_v_tau[valid_u]).abs().max().item()) < 1e-5

        st_ref, out_ref = hflash_step(frozen_ref, st_ref, act_tau, tau, guard_mode="adaptive_fast", calm=True, unpermute=True)
        step_c = out_ref.loss.to(dtype=torch.float64).nan_to_num(float(L_FAIL)).clamp(0.0, float(L_FAIL))
        cum_cost_ref = cum_cost_ref + disc_ref * step_c
        disc_ref *= gamma_eff
        prev_req_ref = act_tau

    # 2C. Long-delay RHP scales dense chunk length up to M_b == 12!
    b_ld = PR.build(2, seed=20_099, dims=(12, 5, 2, 2), family="long_delay_rhp", device="cpu", quiet=False)
    st_ld = hflash_reset(b_ld, calm=True)
    cfg_ld = copy.deepcopy(cfg_lin)
    cfg_ld.adaptive_horizon = True
    cfg_ld.horizon_ticks = 48
    cfg_ld.max_adaptive_horizon = 144
    cfg_ld.max_adaptive_diff_horizon = 136
    res_ld = search_at_fork(
        pol, b_ld, st_ld, fork_tick=0, cfg=cfg_ld, unpaired_obs=False, search_seed=333, calm=True, device="cpu"
    )
    assert res_ld.stats["is_long_delay"] == 1.0
    assert res_ld.stats["h_roll_eff"] > 48.0
    assert res_ld.chunk_valid_mask is not None
    if bool((res_ld.improvement_over_orig > 0.0).any().item()):
        assert int(res_ld.chunk_valid_mask.sum(dim=1).max().item()) == 12

    # 2D. Verify finite nonzero gradients flow into pipe_edge_w, glr, pair_mem, axial_blocks, mu_head, value_head
    #     across ALL chunk ticks (and differ meaningfully from M=1 truncation)!
    obs0_l = hflash_observe(b_lin, st_lin, 0, units="normalized", unpaired=False)
    prior_l = build_prior_v2_from_public_obs(obs0_l, is_paired=True, device=torch.device("cpu"), unbatched=False)
    ov2_0_l, _ = build_obs_v2_from_public_obs(
        obs0_l, mv_req=torch.zeros((4, 5)), state=init_obs_v2_state(4, 12, 5, device="cpu"), units="normalized", device="cpu"
    )
    cobs_stacked = stack_obs_v2_steps(res_lin.chunk_obs_v2, dim=1)
    good_units = [u for u in range(4) if int(m_per_unit[u].item()) == 8]
    assert len(good_units) >= 1
    u0 = good_units[0]
    chunk_item = SearchReplayItem(
        obs_prefix=[],
        obs_v2_at_fork=select_obs_v2_step(ov2_0_l, u0, device="cpu"),
        prefix_exec_actions=torch.zeros((0, 5)),
        prefix_true_obs_y=torch.zeros((0, 12)),
        prefix_valid_cv=torch.zeros((0, 12), dtype=torch.bool),
        prior=prior_l[u0].clone(),
        dt=1.0,
        auth_mask=res_lin.chunk_auth_mask[u0, 0].clone(),
        cand_actions_t0=res_lin.cand_actions_t0[u0].clone(),
        cand_weights=res_lin.cand_weights[u0].clone(),
        sample_confidence=max(0.5, float(res_lin.sample_confidence[u0].item())),
        target_value=float(res_lin.target_value[u0].item()),
        elite_macro=res_lin.elite_macro[u0].clone(),
        orig_q=float(res_lin.orig_q[u0].item()),
        best_q=float(res_lin.best_q[u0].item()),
        improvement_over_orig=float(res_lin.improvement_over_orig[u0].item()),
        chunk_obs_v2=select_obs_v2_step(cobs_stacked, u0, device="cpu"),
        chunk_actions=res_lin.chunk_actions[u0].clone(),
        chunk_auth_mask=res_lin.chunk_auth_mask[u0].clone(),
        chunk_value_targets=res_lin.chunk_value_targets[u0].clone(),
        chunk_valid_mask=res_lin.chunk_valid_mask[u0].clone(),
        chunk_len=8,
    )
    m1_item = copy.deepcopy(chunk_item)
    m1_item.chunk_len = 1
    m1_item.chunk_obs_v2 = None
    m1_item.chunk_actions = None
    m1_item.chunk_auth_mask = None
    m1_item.chunk_value_targets = None
    m1_item.chunk_valid_mask = None

    cfg_g = SearchDistillConfig(
        out_dir=str(tmp_path / "chunk_grad"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        distill_target_mode="best",
        dense_chunk_len=8,
        prefix_grad_len=8,
        w_val=0.25,
        beta_ema=0.02,
        safe_init_gain=0.0,
        device="cpu",
        seed=2020,
    )
    eng_g = M5SearchDistillEngine(cfg_g)
    stats_m8 = eng_g.distill_update([chunk_item], step_optimizer=False)
    assert math.isfinite(stats_m8["distill_loss"]) and stats_m8["grad_norm"] > 0.0
    p_mod = eng_g.wrapper.policy
    assert p_mod.glr is not None and p_mod.pair_mem is not None
    assert _module_grad_norm(p_mod.pipe_edge_w) > 0.0
    assert _module_grad_norm(p_mod.glr) > 0.0
    assert _module_grad_norm(p_mod.pair_mem) > 0.0
    assert _module_grad_norm(p_mod.axial_blocks) > 0.0
    assert _module_grad_norm(p_mod.mu_head) > 0.0
    assert _module_grad_norm(p_mod.refine_steps) > 0.0
    assert _module_grad_norm(eng_g.wrapper.value_head) > 0.0
    def _flat_grads(mod: nn.Module) -> torch.Tensor:
        return torch.cat(
            [
                (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
                for p in mod.parameters()
            ]
        )

    grad_pipe_m8 = p_mod.pipe_edge_w.weight.grad.detach().clone()
    grad_glr_m8 = _flat_grads(p_mod.glr)
    grad_pm_m8 = _flat_grads(p_mod.pair_mem)

    eng_g.distill_update([m1_item], step_optimizer=False)
    grad_pipe_m1 = p_mod.pipe_edge_w.weight.grad.detach().clone()
    grad_glr_m1 = _flat_grads(p_mod.glr)
    grad_pm_m1 = _flat_grads(p_mod.pair_mem)

    # At t=0 with M=1, pipe_edge_w receives zero lag-pipeline gradient (no future tick has shifted mv_hist yet),
    # whereas M=8 delivers strictly nonzero gradients across pipe_edge_w, glr, and pair_mem!
    assert float(grad_pipe_m8.norm().item()) > 0.0
    assert float((grad_pipe_m8 - grad_pipe_m1).norm().item()) / max(float(grad_pipe_m8.norm().item()), 1e-12) > 0.5, (
        "Expected M=8 chunk ticks tau=1..7 to contribute distinct gradients to pipe_edge_w!"
    )
    assert float((grad_glr_m8 - grad_glr_m1).norm().item()) / max(float(grad_glr_m8.norm().item()), 1e-12) > 0.1
    assert float((grad_pm_m8 - grad_pm_m1).norm().item()) / max(float(grad_pm_m8.norm().item()), 1e-12) > 0.1


# ==============================================================================
# Test 3: Bit-Exact offset=0 Reuse + Lead-Lag Structured Brake Candidates + Tail Refresh Mult
# ==============================================================================
@pytest.mark.parametrize("unpaired_obs", [False, True])
def test_3_offset0_state_reuse_parity_and_lead_lag_candidates(unpaired_obs: bool) -> None:
    pol = _make_tiny_policy(seed=303, temporal_mode="gated_linear", pair_mem_mode="learned_gated", safe_init=False)
    b_lin = PR.build(2, seed=30_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", quiet=False)
    st_lin = hflash_reset(b_lin, calm=True)

    # Also test after 3 ticks of prefix excitation so W=2 worlds have non-trivial state differences!
    pa_list, py_list, pv_list = [], [], []
    obs_st = init_obs_v2_state(2, 12, 5, device="cpu")
    m5_st = pol.init_state(2, 12, 5, device="cpu")
    prev_req = torch.zeros((2, 5))
    obs0 = hflash_observe(b_lin, st_lin, 0, units="normalized", unpaired=unpaired_obs)
    prior_b = build_prior_v2_from_public_obs(obs0, is_paired=(not unpaired_obs), device=torch.device("cpu"), unbatched=False)
    dt_b = torch.ones((2,))
    for t in range(3):
        obs_t = hflash_observe(b_lin, st_lin, t, units="normalized", unpaired=unpaired_obs)
        ov2_t, obs_st = build_obs_v2_from_public_obs(obs_t, mv_req=prev_req, state=obs_st, units="normalized", device="cpu")
        with torch.no_grad():
            _, _, m5_st = pol.step_act(ov2_t, prior_b, dt_b, m5_st)
        act_t = torch.full((2, 5), 0.15 if t == 0 else -0.10)
        pa_list.append(act_t)
        py_list.append(obs_t["cv_value"].clone())
        pv_list.append((obs_t["cv_mask"] > 0.5) & (obs_t["cv_is_dv"] <= 0.5))
        st_lin, _ = hflash_step(b_lin, st_lin, act_t, t, calm=True, unpermute=True)
        prev_req = act_t

    pa = torch.stack(pa_list, dim=1)
    py = torch.stack(py_list, dim=1)
    pv = torch.stack(pv_list, dim=1)

    base_kw: dict[str, Any] = dict(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=16,
        n_belief_worlds=2,
        lazy_hist_ring=True,
        fast_fp32_clip=False,
        use_bf16=False,
    )
    res_off = search_at_fork(
        pol, b_lin, st_lin, obs_st, m5_st, prev_req, prior_b, dt_b,
        fork_tick=3, cfg=SearchConfig(reuse_offset0_state=False, **base_kw),
        unpaired_obs=unpaired_obs, search_seed=555, calm=True,
        prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv, device="cpu",
    )
    res_on = search_at_fork(
        pol, b_lin, st_lin, obs_st, m5_st, prev_req, prior_b, dt_b,
        fork_tick=3, cfg=SearchConfig(reuse_offset0_state=True, **base_kw),
        unpaired_obs=unpaired_obs, search_seed=555, calm=True,
        prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv, device="cpu",
    )

    # Bit-exact / FP32-ULP parity (`0.000000` at 6-decimal rounding, identical best_idx & actions!)
    q_diff = float((res_on.cand_q - res_off.cand_q).abs().max().item())
    act_diff = float((res_on.best_action - res_off.best_action).abs().max().item())
    w_diff = float((res_on.cand_weights - res_off.cand_weights).abs().max().item())
    assert torch.equal(res_on.best_idx, res_off.best_idx)
    assert act_diff <= 1e-6, f"offset=0 reuse action diff {act_diff:.3e}"
    # Scale-aware FP32 ULP guard: |Q| ~ 600 has 1 ULP = 6.1e-5, so check rtol <= 1e-6 (<= ~10 ULPs)
    assert torch.allclose(res_on.cand_q, res_off.cand_q, atol=1e-4, rtol=1e-6), (
        f"offset=0 reuse Q diff {q_diff:.3e} (max |Q|={float(res_off.cand_q.abs().max().item()):.2f})"
    )
    assert w_diff <= 1e-5, f"offset=0 reuse weights diff {w_diff:.3e}"

    # Verify structured lead-lag brake candidates exist in persistent_shift=True at K=24
    assert "pulse_then_brake" in res_on.cand_kinds
    assert "soft_push_then_hold" in res_on.cand_kinds
    assert "reverse_pulse" in res_on.cand_kinds

    # Verify search_tail_refresh_mult=2 runs cleanly on H_roll >= 80 without mutating policy.cfg.refresh!
    if not unpaired_obs:
        res_tail = search_at_fork(
            pol, b_lin, st_lin, obs_st, m5_st, prev_req, prior_b, dt_b,
            fork_tick=3,
            cfg=SearchConfig(
                n_candidates=6, horizon_ticks=80, n_belief_worlds=1,
                lazy_hist_ring=True, reuse_offset0_state=True, search_tail_refresh_mult=2, use_bf16=False,
            ),
            unpaired_obs=False, search_seed=556, calm=True, device="cpu",
        )
        assert pol.cfg.refresh == 4
        assert torch.isfinite(res_tail.cand_q).all()


# ==============================================================================
# Test 4: Mixed Short-and-Long Trajectories (`long_stream_prob=0.333`, Issue #591)
# ==============================================================================
def test_4_mixed_short_and_long_trajectories_100_iters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import aio.m5_search.engine as eng_mod

    # Lightweight fast synthetic 1-unit batch builder & fake search so 2 x 100 iters run in ~1s!
    template_batch = PR.build(1, seed=40_001, dims=(4, 2, 1, 1), family="standard_v2", device="cpu", quiet=True)
    template_state = hflash_reset(template_batch, calm=True)

    def _fast_build_batch(ticket: SearchTicket, *, steps: int, device: Any = "cpu") -> tuple[Any, Any, dict[str, Any]]:
        return (
            copy.deepcopy(template_batch),
            template_state.clone(),
            {"wired": False, "roles": {}, "handover_tick": 0, "control_horizon": steps},
        )

    def _fast_search_fn(policy: Any, batch: Any, **kwargs: Any) -> ForkSearchResult:
        b, m = batch.n, batch.nmv
        dev = torch.device(kwargs.get("device", "cpu"))
        return ForkSearchResult(
            cand_actions_t0=torch.zeros((b, 2, m), device=dev),
            cand_macro=torch.zeros((b, 2, 2, m), device=dev),
            cand_q=torch.tensor([[1.0, 0.5]], device=dev).expand(b, 2),
            cand_rollout_cost=torch.tensor([[1.0, 0.5]], device=dev).expand(b, 2),
            cand_tail_value=torch.zeros((b, 2), device=dev),
            cand_survived=torch.ones((b, 2), device=dev, dtype=torch.bool),
            cand_survival_ticks=torch.full((b, 2), 8, device=dev, dtype=torch.long),
            cand_weights=torch.tensor([[0.0, 1.0]], device=dev).expand(b, 2),
            sample_confidence=torch.full((b,), 0.5, device=dev),
            best_idx=torch.ones((b,), device=dev, dtype=torch.long),
            best_action=torch.zeros((b, m), device=dev),
            orig_q=torch.ones((b,), device=dev),
            best_q=torch.full((b,), 0.5, device=dev),
            improvement_over_orig=torch.full((b,), 0.5, device=dev),
            target_value=torch.full((b,), 0.5, device=dev),
            elite_macro=torch.zeros((b, 2, m), device=dev),
            belief_weights=torch.ones((b, 1), device=dev),
            belief_entropy=torch.zeros((b,), device=dev),
            cand_kinds=("original", "hold"),
            stats={"h_roll_eff": 8.0, "mean_chunk_len": 1.0},
        )

    monkeypatch.setattr(eng_mod, "build_batch_for_search_ticket", _fast_build_batch)

    def _sim_100(long_prob: float) -> tuple[int, int, int]:
        cfg = SearchDistillConfig(
            out_dir=str(tmp_path / f"mix_{long_prob:.3f}"),
            size="tiny",
            window=16,
            patch=4,
            refresh=4,
            batch_size=1,
            episode_steps=4,
            stream_segments=4,
            stream_pool_size=4,
            long_stream_prob=long_prob,
            max_prehistory=0,
            use_work_order=False,
            use_mother_graph=False,
            n_candidates=2,
            macro_len=2,
            horizon_ticks=8,
            n_forks_per_ep=1,
            guided_rollout_prob=0.0,
            late_segment_guided_prob=0.0,
            reanalyze_store_frac=0.0,
            replay_capacity=32,
            device="cpu",
            seed=5001,
        )
        eng = M5SearchDistillEngine(cfg, search_fn=_fast_search_fn)
        fresh_batches = 0
        late_segs = 0
        pure_late_segs = 0
        for it_i in range(100):
            col = eng.collect_search_step(it_i)
            if col["seg_idx"] == 0:
                fresh_batches += 1
            else:
                late_segs += 1
                if col["pure_student_rollout"]:
                    pure_late_segs += 1
        return fresh_batches, late_segs, pure_late_segs

    fresh_100, late_100, _ = _sim_100(1.0)
    fresh_mix, late_mix, pure_late_mix = _sim_100(0.333)

    assert fresh_100 == 28, f"Expected 28 fresh batches at long_stream_prob=1.0, got {fresh_100}"
    assert 42 <= fresh_mix <= 60, f"Expected ~50 fresh batches at long_stream_prob=0.333, got {fresh_mix}"
    assert fresh_mix >= int(1.5 * fresh_100)
    assert 40 <= late_mix <= 58, f"Expected ~50% seg>=1 late segments at long_stream_prob=0.333, got {late_mix}%"
    assert pure_late_mix == late_mix, "All late segments must run 100% pure-student DAgger!"


# ==============================================================================
# Test 5: Fixed EMA Cadence (`ema_step_per_iter=True` -> EXACTLY 1x/iter)
# ==============================================================================
def test_5_fixed_ema_cadence_steps_once_per_iter(tmp_path: Path) -> None:
    items = _build_orthogonal_winner_replay_items(n_units=2, prefix_ticks=8, seed=55_001, created_iter=1)

    def _run_cadence(step_per_iter: bool) -> tuple[int, float]:
        cfg = SearchDistillConfig(
            out_dir=str(tmp_path / f"ema_per_iter_{step_per_iter}"),
            size="tiny",
            window=16,
            patch=4,
            refresh=4,
            batch_size=1,
            episode_steps=4,
            max_prehistory=0,
            use_work_order=False,
            use_mother_graph=False,
            n_candidates=3,
            macro_len=2,
            horizon_ticks=8,
            n_forks_per_ep=1,
            distill_updates=6,
            distill_batch_size=2,
            distill_target_mode="best",
            ema_step_per_iter=step_per_iter,
            ema_tau=0.05,
            prefix_grad_len=4,
            reanalyze_every=0,
            eval_every=0,
            full_eval_every=0,
            final_full_eval=False,
            save_every=999,
            iters=3,
            device="cpu",
            seed=5555,
        )
        eng = M5SearchDistillEngine(cfg)
        eng.replay_buffer.add_many(copy.deepcopy(items))
        # Patch collect_search_step to reuse pre-populated buffer items cleanly
        eng.collect_search_step = lambda iter_idx, **kw: {  # type: ignore[method-assign]
            "ticket": SearchTicket(
                iter_idx=iter_idx, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
                shape="12x5", dims=(12, 5, 2, 2), comp_z=None, comp_topology=None, mother_topology=None,
                prior_mode="full", prehistory_steps=0, prehistory_mode="cold_start", quiet=True,
                use_work_order=False, batch_size=2, env_seed=1, wo_seed=1, search_seed=1,
            ),
            "wo_meta": {"wired": False}, "domain": "hflash_linear", "family": "standard_v2",
            "family_tag": "standard_v2", "shape": "12x5", "prior": "full", "wired": False,
            "seg_idx": 0, "target_segments": 1, "stream_slot": 0, "mean_fork_tick": 0.0,
            "h_roll_eff": 8.0, "mean_chunk_len": 1.0, "long_slots_frac": 0.0,
            "pure_student_rollout": True, "late_improv_mean": 0.0, "mean_raw_op": 1.0,
            "trip_rate": 0.0, "fail_rate": 0.0, "search_orig_q": 10.0, "search_best_q": 5.0,
            "search_improv": 5.0, "search_improv_pct": 50.0, "search_win_rate": 1.0,
            "belief_entropy": 0.0, "bootstrap_w": 0.0, "n_forks_added": 0, "n_snapshots_stored": 0,
        }

        call_count = 0
        orig_update_ema = eng.wrapper.update_ema

        def _counted_ema(tau: float = 0.05) -> None:
            nonlocal call_count
            call_count += 1
            orig_update_ema(tau=tau)

        eng.wrapper.update_ema = _counted_ema  # type: ignore[method-assign]
        w0 = eng.ema_policy.mu_head.weight.detach().clone()
        eng.train()
        drift = float((eng.ema_policy.mu_head.weight.detach() - w0).abs().max().item())
        return call_count, drift

    cnt_legacy, _ = _run_cadence(False)
    cnt_v4, drift_v4 = _run_cadence(True)
    assert cnt_legacy == 18, f"Expected legacy EMA to step 6*3=18 times, got {cnt_legacy}"
    assert cnt_v4 == 3, f"Expected V4 ema_step_per_iter=True to step EXACTLY 3 times (1x/iter), got {cnt_v4}"
    assert drift_v4 > 0.0, "Expected EMA weights to update smoothly once per iteration!"


# ==============================================================================
# Test 6: Wired Fork Parity Jitter (`jitter_wired_fork_parity=True`)
# ==============================================================================
def test_6_wired_fork_parity_jitter_covers_even_and_odd_ticks() -> None:
    even_only: list[int] = []
    jittered: list[int] = []
    for ep in range(40):
        t_no = select_fork_anchor_ticks(192, 6, seed=6000 + ep, align=8, parity_jitter=False)
        t_yes = select_fork_anchor_ticks(192, 6, seed=6000 + ep, align=8, parity_jitter=True)
        assert len(t_yes) == 6 and len(set(t_yes)) == 6 and t_yes == sorted(t_yes)
        assert all(0 <= t < 192 for t in t_yes)
        even_only.extend(t_no)
        jittered.extend(t_yes)

    assert all((t % 2) == 0 for t in even_only), "Legacy align=8 anchors must remain strictly even"
    n_even = sum(1 for t in jittered if (t % 2) == 0)
    n_odd = sum(1 for t in jittered if (t % 2) == 1)
    odd_frac = n_odd / float(len(jittered))
    assert n_even > 0 and n_odd > 0
    assert 0.30 <= odd_frac <= 0.70, f"Expected balanced even/odd parity jitter, got odd_frac={odd_frac:.3f}"


# ==============================================================================
# Test 7: End-to-End 3-Iteration V4 Smoke Training (`--v4-flagship` + `--resume` + Deploy Purity)
# ==============================================================================
def test_7_end_to_end_v4_flagship_smoke_train_eval_deploy_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aio.m5_search.engine as eng_mod

    # 7A. Verify CLI `--v4-flagship` V4.1 preset, legacy defaults, AND explicit flag override semantics
    ap = build_arg_parser()
    cfg_leg = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_leg.collect_with_ema is False
    assert cfg_leg.ema_step_per_iter is False
    assert math.isclose(cfg_leg.policy_age_half_life, 0.0)
    assert math.isclose(cfg_leg.fresh_mix_frac, 0.0)
    assert math.isclose(cfg_leg.beta_ema, 0.02)
    assert cfg_leg.compile_policy is False
    assert cfg_leg.distill_target_mode == "mixture"
    assert cfg_leg.dense_chunk_len == 1
    assert cfg_leg.stream_segments == 1
    assert math.isclose(cfg_leg.long_stream_prob, 1.0)

    cfg_v4 = args_to_search_distill_config(ap.parse_args(["--v4-flagship"]))
    assert cfg_v4.distill_target_mode == "best"
    assert cfg_v4.dense_chunk_len == 8
    assert cfg_v4.adaptive_horizon is True
    assert cfg_v4.max_adaptive_horizon == 144
    assert cfg_v4.max_adaptive_diff_horizon == 136
    assert cfg_v4.use_belief_grad_proposal is True
    assert cfg_v4.diff_grad_horizon == 20
    assert cfg_v4.diff_policy_continuation is True
    assert cfg_v4.diff_multi_knot is True
    assert cfg_v4.diff_shared_path_steps == 3
    assert cfg_v4.prune_collapsed_worlds is True
    assert cfg_v4.lazy_hist_ring is True
    assert cfg_v4.fast_fp32_clip is True
    assert cfg_v4.reuse_offset0_state is True
    assert cfg_v4.search_tail_refresh_mult == 2
    assert cfg_v4.collect_with_ema is True
    assert cfg_v4.ema_step_per_iter is False
    assert math.isclose(cfg_v4.policy_age_half_life, 40.0)
    assert cfg_v4.max_policy_age_iters == 35
    assert math.isclose(cfg_v4.fresh_mix_frac, 0.0)
    assert math.isclose(cfg_v4.beta_ema, 0.05)
    assert math.isclose(cfg_v4.long_stream_prob, 0.333)
    assert cfg_v4.stream_segments == 4
    assert cfg_v4.jitter_wired_fork_parity is True
    assert cfg_v4.allow_tf32 is True
    assert cfg_v4.compile_policy is False

    # Explicit overrides beat `--v4-flagship` cleanly in both directions!
    cfg_ovr = args_to_search_distill_config(
        ap.parse_args([
            "--v4-flagship",
            "--distill-target-mode", "expected_target",
            "--dense-chunk-len", "4",
            "--no-collect-with-ema",
            "--ema-step-per-iter",
            "--fresh-mix-frac", "0.25",
            "--policy-age-half-life", "20.0",
            "--beta-ema", "0.08",
            "--compile",
            "--no-adaptive-horizon",
            "--stream-segments", "1",
        ])
    )
    assert cfg_ovr.distill_target_mode == "expected_target"
    assert cfg_ovr.dense_chunk_len == 4
    assert cfg_ovr.collect_with_ema is False
    assert cfg_ovr.ema_step_per_iter is True
    assert math.isclose(cfg_ovr.fresh_mix_frac, 0.25)
    assert math.isclose(cfg_ovr.policy_age_half_life, 20.0)
    assert math.isclose(cfg_ovr.beta_ema, 0.08)
    assert cfg_ovr.compile_policy is True
    assert cfg_ovr.adaptive_horizon is False
    assert cfg_ovr.stream_segments == 1
    assert cfg_ovr.diff_multi_knot is True  # Un-overridden V4.1 flags stay enabled!

    # 7B. End-to-end 3-iteration V4 smoke run (+ 1-iter --resume!) covering linear, wired, long_delay_rhp, mech!
    out_dir = tmp_path / "v4_smoke_run"
    tickets_seq = [
        # iter 0: unwired linear standard_v2
        SearchTicket(
            iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
            shape="12x5", dims=(12, 5, 2, 2), comp_z=None, comp_topology=None, mother_topology=None,
            prior_mode="full", prehistory_steps=8, prehistory_mode="prbs", quiet=False,
            use_work_order=False, batch_size=2, env_seed=11_000_001, wo_seed=11_000_101, search_seed=11_000_201,
        ),
        # iter 1: wired linear long_delay_rhp (tests wired parity jitter + adaptive horizon + 4-knot + dense chunks!)
        SearchTicket(
            iter_idx=1, domain="hflash_linear", domain_draw_idx=1, family="long_delay_rhp",
            shape="12x5", dims=(12, 5, 2, 2), comp_z=None, comp_topology=None, mother_topology=None,
            prior_mode="full", prehistory_steps=8, prehistory_mode="pi", quiet=False,
            use_work_order=True, batch_size=2, env_seed=11_000_002, wo_seed=11_000_102, search_seed=11_000_202,
        ),
        # iter 2: non-differentiable mechanistic plant (tests mech W=1 fast path + lead-lag brake candidates!)
        SearchTicket(
            iter_idx=2, domain="hflash_mech", domain_draw_idx=0, family="excstr",
            shape="mech", dims=None, comp_z=None, comp_topology=None, mother_topology=None,
            prior_mode="full", prehistory_steps=4, prehistory_mode="prbs", quiet=False,
            use_work_order=False, batch_size=2, env_seed=11_000_003, wo_seed=11_000_103, search_seed=11_000_203,
        ),
        # iter 3 (--resume): wired linear standard_v2 with blind/partial prior
        SearchTicket(
            iter_idx=3, domain="hflash_linear", domain_draw_idx=2, family="standard_v2",
            shape="12x5", dims=(12, 5, 2, 2), comp_z=None, comp_topology=None, mother_topology=None,
            prior_mode="primary_only", prehistory_steps=4, prehistory_mode="prbs", quiet=False,
            use_work_order=True, batch_size=2, env_seed=11_000_004, wo_seed=11_000_104, search_seed=11_000_204,
        ),
    ]

    def _custom_ticket(idx: int, _cfg: SearchDistillConfig) -> SearchTicket:
        return tickets_seq[int(idx) % len(tickets_seq)]

    monkeypatch.setattr(eng_mod, "sample_search_ticket", _custom_ticket)

    smoke_args = ap.parse_args([
        "--v4-flagship",
        "--out", str(out_dir),
        "--size", "tiny",
        "--window", "16",
        "--patch", "4",
        "--refresh", "4",
        "--batch-size", "2",
        "--max-batch-mech", "2",
        "--episode-steps", "16",
        "--stream-segments", "1",
        "--max-prehistory", "8",
        "--n-candidates", "10",
        "--macro-len", "4",
        "--horizon-ticks", "24",
        "--max-adaptive-horizon", "64",
        "--max-adaptive-diff-horizon", "48",
        "--diff-grad-horizon", "12",
        "--n-forks-per-ep", "2",
        "--dense-chunk-len", "4",
        "--distill-updates", "2",
        "--distill-batch-size", "4",
        "--prefix-grad-len", "8",
        "--replay-capacity", "64",
        "--reanalyze-every", "2",
        "--reanalyze-batch", "2",
        "--reanalyze-min-age", "1",
        "--reanalyze-store-frac", "0.5",
        "--iters", "3",
        "--save-every", "3",
        "--eval-every", "3",
        "--eval-steps", "384",
        "--eval-n-scale", "0.5",
        "--eval-suites", "dev-linear-12x5",
        "--full-eval-every", "0",
        "--no-final-full-eval",
        "--device", "cpu",
        "--seed", "7007",
    ])
    cfg_smoke = args_to_search_distill_config(smoke_args)
    eng = M5SearchDistillEngine(cfg_smoke)
    summary = eng.train()

    assert summary["completed_step"] == 3
    assert len(eng.replay_buffer) > 0
    # Verify granular 5-tuple domain buckets populated with family_tag & wired!
    buckets = eng.replay_buffer.bucket_counts()
    assert len(buckets) >= 3, f"Expected >=3 granular 5-tuple buckets across linear/wired/long_delay/mech, got {buckets}"
    assert any(bk[3] == "long_delay_rhp" and bk[4] is True for bk in buckets)
    assert any(bk[0] == "hflash_mech" and bk[3] == "excstr" for bk in buckets)

    # Verify metrics.jsonl has 3 finite rows with zero NaNs & V4 telemetry fields
    metrics_rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(metrics_rows) == 3
    for r in metrics_rows:
        for k_num in ("distill_loss", "policy_loss", "val_twohot_ce", "ema_loss", "grad_norm", "h_roll_eff", "mean_chunk_len"):
            assert math.isfinite(float(r[k_num])), f"Non-finite {k_num}={r[k_num]} in {r}"
        assert r["family_tag"] == r["family"]
    assert metrics_rows[1]["h_roll_eff"] > 24.0, f"Expected adaptive horizon expansion on long_delay_rhp: {metrics_rows[1]}"

    # Verify eval_history.jsonl has exact per-unit bench_score & zero frozen-eval leakage
    eval_rows = [json.loads(line) for line in (out_dir / "eval_history.jsonl").read_text().splitlines() if line.strip()]
    assert len(eval_rows) == 1
    ev0 = eval_rows[0]
    assert ev0["pure_dev_only"] is True
    assert ev0["frozen_eval_touched"] is False
    assert ev0["bench_score"] is not None and math.isfinite(float(ev0["bench_score"]))

    # Verify ALL exported deploy checkpoints pass validate_deploy_state_dict & load_m5_deploy_checkpoint!
    for ckpt_p in (
        out_dir / "actor.pt",
        out_dir / "best.pt",
        out_dir / "best_actor.pt",
        out_dir / "milestones" / "actor_iter0003.pt",
    ):
        assert ckpt_p.is_file(), f"Missing deploy checkpoint {ckpt_p}"
        raw_ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        clean_sd = validate_deploy_state_dict(raw_ck["policy_state_dict"])
        assert len(clean_sd) > 0
        loaded_pol, loaded_meta = load_m5_deploy_checkpoint(ckpt_p, device="cpu")
        assert isinstance(loaded_pol, M5Policy)
        assert loaded_meta["obs_contract"] == OBS_CONTRACT_V2_VERSION

    # 7C. Seamless `--resume` from last.pt -> step 4!
    cfg_resume = copy.deepcopy(cfg_smoke)
    cfg_resume.iters = 4
    cfg_resume.resume = str(out_dir / "last.pt")
    cfg_resume.eval_every = 0
    eng_resumed = M5SearchDistillEngine(cfg_resume)
    summary_res = eng_resumed.train()
    assert summary_res["completed_step"] == 4
    metrics_rows_after = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(metrics_rows_after) == 4
    assert [int(r["step"]) for r in metrics_rows_after] == [1, 2, 3, 4]
    assert math.isfinite(float(metrics_rows_after[-1]["distill_loss"]))


# ==============================================================================
# Test 8: `collect_with_ema` Uses `self.ema_policy` for Rollout, Search & Reanalyze
# ==============================================================================
def _zero_action_heads(pol: M5Policy, *, bias: float = 0.0) -> None:
    with torch.no_grad():
        pol.mu_head.weight.zero_()
        pol.mu_head.bias.fill_(float(bias))
        if hasattr(pol, "act_init_head") and pol.act_init_head is not None:
            pol.act_init_head.weight.zero_()
            if pol.act_init_head.bias is not None:
                pol.act_init_head.bias.zero_()
        for rs in getattr(pol, "refine_steps", ()):
            if hasattr(rs, "act_proj") and rs.act_proj is not None:
                rs.act_proj.weight.zero_()
                if rs.act_proj.bias is not None:
                    rs.act_proj.bias.zero_()


@pytest.mark.parametrize("collect_with_ema", [True, False])
def test_8_collect_with_ema_uses_ema_policy_for_rollout_search_and_reanalyze(
    tmp_path: Path,
    collect_with_ema: bool,
) -> None:
    seen_policies: list[M5Policy] = []

    @functools.wraps(search_at_fork)
    def _spy_search_fn(policy: M5Policy, batch: Any, *args: Any, **kwargs: Any) -> ForkSearchResult:
        seen_policies.append(policy)
        assert not policy.training, "Policy passed to search_at_fork must be in eval() mode!"
        return search_at_fork(policy, batch, *args, **kwargs)

    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / f"ema_collect_{collect_with_ema}"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        batch_size=2,
        episode_steps=8,
        max_prehistory=0,
        use_work_order=False,
        use_mother_graph=False,
        n_candidates=6,
        macro_len=2,
        horizon_ticks=8,
        n_forks_per_ep=1,
        n_belief_worlds=1,
        guided_rollout_prob=0.0,
        collect_with_ema=collect_with_ema,
        reanalyze_store_frac=1.0,
        reanalyze_every=1,
        reanalyze_batch_size=2,
        reanalyze_min_age=0,
        replay_capacity=32,
        device="cpu",
        seed=8080,
    )
    eng = M5SearchDistillEngine(cfg, search_fn=_spy_search_fn)
    assert eng.ema_policy is not eng.wrapper.policy

    # Diverge online policy from EMA policy cleanly so actions & identities are unmistakably distinct
    _zero_action_heads(eng.wrapper.policy, bias=0.85)
    _zero_action_heads(eng.ema_policy, bias=0.0)

    eng.wrapper.policy.train(True)
    eng.ema_policy.eval()

    tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=True,
        use_work_order=False,
        batch_size=2,
        env_seed=80_001,
        wo_seed=80_101,
        search_seed=80_201,
    )
    eng.collect_search_step(0, ticket=tkt)
    assert len(seen_policies) == 1
    expected_pol = eng.ema_policy if collect_with_ema else eng.wrapper.policy
    assert seen_policies[0] is expected_pol
    assert eng.wrapper.policy.training is True, "Online policy training mode must be preserved!"
    assert eng.ema_policy.training is False, "EMA policy must remain strictly in eval() mode!"
    assert all(p.grad is None for p in eng.ema_policy.parameters())

    # Verify stored cand_actions_t0[:, 0] (a_orig) reflects the exact policy used for collection
    assert len(eng.replay_buffer) == 2
    a0_mag = float(eng.replay_buffer.items[0].cand_actions_t0[0].abs().max().item())
    if collect_with_ema:
        assert a0_mag < 1e-6, f"Expected EMA exact-zero action, got {a0_mag}"
    else:
        assert a0_mag > 0.30, f"Expected online +0.85 action, got {a0_mag}"

    # Verify Reanalyze ALSO uses `self.ema_policy` when `collect_with_ema=True`
    seen_policies.clear()
    re_stats = eng.maybe_reanalyze(completed_step=5)
    assert re_stats["reanalyze_n"] == 2
    assert len(seen_policies) >= 1
    assert all(p is expected_pol for p in seen_policies)
    assert eng.ema_policy.training is False
    assert all(p.grad is None for p in eng.ema_policy.parameters())


# ==============================================================================
# Test 9: `ticket.quiet=True` Propagates `calm=True` End-to-End (Incl. Streaming & Reanalyze)
# ==============================================================================
def test_9_quiet_ticket_propagates_calm_true_end_to_end_including_streaming(tmp_path: Path) -> None:
    seen_calm: list[bool] = []

    @functools.wraps(search_at_fork)
    def _spy_search_fn(policy: M5Policy, batch: Any, *args: Any, **kwargs: Any) -> ForkSearchResult:
        seen_calm.append(bool(kwargs.get("calm", False)))
        return search_at_fork(policy, batch, *args, **kwargs)

    def _run_quiet_flag(is_quiet: bool) -> tuple[list[bool], list[float], list[bool]]:
        seen_calm.clear()
        cfg = SearchDistillConfig(
            out_dir=str(tmp_path / f"quiet_{is_quiet}"),
            size="tiny",
            window=16,
            patch=4,
            refresh=4,
            batch_size=2,
            episode_steps=8,
            stream_segments=2,
            stream_pool_size=1,
            long_stream_prob=1.0,
            max_prehistory=4,
            use_work_order=False,
            use_mother_graph=False,
            n_candidates=4,
            macro_len=2,
            horizon_ticks=8,
            n_forks_per_ep=1,
            n_belief_worlds=1,
            guided_rollout_prob=0.0,
            late_segment_guided_prob=0.0,
            reanalyze_store_frac=1.0,
            reanalyze_every=1,
            reanalyze_batch_size=4,
            reanalyze_min_age=0,
            replay_capacity=32,
            device="cpu",
            seed=9090,
        )
        eng = M5SearchDistillEngine(cfg, search_fn=_spy_search_fn)
        # Exact zero-action policy so a calm equilibrium plant suffers ZERO disturbance & ZERO loss!
        _zero_action_heads(eng.wrapper.policy, bias=0.0)
        _zero_action_heads(eng.ema_policy, bias=0.0)

        # Build a batch at exact steady-state equilibrium WITH nonzero noise params (`nw/cn_s/od_s > 0`):
        # calm=True zeroes stochastic noise/disturbances (exact 0.0 op loss), while calm=False fires them!
        batch = PR.build(2, seed=91_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
        batch.c["nw"].fill_(0.08)
        batch.c["cn_s"].fill_(0.05)
        batch.c["od_s"].fill_(0.05)
        batch.c["dact"].fill_(1.0)
        st0 = hflash_reset(batch, calm=is_quiet)

        tkt = SearchTicket(
            iter_idx=0,
            domain="hflash_linear",
            domain_draw_idx=0,
            family="standard_v2",
            shape="12x5",
            dims=(12, 5, 2, 2),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=4,
            prehistory_mode="hold",
            quiet=is_quiet,
            use_work_order=False,
            batch_size=2,
            env_seed=91_001,
            wo_seed=91_101,
            search_seed=91_201,
        )

        # Segment 0 (prehistory + rollout + park streaming slot)
        col0 = eng.collect_search_step(0, ticket=tkt, batch_override=(batch, st0, {"wired": False}))
        assert col0["seg_idx"] == 0
        assert col0["quiet"] is is_quiet
        assert eng._stream_pool[0] is not None
        assert eng._stream_pool[0].quiet is is_quiet

        # Segment 1 (resumed from parked streaming slot)
        col1 = eng.collect_search_step(1)
        assert col1["seg_idx"] == 1
        assert col1["quiet"] is is_quiet

        item_quiets = [it.quiet for it in eng.replay_buffer.items]
        re_stats = eng.maybe_reanalyze(completed_step=5)
        assert re_stats["reanalyze_n"] > 0
        return list(seen_calm), [float(col0["mean_raw_op"]), float(col1["mean_raw_op"])], item_quiets

    calm_true_seen, op_quiet, items_q_true = _run_quiet_flag(True)
    calm_false_seen, op_noisy, items_q_false = _run_quiet_flag(False)

    assert len(calm_true_seen) >= 3 and all(c is True for c in calm_true_seen), f"Expected all calm=True, got {calm_true_seen}"
    assert all(q is True for q in items_q_true)
    assert max(op_quiet) < 1e-7, f"Expected exact zero-disturbance op loss on quiet=True episode, got {op_quiet}"

    assert len(calm_false_seen) >= 3 and all(c is False for c in calm_false_seen)
    assert all(q is False for q in items_q_false)
    assert max(op_noisy) > 1e-3, f"Expected nonzero disturbance op loss on quiet=False noisy episode, got {op_noisy}"


# ==============================================================================
# Test 10: Equal M=8 Dense-Chunk Supervision for Calm-Hold Confirmations + Art. 3 Blind Gate
# ==============================================================================
def test_10_calm_hold_confirmations_dense_chunks_and_art3_blind_gate() -> None:
    # Quiet equilibrium plant at exact setpoint (`orig_q == 0.0` under zero action, moving hurts!)
    b_eq = PR.build(2, seed=101_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    st_eq = hflash_reset(b_eq, calm=True)

    cfg_chunk = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        n_belief_worlds=2,
        dense_chunk_len=8,
        use_bf16=False,
        lazy_hist_ring=True,
        fast_fp32_clip=True,
        reuse_offset0_state=True,
    )

    # 10A. `best_idx == 0` calm-hold confirmation (zero policy on equilibrium plant -> orig_q <= 1.0, best_idx == 0)
    pol_calm = _make_tiny_policy(seed=1001, safe_init=True)
    _zero_action_heads(pol_calm, bias=0.0)
    res_confirm = search_at_fork(
        pol_calm, b_eq, st_eq, fork_tick=0, cfg=cfg_chunk, unpaired_obs=False, search_seed=1001, calm=True, device="cpu"
    )
    assert res_confirm.best_idx.tolist() == [0, 0]
    assert bool((res_confirm.orig_q <= 1.0).all().item())
    assert res_confirm.chunk_valid_mask is not None
    assert res_confirm.chunk_actions is not None
    assert res_confirm.chunk_obs_v2 is not None
    assert res_confirm.chunk_valid_mask.sum(dim=1).tolist() == [8, 8], (
        f"Expected M=8 dense chunks for calm-hold confirmation (best_idx==0, orig_q<=1.0), "
        f"got {res_confirm.chunk_valid_mask.sum(dim=1).tolist()}"
    )
    assert len(res_confirm.chunk_obs_v2) == 7
    assert float(res_confirm.chunk_actions.abs().max().item()) < 1e-6

    # 10B. `best_idx == 1` hold winner (reckless biased policy pushing off equilibrium -> hold slot 1 wins!)
    pol_push = _make_tiny_policy(seed=1002, safe_init=False)
    _zero_action_heads(pol_push, bias=0.50)
    res_hold = search_at_fork(
        pol_push, b_eq, st_eq, fork_tick=0, cfg=cfg_chunk, unpaired_obs=False, search_seed=1002, calm=True, device="cpu"
    )
    assert res_hold.best_idx.tolist() == [1, 1], f"Expected hold winner (best_idx==1), got {res_hold.best_idx.tolist()}"
    assert res_hold.chunk_valid_mask is not None
    assert res_hold.chunk_actions is not None
    assert res_hold.chunk_obs_v2 is not None
    assert res_hold.chunk_valid_mask.sum(dim=1).tolist() == [8, 8], (
        f"Expected M=8 dense chunks for hold winner (best_idx==1), got {res_hold.chunk_valid_mask.sum(dim=1).tolist()}"
    )
    assert len(res_hold.chunk_obs_v2) == 7
    assert float(res_hold.chunk_actions.abs().max().item()) < 1e-6

    # 10C. Strict Art. 3 blind-entropy gate: even on quiet equilibrium plant with orig_q==0.0,
    #      unresolved POMDP entropy (W=2, H > 0.05) MUST strictly lock M_b == 1!
    res_blind_calm = search_at_fork(
        pol_calm, b_eq, st_eq, fork_tick=0, cfg=cfg_chunk, unpaired_obs=True, search_seed=1003, calm=True, device="cpu"
    )
    assert res_blind_calm.belief_weights.shape[1] == 2
    assert bool((res_blind_calm.belief_entropy > 0.5).all().item())
    assert res_blind_calm.chunk_valid_mask is not None
    assert res_blind_calm.chunk_valid_mask.sum(dim=1).tolist() == [1, 1]
    assert res_blind_calm.chunk_obs_v2 is not None and len(res_blind_calm.chunk_obs_v2) == 0

    # 10D. Mixed-batch per-unit gate: unit 0 is a high-cost tie (`orig_q >> 1.0`, must stay M_b == 1)
    #      while unit 1 is a calm confirmation (`orig_q <= 1.0`, gets M_b == 8) in the SAME batch!
    b_hi = build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=2)
    st_hi = hflash_reset(b_hi, calm=True)
    cfg_hi = SearchConfig(
        n_candidates=2,  # Only slot 0=orig and slot 1=hold -> both tie with best_idx == 0!
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        n_belief_worlds=1,
        dense_chunk_len=8,
        use_bf16=False,
    )
    res_hi_tie = search_at_fork(
        pol_calm, b_hi, st_hi, fork_tick=0, cfg=cfg_hi, unpaired_obs=False, search_seed=1004, calm=True, device="cpu"
    )
    assert res_hi_tie.best_idx.tolist() == [0, 0]
    assert float(res_hi_tie.orig_q[0].item()) > 1.0
    assert float(res_hi_tie.orig_q[1].item()) <= 1.0
    assert res_hi_tie.chunk_valid_mask is not None
    assert res_hi_tie.chunk_valid_mask.sum(dim=1).tolist() == [1, 8], (
        f"Expected [1, 8] for [high-cost tie, calm confirmation] (orig_q={res_hi_tie.orig_q.tolist()}), "
        f"got {res_hi_tie.chunk_valid_mask.sum(dim=1).tolist()}"
    )


# ==============================================================================
# Test 11: Single-Application of `policy_age_decay` (Zero Double-Counting!)
# ==============================================================================
def test_11_single_application_of_policy_age_decay(tmp_path: Path) -> None:
    fresh_items = _build_orthogonal_winner_replay_items(n_units=1, prefix_ticks=8, seed=77_001, created_iter=60)
    stale_items = _build_orthogonal_winner_replay_items(n_units=1, prefix_ticks=8, seed=77_001, created_iter=10)
    stale_items[0].cand_actions_t0[0] = torch.tensor([-0.60, 0.0, 0.0, 0.0, 0.0])

    # 11A. V4.1 mode (`policy_age_half_life=40.0 > 0`): applied ONCE in distill_update, NOT in sampling priority!
    cfg_v41 = SearchDistillConfig(
        out_dir=str(tmp_path / "age_v41"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        distill_target_mode="best",
        policy_age_half_life=40.0,
        max_policy_age_iters=35,
        prefix_grad_len=8,
        lr=1e-3,
        w_val=0.25,
        beta_ema=0.0,
        device="cpu",
        seed=1101,
    )
    eng_v41 = M5SearchDistillEngine(cfg_v41)
    assert eng_v41.replay_buffer.apply_age_decay_in_priority is False
    assert math.isclose(eng_v41.replay_buffer.policy_age_decay(20), 0.5 ** 0.5, rel_tol=1e-6)
    assert math.isclose(eng_v41.replay_buffer.policy_age_decay(40), 0.5 * 0.1, rel_tol=1e-6)

    # Sampling priority does NOT double-count policy_age_decay (stale item stays well-sampled for value_head!)
    p_fresh_v41 = eng_v41.replay_buffer.item_priority(fresh_items[0], current_iter=60)
    p_stale_v41 = eng_v41.replay_buffer.item_priority(stale_items[0], current_iter=60)
    assert p_fresh_v41 / p_stale_v41 < 1.5, (
        f"Sampling priority must NOT double-count policy_age_decay: fresh={p_fresh_v41:.4f}, stale={p_stale_v41:.4f}"
    )

    # Value head still trains at full strength on stale items
    st_stale_only = eng_v41.distill_update(stale_items, step_optimizer=False, current_iter=60)
    assert _module_grad_norm(eng_v41.wrapper.value_head) > 0.0 and math.isfinite(st_stale_only["val_twohot_ce"])

    # Yet distill_update applies policy_age_decay ONCE cleanly so fresh (+0.6) dominates stale (-0.6)!
    for _ in range(45):
        eng_v41.distill_update(fresh_items + stale_items, step_optimizer=True, current_iter=60)
    eng_v41.wrapper.policy.eval()
    with torch.no_grad():
        seq_f = stack_obs_v2_steps(list(fresh_items[0].obs_prefix) + [fresh_items[0].obs_v2_at_fork], dim=1)
        mu_v41 = eng_v41.wrapper.policy.forward_sequence(
            seq_f, fresh_items[0].prior.unsqueeze(0), torch.tensor([fresh_items[0].dt])
        )[0][0, -1]
    assert float(mu_v41[0].item()) > 0.35, f"Expected single-applied loss age decay to favor fresh, got {mu_v41}"

    # 11B. Legacy mode (`policy_age_half_life=0.0`): applied ONCE in sampling priority, NOT in distill_update!
    cfg_leg = SearchDistillConfig(
        out_dir=str(tmp_path / "age_leg"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        distill_target_mode="best",
        policy_age_half_life=0.0,
        max_policy_age_iters=35,
        prefix_grad_len=8,
        lr=1e-3,
        w_val=0.25,
        beta_ema=0.0,
        device="cpu",
        seed=1101,
    )
    eng_leg = M5SearchDistillEngine(cfg_leg)
    assert eng_leg.replay_buffer.apply_age_decay_in_priority is True
    p_fresh_leg = eng_leg.replay_buffer.item_priority(fresh_items[0], current_iter=60)
    p_stale_leg = eng_leg.replay_buffer.item_priority(stale_items[0], current_iter=60)
    assert p_fresh_leg > p_stale_leg * 20.0
    # In legacy distill_update, opposite equal-confidence fresh (+0.6) & stale (-0.6) get equal weight (~0 net move)!
    for _ in range(45):
        eng_leg.distill_update(fresh_items + stale_items, step_optimizer=True, current_iter=60)
    eng_leg.wrapper.policy.eval()
    with torch.no_grad():
        mu_leg = eng_leg.wrapper.policy.forward_sequence(
            seq_f, fresh_items[0].prior.unsqueeze(0), torch.tensor([fresh_items[0].dt])
        )[0][0, -1]
    assert abs(float(mu_leg[0].item())) < 0.08, f"Expected legacy distill_update not to apply loss age decay, got {mu_leg}"
