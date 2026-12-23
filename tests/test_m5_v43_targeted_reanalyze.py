"""Comprehensive verification tests for M.5 V4.3 PR-2:
  1. Reanalyze GPU batch coalescing (`reanalyze_compat_key` drops `len(obs_prefix)` & pre-frozen
     `unwired & prior_mode == "full"` snapshots normalize `nseg=1, fork_tick=0`) with bit-exact parity.
  2. Zero-simulator batched pre-screen (`prescreen_reanalyze_pool`) + cached `M5State` reuse
     skipping redundant `reconstruct_m5_states_for_items` with exact bit-parity.
  3. Decision-flip likelihood priority score (`drift_orig`, `gap_best`, `val_err`, `borderline`,
     `rel_imp`, `age`, `0.5 ** unchanged_streak`, `rarity`) + `top2_margin_rel` computation.
  4. Fixed 20% disjoint Random Audit slice, unbiased missed-correction rate telemetry,
     `decision_changed` / `unchanged_streak` cooldown, positive targeting lift, and optional
     self-regulating adaptive cadence (`base -> int(1.6*base) -> int(2.4*base)` + snap-back).
  5. End-to-end engine, `metrics.jsonl`, CLI flags, and backward compatibility.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import functools
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.m5_controller import build_prior_v2_from_public_obs
from aio.m4.obs_v2 import (
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from aio.m5_search import replay_reanalyze as rr
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.fork_search import ForkSearchResult, SearchConfig, search_at_fork
from aio.m5_search.replay_reanalyze import (
    ReanalyzeResult,
    SearchReplayBuffer,
    SearchReplayItem,
    can_pre_freeze_snapshot,
    compute_decision_flip_score,
    compute_top2_margin_rel,
    pre_freeze_snapshot_batch,
    prescreen_reanalyze_pool,
    reanalyze_items,
    reconstruct_m5_states_for_items,
)
from aio.m5_search.twohot_critic import SymlogTwoHotValueHead, symlog
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import FAULT_BAD, FAULT_DRIFT, CapSpec, FaultSpec, ProcessBatch
from hflash.plants import prior as PR
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


# ==============================================================================
# Helpers
# ==============================================================================
def _make_tiny_policy(
    *,
    temporal_mode: str = "gated_linear",
    pair_mem_mode: str = "learned_gated",
    refresh: int = 4,
    seed: int = 123,
) -> tuple[M5Policy, SymlogTwoHotValueHead]:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=refresh,
        temporal_mode=temporal_mode,  # type: ignore[arg-type]
        pair_mem_mode=pair_mem_mode,  # type: ignore[arg-type]
        use_temporal_transformer=True,
    )
    policy = M5Policy(cfg)
    value_head = SymlogTwoHotValueHead(cfg.d_ch, num_bins=33, hidden_dim=32)
    return policy, value_head


def _roll_and_capture_item(
    *,
    family: str = "standard_v2",
    dims: tuple[int, int, int, int] = (12, 5, 2, 2),
    seed: int = 1001,
    fork_tick: int = 16,
    prefix_keep: Optional[int] = None,
    policy: Optional[M5Policy] = None,
    quiet: bool = True,
    prior_mode: str = "full",
    pre_freeze: bool = True,
    nseg: int = 4,
    created_iter: int = 1,
    orig_q: float = 5.0,
    best_q: float = 4.5,
    improv: float = 0.5,
    top2_margin_rel: float = 0.5,
    orig_action_val: float = 0.0,
    best_action_val: float = 0.0,
    target_value: float = 4.5,
    best_survived: bool = True,
    use_init_m5_state: bool = False,
) -> tuple[SearchReplayItem, ProcessBatch, Any, ObsV2State]:
    """Roll a real Hflash 1-unit plant to `fork_tick` and build a genuine `SearchReplayItem`."""
    ncv, nmv, nd, nq = dims
    batch = PR.build(1, seed=seed, dims=dims, family=family, device="cpu", nseg=nseg, quiet=quiet)
    state = hflash_reset(batch, calm=quiet)
    obs_state = init_obs_v2_state(1, ncv, nmv, device="cpu", dtype=torch.float32)
    prev_req = torch.zeros((1, nmv), dtype=torch.float32)

    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=(prior_mode == "none"))
    prior = build_prior_v2_from_public_obs(obs0, is_paired=(prior_mode != "none"), device="cpu", unbatched=False)
    dt_t = obs0["dt"].float().reshape(1)
    dt_val = float(dt_t.item())

    obs_steps: list[ObsV2Step] = []
    exec_acts: list[torch.Tensor] = []
    true_ys: list[torch.Tensor] = []
    valid_cvs: list[torch.Tensor] = []

    m5_st = policy.init_state(1, ncv, nmv, device="cpu") if policy is not None else None
    saved_m5_at: dict[int, M5State] = {}
    t_keep = fork_tick if prefix_keep is None else min(fork_tick, int(prefix_keep))
    t_start = fork_tick - t_keep

    for k in range(fork_tick):
        if use_init_m5_state and policy is not None and m5_st is not None and k == t_start and t_start > 0:
            saved_m5_at[t_start] = m5_st.detach().clone()
            saved_m5_at[t_start].cached_edge_proj = None
        obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=(prior_mode == "none"))
        obs_v2_k, obs_state = build_obs_v2_from_public_obs(
            obs_k, mv_req=prev_req, state=obs_state, units="normalized", device="cpu"
        )
        obs_steps.append(obs_v2_k)
        if policy is not None and m5_st is not None:
            with torch.no_grad():
                mu_k, _, m5_st = policy.step_act(obs_v2_k, prior, dt_t, m5_st)
            act_k = mu_k.float().clamp(-1.0, 1.0) * (obs_k["mv_mask"].float())
        else:
            act_k = torch.zeros((1, nmv), dtype=torch.float32)
        exec_acts.append(act_k[0])
        true_ys.append(obs_k["cv_value"][0].float())
        valid_cvs.append((obs_k["cv_mask"][0] > 0.5) & (obs_k["cv_is_dv"][0] <= 0.5))
        state, _ = hflash_step(batch, state, act_k, k, guard_mode="adaptive_fast", calm=quiet, unpermute=True)
        prev_req = act_k

    obs_state_pre = obs_state.clone()
    obs_f = hflash_observe(batch, state, fork_tick, units="normalized", unpaired=(prior_mode == "none"))
    obs_v2_fork, _ = build_obs_v2_from_public_obs(
        obs_f, mv_req=prev_req, state=obs_state_pre.clone(), units="normalized", device="cpu"
    )

    pb_raw = batch.select_units([0])
    ss_u = state.select_units([0])
    do_pf = pre_freeze and can_pre_freeze_snapshot(
        pb_raw, fork_tick, wired=False, prior_mode=prior_mode, unpaired_obs=(prior_mode == "none"), prior=prior[0]
    )
    if do_pf:
        pb_store = pre_freeze_snapshot_batch(pb_raw, fork_tick)
        p_act = torch.empty((0, nmv), dtype=torch.float32)
        p_y = torch.empty((0, ncv), dtype=torch.float32)
        p_v = torch.empty((0, ncv), dtype=torch.bool)
    else:
        pb_store = pb_raw
        p_act = torch.stack(exec_acts, dim=0) if exec_acts else torch.empty((0, nmv), dtype=torch.float32)
        p_y = torch.stack(true_ys, dim=0) if true_ys else torch.empty((0, ncv), dtype=torch.float32)
        p_v = torch.stack(valid_cvs, dim=0) if valid_cvs else torch.empty((0, ncv), dtype=torch.bool)

    obs_prefix_kept = obs_steps[t_start:]
    init_m5_u = saved_m5_at.get(t_start)

    cand_t0 = torch.zeros((4, nmv), dtype=torch.float32)
    cand_t0[0].fill_(orig_action_val)
    cand_t0[1].fill_(0.0)
    cand_t0[2].fill_(best_action_val)
    cand_t0[3].fill_(-0.2)
    cand_w = torch.tensor([0.2, 0.1, 0.7, 0.0], dtype=torch.float32)
    elite = torch.full((2, nmv), best_action_val, dtype=torch.float32)

    item = SearchReplayItem(
        obs_prefix=obs_prefix_kept,
        obs_v2_at_fork=obs_v2_fork,
        prefix_exec_actions=p_act,
        prefix_true_obs_y=p_y,
        prefix_valid_cv=p_v,
        prior=prior[0],
        dt=dt_val,
        auth_mask=(obs_f["mv_mask"][0] > 0.5),
        cand_actions_t0=cand_t0,
        cand_weights=cand_w,
        sample_confidence=0.6,
        target_value=target_value,
        elite_macro=elite,
        orig_q=orig_q,
        best_q=best_q,
        improvement_over_orig=improv,
        plant_batch_unit=pb_store,
        sim_state_unit=ss_u,
        obs_state_unit=obs_state_pre,
        prev_req_unit=prev_req[0],
        init_m5_state=init_m5_u,
        fork_tick=fork_tick,
        unpaired_obs=(prior_mode == "none"),
        domain="hflash_linear",
        family=family,
        family_tag=family,
        shape=f"{ncv}x{nmv}",
        prior_mode=prior_mode,
        created_iter=created_iter,
        reanalyzed_iter=created_iter,
        wired=False,
        quiet=quiet,
        guard_mode="adaptive_fast",
        is_pre_frozen=do_pf,
        top2_margin_rel=top2_margin_rel,
        best_survived=best_survived,
    )
    return item, pb_raw, ss_u, obs_state_pre


def _assert_m5_state_exact(a: M5State, b: M5State, *, atol: float = 1e-6) -> None:
    assert int(a.tick) == int(b.tick), f"tick mismatch: {a.tick} != {b.tick}"
    assert bool(a.has_ctx) == bool(b.has_ctx), f"has_ctx mismatch: {a.has_ctx} != {b.has_ctx}"
    for fname in (
        "du_ring",
        "pair_fast",
        "u2_fast",
        "y2_fast",
        "pair_slow",
        "u2_slow",
        "y2_slow",
        "pair_excit",
        "u2_excit",
        "y2_excit",
        "excit_count",
        "gram_fast",
        "gram_slow",
        "gram_excit",
        "gram_u2_fast",
        "gram_u2_slow",
        "gram_u2_excit",
        "ms_e1",
        "ms_e2",
        "gru_h",
        "hist_ring",
        "cached_edge",
        "cached_ctx_cv",
        "cached_ctx_mv",
        "glr_h",
    ):
        va = getattr(a, fname)
        vb = getattr(b, fname)
        if va is None or vb is None:
            assert va is None and vb is None, f"None mismatch on {fname}: {va is None} vs {vb is None}"
        else:
            assert tuple(va.shape) == tuple(vb.shape), f"M5State.{fname} shape mismatch: {va.shape} vs {vb.shape}"
            if va.numel() > 0:
                diff = float((va.float().cpu() - vb.float().cpu()).abs().max().item())
                assert diff <= atol, f"M5State.{fname} max diff {diff} > {atol}"
    if a.learned_pair_state is None or b.learned_pair_state is None:
        assert a.learned_pair_state is None and b.learned_pair_state is None
    else:
        for idx, (ta, tb) in enumerate(zip(a.learned_pair_state.to_tuple(), b.learned_pair_state.to_tuple())):
            diff = float((ta.float().cpu() - tb.float().cpu()).abs().max().item())
            assert diff <= atol, f"learned_pair_state[{idx}] max diff {diff} > {atol}"


def _make_fake_search_result(
    batch_size: int,
    nmv: int,
    *,
    orig_act: float = 0.0,
    best_act: float = 0.5,
    orig_q: float = 10.0,
    best_q: float = 9.0,
    cand_q_row: Optional[list[float]] = None,
    cand_surv_row: Optional[list[bool]] = None,
    best_idx_val: int = 2,
) -> ForkSearchResult:
    k = 4
    cand_t0 = torch.zeros((batch_size, k, nmv), dtype=torch.float32)
    cand_t0[:, 0, :] = orig_act
    cand_t0[:, 2, :] = best_act
    cand_macro = cand_t0[:, :, None, :].expand(batch_size, k, 2, nmv).clone()
    if cand_q_row is None:
        cand_q = torch.tensor([[orig_q, orig_q + 0.5, best_q, best_q + 0.2]] * batch_size, dtype=torch.float32)
    else:
        cand_q = torch.tensor([cand_q_row] * batch_size, dtype=torch.float32)
    if cand_surv_row is None:
        cand_surv = torch.ones((batch_size, k), dtype=torch.bool)
    else:
        cand_surv = torch.tensor([cand_surv_row] * batch_size, dtype=torch.bool)
    cand_w = torch.zeros((batch_size, k), dtype=torch.float32)
    cand_w[:, best_idx_val] = 1.0
    improv = max(0.0, orig_q - best_q)
    return ForkSearchResult(
        cand_actions_t0=cand_t0,
        cand_macro=cand_macro,
        cand_q=cand_q,
        cand_rollout_cost=cand_q.clone(),
        cand_tail_value=torch.zeros_like(cand_q),
        cand_survived=cand_surv,
        cand_survival_ticks=torch.full((batch_size, k), 16, dtype=torch.long),
        cand_weights=cand_w,
        sample_confidence=torch.full((batch_size,), 0.8, dtype=torch.float32),
        best_idx=torch.full((batch_size,), best_idx_val, dtype=torch.long),
        best_action=cand_t0[:, best_idx_val, :].clone(),
        orig_q=torch.full((batch_size,), orig_q, dtype=torch.float32),
        best_q=torch.full((batch_size,), best_q, dtype=torch.float32),
        improvement_over_orig=torch.full((batch_size,), improv, dtype=torch.float32),
        target_value=torch.full((batch_size,), best_q, dtype=torch.float32),
        elite_macro=cand_macro[:, best_idx_val, :, :].clone(),
        belief_weights=torch.ones((batch_size, 1), dtype=torch.float32),
        belief_entropy=torch.zeros((batch_size,), dtype=torch.float32),
        cand_kinds=("original", "hold", "best", "other"),
        stats={"h_roll_eff": 16.0},
    )


# ==============================================================================
# (a) Compat-Key Coalescing & Pre-Frozen Snapshot Exact Bit-Parity + Speedup
# ==============================================================================
def test_a1_compat_key_coalesces_variable_prefixes_and_prefrozen_snapshots() -> None:
    policy, value_head = _make_tiny_policy(refresh=4, seed=42)
    search_cfg = SearchConfig(
        n_candidates=4,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=8,
        n_belief_worlds=2,
        use_bf16=False,
    )

    # 12 diverse unwired full-prior snapshots across 6 linear families (incl. safety_trip_unstable
    # with extra trip_lo/trip_hi keys!), 6 distinct fork_ticks, variable obs_prefix lengths,
    # and mixed init_m5_state (None vs non-None from late streaming segments).
    specs = [
        ("standard_v2", 8, 8, False, 4),
        ("long_delay_rhp", 12, 12, False, 4),
        ("boundary_park", 16, 16, False, 6),
        ("safety_trip_unstable", 20, 12, True, 4),
        ("step_load_shock", 24, 16, True, 5),
        ("periodic_disturbance", 28, 20, True, 4),
        ("standard_v2", 16, 4, True, 3),
        ("long_delay_rhp", 20, 8, True, 4),
        ("boundary_park", 24, 12, True, 4),
        ("safety_trip_unstable", 12, 12, False, 4),
        ("step_load_shock", 8, 8, False, 4),
        ("ill_conditioned_rga", 20, 16, True, 4),
    ]
    items: list[SearchReplayItem] = []
    for idx, (fam, ft, pk, use_init, nseg) in enumerate(specs):
        it, _, _, _ = _roll_and_capture_item(
            family=fam,
            seed=2000 + idx,
            fork_tick=ft,
            prefix_keep=pk,
            policy=policy,
            quiet=True,
            prior_mode="full",
            pre_freeze=True,
            nseg=nseg,
            use_init_m5_state=use_init,
        )
        assert it.is_pre_frozen is True
        assert it.plant_batch_unit is not None and it.plant_batch_unit.nseg == 1
        assert it.fork_tick == ft  # original fork_tick preserved for eviction/telemetry
        items.append(it)

    # ALL 12 items MUST collapse into 1 single compat key!
    keys = {it.reanalyze_compat_key() for it in items}
    assert len(keys) == 1, f"Expected 1 coalesced compat key for all 12 items, got {len(keys)}"

    call_sizes: list[int] = []
    call_fork_ticks: list[int] = []

    @functools.wraps(search_at_fork)
    def _spy_search(policy: M5Policy, batch: ProcessBatch, *args: Any, **kwargs: Any) -> ForkSearchResult:
        call_sizes.append(int(batch.n))
        call_fork_ticks.append(int(kwargs["fork_tick"]))
        return search_at_fork(policy, batch, *args, **kwargs)

    res = reanalyze_items(
        items,
        policy=policy,
        value_head=value_head,
        search_fn=_spy_search,
        search_cfg=search_cfg,
        device="cpu",
        seed=777,
        current_iter=10,
    )
    assert isinstance(res, ReanalyzeResult)
    assert res["reanalyze_n"] == 12
    assert res["reanalyze_subgroups_count"] == 1
    assert call_sizes == [12], f"Expected single B=12 dense batch, got {call_sizes}"
    assert call_fork_ticks == [0], f"Expected normalized fork_tick=0 for pre-frozen batch, got {call_fork_ticks}"


def test_a2_prefrozen_guards_and_exact_bit_parity_vs_unfrozen() -> None:
    policy, value_head = _make_tiny_policy(refresh=4, seed=99)
    search_cfg = SearchConfig(
        n_candidates=6,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=12,
        n_belief_worlds=2,
        use_bf16=False,
    )

    # 1. Verify exact bit-parity across standard, long_delay, periodic_disturbance, async_lab_fouling (an_T > 0)
    for idx, fam in enumerate(("standard_v2", "long_delay_rhp", "periodic_disturbance", "async_lab_fouling")):
        k_sim = 24 + idx * 8
        it_pf, pb_raw, ss_u, obs_st_pre = _roll_and_capture_item(
            family=fam,
            seed=3100 + idx,
            fork_tick=k_sim,
            policy=policy,
            quiet=True,
            prior_mode="full",
            pre_freeze=True,
            nseg=4,
        )
        assert it_pf.is_pre_frozen is True
        pb_pf = it_pf.plant_batch_unit
        assert pb_pf is not None

        # (i) Exact causal rollout dynamics parity: pre-frozen at k'=0+off vs unfrozen.freeze_at(k_sim) at k=k_sim+off
        pb_ref_frozen = pb_raw.freeze_at(k_sim)
        st_a = ss_u.clone()
        st_b = ss_u.clone()
        act_seq = torch.linspace(-0.25, 0.25, 12 * 5).view(12, 1, 5)
        for off in range(12):
            obs_a = hflash_observe(pb_pf, st_a, off, units="normalized", unpaired=False)
            obs_b = hflash_observe(pb_ref_frozen, st_b, k_sim + off, units="normalized", unpaired=False)
            for k_obs in ("cv_value", "cv_target", "mv_pos", "cv_lo", "cv_hi", "mv_lo", "mv_hi"):
                diff_o = float((obs_a[k_obs].float() - obs_b[k_obs].float()).abs().max().item())
                assert diff_o <= 1e-5, f"{fam} off={off} obs[{k_obs}] diff={diff_o}"
            st_a, out_a = hflash_step(pb_pf, st_a, act_seq[off], off, guard_mode="adaptive_fast", calm=True)
            st_b, out_b = hflash_step(pb_ref_frozen, st_b, act_seq[off], k_sim + off, guard_mode="adaptive_fast", calm=True)
            diff_l = float((out_a.loss.float() - out_b.loss.float()).abs().max().item())
            assert diff_l <= 1e-5, f"{fam} off={off} loss diff={diff_l}"
            assert bool(out_a.trip.item()) == bool(out_b.trip.item())
            assert bool(out_a.fail.item()) == bool(out_b.fail.item())

        # (ii) Exact search_at_fork bit-parity at identical fork_tick (zero double-freeze corruption!)
        m5_st = reconstruct_m5_states_for_items(policy, [it_pf], device="cpu")[0]
        prior_b = it_pf.prior.unsqueeze(0)
        dt_b = torch.tensor([it_pf.dt], dtype=torch.float32)
        prev_req_b = it_pf.prev_req_unit.unsqueeze(0)
        assert prev_req_b is not None

        # Pre-frozen without phase shift compared at SAME fork_tick == k_sim -> bit-exact 0.0 diff!
        pb_plain_f = pb_raw.freeze_at(k_sim)
        r_unfrozen = search_at_fork(
            policy,
            pb_raw,
            ss_u.clone(),
            obs_state=obs_st_pre.clone(),
            m5_state=m5_st.clone(),
            prev_req=prev_req_b.clone(),
            prior=prior_b,
            dt=dt_b,
            fork_tick=k_sim,
            cfg=search_cfg,
            unpaired_obs=False,
            value_head=value_head,
            search_seed=12345,
            calm=True,
        )
        r_prefrozen_same_k = search_at_fork(
            policy,
            pb_plain_f,
            ss_u.clone(),
            obs_state=obs_st_pre.clone(),
            m5_state=m5_st.clone(),
            prev_req=prev_req_b.clone(),
            prior=prior_b,
            dt=dt_b,
            fork_tick=k_sim,
            cfg=search_cfg,
            unpaired_obs=False,
            value_head=value_head,
            search_seed=12345,
            calm=True,
        )
        assert float((r_unfrozen.cand_q - r_prefrozen_same_k.cand_q).abs().max().item()) == 0.0
        assert float((r_unfrozen.orig_q - r_prefrozen_same_k.orig_q).abs().max().item()) == 0.0
        assert float((r_unfrozen.best_q - r_prefrozen_same_k.best_q).abs().max().item()) == 0.0
        assert float((r_unfrozen.best_action - r_prefrozen_same_k.best_action).abs().max().item()) == 0.0
        assert float((r_unfrozen.target_value - r_prefrozen_same_k.target_value).abs().max().item()) == 0.0

        # (iii) Phase-shifted pre-frozen at normalized fork_tick=0 matches unfrozen at k_sim on
        # deterministic Candidates 0 (original) and 1 (hold) to < 1e-5!
        r_prefrozen_k0 = search_at_fork(
            policy,
            pb_pf,
            ss_u.clone(),
            obs_state=obs_st_pre.clone(),
            m5_state=m5_st.clone(),
            prev_req=prev_req_b.clone(),
            prior=prior_b,
            dt=dt_b,
            fork_tick=0,
            cfg=search_cfg,
            unpaired_obs=False,
            value_head=value_head,
            search_seed=12345,
            calm=True,
        )
        assert float((r_unfrozen.cand_q[:, :2] - r_prefrozen_k0.cand_q[:, :2]).abs().max().item()) <= 1e-5

    # 2. Verify safety guards in `can_pre_freeze_snapshot` reject unsafe cases!
    b_std = PR.build(1, seed=4001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=4, quiet=True)
    assert can_pre_freeze_snapshot(b_std, 16, wired=False, prior_mode="full") is True
    assert can_pre_freeze_snapshot(b_std, 16, wired=True, prior_mode="full") is False
    assert can_pre_freeze_snapshot(b_std, 16, wired=False, prior_mode="none") is False
    assert can_pre_freeze_snapshot(b_std, 16, wired=False, prior_mode="primary_only") is False
    assert can_pre_freeze_snapshot(b_std, 16, wired=False, prior_mode="full", unpaired_obs=True) is False

    # Active FAULT_DRIFT at k_sim=16 MUST be rejected (non-idempotent double freeze_at)!
    f_drift = FaultSpec(
        active=torch.tensor([[True]]),
        kind=torch.tensor([[FAULT_DRIFT]], dtype=torch.long),
        row_mask=torch.ones((1, 1, 12), dtype=torch.bool),
        mv_mask=torch.zeros((1, 1, 5), dtype=torch.bool),
        k0=torch.tensor([[10]], dtype=torch.long),
        dur=torch.tensor([[20]], dtype=torch.long),
        param=torch.tensor([[0.5]], dtype=torch.float32),
        flagged=torch.tensor([[False]]),
    )
    b_drift = b_std.with_faults(f_drift)
    assert can_pre_freeze_snapshot(b_drift, 16, wired=False, prior_mode="full") is False
    # Non-drift fault (FAULT_BAD) is 100% idempotent and safe to pre-freeze
    f_bad = FaultSpec(
        active=torch.tensor([[True]]),
        kind=torch.tensor([[FAULT_BAD]], dtype=torch.long),
        row_mask=torch.ones((1, 1, 12), dtype=torch.bool),
        mv_mask=torch.zeros((1, 1, 5), dtype=torch.bool),
        k0=torch.tensor([[10]], dtype=torch.long),
        dur=torch.tensor([[20]], dtype=torch.long),
        param=torch.tensor([[0.0]], dtype=torch.float32),
        flagged=torch.tensor([[True]]),
    )
    b_bad = b_std.with_faults(f_bad)
    assert can_pre_freeze_snapshot(b_bad, 16, wired=False, prior_mode="full") is True

    # Exposed CapSpec at k_sim > 0 rejected (k=0 masks mv_prev_ach_known), k_sim == 0 allowed
    cap_exp = CapSpec(
        active=torch.ones((1, 5), dtype=torch.bool),
        k0=torch.zeros((1, 5), dtype=torch.long),
        dur=torch.full((1, 5), 50, dtype=torch.long),
        cap_lo=torch.zeros((1, 5), dtype=torch.float32),
        cap_hi=torch.full((1, 5), 0.7, dtype=torch.float32),
        expose_obs=torch.tensor([True]),
        narrow_lim=torch.tensor([False]),
    )
    b_cap = copy.copy(b_std)
    b_cap.cap = cap_exp
    assert can_pre_freeze_snapshot(b_cap, 16, wired=False, prior_mode="full") is False
    assert can_pre_freeze_snapshot(b_cap, 0, wired=False, prior_mode="full") is True

    # Independent rb_mode rejected
    b_rb = copy.copy(b_std)
    b_rb.c = {**b_std.c, "rb_mode": torch.full((1, 5), 3, dtype=torch.long)}
    assert can_pre_freeze_snapshot(b_rb, 16, wired=False, prior_mode="full") is False

    # Wired batch rejected (even if caller forgot wired=True)
    cfg_w = SearchDistillConfig(use_work_order=True)
    tkt_w = replace(
        sample_search_ticket(0, cfg_w),
        domain="hflash_linear",
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        prior_mode="full",
        use_work_order=True,
        batch_size=1,
    )
    b_wired, _, meta_w = build_batch_for_search_ticket(tkt_w, steps=32)
    assert meta_w.get("wired") is True and b_wired.wiring_spec is not None
    assert can_pre_freeze_snapshot(b_wired, 16, wired=False, prior_mode="full") is False


def test_a3_coalesced_batch_reanalyze_speedup_vs_fragmented() -> None:
    policy, value_head = _make_tiny_policy(refresh=4, seed=55)
    search_cfg = SearchConfig(
        n_candidates=8,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=12,
        n_belief_worlds=1,
        use_bf16=False,
    )
    items_pf: list[SearchReplayItem] = []
    items_frag: list[SearchReplayItem] = []
    for idx in range(8):
        k_sim = 8 + idx * 4
        it_p, _, _, _ = _roll_and_capture_item(
            family="standard_v2",
            seed=5100 + idx,
            fork_tick=k_sim,
            policy=policy,
            quiet=True,
            prior_mode="full",
            pre_freeze=True,
        )
        it_f, _, _, _ = _roll_and_capture_item(
            family="standard_v2",
            seed=5100 + idx,
            fork_tick=k_sim,
            policy=policy,
            quiet=True,
            prior_mode="full",
            pre_freeze=False,
        )
        items_pf.append(it_p)
        items_frag.append(it_f)

    t0 = time.perf_counter()
    res_dense = reanalyze_items(
        items_pf,
        policy=policy,
        value_head=value_head,
        search_fn=search_at_fork,
        search_cfg=search_cfg,
        device="cpu",
        seed=888,
        current_iter=10,
    )
    t_dense = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_frag = reanalyze_items(
        items_frag,
        policy=policy,
        value_head=value_head,
        search_fn=search_at_fork,
        search_cfg=search_cfg,
        device="cpu",
        seed=888,
        current_iter=10,
    )
    t_frag = time.perf_counter() - t1

    assert res_dense["reanalyze_subgroups_count"] == 1
    assert res_frag["reanalyze_subgroups_count"] == 8
    assert t_dense < t_frag, f"Expected coalesced B=8 ({t_dense:.3f}s) faster than 8x B=1 ({t_frag:.3f}s)"


# ==============================================================================
# (b) Zero-Simulator Pre-Screen + Cached M5State Exact Bit-Parity & Skip Replay
# ==============================================================================
@pytest.mark.parametrize(
    "temporal_mode,pair_mem_mode",
    [
        ("gated_linear", "learned_gated"),
        ("gru_ms", "fixed_stats"),
    ],
)
def test_b_prescreen_cached_m5_state_exact_parity_and_skips_reconstruct(
    monkeypatch: pytest.MonkeyPatch,
    temporal_mode: str,
    pair_mem_mode: str,
) -> None:
    policy, value_head = _make_tiny_policy(
        temporal_mode=temporal_mode, pair_mem_mode=pair_mem_mode, refresh=4, seed=71
    )
    # Give value head non-zero weights so V_new is non-trivial!
    with torch.no_grad():
        value_head.logits_head.weight.normal_(mean=0.0, std=0.05)
        value_head.logits_head.bias.normal_(mean=0.0, std=0.05)

    items: list[SearchReplayItem] = []
    # Mix prefix_len = 0, 4, 8, 12, init_m5_state None vs non-None, and two shapes (12x5 & 6x3)
    configs = [
        ((12, 5, 2, 2), 0, 0, False),
        ((12, 5, 2, 2), 4, 4, False),
        ((12, 5, 2, 2), 8, 8, False),
        ((12, 5, 2, 2), 16, 8, True),
        ((12, 5, 2, 2), 12, 4, True),
        ((6, 3, 1, 1), 8, 8, False),
    ]
    for idx, (dims, ft, pk, use_init) in enumerate(configs):
        it, _, _, _ = _roll_and_capture_item(
            family="standard_v2",
            dims=dims,
            seed=6100 + idx,
            fork_tick=ft,
            prefix_keep=pk,
            policy=policy,
            quiet=True,
            prior_mode="full",
            pre_freeze=True,
            use_init_m5_state=use_init,
        )
        items.append(it)

    # Mutate policy weights so pre-screen runs under NEW weights!
    with torch.no_grad():
        for p in policy.cv_in.parameters():
            p.add_(0.08)

    policy.train(True)
    value_head.train(True)

    pre = prescreen_reanalyze_pool(policy, value_head, items, device="cpu", use_bf16=False)
    assert policy.training is True
    assert value_head.training is True

    ref_states = reconstruct_m5_states_for_items(policy, items, device="cpu", use_bf16=False)
    for it, st_ref in zip(items, ref_states):
        st_cached = pre.m5_state_pre_fork[id(it)]
        _assert_m5_state_exact(st_cached, st_ref, atol=1e-6)

        # Verify mu_new and V_new against independent single-item forward_sequence + value_head
        policy.eval()
        value_head.eval()
        with torch.no_grad():
            seq_1 = it.get_obs_full_seq_cpu()
            init_1 = (
                it.init_m5_state.detach().clone()
                if it.init_m5_state is not None
                else policy.init_state(1, it.ncv, it.nmv, device="cpu")
            )
            if init_1 is not None:
                init_1.cached_edge_proj = None
            mu_seq, _, st_end_1 = policy.forward_sequence(
                seq_1,
                it.prior.unsqueeze(0),
                torch.tensor([it.dt], dtype=torch.float32),
                init_state=init_1,
            )
            mu_ref = mu_seq[0, -1].float().clamp(-1.0, 1.0)
            v_ref = float(
                value_head.predict_value(
                    value_head.forward_from_state(policy, st_end_1.detach(), it.obs_v2_at_fork)
                )
                .reshape(-1)[0]
                .item()
            )
        policy.train(True)
        value_head.train(True)
        assert float((pre.mu_new[id(it)] - mu_ref).abs().max().item()) <= 1e-5
        assert pre.v_new[id(it)] is not None
        assert math.isclose(float(pre.v_new[id(it)]), v_ref, rel_tol=1e-4, abs_tol=1e-4)

    # Verify _run_reanalyze_subgroup skips reconstruct_m5_states_for_items when all items cached!
    reconstruct_calls: list[int] = []
    orig_reconstruct = rr.reconstruct_m5_states_for_items

    def _spy_reconstruct(*args: Any, **kwargs: Any) -> list[M5State]:
        reconstruct_calls.append(len(args[1]))
        return orig_reconstruct(*args, **kwargs)

    monkeypatch.setattr(rr, "reconstruct_m5_states_for_items", _spy_reconstruct)

    def _fake_search(policy: M5Policy, batch: ProcessBatch, *args: Any, **kwargs: Any) -> ForkSearchResult:
        return _make_fake_search_result(int(batch.n), int(batch.nmv))

    items_12x5 = [it for it in items if it.shape_key == (12, 5)]
    reanalyze_items(
        items_12x5,
        policy=policy,
        value_head=value_head,
        search_fn=_fake_search,
        search_cfg=SearchConfig(n_candidates=4, macro_len=2, horizon_ticks=4, use_bf16=False),
        device="cpu",
        seed=101,
        current_iter=5,
        cached_m5_states=pre.m5_state_pre_fork,
    )
    assert reconstruct_calls == [], f"Expected 0 reconstruct calls when all items cached, got {reconstruct_calls}"

    # Drop 1 item from cache (simulating an audit item drawn outside pre-screen pool P) -> ONLY 1 item reconstructed!
    partial_cache = {k: v for k, v in pre.m5_state_pre_fork.items() if k != id(items_12x5[-1])}
    reanalyze_items(
        items_12x5,
        policy=policy,
        value_head=value_head,
        search_fn=_fake_search,
        search_cfg=SearchConfig(n_candidates=4, macro_len=2, horizon_ticks=4, use_bf16=False),
        device="cpu",
        seed=102,
        current_iter=6,
        cached_m5_states=partial_cache,
    )
    assert reconstruct_calls == [1], f"Expected exactly 1 uncached item reconstructed, got {reconstruct_calls}"


# ==============================================================================
# (c) 80/20 Disjoint Split, Score Formula, Top2 Margin & Unbiased Audit Math
# ==============================================================================
def test_c1_score_formula_and_top2_margin_and_decision_changed_boundaries() -> None:
    policy, _ = _make_tiny_policy(refresh=4, seed=11)
    it, _, _, _ = _roll_and_capture_item(
        seed=7100,
        fork_tick=8,
        policy=policy,
        orig_q=10.0,
        best_q=8.0,
        improv=2.0,
        top2_margin_rel=0.05,
        orig_action_val=0.10,
        best_action_val=0.40,
        target_value=8.0,
    )
    it.unchanged_streak = 2
    it.auth_mask = torch.tensor([True, True, True, True, False], dtype=torch.bool)
    mu_new = torch.tensor([0.30, 0.30, 0.30, 0.30, 0.99], dtype=torch.float32)  # MV 4 is unauthorized -> masked!
    v_new = 25.0

    score, drift_orig = compute_decision_flip_score(it, mu_new=mu_new, v_new=v_new, age=100, rarity=2.0)
    # Exact closed-form verification:
    exp_drift = 0.20  # |0.30 - 0.10| averaged over 4 authorized MVs
    exp_gap = 0.10    # |0.30 - 0.40| averaged over 4 authorized MVs
    exp_val_err = abs(float(symlog(torch.tensor(25.0))) - float(symlog(torch.tensor(8.0))))
    exp_borderline = math.exp(-0.05 / 0.05)  # exp(-1)
    exp_rel_imp = 2.0 / 10.0
    exp_score = (
        (
            0.20
            + min(2.0, 2.5 * exp_drift + 1.5 * exp_gap)
            + min(1.5, 0.5 * exp_val_err)
            + 0.75 * exp_borderline
            + 0.50 * math.log1p(min(20.0, 4.0 * exp_rel_imp))
        )
        * (1.0 + 0.15 * 60.0)  # age clamped at 60!
        * (0.5**2)
        * 2.0
    )
    assert math.isclose(drift_orig, exp_drift, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(score, exp_score, rel_tol=1e-6, abs_tol=1e-6)

    # Top-2 margin calculation across borderline, clear separation, and single-survivor cases
    res_m = SimpleNamespace(
        cand_q=torch.tensor(
            [
                [10.0, 10.1, 15.0, 20.0],  # borderline: (10.1 - 10.0) / 10.0 = 0.01
                [10.0, 15.0, 20.0, 25.0],  # clear: (15.0 - 10.0) / 10.0 = 0.50
                [10.0, 10.01, 5.0, 4.0],   # only index 0 survived -> clear separation 1.0!
            ],
            dtype=torch.float32,
        ),
        cand_survived=torch.tensor(
            [
                [True, True, True, True],
                [True, True, True, True],
                [True, False, False, False],
            ],
            dtype=torch.bool,
        ),
        orig_q=torch.tensor([10.0, 10.0, 10.0], dtype=torch.float32),
    )
    margins = compute_top2_margin_rel(res_m, orig_scale_floor=0.05)
    assert math.isclose(margins[0], 0.01, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(margins[1], 0.50, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(margins[2], 1.00, rel_tol=1e-5, abs_tol=1e-5)

    # Verify all 3 disjuncts of `decision_changed` cleanly:
    # (1) action L1 / n_auth boundary: 0.039 -> unchanged, 0.041 -> changed (and unauthorized MV ignored!)
    it_act, _, _, _ = _roll_and_capture_item(seed=7101, fork_tick=4, policy=policy, best_action_val=0.0)
    it_act.auth_mask = torch.tensor([True, True, False, False, False], dtype=torch.bool)
    it_act.unchanged_streak = 0

    def _run_one(item_x: SearchReplayItem, best_vec: list[float], orig_q_v: float, best_q_v: float, surv_v: bool) -> None:
        def _fn(policy: M5Policy, batch: ProcessBatch, *args: Any, **kwargs: Any) -> ForkSearchResult:
            r = _make_fake_search_result(
                1, 5, orig_q=orig_q_v, best_q=best_q_v, cand_surv_row=[True, True, surv_v, True], best_idx_val=2
            )
            bv = torch.tensor([best_vec], dtype=torch.float32)
            r.best_action = bv
            r.elite_macro = bv[:, None, :].expand(1, 2, 5).clone()
            return r

        reanalyze_items([item_x], policy, None, _fn, SearchConfig(n_candidates=4, macro_len=2, use_bf16=False), "cpu", 1)

    # 0.039 on authorized MVs, huge 0.99 on unauthorized MVs -> NOT changed -> streak = 1
    _run_one(it_act, [0.039, 0.039, 0.99, 0.99, 0.99], 10.0, 9.95, True)
    assert it_act.unchanged_streak == 1
    # 0.041 delta on authorized MVs -> CHANGED -> streak resets to 0!
    _run_one(it_act, [0.081, 0.081, 0.0, 0.0, 0.0], 10.0, 9.95, True)
    assert it_act.unchanged_streak == 0

    # (2) survival_flipped with ZERO action delta and ZERO rel_improv -> CHANGED!
    it_act.unchanged_streak = 2
    it_act.best_survived = True
    _run_one(it_act, [0.081, 0.081, 0.0, 0.0, 0.0], 10.0, 10.0, False)
    assert it_act.best_survived is False
    assert it_act.unchanged_streak == 0

    # (3) rel_improv_new >= 0.03 with ZERO action delta and NO survival flip -> CHANGED!
    it_act.unchanged_streak = 3
    _run_one(it_act, [0.081, 0.081, 0.0, 0.0, 0.0], 10.0, 9.75, False)  # rel_improv = 0.025 < 0.03
    assert it_act.unchanged_streak == 4
    _run_one(it_act, [0.081, 0.081, 0.0, 0.0, 0.0], 10.0, 9.69, False)  # rel_improv = 0.031 >= 0.03
    assert it_act.unchanged_streak == 0


def test_c2_disjoint_80_20_split_and_unbiased_full_population_audit() -> None:
    policy, value_head = _make_tiny_policy(refresh=4, seed=21)
    buf = SearchReplayBuffer(max_items=200)
    for i in range(60):
        it, _, _, _ = _roll_and_capture_item(
            seed=7200 + i,
            fork_tick=4,
            policy=policy,
            created_iter=1,
            orig_action_val=0.8 if i < 15 else 0.0,
            best_action_val=0.8 if i < 15 else 0.0,
            top2_margin_rel=0.005 if i < 15 else 1.0,
        )
        buf.add(it)

    # Check exact (N_tgt, N_audit) splits across batch sizes & audit_fracs
    for n_req, af, exp_tgt, exp_aud in [
        (1, 0.20, 1, 0),
        (2, 0.20, 1, 1),
        (5, 0.20, 4, 1),
        (10, 0.20, 8, 2),
        (20, 0.20, 16, 4),
        (24, 0.20, 19, 5),
        (10, 0.0, 10, 0),
        (10, 1.0, 0, 10),
    ]:
        sel = buf.select_targeted_for_reanalyze(
            n_req,
            current_iter=10,
            policy=policy,
            value_head=value_head,
            device="cpu",
            min_age=3,
            audit_frac=af,
            pool_mult=4,
            rng=1234,
        )
        assert len(sel.targeted_items) == exp_tgt, f"n_req={n_req} af={af}: got {len(sel.targeted_items)} != {exp_tgt}"
        assert len(sel.audit_items) == exp_aud, f"n_req={n_req} af={af}: got {len(sel.audit_items)} != {exp_aud}"
        assert len(sel.selected_items) == exp_tgt + exp_aud
        tgt_ids = {id(x) for x in sel.targeted_items}
        aud_ids = {id(x) for x in sel.audit_items}
        assert tgt_ids.isdisjoint(aud_ids), "Targeted and Random Audit slices MUST be strictly disjoint!"

    # Verify Random Audit samples from ALL remaining eligible items (NOT restricted to pool P)!
    # With n_items=5, pool_mult=2 -> pool P has 10 items out of 60; across 40 seeds, Audit MUST hit items outside P!
    audit_outside_pool_hits = 0
    for s in range(40):
        sel = buf.select_targeted_for_reanalyze(
            5,
            current_iter=10,
            policy=policy,
            value_head=value_head,
            device="cpu",
            min_age=3,
            audit_frac=0.20,
            pool_mult=2,
            rng=9000 + s,
        )
        assert sel.pool_size == 10
        pool_scored_ids = set(sel.scores.keys())
        for ait in sel.audit_items:
            if id(ait) not in pool_scored_ids:
                audit_outside_pool_hits += 1
    assert audit_outside_pool_hits >= 20, (
        f"Expected unbiased Random Audit to draw frequently from outside pool P, got {audit_outside_pool_hits}/40"
    )


# ==============================================================================
# (d) Positive Targeting Lift + Cooldown Decay + Adaptive Cadence Backoff/Snap-Back
# ==============================================================================
def test_d_positive_targeting_lift_cooldown_and_adaptive_cadence(tmp_path: Path) -> None:
    policy, value_head = _make_tiny_policy(refresh=4, seed=33)
    # Zero out action head so current policy predicts ~0.0 everywhere
    with torch.no_grad():
        for p in policy.mu_head.parameters():
            p.zero_()
        value_head.logits_head.weight.zero_()
        value_head.logits_head.bias.zero_()

    buf = SearchReplayBuffer(max_items=200)
    stale_ids: set[int] = set()
    fresh_ids: set[int] = set()

    # 16 stale/drifted items (old policy was +0.85, borderline margin 0.01, high target_value)
    # vs 64 converged items (old policy ~0.0, best ~0.0, large margin 1.0, low target_value)
    for i in range(80):
        is_stale = i < 16
        it, _, _, _ = _roll_and_capture_item(
            seed=8000 + i,
            fork_tick=4,
            policy=policy,
            created_iter=1 if is_stale else 5,
            orig_action_val=0.85 if is_stale else 0.0,
            best_action_val=0.85 if is_stale else 0.0,
            orig_q=12.0 if is_stale else 1.0,
            best_q=10.0 if is_stale else 1.0,
            improv=2.0 if is_stale else 0.0,
            top2_margin_rel=0.01 if is_stale else 1.0,
            target_value=50.0 if is_stale else 0.0,
        )
        buf.add(it)
        if is_stale:
            stale_ids.add(id(it))
        else:
            fresh_ids.add(id(it))

    # Deterministic search oracle: stale items flip their best action (0.85 -> -0.50) & gain +3.0;
    # fresh items keep best_action=0.0 with 0.0 improv (decision unchanged!).
    def _oracle_search(policy: M5Policy, batch: ProcessBatch, *args: Any, **kwargs: Any) -> ForkSearchResult:
        elite_prev = kwargs["elite_macro_prev"]  # (B, L, M)
        b_n, _, m_n = elite_prev.shape
        cand_t0 = torch.zeros((b_n, 4, m_n), dtype=torch.float32)
        best_act = torch.zeros((b_n, m_n), dtype=torch.float32)
        orig_q = torch.full((b_n,), 1.0, dtype=torch.float32)
        best_q = torch.full((b_n,), 1.0, dtype=torch.float32)
        improv = torch.zeros((b_n,), dtype=torch.float32)
        for u in range(b_n):
            if float(elite_prev[u, 0].abs().mean().item()) > 0.4:
                best_act[u].fill_(-0.50)
                cand_t0[u, 2].fill_(-0.50)
                orig_q[u] = 10.0
                best_q[u] = 7.0
                improv[u] = 3.0
        cand_macro = cand_t0[:, :, None, :].expand(b_n, 4, 2, m_n).clone()
        cand_q = torch.stack([orig_q, orig_q + 0.5, best_q, best_q + 0.5], dim=1)
        cand_w = torch.zeros((b_n, 4), dtype=torch.float32)
        cand_w[:, 2] = 1.0
        return ForkSearchResult(
            cand_actions_t0=cand_t0,
            cand_macro=cand_macro,
            cand_q=cand_q,
            cand_rollout_cost=cand_q.clone(),
            cand_tail_value=torch.zeros_like(cand_q),
            cand_survived=torch.ones((b_n, 4), dtype=torch.bool),
            cand_survival_ticks=torch.full((b_n, 4), 16, dtype=torch.long),
            cand_weights=cand_w,
            sample_confidence=torch.where(improv > 0, torch.full((b_n,), 0.8), torch.zeros((b_n,))),
            best_idx=torch.full((b_n,), 2, dtype=torch.long),
            best_action=best_act,
            orig_q=orig_q,
            best_q=best_q,
            improvement_over_orig=improv,
            target_value=best_q.clone(),
            elite_macro=cand_macro[:, 2].clone(),
            belief_weights=torch.ones((b_n, 1), dtype=torch.float32),
            belief_entropy=torch.zeros((b_n,), dtype=torch.float32),
            cand_kinds=("original", "hold", "best", "other"),
            stats={"h_roll_eff": 16.0},
        )

    sel = buf.select_targeted_for_reanalyze(
        20,
        current_iter=20,
        policy=policy,
        value_head=value_head,
        device="cpu",
        min_age=3,
        audit_frac=0.20,
        pool_mult=4,
        rng=42,
    )
    assert len(sel.targeted_items) == 16
    assert len(sel.audit_items) == 4
    # All 16 stale items should be ranked at the very top of Targeted!
    assert sum(1 for it in sel.targeted_items if id(it) in stale_ids) == 16

    res = buf.reanalyze_items(
        sel.selected_items,
        policy=policy,
        value_head=value_head,
        search_fn=_oracle_search,
        search_cfg=SearchConfig(n_candidates=4, macro_len=2, use_bf16=False),
        device="cpu",
        seed=42,
        current_iter=20,
        cached_m5_states=sel.cached_m5_states,
        item_roles=sel.item_roles,
    )
    assert res["reanalyze_tgt_n"] == 16
    assert res["reanalyze_audit_n"] == 4
    assert math.isclose(res["reanalyze_tgt_change_rate"], 1.0, abs_tol=1e-6)
    assert math.isclose(res["reanalyze_audit_change_rate"], 0.0, abs_tol=1e-6)
    assert math.isclose(res["reanalyze_targeting_lift"], 1.0 / 0.01, rel_tol=1e-5)
    assert res["reanalyze_tgt_improv"] > res["reanalyze_audit_improv"]
    assert res["reanalyze_subgroups_count"] == 1  # Targeted + Audit coalesced into 1 dense batch!

    # Cooldown verification: unchanged audit items incremented streak 0 -> 1 and their score halved!
    for ait in sel.audit_items:
        assert ait.unchanged_streak == 1
        s_streak0, _ = compute_decision_flip_score(
            replace(ait, unchanged_streak=0), mu_new=torch.zeros(5), v_new=0.0, age=15, rarity=1.0
        )
        s_streak1, _ = compute_decision_flip_score(
            ait, mu_new=torch.zeros(5), v_new=0.0, age=15, rarity=1.0
        )
        assert math.isclose(s_streak1, 0.5 * s_streak0, rel_tol=1e-6)
    for tit in sel.targeted_items:
        assert tit.unchanged_streak == 0  # changed -> reset to 0!

    # Self-regulating adaptive cadence: base=10 -> int(1.6*10)=16 -> int(2.4*10)=24 -> snap back to 10!
    change_mode = {"flip": False}

    def _cadence_search(policy: M5Policy, batch: ProcessBatch, *args: Any, **kwargs: Any) -> ForkSearchResult:
        b_n, m_n = int(batch.n), int(batch.nmv)
        if change_mode["flip"]:
            return _make_fake_search_result(b_n, m_n, orig_act=0.0, best_act=0.6, orig_q=10.0, best_q=7.0)
        return _make_fake_search_result(b_n, m_n, orig_act=0.0, best_act=0.0, orig_q=1.0, best_q=1.0)

    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "cadence"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        reanalyze_every=10,
        reanalyze_batch_size=5,
        reanalyze_min_age=0,
        targeted_reanalyze=True,
        reanalyze_audit_frac=0.20,
        reanalyze_adaptive_cadence=True,
        device="cpu",
        seed=555,
    )
    eng = M5SearchDistillEngine(cfg, search_fn=_cadence_search)
    for j in range(10):
        it_c, _, _, _ = _roll_and_capture_item(
            seed=8500 + j, fork_tick=4, policy=eng.wrapper.policy, created_iter=1, best_action_val=0.0
        )
        eng.replay_buffer.add(it_c)

    assert eng.effective_reanalyze_every == 10
    # 3 consecutive low-change cycles (steps 10, 20, 30) -> back off to 16
    r10 = eng.maybe_reanalyze(10)
    assert r10["reanalyze_n"] == 5 and r10["reanalyze_tgt_change_rate"] == 0.0 and eng.effective_reanalyze_every == 10
    r20 = eng.maybe_reanalyze(20)
    assert r20["reanalyze_n"] == 5 and eng.effective_reanalyze_every == 10
    r30 = eng.maybe_reanalyze(30)
    assert r30["reanalyze_n"] == 5 and eng.effective_reanalyze_every == 16
    assert r30["reanalyze_effective_every"] == 16

    # Steps 40 and 45 must skip (< 16 steps since step 30); step 46 fires!
    assert eng.maybe_reanalyze(40)["reanalyze_n"] == 0
    assert eng.maybe_reanalyze(45)["reanalyze_n"] == 0
    assert eng.maybe_reanalyze(46)["reanalyze_n"] == 5 and eng.effective_reanalyze_every == 16
    assert eng.maybe_reanalyze(62)["reanalyze_n"] == 5 and eng.effective_reanalyze_every == 16
    r78 = eng.maybe_reanalyze(78)
    assert r78["reanalyze_n"] == 5 and eng.effective_reanalyze_every == 24

    # Steps 94 and 101 must skip (< 24 steps since step 78); step 102 fires & snaps back on high change!
    assert eng.maybe_reanalyze(94)["reanalyze_n"] == 0
    assert eng.maybe_reanalyze(101)["reanalyze_n"] == 0
    # Save & reload checkpoint mid-backoff to verify state persistence!
    eng.save_checkpoint(101)
    eng2 = M5SearchDistillEngine(cfg, search_fn=_cadence_search)
    eng2.load_checkpoint(eng.last_ckpt_path)
    assert eng2.effective_reanalyze_every == 24
    assert eng2._last_reanalyze_step == 78

    change_mode["flip"] = True
    r102 = eng.maybe_reanalyze(102)
    assert r102["reanalyze_n"] == 5
    assert r102["reanalyze_tgt_change_rate"] >= 0.25
    assert eng.effective_reanalyze_every == 10  # snapped back immediately!
    assert eng.maybe_reanalyze(111)["reanalyze_n"] == 0
    assert eng.maybe_reanalyze(112)["reanalyze_n"] == 5


# ==============================================================================
# (e) End-to-End Engine Training + CLI Flags + metrics.jsonl + Backward Compat
# ==============================================================================
def test_e_end_to_end_engine_cli_and_metrics_jsonl(tmp_path: Path) -> None:
    # 1. Verify CLI defaults & opt-in flags (legacy / v4 / v42 stay opt-in False!)
    ap = build_arg_parser()
    cfg_def = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_def.targeted_reanalyze is False
    assert math.isclose(cfg_def.reanalyze_audit_frac, 0.20)
    assert cfg_def.reanalyze_adaptive_cadence is False

    cfg_v42 = args_to_search_distill_config(ap.parse_args(["--v42-flagship"]))
    assert cfg_v42.targeted_reanalyze is False
    assert math.isclose(cfg_v42.reanalyze_audit_frac, 0.20)
    assert cfg_v42.reanalyze_adaptive_cadence is False

    cfg_v43 = args_to_search_distill_config(
        ap.parse_args(
            [
                "--targeted-reanalyze",
                "--reanalyze-audit-frac",
                "0.25",
                "--reanalyze-adaptive-cadence",
            ]
        )
    )
    assert cfg_v43.targeted_reanalyze is True
    assert math.isclose(cfg_v43.reanalyze_audit_frac, 0.25)
    assert cfg_v43.reanalyze_adaptive_cadence is True

    # 2. End-to-end 4-iteration real-Hflash training loop with targeted_reanalyze=True
    out_dir = tmp_path / "e2e_targeted"
    cfg = SearchDistillConfig(
        out_dir=str(out_dir),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        max_batch_mother=2,
        episode_steps=16,
        max_prehistory=4,
        use_work_order=False,
        use_mother_graph=False,
        n_candidates=4,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=8,
        n_forks_per_ep=2,
        n_belief_worlds=2,
        reanalyze_store_frac=1.0,
        reanalyze_every=2,
        reanalyze_batch_size=4,
        reanalyze_min_age=0,
        targeted_reanalyze=True,
        reanalyze_audit_frac=0.20,
        reanalyze_adaptive_cadence=True,
        distill_updates=1,
        distill_batch_size=4,
        prefix_grad_len=4,
        iters=4,
        eval_every=0,
        full_eval_every=0,
        final_full_eval=False,
        save_every=4,
        device="cpu",
        seed=9091,
    )
    eng = M5SearchDistillEngine(cfg)
    summary = eng.train()
    assert summary["completed_step"] == 4

    metrics_rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics_rows) == 4
    required_keys = (
        "reanalyze_tgt_change_rate",
        "reanalyze_audit_change_rate",
        "reanalyze_targeting_lift",
        "reanalyze_tgt_improv",
        "reanalyze_audit_improv",
        "reanalyze_subgroups_count",
        "reanalyze_effective_every",
    )
    for row in metrics_rows:
        for k in required_keys:
            assert k in row, f"Missing {k!r} in metrics.jsonl row!"
            assert math.isfinite(float(row[k]))
    # Steps 2 and 4 ran targeted Reanalyze
    assert metrics_rows[1]["reanalyze_n"] > 0
    assert metrics_rows[1]["reanalyze_subgroups_count"] >= 1
    # Verify any unwired full-prior snapshot stored by collect_search_step was pre-frozen
    full_unwired_snaps = [
        it
        for it in eng.replay_buffer.items
        if it.has_reanalyze_snapshot and (not it.wired) and it.prior_mode == "full"
    ]
    if full_unwired_snaps:
        assert any(it.is_pre_frozen for it in full_unwired_snaps)
        assert all(math.isfinite(it.top2_margin_rel) and it.top2_margin_rel >= 0.0 for it in full_unwired_snaps)
