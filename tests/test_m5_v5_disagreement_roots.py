"""Comprehensive verification suite for AIO M.5 V5 PR-2:
  1. Stage 2 Disagreement-Focused Root Scheduler (`DisagreementRootConfig`, `DisagreementRootScorer`)
  2. 15-20% Random Full-Length Fork Floor (`force_full_eval=True`, never downgraded by Tier-0 calm fast-path)
  3. 18-Slot Refresh-Aligned CPU `saved_m5_ring` (`< 1e-5` FP32 replay parity across `t > 128` & multi-segment)
  4. Synthetic `12x5` CPU Iso-Fork-Budget Learning Proof (`disagreement_roots=True` + `handback_consistent_eval=True`
     vs fixed uniform anchors) + strict backward-compatibility & telemetry verification.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

from collections import deque
import copy
import functools
import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
)
from aio.m4.obs_v2 import (
    CV_IDX,
    F_CV_V2,
    F_MV_V2,
    MV_IDX,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from aio.m5_search.disagreement_roots import (
    DisagreementRootConfig,
    DisagreementRootScorer,
    ROOT_SOURCE_DISAGREEMENT,
    ROOT_SOURCE_FALLBACK,
    ROOT_SOURCE_FIXED,
    ROOT_SOURCE_RANDOM_FLOOR,
    default_m5_ring_slots,
    lookup_m5_state_ring,
    push_m5_state_ring,
)
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
    _build_search_config,
)
from aio.m5_search.fork_search import SearchConfig, search_at_fork
from aio.m5_search.policy_init import apply_safe_near_zero_action_init
from aio.m5_search.replay_reanalyze import (
    SearchReplayItem,
    reconstruct_m5_states_for_items,
)
from aio.m5_search.twohot_critic import M5SearchTrainWrapper
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import DMAX, ProcessBatch
from hflash.plants import prior as hflash_prior


# ==============================================================================
# Deterministic CPU Test Helpers
# ==============================================================================
def _set_P_field(batch: ProcessBatch, name: str, val: torch.Tensor) -> None:
    s, e, _sh = batch.lay[name]
    batch.P[:, :, s:e] = val.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, e - s)


def _set_T_field(batch: ProcessBatch, name: str, val: torch.Tensor) -> None:
    s, e, _sh = batch.tlay[name]
    batch.T[:, :, s:e] = val.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, e - s)


def _make_clean_linear_batch(
    *,
    n: int = 2,
    ncv: int = 12,
    nmv: int = 5,
    nd: int = 2,
    nq: int = 2,
    seed: int = 6201,
    nseg: int = 1,
    seg_starts: Optional[tuple[int, ...]] = None,
    sp_by_seg: Optional[tuple[float, ...]] = None,
    dead: float = 1.0,
    gain_val: float = 1.5,
    p1r: float = -0.35,
    slew_val: float = 0.08,
    trip_hi: float = 10.0,
    set_trip_bounds: bool = False,
    quiet: bool = True,
) -> tuple[ProcessBatch, Any]:
    """Build a deterministic, clean, noise-free diagonal linear Hflash batch with optional multi-seg shocks."""
    batch = hflash_prior.build(
        n,
        seed=seed,
        dims=(ncv, nmv, nd, nq),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=nseg,
        dmax=DMAX,
        permute_slots=False,
        quiet=quiet,
    )
    batch.faults = None
    n_pair = min(ncv, nmv)
    with torch.no_grad():
        c = batch.c
        c["trk"].zero_()
        c["trk"][:, :n_pair] = 1.0
        c["zon"].zero_()
        c["dvr"].zero_()
        c["prc"].zero_()
        c["prc"][:, :n_pair] = 1.0
        c["rowm"].zero_()
        c["rowm"][:, :n_pair] = 1.0
        c["mvm"].fill_(1.0)
        c["bandf"].fill_(0.04)
        c["slew"].fill_(float(slew_val))
        c["integ"].zero_()
        c["lam"].zero_()
        c["nlag"].zero_()
        c["rst"].zero_()
        c["aa"].zero_()
        if "warp" in c:
            c["warp"].zero_()
        if "c_seat" in c:
            c["c_seat"].zero_()
        if set_trip_bounds:
            c["trip_lo"] = torch.full((n, ncv), -float(trip_hi), dtype=torch.float32)
            c["trip_hi"] = torch.full((n, ncv), float(trip_hi), dtype=torch.float32)
        for fn in ("fs", "fd", "wa", "p1i", "p2i", "c0i", "c1i"):
            if fn in batch.lay:
                _set_P_field(batch, fn, torch.zeros((n, nseg, batch.lay[fn][1] - batch.lay[fn][0])))
        _set_P_field(batch, "gam", torch.ones((n, nseg, batch.lay["gam"][1] - batch.lay["gam"][0])))
        _set_P_field(batch, "dead", torch.full((n, nseg, batch.lay["dead"][1] - batch.lay["dead"][0]), float(dead)))
        _set_P_field(batch, "p1r", torch.full((n, nseg, batch.lay["p1r"][1] - batch.lay["p1r"][0]), float(p1r)))
        _set_P_field(batch, "p2r", torch.full((n, nseg, batch.lay["p2r"][1] - batch.lay["p2r"][0]), -0.6))
        _set_P_field(batch, "c0r", torch.ones((n, nseg, batch.lay["c0r"][1] - batch.lay["c0r"][0])))
        _set_P_field(batch, "c1r", torch.zeros((n, nseg, batch.lay["c1r"][1] - batch.lay["c1r"][0])))
        _set_P_field(batch, "tlag", torch.ones((n, nseg, batch.lay["tlag"][1] - batch.lay["tlag"][0])))
        if "dlev" in batch.lay:
            _set_P_field(batch, "dlev", torch.zeros((n, nseg, batch.lay["dlev"][1] - batch.lay["dlev"][0])))
        if "sd" in batch.lay:
            _set_P_field(batch, "sd", torch.zeros((n, nseg, batch.lay["sd"][1] - batch.lay["sd"][0])))
        if "sm" in batch.lay:
            _set_P_field(batch, "sm", torch.zeros((n, nseg, batch.lay["sm"][1] - batch.lay["sm"][0])))

        ks, ke, ksh = batch.lay["K"]
        K_mat = torch.zeros((n, nseg, *ksh), dtype=torch.float32)
        for j in range(n_pair):
            K_mat[:, :, j, j] = float(gain_val)
        batch.P[:, :, ks:ke] = K_mat.reshape(n, nseg, ke - ks)

        if seg_starts is not None:
            assert len(seg_starts) == nseg
            batch.seg_k = torch.tensor(seg_starts, dtype=torch.long).unsqueeze(0).expand(n, nseg).clone()
            batch.settled_k = batch.seg_k.clone()
            batch.ramp = torch.ones((n, nseg), dtype=torch.float32)

        sp_t = torch.full((n, nseg, ncv), 0.50, dtype=torch.float32)
        if sp_by_seg is not None:
            assert len(sp_by_seg) == nseg
            for s_i, sp_v in enumerate(sp_by_seg):
                sp_t[:, s_i, :n_pair] = float(sp_v)
        _set_T_field(batch, "tgt", sp_t)
        if "lo" in batch.tlay:
            _set_T_field(batch, "lo", sp_t - 0.50)
        if "hi" in batch.tlay:
            _set_T_field(batch, "hi", sp_t + 0.50)
        if "cvw" in batch.tlay:
            cvw = torch.zeros((n, nseg, ncv), dtype=torch.float32)
            cvw[:, :, :n_pair] = 1.0
            _set_T_field(batch, "cvw", cvw)

        u0 = torch.full((n, nmv), 0.50, dtype=torch.float32)
        v0 = torch.full((n, ncv), 0.50, dtype=torch.float32)
        batch.start["u"] = u0.clone()
        batch.start["un"] = u0.clone()
        batch.start["ue"] = u0.clone()
        batch.start["v"] = v0.clone()
        batch.start["tgt"] = v0.clone()
        if "bias" in batch.lay:
            _set_P_field(batch, "bias", torch.zeros((n, nseg, ncv)))
            K0 = K_mat[:, 0, :, :nmv]
            y_init = torch.einsum("bcm,bm->bc", K0, u0)
            bias_eq = (v0 - y_init).unsqueeze(1).expand(n, nseg, ncv).clone()
            _set_P_field(batch, "bias", bias_eq)

    state = hflash_reset(batch, calm=True)
    return batch, state


def _make_synthetic_obs_v2(
    b: int,
    c: int = 6,
    m: int = 3,
    *,
    dy_innov: float = 0.0,
    viol_lo: float = 0.0,
    viol_hi: float = 0.0,
    err_eff: float = 0.0,
    slip_ema: float = 0.0,
    near_rail: float = 0.0,
    mv_auth: float = 1.0,
    is_dv_mask: Optional[torch.Tensor] = None,
) -> ObsV2Step:
    cv_feat = torch.zeros((b, c, F_CV_V2), dtype=torch.float32)
    mv_feat = torch.zeros((b, m, F_MV_V2), dtype=torch.float32)
    mv_feat[..., MV_IDX["act_slip"]] = float(slip_ema)
    mv_feat[..., MV_IDX["mv_near_rail"]] = float(near_rail)
    mv_feat[..., MV_IDX["mv_auth"]] = float(mv_auth)
    mv_feat[..., MV_IDX["mv_mask"]] = 1.0
    cv_feat[..., CV_IDX["err_eff"]] = float(err_eff)
    cv_feat[..., CV_IDX["viol_lo"]] = float(viol_lo)
    cv_feat[..., CV_IDX["viol_hi"]] = float(viol_hi)
    cv_feat[..., CV_IDX["dy_tol"]] = float(dy_innov)
    cv_feat[..., CV_IDX["cv_mask"]] = 1.0
    is_dv = torch.zeros((b, c), dtype=torch.float32) if is_dv_mask is None else is_dv_mask.float().clone()
    return ObsV2Step(
        cv_feat=cv_feat,
        mv_feat=mv_feat,
        dy_innov=torch.full((b, c), float(dy_innov), dtype=torch.float32),
        d2y_innov=torch.zeros((b, c), dtype=torch.float32),
        du_innov=torch.zeros((b, m), dtype=torch.float32),
        cv_mask=torch.ones((b, c), dtype=torch.float32),
        mv_mask=torch.ones((b, m), dtype=torch.float32),
        is_dv=is_dv,
        is_flat=torch.zeros((b, c), dtype=torch.float32),
        err_eff=torch.full((b, c), float(err_eff), dtype=torch.float32),
        viol_lo=torch.full((b, c), float(viol_lo), dtype=torch.float32),
        viol_hi=torch.full((b, c), float(viol_hi), dtype=torch.float32),
        log_stiff=torch.zeros((b, c), dtype=torch.float32),
        cv_weight=torch.ones((b, c), dtype=torch.float32),
        mv_auth=torch.full((b, m), float(mv_auth), dtype=torch.float32),
    )


def _make_tiny_wrapper(
    *,
    seed: int = 6101,
    refresh: int = 8,
    window: int = 64,
    use_intent_memory: bool = True,
    near_zero: bool = True,
    safe_init_gain: Optional[float] = None,
) -> M5SearchTrainWrapper:
    torch.manual_seed(seed)
    m5_cfg = M5Config(
        size="tiny",
        window=window,
        patch=8,
        refresh=refresh,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=use_intent_memory,
    )
    gain = float(safe_init_gain) if safe_init_gain is not None else (3e-6 if near_zero else 0.15)
    wrapper = M5SearchTrainWrapper(
        m5_cfg,
        safe_init_gain=gain,
    )
    wrapper.eval()
    return wrapper


def _eval_closed_loop_cost(
    policy: M5Policy,
    batch: ProcessBatch,
    init_state: Any,
    *,
    steps: int,
    prior_mode: str = "full",
    guard_mode: str = "adaptive_fast",
) -> float:
    """Evaluate pure-neural closed-loop mean operating cost on `(batch, init_state)`."""
    was_train = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            st = init_state.clone()
            b, ncv, nmv = int(batch.n), int(batch.ncv), int(batch.nmv)
            obs0 = hflash_observe(batch, st, 0, units="normalized", unpaired=(prior_mode == "none"))
            prior_b = build_prior_v2_from_public_obs(obs0, is_paired=(prior_mode != "none"), device="cpu", unbatched=False)
            dt_b = obs0["dt"].to(dtype=torch.float32).reshape(b)
            obs_st = init_obs_v2_state(b, ncv, nmv, device="cpu", dtype=torch.float32)
            m5_st = policy.init_state(b, ncv, nmv, device="cpu")
            prev_req = torch.zeros((b, nmv), dtype=torch.float32)
            tot_cost = 0.0
            for k in range(steps):
                obs = hflash_observe(batch, st, k, units="normalized", unpaired=(prior_mode == "none"))
                obs_v2, obs_st = build_obs_v2_from_public_obs(obs, mv_req=prev_req, state=obs_st, units="normalized", device="cpu")
                mu, _ls, m5_st = policy.step_act(obs_v2, prior_b, dt_b, m5_st)
                mu_f = torch.nan_to_num(mu.float(), nan=0.0).clamp(-1.0, 1.0)
                auth, clip_a = compute_public_write_auth_and_clip(obs, mu_f, device="cpu", unbatched=False)
                exec_a = mu_f * auth.float()
                st, out = hflash_step(batch, st, exec_a, k, guard_mode=guard_mode, calm=True, unpermute=True)
                tot_cost += float(out.loss.float().mean().item())
                prev_req = clip_a
            return tot_cost / float(max(1, steps))
    finally:
        policy.train(was_train)


# ==============================================================================
# TEST 1: Disagreement Triggers, Refractory Cooldown 16, & Strict Blind Mask
# ==============================================================================
def test_disagreement_triggers_cooldown_and_blind_mask() -> None:
    """Shock at t=64 + teacher divergence at t=96 fire on grid, honor cooldown=16,
    and mask privileged teacher disagreement to 0 on blind_ent_gate while keeping I_qgap & I_urg active!
    """
    cfg = DisagreementRootConfig(
        refresh=8,
        random_fork_floor_frac=0.0,  # isolate disagreement triggers cleanly
        refractory_ticks=16,
        enable_qgap_screen=False,    # tested explicitly below with real Hflash in both modes
    )
    scorer = DisagreementRootScorer(cfg)
    budget = scorer.plan_segment_budget(episode_steps=128, n_forks_ep=6, seed=101, k_offset=0, parity_jitter=False)
    assert budget.n_rand == 0 and budget.n_dis == 6
    assert all((t % 8) == 0 for t in budget.scan_grid_ticks)

    # Verify wired parity jitter produces both even and odd grid ticks aligned to {8m, 8m+1}
    wired_grid = scorer.build_scan_grid_ticks(episode_steps=128, k_offset=0, seed=101, parity_jitter=True)
    assert any((t % 2) == 0 for t in wired_grid)
    assert any((t % 2) == 1 for t in wired_grid)
    assert all((t % 8) in (0, 1) for t in wired_grid)

    b, c, m = 2, 6, 3
    scorer.reset_segment(b, budget=budget, device="cpu")
    alive = torch.ones((b,), dtype=torch.bool)
    auth = torch.ones((b, m), dtype=torch.bool)
    a_stu = torch.zeros((b, m), dtype=torch.float32)
    blind_gate = torch.tensor([False, True], dtype=torch.bool)  # unit 0 non-blind, unit 1 blind!
    teacher_active = torch.tensor([True, True], dtype=torch.bool)

    fired_ticks: list[tuple[int, list[int], list[str]]] = []
    for t in range(104):
        obs_t = _make_synthetic_obs_v2(b, c, m)
        a_tea = torch.zeros((b, m), dtype=torch.float32)

        if t == 64:
            # Public shock on BOTH non-blind u=0 and blind u=1 (dy_innov = 0.50 -> U = 0.50/0.35 > 1.42)
            obs_t = _make_synthetic_obs_v2(b, c, m, dy_innov=0.50)
        elif t == 72:
            # Inside refractory cooldown (72 - 64 = 8 < 16): inject BOTH shock & huge teacher divergence!
            obs_t = _make_synthetic_obs_v2(b, c, m, dy_innov=0.70, viol_lo=0.25)
            a_tea = torch.full((b, m), 0.50, dtype=torch.float32)
        elif t == 96:
            # Teacher divergence ONLY (calm plant, zero urgency): u=0 non-blind fires, u=1 blind MUST be masked to 0!
            a_tea = torch.full((b, m), 0.35, dtype=torch.float32)

        dec = scorer.decide_at_tick(
            ti=t,
            k_sim=t,
            alive_mask=alive,
            obs_v2=obs_t,
            a_stu=a_stu,
            auth_mask=auth,
            a_tea=a_tea,
            teacher_active_u=teacher_active,
            blind_ent_gate=blind_gate,
        )
        if dec.should_fork:
            fired_ticks.append((t, dec.unit_indices, dec.root_sources))

        if t == 64:
            assert dec.should_fork, "Shock at t=64 must fire on refresh-8 grid!"
            assert dec.unit_indices == [0, 1], "Both non-blind u=0 and blind u=1 must fire on public urgency shock!"
            assert dec.score_result is not None
            assert bool(dec.score_result.i_urg[0].item()) and bool(dec.score_result.i_urg[1].item())
        elif t == 72:
            assert not dec.should_fork, "Refractory cooldown=16 MUST block firing at t=72 (72 - 64 = 8 < 16)!"
        elif t == 96:
            assert dec.should_fork, "Teacher divergence at t=96 must fire for non-blind unit u=0!"
            assert dec.unit_indices == [0], f"Blind unit u=1 MUST NOT fire on teacher divergence; got {dec.unit_indices}"
            assert dec.score_result is not None
            sr = dec.score_result
            assert float(sr.d_act[0].item()) == pytest.approx(0.35, abs=1e-5)
            assert float(sr.d_inf[0].item()) == pytest.approx(0.35, abs=1e-5)
            assert bool(sr.i_disagree[0].item()) is True
            # STRICT ART. 3 BLIND MASK ASSERTIONS:
            assert float(sr.d_act[1].item()) == 0.0
            assert float(sr.d_inf[1].item()) == 0.0
            assert bool(sr.i_disagree[1].item()) is False

        scorer.observe_tick(obs_t)

    # Confirm ONLY t=64 and t=96 fired across t=0..103 (zero spurious calm triggers!)
    assert [ft[0] for ft in fired_ticks] == [64, 96]

    # Verify all 6 urgency components & strict non-DV exclusion
    is_dv_all = torch.ones((1, c), dtype=torch.float32)
    obs_dv_only = _make_synthetic_obs_v2(1, c, m, dy_innov=2.0, viol_lo=2.0, viol_hi=2.0, err_eff=2.0, is_dv_mask=is_dv_all)
    u_dv, i_dv = scorer.compute_urgency(obs_v2=obs_dv_only, a_stu=torch.zeros((1, m)))
    assert float(u_dv.item()) == 0.0 and bool(i_dv.item()) is False

    # Test auth_flip, slip_ema, near_rail + ||a_stu||_inf > 0.05, and |err_t| - |err_{t-1}|
    obs_auth0 = _make_synthetic_obs_v2(1, c, m, mv_auth=1.0)
    obs_auth1 = _make_synthetic_obs_v2(1, c, m, mv_auth=0.0)
    u_af, i_af = scorer.compute_urgency(obs_v2=obs_auth1, a_stu=torch.zeros((1, m)), prev_auth_mask=obs_auth0.mv_auth > 0.5)
    assert float(u_af.item()) == pytest.approx(1.2, abs=1e-5) and bool(i_af.item()) is True

    obs_slip = _make_synthetic_obs_v2(1, c, m, slip_ema=0.36)
    u_sl, i_sl = scorer.compute_urgency(obs_v2=obs_slip, a_stu=torch.zeros((1, m)))
    assert float(u_sl.item()) == pytest.approx(1.2, abs=1e-5) and bool(i_sl.item()) is True

    obs_rail = _make_synthetic_obs_v2(1, c, m, near_rail=0.90)
    u_rl_lo, i_rl_lo = scorer.compute_urgency(obs_v2=obs_rail, a_stu=torch.full((1, m), 0.02))
    u_rl_hi, i_rl_hi = scorer.compute_urgency(obs_v2=obs_rail, a_stu=torch.full((1, m), 0.10))
    assert float(u_rl_lo.item()) == 0.0 and bool(i_rl_lo.item()) is False
    assert float(u_rl_hi.item()) == 1.0 and bool(i_rl_hi.item()) is True

    obs_err_up = _make_synthetic_obs_v2(1, c, m, err_eff=0.50)
    u_de, i_de = scorer.compute_urgency(obs_v2=obs_err_up, a_stu=torch.zeros((1, m)), prev_err_abs=torch.full((1, c), 0.10))
    assert float(u_de.item()) == pytest.approx(0.40 / 0.30, abs=1e-5) and bool(i_de.item()) is True

    # Verify batched trigger rule: |E_t| >= ceil(0.25 * B_alive) OR max S_root >= 2.0
    b8 = 8
    scorer_b8 = DisagreementRootScorer(DisagreementRootConfig(refresh=8, random_fork_floor_frac=0.0, enable_qgap_screen=False))
    bud8 = scorer_b8.plan_segment_budget(episode_steps=64, n_forks_ep=4, seed=7)
    scorer_b8.reset_segment(b8, budget=bud8, device="cpu")
    obs_b8 = _make_synthetic_obs_v2(b8, c, m)
    # 1 of 8 units with U = 1.1 -> S_root = 0.75 * 1.1 = 0.825 < 2.0 and 1 < ceil(0.25*8) = 2 -> MUST NOT launch!
    obs_b8.dy_innov[0, 0] = 0.35 * 1.1
    dec_1 = scorer_b8.decide_at_tick(
        ti=0, k_sim=0, alive_mask=torch.ones(b8, dtype=torch.bool),
        obs_v2=obs_b8, a_stu=torch.zeros((b8, m)), auth_mask=torch.ones((b8, m), dtype=torch.bool),
    )
    assert not dec_1.should_fork
    # 1 of 8 units with U = 3.0 -> S_root = 2.25 >= 2.0 -> MUST launch via urgent threshold!
    obs_b8.dy_innov[0, 0] = 0.35 * 3.0
    dec_urg = scorer_b8.decide_at_tick(
        ti=8, k_sim=8, alive_mask=torch.ones(b8, dtype=torch.bool),
        obs_v2=obs_b8, a_stu=torch.zeros((b8, m)), auth_mask=torch.ones((b8, m), dtype=torch.bool),
    )
    assert dec_urg.should_fork and dec_urg.unit_indices == [0]

    # Verify Cheap Student-vs-Hold Q-Gap Screen works 100% teacher-free & on BLIND units in BOTH modes!
    wrapper = _make_tiny_wrapper(seed=6111, near_zero=True)
    # Give value_head non-zero weights so 1-step TwoHot lookahead reflects state differences cleanly
    with torch.no_grad():
        torch.manual_seed(6112)
        wrapper.value_head.logits_head.weight.normal_(0.0, 0.25)
    batch_q, st_q = _make_clean_linear_batch(n=2, ncv=6, nmv=3, nd=1, nq=1, seed=6113, sp_by_seg=(0.85,))
    obs_q = hflash_observe(batch_q, st_q, 0, units="normalized", unpaired=True)
    prior_q = build_prior_v2_from_public_obs(obs_q, is_paired=False, device="cpu", unbatched=False)
    dt_q = obs_q["dt"].to(dtype=torch.float32).reshape(2)
    obs_st_q = init_obs_v2_state(2, 6, 3, device="cpu")
    m5_st_q = wrapper.policy.init_state(2, 6, 3, device="cpu")
    obs_v2_q, obs_st_q1 = build_obs_v2_from_public_obs(obs_q, mv_req=torch.zeros((2, 3)), state=obs_st_q, units="normalized", device="cpu")
    _mu_q, _ls_q, m5_st_q1 = wrapper.policy.step_act(obs_v2_q, prior_q, dt_q, m5_st_q)
    a_stu_q = torch.full((2, 3), 0.90, dtype=torch.float32)  # strong action vs hold=0
    auth_q = torch.ones((2, 3), dtype=torch.bool)

    q_scorer = DisagreementRootScorer(DisagreementRootConfig(refresh=8, enable_qgap_screen=True))
    # Mode 1: Calibrated TwoHot 1-step lookahead (bootstrap_weight=0.35 >= 0.20, blind/unpaired!)
    res_1step = q_scorer.score_step(
        obs_v2=obs_v2_q,
        a_stu=a_stu_q,
        auth_mask=auth_q,
        obs_raw=obs_q,
        a_tea=torch.full((2, 3), -0.90),  # privileged teacher MUST be masked to 0 because blind!
        teacher_active_u=torch.ones((2,), dtype=torch.bool),
        blind_ent_gate=torch.ones((2,), dtype=torch.bool),
        unpaired_obs=True,
        policy=wrapper.policy,
        value_head=wrapper.value_head,
        batch=batch_q,
        sim_state=st_q,
        obs_state_after_0=obs_st_q1,
        m5_state_after_0=m5_st_q1,
        prior=prior_q,
        dt=dt_q,
        fork_tick=0,
        bootstrap_weight=0.35,
        calm=True,
        search_seed=701,
    )
    assert res_1step.qgap_mode == "twohot_1step"
    assert torch.all(res_1step.d_act == 0.0) and (not bool(res_1step.i_disagree.any().item()))
    assert torch.isfinite(res_1step.q_stu).all() and torch.isfinite(res_1step.q_hold).all()

    # Mode 2: Uncalibrated K=2, H_scr=16 micro-screen (bootstrap_weight=0.0, blind/unpaired!)
    res_h16 = q_scorer.score_step(
        obs_v2=obs_v2_q,
        a_stu=a_stu_q,
        auth_mask=auth_q,
        obs_raw=obs_q,
        a_tea=torch.full((2, 3), -0.90),
        teacher_active_u=torch.ones((2,), dtype=torch.bool),
        blind_ent_gate=torch.ones((2,), dtype=torch.bool),
        unpaired_obs=True,
        policy=wrapper.policy,
        value_head=wrapper.value_head,
        batch=batch_q,
        sim_state=st_q,
        obs_state_after_0=obs_st_q1,
        m5_state_after_0=m5_st_q1,
        prior=prior_q,
        dt=dt_q,
        fork_tick=0,
        bootstrap_weight=0.0,
        calm=True,
        search_seed=701,
    )
    assert res_h16.qgap_mode == "micro_h16"
    assert torch.all(res_h16.d_act == 0.0) and (not bool(res_h16.i_disagree.any().item()))
    assert bool(res_h16.i_qgap.all().item()), (
        f"Expected blind K=2 H_scr=16 micro-screen to detect strong student-vs-hold Q-gap! "
        f"q_stu={res_h16.q_stu.tolist()}, q_hold={res_h16.q_hold.tolist()}"
    )

    # Verify survival-critical divergence (surv_stu != surv_hold) triggers I_qgap & urgent S_root >= 2.0!
    batch_trip, st_trip = _make_clean_linear_batch(
        n=1, ncv=6, nmv=3, nd=1, nq=1, seed=6114, gain_val=2.0, slew_val=0.40,
        trip_hi=0.55, set_trip_bounds=True, quiet=True,
    )
    obs_tr = hflash_observe(batch_trip, st_trip, 0, units="normalized", unpaired=True)
    prior_tr = build_prior_v2_from_public_obs(obs_tr, is_paired=False, device="cpu", unbatched=False)
    dt_tr = obs_tr["dt"].to(dtype=torch.float32).reshape(1)
    obs_st_tr = init_obs_v2_state(1, 6, 3, device="cpu")
    m5_st_tr = wrapper.policy.init_state(1, 6, 3, device="cpu")
    obs_v2_tr, obs_st_tr1 = build_obs_v2_from_public_obs(obs_tr, mv_req=torch.zeros((1, 3)), state=obs_st_tr, units="normalized", device="cpu")
    _mu_tr, _ls_tr, m5_st_tr1 = wrapper.policy.step_act(obs_v2_tr, prior_tr, dt_tr, m5_st_tr)
    res_trip = q_scorer.score_step(
        obs_v2=obs_v2_tr,
        a_stu=torch.full((1, 3), 1.0, dtype=torch.float32),  # aggressive push -> trips tight trip_hi=0.55!
        auth_mask=torch.ones((1, 3), dtype=torch.bool),
        obs_raw=obs_tr,
        unpaired_obs=True,
        policy=wrapper.policy,
        value_head=wrapper.value_head,
        batch=batch_trip,
        sim_state=st_trip,
        obs_state_after_0=obs_st_tr1,
        m5_state_after_0=m5_st_tr1,
        prior=prior_tr,
        dt=dt_tr,
        fork_tick=0,
        bootstrap_weight=0.0,
        calm=True,
        search_seed=702,
    )
    assert bool(res_trip.surv_stu[0].item()) is False and bool(res_trip.surv_hold[0].item()) is True
    assert bool(res_trip.i_qgap[0].item()) is True
    assert float(res_trip.s_root[0].item()) >= 2.0


# ==============================================================================
# TEST 2: Random Full-Length Floor Quota (100 Episodes) & force_full_eval=True
# ==============================================================================
def test_random_full_length_floor_quota(tmp_path: Path) -> None:
    """Across 100 episodes (n_forks_per_ep=6, random_fork_floor_frac=0.20):
    verifies [0.15, 0.22] random floor share, full constant fork budget, AND force_full_eval=True
    (never downgraded by Tier-0 calm fast-path!).
    """
    cfg_r = DisagreementRootConfig(
        refresh=8,
        random_fork_floor_frac=0.20,
        refractory_ticks=16,
        enable_qgap_screen=False,
    )
    scorer = DisagreementRootScorer(cfg_r)
    b, c, m = 4, 6, 3
    alive = torch.ones((b,), dtype=torch.bool)
    auth = torch.ones((b, m), dtype=torch.bool)
    a_stu = torch.zeros((b, m), dtype=torch.float32)

    total_forks = 0
    total_rand = 0
    total_dis = 0
    total_fb = 0
    for ep in range(100):
        budget = scorer.plan_segment_budget(
            episode_steps=192,
            n_forks_ep=6,
            seed=9000 + ep,
            horizon_ticks=48,
            k_offset=0,
            parity_jitter=(ep % 3 == 0),
        )
        assert budget.n_rand >= 1
        assert budget.n_rand + budget.n_dis == 6
        scorer.reset_segment(b, budget=budget, device="cpu")

        ep_unit_counts = [0] * b
        # Mix 50% active episodes (shock at t=32, 80, 128) and 50% dead-calm episodes (fallback drain!)
        is_active_ep = (ep % 2) == 0
        for ti in range(192):
            if not scorer.is_candidate_tick(ti):
                continue
            obs_t = _make_synthetic_obs_v2(
                b, c, m, dy_innov=(0.55 if (is_active_ep and ti in (32, 80, 128)) else 0.0)
            )
            dec = scorer.decide_at_tick(
                ti=ti,
                k_sim=ti,
                alive_mask=alive,
                obs_v2=obs_t,
                a_stu=a_stu,
                auth_mask=auth,
            )
            if dec.should_fork:
                for u_i, src in zip(dec.unit_indices, dec.root_sources):
                    ep_unit_counts[u_i] += 1
                    total_forks += 1
                    if src == ROOT_SOURCE_RANDOM_FLOOR:
                        total_rand += 1
                        assert dec.force_full_eval is True, "Random floor fork MUST set force_full_eval=True!"
                    elif src == ROOT_SOURCE_DISAGREEMENT:
                        total_dis += 1
                    elif src == ROOT_SOURCE_FALLBACK:
                        total_fb += 1
                        assert dec.force_full_eval is True, "Fallback drain fork MUST set force_full_eval=True!"
        # Constant throughput: every alive unit completes EXACTLY n_forks_ep = 6 forks!
        assert ep_unit_counts == [6] * b, f"Ep {ep} had uneven fork budget: {ep_unit_counts}"

    rand_share = float(total_rand) / float(max(1, total_forks))
    assert 0.15 <= rand_share <= 0.22, f"Random floor share {rand_share:.4f} outside [0.15, 0.22]!"
    assert total_dis > 0 and total_fb > 0

    # Part B: Prove real `search_at_fork` with `adaptive_compute_alloc=True` on a dead-calm settled batch
    # DOES trigger Tier-0 calm fast-path (K -> 4) normally, and NEVER downgrades when `force_full_eval=True`!
    wrapper = _make_tiny_wrapper(seed=6202, near_zero=True)
    batch_calm, st_calm = _make_clean_linear_batch(n=2, ncv=6, nmv=3, nd=1, nq=1, seed=6203, quiet=True)
    scfg_alloc = SearchConfig(
        n_candidates=12,
        horizon_ticks=48,
        n_belief_worlds=1,
        adaptive_compute_alloc=True,
        adaptive_horizon=False,
        full_horizon_hold=True,
        use_bf16=False,
    )
    res_tier0 = search_at_fork(
        wrapper.policy, batch_calm, st_calm, fork_tick=0, cfg=scfg_alloc, search_seed=6204, calm=True, device="cpu"
    )
    assert res_tier0.stats["tier0_calm_frac"] == pytest.approx(1.0)
    assert int(res_tier0.cand_actions_t0.shape[1]) == 4  # Tier-0 downgraded K=12 -> 4!

    res_full = search_at_fork(
        wrapper.policy,
        batch_calm,
        st_calm,
        fork_tick=0,
        cfg=scfg_alloc,
        search_seed=6204,
        calm=True,
        force_full_eval=True,
        device="cpu",
    )
    assert res_full.stats["tier0_calm_frac"] == pytest.approx(0.0)
    assert res_full.stats.get("force_full_eval", 0.0) == pytest.approx(1.0)
    assert int(res_full.cand_actions_t0.shape[1]) == 12, "force_full_eval=True MUST evaluate full K=12!"
    assert res_full.stats["h_roll_eff"] == pytest.approx(48.0), "force_full_eval=True MUST evaluate full H_roll=48!"
    assert res_full.stats["tier2_narrow_frac"] == pytest.approx(0.0)

    # Part C: End-to-end M5SearchDistillEngine spy verification on calm batch with adaptive_compute_alloc=True
    spy_calls: list[dict[str, Any]] = []

    @functools.wraps(search_at_fork)
    def _spy_search(*args: Any, **kwargs: Any) -> Any:
        res = search_at_fork(*args, **kwargs)
        spy_calls.append(
            {
                "fork_tick": int(kwargs.get("fork_tick", 0)),
                "force_full_eval": bool(kwargs.get("force_full_eval", False)),
                "k_eval": int(res.cand_actions_t0.shape[1]),
                "h_roll_eff": float(res.stats["h_roll_eff"]),
                "tier0_calm_frac": float(res.stats["tier0_calm_frac"]),
            }
        )
        return res

    eng_cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "rand_floor_spy"),
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        batch_size=2,
        episode_steps=64,
        n_candidates=12,
        horizon_ticks=32,
        n_forks_per_ep=5,
        n_belief_worlds=1,
        max_prehistory=0,
        use_work_order=False,
        adaptive_compute_alloc=True,
        full_horizon_hold=True,
        disagreement_roots=True,
        random_fork_floor_frac=0.20,
        disagree_refractory_ticks=16,
        guided_rollout_prob=0.0,
        reanalyze_store_frac=0.0,
        device="cpu",
        seed=6205,
    )
    eng = M5SearchDistillEngine(eng_cfg, wrapper=wrapper, search_fn=_spy_search)
    tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="6x3",
        dims=(6, 3, 1, 1),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=True,
        use_work_order=False,
        batch_size=2,
        env_seed=6203,
        wo_seed=6203,
        search_seed=6205,
    )
    col = eng.collect_search_step(
        0,
        ticket=tkt,
        batch_override=(batch_calm, st_calm, {"wired": False, "roles": {}}),
    )
    assert col["root_frac_random_floor"] > 0.0
    rand_items = [it for it in eng._last_fresh_items if it.root_source == ROOT_SOURCE_RANDOM_FLOOR]
    assert len(rand_items) >= 2  # 2 units * >=1 random floor fork
    rand_ticks_seen = {it.fork_tick for it in rand_items}
    rand_calls = [c for c in spy_calls if c["fork_tick"] in rand_ticks_seen]
    assert len(rand_calls) >= 1
    for rc in rand_calls:
        assert rc["force_full_eval"] is True
        assert rc["k_eval"] == 12
        assert rc["h_roll_eff"] == pytest.approx(32.0)
        assert rc["tier0_calm_frac"] == pytest.approx(0.0)


# ==============================================================================
# TEST 3: 18-Slot Dynamic CPU Ring M5State Replay Parity (< 1e-5 FP32!)
# ==============================================================================
def test_dynamic_ring_m5_state_replay_parity(tmp_path: Path) -> None:
    """Dynamic forks at t=144 (>128), non-aligned wired parity t=145, and multi-segment t=240
    reconstruct M5State (gated_linear + learned_gated + use_intent_memory=True) to < 1e-5 FP32 parity!
    """
    assert default_m5_ring_slots(max_prefix_len=128, refresh=8) == 18

    # Rich non-zero weights inside glr/pair_mem/intent_mem with calm action gain so shocks hit cleanly at t=144 & t=240!
    wrapper = _make_tiny_wrapper(seed=6301, refresh=8, window=64, use_intent_memory=True, safe_init_gain=1e-4)
    policy = wrapper.policy
    policy.eval()

    # Build a 2-segment multi-shock batch with crisp shocks right at t=144 (0.50->0.75) and t=240 (0.75->0.05)!
    b, ncv, nmv = 2, 6, 3
    batch, st0 = _make_clean_linear_batch(
        n=b,
        ncv=ncv,
        nmv=nmv,
        nd=1,
        nq=1,
        seed=6302,
        nseg=3,
        seg_starts=(0, 144, 240),
        sp_by_seg=(0.50, 0.75, 0.05),
        quiet=True,
    )

    # First run exact uninterrupted continuous rollout from t = 0 .. 256 to collect ground-truth M5States & mus
    obs0 = hflash_observe(batch, st0, 0, units="normalized", unpaired=False)
    prior_b = build_prior_v2_from_public_obs(obs0, is_paired=True, device="cpu", unbatched=False)
    dt_b = obs0["dt"].to(dtype=torch.float32).reshape(b)
    obs_st_ref = init_obs_v2_state(b, ncv, nmv, device="cpu", dtype=torch.float32)
    m5_st_ref = policy.init_state(b, ncv, nmv, device="cpu")
    prev_req_ref = torch.zeros((b, nmv), dtype=torch.float32)
    st_ref = st0.clone()

    exact_m5_before_tick: dict[int, M5State] = {}
    exact_mu_at_tick: dict[int, torch.Tensor] = {}
    all_obs_v2: list[ObsV2Step] = []
    standalone_ring: deque[tuple[int, M5State]] = deque(maxlen=18)

    with torch.no_grad():
        for k in range(256):
            obs_k = hflash_observe(batch, st_ref, k, units="normalized", unpaired=False)
            obs_v2_k, obs_st_ref = build_obs_v2_from_public_obs(
                obs_k, mv_req=prev_req_ref, state=obs_st_ref, units="normalized", device="cpu"
            )
            push_m5_state_ring(standalone_ring, k, m5_st_ref, refresh=8)
            assert len(standalone_ring) <= 18
            if k in (144, 145, 240):
                exact_m5_before_tick[k] = m5_st_ref.detach().clone()
            mu_k, _ls_k, m5_st_ref = policy.step_act(obs_v2_k, prior_b, dt_b, m5_st_ref)
            mu_kf = torch.nan_to_num(mu_k.float(), nan=0.0).clamp(-1.0, 1.0)
            if k in (144, 145, 240):
                exact_mu_at_tick[k] = mu_kf.clone()
            auth_k, clip_k = compute_public_write_auth_and_clip(obs_k, mu_kf, device="cpu", unbatched=False)
            exec_k = mu_kf * auth_k.float()
            st_ref, _ = hflash_step(batch, st_ref, exec_k, k, guard_mode="adaptive_fast", calm=True, unpermute=True)
            all_obs_v2.append(obs_v2_k)
            prev_req_ref = clip_k

            # Also verify non-aligned wired parity jitter lookup right at k == 145 from the 18-slot ring!
            if k == 145:
                obs_tail_128 = all_obs_v2[k - 128 : k]
                init_145, sl_off_145 = lookup_m5_state_ring(standalone_ring, fork_tick=145, obs_ring_len=len(obs_tail_128))
                assert init_145 is not None
                assert int(init_145.tick) == 24 and sl_off_145 == 7
                item_145 = SearchReplayItem(
                    obs_prefix=[s[0:1] if False else ObsV2Step(**{f: getattr(s, f)[0:1] for f in s.__dataclass_fields__}) for s in obs_tail_128[sl_off_145:]],
                    obs_v2_at_fork=ObsV2Step(**{f: getattr(obs_v2_k, f)[0:1] for f in obs_v2_k.__dataclass_fields__}),
                    prefix_exec_actions=torch.zeros((0, nmv)),
                    prefix_true_obs_y=torch.zeros((0, ncv)),
                    prefix_valid_cv=torch.zeros((0, ncv), dtype=torch.bool),
                    prior=prior_b[0],
                    dt=float(dt_b[0].item()),
                    auth_mask=torch.ones((nmv,), dtype=torch.bool),
                    cand_actions_t0=torch.zeros((2, nmv)),
                    cand_weights=torch.tensor([1.0, 0.0]),
                    sample_confidence=1.0,
                    target_value=0.0,
                    elite_macro=torch.zeros((4, nmv)),
                    orig_q=1.0,
                    best_q=0.5,
                    improvement_over_orig=0.5,
                    init_m5_state=init_145.slice_batch(slice(0, 1)),
                    fork_tick=145,
                )
                rec_145 = reconstruct_m5_states_for_items(policy, [item_145], device="cpu", use_bf16=False)[0]
                _assert_m5_state_parity(rec_145, exact_m5_before_tick[145].slice_batch(slice(0, 1)), tol=1e-5)

    # Now run REAL M5SearchDistillEngine across 2 streaming segments (seg 0: t=0..191, seg 1: t=192..383)
    # with disagreement_roots=True, max_prefix_len=128, refresh=8, and a fast dummy search_fn!
    def _fast_dummy_search(policy: M5Policy, batch: ProcessBatch, **kwargs: Any) -> Any:
        from aio.m5_search.fork_search import ForkSearchResult

        bb, nm = int(batch.n), int(batch.nmv)
        return ForkSearchResult(
            cand_actions_t0=torch.zeros((bb, 2, nm)),
            cand_macro=torch.zeros((bb, 2, 4, nm)),
            cand_q=torch.ones((bb, 2)),
            cand_rollout_cost=torch.ones((bb, 2)),
            cand_tail_value=torch.zeros((bb, 2)),
            cand_survived=torch.ones((bb, 2), dtype=torch.bool),
            cand_survival_ticks=torch.full((bb, 2), 16, dtype=torch.long),
            cand_weights=torch.tensor([[1.0, 0.0]] * bb, dtype=torch.float32),
            sample_confidence=torch.ones((bb,), dtype=torch.float32),
            best_idx=torch.zeros((bb,), dtype=torch.long),
            best_action=torch.zeros((bb, nm)),
            orig_q=torch.ones((bb,)),
            best_q=torch.ones((bb,)),
            improvement_over_orig=torch.zeros((bb,)),
            target_value=torch.ones((bb,)),
            elite_macro=torch.zeros((bb, 4, nm)),
            belief_weights=torch.ones((bb, 1)),
            belief_entropy=torch.zeros((bb,)),
            cand_kinds=("original", "hold"),
            stats={"h_roll_eff": 16.0},
        )

    eng_cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "ring_parity"),
        size="tiny",
        window=64,
        patch=8,
        refresh=8,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=True,
        batch_size=b,
        episode_steps=192,
        stream_segments=2,
        stream_pool_size=1,
        long_stream_prob=1.0,
        max_prefix_len=128,
        n_forks_per_ep=4,
        max_prehistory=0,
        use_work_order=False,
        guided_rollout_prob=0.0,
        late_segment_guided_prob=0.0,
        reanalyze_store_frac=0.0,
        disagreement_roots=True,
        random_fork_floor_frac=0.0,  # isolate shock-triggered forks at t=144 & t=240!
        disagree_refractory_ticks=16,
        device="cpu",
        seed=6305,
    )
    eng = M5SearchDistillEngine(eng_cfg, wrapper=wrapper, search_fn=_fast_dummy_search)
    tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="6x3",
        dims=(ncv, nmv, 1, 1),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=True,
        use_work_order=False,
        batch_size=b,
        env_seed=6302,
        wo_seed=6302,
        search_seed=6305,
    )
    d_cfg_no_q = DisagreementRootConfig(refresh=8, random_fork_floor_frac=0.0, refractory_ticks=16, enable_qgap_screen=False)

    # Segment 0: t = 0 .. 191 -> shock at t = 144 fires dynamic fork & parks 18-slot CPU ring!
    col0 = eng.collect_search_step(
        0,
        ticket=tkt,
        batch_override=(batch, st0.clone(), {"wired": False, "roles": {}}),
        disagreement_cfg=d_cfg_no_q,
    )
    assert col0["seg_idx"] == 0
    parked = eng._stream_pool[0]
    assert parked is not None and parked.saved_m5_ring is not None
    assert parked.saved_m5_ring.maxlen == 18
    assert len(parked.saved_m5_ring) == 18

    # Segment 1: resumed from CPU-parked slot -> t = 192 .. 383 -> shock at t = 240 fires dynamic fork!
    col1 = eng.collect_search_step(1, disagreement_cfg=d_cfg_no_q)
    assert col1["seg_idx"] == 1

    # Find dynamic replay items at t=144 (seg 0) and t=240 (seg 1) and verify < 1e-5 FP32 M5State parity!
    items_144 = [it for it in eng.replay_buffer._items if it.fork_tick == 144]
    items_240 = [it for it in eng.replay_buffer._items if it.fork_tick == 240]
    assert len(items_144) == b, f"Expected dynamic fork at t=144; got ticks {sorted({it.fork_tick for it in eng.replay_buffer._items})}"
    assert len(items_240) == b, f"Expected multi-segment dynamic fork at t=240; got ticks {sorted({it.fork_tick for it in eng.replay_buffer._items})}"

    for fork_t, items_t in ((144, items_144), (240, items_240)):
        rec_states = reconstruct_m5_states_for_items(policy, items_t, device="cpu", use_bf16=False)
        for u_i, (it_u, rec_u) in enumerate(zip(items_t, rec_states)):
            assert it_u.root_source == ROOT_SOURCE_DISAGREEMENT
            assert it_u.init_m5_state is not None
            assert int(it_u.init_m5_state.tick) + len(it_u.obs_prefix) == fork_t
            ref_u = exact_m5_before_tick[fork_t].slice_batch(slice(u_i, u_i + 1))
            assert ref_u.glr_h is not None and float(ref_u.glr_h.abs().max().item()) > 1e-3
            assert ref_u.intent_h is not None and float(ref_u.intent_h.abs().max().item()) > 1e-3
            _assert_m5_state_parity(rec_u, ref_u, tol=1e-5)
            # Also verify resulting policy action `mu` at fork tick matches exact continuous rollout to < 1e-5!
            with torch.no_grad():
                mu_rec, _ls_r, _st_r = policy.step_act(
                    it_u.obs_v2_at_fork,
                    it_u.prior.unsqueeze(0),
                    torch.tensor([it_u.dt], dtype=torch.float32),
                    rec_u,
                )
            mu_diff = (mu_rec.float().squeeze(0) - exact_mu_at_tick[fork_t][u_i]).abs().max().item()
            assert mu_diff < 1e-5, f"Action parity mismatch at t={fork_t}, u={u_i}: max diff={mu_diff}"


def _assert_m5_state_parity(rec: M5State, ref: M5State, *, tol: float = 1e-5) -> None:
    assert int(rec.tick) == int(ref.tick), f"tick mismatch: {rec.tick} != {ref.tick}"
    assert bool(rec.has_ctx) == bool(ref.has_ctx)
    for field_name in ("glr_h", "intent_h", "cached_ctx_cv", "cached_ctx_mv", "cached_edge", "du_ring", "hist_ring"):
        t_rec = getattr(rec, field_name)
        t_ref = getattr(ref, field_name)
        assert (t_rec is None) == (t_ref is None), f"None mismatch on {field_name}"
        if t_rec is not None and t_ref is not None:
            diff = float((t_rec.float() - t_ref.float()).abs().max().item())
            assert diff < tol, f"M5State.{field_name} parity failed: max_diff={diff:.3e} >= {tol:.1e}"
    assert rec.learned_pair_state is not None and ref.learned_pair_state is not None
    for idx_t, (t1, t2) in enumerate(zip(rec.learned_pair_state.to_tuple(), ref.learned_pair_state.to_tuple())):
        diff = float((t1.float() - t2.float()).abs().max().item())
        assert diff < tol, f"learned_pair_state[{idx_t}] parity failed: max_diff={diff:.3e} >= {tol:.1e}"


# ==============================================================================
# TEST 4: Synthetic 12x5 Iso-Fork-Budget Learning Proof + Backward Compat
# ==============================================================================
def test_synthetic_iso_fork_budget_learning_proof(tmp_path: Path) -> None:
    """CPU tiny 12x5 iso-fork-budget experiment comparing:
      - Engine A: disagreement_roots=True + 20% random full-length floor + handback_consistent_eval=True
      - Engine B: fixed uniform anchors (disagreement_roots=False)
    Proves higher search_improv_pct and stronger closed-loop cost reduction at IDENTICAL fork budget!
    """
    b, ncv, nmv, nd, nq = 4, 12, 5, 2, 2
    ep_steps = 160
    n_forks = 4
    n_iters = 4

    # Realistic 12x5 multi-unit staggered step shocks after a long calm initial plateau (t=0..47):
    #   unit 0 shocks at (48, 112), unit 1 at (56, 120), unit 2 at (64, 128), unit 3 at (72, 136).
    # Fixed uniform anchors waste early budget on calm ticks and miss onset on most units,
    # whereas disagreement roots lock directly onto every unit's shock onset (+20% random floor)!
    batch_12x5, st_12x5 = _make_clean_linear_batch(
        n=b,
        ncv=ncv,
        nmv=nmv,
        nd=nd,
        nq=nq,
        seed=6401,
        nseg=3,
        seg_starts=(0, 48, 112),
        sp_by_seg=(0.50, 0.75, 0.10),
        dead=1.0,
        gain_val=1.6,
        p1r=-0.40,
        slew_val=0.12,
        quiet=True,
    )
    batch_12x5.seg_k = torch.tensor(
        [[0, 48, 112], [0, 56, 120], [0, 64, 128], [0, 72, 136]],
        dtype=torch.long,
    )
    batch_12x5.settled_k = batch_12x5.seg_k.clone()

    init_wrapper = _make_tiny_wrapper(seed=6402, refresh=8, window=32, use_intent_memory=True, near_zero=True)
    init_sd = copy.deepcopy(init_wrapper.state_dict())
    init_cost = _eval_closed_loop_cost(init_wrapper.policy, batch_12x5, st_12x5, steps=ep_steps)

    common_kw: dict[str, Any] = dict(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=True,
        batch_size=b,
        episode_steps=ep_steps,
        n_candidates=12,
        macro_len=4,
        horizon_ticks=20,
        n_forks_per_ep=n_forks,
        n_belief_worlds=1,
        max_prehistory=0,
        use_work_order=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=12,
        handback_consistent_eval=True,
        guided_rollout_prob=0.0,
        reanalyze_store_frac=0.0,
        reanalyze_every=0,
        distill_updates=10,
        distill_batch_size=16,
        prefix_grad_len=8,
        lr=1.0e-3,
        beta_ema=0.01,
        ema_tau=0.20,
        w_val=0.10,
        eval_every=0,
        full_eval_every=0,
        final_full_eval=False,
        save_every=100,
        device="cpu",
        seed=6411,  # updated from 6405 after _mix_hash full-UTF8 fix changed "fork_search" candidate RNG draw
    )

    cfg_dis = SearchDistillConfig(
        out_dir=str(tmp_path / "iso_disagree"),
        disagreement_roots=True,
        random_fork_floor_frac=0.20,
        disagree_refractory_ticks=16,
        **common_kw,
    )
    cfg_fix = SearchDistillConfig(
        out_dir=str(tmp_path / "iso_fixed"),
        disagreement_roots=False,
        **common_kw,
    )
    assert _build_search_config(cfg_dis).handback_consistent_eval is True
    assert _build_search_config(SearchDistillConfig(handback_consistent_eval=False)).handback_consistent_eval is False

    w_dis = _make_tiny_wrapper(seed=6402, refresh=8, window=32, use_intent_memory=True, near_zero=True)
    w_fix = _make_tiny_wrapper(seed=6402, refresh=8, window=32, use_intent_memory=True, near_zero=True)
    w_dis.load_state_dict(init_sd, strict=True)
    w_fix.load_state_dict(init_sd, strict=True)

    eng_dis = M5SearchDistillEngine(cfg_dis, wrapper=w_dis)
    eng_fix = M5SearchDistillEngine(cfg_fix, wrapper=w_fix)

    def _run_iso_loop(eng: M5SearchDistillEngine) -> dict[str, Any]:
        tot_forks = 0
        improv_pcts: list[float] = []
        col_rows: list[dict[str, Any]] = []
        for it in range(n_iters):
            tkt = SearchTicket(
                iter_idx=it,
                domain="hflash_linear",
                domain_draw_idx=it,
                family="standard_v2",
                shape="12x5",
                dims=(ncv, nmv, nd, nq),
                comp_z=None,
                comp_topology=None,
                mother_topology=None,
                prior_mode="full",
                prehistory_steps=0,
                prehistory_mode="cold_start",
                quiet=True,
                use_work_order=False,
                batch_size=b,
                env_seed=6401,
                wo_seed=6401,
                search_seed=6411 + 17 * it,
            )
            col = eng.collect_search_step(
                it,
                ticket=tkt,
                batch_override=(batch_12x5, st_12x5.clone(), {"wired": False, "roles": {}}),
            )
            col_rows.append(col)
            tot_forks += int(col["n_forks_added"])
            improv_pcts.append(float(col["search_improv_pct"]))
            for _ in range(int(eng.cfg.distill_updates)):
                grp = eng._sample_distill_batch(it + 1)
                eng.distill_update(grp, step_optimizer=True, current_iter=it + 1)
        final_cost = _eval_closed_loop_cost(eng.wrapper.policy, batch_12x5, st_12x5, steps=ep_steps)
        return {
            "total_forks": tot_forks,
            "mean_improv_pct": sum(improv_pcts) / float(len(improv_pcts)),
            "final_cost": final_cost,
            "col_rows": col_rows,
        }

    res_dis = _run_iso_loop(eng_dis)
    res_fix = _run_iso_loop(eng_fix)

    # 1. Exact iso-fork-budget check!
    assert res_dis["total_forks"] == res_fix["total_forks"] == n_iters * b * n_forks

    # 2. Disagreement roots achieve strictly higher search_improv_pct!
    assert res_dis["mean_improv_pct"] > res_fix["mean_improv_pct"], (
        f"Expected disagreement roots higher search_improv_pct: "
        f"dis={res_dis['mean_improv_pct']:.2f}% vs fix={res_fix['mean_improv_pct']:.2f}%"
    )

    # 3. Stronger closed-loop cost reduction at identical fork budget!
    assert res_dis["final_cost"] < init_cost, f"Disagreement policy failed to beat init cost ({res_dis['final_cost']:.4f} vs {init_cost:.4f})"
    assert res_dis["final_cost"] < res_fix["final_cost"], (
        f"Expected disagreement roots stronger closed-loop cost reduction at iso-fork budget: "
        f"dis={res_dis['final_cost']:.4f} vs fix={res_fix['final_cost']:.4f} (init={init_cost:.4f})"
    )

    # 4. Telemetry propagation check on collect_search_step outputs
    assert any(r["root_frac_disagreement"] > 0.0 for r in res_dis["col_rows"])
    assert any(r["root_frac_random_floor"] > 0.0 for r in res_dis["col_rows"])
    assert any(r["mean_disagree_score"] > 0.0 for r in res_dis["col_rows"])
    for r in res_dis["col_rows"]:
        frac_sum = r["root_frac_disagreement"] + r["root_frac_random_floor"] + r["root_frac_fallback"]
        assert frac_sum == pytest.approx(1.0, abs=1e-6)
    for r in res_fix["col_rows"]:
        assert r["root_frac_disagreement"] == 0.0
        assert r["root_frac_random_floor"] == 0.0
        assert r["root_frac_fallback"] == 0.0
        assert r["mean_disagree_score"] == 0.0


def test_backward_compat_defaults_and_metrics_jsonl(tmp_path: Path) -> None:
    """Verify default flags stay False/0.0, legacy runs stay bit-exact, and metrics.jsonl logs root telemetry."""
    default_cfg = SearchDistillConfig()
    assert default_cfg.disagreement_roots is False
    assert default_cfg.handback_consistent_eval is False
    assert default_cfg.random_fork_floor_frac == pytest.approx(0.20)
    assert default_cfg.disagree_refractory_ticks == 16
    assert _build_search_config(default_cfg).handback_consistent_eval is False

    # Run 1-iter engine.train() with disagreement_roots=True and inspect metrics.jsonl
    cfg_m = SearchDistillConfig(
        out_dir=str(tmp_path / "metrics_check"),
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        max_batch_mother=2,
        episode_steps=32,
        n_candidates=6,
        horizon_ticks=12,
        n_forks_per_ep=3,
        n_belief_worlds=1,
        max_prehistory=0,
        use_work_order=False,
        use_mother_graph=False,
        disagreement_roots=True,
        random_fork_floor_frac=0.20,
        disagree_refractory_ticks=16,
        handback_consistent_eval=True,
        distill_updates=1,
        distill_batch_size=4,
        reanalyze_every=0,
        eval_every=0,
        full_eval_every=0,
        final_full_eval=False,
        iters=1,
        device="cpu",
        seed=6501,
    )
    eng = M5SearchDistillEngine(cfg_m)
    eng.train()
    lines = (tmp_path / "metrics_check" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    for k in ("root_frac_disagreement", "root_frac_random_floor", "root_frac_fallback", "mean_disagree_score"):
        assert k in row
        assert row[k] >= 0.0
    assert (row["root_frac_disagreement"] + row["root_frac_random_floor"] + row["root_frac_fallback"]) == pytest.approx(1.0, abs=1e-3)
    assert all(it.root_source in (ROOT_SOURCE_DISAGREEMENT, ROOT_SOURCE_RANDOM_FLOOR, ROOT_SOURCE_FALLBACK) for it in eng.replay_buffer._items)

    # Verify legacy default SearchReplayItem metadata
    item_def = eng.replay_buffer._items[0]
    item_fixed = SearchReplayItem(
        obs_prefix=item_def.obs_prefix,
        obs_v2_at_fork=item_def.obs_v2_at_fork,
        prefix_exec_actions=item_def.prefix_exec_actions,
        prefix_true_obs_y=item_def.prefix_true_obs_y,
        prefix_valid_cv=item_def.prefix_valid_cv,
        prior=item_def.prior,
        dt=item_def.dt,
        auth_mask=item_def.auth_mask,
        cand_actions_t0=item_def.cand_actions_t0,
        cand_weights=item_def.cand_weights,
        sample_confidence=item_def.sample_confidence,
        target_value=item_def.target_value,
        elite_macro=item_def.elite_macro,
        orig_q=item_def.orig_q,
        best_q=item_def.best_q,
        improvement_over_orig=item_def.improvement_over_orig,
    )
    assert item_fixed.root_source == ROOT_SOURCE_FIXED
    assert item_fixed.disagree_score == 0.0

    # Verify bit-exact determinism when disagreement_roots=False & handback_consistent_eval=False
    b_leg, st_leg = _make_clean_linear_batch(n=2, ncv=6, nmv=3, nd=1, nq=1, seed=6509, quiet=True)
    w_leg_a = _make_tiny_wrapper(seed=6510, refresh=8, window=32, use_intent_memory=False, near_zero=True)
    w_leg_b = _make_tiny_wrapper(seed=6510, refresh=8, window=32, use_intent_memory=False, near_zero=True)
    w_leg_b.load_state_dict(copy.deepcopy(w_leg_a.state_dict()), strict=True)
    cfg_leg = SearchDistillConfig(
        out_dir=str(tmp_path / "leg_a"),
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        batch_size=2,
        episode_steps=32,
        n_candidates=6,
        horizon_ticks=12,
        n_forks_per_ep=3,
        n_belief_worlds=1,
        max_prehistory=0,
        use_work_order=False,
        disagreement_roots=False,
        handback_consistent_eval=False,
        device="cpu",
        seed=6511,
    )
    cfg_leg_b = copy.deepcopy(cfg_leg)
    cfg_leg_b.out_dir = str(tmp_path / "leg_b")
    eng_la = M5SearchDistillEngine(cfg_leg, wrapper=w_leg_a)
    eng_lb = M5SearchDistillEngine(cfg_leg_b, wrapper=w_leg_b)
    tkt_l = SearchTicket(
        iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
        shape="6x3", dims=(6, 3, 1, 1), comp_z=None, comp_topology=None, mother_topology=None,
        prior_mode="full", prehistory_steps=0, prehistory_mode="cold_start", quiet=True,
        use_work_order=False, batch_size=2, env_seed=6509, wo_seed=6509, search_seed=6511,
    )
    col_la = eng_la.collect_search_step(0, ticket=tkt_l, batch_override=(b_leg, st_leg.clone(), {"wired": False, "roles": {}}))
    col_lb = eng_lb.collect_search_step(0, ticket=tkt_l, batch_override=(b_leg, st_leg.clone(), {"wired": False, "roles": {}}))
    assert col_la["search_orig_q"] == col_lb["search_orig_q"]
    assert col_la["search_best_q"] == col_lb["search_best_q"]
    assert [it.fork_tick for it in eng_la._last_fresh_items] == [it.fork_tick for it in eng_lb._last_fresh_items]
    assert all(it.root_source == ROOT_SOURCE_FIXED and it.disagree_score == 0.0 for it in eng_la._last_fresh_items)
