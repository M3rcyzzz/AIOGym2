"""Comprehensive Verification Suite for M.5 V4.2:
Full-Horizon Hold (Candidate 1 ONLY), Calm-Hold Zero-Mixture Concentration,
Diff-Proposal Calm Guard, `chunk_omega_decay`, and `--v42-flagship` Wiring.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import build_obs_v2_from_public_obs, init_obs_v2_state, stack_obs_v2_steps
from aio.m5_search.belief_forks import build_belief_sister_worlds
from aio.m5_search.diff_proposal import (
    DiffProposalConfig,
    propose_belief_grad_result,
)
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
)
from aio.m5_search.fork_search import (
    SearchConfig,
    _compute_weights_and_confidence,
    _lexicographic_order,
    propose_structured_candidates,
    search_at_fork,
)
from aio.m5_search.policy_init import validate_deploy_state_dict
from aio.m5_search.replay_reanalyze import SearchReplayItem, select_obs_v2_step
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.plants import prior as PR
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


def _make_drifting_policy(bias: float = 0.03, *, seed: int = 42) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
    )
    pol = M5Policy(cfg)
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
    pol.eval()
    return pol


def _pure_zero_rollout_cost(
    batch: Any,
    sim_state: Any,
    *,
    fork_tick: int,
    horizon: int,
    gamma: float,
    calm: bool,
    guard_mode: str = "adaptive_fast",
) -> torch.Tensor:
    st = sim_state.clone()
    rc = torch.zeros((batch.n,), dtype=torch.float64)
    zero_a = torch.zeros((batch.n, batch.nmv), dtype=batch.dtype)
    disc = 1.0
    had_ev = (st.fail | st.tripped).clone()
    for off in range(horizon):
        st, out = hflash_step(
            batch,
            st,
            zero_a,
            fork_tick + off,
            guard_mode=guard_mode,  # type: ignore[arg-type]
            calm=calm,
            unpermute=True,
        )
        ev = out.fail | out.trip | (~torch.isfinite(out.loss))
        live = (~had_ev) & (~ev)
        had_ev = had_ev | ev
        rc = rc + torch.where(live, disc * out.loss.double(), torch.zeros_like(rc))
        disc *= gamma
    return rc


# ==============================================================================
# Test 1: Full-Horizon Hold Strictly on Candidate 1 + Blind POMDP exec_len == 1
# ==============================================================================
@pytest.mark.parametrize("persistent_shift", [True, False])
def test_1a_propose_structured_candidates_full_horizon_hold_and_blind_guard(
    persistent_shift: bool,
) -> None:
    b_lin = PR.build(2, seed=42_101, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    st = hflash_reset(b_lin, calm=True)
    obs = hflash_observe(b_lin, st, 0, units="normalized", unpaired=False)
    prior = build_prior_v2_from_public_obs(obs, is_paired=True, device="cpu", unbatched=False)
    obs_v2, _ = build_obs_v2_from_public_obs(obs, mv_req=torch.zeros(2, 5), state=None, units="normalized", device="cpu")
    auth, a_orig = compute_public_write_auth_and_clip(obs, torch.full((2, 5), 0.12), device="cpu", unbatched=False)

    # Unit 0: non-blind; Unit 1: blind POMDP!
    is_blind = torch.tensor([False, True], dtype=torch.bool)
    h_roll_eff = 96
    cfg_fhh = SearchConfig(
        n_candidates=24,
        macro_len=4,
        horizon_ticks=48,
        shift_len=12,
        persistent_shift=persistent_shift,
        full_horizon_hold=True,
        use_bf16=False,
    )
    cand_macro, cand_exec_len, cand_kinds, cand_plan, cand_blend = propose_structured_candidates(
        a_orig=a_orig,
        obs_fork=obs,
        obs_v2_fork=obs_v2,
        prior=prior,
        auth_mask=auth,
        cfg=cfg_fhh,
        is_blind_unit=is_blind,
        plan_len=12,
        h_roll_eff=h_roll_eff,
        return_plans=True,
    )
    assert cand_kinds[0] == "original"
    assert cand_kinds[1] == "hold_full"
    assert "hold_1step" in cand_kinds
    k_1step = cand_kinds.index("hold_1step")
    if persistent_shift:
        # On flagship K=24, hold_1step replaces near-duplicate prior_shift_0p08 at Slot 10,
        # preserving ALL 3 lead-lag brake slots, ALL 6 coord slots, and ALL 4 diff/joint slots!
        assert k_1step == 10
        assert "pulse_then_brake" in cand_kinds
        assert "soft_push_then_hold" in cand_kinds
        assert "reverse_pulse" in cand_kinds

    # Candidate 1 ("hold_full") gets full h_roll_eff on non-blind unit 0, strictly 1 on blind unit 1
    assert int(cand_exec_len[0, 1].item()) == h_roll_eff
    assert int(cand_exec_len[1, 1].item()) == 1

    # "hold_1step" strictly gets exec_len == 1 on BOTH non-blind and blind units, a_0 == 0, blend = [1, 0, ...]
    assert int(cand_exec_len[0, k_1step].item()) == 1
    assert int(cand_exec_len[1, k_1step].item()) == 1
    assert float(cand_macro[:, k_1step, :, :].abs().max().item()) == 0.0
    assert float(cand_plan[:, k_1step, :, :].abs().max().item()) == 0.0
    assert bool((cand_blend[:, k_1step, 0] == 1.0).all().item())
    assert bool((cand_blend[:, k_1step, 1:] == 0.0).all().item())

    # Buffer compactness: cand_plan / cand_blend stay at L_plan (12), NOT bloated to 96!
    assert int(cand_plan.shape[2]) == 12
    assert int(cand_blend.shape[2]) == 12
    assert float(cand_plan[:, 1, :, :].abs().max().item()) == 0.0
    assert bool((cand_blend[:, 1, :] == 1.0).all().item())

    # Active candidates (k == 0 and k >= 2) NEVER get full-horizon move-blocking (honoring D4!)
    assert int(cand_exec_len[:, 0].max().item()) == 1
    assert int(cand_exec_len[:, 2:].max().item()) <= 12

    # Verify hold_full + hold_1step are present for all K in (4, 8, 16, 24) with zero extra K cost
    for k_sz in (4, 8, 16, 24):
        cfg_k = SearchConfig(
            n_candidates=k_sz,
            macro_len=4,
            horizon_ticks=48,
            shift_len=12,
            persistent_shift=persistent_shift,
            full_horizon_hold=True,
            use_bf16=False,
        )
        _cm, _ce, kinds_k, _cp, _cb = propose_structured_candidates(
            a_orig=a_orig,
            obs_fork=obs,
            obs_v2_fork=obs_v2,
            prior=prior,
            auth_mask=auth,
            cfg=cfg_k,
            is_blind_unit=is_blind,
            plan_len=12,
            h_roll_eff=h_roll_eff,
            return_plans=True,
        )
        assert len(kinds_k) == k_sz
        assert kinds_k[0] == "original"
        assert kinds_k[1] == "hold_full"
        assert "hold_1step" in kinds_k


def test_1b_rollout_executes_exact_zero_full_horizon_hold_and_preserves_blind_and_active() -> None:
    pol = _make_drifting_policy(bias=0.10, seed=101)
    b_q = PR.build(3, seed=42_201, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    st_q = hflash_reset(b_q, calm=True)
    h_roll = 48

    # 1. Known-prior (non-blind) rollout WITH multi-knot diff proposal (l_diff=16 > shift_len=12 padding test!)
    #    plus reuse_offset0_state=True, lazy_hist_ring=True, cem_rounds=2
    cfg_v41 = SearchConfig(
        n_candidates=16,
        cem_rounds=2,
        macro_len=4,
        horizon_ticks=h_roll,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=20,
        diff_policy_continuation=True,
        diff_multi_knot=True,
        diff_shared_path_steps=3,
        reuse_offset0_state=True,
        lazy_hist_ring=True,
        fast_fp32_clip=True,
        full_horizon_hold=False,
        resample_future_disturbances=False,
    )
    cfg_v42 = SearchConfig(
        n_candidates=16,
        cem_rounds=2,
        macro_len=4,
        horizon_ticks=h_roll,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=20,
        diff_policy_continuation=True,
        diff_multi_knot=True,
        diff_shared_path_steps=3,
        reuse_offset0_state=True,
        lazy_hist_ring=True,
        fast_fp32_clip=True,
        full_horizon_hold=True,
        resample_future_disturbances=False,
    )

    res_v41 = search_at_fork(
        pol, b_q, st_q, fork_tick=0, cfg=cfg_v41, unpaired_obs=False, search_seed=777, calm=True, device="cpu"
    )
    res_v42 = search_at_fork(
        pol, b_q, st_q, fork_tick=0, cfg=cfg_v42, unpaired_obs=False, search_seed=777, calm=True, device="cpu"
    )
    q_pure_hold = _pure_zero_rollout_cost(
        b_q, st_q, fork_tick=0, horizon=h_roll, gamma=cfg_v42.gamma, calm=True
    )
    assert float(q_pure_hold.abs().max().item()) < 1e-6

    # V4.1 hold12 is severely contaminated by drifting pi_old on ticks 12..47!
    assert float(res_v41.cand_q[:, 1].max().item()) > 10.0, (
        f"Expected V4.1 hold12 to suffer pi_old tail drift, got {res_v41.cand_q[:, 1].tolist()}"
    )
    # V4.2 Full-H Hold executes exact a=0 across ALL 48 ticks (zero pi_old tail contamination!)
    assert torch.allclose(res_v42.cand_q[:, 1].double(), q_pure_hold, atol=1e-5), (
        f"Full-H Hold cand_q[:, 1]={res_v42.cand_q[:, 1].tolist()} != pure zero rollout {q_pure_hold.tolist()}"
    )
    # Candidate 0 ("original") is 100% unchanged!
    assert torch.allclose(res_v41.orig_q, res_v42.orig_q, atol=1e-5)

    # 2. Blind POMDP unit (unpaired_obs=True, W=2): Candidate 1 MUST strictly keep exec_len == 1!
    cfg_blind_off = SearchConfig(
        n_candidates=8,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        shift_len=12,
        n_belief_worlds=2,
        use_bf16=False,
        full_horizon_hold=False,
        resample_future_disturbances=False,
    )
    cfg_blind_on = SearchConfig(
        n_candidates=8,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        shift_len=12,
        n_belief_worlds=2,
        use_bf16=False,
        full_horizon_hold=True,
        resample_future_disturbances=False,
    )
    res_b_off = search_at_fork(
        pol, b_q, st_q, fork_tick=0, cfg=cfg_blind_off, unpaired_obs=True, search_seed=555, calm=True, device="cpu"
    )
    res_b_on = search_at_fork(
        pol, b_q, st_q, fork_tick=0, cfg=cfg_blind_on, unpaired_obs=True, search_seed=555, calm=True, device="cpu"
    )
    assert res_b_on.belief_weights.shape[1] == 2
    assert bool((res_b_on.belief_entropy > 0.1).all().item())
    assert res_b_on.cand_kinds[1] == "hold_full"
    k_1step_b = res_b_on.cand_kinds.index("hold_1step")
    # On blind POMDP units, hold_full (Slot 1) strictly keeps exec_len=1 (matching legacy hold & hold_1step!)
    assert torch.allclose(res_b_off.cand_q[:, :6], res_b_on.cand_q[:, :6], atol=1e-6), (
        f"Blind POMDP units must keep exec_len=1 identically: diff={(res_b_off.cand_q[:, :6] - res_b_on.cand_q[:, :6]).abs().max()}"
    )
    assert torch.allclose(res_b_off.cand_q[:, 7], res_b_on.cand_q[:, 7], atol=1e-6)
    assert torch.allclose(res_b_on.cand_q[:, 1], res_b_on.cand_q[:, k_1step_b], atol=1e-6)

    # 3. Verify dense_chunk_len > L_plan replay also holds exact a=0 on Full-H Hold winner!
    cfg_chunk = SearchConfig(
        n_candidates=8,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=24,
        shift_len=4,
        dense_chunk_len=8,  # Deliberately > L_plan=4!
        n_belief_worlds=1,
        use_bf16=False,
        full_horizon_hold=True,
        resample_future_disturbances=False,
    )
    res_ch = search_at_fork(
        pol, b_q, st_q, fork_tick=0, cfg=cfg_chunk, unpaired_obs=False, search_seed=888, calm=True, device="cpu"
    )
    assert res_ch.best_idx.tolist() == [1, 1, 1]
    assert res_ch.chunk_actions is not None and res_ch.chunk_valid_mask is not None
    assert res_ch.chunk_valid_mask.sum(dim=1).tolist() == [8, 8, 8]
    assert float(res_ch.chunk_actions.abs().max().item()) < 1e-6, (
        f"Dense chunk replay beyond L_plan must hold exact 0.0, got max={res_ch.chunk_actions.abs().max().item()}"
    )


def test_1c_side_by_side_hold_full_vs_hold_1step_semantics() -> None:
    """Verify Issue #591 Comment #13 distinction side-by-side at zero extra K cost:
    - `hold_full` (Candidate 1, exec_len = h_roll_eff): tests '余下全不动 / is it worth intervening at all?'
      -> wins cleanly on calm plants with drifting pi_old (Q = 0.0 << Q_hold_1step << Q_orig).
    - `hold_1step` (exec_len = 1, a_0 = 0 then hand back to pi_old at tick 1): tests '这拍不动，下拍让学生接手'
      -> strictly beats BOTH `original` AND `hold_full` on an active plant when pi_old misfires at tick 0
      but stabilizes well on ticks >= 1!
    """
    # Part A: Calm plant with drifting pi_old -> hold_full (Q=0) cleanly beats hold_1step (Q>>0)
    pol_drift = _make_drifting_policy(bias=0.10, seed=111)
    b_q = PR.build(2, seed=42_251, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    st_q = hflash_reset(b_q, calm=True)
    cfg_both = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=32,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=16,
        diff_policy_continuation=True,
        diff_multi_knot=True,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        diff_calm_guard=True,
        resample_future_disturbances=False,
    )
    res_q = search_at_fork(
        pol_drift, b_q, st_q, fork_tick=0, cfg=cfg_both, unpaired_obs=False, search_seed=111, calm=True, device="cpu"
    )
    assert res_q.cand_kinds[1] == "hold_full"
    assert "hold_1step" in res_q.cand_kinds
    k_1step = res_q.cand_kinds.index("hold_1step")
    assert res_q.best_idx.tolist() == [1, 1]
    assert float(res_q.stats["hold_win_frac"]) == pytest.approx(1.0)
    assert float(res_q.stats["hold_1step_win_frac"]) == pytest.approx(0.0)
    # hold_1step hands back to drifting pi_old at tick 1 so its Q is strictly >> hold_full Q (= 0.0)!
    assert bool((res_q.cand_q[:, 1] < 1e-4).all().item())
    assert bool((res_q.cand_q[:, k_1step] > 1.0).all().item())
    assert bool((res_q.cand_q[:, k_1step] < res_q.cand_q[:, 0]).all().item())

    # Part B: Active plant where a policy misfires ONLY on tick 0 (pushes wrong way) but stabilizes well
    # on ticks >= 1 -> hold_1step skips the bad tick-0 move and hands back cleanly, strictly beating BOTH
    # original AND hold_full!
    b_act = build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=2)
    st_act = hflash_reset(b_act, calm=True)

    # First compute a known stabilizing action direction on unit 0 using search_at_fork
    pol_zero = _make_drifting_policy(bias=0.0, seed=112)
    res_ref = search_at_fork(
        pol_zero, b_act, st_act, fork_tick=0, cfg=cfg_both, unpaired_obs=False, search_seed=112, calm=True, device="cpu"
    )
    a_good = res_ref.best_action[0].detach().clone()  # Stabilizing move for active unit 0!
    assert float(a_good.abs().max().item()) > 0.05

    class _Tick0MisfirePolicy(M5Policy):
        """Returns `-a_good` (wrong direction) at tick 0, and `+0.5 * a_good` (stabilizing) for ticks >= 1."""

        def __init__(self, good_act: torch.Tensor) -> None:
            super().__init__(M5Config(size="tiny", window=16, patch=4, refresh=4))
            self._good_act = good_act.detach().clone()

        def step_act(self, obs_v2: Any, prior: Any, dt: Any, state: Any, **kwargs: Any) -> Any:
            mu_raw, ls, next_st = super().step_act(obs_v2, prior, dt, state, **kwargs)
            b_sz = mu_raw.shape[0]
            act_base = self._good_act.to(device=mu_raw.device, dtype=mu_raw.dtype).unsqueeze(0).expand(b_sz, -1)
            # state.tick == 0 is the fork decision tick; state.tick >= 1 are continuation ticks!
            if int(state.tick) == 0:
                mu_out = (-act_base).clamp(-1.0, 1.0)
            else:
                mu_out = (0.35 * act_base).clamp(-1.0, 1.0)
            return mu_out, ls, next_st

    pol_misfire = _Tick0MisfirePolicy(a_good).eval()
    cfg_act = SearchConfig(
        n_candidates=4,  # Only [0=original, 1=hold_full, 2=decel, 3=hold_1step]
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        resample_future_disturbances=False,
    )
    res_act = search_at_fork(
        pol_misfire, b_act, st_act, fork_tick=0, cfg=cfg_act, unpaired_obs=False, search_seed=113, calm=True, device="cpu"
    )
    assert res_act.cand_kinds == ("original", "hold_full", "decel", "hold_1step")
    q_orig_0 = float(res_act.cand_q[0, 0].item())
    q_hfull_0 = float(res_act.cand_q[0, 1].item())
    q_h1_0 = float(res_act.cand_q[0, 3].item())
    assert q_h1_0 < q_orig_0, f"Expected hold_1step ({q_h1_0:.2f}) < original ({q_orig_0:.2f})"
    assert q_h1_0 < q_hfull_0, f"Expected hold_1step ({q_h1_0:.2f}) < hold_full ({q_hfull_0:.2f})"
    assert int(res_act.best_idx[0].item()) == 3, (
        f"Expected hold_1step (slot 3) to win on active tick-0 misfire unit, got {res_act.best_idx[0].item()} "
        f"(Q={res_act.cand_q[0].tolist()})"
    )
    assert float(res_act.stats["hold_1step_win_frac"]) >= 0.5


# ==============================================================================
# Test 2: Calm-Hold Zero-Mixture Concentration + Real Hflash Quiet vs Active Regression
# ==============================================================================
def test_2a_calm_hold_zero_mixture_math_blocks_leakage_while_preserving_active_mixture() -> None:
    # 3 synthetic units, K=5 candidates:
    #   u=0: calm plant (orig_q=500, hold_q=0.0, active runner-ups=15, 25, 40) -> MUST concentrate w_1 = 1.0!
    #   u=1: noisy dominant hold (orig_q=100, hold_q=5.0, active runner-ups=20, 30, 50) -> MUST concentrate w_1 = 1.0!
    #   u=2: active winner (orig_q=100, hold_q=80, active winners=20, 24, 28) -> MUST keep smooth soft top-3!
    cand_q = torch.tensor(
        [
            [500.0, 0.0, 15.0, 25.0, 40.0],
            [100.0, 5.0, 20.0, 30.0, 50.0],
            [100.0, 80.0, 20.0, 24.0, 28.0],
        ],
        dtype=torch.float64,
    )
    cand_surv = torch.ones_like(cand_q, dtype=torch.bool)
    surv_prob = torch.ones_like(cand_q, dtype=torch.float64)
    cand_sticks = torch.full_like(cand_q, 48, dtype=torch.long)
    order = _lexicographic_order(cand_q, cand_surv, surv_prob, cand_sticks)
    best_idx = order[:, 0]
    assert best_idx.tolist() == [1, 1, 2]
    orig_q = cand_q[:, 0]
    best_q = cand_q[torch.arange(3), best_idx]
    tie_thresh = torch.full((3,), 0.05, dtype=torch.float64)
    genuine_improve = torch.tensor([True, True, True], dtype=torch.bool)

    w_off, conf_off = _compute_weights_and_confidence(
        cand_q,
        cand_surv,
        cand_surv,
        order,
        best_idx,
        orig_q,
        best_q,
        tie_thresh,
        genuine_improve,
        beta=12.0,
        top_k_cap=3,
        calm_hold_zero_mixture=False,
    )
    w_on, conf_on = _compute_weights_and_confidence(
        cand_q,
        cand_surv,
        cand_surv,
        order,
        best_idx,
        orig_q,
        best_q,
        tie_thresh,
        genuine_improve,
        beta=12.0,
        top_k_cap=3,
        calm_hold_zero_mixture=True,
    )

    # Without calm_hold_zero_mixture, u=0 leaks >50% weight onto bad active candidates (Q=15, Q=25)!
    assert float(w_off[0, 1].item()) < 0.50
    # With calm_hold_zero_mixture=True, u=0 and u=1 concentrate 100.0% onto Hold (k=1)!
    assert float(w_on[0, 1].item()) == pytest.approx(1.0, abs=1e-12)
    assert float(w_on[0, 2:].sum().item()) == pytest.approx(0.0, abs=1e-12)
    assert float(w_on[1, 1].item()) == pytest.approx(1.0, abs=1e-12)
    assert float(w_on[1, 2:].sum().item()) == pytest.approx(0.0, abs=1e-12)

    # Active winner u=2 keeps IDENTICAL soft top-3 weights across k=2, 3, 4!
    assert torch.allclose(w_on[2], w_off[2], atol=1e-12)
    assert float((w_on[2] > 0.05).sum().item()) == 3
    assert torch.allclose(conf_on, conf_off, atol=1e-12)


def test_2b_real_hflash_quiet_vs_active_regression_and_mixture_target() -> None:
    pol = _make_drifting_policy(bias=0.03, seed=202)
    # dev-linear-12x5 has active error units (u=0, u=1) AND zero-error quiet units (u=2, 5, 6, 7)!
    b_dev = build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=8)
    st_dev = hflash_reset(b_dev, calm=True)

    cfg_v41 = SearchConfig(
        n_candidates=24,
        horizon_ticks=48,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=20,
        diff_policy_continuation=True,
        diff_multi_knot=True,
        diff_shared_path_steps=3,
        full_horizon_hold=False,
        calm_hold_zero_mixture=False,
        diff_calm_guard=False,
    )
    cfg_v42 = SearchConfig(
        n_candidates=24,
        horizon_ticks=48,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=20,
        diff_policy_continuation=True,
        diff_multi_knot=True,
        diff_shared_path_steps=3,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        diff_calm_guard=True,
    )
    r41 = search_at_fork(pol, b_dev, st_dev, fork_tick=0, cfg=cfg_v41, search_seed=123, calm=True, device="cpu")
    r42 = search_at_fork(pol, b_dev, st_dev, fork_tick=0, cfg=cfg_v42, search_seed=123, calm=True, device="cpu")

    # Quiet drifting units u=5, 6 trigger Tail-Drift Pre-Compensation in V4.1 (active beats hold12)
    for u_q in (5, 6):
        assert int(r41.best_idx[u_q].item()) != 1, f"Expected V4.1 to miss hold on quiet unit {u_q}"
        assert float(r41.cand_q[u_q, 1].item()) > 10.0

    # Under V4.2, ALL quiet units with drifting orig_q > tie_thresh (u=2, 5, 6, 7) cleanly pick Full-H Hold
    # with Q == 0.0 and effective mixture target |a_target| <= 1e-4!
    for u_q in (2, 5, 6, 7):
        assert int(r42.best_idx[u_q].item()) == 1, f"Expected V4.2 Hold winner on quiet unit {u_q}"
        assert float(r42.best_q[u_q].item()) <= 1e-5
        assert float(r42.cand_weights[u_q, 1].item()) == pytest.approx(1.0, abs=1e-6)
        a_mix = (r42.cand_weights[u_q, :, None] * r42.cand_actions_t0[u_q]).sum(dim=0)
        assert float(a_mix.abs().max().item()) <= 1e-4, f"Expected |a_target| <= 1e-4 on quiet unit {u_q}, got {a_mix}"

    # Active-error units u=0, u=1 STILL pick active candidates with identical best_q & non-zero mixture target!
    for u_a in (0, 1):
        assert int(r42.best_idx[u_a].item()) != 1, f"Expected active winner on active unit {u_a}"
        assert int(r42.best_idx[u_a].item()) == int(r41.best_idx[u_a].item())
        assert float(r42.best_q[u_a].item()) == pytest.approx(float(r41.best_q[u_a].item()), rel=1e-5)
        a_mix_a = (r42.cand_weights[u_a, :, None] * r42.cand_actions_t0[u_a]).sum(dim=0)
        assert float(a_mix_a.abs().max().item()) > 0.05


# ==============================================================================
# Test 3: `diff_proposal` Calm Guard (Zero Counter-Shoves on Calm, Bit-Exact on Active, Art. 3 Blind-Safe)
# ==============================================================================
def test_3_diff_proposal_calm_guard_zeroes_calm_preserves_active_and_blind_symmetry() -> None:
    pol = _make_drifting_policy(bias=0.05, seed=303)
    # Mixed batch: dev-linear-12x5 (u=0,1,4 active; u=2,3,5,6,7 calm equilibrium under calm=True)
    b_dev = build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=8)
    st_dev = hflash_reset(b_dev, calm=True)
    obs = hflash_observe(b_dev, st_dev, 0, units="normalized", unpaired=False)
    prior = build_prior_v2_from_public_obs(obs, is_paired=True, device="cpu", unbatched=False)
    dt = obs["dt"].float().reshape(8)
    obs_st = init_obs_v2_state(8, b_dev.ncv, b_dev.nmv, device="cpu")
    m5_st = pol.init_state(8, b_dev.ncv, b_dev.nmv, device="cpu")
    prev_req = torch.zeros((8, b_dev.nmv), dtype=torch.float32)
    auth, a_orig = compute_public_write_auth_and_clip(obs, torch.full((8, b_dev.nmv), 0.05), device="cpu", unbatched=False)

    sister_b, sister_st, bw, _ent = build_belief_sister_worlds(
        b_dev, st_dev, fork_tick=0, prior=prior, unpaired_obs=False, n_worlds=1, device="cpu", search_seed=303
    )

    cfg_off = DiffProposalConfig(
        enabled=True,
        grad_horizon=20,
        shift_len=12,
        use_policy_continuation=True,
        multi_knot=True,
        knot_edges=(0, 2, 4, 8, 12),
        shared_path_steps=3,
        calm_guard=False,
    )
    cfg_on = DiffProposalConfig(
        enabled=True,
        grad_horizon=20,
        shift_len=12,
        use_policy_continuation=True,
        multi_knot=True,
        knot_edges=(0, 2, 4, 8, 12),
        shared_path_steps=3,
        calm_guard=True,
    )

    res_off = propose_belief_grad_result(
        sister_batch_bw=sister_b,
        sister_state_bw=sister_st,
        belief_weights=bw,
        a_orig=a_orig,
        auth_mask=auth,
        obs_fork=obs,
        fork_tick=0,
        search_seed=303,
        cfg=cfg_off,
        calm=True,
        policy=pol,
        obs_state=obs_st,
        m5_state=m5_st,
        prev_req=prev_req,
        prior=prior,
        dt=dt,
    )
    res_on = propose_belief_grad_result(
        sister_batch_bw=sister_b,
        sister_state_bw=sister_st,
        belief_weights=bw,
        a_orig=a_orig,
        auth_mask=auth,
        obs_fork=obs,
        fork_tick=0,
        search_seed=303,
        cfg=cfg_on,
        calm=True,
        policy=pol,
        obs_state=obs_st,
        m5_state=m5_st,
        prev_req=prev_req,
        prior=prior,
        dt=dt,
    )
    assert res_off is not None and res_on is not None
    assert res_off.cand_plans is not None and res_on.cand_plans is not None

    # Quiet units (u=2, 5, 6, 7): without guard, diff_proposal fabricates non-zero counter-shoves;
    # WITH calm_guard=True, all calm units output exact 0.0 and active_grad_mask == False!
    assert float(res_off.cand_actions[[5, 6]].abs().max().item()) > 0.05
    for u_q in (2, 3, 5, 6, 7):
        assert bool(res_on.active_grad_mask[u_q].item()) is False
        assert float(res_on.cand_actions[u_q].abs().max().item()) == 0.0
        assert float(res_on.cand_plans[u_q].abs().max().item()) == 0.0
        assert float(res_on.grad[u_q].abs().max().item()) == 0.0

    # Active-error units (u=0, 1, 4): 100% BIT-EXACT identical to calm_guard=False!
    for u_a in (0, 1, 4):
        assert bool(res_on.active_grad_mask[u_a].item()) is True
        assert torch.equal(res_on.cand_actions[u_a], res_off.cand_actions[u_a])
        assert torch.equal(res_on.cand_plans[u_a], res_off.cand_plans[u_a])
        assert torch.equal(res_on.grad[u_a], res_off.grad[u_a])

    # All-calm batch fast short-circuit (both multi_knot=True and multi_knot=False)
    b_q = PR.build(2, seed=42_303, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    st_q = hflash_reset(b_q, calm=True)
    obs_q = hflash_observe(b_q, st_q, 0, units="normalized", unpaired=False)
    prior_q = build_prior_v2_from_public_obs(obs_q, is_paired=True, device="cpu", unbatched=False)
    auth_q, a_orig_q = compute_public_write_auth_and_clip(
        obs_q, torch.full((2, b_q.nmv), 0.05), device="cpu", unbatched=False
    )
    sb_q, sst_q, bw_q, _ = build_belief_sister_worlds(
        b_q, st_q, fork_tick=0, prior=prior_q, unpaired_obs=False, n_worlds=1, device="cpu", search_seed=304
    )
    for use_mk in (True, False):
        cfg_sc = DiffProposalConfig(
            enabled=True,
            grad_horizon=16,
            shift_len=12,
            multi_knot=use_mk,
            knot_edges=(0, 2, 4, 8, 12),
            shared_path_steps=3,
            calm_guard=True,
        )
        res_sc = propose_belief_grad_result(
            sister_batch_bw=sb_q,
            sister_state_bw=sst_q,
            belief_weights=bw_q,
            a_orig=a_orig_q,
            auth_mask=auth_q,
            obs_fork=obs_q,
            fork_tick=0,
            search_seed=304,
            cfg=cfg_sc,
            calm=True,
        )
        assert res_sc is not None
        assert bool(res_sc.active_grad_mask.any().item()) is False
        assert float(res_sc.cand_actions.abs().max().item()) == 0.0
        if use_mk:
            assert res_sc.cand_plans is not None and float(res_sc.cand_plans.abs().max().item()) == 0.0
        else:
            assert res_sc.cand_plans is None

    # Art. 3 Blind POMDP symmetry check with calm_guard=True (swapping +K <-> -K yields identical result!)
    sb_bl, sst_bl, bw_bl, ent_bl = build_belief_sister_worlds(
        b_q, st_q, fork_tick=0, prior=None, unpaired_obs=True, n_worlds=2, device="cpu", search_seed=305
    )
    assert int(bw_bl.shape[1]) == 2 and bool((ent_bl > 0.5).all().item())
    res_bl = propose_belief_grad_result(
        sister_batch_bw=sb_bl,
        sister_state_bw=sst_bl,
        belief_weights=bw_bl,
        a_orig=a_orig_q,
        auth_mask=auth_q,
        obs_fork=obs_q,
        fork_tick=0,
        search_seed=305,
        cfg=cfg_on,
        calm=True,
        unpaired_obs=True,
    )
    assert res_bl is not None
    assert bool(res_bl.active_grad_mask.any().item()) is False
    assert float(res_bl.cand_actions.abs().max().item()) == 0.0


# ==============================================================================
# Test 4: `chunk_omega_decay` Weighting in `M5SearchDistillEngine.distill_update`
# ==============================================================================
def test_4_chunk_omega_decay_controls_tau0_vs_tail_gradient_weight(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunk_omega_decay"):
        SearchDistillConfig(out_dir=str(tmp_path / "bad_omega"), chunk_omega_decay=0.0)
    with pytest.raises(ValueError, match="chunk_omega_decay"):
        SearchDistillConfig(out_dir=str(tmp_path / "bad_omega2"), chunk_omega_decay=1.5)

    # Build a synthetic M=4 chunk item where tau=0 target is +0.8 and tau=1,2,3 targets are -0.8
    # Under omega=0.92: tau=0 weight is 1/(1+0.92+0.846+0.779)=28.2% -> tail (-0.8) wins!
    # Under omega=0.40: tau=0 weight is 1/(1+0.40+0.16+0.064)=61.6% -> tau=0 (+0.8) wins!
    b_lin = PR.build(1, seed=44_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    st = hflash_reset(b_lin, calm=True)
    obs = hflash_observe(b_lin, st, 0, units="normalized", unpaired=False)
    prior = build_prior_v2_from_public_obs(obs, is_paired=True, device="cpu", unbatched=False)[0]
    obs_v2, _ = build_obs_v2_from_public_obs(obs, mv_req=torch.zeros(1, 5), state=None, units="normalized", device="cpu")
    active_mvs = [j for j in range(5) if float(obs_v2.mv_mask[0, j].item()) > 0.5]
    assert len(active_mvs) >= 1
    mv_j = active_mvs[0]
    obs_step = select_obs_v2_step(obs_v2, 0, device="cpu")
    obs_prefix = [obs_step] * 4
    chunk_obs = stack_obs_v2_steps([obs_step] * 3, dim=1)
    chunk_act = torch.zeros((4, 5), dtype=torch.float32)
    chunk_act[0, mv_j] = 0.8
    chunk_act[1:, mv_j] = -0.8
    item = SearchReplayItem(
        obs_prefix=obs_prefix,
        obs_v2_at_fork=obs_step,
        prefix_exec_actions=torch.zeros((0, 5), dtype=torch.float32),
        prefix_true_obs_y=torch.zeros((0, 12), dtype=torch.float32),
        prefix_valid_cv=torch.zeros((0, 12), dtype=torch.bool),
        prior=prior,
        dt=1.0,
        auth_mask=torch.ones((5,), dtype=torch.bool),
        cand_actions_t0=torch.zeros((2, 5), dtype=torch.float32),
        cand_weights=torch.tensor([1.0, 0.0], dtype=torch.float32),
        sample_confidence=1.0,
        target_value=0.0,
        elite_macro=torch.zeros((2, 5), dtype=torch.float32),
        orig_q=1.0,
        best_q=0.0,
        improvement_over_orig=1.0,
        chunk_obs_v2=chunk_obs,
        chunk_actions=chunk_act,
        chunk_auth_mask=torch.ones((4, 5), dtype=torch.bool),
        chunk_value_targets=torch.zeros((4,), dtype=torch.float32),
        chunk_valid_mask=torch.ones((4,), dtype=torch.bool),
        chunk_len=4,
    )

    def _trained_mu0(omega: float) -> float:
        cfg = SearchDistillConfig(
            out_dir=str(tmp_path / f"omega_{omega}"),
            size="tiny",
            window=16,
            patch=4,
            refresh=4,
            distill_target_mode="best",
            dense_chunk_len=4,
            chunk_omega_decay=omega,
            prefix_grad_len=4,
            lr=2e-3,
            w_val=0.0,
            beta_ema=0.0,
            device="cpu",
            seed=4401,
        )
        eng = M5SearchDistillEngine(cfg)
        for _ in range(35):
            eng.distill_update([item], step_optimizer=True)
        eng.wrapper.policy.eval()
        with torch.no_grad():
            full_seq = stack_obs_v2_steps([obs_v2] * 5, dim=1)
            mu = eng.wrapper.policy.forward_sequence(full_seq, prior.unsqueeze(0), torch.tensor([1.0]))[0][0, -1, mv_j]
        return float(mu.item())

    mu_092 = _trained_mu0(0.92)
    mu_040 = _trained_mu0(0.40)
    assert mu_040 > 0.20, f"Expected omega=0.40 to prioritize tau=0 (+0.8), got {mu_040:.4f}"
    assert mu_092 < -0.10, f"Expected omega=0.92 to be pulled by tau>=1 (-0.8), got {mu_092:.4f}"


# ==============================================================================
# Test 5: `--v42-flagship` CLI & Config Wiring + 2-Step End-to-End Smoke Run
# ==============================================================================
def test_5_v42_flagship_cli_wiring_and_end_to_end_smoke_run(tmp_path: Path) -> None:
    ap = build_arg_parser()

    # 5A. Legacy defaults remain 100% backward-compatible
    cfg_leg = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_leg.full_horizon_hold is False
    assert cfg_leg.calm_hold_zero_mixture is False
    assert cfg_leg.diff_calm_guard is False
    assert cfg_leg.distill_target_mode == "mixture"
    assert cfg_leg.dense_chunk_len == 1
    assert cfg_leg.chunk_omega_decay == pytest.approx(0.92)
    assert cfg_leg.collect_with_ema is False

    # 5B. `--v4-flagship` (V4.1) remains 100% unchanged!
    cfg_v41 = args_to_search_distill_config(ap.parse_args(["--v4-flagship"]))
    assert cfg_v41.full_horizon_hold is False
    assert cfg_v41.calm_hold_zero_mixture is False
    assert cfg_v41.diff_calm_guard is False
    assert cfg_v41.distill_target_mode == "best"
    assert cfg_v41.dense_chunk_len == 8
    assert cfg_v41.chunk_omega_decay == pytest.approx(0.92)
    assert cfg_v41.collect_with_ema is True
    assert cfg_v41.ema_step_per_iter is False
    assert cfg_v41.fresh_mix_frac == pytest.approx(0.0)
    assert cfg_v41.policy_age_half_life == pytest.approx(40.0)
    assert cfg_v41.beta_ema == pytest.approx(0.05)
    assert cfg_v41.compile_policy is False

    # 5C. `--v42-flagship` enables all V4.2 flagship contracts + inherits V4.1 wins!
    cfg_v42 = args_to_search_distill_config(ap.parse_args(["--v42-flagship"]))
    assert cfg_v42.full_horizon_hold is True
    assert cfg_v42.calm_hold_zero_mixture is True
    assert cfg_v42.diff_calm_guard is True
    assert cfg_v42.distill_target_mode == "mixture"
    assert cfg_v42.dense_chunk_len == 1
    assert cfg_v42.chunk_omega_decay == pytest.approx(0.40)
    assert cfg_v42.collect_with_ema is True
    assert cfg_v42.ema_step_per_iter is False
    assert cfg_v42.fresh_mix_frac == pytest.approx(0.0)
    assert cfg_v42.policy_age_half_life == pytest.approx(40.0)
    assert cfg_v42.beta_ema == pytest.approx(0.05)
    assert cfg_v42.compile_policy is False
    assert cfg_v42.adaptive_horizon is True
    assert cfg_v42.diff_multi_knot is True
    assert cfg_v42.use_belief_grad_proposal is True
    assert cfg_v42.diff_policy_continuation is True
    assert cfg_v42.prune_collapsed_worlds is True
    assert cfg_v42.lazy_hist_ring is True
    assert cfg_v42.fast_fp32_clip is True
    assert cfg_v42.reuse_offset0_state is True
    assert cfg_v42.search_tail_refresh_mult == 2
    assert cfg_v42.jitter_wired_fork_parity is True
    assert cfg_v42.allow_tf32 is True
    assert cfg_v42.stream_segments == 4
    assert cfg_v42.long_stream_prob == pytest.approx(0.333)

    # 5D. Explicit CLI flags cleanly override `--v42-flagship`
    cfg_ovr = args_to_search_distill_config(
        ap.parse_args(
            [
                "--v42-flagship",
                "--no-full-horizon-hold",
                "--no-calm-hold-zero-mixture",
                "--no-diff-calm-guard",
                "--distill-target-mode",
                "best",
                "--dense-chunk-len",
                "4",
                "--chunk-omega-decay",
                "0.65",
            ]
        )
    )
    assert cfg_ovr.full_horizon_hold is False
    assert cfg_ovr.calm_hold_zero_mixture is False
    assert cfg_ovr.diff_calm_guard is False
    assert cfg_ovr.distill_target_mode == "best"
    assert cfg_ovr.dense_chunk_len == 4
    assert cfg_ovr.chunk_omega_decay == pytest.approx(0.65)

    # 5E. End-to-end 2-step smoke run of M5SearchDistillEngine under `--v42-flagship`
    out_dir = tmp_path / "v42_smoke"
    smoke_args = ap.parse_args(
        [
            "--out",
            str(out_dir),
            "--v42-flagship",
            "--size",
            "tiny",
            "--window",
            "16",
            "--patch",
            "4",
            "--refresh",
            "4",
            "--batch-size",
            "2",
            "--episode-steps",
            "16",
            "--max-prehistory",
            "4",
            "--n-candidates",
            "8",
            "--macro-len",
            "2",
            "--horizon-ticks",
            "16",
            "--n-forks-per-ep",
            "2",
            "--n-belief-worlds",
            "2",
            "--distill-updates",
            "2",
            "--distill-batch-size",
            "4",
            "--prefix-grad-len",
            "4",
            "--replay-capacity",
            "32",
            "--reanalyze-store-frac",
            "1.0",
            "--reanalyze-every",
            "2",
            "--reanalyze-batch",
            "2",
            "--reanalyze-min-age",
            "0",
            "--eval-every",
            "0",
            "--full-eval-every",
            "0",
            "--no-final-full-eval",
            "--save-every",
            "2",
            "--iters",
            "2",
            "--device",
            "cpu",
            "--seed",
            "4202",
        ]
    )
    cfg_smoke = args_to_search_distill_config(smoke_args)
    eng = M5SearchDistillEngine(cfg_smoke)
    assert eng.search_cfg.full_horizon_hold is True
    assert eng.search_cfg.calm_hold_zero_mixture is True
    assert eng.search_cfg.diff_calm_guard is True
    assert eng.search_cfg.dense_chunk_len == 1

    # Step 1: Collect a quiet linear episode (with slightly drifting EMA policy so Hold wins!)
    _drifting_bias = 0.04
    with torch.no_grad():
        eng.ema_policy.mu_head.bias.fill_(_drifting_bias)
    tkt_quiet = SearchTicket(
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
        env_seed=42_501,
        wo_seed=42_601,
        search_seed=42_701,
    )
    col_q = eng.collect_search_step(0, ticket=tkt_quiet)
    assert col_q["n_forks_added"] > 0
    n_calm_hold_seen = 0
    for it in eng.replay_buffer.items:
        assert it.chunk_len == 1
        assert float(it.cand_weights.sum().item()) == pytest.approx(1.0, abs=1e-5)
        assert torch.isfinite(it.cand_actions_t0).all()
        assert torch.isfinite(it.cand_weights).all()
        # Whenever Hold (k=1) wins cleanly on a calm plant, mixture target concentrates 100% onto a = 0!
        a_tgt = (it.cand_weights[:, None] * it.cand_actions_t0).sum(dim=0)
        if int(it.cand_weights.argmax().item()) == 1 and float(it.best_q) <= 1.0:
            n_calm_hold_seen += 1
            assert float(it.cand_weights[1].item()) == pytest.approx(1.0, abs=1e-6)
            assert float(a_tgt.abs().max().item()) <= 1e-4
    assert n_calm_hold_seen >= 1, "Expected at least one calm Full-H Hold winner on quiet episode!"

    # Run 2 distillation updates + full 2-iter train() smoke (including Reanalyze & deploy checkpoint export)
    upd = eng.distill_update(eng.replay_buffer.items, step_optimizer=True, current_iter=1)
    assert math.isfinite(upd["distill_loss"]) and math.isfinite(upd["policy_loss"]) and upd["stepped"] == 1.0

    summary = eng.train()
    assert summary["completed_step"] == 2
    assert (out_dir / "actor.pt").exists()
    ckpt = torch.load(out_dir / "actor.pt", map_location="cpu", weights_only=False)
    validate_deploy_state_dict(ckpt["state_dict"])
    deployed = load_m5_deploy_checkpoint(out_dir / "actor.pt", device="cpu")
    assert deployed is not None
