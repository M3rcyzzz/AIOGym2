"""Comprehensive mathematical & unit test suite for `aio/m6/rloo_v2.py` (`CRN-RLOO v2` core)."""
from __future__ import annotations

import math

import pytest
import torch

from aio.m6.model import y_to_box_v2
from aio.m6.rloo_v2 import (
    CRNRLOOV2Config,
    ar1_conditional_gaussian_log_prob,
    ar1_prev_innovations_from_sequence,
    ar1_sequence_gaussian_log_prob,
    compute_alive_only_crn_rloo_advantages,
    compute_delta_box_anchor_loss,
    compute_log_std_anchor_loss,
    compute_tail_augmented_returns,
    compute_tail_augmented_rloo_advantages,
    resolve_rloo_v2_std,
    sample_ar1_exploration_step,
    sample_subset_mv_explore_mask,
)


def _reference_discounted_returns(costs: torch.Tensor, gamma: float) -> torch.Tensor:
    """Reference reverse-Horner discounted return over full trajectory."""
    out = torch.empty(costs.shape, device=costs.device, dtype=torch.float32)
    run = torch.zeros(costs.shape[:-1], device=costs.device, dtype=torch.float32)
    c_f = costs.float()
    for t in range(int(costs.shape[-1]) - 1, -1, -1):
        run = -c_f[..., t] + float(gamma) * run
        out[..., t] = run
    return out


# ==============================================================================
# 1. Alive-Only Separated Operational + Bounded Survival CRN-RLOO Advantages
# ==============================================================================
class TestAliveOnlyCRNRLOO:
    def test_zero_mean_invariant_across_mixed_trips_offsets_and_clips(self) -> None:
        gen = torch.Generator().manual_seed(2026)
        u_dim, g_dim, t_dim = 12, 8, 96
        # Include large constant per-unit offsets (10_000+) to stress numerical stability.
        unit_offset = torch.tensor(
            [0.0, 1.0, 50.0, 1e4, 0.2, 5.0, 1e3, 0.0, 250.0, 1e4, 3.0, 0.5],
            dtype=torch.float32,
        )[:, None, None]
        op_cost = unit_offset + torch.rand((u_dim, g_dim, t_dim), generator=gen) * 4.0
        alive_pre = torch.ones((u_dim, g_dim, t_dim), dtype=torch.bool)
        tripped = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.bool)

        # Create diverse trip schedules across units:
        # - units 0..2: all survive
        # - units 3..5: 1-3 forks trip at staggered ticks
        # - units 6..7: 7 of 8 forks trip (tests n_alive == 1 -> adv == 0 tail)
        # - unit 8: all 8 forks trip at staggered ticks
        # - unit 9: 2 forks already dead before t=0
        # - unit 10..11: half trip with tight clipping
        trip_specs = [
            (3, 7, 15), (4, 5, 10), (4, 6, 40), (4, 7, 70),
            (5, 0, 5), (5, 1, 25), (5, 2, 55),
            (6, 0, 8), (6, 1, 16), (6, 2, 24), (6, 3, 32), (6, 4, 40), (6, 5, 48), (6, 6, 56),
            (7, 0, 12), (7, 1, 12), (7, 2, 12), (7, 3, 12), (7, 4, 12), (7, 5, 12), (7, 6, 12),
            (8, 0, 5), (8, 1, 15), (8, 2, 25), (8, 3, 35), (8, 4, 45), (8, 5, 55), (8, 6, 65), (8, 7, 75),
            (10, 4, 20), (10, 5, 30), (10, 6, 40), (10, 7, 50),
            (11, 0, 0), (11, 1, 1), (11, 2, 95),
        ]
        for u, g, kt in trip_specs:
            tripped[u, g, kt] = True
            op_cost[u, g, kt:] = 500.0
            if kt + 1 < t_dim:
                alive_pre[u, g, kt + 1 :] = False
        alive_pre[9, :2, :] = False
        op_cost[9, :2, :] = 500.0

        for adv_clip in (4.0, 2.0, None):
            out = compute_alive_only_crn_rloo_advantages(
                op_cost, alive_pre, tripped, gamma=0.996, survival_weight=1.5, survival_clip=2.5, adv_clip=adv_clip
            )
            assert out.adv.shape == (u_dim, g_dim, t_dim)
            assert torch.isfinite(out.adv).all()
            assert (out.r_surv >= 0.0).all() and (out.r_surv <= 1.0 + 1e-6).all()
            assert out.adv_surv.abs().max().item() <= 2.5 + 1e-6
            if adv_clip is not None:
                assert out.adv.abs().max().item() <= adv_clip + 1e-6

            # Dead ticks must have identically 0.0 advantage.
            assert (out.adv[~alive_pre] == 0.0).all()
            # Whenever n_alive <= 1, advantage must be identically 0.0.
            low_alive = out.n_alive[:, None, :] <= 1
            assert (out.adv[low_alive.expand_as(out.adv)] == 0.0).all()

            # Exact zero-mean invariant on EVERY (u, t) with n_alive >= 2.
            has_pair = out.n_alive >= 2
            alive_f = alive_pre.float()
            alive_mean = (out.adv * alive_f).sum(dim=1) / out.n_alive.clamp_min(1).float()
            max_err = float(alive_mean[has_pair].abs().max().item())
            assert max_err < 1e-6, f"Alive zero-mean violated: max_err={max_err} (adv_clip={adv_clip})"
            assert out.telemetry["max_abs_alive_mean"] < 1e-6

    def test_zero_dead_sibling_contamination_500_vs_50000_and_nan(self) -> None:
        gen = torch.Generator().manual_seed(7)
        u_dim, g_dim, t_dim, k_trip = 4, 8, 80, 25
        base_cost = 0.5 + torch.rand((u_dim, g_dim, t_dim), generator=gen) * 3.0
        alive_pre = torch.ones((u_dim, g_dim, t_dim), dtype=torch.bool)
        tripped = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.bool)

        # Forks 6 and 7 trip at k_trip (and fork 5 trips at k_trip + 10).
        tripped[:, 6, k_trip] = True
        tripped[:, 7, k_trip] = True
        tripped[:, 5, k_trip + 10] = True
        alive_pre[:, 6, k_trip + 1 :] = False
        alive_pre[:, 7, k_trip + 1 :] = False
        alive_pre[:, 5, k_trip + 11 :] = False

        cost_500 = base_cost.clone()
        cost_50000 = base_cost.clone()
        cost_nan = base_cost.clone()
        for g_idx, kt in ((6, k_trip), (7, k_trip), (5, k_trip + 10)):
            cost_500[:, g_idx, kt:] = 500.0
            cost_50000[:, g_idx, kt:] = 50_000.0
            cost_nan[:, g_idx, kt:] = float("nan")

        out_500 = compute_alive_only_crn_rloo_advantages(cost_500, alive_pre, tripped)
        out_50000 = compute_alive_only_crn_rloo_advantages(cost_50000, alive_pre, tripped)
        out_nan = compute_alive_only_crn_rloo_advantages(cost_nan, alive_pre, tripped)

        # Literally 0.000 shift across ALL surviving forks AND ALL ticks (both t <= k_trip and t > k_trip).
        assert float((out_500.adv - out_50000.adv).abs().max().item()) == 0.0
        assert float((out_500.adv_op - out_50000.adv_op).abs().max().item()) == 0.0
        assert float((out_500.r_op - out_50000.r_op).abs().max().item()) == 0.0
        assert float((out_500.r_surv - out_50000.r_surv).abs().max().item()) == 0.0
        assert float((out_500.adv - out_nan.adv).abs().max().item()) == 0.0

        # At t > k_trip + 10 (after all 3 trips), surviving forks 0..4 must match an isolated
        # 5-fork survivor-only group bit-for-bit (zero dead-corpse contamination!).
        surv_only = compute_alive_only_crn_rloo_advantages(
            base_cost[:, :5, :],
            torch.ones((u_dim, 5, t_dim), dtype=torch.bool),
            torch.zeros((u_dim, 5, t_dim), dtype=torch.bool),
        )
        post_diff = float((out_500.adv[:, :5, k_trip + 11 :] - surv_only.adv[:, :, k_trip + 11 :]).abs().max().item())
        assert post_diff == 0.0, f"Post-trip surviving forks shifted by {post_diff}"

    def test_sharp_tripping_penalty_at_t_le_ktrip_and_no_suicide_bonus(self) -> None:
        u_dim, g_dim, t_dim, k_trip = 2, 4, 64, 20
        # Surviving forks 0, 1, 2 pay 1.0, 1.5, 2.0; suicidal fork 3 pays ultra-low 0.05 before tripping!
        op_cost = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.float32)
        op_cost[:, 0, :] = 1.0
        op_cost[:, 1, :] = 1.5
        op_cost[:, 2, :] = 2.0
        op_cost[:, 3, :k_trip] = 0.05
        op_cost[:, 3, k_trip:] = 500.0

        alive_pre = torch.ones((u_dim, g_dim, t_dim), dtype=torch.bool)
        alive_pre[:, 3, k_trip + 1 :] = False
        tripped_event = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.bool)
        tripped_event[:, 3, k_trip] = True
        tripped_cum = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.bool)
        tripped_cum[:, 3, k_trip:] = True

        out_ev = compute_alive_only_crn_rloo_advantages(op_cost, alive_pre, tripped_event, survival_weight=1.5)
        out_cu = compute_alive_only_crn_rloo_advantages(op_cost, alive_pre, tripped_cum, survival_weight=1.5)

        # Event-only and cumulative trip flags produce bit-identical outputs.
        assert torch.equal(out_ev.adv, out_cu.adv)
        assert torch.equal(out_ev.r_op, out_cu.r_op)
        assert torch.equal(out_ev.r_surv, out_cu.r_surv)

        # Suicidal fork receives ZERO operational suicide bonus and sharp negative penalty at ALL t <= k_trip.
        assert (out_ev.adv_op[:, 3, :] == 0.0).all()
        assert (out_ev.adv[:, 3, : k_trip + 1] < -2.0).all()
        assert (out_ev.adv[:, 3, k_trip + 1 :] == 0.0).all()

        # Surviving forks preserve exact operational ordering (fork 0 > fork 1 > fork 2) at EVERY tick!
        assert (out_ev.adv[:, 0, :] > out_ev.adv[:, 1, :]).all()
        assert (out_ev.adv[:, 1, :] > out_ev.adv[:, 2, :]).all()
        # Surviving forks beat tripping fork at all t <= k_trip.
        assert (out_ev.adv[:, :3, : k_trip + 1] > out_ev.adv[:, 3:4, : k_trip + 1]).all()

    def test_survival_monotonicity_earlier_vs_later_trip(self) -> None:
        u_dim, g_dim, t_dim = 1, 4, 100
        op_cost = torch.ones((u_dim, g_dim, t_dim), dtype=torch.float32)
        alive_pre = torch.ones((u_dim, g_dim, t_dim), dtype=torch.bool)
        tripped = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.bool)
        # Fork 0 survives, fork 1 trips at 75, fork 2 trips at 40, fork 3 trips at 15.
        for g_idx, kt in ((1, 75), (2, 40), (3, 15)):
            tripped[0, g_idx, kt] = True
            alive_pre[0, g_idx, kt + 1 :] = False
            op_cost[0, g_idx, kt:] = 500.0

        out = compute_alive_only_crn_rloo_advantages(op_cost, alive_pre, tripped)
        # At t = 0..15 (all 4 alive), strict survival order: survived > kt=75 > kt=40 > kt=15.
        assert (out.r_surv[0, 0, :16] > out.r_surv[0, 1, :16]).all()
        assert (out.r_surv[0, 1, :16] > out.r_surv[0, 2, :16]).all()
        assert (out.r_surv[0, 2, :16] > out.r_surv[0, 3, :16]).all()
        assert (out.adv[0, 0, :16] > out.adv[0, 1, :16]).all()
        assert (out.adv[0, 1, :16] > out.adv[0, 2, :16]).all()
        assert (out.adv[0, 2, :16] > out.adv[0, 3, :16]).all()

    def test_quiet_plant_op_std_floor_suppresses_chatter_preserves_active_and_survival(self) -> None:
        gen = torch.Generator().manual_seed(2028)
        u_dim, g_dim, t_dim = 3, 8, 64
        op_cost = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.float32)
        alive_pre = torch.ones((u_dim, g_dim, t_dim), dtype=torch.bool)
        tripped = torch.zeros((u_dim, g_dim, t_dim), dtype=torch.bool)

        # Unit 0: quiet plant with tiny micro-chatter cost spread (~1e-4/tick -> sd(r_op) ~ 0.005).
        op_cost[0] = torch.rand((g_dim, t_dim), generator=gen) * 2e-4
        # Unit 1: active plant with large operational return spread (sd(r_op) >> 0.5).
        op_cost[1] = 2.0 + torch.linspace(0.0, 4.0, g_dim)[:, None] + torch.rand((g_dim, t_dim), generator=gen) * 0.5
        # Unit 2: quiet plant where fork 7 trips at tick 20 (tests survival signal untouched by op_std_floor).
        op_cost[2] = torch.rand((g_dim, t_dim), generator=gen) * 2e-4
        tripped[2, 7, 20] = True
        alive_pre[2, 7, 21:] = False
        op_cost[2, 7, 20:] = 500.0

        out_floored = compute_alive_only_crn_rloo_advantages(op_cost, alive_pre, tripped, op_std_floor=0.5)
        out_unfloored = compute_alive_only_crn_rloo_advantages(op_cost, alive_pre, tripped, op_std_floor=0.0)

        # Without floor, quiet micro-noise is amplified into spurious +-1.5..2.0 advantages!
        quiet_max_unfloored = float(out_unfloored.adv_op[0].abs().max().item())
        quiet_max_floored = float(out_floored.adv_op[0].abs().max().item())
        assert quiet_max_unfloored > 1.2, f"Expected unfloored quiet spike > 1.2, got {quiet_max_unfloored}"
        assert quiet_max_floored < 0.02, f"Expected floored quiet adv_op < 0.02, got {quiet_max_floored}"
        assert quiet_max_unfloored / max(quiet_max_floored, 1e-12) > 80.0

        # Active unit (sd_v >> 0.5 at early/mid ticks; all ticks with sd_v >= 0.5) is bit-identical!
        active_diff = float((out_floored.adv_op[1, :, :-1] - out_unfloored.adv_op[1, :, :-1]).abs().max().item())
        assert active_diff == 0.0, f"Active unit adv_op shifted by {active_diff}"

        # Survival advantage on mixed-trip quiet unit is NEVER attenuated by op_std_floor.
        assert torch.equal(out_floored.adv_surv, out_unfloored.adv_surv)
        assert (out_floored.adv[2, 7, :21] < -2.0).all()

        # Exact zero-mean E[adv | alive_pre] == 0.0 strictly preserved across all units & ticks.
        alive_f = alive_pre.float()
        alive_mean = (out_floored.adv * alive_f).sum(dim=1) / out_floored.n_alive.clamp_min(1).float()
        assert float(alive_mean.abs().max().item()) < 1e-6
        assert out_floored.telemetry["max_abs_alive_mean"] < 1e-6

        # Tail-augmented wrapper forwards op_std_floor bit-identically to full-horizon call.
        out_tail = compute_tail_augmented_rloo_advantages(
            op_cost[..., :32], alive_pre[..., :32], tripped[..., :32],
            op_cost[..., 32:], alive_pre[..., 32:], tripped[..., 32:],
            op_std_floor=0.5,
        )
        assert torch.equal(out_tail.adv, out_floored.adv[..., :32])
        assert torch.equal(out_tail.adv_op, out_floored.adv_op[..., :32])
        assert float(out_tail.adv_op[0].abs().max().item()) < 0.02


# ==============================================================================
# 2. Exact Conditional AR(1) Exploration Sampler & Squashed Log-Prob
# ==============================================================================
class TestAR1Exploration:
    def test_stationary_marginal_variance_autocorr_and_reset(self) -> None:
        gen = torch.Generator().manual_seed(1234)
        n_traj, t_len, m_dim = 8192, 96, 2
        rho, sigma = 0.88, 0.12
        mu = torch.zeros((n_traj, m_dim), dtype=torch.float32)

        e_state = None
        e_hist = []
        reset_tick = 48
        for t in range(t_len):
            rst = torch.full((n_traj,), t == reset_tick, dtype=torch.bool) if e_state is not None else None
            step = sample_ar1_exploration_step(
                mu, sigma, e_state, rho=rho, is_reset=rst, generator=gen, u_clip=None
            )
            e_state = step.e_next
            e_hist.append(step.e_next)
        e_seq = torch.stack(e_hist, dim=1)  # (N, T, M)

        # Stationary marginal variance Var(e_t) == sigma^2 at initial, mid, post-reset, and late ticks.
        target_var = sigma * sigma
        for t_chk in (0, 1, 10, 47, 48, 49, 95):
            emp_var = float(e_seq[:, t_chk, :].var(unbiased=False).item())
            assert abs(emp_var - target_var) / target_var < 0.04, f"t={t_chk}: emp_var={emp_var} vs {target_var}"

        # Empirical lag-1 autocorrelation matches rho=0.88 on non-reset transitions.
        e0 = e_seq[:, 20:47, :].reshape(-1)
        e1 = e_seq[:, 21:48, :].reshape(-1)
        corr = float(((e0 - e0.mean()) * (e1 - e1.mean())).mean().item() / (e0.std() * e1.std()).item())
        assert abs(corr - rho) < 0.015, f"Lag-1 corr={corr} vs rho={rho}"

        # Clean reset breaks temporal correlation completely at reset_tick.
        eb = e_seq[:, reset_tick - 1, :].reshape(-1)
        ea = e_seq[:, reset_tick, :].reshape(-1)
        corr_rst = float(((eb - eb.mean()) * (ea - ea.mean())).mean().item() / (eb.std() * ea.std()).item())
        assert abs(corr_rst) < 0.03, f"Reset correlation leak: corr_rst={corr_rst}"

    def test_exact_ppo_log_prob_parity_and_ratio_one(self) -> None:
        gen = torch.Generator().manual_seed(99)
        u_dim, g_dim, t_len, m_dim = 4, 8, 48, 10
        rho = 0.88

        mu_seq = torch.randn((u_dim, g_dim, t_len, m_dim), generator=gen) * 0.8
        sig_seq = 0.08 + 0.08 * torch.rand((u_dim, g_dim, t_len, m_dim), generator=gen)
        mv_mask = torch.ones((u_dim, g_dim, m_dim), dtype=torch.bool)
        mv_mask[:, :, 7:] = False
        exp_mask = sample_subset_mv_explore_mask(mv_mask, max_explore_mvs=4, generator=gen)

        # Random mid-episode resets for half the units.
        rst_seq = torch.zeros((u_dim, g_dim, t_len), dtype=torch.bool)
        rst_seq[:, :, 0] = True
        rst_seq[:2, :, 24] = True

        e_state = None
        u_l, e_l, lp_old_l = [], [], []
        for t in range(t_len):
            step = sample_ar1_exploration_step(
                mu_seq[:, :, t, :],
                sig_seq[:, :, t, :],
                e_state,
                rho=rho,
                is_reset=rst_seq[:, :, t],
                explore_mask=exp_mask,
                generator=gen,
            )
            e_state = step.e_next
            u_l.append(step.u_raw)
            e_l.append(step.e_next)
            lp_old_l.append(step.log_prob)

        u_raw_seq = torch.stack(u_l, dim=2)
        e_seq = torch.stack(e_l, dim=2)
        lp_old_per_mv = torch.stack(lp_old_l, dim=2)

        # Vectorized PPO update log-prob evaluation across the entire sequence.
        e_prev_seq, rst_out = ar1_prev_innovations_from_sequence(e_seq, is_reset=rst_seq)
        lp_new_per_mv = ar1_conditional_gaussian_log_prob(
            u_raw_seq, mu_seq, sig_seq, e_prev_seq, rho=rho, is_reset=rst_out, mask=exp_mask, reduce_mv=False
        )
        max_diff_mv = float((lp_new_per_mv - lp_old_per_mv).abs().max().item())
        assert max_diff_mv < 1e-6, f"Per-MV lp_new != lp_old: max_diff={max_diff_mv}"

        exp_f = exp_mask.unsqueeze(2).float()
        lp_old_red = (lp_old_per_mv * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)
        lp_new_red = ar1_conditional_gaussian_log_prob(
            u_raw_seq, mu_seq, sig_seq, e_prev_seq, rho=rho, is_reset=rst_out, mask=exp_mask, reduce_mv=True
        )
        ratio = torch.exp(lp_new_red - lp_old_red)
        assert float((lp_new_red - lp_old_red).abs().max().item()) < 1e-6
        assert float((ratio - 1.0).abs().max().item()) < 1e-6

        # Non-explored MVs must have strictly 0 log_prob and strictly 0 gradient.
        mu_grad = mu_seq.clone().requires_grad_(True)
        lp_g = ar1_conditional_gaussian_log_prob(
            u_raw_seq, mu_grad, sig_seq, e_prev_seq, rho=rho, is_reset=rst_out, mask=exp_mask, reduce_mv=True
        )
        lp_g.sum().backward()
        assert mu_grad.grad is not None
        non_exp = (~exp_mask).unsqueeze(2).expand_as(mu_grad)
        assert (mu_grad.grad[non_exp] == 0.0).all()

        # Reconstructing e_prev from (u_raw - mu) matches stored e_seq within < 1e-6 when unclipped.
        e_from_diff = torch.where(exp_mask.unsqueeze(2), u_raw_seq - mu_seq, torch.zeros_like(u_raw_seq))
        e_prev_diff, _ = ar1_prev_innovations_from_sequence(e_from_diff, is_reset=rst_seq)
        lp_from_diff = ar1_conditional_gaussian_log_prob(
            u_raw_seq, mu_seq, sig_seq, e_prev_diff, rho=rho, is_reset=rst_out, mask=exp_mask, reduce_mv=True
        )
        assert float((lp_from_diff - lp_old_red).abs().max().item()) < 1e-5

    def test_squashed_density_integrates_to_one_and_handles_extremes(self) -> None:
        # High-resolution midpoint quadrature over y in (-1, 1) confirms exact tanh Jacobian.
        n_grid = 20_000
        dy = 2.0 / n_grid
        y_grid = torch.linspace(-1.0 + 0.5 * dy, 1.0 - 0.5 * dy, n_grid, dtype=torch.float64)
        u_grid = torch.atanh(y_grid).float()

        for mu_v, sig_v, ep_v, rst in (
            (0.0, 0.12, 0.0, True),
            (0.45, 0.14, -0.18, False),
            (-1.1, 0.10, 0.25, False),
        ):
            lp = ar1_conditional_gaussian_log_prob(
                u_grid,
                torch.full_like(u_grid, mu_v),
                torch.full_like(u_grid, sig_v),
                torch.full_like(u_grid, ep_v),
                rho=0.88,
                is_reset=rst,
            )
            integral = float(torch.exp(lp.double()).sum().item() * dy)
            assert abs(integral - 1.0) < 1e-4, f"Density integral={integral} for mu={mu_v}, sig={sig_v}, rst={rst}"

        # Extreme u_raw must stay finite with finite gradients (softplus Jacobian never underflows).
        u_ext = torch.tensor([-15.0, -6.0, 0.0, 6.0, 15.0], dtype=torch.float32)
        mu_ext = torch.zeros_like(u_ext, requires_grad=True)
        sig_ext = torch.full_like(u_ext, 0.12, requires_grad=True)
        lp_ext = ar1_conditional_gaussian_log_prob(u_ext, mu_ext, sig_ext, rho=0.88, is_reset=True)
        assert torch.isfinite(lp_ext).all()
        lp_ext.sum().backward()
        assert torch.isfinite(mu_ext.grad).all() and torch.isfinite(sig_ext.grad).all()

    @pytest.mark.parametrize("is_reset", [False, True])
    def test_unbiased_score_function_gradient_vs_finite_difference(self, is_reset: bool) -> None:
        gen = torch.Generator().manual_seed(314159 if not is_reset else 271828)
        n_mc = 250_000
        rho = 0.88
        mu_val, sig_val, ep_val = 0.35, 0.12, 0.15

        def reward_fn(y: torch.Tensor) -> torch.Tensor:
            return torch.sin(2.5 * y) - 0.7 * y.square() + 0.4 * y

        eps = torch.randn((n_mc,), generator=gen, dtype=torch.float32)
        e_prev = torch.full((n_mc,), ep_val, dtype=torch.float32)
        mu_p = torch.tensor(mu_val, dtype=torch.float32, requires_grad=True)
        sig_p = torch.tensor(sig_val, dtype=torch.float32, requires_grad=True)

        # Sample detached action u_raw from exact conditional AR(1) distribution.
        with torch.no_grad():
            samp = sample_ar1_exploration_step(
                mu_p.expand(n_mc),
                sig_p.expand(n_mc),
                e_prev,
                rho=rho,
                is_reset=is_reset,
                eps=eps,
                u_clip=None,
            )
            r_val = reward_fn(samp.y)
            r_centered = r_val - r_val.mean()

        # Score-function (REINFORCE) gradient estimate via ar1_conditional_gaussian_log_prob.
        lp = ar1_conditional_gaussian_log_prob(
            samp.u_raw, mu_p.expand(n_mc), sig_p.expand(n_mc), e_prev, rho=rho, is_reset=is_reset
        )
        sf_obj = (r_centered * lp).mean()
        g_mu_sf, g_sig_sf = torch.autograd.grad(sf_obj, (mu_p, sig_p), retain_graph=True)

        # Verify fundamental zero-score identity E[grad log p] == 0.
        g_mu_zero, g_sig_zero = torch.autograd.grad(lp.mean(), (mu_p, sig_p))
        assert abs(float(g_mu_zero.item())) < 0.05
        assert abs(float(g_sig_zero.item())) < 0.15

        # Central finite-difference ground truth with CRN on the same eps draw.
        h = 1e-4

        def eval_j(m: float, s: float) -> float:
            with torch.no_grad():
                st = sample_ar1_exploration_step(
                    torch.full((n_mc,), m), torch.full((n_mc,), s), e_prev,
                    rho=rho, is_reset=is_reset, eps=eps, u_clip=None,
                )
                return float(reward_fn(st.y).double().mean().item())

        g_mu_fd = (eval_j(mu_val + h, sig_val) - eval_j(mu_val - h, sig_val)) / (2.0 * h)
        g_sig_fd = (eval_j(mu_val, sig_val + h) - eval_j(mu_val, sig_val - h)) / (2.0 * h)

        rel_err_mu = abs(float(g_mu_sf.item()) - g_mu_fd) / max(abs(g_mu_fd), 1e-6)
        rel_err_sig = abs(float(g_sig_sf.item()) - g_sig_fd) / max(abs(g_sig_fd), 1e-6)
        assert rel_err_mu < 0.02, f"Score-fn dJ/dmu mismatch: sf={g_mu_sf.item():.5f} vs fd={g_mu_fd:.5f}"
        assert rel_err_sig < 0.04, f"Score-fn dJ/dsig mismatch: sf={g_sig_sf.item():.5f} vs fd={g_sig_fd:.5f}"

    def test_low_pass_plant_snr_gain_and_move_tv_reduction_vs_iid(self) -> None:
        # First-order low-pass plant: x_{t+1} = a * x_t + (1 - a) * u_t, tau = 20.
        n_traj, t_len, burn = 2048, 256, 100
        tau, sigma, rho = 20.0, 0.12, 0.88
        a = math.exp(-1.0 / tau)
        mu = torch.zeros((n_traj, 1), dtype=torch.float32)

        def run_plant(rho_val: float, seed: int) -> tuple[float, float, float]:
            gen = torch.Generator().manual_seed(seed)
            x = torch.zeros((n_traj, 1), dtype=torch.float32)
            e_st = None
            xs, us = [], []
            for _ in range(t_len):
                step = sample_ar1_exploration_step(mu, sigma, e_st, rho=rho_val, generator=gen, u_clip=None)
                e_st = step.e_next
                u = step.e_next
                x = a * x + (1.0 - a) * u
                xs.append(x)
                us.append(u)
            x_ss = torch.stack(xs[burn:], dim=1)
            u_ss = torch.stack(us[burn:], dim=1)
            du = u_ss[:, 1:] - u_ss[:, :-1]
            out_var = float(x_ss.var(unbiased=False).item())
            move_tv_sq = float(du.square().mean().item())
            move_tv_l1 = float(du.abs().mean().item())
            return out_var, move_tv_sq, move_tv_l1

        var_ar1, tv_sq_ar1, tv_l1_ar1 = run_plant(rho, seed=42)
        var_iid, tv_sq_iid, tv_l1_iid = run_plant(0.0, seed=43)

        snr_gain = var_ar1 / var_iid
        tv_sq_reduction = tv_sq_iid / tv_sq_ar1
        tv_l1_reduction = tv_l1_iid / tv_l1_ar1

        # Theoretical values: SNR gain = (1 + a*rho)/(1 - a*rho) = 11.28x (>8x),
        # move-TV^2 reduction = 1/(1 - rho) = 8.33x (>5x), move-TV L1 reduction = 2.89x.
        assert snr_gain > 8.0, f"Expected >8x plant output SNR gain, got {snr_gain:.2f}x"
        assert tv_sq_reduction > 5.0, f"Expected >5x move-TV^2 reduction, got {tv_sq_reduction:.2f}x"
        assert tv_l1_reduction > 2.5, f"Expected >2.5x L1 move-TV reduction, got {tv_l1_reduction:.2f}x"

    def test_sequence_log_prob_bit_exact_parity_chunks_reset_and_live_grad(self) -> None:
        gen = torch.Generator().manual_seed(7501)
        u_dim, g_dim, t_len, m_dim = 4, 8, 48, 10
        rho = 0.88

        mu_seq = torch.randn((u_dim, g_dim, t_len, m_dim), generator=gen) * 0.9
        # Include an extreme mu near u_clip=6.0 to confirm bit-exact parity even under clipping.
        mu_seq[0, 0, 5:10, 0] = 5.95
        sig_seq = 0.08 + 0.08 * torch.rand((u_dim, g_dim, t_len, m_dim), generator=gen)
        mv_mask = torch.ones((u_dim, g_dim, m_dim), dtype=torch.bool)
        mv_mask[:, :, 7:] = False
        exp_mask = sample_subset_mv_explore_mask(mv_mask, max_explore_mvs=4, generator=gen)
        exp_mask[0, 0, 0] = True  # ensure clipped MV is explored

        rst_seq = torch.zeros((u_dim, g_dim, t_len), dtype=torch.bool)
        rst_seq[:, :, 0] = True
        rst_seq[:2, :, 24] = True  # units 0..1 reset at chunk boundary; units 2..3 continue

        e_state = None
        u_l, e_l, lp_old_l = [], [], []
        for t in range(t_len):
            step = sample_ar1_exploration_step(
                mu_seq[:, :, t, :],
                sig_seq[:, :, t, :],
                e_state,
                rho=rho,
                is_reset=rst_seq[:, :, t],
                explore_mask=exp_mask,
                generator=gen,
                u_clip=6.0,
            )
            e_state = step.e_next
            u_l.append(step.u_raw)
            e_l.append(step.e_next)
            lp_old_l.append(step.log_prob)

        u_raw_seq = torch.stack(u_l, dim=2)
        e_seq = torch.stack(e_l, dim=2)
        lp_old_mv = torch.stack(lp_old_l, dim=2)
        exp_f = exp_mask.unsqueeze(2).float()
        lp_old_red = (lp_old_mv * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)

        # 1. Bit-exact 0.000e+00 parity at theta == theta_old (ratio == 1.0 exactly!).
        lp_seq_mv = ar1_sequence_gaussian_log_prob(
            u_raw_seq, mu_seq, sig_seq, rho=rho, is_reset=rst_seq, mask=exp_mask, reduce_mv=False
        )
        lp_seq_red = ar1_sequence_gaussian_log_prob(
            u_raw_seq, mu_seq, sig_seq, rho=rho, is_reset=rst_seq, mask=exp_mask, reduce_mv=True
        )
        assert float((lp_seq_mv - lp_old_mv).abs().max().item()) == 0.0
        assert float((lp_seq_red - lp_old_red).abs().max().item()) == 0.0
        ratio = torch.exp(lp_seq_red - lp_old_red)
        assert float((ratio - 1.0).abs().max().item()) == 0.0

        # 2. Chunked continuation via prev_e_init matches unchunked sequence bit-for-bit across
        #    BOTH reset units (units 0..1) and continuing units (units 2..3) at boundary t=24!
        lp_chunk2 = ar1_sequence_gaussian_log_prob(
            u_raw_seq[:, :, 24:, :],
            mu_seq[:, :, 24:, :],
            sig_seq[:, :, 24:, :],
            rho=rho,
            is_reset=rst_seq[:, :, 24:],
            prev_e_init=e_seq[:, :, 23, :],
            mask=exp_mask,
            reduce_mv=False,
        )
        assert float((lp_chunk2 - lp_seq_mv[:, :, 24:, :]).abs().max().item()) == 0.0

        # 3. Exact live transition derivative d(lp_t)/d(mu_{t-1}) == -rho * d(lp_t)/d(mu_t) on non-reset ticks,
        #    and exact 0.0 cross-reset gradient leakage across is_reset[:, :, 24] = True!
        mu_g = mu_seq.clone().requires_grad_(True)
        lp_g = ar1_sequence_gaussian_log_prob(
            u_raw_seq, mu_g, sig_seq, rho=rho, is_reset=rst_seq, mask=exp_mask, reduce_mv=False
        )
        (grad_t10,) = torch.autograd.grad(lp_g[:, :, 10, :].sum(), mu_g, retain_graph=True)
        assert float(grad_t10[:, :, 9, :].abs().max().item()) > 0.0
        assert float((grad_t10[:, :, 9, :] + rho * grad_t10[:, :, 10, :]).abs().max().item()) < 1e-5
        assert (grad_t10[:, :, :9, :] == 0.0).all() and (grad_t10[:, :, 11:, :] == 0.0).all()

        # On reset units (0..1), post-reset ticks t >= 24 must send EXACT 0.0 gradient into t < 24.
        (grad_post,) = torch.autograd.grad(lp_g[:2, :, 24:, :].sum(), mu_g, retain_graph=True)
        assert (grad_post[:2, :, :24, :] == 0.0).all()
        # Non-explored MVs always receive exact 0.0 gradient.
        (grad_all,) = torch.autograd.grad(lp_g.sum(), mu_g)
        assert (grad_all[(~exp_mask).unsqueeze(2).expand_as(grad_all)] == 0.0).all()

        # 4. Time-varying mask zeros both masked tick and subsequent e_prev_live coupling cleanly.
        tv_mask = exp_mask.unsqueeze(2).expand_as(u_raw_seq).clone()
        tv_mask[:, :, 15, :] = False
        mu_tv = mu_seq.clone().requires_grad_(True)
        lp_tv = ar1_sequence_gaussian_log_prob(
            u_raw_seq, mu_tv, sig_seq, rho=rho, is_reset=rst_seq, mask=tv_mask, reduce_mv=False
        )
        lp_tv.sum().backward()
        assert mu_tv.grad is not None and (mu_tv.grad[:, :, 15, :] == 0.0).all()

        # 5. Edge lengths T == 0 and T == 1.
        lp_t0 = ar1_sequence_gaussian_log_prob(u_raw_seq[:, :, :0, :], mu_seq[:, :, :0, :], sig_seq[:, :, :0, :], rho=rho, reduce_mv=True)
        assert lp_t0.shape == (u_dim, g_dim, 0)
        lp_t1 = ar1_sequence_gaussian_log_prob(u_raw_seq[:, :, :1, :], mu_seq[:, :, :1, :], sig_seq[:, :, :1, :], rho=rho, mask=exp_mask, reduce_mv=False)
        assert float((lp_t1 - lp_old_mv[:, :, :1, :]).abs().max().item()) == 0.0

    def test_sequence_unbiased_constant_shift_gradient_vs_crn_fd_and_detached_8p33x_bias(self) -> None:
        gen = torch.Generator().manual_seed(20260750)
        n_mc, t_len, m_dim = 80_000, 16, 1
        rho = 0.88
        base_mu = torch.linspace(-0.25, 0.35, t_len, dtype=torch.float32).view(1, t_len, m_dim)
        time_ramp = torch.linspace(0.0, 1.0, t_len, dtype=torch.float32).view(1, t_len, m_dim)
        sig_val = 0.12
        # Antithetic Gaussian draws dramatically reduce Monte Carlo variance while keeping the
        # exact same marginal N(0, I) distribution at every tick.
        eps_half = torch.randn((n_mc // 2, t_len, m_dim), generator=gen, dtype=torch.float32)
        eps_seq = torch.cat((eps_half, -eps_half), dim=0)

        def rollout_sequence(delta_v: float, alpha_v: float, sigma_v: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mu_s = (base_mu + delta_v + alpha_v * time_ramp).expand(n_mc, t_len, m_dim)
            e_st = None
            u_l, e_l, r_l = [], [], []
            x = torch.zeros((n_mc, m_dim), dtype=torch.float32)
            for t in range(t_len):
                st = sample_ar1_exploration_step(
                    mu_s[:, t, :], sigma_v, e_st, rho=rho, eps=eps_seq[:, t, :], u_clip=None
                )
                e_st = st.e_next
                y_t = st.y
                # Low-pass plant dynamics so multi-step AR(1) correlation genuinely matters.
                x = 0.80 * x + 0.20 * y_t
                r_t = torch.sin(2.0 * x) + 0.6 * y_t - 0.5 * y_t.square()
                u_l.append(st.u_raw)
                e_l.append(st.e_next)
                r_l.append(r_t.squeeze(-1))
            return torch.stack(u_l, dim=1), torch.stack(e_l, dim=1), torch.stack(r_l, dim=1)

        with torch.no_grad():
            u_raw_seq, e_seq, r_seq = rollout_sequence(0.0, 0.0, sig_val)
            r_tot = r_seq.sum(dim=1)
            r_tot_c = r_tot - r_tot.mean()
            # Causal per-tick reward-to-go R_t = sum_{s >= t} r_s (gamma = 1.0).
            r_ctg = torch.flip(torch.cumsum(torch.flip(r_seq, dims=[1]), dim=1), dims=[1])
            r_ctg_c = r_ctg - r_ctg.mean(dim=0, keepdim=True)

        # 1. Exact algebraic check: detached e_prev inflates constant-shift d(lp_t)/d(delta) by 1/(1-rho) = 8.3333x!
        delta_p = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        alpha_p = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        sigma_p = torch.tensor(sig_val, dtype=torch.float32, requires_grad=True)
        mu_live = (base_mu + delta_p + alpha_p * time_ramp).expand(n_mc, t_len, m_dim)

        lp_live = ar1_sequence_gaussian_log_prob(u_raw_seq, mu_live, sigma_p, rho=rho, reduce_mv=True)
        e_prev_det, rst_det = ar1_prev_innovations_from_sequence(e_seq.detach())
        lp_det = ar1_conditional_gaussian_log_prob(
            u_raw_seq, mu_live, sigma_p, e_prev_det, rho=rho, is_reset=rst_det, reduce_mv=True
        )

        # Per-tick algebraic derivative ratio on non-reset ticks t >= 1.
        for t_chk in (1, 5, 15):
            (g_l,) = torch.autograd.grad(lp_live[:64, t_chk].sum(), delta_p, retain_graph=True)
            (g_d,) = torch.autograd.grad(lp_det[:64, t_chk].sum(), delta_p, retain_graph=True)
            ratio_bias = float((g_d / g_l).item())
            expected_bias = 1.0 / (1.0 - rho)  # 8.333333...
            assert abs(ratio_bias - expected_bias) < 1e-4, f"t={t_chk}: bias={ratio_bias} vs {expected_bias}"

        # 2. Exact score-function gradients (trajectory return AND causal per-tick reward-to-go).
        g_delta_live, g_alpha_live, g_sig_live = torch.autograd.grad(
            (r_tot_c * lp_live.sum(dim=1)).mean(), (delta_p, alpha_p, sigma_p), retain_graph=True
        )
        (g_delta_ctg,) = torch.autograd.grad((r_ctg_c * lp_live).sum(dim=1).mean(), delta_p, retain_graph=True)
        (g_delta_det,) = torch.autograd.grad((r_tot_c * lp_det.sum(dim=1)).mean(), delta_p, retain_graph=True)
        # Zero-score identity E[grad log p_seq] == 0.
        g_zero_d, g_zero_a = torch.autograd.grad(lp_live.sum(dim=1).mean(), (delta_p, alpha_p))
        assert abs(float(g_zero_d.item())) < 0.08
        assert abs(float(g_zero_a.item())) < 0.08

        # 3. Exact CRN central finite differences on the identical eps_seq draws.
        h = 1e-4

        def eval_j(dv: float, av: float, sv: float) -> float:
            with torch.no_grad():
                _, _, rs = rollout_sequence(dv, av, sv)
                return float(rs.sum(dim=1).double().mean().item())

        g_delta_fd = (eval_j(+h, 0.0, sig_val) - eval_j(-h, 0.0, sig_val)) / (2.0 * h)
        g_alpha_fd = (eval_j(0.0, +h, sig_val) - eval_j(0.0, -h, sig_val)) / (2.0 * h)
        g_sig_fd = (eval_j(0.0, 0.0, sig_val + h) - eval_j(0.0, 0.0, sig_val - h)) / (2.0 * h)

        rel_delta = abs(float(g_delta_live.item()) - g_delta_fd) / max(abs(g_delta_fd), 1e-6)
        rel_ctg = abs(float(g_delta_ctg.item()) - g_delta_fd) / max(abs(g_delta_fd), 1e-6)
        rel_alpha = abs(float(g_alpha_live.item()) - g_alpha_fd) / max(abs(g_alpha_fd), 1e-6)
        rel_sig = abs(float(g_sig_live.item()) - g_sig_fd) / max(abs(g_sig_fd), 1e-6)

        assert rel_delta < 0.02, f"Constant-shift live grad mismatch: {g_delta_live.item():.5f} vs FD {g_delta_fd:.5f}"
        assert rel_ctg < 0.02, f"Causal reward-to-go live grad mismatch: {g_delta_ctg.item():.5f} vs FD {g_delta_fd:.5f}"
        assert rel_alpha < 0.02, f"Time-varying shift live grad mismatch: {g_alpha_live.item():.5f} vs FD {g_alpha_fd:.5f}"
        assert rel_sig < 0.02, f"Sigma live grad mismatch: {g_sig_live.item():.5f} vs FD {g_sig_fd:.5f}"

        # Detached e_prev exhibits massive multi-fold inflation (~4.5x over T=16; 8.33x per non-reset tick!).
        detached_mult = float(g_delta_det.item()) / g_delta_fd
        assert detached_mult > 4.0, f"Expected massive detached bias >4x, got {detached_mult:.2f}x"

    def test_sequence_epoch2_ppo_shift_ratio_unbiased_vs_detached(self) -> None:
        gen = torch.Generator().manual_seed(7502)
        b_dim, t_len, m_dim = 16, 32, 4
        rho, sigma = 0.88, 0.12
        mu_old = torch.randn((b_dim, t_len, m_dim), generator=gen) * 0.3

        e_st = None
        u_l, e_l, lp_l = [], [], []
        for t in range(t_len):
            st = sample_ar1_exploration_step(mu_old[:, t, :], sigma, e_st, rho=rho, generator=gen, u_clip=None)
            e_st = st.e_next
            u_l.append(st.u_raw)
            e_l.append(st.e_next)
            lp_l.append(st.log_prob)
        u_raw_seq = torch.stack(u_l, dim=1)
        e_seq = torch.stack(e_l, dim=1)
        lp_old = torch.stack(lp_l, dim=1)

        # Small constant Epoch-2 policy shift delta = +0.02.
        delta = 0.02
        mu_new = mu_old + delta
        lp_live = ar1_sequence_gaussian_log_prob(u_raw_seq, mu_new, sigma, rho=rho, reduce_mv=False)
        e_prev_det, rst_det = ar1_prev_innovations_from_sequence(e_seq)
        lp_det = ar1_conditional_gaussian_log_prob(u_raw_seq, mu_new, sigma, e_prev_det, rho=rho, is_reset=rst_det, reduce_mv=False)

        # Exact expected mean log-ratio KL on non-reset ticks:
        #   live:     -0.5 * ((1 - rho) * delta)^2 / ((1 - rho^2) * sigma^2) = -0.5 * (1 - rho)/(1 + rho) * (delta/sigma)^2
        #   detached: -0.5 * delta^2 / ((1 - rho^2) * sigma^2)  --> (1/(1-rho))^2 = 69.44x larger!
        d_lp_live = float((lp_live[:, 1:, :] - lp_old[:, 1:, :]).abs().mean().item())
        d_lp_det = float((lp_det[:, 1:, :] - lp_old[:, 1:, :]).abs().mean().item())
        assert d_lp_det / max(d_lp_live, 1e-12) > 7.5
        assert d_lp_live < 0.05  # stays cleanly inside PPO clip region!


# ==============================================================================
# 3. Subset-MV Exploration Mask
# ==============================================================================
class TestSubsetMVExploreMask:
    def test_exact_cardinality_zero_inactive_leaks_and_group_sharing(self) -> None:
        gen = torch.Generator().manual_seed(777)
        for u_dim, g_dim, m_dim, k_max in (
            (32, 8, 20, 4),
            (16, 8, 48, 4),
            (16, 8, 1, 4),   # SISO
            (16, 8, 3, 4),   # M < max_explore_mvs
        ):
            mv_mask_u = torch.zeros((u_dim, m_dim), dtype=torch.bool)
            for u in range(u_dim):
                if u == 0:
                    # Edge case: 0 active MVs.
                    continue
                n_act = 1 + (u % m_dim)
                perm = torch.randperm(m_dim, generator=gen)[:n_act]
                mv_mask_u[u, perm] = True
            mv_mask = mv_mask_u[:, None, :].expand(u_dim, g_dim, m_dim).clone()

            exp_shared = sample_subset_mv_explore_mask(
                mv_mask, max_explore_mvs=k_max, share_across_group=True, generator=gen
            )
            assert exp_shared.shape == mv_mask.shape and exp_shared.dtype == torch.bool
            # Zero leaks on inactive MVs.
            assert not bool((exp_shared & (~mv_mask)).any().item())
            # Exact cardinality min(M_active, k_max) on every (u, g).
            expected_cnt = mv_mask.sum(dim=-1).clamp_max(k_max)
            assert torch.equal(exp_shared.sum(dim=-1), expected_cnt)
            # Identical mask shared across all G CRN siblings when mv_mask is group-uniform.
            assert torch.equal(exp_shared, exp_shared[:, :1, :].expand_as(exp_shared))

            # Independent per-fork mode still respects cardinality & zero leaks.
            exp_indep = sample_subset_mv_explore_mask(
                mv_mask, max_explore_mvs=k_max, share_across_group=False, generator=gen
            )
            assert not bool((exp_indep & (~mv_mask)).any().item())
            assert torch.equal(exp_indep.sum(dim=-1), expected_cnt)

        # 2D (U, M) float mask input also supported cleanly.
        m2d = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        e2d = sample_subset_mv_explore_mask(m2d, max_explore_mvs=3, generator=gen)
        assert e2d.shape == (2, 6)
        assert int(e2d[0].sum().item()) == 3 and not bool(e2d[0, 2].item())
        assert int(e2d[1].sum().item()) == 0

        # Heterogeneous mv_mask across siblings in the same group still has zero leaks & exact cardinality.
        het_mask = torch.ones((4, 8, 10), dtype=torch.bool)
        het_mask[:, 0, :6] = False  # only 4 active
        het_mask[:, 1, :8] = False  # only 2 active
        het_mask[:, 2, :] = False   # 0 active
        exp_het = sample_subset_mv_explore_mask(het_mask, max_explore_mvs=4, share_across_group=True, generator=gen)
        assert not bool((exp_het & (~het_mask)).any().item())
        assert torch.equal(exp_het.sum(dim=-1), het_mask.sum(dim=-1).clamp_max(4))

    def test_exact_uniform_coverage_across_active_mvs(self) -> None:
        gen = torch.Generator().manual_seed(2027)
        n_draws, m_dim, k_max = 24_000, 20, 4
        active_idx = [0, 2, 3, 5, 7, 8, 10, 12, 14, 15, 17, 19]  # 12 active, 8 inactive
        mv_mask = torch.zeros((n_draws, 1, m_dim), dtype=torch.bool)
        mv_mask[:, :, active_idx] = True

        exp = sample_subset_mv_explore_mask(mv_mask, max_explore_mvs=k_max, generator=gen)
        freq = exp[:, 0, :].float().mean(dim=0)
        expected_p = k_max / float(len(active_idx))  # 4/12 = 1/3

        for m in range(m_dim):
            if m in active_idx:
                assert abs(float(freq[m].item()) - expected_p) < 0.015, f"MV {m}: freq={freq[m]:.4f} vs {expected_p:.4f}"
            else:
                assert float(freq[m].item()) == 0.0, f"Inactive MV {m} leaked with freq={freq[m]}"


# ==============================================================================
# 4. Sigma-Decoupled Physical `delta_box` SmoothL1 Trust-Region Anchor
# ==============================================================================
class TestDeltaBoxAnchorLoss:
    def test_exact_sigma_invariance_and_smooth_finite_gradients(self) -> None:
        gen = torch.Generator().manual_seed(55)
        u_dim, g_dim, t_len, m_dim = 4, 8, 32, 10
        mu_cur_base = torch.randn((u_dim, g_dim, t_len, m_dim), generator=gen) * 0.9
        mu_anc = mu_cur_base + torch.randn((u_dim, g_dim, t_len, m_dim), generator=gen) * 0.25
        mv_mask = torch.ones((u_dim, g_dim, t_len, m_dim), dtype=torch.bool)
        mv_mask[:, :, :, 8:] = False
        alive_pre = torch.ones((u_dim, g_dim, t_len), dtype=torch.bool)
        alive_pre[:, 7, 16:] = False

        losses, grads = [], []
        for sig_val in (0.02, 0.08, 0.15):
            # Policy carries sigma_val (0.02 vs 0.15); delta_box anchor operates purely on y = tanh(mu).
            _ = torch.full_like(mu_cur_base, sig_val)
            mu_c = mu_cur_base.clone().requires_grad_(True)
            y_cur = torch.tanh(mu_c)
            y_anc = torch.tanh(mu_anc)
            loss = compute_delta_box_anchor_loss(
                y_cur, y_anc, mv_mask, alive_pre, anchor_beta=0.02, quiet_mult=2.0
            )
            loss.backward()
            assert torch.isfinite(loss)
            assert mu_c.grad is not None and torch.isfinite(mu_c.grad).all()
            losses.append(loss.detach())
            grads.append(mu_c.grad.detach())

        # Literally 0.0 difference across sigma = 0.02 vs 0.08 vs 0.15.
        assert float((losses[0] - losses[1]).abs().item()) == 0.0
        assert float((losses[0] - losses[2]).abs().item()) == 0.0
        assert float((grads[0] - grads[2]).abs().max().item()) == 0.0

        # Masked MVs and dead ticks receive strictly 0.0 gradient.
        assert (grads[0][:, :, :, 8:] == 0.0).all()
        assert (grads[0][:, 7, 16:, :] == 0.0).all()

    def test_outer_pi_quiet_multipliers_zero_at_identity_and_empty_mask(self) -> None:
        y_anc = torch.tensor([[[0.005, 0.6, -0.5, 0.01]]], dtype=torch.float32)  # (1, 1, 4)
        y_cur = (y_anc + 0.15).requires_grad_(True)
        mv_mask = torch.ones((1, 1, 4), dtype=torch.bool)
        alive_pre = torch.ones((1, 1), dtype=torch.bool)
        outer_pi = torch.tensor([[False, True, False, True]])  # (1, 4) time-invariant broadcast onto (1, 1, 4)

        loss_base = compute_delta_box_anchor_loss(y_cur, y_anc, mv_mask, alive_pre, anchor_beta=0.02)
        loss_opi = compute_delta_box_anchor_loss(
            y_cur, y_anc, mv_mask, alive_pre, anchor_beta=0.02, outer_pi_mask=outer_pi, outer_pi_mult=3.0
        )
        loss_quiet = compute_delta_box_anchor_loss(
            y_cur, y_anc, mv_mask, alive_pre, anchor_beta=0.02, quiet_mult=2.5, quiet_thresh=0.02
        )
        assert float(loss_opi.item()) > float(loss_base.item())
        assert float(loss_quiet.item()) > float(loss_base.item())

        # Exact manual verification of SmoothL1 in physical box_v2 stroke space.
        d_cur = y_to_box_v2(y_cur.detach())
        d_anc = y_to_box_v2(y_anc)
        raw = torch.nn.functional.smooth_l1_loss(d_cur, d_anc, beta=0.02, reduction="none")
        w_expected = torch.tensor([[[2.5, 1.0, 1.0, 2.5]]])
        assert abs(float(loss_quiet.item()) - float((raw * w_expected).sum().item() / 4.0)) < 1e-6

        # Identity y_cur == y_anchor has exact 0.0 loss and 0.0 gradient; anchor is detached.
        y_id = y_anc.clone().requires_grad_(True)
        y_anc_req = y_anc.clone().requires_grad_(True)
        l_id = compute_delta_box_anchor_loss(y_id, y_anc_req, mv_mask, alive_pre)
        l_id.backward()
        assert float(l_id.item()) == 0.0
        assert float(y_id.grad.abs().max().item()) == 0.0
        assert y_anc_req.grad is None

        # Empty valid mask returns differentiable 0.0 without NaN.
        y_e = y_cur.detach().clone().requires_grad_(True)
        l_empty = compute_delta_box_anchor_loss(y_e, y_anc, torch.zeros_like(mv_mask), alive_pre)
        l_empty.backward()
        assert float(l_empty.item()) == 0.0 and float(y_e.grad.abs().max().item()) == 0.0

    def test_log_std_anchor_and_std_resolver(self) -> None:
        log_std = torch.tensor([-10.0, -1.8, 10.0])
        sig = resolve_rloo_v2_std(log_std, std_min=0.08, std_max=0.16)
        assert abs(float(sig[0].item()) - 0.08) < 1e-3
        assert abs(float(sig[1].item()) - 0.12) < 1e-6
        assert abs(float(sig[2].item()) - 0.16) < 1e-3

        s_cur = torch.full((2, 4, 3), 0.14, requires_grad=True)
        s_anc = torch.full((2, 4, 3), 0.10)
        l_s = compute_log_std_anchor_loss(s_cur, s_anc, torch.ones((2, 4, 3), dtype=torch.bool), torch.ones((2, 4), dtype=torch.bool))
        expected = (math.log(0.14) - math.log(0.10)) ** 2
        assert abs(float(l_s.item()) - expected) < 1e-6
        l_s.backward()
        assert torch.isfinite(s_cur.grad).all()


# ==============================================================================
# 5. Two-Segment Horizon Return Builder (T_bptt + No-Grad T_tail)
# ==============================================================================
class TestTailAugmentedReturns:
    def test_bit_for_bit_parity_with_full_384_step_discounted_sum(self) -> None:
        gen = torch.Generator().manual_seed(384)
        u_dim, g_dim, t_bptt, t_tail = 8, 8, 192, 192
        gamma = 0.996

        c_act = torch.rand((u_dim, g_dim, t_bptt), generator=gen) * 5.0
        c_tail = torch.rand((u_dim, g_dim, t_tail), generator=gen) * 5.0
        c_full = torch.cat((c_act, c_tail), dim=-1)

        r_full = _reference_discounted_returns(c_full, gamma=gamma)
        r_two, boot = compute_tail_augmented_returns(c_act, c_tail, gamma=gamma, return_bootstrap=True)

        assert r_two.shape == (u_dim, g_dim, t_bptt)
        assert boot.shape == (u_dim, g_dim)
        # Bit-for-bit identical (max |diff| == 0.0).
        assert torch.equal(r_two, r_full[..., :t_bptt])
        assert torch.equal(boot, r_full[..., t_bptt])

        # With valid masks (simulating trips inside both segments), still bit-for-bit identical.
        v_act = torch.ones((u_dim, g_dim, t_bptt), dtype=torch.bool)
        v_tail = torch.ones((u_dim, g_dim, t_tail), dtype=torch.bool)
        v_act[:, 7, 100:] = False
        v_tail[:, 7, :] = False
        v_tail[:, 6, 50:] = False
        v_full = torch.cat((v_act, v_tail), dim=-1)
        r_full_m = _reference_discounted_returns(torch.where(v_full, c_full, torch.zeros_like(c_full)), gamma=gamma)
        r_two_m = compute_tail_augmented_returns(c_act, c_tail, gamma=gamma, active_valid=v_act, tail_valid=v_tail)
        assert torch.equal(r_two_m, r_full_m[..., :t_bptt])

        # No-tail fallback matches active-only full scan bit-for-bit.
        assert torch.equal(
            compute_tail_augmented_returns(c_act, None, gamma=gamma),
            _reference_discounted_returns(c_act, gamma=gamma),
        )

    def test_delayed_tail_trip_credit_assignment_and_rank_flip(self) -> None:
        # Simulates long_delay_rhp / slow-drift: fork 0 looks slightly better on T_bptt=192,
        # then trips during T_tail=192 at tick 230 while forks 1..3 survive cleanly!
        u_dim, g_dim, t_bptt, t_tail = 2, 4, 192, 192
        c_act = torch.ones((u_dim, g_dim, t_bptt), dtype=torch.float32) * 1.2
        c_act[:, 0, :] = 1.0  # slightly better short-term tracking during BPTT window
        c_act[:, 1, :] = 1.1
        c_act[:, 2, :] = 1.3
        c_act[:, 3, :] = 1.4

        c_tail = torch.ones((u_dim, g_dim, t_tail), dtype=torch.float32) * 1.2
        c_tail[:, 1, :] = 1.1
        c_tail[:, 2, :] = 1.3
        c_tail[:, 3, :] = 1.4

        al_act = torch.ones((u_dim, g_dim, t_bptt), dtype=torch.bool)
        tr_act = torch.zeros((u_dim, g_dim, t_bptt), dtype=torch.bool)
        al_tail = torch.ones((u_dim, g_dim, t_tail), dtype=torch.bool)
        tr_tail = torch.zeros((u_dim, g_dim, t_tail), dtype=torch.bool)

        # Fork 0 trips inside the tail at local index 38 (global tick 230).
        tr_tail[:, 0, 38] = True
        al_tail[:, 0, 39:] = False
        c_tail[:, 0, 38:] = 500.0

        out_short = compute_alive_only_crn_rloo_advantages(c_act, al_act, tr_act, gamma=0.996)
        out_aug = compute_tail_augmented_rloo_advantages(
            c_act, al_act, tr_act, c_tail, al_tail, tr_tail, gamma=0.996
        )
        out_full = compute_alive_only_crn_rloo_advantages(
            torch.cat((c_act, c_tail), dim=-1),
            torch.cat((al_act, al_tail), dim=-1),
            torch.cat((tr_act, tr_tail), dim=-1),
            gamma=0.996,
        )

        # Output is strictly sliced to T_bptt and matches full 384-step computation bit-for-bit.
        assert out_aug.adv.shape == (u_dim, g_dim, t_bptt)
        assert torch.equal(out_aug.adv, out_full.adv[..., :t_bptt])
        assert torch.equal(out_aug.r_op, out_full.r_op[..., :t_bptt])
        assert torch.equal(out_aug.r_surv, out_full.r_surv[..., :t_bptt])

        # Short-horizon myopia picked fork 0; tail-augmented credit assignment flips to fork 1 and penalizes fork 0!
        assert (out_short.adv[:, :, 0].argmax(dim=1) == 0).all()
        assert (out_aug.adv[:, :, 0].argmax(dim=1) == 1).all()
        assert (out_aug.adv[:, 0, :] < -1.0).all()
        assert out_aug.telemetry["tail_rank_flip_rate"] == 1.0


# ==============================================================================
# 6. End-to-End Composition & Validation
# ==============================================================================
class TestEndToEndAndValidation:
    def test_end_to_end_crn_rloo_v2_ppo_step_composition(self) -> None:
        cfg = CRNRLOOV2Config()
        gen = torch.Generator().manual_seed(6210)
        u_dim, g_dim, t_bptt, t_tail, m_dim = 2, cfg.group_size, 32, 32, 12

        mv_mask = torch.ones((u_dim, g_dim, m_dim), dtype=torch.bool)
        mv_mask[:, :, 10:] = False
        exp_mask = sample_subset_mv_explore_mask(mv_mask, max_explore_mvs=cfg.max_explore_mvs, generator=gen)

        mu_param = (torch.randn((u_dim, g_dim, t_bptt, m_dim), generator=gen) * 0.4).requires_grad_(True)
        log_std_param = torch.full((u_dim, g_dim, t_bptt, m_dim), -1.8, requires_grad=True)
        mu_anchor = mu_param.detach().clone()

        # Rollout phase (no grad): AR(1) exploration on subset MVs (no e_seq buffer needed!).
        with torch.no_grad():
            sig_old = resolve_rloo_v2_std(log_std_param, std_min=cfg.std_min, std_max=cfg.std_max)
            e_st = None
            u_l, lp_l = [], []
            for t in range(t_bptt):
                samp = sample_ar1_exploration_step(
                    mu_param[:, :, t, :], sig_old[:, :, t, :], e_st,
                    rho=cfg.rho, explore_mask=exp_mask, generator=gen,
                )
                e_st = samp.e_next
                u_l.append(samp.u_raw)
                lp_l.append(samp.log_prob)
            u_raw_seq = torch.stack(u_l, dim=2)
            exp_f = exp_mask.unsqueeze(2).float()
            lp_old = (torch.stack(lp_l, dim=2) * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)

        # Synthetic active + tail costs with one delayed trip in fork 7.
        c_act = 0.5 + torch.rand((u_dim, g_dim, t_bptt), generator=gen)
        c_tail = 0.5 + torch.rand((u_dim, g_dim, t_tail), generator=gen)
        al_act = torch.ones((u_dim, g_dim, t_bptt), dtype=torch.bool)
        tr_act = torch.zeros((u_dim, g_dim, t_bptt), dtype=torch.bool)
        al_tail = torch.ones((u_dim, g_dim, t_tail), dtype=torch.bool)
        tr_tail = torch.zeros((u_dim, g_dim, t_tail), dtype=torch.bool)
        tr_tail[:, 7, 10] = True
        al_tail[:, 7, 11:] = False
        c_tail[:, 7, 10:] = 500.0

        rloo = compute_tail_augmented_rloo_advantages(
            c_act, al_act, tr_act, c_tail, al_tail, tr_tail,
            gamma=cfg.gamma, survival_weight=cfg.survival_weight, survival_clip=cfg.survival_clip,
            op_std_floor=cfg.op_std_floor,
        )

        # Update phase: unbiased live-e_prev AR(1) sequence log-prob (ratio == 1.0 bit-exact!) + delta_box anchor.
        sig_cur = resolve_rloo_v2_std(log_std_param, std_min=cfg.std_min, std_max=cfg.std_max)
        lp_new = ar1_sequence_gaussian_log_prob(
            u_raw_seq, mu_param, sig_cur, rho=cfg.rho, mask=exp_mask, reduce_mv=True
        )
        ratio = torch.exp((lp_new - lp_old).clamp(-10.0, 10.0))
        assert float((ratio - 1.0).abs().max().item()) == 0.0

        l_ppo = -(torch.minimum(ratio * rloo.adv, ratio.clamp(0.8, 1.2) * rloo.adv) * al_act.float()).mean()
        l_anc = compute_delta_box_anchor_loss(
            torch.tanh(mu_param), torch.tanh(mu_anchor), mv_mask, al_act, anchor_beta=cfg.anchor_beta
        )
        loss = l_ppo + 0.1 * l_anc
        loss.backward()

        assert torch.isfinite(loss)
        assert mu_param.grad is not None and torch.isfinite(mu_param.grad).all()
        assert log_std_param.grad is not None and torch.isfinite(log_std_param.grad).all()
        assert float(mu_param.grad.abs().max().item()) > 0.0

    def test_config_and_input_validation(self) -> None:
        assert CRNRLOOV2Config().op_std_floor == 0.5
        with pytest.raises(ValueError):
            CRNRLOOV2Config(rho=1.0)
        with pytest.raises(ValueError):
            CRNRLOOV2Config(gamma=0.0)
        with pytest.raises(ValueError):
            CRNRLOOV2Config(std_min=0.2, std_max=0.1)
        with pytest.raises(ValueError):
            CRNRLOOV2Config(op_std_floor=-0.1)
        with pytest.raises(ValueError):
            CRNRLOOV2Config(group_size=1)
        with pytest.raises(ValueError):
            compute_alive_only_crn_rloo_advantages(
                torch.zeros((1, 2, 4)), torch.ones((1, 2, 4), dtype=torch.bool),
                torch.zeros((1, 2, 4), dtype=torch.bool), op_std_floor=-0.5,
            )
        with pytest.raises(ValueError):
            sample_subset_mv_explore_mask(torch.ones((2, 4), dtype=torch.bool), max_explore_mvs=-1)
        with pytest.raises(ValueError):
            ar1_conditional_gaussian_log_prob(torch.zeros(2, 3), torch.zeros(2, 3), 0.1, rho=1.0)
        with pytest.raises(ValueError):
            ar1_sequence_gaussian_log_prob(torch.zeros(3), torch.zeros(3), 0.1, rho=0.88)
        with pytest.raises(ValueError):
            ar1_sequence_gaussian_log_prob(torch.zeros(2, 4, 3), torch.zeros(2, 4, 3), 0.1, rho=1.0)
        with pytest.raises(ValueError):
            ar1_sequence_gaussian_log_prob(
                torch.zeros(2, 4, 3), torch.zeros(2, 4, 3), 0.1, rho=0.88, prev_e_init=torch.zeros(2, 2, 3)
            )
        with pytest.raises(ValueError):
            compute_delta_box_anchor_loss(torch.zeros(2, 3), torch.zeros(2, 3), torch.ones(2, 3), torch.ones(2), anchor_beta=0.0)
        # Empty tensor graceful no-op.
        empty = torch.zeros((0, 4, 8))
        out_empty = compute_alive_only_crn_rloo_advantages(empty, empty.bool(), empty.bool())
        assert out_empty.adv.shape == (0, 4, 8)
