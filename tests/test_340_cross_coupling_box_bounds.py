"""Regression & KKT-certificate tests for #340 (feasible box-constrained QP bounds) and #336 comment 4 (c-only swap)."""
from __future__ import annotations

import torch

from aio.belief_falsify import (
    build_cross_coupling_decision_holdout,
    run_cross_coupling_decision_falsification,
    sample_subspace_mode_pair,
)


class _AnalyticReadProbe:
    """Verbatim #340 / #336-comment-4 public-obs analytic probe ('scalar' vs 'read_c')."""

    def __init__(self, method: str) -> None:
        self.method = method
        self.uu: torch.Tensor | None = None
        self.yu: torch.Tensor | None = None

    def reset(self, info: object) -> None:
        self.uu = None
        self.yu = None

    def act(self, o: dict[str, torch.Tensor]) -> torch.Tensor:
        x, y = o["mv_pos"].double(), o["cv_value"].double()
        r = -o["cv_prev_target"].double()
        if not r.abs().any():
            xx = x.unsqueeze(2) * x.unsqueeze(1)
            yx = y.unsqueeze(2) * x.unsqueeze(1)
            self.uu = xx if self.uu is None else self.uu + xx
            self.yu = yx if self.yu is None else self.yu + yx
            return torch.zeros_like(o["mv_pos"])
        if self.uu is None or self.yu is None:
            return torch.zeros_like(o["mv_pos"])
        b = r.sign()
        m = b.shape[-1]

        def _mat(A: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return (A @ v.unsqueeze(2)).squeeze(2)

        s = (b * _mat(self.yu, b)).sum(-1, keepdim=True).sign()
        if not bool((s != 0).all().item()):
            return torch.zeros_like(o["mv_pos"])
        pos = s * b * (0.125 / 0.59)
        if self.method == "read_c":
            k = self.uu.diagonal(dim1=-2, dim2=-1).sum(1, keepdim=True) / (2.0 * (m - 1))
            z = ((m + 1.0) * b - _mat(self.uu, b) / k) / (m * k)
            measured = _mat(self.yu, z)
            t = (measured - 0.5 * s * b) / 0.30
            pos = s * (0.125 / (0.59 - 0.225**2 / 0.8125)) * (b - (0.225 / 0.8125) * t)
        return (pos / o["mv_slew"]).float().clamp(-1.0, 1.0)


def test_340_verbatim_tight_slew_0125_zero_regret_and_negative_control() -> None:
    """Verify #340 verbatim across 32 tickets (128 worlds) at mv_slew_limit=0.125."""
    torch.set_num_threads(1)
    limit = 0.125
    for m in (8, 12, 16, 20):
        for seed in (33301, 33302, 33329, 33365):
            for axes in (False, True):
                obs = run_cross_coupling_decision_falsification(
                    lambda: _AnalyticReadProbe("scalar"),
                    m=m,
                    seed=seed,
                    split="eval",
                    permute_axes=True,
                    flip_signs=axes,
                    structure="auto",
                    mv_slew_limit=limit,
                    swap_scope="full",
                )
                rb = obs["reference_bounds"]
                ub = obs["unconstrained_analytical_bounds"]
                got = obs["modes"]["info_real"]
                assert abs(rb["J_opt_mean"] - 0.020234375) < 1e-9
                assert abs(rb["J_b_only_nominal_mean"] - 0.020234375) < 1e-9
                assert abs(rb["restricted_excess"]) < 1e-12
                assert abs(rb["relative_saving_vs_b_only"]) < 1e-12
                assert rb["kkt_duality_gap_max"] < 1e-12
                assert rb["requires_c_compensation"] is False
                assert rb["is_c_negative_control"] is True
                assert all(abs(p) < 1e-12 for p in rb["opt_proj_c_per_world"])
                # Optimal b-only controller incurs ZERO regret and ZERO excess over feasible b-only
                assert abs(got["J_mean"] - 0.020234375) < 1e-7
                assert abs(got["first_move_regret"]) < 1e-7
                assert abs(got["excess_over_b_only"]) < 1e-7
                assert all(abs(p) < 1e-7 for p in got["proj_c_per_world"])
                assert obs["gates"]["matches_constrained_optimum"] is True
                assert obs["gates"]["beats_b_only_nominal"] is False
                assert obs["gates"]["c_compensation_verified"] is False
                # Unconstrained lower bounds remain cleanly separated
                assert abs(ub["J_b_only_nominal_mean"] - 0.018008474576271186) < 1e-9
                assert 0.085 < ub["relative_saving_vs_b_only"] < 0.090


def test_340_partial_clipping_tier_025_beats_naive_clipping_and_b_only() -> None:
    """Verify intermediate mv_slew_limit=0.25 where box binds on only half the axes:
    box-constrained QP certifies KKT optimality and strictly beats naive axis-clipping."""
    torch.set_num_threads(1)
    m = 8
    limit = 0.25
    spec = sample_subspace_mode_pair(m, split="eval", seed=33301, permute_axes=True, flip_signs=True, structure="auto")
    lo = torch.full((m,), -limit, dtype=torch.float64)
    hi = torch.full((m,), limit, dtype=torch.float64)
    hd = build_cross_coupling_decision_holdout(spec, box_lo=lo, box_hi=hi)
    r = hd["r"]

    def _cost(C: torch.Tensor, q: torch.Tensor) -> float:
        err = C @ q - r
        return float(0.5 * (err.square().mean() + 0.25 * q.square().mean()).item())

    for w in hd["worlds"]:
        assert w["kkt_duality_gap"] < 1e-12
        # Unconstrained optimum exceeds 0.25 on half the coordinates
        assert float(w["x_opt_unconstrained"].abs().max().item()) > limit + 0.02
        assert float(w["x_opt"].abs().max().item()) <= limit + 1e-12
        # Certified box-constrained QP strictly beats BOTH naive clipped unconstrained AND feasible b-only!
        x_naive_clip = w["x_opt_unconstrained"].clamp(-limit, limit)
        j_naive = _cost(w["C"], x_naive_clip)
        assert w["J_opt"] < j_naive - 1e-6, f"QP did not beat naive clip: {w['J_opt']} vs {j_naive}"
        assert w["J_opt"] < w["J_nominal"] - 1e-4
        assert 0.01 < w["relative_saving"] < 0.085  # strictly smaller than unconstrained 8.82%


def test_336_comment4_single_factor_c_only_swap_separates_scalar_vs_read_c() -> None:
    """Verify #336 comment 4: info_swapped_c_only ([1, 0, 3, 2]) separates b-only from genuine c-compensation."""
    torch.set_num_threads(1)
    for m in (8, 12, 16, 20):
        rep_scalar = run_cross_coupling_decision_falsification(
            lambda: _AnalyticReadProbe("scalar"),
            m=m,
            split="eval",
            seed=33301,
            permute_axes=True,
            flip_signs=True,
            structure="auto",
            mv_slew_limit=0.5,
            swap_scope="full",
        )
        rep_c = run_cross_coupling_decision_falsification(
            lambda: _AnalyticReadProbe("read_c"),
            m=m,
            split="eval",
            seed=33301,
            permute_axes=True,
            flip_signs=True,
            structure="auto",
            mv_slew_limit=0.5,
            swap_scope="full",
        )
        # 1. b-only scalar passes both-sign falsification, yet FAILS beats_b_only_nominal & c_compensation_verified
        assert rep_scalar["reference_bounds"]["requires_c_compensation"] is True
        assert rep_scalar["gates"]["zero_blind_leakage"] is True
        assert rep_scalar["gates"]["falsification_passed"] is True
        assert rep_scalar["gates"]["beats_b_only_nominal"] is False
        assert rep_scalar["gates"]["c_compensation_verified"] is False
        assert abs(rep_scalar["modes"]["info_real"]["J_mean"] - 0.018008474576271186) < 1e-6
        assert abs(rep_scalar["modes"]["info_swapped_c_only"]["J_mean"] - rep_scalar["modes"]["info_real"]["J_mean"]) < 1e-7
        assert abs(rep_scalar["c_swap_loss"]) < 1e-7
        assert abs(rep_scalar["modes"]["info_real"]["c_sign_flip_gap"]) < 1e-7

        # 2. read_c beats feasible b-only AND loses >0.006 under single-factor c-only swap with flipped c_sign_flip_gap
        assert rep_c["gates"]["zero_blind_leakage"] is True
        assert rep_c["gates"]["falsification_passed"] is True
        assert rep_c["gates"]["beats_b_only_nominal"] is True
        assert rep_c["gates"]["c_compensation_verified"] is True
        assert rep_c["c_swap_loss"] > 0.006
        assert rep_c["modes"]["info_real"]["c_sign_flip_gap"] > 0.12
        assert rep_c["modes"]["info_swapped_c_only"]["c_sign_flip_gap"] < -0.12
        # Flipping both signs ([3, 2, 1, 0]) preserves -world_b * world_c so c_sign_flip_gap stays identical!
        assert abs(rep_c["modes"]["info_swapped"]["c_sign_flip_gap"] - rep_c["modes"]["info_real"]["c_sign_flip_gap"]) < 1e-6
