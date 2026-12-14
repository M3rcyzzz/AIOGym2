"""Regression & H-Flash parity tests for #335 (one-tick realized position billing & reachable bounds)."""
from __future__ import annotations

from fractions import Fraction

import torch

import hflash
from aio.belief_falsify import (
    build_mimo_subspace_pair,
    run_mimo_subspace_falsification,
    verify_mimo_subspace_bounds,
)


class _PublicEvidenceProbe:
    """Verbatim #335 public-obs probe controller returning 0.7 * sign * r + 0.3 on identified mode."""

    def __init__(self, log: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
        self._log = log
        self.C: torch.Tensor | None = None

    def reset(self, info: object) -> None:
        self.C = None

    def act(self, o: dict[str, torch.Tensor]) -> torch.Tensor:
        x, y, r = o["mv_pos"], o["cv_value"], o["cv_target"] - o["cv_prev_target"]
        if not r.any():
            self.C = (0.0 if self.C is None else self.C) + y[:, :, None] * x[:, None, :]
            return torch.zeros_like(x)
        S = self.C if self.C is not None else 0.0 * r[:, :, None]
        v = ((S * r[:, None, :]).sum(-1) * r).sum(-1, keepdim=True)
        u = torch.where(v.abs() > 1e-5, 0.7 * r * v.sign() + 0.3, torch.zeros_like(x))
        self._log.append((u.clone(), o["mv_pos"].clone(), o["mv_slew"].clone()))
        return u


class _OptimalSignProbe:
    """Public-obs probe returning full +-r proposal (saturating single-step slew on identified mode)."""

    def reset(self, info: object) -> None:
        self.C: torch.Tensor | None = None

    def act(self, o: dict[str, torch.Tensor]) -> torch.Tensor:
        x, y, r = o["mv_pos"], o["cv_value"], o["cv_target"] - o["cv_prev_target"]
        if not r.any():
            self.C = (0.0 if self.C is None else self.C) + y[:, :, None] * x[:, None, :]
            return torch.zeros_like(x)
        S = self.C if self.C is not None else 0.0 * r[:, :, None]
        v = ((S * r[:, None, :]).sum(-1) * r).sum(-1, keepdim=True)
        return torch.where(v.abs() > 1e-5, r * v.sign(), torch.zeros_like(x))


def test_335_verbatim_probe_matches_hflash_step_and_fixes_gate() -> None:
    torch.set_num_threads(1)
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    ans = run_mimo_subspace_falsification(
        lambda: _PublicEvidenceProbe(calls),
        m=8,
        swap_scope="full",
    )

    # Verify one-tick execution parity directly on real H-Flash twins
    pos, neg, meta = build_mimo_subspace_pair(m=8)
    raw, at, scale = calls[0]
    assert not at.any() and bool((scale == 0.5).all())
    realized_x = []
    for j, batch in enumerate((pos, neg)):
        st = hflash.reset(batch, calm=True)
        obs = hflash.observe(batch, st, 0)
        assert torch.equal(obs["mv_slew"], scale)
        st, _ = hflash.step(batch, st, raw[j : j + 1].expand(2, -1), 0)
        realized_x.append(hflash.observe(batch, st, 1)["mv_pos"][0])
    X = torch.stack(realized_x, dim=0)
    assert float((X - 0.5 * raw).abs().max().item()) < 1e-6

    H = torch.stack((meta["H_pos"], meta["H_neg"]), dim=0)

    def _bill(x_pos: torch.Tensor) -> float:
        xd = x_pos.double()
        y = (H @ xd[:, :, None]).squeeze(-1)
        return float((0.5 * ((y - meta["b"]).square() + 0.25 * xd.square()).mean()).item())

    # Exact parity on all four canonical ablation rows
    expected_j = {
        "info_real": 0.42875,
        "info_swapped": 0.77875,
        "info_cleared": 0.50000,
        "blind": 0.50000,
    }
    for i, name in enumerate(("info_real", "info_swapped", "info_cleared", "blind")):
        u, x0, s = calls[i]
        y_exec = (x0 + u * s).clamp(-1.0, 1.0)
        row = ans["modes"][name]
        assert abs(row["J_mean"] - _bill(y_exec)) < 1e-6, f"{name}: {row['J_mean']} != {_bill(y_exec)}"
        assert abs(row["J_mean"] - expected_j[name]) < 1e-6
        assert abs(row["order_stroke_per_mv"] - float((y_exec - x0).abs().mean().item())) < 1e-6

    assert abs(ans["modes"]["info_real"]["order_stroke_per_mv"] - 0.35) < 1e-6
    assert abs(ans["modes"]["info_real"]["raw_proposal_abs_mean"] - 0.70) < 1e-6
    assert abs(ans["modes"]["info_real"]["proj_b_pos"] - 0.35) < 1e-6
    assert abs(ans["modes"]["info_real"]["proj_b_neg"] + 0.35) < 1e-6
    assert abs(ans["modes"]["info_real"]["raw_proposal_proj_b_pos"] - 0.70) < 1e-6
    assert ans["gates"]["falsification_passed"] is True


def test_335_reachable_bounds_separated_between_one_tick_and_full_box() -> None:
    torch.set_num_threads(1)
    # Exact rational bounds include 5/16 (0.3125) and 13/16 (0.8125) for one-tick slew=0.5
    witness = verify_mimo_subspace_bounds((8,))
    assert abs(witness[8]["J_one_tick_slew05_known"] - 0.3125) < 1e-12
    assert abs(witness[8]["J_one_tick_slew05_wrong"] - 0.8125) < 1e-12

    # 1. Default one-tick slew=0.5: optimal +-r hits 0.3125 (wrong sign hits 0.8125)
    rep_slew = run_mimo_subspace_falsification(_OptimalSignProbe, m=8, swap_scope="full", action_mode="one_tick_slew", mv_slew_limit=0.5)
    assert rep_slew["action_mode"] == "one_tick_slew"
    assert abs(rep_slew["reference_bounds"]["reachable_radius"] - 0.5) < 1e-12
    assert abs(rep_slew["reference_bounds"]["J_known_opt"] - 0.3125) < 1e-12
    assert abs(rep_slew["reference_bounds"]["J_wrong_sign"] - 0.8125) < 1e-12
    assert "J_paid_probe_total" not in rep_slew["reference_bounds"]
    assert abs(rep_slew["analytical_full_box_bounds"]["J_known_opt"] - 0.25) < 1e-12
    assert abs(rep_slew["analytical_full_box_bounds"]["J_paid_probe_total"] - float(Fraction(117, 320))) < 1e-12
    assert abs(rep_slew["modes"]["info_real"]["J_mean"] - 0.3125) < 1e-6
    assert abs(rep_slew["modes"]["info_swapped"]["J_mean"] - 0.8125) < 1e-6
    assert abs(rep_slew["modes"]["info_real"]["order_stroke_per_mv"] - 0.5) < 1e-6
    assert rep_slew["gates"]["falsification_passed"] is True

    # 2. Explicit full_box_endpoint mode (mv_slew=1.0): optimal +-r hits analytical 0.25 (wrong sign 1.25)
    rep_full = run_mimo_subspace_falsification(_OptimalSignProbe, m=8, swap_scope="full", action_mode="full_box_endpoint")
    assert rep_full["action_mode"] == "full_box_endpoint"
    assert abs(rep_full["mv_slew_limit"] - 1.0) < 1e-12
    assert abs(rep_full["reference_bounds"]["reachable_radius"] - 1.0) < 1e-12
    assert abs(rep_full["reference_bounds"]["J_known_opt"] - 0.25) < 1e-12
    assert abs(rep_full["reference_bounds"]["J_wrong_sign"] - 1.25) < 1e-12
    assert abs(rep_full["modes"]["info_real"]["J_mean"] - 0.25) < 1e-6
    assert abs(rep_full["modes"]["info_swapped"]["J_mean"] - 1.25) < 1e-6
    assert abs(rep_full["modes"]["info_real"]["order_stroke_per_mv"] - 1.0) < 1e-6
    assert rep_full["gates"]["falsification_passed"] is True


def test_335_prefix_realizability_and_exact_stroke_matched_random_baseline() -> None:
    """Verify #335 comment-2 follow-up:
      1. rand_stroke_matched preserves per-step per-channel |du| and L2 energy bit-for-bit across m in {4..20}.
      2. Every prefix step strictly satisfies |mv_pos - mv_prev_pos| <= mv_slew under scale/takeover_derate
         for mv_slew_limit in (0.25, 0.5, 1.0), and reject raises ValueError when mv_slew_limit < 0.5.
    """
    import pytest
    from aio.belief_falsify import sample_subspace_mode_pair

    torch.set_num_threads(1)

    # 1. Exact per-step per-channel L1-stroke & L2-energy parity of rand_sign_u across all m
    for m in (4, 8, 12, 16, 20):
        for s in range(33300, 33316):
            t = sample_subspace_mode_pair(m, seed=s)
            dx_blind = t["blind_u"].diff(dim=0).abs()
            dx_info = t["info_u"].diff(dim=0).abs()
            dx_rand_sign = t["rand_sign_u"].diff(dim=0).abs()
            assert torch.equal(dx_blind, dx_info)
            assert torch.equal(dx_blind, dx_rand_sign)
            assert torch.allclose(t["rand_sign_u"].norm(dim=-1), t["blind_u"].norm(dim=-1), atol=1e-12)

    # 2. FrameCost audit from #335 follow-up: zero slew violation across all modes for rate in (0.25, 0.5, 1.0)
    class _FrameCost:
        def __init__(self, log: list[list[float]]) -> None:
            self.gaps: list[float] = []
            log.append(self.gaps)

        def reset(self, info: object) -> None: ...

        def act(self, o: dict[str, torch.Tensor]) -> torch.Tensor:
            d = (o["mv_pos"] - o["mv_prev_pos"]).abs()
            self.gaps.append(float((d - o["mv_slew"]).max().item()))
            return torch.zeros_like(d)

    for rate in (0.25, 0.5, 1.0):
        for policy in ("scale", "takeover_derate"):
            ledger: list[list[float]] = []
            rep = run_mimo_subspace_falsification(
                lambda lg=ledger: _FrameCost(lg),
                m=8,
                seed=33302,  # seed where unscaled rand_u previously exceeded 0.51878 > 0.5!
                mv_slew_limit=rate,
                prefix_slew_policy=policy,
                sensor_noise_std=0.01,
            )
            assert rep["gates"]["prefix_realizable"] is True
            assert rep["max_prefix_slew_violation"] <= 1e-6
            for gaps in ledger:
                assert max(0.0, max(gaps)) <= 1e-6
            # Exact stroke parity between blind, info_real, and rand_stroke_matched
            st_info = rep["modes"]["info_real"]["history_stroke_per_mv"]
            st_blind = rep["modes"]["blind"]["history_stroke_per_mv"]
            st_rand_exact = rep["modes"]["rand_stroke_matched"]["history_stroke_per_mv"]
            assert abs(st_info - st_blind) < 1e-9
            assert abs(st_info - st_rand_exact) < 1e-9
            assert rep["modes"]["rand_budget"]["budget_match_kind"] == "position_l2_energy"
            assert rep["modes"]["rand_stroke_matched"]["budget_match_kind"] == "exact_per_step_per_channel_l1_and_l2"
            if policy == "scale" and rate == 0.25:
                assert abs(rep["prefix_scale"] - 0.5) < 1e-12
                assert abs(rep["separation_scale"] - (0.5 / 8.0) * 0.5) < 1e-12
                assert abs(rep["noise_to_sep_ratio"] - 0.01 / ((0.5 / 8.0) * 0.5)) < 1e-9

    # 3. prefix_slew_policy='reject' explicitly rejects unrealizable fixed slew < 0.5
    with pytest.raises(ValueError, match="Prefix requires single-step slew"):
        run_mimo_subspace_falsification(_OptimalSignProbe, m=8, mv_slew_limit=0.25, prefix_slew_policy="reject")

