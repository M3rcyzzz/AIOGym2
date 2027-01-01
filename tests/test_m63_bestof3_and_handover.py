"""Comprehensive CPU tests for M.6.3 Best-of-3 CRN + Handover Curriculum + log(N) Edge Margin + Compact Ms.

Covers:
  1. CLI flags & `M6TrainConfig` validation for all new opt-in M.6.3 flags.
  2. `compute_best_of_3_outcomes_and_weights`:
       - Exact bit-for-bit parity with `compute_dual_outcomes_and_weights` when Oracle is ineligible.
       - Safety-first dominance across all 3 candidates (`S`, `O`, `Ora`).
       - HARD ANTI-LEAK: 0% Oracle wins on quiet units (even if `cost_ora == 0.0`, `safe_ora == True`,
         and caller passed `ora_eligible == True`!).
       - HARD ANTI-LEAK: 0% Oracle wins on blind / unexcited units (`ora_eligible == False` or
         `blind_mask == True`, even if `cost_ora == 0.0`).
       - Genuine Oracle wins on active known-prior units beating `min(S, O)` by `> ora_margin`,
         falling back cleanly to S vs O within margin.
       - Exact telemetry keys: `b3_stu_win`, `b3_omni_win`, `b3_ora_win`, `b3_ora_eligible_frac`,
         `b3_quiet_ora_blocked`, `b3_blind_ora_blocked`.
  3. Trainer-level Best-of-3 CRN invariants:
       - True Common Random Numbers across `(S, O, Ora)` from cloned `SimState` & shared prehistory.
       - 0% Oracle wins & 0 Oracle QP queries on quiet episodes, cold-start blind (`pre=0`),
         zero-excitation blind (`pre=40, prehistory_mode='zero'`), and unexcited partial-prior
         unknown-sign (`pair_only` / `partial_both`) episodes.
       - Causal excitation unlock (`pre=40, prehistory_mode='prbs'`) & genuine active Oracle wins
         supervising Student toward Damped-WCL-Oracle actions & states.
       - OmniPlan-win DAgger relabeling inside Best-of-3 + wired H2 untrusted direct masking.
  4. End-to-end 2-step CPU `M6Trainer` integration with `phase1_best_of_3=True`,
     `handover_curriculum=True` (5-mode partial priors + continuous mixed-scale packs),
     `edge_log_n_margin=True`, `edge_phys_log_n=True`, and `compact_ms=True` across both
     `omniplan` and `oracle` modes: finite losses, finite grads, exact `metrics.jsonl` telemetry,
     and zero NaN/Inf.
  5. `compact_ms=True` vs `compact_ms=False` trainer parity & hoisted-sync verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m2_net import AIOM2Controller
from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.dual_rollout import (
    BestOf3RolloutSelection,
    compute_best_of_3_outcomes_and_weights,
    compute_dual_outcomes_and_weights,
)
from aio.m6.handover_curriculum import GENERALIZED_PRIOR_MODES
import aio.m6.trainer as m6_tr
from aio.m6.trainer import (
    BLIND_START,
    M6TrainConfig,
    M6Trainer,
    parse_handover_prior_mix,
)
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_m6_dual_rollout import _base_cfg, _build_linear_err_batch, _build_wired_n_batch, _linear_ticket
from tests.test_m6_omni_wcl_outer_pi import _tiny_omni, _wired_ticket


# ==============================================================================
# 1. CLI Flags & Config Validation
# ==============================================================================
def test_m63_cli_flags_and_config_validation(tmp_path: Path) -> None:
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.phase1_best_of_3 is False
    assert cfg_def.phase1_best_of_3_ora_margin == pytest.approx(0.02)
    assert cfg_def.phase1_best_of_3_damping == pytest.approx(0.85)
    assert cfg_def.handover_curriculum is False
    assert cfg_def.handover_prior_mix is None
    assert cfg_def.handover_continuous_scale_prob == pytest.approx(0.35)
    assert cfg_def.handover_max_loops == 48
    assert cfg_def.edge_log_n_margin is False
    assert cfg_def.edge_log_n_margin_coef == pytest.approx(1.0)
    assert cfg_def.edge_phys_log_n is False
    assert cfg_def.compact_ms is True
    assert cfg_def.to_m6_config().phys_log_n is False

    cfg_on = build_m6_train_config_from_args(
        ap.parse_args([
            "--phase1-best-of-3",
            "--phase1-best-of-3-ora-margin", "0.05",
            "--phase1-best-of-3-damping", "0.80",
            "--handover-curriculum",
            "--handover-prior-mix", "full:0.3,sign_only:0.2,pair_only:0.1,partial_both:0.25,none:0.15",
            "--handover-continuous-scale-prob", "0.40",
            "--handover-max-loops", "32",
            "--edge-log-n-margin",
            "--edge-log-n-margin-coef", "0.75",
            "--edge-phys-log-n",
            "--no-compact-ms",
        ])
    )
    assert cfg_on.phase1_best_of_3 is True
    assert cfg_on.phase1_best_of_3_ora_margin == pytest.approx(0.05)
    assert cfg_on.phase1_best_of_3_damping == pytest.approx(0.80)
    assert cfg_on.handover_curriculum is True
    assert cfg_on.handover_prior_mix == {
        "full": 0.3, "sign_only": 0.2, "pair_only": 0.1, "partial_both": 0.25, "none": 0.15,
    }
    assert cfg_on.handover_continuous_scale_prob == pytest.approx(0.40)
    assert cfg_on.handover_max_loops == 32
    assert cfg_on.edge_log_n_margin is True
    assert cfg_on.edge_log_n_margin_coef == pytest.approx(0.75)
    assert cfg_on.edge_phys_log_n is True
    assert cfg_on.compact_ms is False
    assert cfg_on.to_m6_config().phys_log_n is True

    # JSON syntax also supported for handover_prior_mix
    assert parse_handover_prior_mix('{"full": 0.6, "none": 0.4}') == {"full": 0.6, "none": 0.4}

    for bad_kw in (
        dict(phase1_best_of_3=True, phase1_teacher="priv_teacher", phase1_teacher_ckpt="<mem>"),
        dict(phase1_best_of_3_ora_margin=-0.01),
        dict(phase1_best_of_3_ora_margin=1.0),
        dict(phase1_best_of_3_damping=0.0),
        dict(phase1_best_of_3_damping=1.5),
        dict(handover_continuous_scale_prob=-0.1),
        dict(handover_continuous_scale_prob=1.2),
        dict(handover_max_loops=1),
        dict(handover_prior_mix={"bad_mode": 1.0}),
        dict(handover_prior_mix={"full": 0.0, "none": 0.0}),
        dict(edge_log_n_margin_coef=-0.5),
    ):
        with pytest.raises(ValueError):
            _base_cfg(tmp_path / "bad_cfg", **bad_kw)


# ==============================================================================
# 2. `compute_best_of_3_outcomes_and_weights` Math, Parity & Anti-Leak Gates
# ==============================================================================
def test_best_of_3_exact_parity_with_dual_when_oracle_ineligible() -> None:
    """When `ora_eligible` is all False, Best-of-3 matches `compute_dual_outcomes_and_weights` bit-for-bit."""
    costs_stu = torch.tensor([
        [10.0, 10.0],  # u=0: O wins big -> O + S_dag (dagger_eligible=True)
        [10.0, 10.0],  # u=1: O wins big -> O only (dagger_eligible=False)
        [10.2, 10.2],  # u=2: O wins tiny -> O only
        [3.0, 3.0],    # u=3: S wins safe -> S only
        [4.0, 4.0],    # u=4: safe tie -> O at w_min
        [500.0, 500.0],  # u=5: both trip -> S at w=0
        [1.0, 1.0],    # u=6: S tripped, O safe -> O at w_max + S_dag
        [99.0, 99.0],  # u=7: S safe, O tripped -> S only
    ], dtype=torch.float32)
    costs_omni = torch.tensor([
        [2.0, 2.0],
        [2.0, 2.0],
        [10.0, 10.0],
        [9.0, 9.0],
        [4.0, 4.0],
        [500.0, 500.0],
        [50.0, 50.0],
        [1.0, 1.0],
    ], dtype=torch.float32)
    # Give Oracle tempting 0.0 cost everywhere — still MUST NEVER win when ineligible!
    costs_ora = torch.zeros_like(costs_stu)
    trip_stu = torch.tensor([False, False, False, False, False, True, True, False])
    trip_omni = torch.tensor([False, False, False, False, False, True, False, True])
    safe_ora = torch.ones(8, dtype=torch.bool)
    dag_elig = torch.tensor([True, False, True, True, True, True, True, True])
    ora_elig = torch.zeros(8, dtype=torch.bool)

    sel_dual = compute_dual_outcomes_and_weights(
        costs_stu, costs_omni, trip_stu, trip_omni,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, dagger_delta_min=0.05,
        eps_j=0.05, use_omni=True, dagger_eligible=dag_elig,
    )
    sel_b3 = compute_best_of_3_outcomes_and_weights(
        costs_stu, ~trip_stu, costs_omni, ~trip_omni, costs_ora, safe_ora,
        quiet_mask=torch.zeros(8, dtype=torch.bool),
        ora_eligible=ora_elig,
        dagger_eligible=dag_elig,
        ora_margin=0.02, quiet_weight=1.0,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, dagger_delta_min=0.05,
        eps_j=0.05, use_omni=True,
    )
    assert isinstance(sel_b3, BestOf3RolloutSelection)
    assert sel_b3.telemetry["b3_ora_win"] == 0.0
    assert sel_b3.telemetry["b3_ora_eligible_frac"] == 0.0
    assert sel_b3.telemetry["b3_quiet_ora_blocked"] == 0
    assert sel_b3.telemetry["b3_blind_ora_blocked"] == 8
    assert not bool(sel_b3.is_ora_win.any().item())
    assert not bool((sel_b3.winner == 2).any().item())

    # Bit-exact unit/branch mapping, weights, role flags & delta_rel parity with compute_dual_outcomes_and_weights
    assert torch.equal(sel_b3.keep_rows // 3, sel_dual.keep_rows // 2)
    assert torch.equal(sel_b3.keep_rows % 3, sel_dual.keep_rows % 2)
    assert torch.equal(sel_b3.unit_w, sel_dual.unit_w)
    assert torch.equal(sel_b3.delta_rel, sel_dual.delta_rel)
    assert torch.equal(sel_b3.is_stu_win, sel_dual.is_stu_win)
    assert torch.equal(sel_b3.is_stu_dagger, sel_dual.is_stu_dagger)
    assert torch.equal(sel_b3.is_all_trip, sel_dual.is_both_trip)


def test_best_of_3_safety_dominance_margin_and_hard_quiet_blind_blocking() -> None:
    """Verify safety-first dominance, margin gate, 0% Oracle on quiet units, and 0% Oracle on blind units."""
    # 8 units covering every Best-of-3 decision case:
    #   u=0: Active known-prior, Ora beats min(S=10, O=5)=5 by > 2% (cost_ora=4.0 < 4.9) -> Ora wins (winner=2)!
    #   u=1: Active known-prior, Ora within 2% margin (cost_ora=4.95 >= 5*0.98=4.9) -> O wins (winner=1)!
    #   u=2: Active known-prior, BOTH S & O tripped, Ora safe (even high cost=50.0) -> Ora wins (winner=2, w=w_max)!
    #   u=3: Active known-prior, S safe (cost=20), O tripped, Ora tripped (cost=0.0) -> S wins (winner=0)!
    #   u=4: QUIET unit with cost_ora=0.0, safe_ora=True, ora_eligible=True -> STILL BLOCKED (0% Ora win)!
    #   u=5: BLIND/unexcited unit (ora_eligible=False) with cost_ora=0.0, safe_ora=True -> BLOCKED (0% Ora win)!
    #   u=6: Active known-prior, ALL 3 tripped -> winner=-1, is_all_trip=True, w=0.0!
    #   u=7: Active known-prior, S beats O & Ora (cost_stu=1.0, cost_omni=4.0, cost_ora=2.0) -> S wins (winner=0)!
    cost_stu = torch.tensor([10.0, 10.0, 1.0, 20.0, 1.0, 5.0, 500.0, 1.0])
    safe_stu = torch.tensor([True, True, False, True, True, True, False, True])
    cost_omni = torch.tensor([5.0, 5.0, 1.0, 1.0, 2.0, 3.0, 500.0, 4.0])
    safe_omni = torch.tensor([True, True, False, False, True, True, False, True])
    cost_ora = torch.tensor([4.0, 4.95, 50.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    safe_ora = torch.tensor([True, True, True, False, True, True, False, True])
    quiet_mask = torch.tensor([False, False, False, False, True, False, False, False])
    ora_eligible = torch.tensor([True, True, True, True, True, False, True, True])
    dagger_eligible = torch.ones(8, dtype=torch.bool)

    sel = compute_best_of_3_outcomes_and_weights(
        cost_stu, safe_stu, cost_omni, safe_omni, cost_ora, safe_ora,
        quiet_mask, ora_eligible, dagger_eligible,
        ora_margin=0.02, quiet_weight=2.0,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, use_omni=True,
    )
    assert sel.winner.tolist() == [2, 1, 2, 0, 0, 1, -1, 0]

    # Required exact telemetry keys
    tel = sel.telemetry
    for key in (
        "b3_stu_win", "b3_omni_win", "b3_ora_win",
        "b3_dag_rate", "b3_dag_on_ora_win",
        "b3_ora_eligible_frac", "b3_quiet_ora_blocked", "b3_blind_ora_blocked",
    ):
        assert key in tel and math.isfinite(float(tel[key])), f"Missing/non-finite {key}"

    assert tel["b3_ora_win"] == pytest.approx(2.0 / 8.0)
    assert tel["b3_omni_win"] == pytest.approx(2.0 / 8.0)
    assert tel["b3_stu_win"] == pytest.approx(3.0 / 8.0)
    assert tel["b3_dag_rate"] == pytest.approx(3.0 / 8.0)       # u=0 (decoupled on Ora win), u=1, u=5
    assert tel["b3_dag_on_ora_win"] == pytest.approx(1.0 / 8.0)  # u=0 ONLY (u=2 has safe_omni=False!)
    assert tel["b3_ora_eligible_frac"] == pytest.approx(6.0 / 8.0)
    assert tel["b3_quiet_ora_blocked"] == 1
    assert tel["b3_blind_ora_blocked"] == 1

    # Verify exact row selections (decoupled Student-state DAgger on safe-OmniPlan beats Student):
    #   u=0: BOTH S_dag (0) with w = 0.50 * w_omni_win AND Ora (2) with w = w_ora_win!
    #   u=1: S_dag (3) + O (4)
    #   u=2: Ora (8) ONLY with w_max=3.0 (NO S_dag row 6 because safe_omni=False!)
    #   u=3: S (9) ONLY with self_anchor=0.15
    #   u=4 (quiet, S wins): S (12) ONLY with quiet_weight * self_anchor = 0.30 (Ora row 14 MUST NOT appear!)
    #   u=5 (blind, O wins): S_dag (15) + O (16) (Ora row 17 MUST NOT appear!)
    #   u=6 (all trip): S (18) with weight 0.0
    #   u=7 (S wins): S (21) with self_anchor=0.15
    assert sel.keep_rows.tolist() == [0, 2, 3, 4, 8, 9, 12, 15, 16, 18, 21]
    assert 6 not in sel.keep_rows.tolist(), "Unsafe public teacher (u=2) MUST NOT emit S_dag row!"
    assert 14 not in sel.keep_rows.tolist(), "Quiet unit MUST NEVER select Oracle row!"
    assert 17 not in sel.keep_rows.tolist(), "Blind/ineligible unit MUST NEVER select Oracle row!"
    assert sel.is_ora_win.tolist() == [False, True, False, False, True, False, False, False, False, False, False]
    assert sel.is_stu_dagger.tolist() == [True, False, True, False, False, False, False, True, False, False, False]
    assert sel.is_all_trip.tolist() == [False, False, False, False, False, False, False, False, False, True, False]

    # Weight checks: u=0 S_dag & Ora, u=2 (Ora rescued double-trip -> w_max=3.0), u=4 (quiet_weight=2.0 * 0.15 = 0.30), u=6 (0.0)
    row_to_w = {int(r): float(w) for r, w in zip(sel.keep_rows.tolist(), sel.unit_w.tolist())}
    w_omni_u0 = 0.15 + (3.0 - 0.15) * (5.0 / 10.0)
    assert row_to_w[0] == pytest.approx(0.50 * w_omni_u0, rel=1e-6)
    assert row_to_w[2] == pytest.approx(0.15 + (3.0 - 0.15) * (6.0 / 10.0), rel=1e-6)
    assert row_to_w[8] == pytest.approx(3.0, rel=1e-6)
    assert row_to_w[12] == pytest.approx(0.30, rel=1e-6)
    assert row_to_w[18] == pytest.approx(0.0, abs=1e-8)

    # 2D (B, H) cost inputs produce exact identical selection to 1D (B,) means
    sel_2d = compute_best_of_3_outcomes_and_weights(
        cost_stu[:, None].expand(8, 4), safe_stu,
        cost_omni[:, None].expand(8, 4), safe_omni,
        cost_ora[:, None].expand(8, 4), safe_ora,
        quiet_mask, ora_eligible, dagger_eligible,
        ora_margin=0.02, quiet_weight=2.0,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, use_omni=True,
    )
    assert torch.equal(sel_2d.keep_rows, sel.keep_rows)
    assert torch.equal(sel_2d.unit_w, sel.unit_w)
    assert torch.equal(sel_2d.winner, sel.winner)


def test_best_of_3_decoupled_dagger_edge_cases_and_disjoint_roles() -> None:
    """Exhaustive unit matrix for decoupled Student-state DAgger on Oracle wins & role-flag mutual exclusion:
      (a) Ora-win + safe OmniPlan beats Student (safe & tripped Student) -> keeps BOTH S_dag & Ora with exact weights;
      (c) Ora-win + unsafe OmniPlan OR delta_rel_so <= d_min OR Student beats OmniPlan OR dagger_eligible=False -> ZERO DAgger;
      (d) All-trip & quiet/blind anti-leak boundaries remain 100% intact.
    """
    cost_stu = torch.tensor([10.0, 2.0, 10.0, 10.0, 5.0, 10.0, 500.0, 10.0, 10.0])
    safe_stu = torch.tensor([True, False, True, True, True, True, False, True, True])
    cost_omni = torch.tensor([5.0, 8.0, 1.0, 9.6, 8.0, 4.0, 500.0, 5.0, 5.0])
    safe_omni = torch.tensor([True, True, False, True, True, True, False, True, True])
    cost_ora = torch.tensor([3.0, 4.0, 2.0, 4.0, 3.0, 2.0, 500.0, 0.0, 0.0])
    safe_ora = torch.tensor([True, True, True, True, True, True, False, True, True])
    quiet_mask = torch.tensor([False, False, False, False, False, False, False, True, False])
    blind_mask = torch.tensor([False, False, False, False, False, False, False, False, True])
    ora_eligible = torch.ones(9, dtype=torch.bool)
    dagger_eligible = torch.tensor([True, True, True, True, True, False, True, True, True])

    sel = compute_best_of_3_outcomes_and_weights(
        cost_stu, safe_stu, cost_omni, safe_omni, cost_ora, safe_ora,
        quiet_mask=quiet_mask, ora_eligible=ora_eligible, dagger_eligible=dagger_eligible,
        blind_mask=blind_mask, ora_margin=0.02, quiet_weight=1.0,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, dagger_delta_min=0.05,
        use_omni=True,
    )
    # Winners: u=0..5 Ora(2), u=6 all_trip(-1), u=7 quiet->O(1), u=8 blind->O(1)
    assert sel.winner.tolist() == [2, 2, 2, 2, 2, 2, -1, 1, 1]
    # Kept rows:
    #   u=0: S_dag(0) + Ora(2)
    #   u=1 (S tripped, O safe, Ora safe): S_dag(3) + Ora(5)
    #   u=2 (O tripped): Ora(8) ONLY
    #   u=3 (delta_rel_so=0.04 <= 0.05): Ora(11) ONLY
    #   u=4 (S beats O): Ora(14) ONLY
    #   u=5 (dagger_eligible=False): Ora(17) ONLY
    #   u=6 (all trip): S(18) ONLY
    #   u=7 (quiet -> Ora blocked): S_dag(21) + O(22)
    #   u=8 (blind -> Ora blocked): S_dag(24) + O(25)
    assert sel.keep_rows.tolist() == [0, 2, 3, 5, 8, 11, 14, 17, 18, 21, 22, 24, 25]
    assert sel.telemetry["b3_ora_win"] == pytest.approx(6.0 / 9.0)
    assert sel.telemetry["b3_dag_rate"] == pytest.approx(4.0 / 9.0)
    assert sel.telemetry["b3_dag_on_ora_win"] == pytest.approx(2.0 / 9.0)
    assert sel.telemetry["b3_quiet_ora_blocked"] == 1
    assert sel.telemetry["b3_blind_ora_blocked"] == 1

    # Zero collision: EVERY kept row carries EXACTLY ONE role flag!
    role_sum = (
        sel.is_stu_win.int()
        + sel.is_omni_win.int()
        + sel.is_ora_win.int()
        + sel.is_stu_dagger.int()
        + sel.is_all_trip.int()
    )
    assert torch.equal(role_sum, torch.ones_like(role_sum))

    row_to_w = {int(r): float(w) for r, w in zip(sel.keep_rows.tolist(), sel.unit_w.tolist())}
    assert row_to_w[0] == pytest.approx(0.50 * (0.15 + 2.85 * 0.5), rel=1e-6)
    assert row_to_w[2] == pytest.approx(0.15 + 2.85 * 0.7, rel=1e-6)
    assert row_to_w[3] == pytest.approx(0.50 * 3.0, rel=1e-6)  # S tripped, O safe -> delta_rel_so=1.0 -> w_max
    assert row_to_w[5] == pytest.approx(3.0, rel=1e-6)         # S tripped, Ora safe -> delta_rel_ora=1.0 -> w_max
    assert row_to_w[18] == pytest.approx(0.0, abs=1e-8)

    # Disabling public teacher (`use_omni=False`) or `dagger_mult=0.0` suppresses ALL DAgger rows
    for kw in (dict(use_omni=False), dict(use_omni=True, dagger_mult=0.0)):
        sel_off = compute_best_of_3_outcomes_and_weights(
            cost_stu, safe_stu, cost_omni, safe_omni, cost_ora, safe_ora,
            quiet_mask=quiet_mask, ora_eligible=ora_eligible, dagger_eligible=dagger_eligible,
            blind_mask=blind_mask, ora_margin=0.02, **kw,
        )
        assert not bool(sel_off.is_stu_dagger.any().item())
        assert sel_off.telemetry["b3_dag_rate"] == 0.0
        assert sel_off.telemetry["b3_dag_on_ora_win"] == 0.0


# ==============================================================================
# 3. Trainer-Level Anti-Leak Guarantees (Quiet, Blind Unexcited, Partial Unexcited)
# ==============================================================================
@pytest.mark.parametrize(
    "case",
    ["quiet_full", "blind_cold_pre0", "blind_zero_pre40", "partial_pair_only_pre0"],
)
def test_trainer_best_of_3_blocks_oracle_on_quiet_and_unexcited_blind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Hard Art. 3 & quiet anti-leak guarantee inside `M6Trainer.phase1_collect`:
    - 0% Oracle wins, `b3_ora_eligible_frac == 0.0`, and ZERO `AdaptiveCausalOracleM2.query` calls!
    """
    omni = _tiny_omni(9301)
    query_calls = 0
    orig_ora_cls = m6_tr.AdaptiveCausalOracleM2

    class _SpyOra(orig_ora_cls):
        def query(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal query_calls
            query_calls += 1
            return super().query(*args, **kwargs)

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyOra)

    if case == "quiet_full":
        tkt_fn = lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=4, prior_mode="full", quiet=True)  # noqa: E731
        extra_kw: dict[str, Any] = dict(handover_curriculum=False)
    elif case == "blind_cold_pre0":
        tkt_fn = lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=0, prior_mode="none", quiet=False)  # noqa: E731
        extra_kw = dict(handover_curriculum=False)
    elif case == "blind_zero_pre40":
        def _zero_pre_blind(i: int, c: Any) -> SearchTicket:
            base = _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=40, prior_mode="none", quiet=False)
            return SearchTicket(**{**base.__dict__, "prehistory_mode": "zero"})

        tkt_fn = _zero_pre_blind
        extra_kw = dict(handover_curriculum=False)
    else:
        tkt_fn = lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=0, prior_mode="full", quiet=False)  # noqa: E731
        extra_kw = dict(
            handover_curriculum=True,
            handover_prior_mix={"pair_only": 1.0},
            handover_continuous_scale_prob=0.0,
        )

    cfg = _base_cfg(
        tmp_path / f"antileak_{case}",
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 6 // 3 = 2
        episode_steps=6,
        aux_coef=0.0,
        **extra_kw,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=tkt_fn,
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=omni,
    )
    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert cs["b3_ora_win"] == 0.0, f"[{case}] Oracle MUST NOT win!"
    assert cs["b3_ora_eligible_frac"] == 0.0, f"[{case}] Oracle MUST be 0% eligible!"
    assert query_calls == 0, f"[{case}] Oracle QP MUST NOT be queried when ineligible, got {query_calls} calls!"
    if case == "quiet_full":
        assert cs["b3_quiet_ora_blocked"] == 2
        assert cs["b3_blind_ora_blocked"] == 0
    else:
        assert cs["b3_quiet_ora_blocked"] == 0
        assert cs["b3_blind_ora_blocked"] == 2
    assert torch.isfinite(traj["oracle_a_can"]).all()


def test_trainer_best_of_3_genuine_oracle_win_and_excited_blind_unlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On active known-prior units where Student & OmniPlan stand still (`0.0`), Damped-WCL-Oracle
    genuinely wins (`b3_ora_win > 0`) and supervises Student toward Oracle's trajectory & actions;
    and on causally excited blind units (`pre=40, prbs`), `ora_eligible` unlocks cleanly!
    """
    omni = _tiny_omni(9302)
    # Make OmniPlan & Student both hold near-zero so Damped-WCL-Oracle dominates active error units!
    monkeypatch.setattr(AIOM2Controller, "act", lambda self_ctl, obs: torch.zeros_like(obs["mv_mask"], dtype=torch.float32))

    cfg = _base_cfg(
        tmp_path / "b3_ora_wins",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_best_of_3_ora_margin=0.02,
        phase1_best_of_3_damping=0.85,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=16,
        aux_coef=0.15,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=4, prior_mode="full", quiet=False),
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=omni,
    )
    with torch.no_grad():
        tr.policy.mu_head[3].weight.zero_()
        if tr.policy.mu_head[3].bias is not None:
            tr.policy.mu_head[3].bias.zero_()

    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert cs["b3_ora_eligible_frac"] == pytest.approx(1.0)
    assert cs["b3_quiet_ora_blocked"] == 0 and cs["b3_blind_ora_blocked"] == 0
    assert cs["b3_ora_win"] > 0.0, f"Expected Damped-WCL-Oracle to beat zero-action S & O, got cs={cs}"
    assert float(traj["oracle_a_can"].abs().max().item()) > 0.05, "Winning Oracle rows must carry non-zero control targets!"
    assert bool(traj["action_mask"].any().item())

    tr.recent_ring.append(traj)
    us = tr.phase1_update(1e-4)
    assert math.isfinite(us["loss_total"]) and math.isfinite(us["loss_pi"]) and math.isfinite(us["grad_norm"])
    assert us["sel_bce"] is not None and math.isfinite(us["sel_bce"])

    # Also verify excited blind (`pre=40, prbs`) unlocks `ora_eligible_frac == 1.0` cleanly!
    tr_exc = M6Trainer(
        _base_cfg(
            tmp_path / "b3_exc_blind",
            phase1_teacher="omniplan",
            phase1_teacher_ckpt="<mem>",
            phase1_best_of_3=True,
            phase1_batch_size=6,
            episode_steps=8,
            max_prehistory=40,
            aux_coef=0.0,
        ),
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=BLIND_START, prior_mode="none", quiet=False),
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=omni,
    )
    _, cs_exc = tr_exc.phase1_collect(1, p_student=0.0)
    assert cs_exc["b3_ora_eligible_frac"] == pytest.approx(1.0)
    assert cs_exc["b3_blind_ora_blocked"] == 0


def test_trainer_best_of_3_wired_outer_pi_h2_masking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On wired `outer_pi_sp` units:
    - Zero-excitation uncertified `outer_pi_sp` (`prehistory_mode='zero'`) is safely blocked by the anti-leak gate.
    - Causally excited `outer_pi_sp` (`pre=40, prehistory_mode='prbs'`) unlocks `b3_ora_eligible_frac == 1.0`,
      runs Best-of-3 Damped-WCL-Oracle cleanly, and preserves H2 masking!
    """
    omni = _tiny_omni(9303)
    base_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=8,
        max_prehistory=40,
        aux_coef=0.15,
    )
    # 1. Zero-excitation uncertified outer_pi_sp -> strictly blocked by Art. 3 anti-leak gate!
    tr_zero = M6Trainer(
        _base_cfg(tmp_path / "b3_wired_zero", **base_kw),
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=c.batch_size),
        batch_builder=_build_wired_n_batch,
        phase1_teacher_policy=omni,
    )
    _, cs_zero = tr_zero.phase1_collect(1, p_student=0.0)
    assert cs_zero["b3_ora_eligible_frac"] == 0.0
    assert cs_zero["b3_ora_win"] == 0.0
    assert cs_zero["b3_blind_ora_blocked"] == 2

    # 2. Causally excited wired outer_pi_sp (pre=40, prehistory_mode='prbs') -> unlocks Oracle cleanly!
    def _excited_wired_tkt(_i: int, c: Any) -> SearchTicket:
        base = _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=c.batch_size)
        return SearchTicket(**{**base.__dict__, "prehistory_mode": "prbs"})

    tr = M6Trainer(
        _base_cfg(tmp_path / "b3_wired_exc", **base_kw),
        ticket_sampler=_excited_wired_tkt,
        batch_builder=_build_wired_n_batch,
        phase1_teacher_policy=omni,
    )
    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert cs["b3_ora_eligible_frac"] == pytest.approx(1.0)
    assert cs["b3_blind_ora_blocked"] == 0
    assert torch.isfinite(traj["oracle_a_can"]).all()
    tr.recent_ring.append(traj)
    us = tr.phase1_update(1e-4)
    assert math.isfinite(us["loss_total"]) and math.isfinite(us["grad_norm"])


# ==============================================================================
# 4. End-to-End 2-Step CPU `M6Trainer` Integration (All M.6.3 Flags Enabled!)
# ==============================================================================
@pytest.mark.parametrize("teacher", ["omniplan", "oracle"])
def test_end_to_end_two_step_m63_all_flags_on(tmp_path: Path, teacher: str) -> None:
    """2-step CPU `M6Trainer.train()` with `phase1_best_of_3=True`, `handover_curriculum=True`,
    `edge_log_n_margin=True`, `edge_phys_log_n=True`, `compact_ms=True` -> finite loss, finite grads,
    exact `b3_*` telemetry keys, and zero NaNs!
    """
    omni = _tiny_omni(9401) if teacher == "omniplan" else None
    t_kw: dict[str, Any] = (
        dict(phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>")
        if teacher == "omniplan"
        else dict(phase1_teacher="oracle")
    )
    out_dir = tmp_path / f"e2e_m63_{teacher}"
    cfg = _base_cfg(
        out_dir,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        gauge_invariance_aug=True,
        gauge_aug_prob=0.5,
        phase1_best_of_3=True,
        phase1_best_of_3_ora_margin=0.02,
        phase1_best_of_3_damping=0.85,
        handover_curriculum=True,
        handover_prior_mix={"full": 0.4, "sign_only": 0.2, "pair_only": 0.15, "partial_both": 0.15, "none": 0.1},
        handover_continuous_scale_prob=0.5,
        handover_max_loops=8,
        edge_log_n_margin=True,
        edge_log_n_margin_coef=1.0,
        edge_phys_log_n=True,
        compact_ms=True,
        phase1_iters=2,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=8,
        max_prehistory=6,
        updates_per_iter=2,
        update_micro_batch=2,
        aux_coef=0.20,
        sel_bce_coef=0.25,
        oracle_horizon=16,
        **t_kw,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2, prior_mode="full"),
        batch_builder=build_batch_for_search_ticket,
        phase1_teacher_policy=omni,
    )
    assert tr.policy.cfg.phys_log_n is True

    summary = tr.train()
    assert summary["completed_step"] == 2

    # All policy & aux parameters strictly finite after 2 full steps
    for name, p in list(tr.policy.named_parameters()) + list(tr.aux_heads.named_parameters()):  # type: ignore[union-attr]
        assert torch.isfinite(p).all(), f"Non-finite parameter {name} after 2 M.6.3 steps"

    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    req_b3_keys = (
        "b3_stu_win", "b3_omni_win", "b3_ora_win",
        "b3_dag_rate", "b3_dag_on_ora_win",
        "b3_ora_eligible_frac", "b3_quiet_ora_blocked", "b3_blind_ora_blocked",
        "t_relabel_s",
    )
    for r in rows:
        for k in req_b3_keys:
            assert k in r and r[k] is not None and math.isfinite(float(r[k])), f"Missing/non-finite {k} in metrics.jsonl"
        assert float(r["t_relabel_s"]) >= 0.0
        assert "t_relabel_s" not in r["step_timers"], "t_relabel_s must stay top-level (not double-counted in step_timers)!"
        if teacher == "oracle":
            assert r["b3_dag_rate"] == 0.0
            assert r["b3_dag_on_ora_win"] == 0.0
            assert r["t_relabel_s"] == 0.0
        assert math.isfinite(float(r["loss_total"]))
        assert math.isfinite(float(r["loss_pi"]))
        assert math.isfinite(float(r["loss_aux"]))
        assert math.isfinite(float(r["grad_norm"]))
        assert r["sel_bce"] is not None and math.isfinite(float(r["sel_bce"]))


def test_trainer_decoupled_dagger_pretrip_mask_plan_mask_and_3path_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify decoupled Student-state DAgger on Oracle wins across ALL 3 B3 collector paths:
      1. `b3_fastpath=True, cuda_graph_rollout=False` (`aio/m6/b3_fastpath.py::run_fast_best_of_3_rollout`)
      2. `b3_fastpath=True, cuda_graph_rollout=True`  (`aio/m6/trainer.py::_phase1_collect_best_of_3_fastpath`)
      3. `b3_fastpath=False`                          (`aio/m6/trainer.py::_phase1_collect_best_of_3`)
    Forces Oracle win on BOTH units while OmniPlan beats Student (unit 0: Student safe with higher cost;
    unit 1: Student trips mid-episode at t_i=3 while OmniPlan & Oracle stay safe). Asserts:
      - `b3_ora_win == 1.0`, `b3_dag_rate == 1.0`, `b3_dag_on_ora_win == 1.0`, `b3_b_out == 4`, `t_relabel_s > 0.0`;
      - Unit 1 Student DAgger row relabels ONLY pre-trip `alive` ticks (`t < 4`) and masks post-trip (`t >= 4`);
      - `plan_mask` remains strictly Oracle-branch-only (all False on Student DAgger rows);
      - All 3 collector paths match bit-identically / `< 1e-5` on `unit_w`, `oracle_a_can`, `action_mask`, `plan_mask`!
    """
    import copy
    import aio.m6.b3_fastpath as b3_mod

    omni = _tiny_omni(9355)
    pre_steps, t_ctrl, trip_tick = 2, 8, 3
    # Deterministic non-zero OmniPlan relabeling output so we verify relabeling != zero-action Student
    orig_fwd_step = omni.forward_step
    orig_fwd_seq = omni.forward_seq

    def _const_omni_step(cv_f, mv_f, pair, cm, mm, state=None, **kw):
        _, a, b, c, d, st = orig_fwd_step(cv_f, mv_f, pair, cm, mm, state, **kw)
        return torch.full_like(mm, 0.25), a, b, c, d, st

    def _const_omni_seq(cv_f, mv_f, pair, cm, mm, **kw):
        _, *rest = orig_fwd_seq(cv_f, mv_f, pair, cm, mm, **kw)
        return (torch.full_like(mm, 0.25), *rest)

    monkeypatch.setattr(omni, "forward_step", _const_omni_step)
    monkeypatch.setattr(omni, "forward_seq", _const_omni_seq)

    # Wrap hflash_step to inject deterministic Student-branch costs/trip while keeping Oracle best & OmniPlan safe > Student:
    #   - Legacy layout (3*B=6): Student=[0, 3], OmniPlan=[1, 4], Oracle=[2, 5]
    #   - Compacted layout (2*B+K=6): Student=[0, 1], OmniPlan=[2, 3], Oracle=[4, 5]
    orig_step_tr = m6_tr.hflash_step
    orig_step_b3 = b3_mod.hflash_step

    def _make_step_spy(is_compacted: bool):
        stu_rows = (0, 1) if is_compacted else (0, 3)
        omni_rows = (2, 3) if is_compacted else (1, 4)
        ora_rows = (4, 5) if is_compacted else (2, 5)
        base_fn = orig_step_b3 if is_compacted else orig_step_tr

        def _spy_step(batch, state, action, k_sim, **kw):
            st_next, out = base_fn(batch, state, action, k_sim, **kw)
            if int(batch.n) == 6 and int(k_sim) >= pre_steps:
                t_i = int(k_sim) - pre_steps
                loss_new = out.loss.clone()
                trip_new = out.trip.clone()
                fail_new = out.fail.clone()
                # Safe deterministic costs: Student(10.0) > OmniPlan(4.0) > Oracle(1.0)
                for r in stu_rows:
                    loss_new[r] = 10.0
                for r in omni_rows:
                    loss_new[r] = 4.0
                    trip_new[r] = False
                    fail_new[r] = False
                for r in ora_rows:
                    loss_new[r] = 1.0
                    trip_new[r] = False
                    fail_new[r] = False
                # Force Student unit 1 to trip at tick `t_i == trip_tick`
                if t_i == trip_tick:
                    trip_new[stu_rows[1]] = True
                    st_next.tripped[stu_rows[1]] = True
                out = out.__class__(
                    **{**out.__dict__, "loss": loss_new, "trip": trip_new, "fail": fail_new}
                )
            return st_next, out

        return _spy_step

    base_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=t_ctrl,
        max_prehistory=pre_steps,
        aux_coef=0.15,
        oracle_horizon=24,
    )
    tkt_fn = lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=pre_steps, prior_mode="full", quiet=False)  # noqa: E731

    results: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    ref_pol_sd = None
    ref_ema_sd = None
    ref_aux_sd = None
    for tag, fast_kw, is_comp in (
        ("legacy", dict(b3_fastpath=False, cuda_graph_rollout=False, shape_bucketing=False), False),
        ("fast_b3", dict(b3_fastpath=True, cuda_graph_rollout=False, shape_bucketing=False), True),
        ("fast_roof", dict(b3_fastpath=True, cuda_graph_rollout=True, shape_bucketing=False), True),
    ):
        tr = M6Trainer(
            _base_cfg(tmp_path / f"decoupled_{tag}", **base_kw, **fast_kw),
            ticket_sampler=tkt_fn,
            batch_builder=_build_linear_err_batch,
            phase1_teacher_policy=omni,
        )
        if ref_pol_sd is None:
            with torch.no_grad():
                tr.policy.mu_head[3].weight.zero_()
                if tr.policy.mu_head[3].bias is not None:
                    tr.policy.mu_head[3].bias.zero_()
            ref_pol_sd = copy.deepcopy(tr.policy.state_dict())
            ref_ema_sd = copy.deepcopy(tr.ema_policy.state_dict())
            ref_aux_sd = copy.deepcopy(tr.aux_heads.state_dict()) if tr.aux_heads is not None else None
        else:
            tr.policy.load_state_dict(ref_pol_sd, strict=True)
            tr.ema_policy.load_state_dict(ref_ema_sd, strict=True)
            if tr.aux_heads is not None and ref_aux_sd is not None:
                tr.aux_heads.load_state_dict(ref_aux_sd, strict=True)

        spy = _make_step_spy(is_comp)
        monkeypatch.setattr(m6_tr, "hflash_step", spy)
        monkeypatch.setattr(b3_mod, "hflash_step", spy)
        results[tag] = tr.phase1_collect(1, p_student=0.0)

    for tag, (traj, cs) in results.items():
        assert cs["b3_ora_win"] == pytest.approx(1.0), f"[{tag}] expected 100% Oracle win"
        assert cs["b3_dag_rate"] == pytest.approx(1.0), f"[{tag}] expected 100% decoupled DAgger rate"
        assert cs["b3_dag_on_ora_win"] == pytest.approx(1.0), f"[{tag}] expected 100% DAgger on Ora win"
        assert cs["b3_b_out"] == 4, f"[{tag}] expected 2 S_dag + 2 Ora rows"
        assert isinstance(cs["t_relabel_s"], float) and cs["t_relabel_s"] > 0.0, f"[{tag}] expected positive t_relabel_s"

        # Row order in keep_rows: [0=S_dag(u0), 2=Ora(u0), 3=S_dag(u1), 5=Ora(u1)]
        # Exact decoupled weights:
        #   u0: delta_rel_so=(10-4)/10=0.6 -> w_s=0.5*(0.15+2.85*0.6); delta_rel_ora=(10-1)/10=0.9 -> w_c=0.15+2.85*0.9
        #   u1: Student tripped, O safe, Ora safe -> delta_rel_so=1.0 -> w_s=0.5*3.0=1.5; w_c=3.0
        exp_w = torch.tensor([0.5 * (0.15 + 2.85 * 0.6), 0.15 + 2.85 * 0.9, 1.5, 3.0], dtype=torch.float32)
        assert torch.allclose(traj["unit_w"], exp_w, atol=1e-5), f"[{tag}] unit_w={traj['unit_w']} vs {exp_w}"

        # Unit 1 S_dag (row 2): pre-trip ticks [0..3] alive & relabeled; post-trip ticks [4..7] dead & masked!
        assert bool(traj["alive_ctrl"][2, : trip_tick + 1].all().item()), f"[{tag}] pre-trip ticks must be alive"
        assert not bool(traj["alive_ctrl"][2, trip_tick + 1 :].any().item()), f"[{tag}] post-trip ticks must be dead"
        assert bool(traj["action_mask"][2, : trip_tick + 1].any().item()), f"[{tag}] pre-trip ticks must be relabeled"
        assert not bool(traj["action_mask"][2, trip_tick + 1 :].any().item()), f"[{tag}] post-trip action_mask MUST be False!"

        # Relabeled Student DAgger actions must be non-zero (from OmniPlan, not zero-action Student!)
        assert float(traj["oracle_a_can"][0].abs().max().item()) > 1e-2, f"[{tag}] u0 S_dag must be relabeled by OmniPlan"
        assert float(traj["oracle_a_can"][2, : trip_tick + 1].abs().max().item()) > 1e-2, f"[{tag}] u1 S_dag pre-trip must be relabeled"

        # plan_mask MUST remain strictly Oracle-branch-only (rows 1 & 3 ONLY, all False on S_dag rows 0 & 2!)
        assert "plan_mask" in traj
        assert not bool(traj["plan_mask"][0].any().item()), f"[{tag}] plan_mask leaked onto S_dag u0!"
        assert not bool(traj["plan_mask"][2].any().item()), f"[{tag}] plan_mask leaked onto S_dag u1!"
        assert bool(traj["plan_mask"][1].any().item()) and bool(traj["plan_mask"][3].any().item())

    # Exact parity across all 3 B3 collector paths (legacy vs fast_b3 vs fast_roof)!
    traj_leg, _ = results["legacy"]
    for tag in ("fast_b3", "fast_roof"):
        traj_f, _ = results[tag]
        assert torch.equal(traj_f["action_mask"], traj_leg["action_mask"]), f"[{tag}] action_mask diverged"
        assert torch.equal(traj_f["alive_ctrl"], traj_leg["alive_ctrl"]), f"[{tag}] alive_ctrl diverged"
        assert torch.equal(traj_f["plan_mask"], traj_leg["plan_mask"]), f"[{tag}] plan_mask diverged"
        assert torch.equal(traj_f["dir_known"], traj_leg["dir_known"]), f"[{tag}] dir_known diverged"
        assert float((traj_f["unit_w"] - traj_leg["unit_w"]).abs().max().item()) < 1e-6
        assert float((traj_f["oracle_a_can"] - traj_leg["oracle_a_can"]).abs().max().item()) < 1e-5


def test_handover_curriculum_covers_continuous_scale_and_all_five_modes(tmp_path: Path) -> None:
    """Verify `handover_curriculum=True` samples continuous mixed-scale packs AND all 5 prior modes cleanly."""
    omni = _tiny_omni(9501)
    cfg = _base_cfg(
        tmp_path / "hc_modes",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        handover_curriculum=True,
        handover_continuous_scale_prob=1.0,
        handover_max_loops=10,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        phase1_batch_size=6,
        episode_steps=4,
        max_prehistory=2,
        updates_per_iter=1,
        update_micro_batch=2,
        aux_coef=0.15,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2),
        batch_builder=build_batch_for_search_ticket,
        phase1_teacher_policy=omni,
    )
    seen_domains: set[str] = set()
    seen_modes: set[str] = set()
    seen_ncvs: set[int] = set()
    for step_i in range(1, 16):
        traj, cs = tr.phase1_collect(step_i, p_student=0.0)
        seen_domains.add(str(cs["domain"]))
        seen_modes.add(str(cs["prior_mode"]))
        seen_ncvs.add(int(traj["cv_feat"].shape[2]))
        assert cs["prior_mode"] in GENERALIZED_PRIOR_MODES
        assert torch.isfinite(traj["cv_feat"]).all() and torch.isfinite(traj["mv_feat"]).all()
        if step_i <= 2:
            tr.recent_ring.append(traj)
            us = tr.phase1_update(1e-4)
            assert math.isfinite(us["loss_total"]) and math.isfinite(us["grad_norm"])
    assert "hflash_handover_cont" in seen_domains
    assert len(seen_ncvs) >= 3, f"Expected continuous varying scales, only saw {seen_ncvs}"
    assert len(seen_modes) >= 3, f"Expected diverse generalized prior modes, only saw {seen_modes}"


# ==============================================================================
# 5. Compact `Ms = M` Fast-Path Trainer Parity & Hoisted Dispatch Verification
# ==============================================================================
def test_trainer_compact_ms_parity_and_hoisted_flag(tmp_path: Path) -> None:
    """`compact_ms=True` matches `compact_ms=False` to `< 1e-5` on known-sign batches and disables on blind."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        omni = _tiny_omni(9601)
        common_kw: dict[str, Any] = dict(
            obs_version="clean_v2",
            action_space="box_v2",
            edge_gate_mode="softmax_sink",
            selective_graph=True,
            phase1_teacher="omniplan",
            phase1_teacher_ckpt="<mem>",
            phase1_best_of_3=True,
            edge_log_n_margin=True,
            edge_phys_log_n=True,
            phase1_batch_size=6,
            episode_steps=6,
            updates_per_iter=1,
            update_micro_batch=2,
            aux_coef=0.20,
        )
        tr_cmp = M6Trainer(
            _base_cfg(tmp_path / "cmp_on", compact_ms=True, **common_kw),
            ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2, prior_mode="full"),
            batch_builder=_build_linear_err_batch,
            phase1_teacher_policy=omni,
        )
        tr_ref = M6Trainer(
            _base_cfg(tmp_path / "cmp_off", compact_ms=False, **common_kw),
            ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2, prior_mode="full"),
            batch_builder=_build_linear_err_batch,
            phase1_teacher_policy=omni,
        )
        tr_ref.policy.load_state_dict(tr_cmp.policy.state_dict(), strict=True)
        tr_ref.ema_policy.load_state_dict(tr_cmp.ema_policy.state_dict(), strict=True)
        assert tr_cmp.aux_heads is not None and tr_ref.aux_heads is not None
        tr_ref.aux_heads.load_state_dict(tr_cmp.aux_heads.state_dict(), strict=True)

        traj_c, _ = tr_cmp.phase1_collect(1, p_student=0.0)
        traj_r, _ = tr_ref.phase1_collect(1, p_student=0.0)
        assert traj_c["compact_ms"] is True
        assert traj_r["compact_ms"] is False

        tr_cmp.recent_ring.append(traj_c)
        tr_ref.recent_ring.append(traj_r)
        us_c = tr_cmp.phase1_update(1e-4)
        us_r = tr_ref.phase1_update(1e-4)
        assert abs(us_c["loss_total"] - us_r["loss_total"]) < 1e-4
        assert abs(us_c["loss_pi"] - us_r["loss_pi"]) < 1e-5
        assert abs(us_c["sel_bce"] - us_r["sel_bce"]) < 1e-5
        assert abs(us_c["grad_norm"] - us_r["grad_norm"]) < 1e-4

        # On blind (`prior_mode='none'`), hoisted `compact_ms` MUST automatically be False!
        tr_blind = M6Trainer(
            _base_cfg(tmp_path / "cmp_blind", compact_ms=True, **common_kw),
            ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2, prior_mode="none"),
            batch_builder=_build_linear_err_batch,
            phase1_teacher_policy=omni,
        )
        traj_b, _ = tr_blind.phase1_collect(1, p_student=0.0)
        assert traj_b["compact_ms"] is False
    finally:
        torch.set_num_threads(prev_threads)
