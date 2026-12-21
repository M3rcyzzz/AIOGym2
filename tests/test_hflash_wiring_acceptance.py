"""Tests for Issue #558 empirical multi-menu & multi-correction wiring acceptance protocol.

Covers:
  - `build_header6_action_menus(seed=9004)`: exact sizes `(53, 341, 775)`, nested prefix property,
    neutral hold row 0, determinism, and `[-1, 1]` bounds.
  - Pure `hflash` + `torch` isolation: zero `aio` imports in `hflash/wiring_acceptance.py`.
  - First-tick parity invariant (`(q == q[:, :1]).all()`) and measurement health (`cv_known > 0`,
    `cv_age == 0`) on `header(6, "ring")` across all 6 `(wiring, Ti)` combinations.
  - Fast multi-menu (53 / 341 / 775) ranking inversion (`tuning` -> `wiring`) on `seeds=(6291, 6292)`
    and multi-correction (`correction_steps=1` vs `correction_steps=2`) monotonicity, travel,
    violation, and ranking-flip detection on `header(6, "ring")`.
  - `evaluate_acceptance_stability()` gate on:
      (a) exact `#558` table inversion -> `ranking_stable=False`, `status="diagnostic_only"`,
          `allow_training_mix_change=False`,
      (b) correction-depth inversion -> `ranking_stable=False`, `status="diagnostic_only"`,
          `allow_training_mix_change=False`,
      (c) synthetic stable multi-menu/multi-correction case -> `ranking_stable=True`,
          `status="stable"`, `allow_training_mix_change=True`,
      (d) metric blowups (violation spike, travel spike, NaN, single-cell) -> `status="diagnostic_only"`,
          `allow_training_mix_change=False`.
  - Plant-agnostic `evaluate_regime_acceptance()` on mechanistic `qtank` (non-square inner/track/limit PVs),
    direct symbolic `Plant` (`header(2, "line")`) with non-nested menus & non-zero row 0, and linear
    `hflash.plants.prior.build` `ProcessBatch`.
"""
from __future__ import annotations

import ast
from collections import Counter
import json
import math
from pathlib import Path

import pytest
import torch

import hflash.wiring_acceptance as wa
from hflash.plants import prior as PR
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech


def test_hflash_wiring_acceptance_zero_aio_imports() -> None:
    """`hflash/wiring_acceptance.py` MUST be pure `hflash` + `torch` with zero `aio` imports."""
    src_path = Path(wa.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    aio_imports = [m for m in imported if m == "aio" or m.startswith("aio.")]
    assert aio_imports == [], f"hflash/wiring_acceptance.py must never import aio, found: {aio_imports}"


def test_build_header6_action_menus_exact_sizes_nesting_and_determinism() -> None:
    """Verify exact `(53, 341, 775)` sizes, exact prefix nesting, neutral hold row 0, and determinism."""
    menus_a = wa.build_header6_action_menus(seed=9004)
    menus_b = wa.build_header6_action_menus(seed=9004)

    assert tuple(menus_a.keys()) == ("sparse_single", "coordinated_group", "refined_magnitude")
    s53 = menus_a["sparse_single"]
    s341 = menus_a["coordinated_group"]
    s775 = menus_a["refined_magnitude"]

    assert tuple(s53.shape) == (53, 13)
    assert tuple(s341.shape) == (341, 13)
    assert tuple(s775.shape) == (775, 13)

    # Prefix nesting invariant
    assert torch.equal(s341[:53], s53)
    assert torch.equal(s775[:341], s341)

    # Row 0 is neutral zero hold, bounds lie in [-1, 1], rows are unique, and construction is deterministic
    for name, g in menus_a.items():
        assert torch.equal(g, menus_b[name]), f"Non-deterministic menu {name}"
        assert torch.all(g[0] == 0.0), f"Row 0 of {name} must be neutral hold zeros"
        assert float(g.min().item()) >= -1.0 and float(g.max().item()) <= 1.0
        assert len({tuple(row) for row in g.tolist()}) == int(g.shape[0]), f"Duplicate rows in {name}"


def test_header6_multi_menu_ranking_inversion_and_first_tick_parity() -> None:
    """Fast 2-seed (`6291..6292`) multi-menu check on `header(6, 'ring')`: parity + 53->341/775 flip."""
    rep = wa.run_header6_wiring_sensitivity(
        seeds=(6291, 6292),
        n_episodes=4,
        menus=("sparse_single", "coordinated_group", "refined_magnitude"),
        correction_horizons=(1,),
        strict_invariants=True,
    )
    # Strictly JSON-serializable (RFC-8259, no NaN/Inf)
    encoded = json.dumps(rep, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema"] == "hflash-wiring-acceptance/1.0"
    assert decoded["wired_execution"] is True
    assert decoded["n_episodes_total"] == 8
    assert decoded["seeds"] == [6291, 6292]

    by_menu = {c["menu_name"]: c for c in rep["cells"]}
    assert tuple(by_menu.keys()) == ("sparse_single", "coordinated_group", "refined_magnitude")
    assert by_menu["sparse_single"]["n_actions"] == 53
    assert by_menu["coordinated_group"]["n_actions"] == 341
    assert by_menu["refined_magnitude"]["n_actions"] == 775

    # First-tick parity, obs health, finite & bounded metrics on every cell
    for name, c in by_menu.items():
        assert c["first_tick_parity_ok"] is True, f"First-tick parity failed on {name}"
        assert c["cv_known_all_ok"] is True, f"cv_known/cv_age invariant failed on {name}"
        for k in (
            "hold_loss",
            "both_known_loss",
            "wiring_only_loss",
            "tuning_only_loss",
            "ignore_tuning_extra_pct",
            "ignore_wiring_extra_pct",
            "mean_max_viol",
            "selected_max_viol",
            "infeasible_rate",
            "mean_travel",
        ):
            assert c[k] is not None and math.isfinite(float(c[k])), f"Non-finite {k} on {name}: {c[k]}"
        assert c["hold_loss"] > 0.0
        assert c["both_known_loss"] <= c["wiring_only_loss"] + 1e-12
        assert c["both_known_loss"] <= c["tuning_only_loss"] + 1e-12
        assert c["ignore_tuning_extra_pct"] >= 0.0
        assert c["ignore_wiring_extra_pct"] >= 0.0
        assert 0.0 <= c["infeasible_rate"] <= 1.0
        assert c["mean_max_viol"] >= 0.0
        assert c["selected_max_viol"] <= 1e-3
        assert c["mean_travel"] > 0.0

    # Monotone tracking improvement with expanded action menus
    assert by_menu["refined_magnitude"]["both_known_loss"] <= by_menu["coordinated_group"]["both_known_loss"] + 1e-12
    assert by_menu["coordinated_group"]["both_known_loss"] < by_menu["sparse_single"]["both_known_loss"]

    # Reproduces Issue #558 ranking inversion: tuning > wiring at 53, wiring > tuning at 341 & 775
    assert by_menu["sparse_single"]["dominant_factor"] == "tuning"
    assert by_menu["coordinated_group"]["dominant_factor"] == "wiring"
    assert by_menu["refined_magnitude"]["dominant_factor"] == "wiring"

    # Automatic stability gate MUST block training mix change and tag diagnostic_only
    stab = rep["stability"]
    assert stab["ranking_stable"] is False
    assert rep["ranking_stable"] is False
    assert stab["status"] == "diagnostic_only"
    assert rep["status"] == "diagnostic_only"
    assert stab["allow_training_mix_change"] is False
    assert rep["allow_training_mix_change"] is False
    assert len(stab["menu_flips"]) == 2
    flip_pairs = {(f["from_menu"], f["to_menu"]) for f in stab["menu_flips"]}
    assert flip_pairs == {
        ("sparse_single", "coordinated_group"),
        ("sparse_single", "refined_magnitude"),
    }


def test_header6_two_correction_depth_monotonicity_and_ranking_flips(monkeypatch) -> None:
    """Verify wired `correction_steps=1` vs `correction_steps=2` (re-opened at `k=8`) on `header(6, 'ring')`."""
    orig_step = wa.step
    counts: Counter[bool] = Counter()

    def _counting_step(b, *args, **kwargs):
        counts[b.wiring_spec is not None] += 1
        return orig_step(b, *args, **kwargs)

    monkeypatch.setattr(wa, "step", _counting_step)
    rep = wa.run_header6_wiring_sensitivity(
        seeds=(6291,),
        n_episodes=4,
        menus=("sparse_single", "coordinated_group"),
        correction_horizons=(1, 2),
        second_correction_tick=8,
        strict_invariants=True,
    )
    assert counts[False] == 0, f"Expected 100% wired step() calls, got {counts}"
    assert counts[True] > 0
    assert rep["wired_execution"] is True
    json.dumps(rep, allow_nan=False)
    assert len(rep["cells"]) == 4

    c53_1 = rep["by_cell"]["sparse_single__corr1"]
    c53_2 = rep["by_cell"]["sparse_single__corr2"]
    c341_1 = rep["by_cell"]["coordinated_group__corr1"]
    c341_2 = rep["by_cell"]["coordinated_group__corr2"]

    assert c53_1["correction_ticks"] == [0]
    assert c53_2["correction_ticks"] == [0, 8]
    assert c341_1["correction_ticks"] == [0]
    assert c341_2["correction_ticks"] == [0, 8]

    # Exact monotonicity guarantees when re-opening a second corrective opportunity
    for c1, c2 in ((c53_1, c53_2), (c341_1, c341_2)):
        assert c2["hold_loss"] == pytest.approx(c1["hold_loss"], rel=1e-12, abs=1e-12)
        assert c2["both_known_loss"] <= c1["both_known_loss"] + 1e-12
        assert c2["wiring_only_loss"] <= c1["wiring_only_loss"] + 1e-12
        assert c2["tuning_only_loss"] <= c1["tuning_only_loss"] + 1e-12
        assert c2["both_known_loss"] <= c2["wiring_only_loss"] + 1e-12
        assert c2["both_known_loss"] <= c2["tuning_only_loss"] + 1e-12
        assert c2["ignore_tuning_extra_pct"] >= 0.0
        assert c2["ignore_wiring_extra_pct"] >= 0.0
        assert c2["first_tick_parity_ok"] is True
        assert c2["cv_known_all_ok"] is True
        assert c2["mean_travel"] >= 0.0
        assert 0.0 <= c2["infeasible_rate"] <= 1.0

    # Second correction measurably lowers best achievable loss on sparse_single
    assert c53_2["both_known_loss"] < c53_1["both_known_loss"] - 0.01

    # Re-opening k=8 flips dominant factor on sparse_single (wiring -> tuning) AND menu 53 -> 341 flips at corr=2
    assert c53_1["dominant_factor"] != c53_2["dominant_factor"]
    assert c53_2["dominant_factor"] == "tuning"
    assert c341_1["dominant_factor"] == "wiring"
    assert c341_2["dominant_factor"] == "wiring"

    stab = rep["stability"]
    assert stab["ranking_stable"] is False
    assert stab["status"] == "diagnostic_only"
    assert stab["allow_training_mix_change"] is False
    assert len(stab["menu_flips"]) == 1
    assert len(stab["correction_flips"]) == 1
    assert stab["correction_flips"][0]["from_menu"] == "sparse_single"
    assert stab["correction_flips"][0]["from_correction_steps"] == 1
    assert stab["correction_flips"][0]["to_correction_steps"] == 2


def test_evaluate_acceptance_stability_558_table_stable_and_metric_guards() -> None:
    """Unit-test the stability gate across `#558` inversion, synthetic stable, and metric-blowup cases."""
    # 1. Exact Issue #558 (19:17:01Z) table numbers -> ranking inversion detected & training mix blocked
    cells_558 = [
        dict(
            menu_name="sparse_single",
            correction_steps=1,
            n_actions=53,
            hold_loss=0.46154,
            both_known_loss=0.33030,
            wiring_only_loss=0.36461,
            tuning_only_loss=0.35934,
            ignore_tuning_extra_pct=7.43,
            ignore_wiring_extra_pct=6.29,
            mean_max_viol=0.0,
            infeasible_rate=0.0,
            mean_travel=0.64,
            dominant_factor="tuning",
        ),
        dict(
            menu_name="coordinated_group",
            correction_steps=1,
            n_actions=341,
            hold_loss=0.46154,
            both_known_loss=0.03577,
            wiring_only_loss=0.03823,
            tuning_only_loss=0.08174,
            ignore_tuning_extra_pct=0.53,
            ignore_wiring_extra_pct=9.96,
            mean_max_viol=0.0001,
            infeasible_rate=0.0002,
            mean_travel=0.95,
            dominant_factor="wiring",
        ),
        dict(
            menu_name="refined_magnitude",
            correction_steps=1,
            n_actions=775,
            hold_loss=0.46154,
            both_known_loss=0.02602,
            wiring_only_loss=0.03131,
            tuning_only_loss=0.06867,
            ignore_tuning_extra_pct=1.15,
            ignore_wiring_extra_pct=9.24,
            mean_max_viol=0.0001,
            infeasible_rate=0.0002,
            mean_travel=0.92,
            dominant_factor="wiring",
        ),
    ]
    g_558 = wa.evaluate_acceptance_stability(cells_558)
    assert g_558["ranking_stable"] is False
    assert g_558["status"] == "diagnostic_only"
    assert g_558["allow_training_mix_change"] is False
    assert len(g_558["ranking_flips"]) == 2
    assert len(g_558["menu_flips"]) == 2
    json.dumps(g_558, allow_nan=False)

    # 2. Synthetic stable multi-menu + multi-correction case -> stable & allow_training_mix_change=True
    stable_cells = [
        wa.AcceptanceCellMetrics(
            menu_name=mname,
            correction_steps=cs,
            correction_ticks=(0,) if cs == 1 else (0, 4),
            n_actions=na,
            hold_loss=0.50,
            both_known_loss=bl,
            wiring_only_loss=bl + 0.005,
            tuning_only_loss=bl + 0.045,
            ignore_tuning_extra_pct=1.0,
            ignore_wiring_extra_pct=9.0,
            mean_max_viol=0.002,
            selected_max_viol=0.0,
            infeasible_rate=0.001,
            mean_travel=tr,
            wiring_only_travel=tr,
            tuning_only_travel=tr,
            hold_travel=0.0,
            dominant_factor="wiring",
            first_tick_parity_ok=True,
            cv_known_all_ok=True,
        )
        for mname, na, cs, bl, tr in (
            ("sparse_single", 53, 1, 0.080, 0.70),
            ("coordinated_group", 341, 1, 0.045, 0.85),
            ("refined_magnitude", 775, 1, 0.038, 0.88),
            ("sparse_single", 53, 2, 0.062, 1.05),
            ("coordinated_group", 341, 2, 0.036, 1.10),
            ("refined_magnitude", 775, 2, 0.030, 1.12),
        )
    ]
    g_stable = wa.evaluate_acceptance_stability(stable_cells)
    assert g_stable["ranking_stable"] is True
    assert g_stable["ranking_flips"] == []
    assert g_stable["metrics_bounded"] is True
    assert g_stable["bound_violations"] == []
    assert g_stable["status"] == "stable"
    assert g_stable["allow_training_mix_change"] is True
    assert g_stable["reasons"] == []
    json.dumps(g_stable, allow_nan=False)

    # 3. Metric blowup despite stable ranking -> diagnostic_only & allow_training_mix_change=False
    bad_viol_cells = [stable_cells[0].to_dict(), {**stable_cells[1].to_dict(), "mean_max_viol": 0.60}]
    g_viol = wa.evaluate_acceptance_stability(bad_viol_cells)
    assert g_viol["ranking_stable"] is True
    assert g_viol["metrics_bounded"] is False
    assert g_viol["status"] == "diagnostic_only"
    assert g_viol["allow_training_mix_change"] is False
    assert any("mean_max_viol_span" in v for v in g_viol["bound_violations"])

    bad_nan_cells = [stable_cells[0].to_dict(), {**stable_cells[1].to_dict(), "both_known_loss": float("nan")}]
    g_nan = wa.evaluate_acceptance_stability(bad_nan_cells)
    assert g_nan["metrics_bounded"] is False
    assert g_nan["status"] == "diagnostic_only"
    assert g_nan["allow_training_mix_change"] is False
    assert "non_finite_metrics" in g_nan["bound_violations"]

    # 4. Single-cell cannot certify multi-regime stability by default
    g_single = wa.evaluate_acceptance_stability([stable_cells[0]])
    assert g_single["status"] == "diagnostic_only"
    assert g_single["allow_training_mix_change"] is False


def test_generic_evaluate_regime_acceptance_qtank_plant_and_linear_prior() -> None:
    """Verify plant-agnostic `evaluate_regime_acceptance` on `qtank`, direct `Plant`, and linear `ProcessBatch`."""
    g_small = torch.cat([torch.zeros(1, 2), torch.eye(2), -torch.eye(2)], dim=0)
    g_grid = torch.cartesian_prod(torch.linspace(-1.0, 1.0, 5), torch.linspace(-1.0, 1.0, 5))
    z_idx = int(((g_grid == 0.0).all(dim=1)).nonzero().item())
    g_grid = torch.cat([g_grid[z_idx : z_idx + 1], g_grid[:z_idx], g_grid[z_idx + 1 :]], dim=0)

    # 1. Non-square mechanistic ProcessBatch: qtank (2 MVs, 2 inner PVs, 2 track PVs, 4 limit PVs)
    bq = build_mech(
        2,
        seed=6291,
        plants=["qtank"],
        dims="compact",
        nseg=1,
        canonical_order=True,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    rq = wa.evaluate_regime_acceptance(
        bq,
        menus={"small_5": g_small, "grid_25": g_grid},
        wiring_masks=[[False, True], [True, False]],
        ti_multipliers=[0.5, 1.0, 2.0],
        kp=[1.0, 1.0],
        ti_base=[40.0, 40.0],
        mv_names=["v1", "v2"],
        inner_pv_names=["h4", "h3"],
        track_pv_names=["h1", "h2"],
        limit_pv_names=["h1", "h2", "h3", "h4"],
        target_offsets=[[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]],
        correction_horizons=(1, 2),
        second_correction_tick=4,
        horizon=8,
    )
    json.dumps(rq, allow_nan=False)
    assert len(rq["cells"]) == 4
    assert all(c["first_tick_parity_ok"] and c["cv_known_all_ok"] for c in rq["cells"])
    assert rq["by_cell"]["grid_25__corr2"]["both_known_loss"] <= rq["by_cell"]["grid_25__corr1"]["both_known_loss"] + 1e-12
    assert rq["status"] == "stable"
    assert rq["allow_training_mix_change"] is True

    # 2. Direct symbolic Plant (`header(2, 'line')`) with non-nested menus (one lacking a zero row) & multiple 2-step schedules
    p2 = build_compositional_plant("header", 2, "line")
    m_a = torch.cat([torch.eye(5), -torch.eye(5)], dim=0)  # intentionally no zero row!
    m_b = torch.cat([torch.zeros(1, 5), 0.5 * torch.eye(5), -0.5 * torch.eye(5), torch.ones(1, 5)], dim=0)
    rp = wa.evaluate_regime_acceptance(
        p2,
        menus={"unit_10": m_a, "half_12": m_b},
        wiring_masks=[[False, False, False, True, True], [True, True, True, False, False]],
        ti_multipliers=[0.5, 1.0, 2.0],
        kp=[0.22, 0.021, 0.021, 0.17, 0.17],
        ti_base=[45.0, 120.0, 120.0, 35.0, 35.0],
        mv_names=["u_hdr", "u_in_1", "u_in_2", "u_out_1", "u_out_2"],
        pv_names=["P_hdr", "L_tk_1", "L_tk_2", "F_out_1", "F_out_2"],
        target_offsets=[[0.0, 0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, -1.0, -1.0]],
        correction_horizons=((0,), (0, 4), (0, 8)),
        horizon=12,
        plant_seeds=(6291,),
        plant_episodes_per_seed=2,
    )
    json.dumps(rp, allow_nan=False)
    assert len(rp["cells"]) == 6
    # Disambiguated by_cell keys when two schedules share correction_steps=2
    assert "unit_10__corr2__ticks_0_4" in rp["by_cell"]
    assert "unit_10__corr2__ticks_0_8" in rp["by_cell"]
    assert rp["by_cell"]["unit_10__corr2__ticks_0_4"]["both_known_loss"] <= rp["by_cell"]["unit_10__corr1"]["both_known_loss"] + 1e-12
    assert rp["by_cell"]["half_12__corr2__ticks_0_8"]["both_known_loss"] <= rp["by_cell"]["half_12__corr1"]["both_known_loss"] + 1e-12

    # 3. Linear ProcessBatch (`prior.build`) in normalized units with auto-inferred ports
    bl = PR.build(2, seed=42, dims=(4, 2, 0, 0), nseg=1, quiet=True, permute_slots=False)
    rl = wa.evaluate_regime_acceptance(
        bl,
        menus={"small_5": g_small, "grid_25": g_grid},
        wiring_masks=[[False, True], [True, False]],
        ti_multipliers=[0.5, 1.0, 2.0],
        kp=0.25,
        ti_base=20.0,
        correction_horizons=(1, 2),
        second_correction_tick=4,
        horizon=8,
        units="normalized",
    )
    json.dumps(rl, allow_nan=False)
    assert len(rl["cells"]) == 4
    assert all(c["first_tick_parity_ok"] and c["cv_known_all_ok"] for c in rl["cells"])
    assert all(c["ignore_tuning_extra_pct"] >= 0.0 and c["ignore_wiring_extra_pct"] >= 0.0 for c in rl["cells"])


def test_validation_guards_and_determinism() -> None:
    """Invalid arguments raise crisp exceptions and repeated runs are deterministic."""
    with pytest.raises(ValueError, match="at least one cell"):
        wa.evaluate_acceptance_stability([])
    with pytest.raises(KeyError, match="Unknown header6 menu"):
        wa.run_header6_wiring_sensitivity(seeds=(6291,), n_episodes=1, menus=("nonexistent",))
    with pytest.raises(ValueError, match="must start at 0"):
        wa.run_header6_wiring_sensitivity(
            seeds=(6291,), n_episodes=1, menus=("sparse_single",), correction_horizons=((2,),)
        )

    r_a = wa.run_header6_wiring_sensitivity(
        seeds=(6291,), n_episodes=1, menus=("sparse_single",), correction_horizons=(1, 2), second_correction_tick=8
    )
    r_b = wa.run_header6_wiring_sensitivity(
        seeds=(6291,), n_episodes=1, menus=("sparse_single",), correction_horizons=(1, 2), second_correction_tick=8
    )
    assert r_a["cells"] == r_b["cells"]


def test_wired_step_enforcement_and_manual_pi_reference(monkeypatch) -> None:
    """Verify `#558 (20:24:31Z)` step-counter invariant (`wiring_spec is not None` on 100% of
    `step()` calls across `run_header6_wiring_sensitivity` and `evaluate_regime_acceptance`),
    while `run_header6_manual_pi_reference` remains an explicit standalone unwired reference."""
    orig_step = wa.step
    counts: Counter[bool] = Counter()

    def _counting_step(b, *args, **kwargs):
        counts[b.wiring_spec is not None] += 1
        return orig_step(b, *args, **kwargs)

    monkeypatch.setattr(wa, "step", _counting_step)
    rep = wa.run_header6_wiring_sensitivity(
        seeds=(6291,),
        n_episodes=2,
        menus=("sparse_single", "coordinated_group"),
        correction_horizons=(1,),
        chunk_size=36,
    )
    assert counts[False] == 0, f"Found unwired step() calls in run_header6_wiring_sensitivity: {counts}"
    assert counts[True] > 0
    assert rep["wired_execution"] is True
    assert all(c["first_tick_parity_ok"] and c["cv_known_all_ok"] for c in rep["cells"])
    assert all(c["selected_max_viol"] == 0.0 for c in rep["cells"])

    # Also verify linear normalized `evaluate_regime_acceptance` is 100% wired
    counts.clear()
    bl = PR.build(2, seed=42, dims=(4, 2, 0, 0), nseg=1, quiet=True, permute_slots=False)
    g_small = torch.cat([torch.zeros(1, 2), torch.eye(2), -torch.eye(2)], dim=0)
    rl = wa.evaluate_regime_acceptance(
        bl,
        menus={"small_5": g_small},
        wiring_masks=[[False, True], [True, False]],
        ti_multipliers=[0.5, 1.0],
        kp=0.25,
        ti_base=20.0,
        correction_horizons=(1, 2),
        second_correction_tick=4,
        horizon=8,
        units="normalized",
    )
    assert counts[False] == 0, f"Found unwired step() calls in evaluate_regime_acceptance: {counts}"
    assert counts[True] > 0
    assert rl["wired_execution"] is True

    # Standalone unwired manual-PI reference remains explicitly separated
    monkeypatch.setattr(wa, "step", orig_step)
    ref = wa.run_header6_manual_pi_reference(
        seeds=(6291,),
        n_episodes=1,
        menus=("sparse_single",),
        chunk_size=36,
    )
    assert ref["wired_execution"] is False
    assert ref["reference_mode"] == "manual_pi_unwired"
    assert ref["cells"][0]["first_tick_parity_ok"] is True
    json.dumps(ref, allow_nan=False)
