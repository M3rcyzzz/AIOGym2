"""Conformance tests for non-finite control action latching in Bench v2 & DEV v2 (Issue #725).

Verifies exact parity with `hflash.bench.runner.PublicRunner` (`_run_stay`):
  1. Exact `#725` repro (`NaN` on unit 0 in SISO -> `J = 500.0`, `safe_pct = 75.0%`, siblings identical to `Hold`).
  2. `NaN`, `+Inf`, and `-Inf` raw actions detected BEFORE `nan_to_num` / clamping on all MV channels
     (both active and inactive/padded channels, matching H5 `~torch.isfinite(a).all(dim=-1)`).
  3. Transient single-tick failures BEFORE `k_first`, AT `k_first`, AFTER `k_first`, and when `k_first >= steps`
     all latch `L_FAIL = 500.0` from the offending tick onward and match `PublicRunner` to float64 precision.
  4. Multi-MV units: a single non-finite channel fails the entire offending unit while healthy sibling units
     in the same batch retain bit-exact unmodified trajectories and losses.
  5. All 4 Bench v2 rollout paths (`_rollout_siso_group`, `_rollout_wired_cascade_v2`, `_rollout_scale_batch`,
     `_rollout_inv_adapt_batch`) + Pure-DEV v2 paths (`_rollout_stitch_pair`, `eval_siso_dev`, `eval_invariance_adaptation`)
     preserve strict RFC-8259 JSON serialization even under catastrophic all-NaN failure.
  6. Normal finite controllers (`Hold`, finite proportional/random policies, finite out-of-range actions)
     exhibit zero false failures and bit-exact invariance against H5 `PublicRunner` and locked Bench v2 refs.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

import pytest
import torch

from aio.bench_v2 import (
    _make_balanced_doublet_prehistory,
    _prepare_public_action,
    _rollout_inv_adapt_batch,
    _rollout_scale_batch,
    _rollout_siso_group,
    _rollout_wired_cascade_v2,
    build_invariance_adaptation_cases,
    build_scale_invariance_n48_cases,
    build_siso_1x1_units,
    build_wired_cascade_12x5_batch,
    evaluate_invariance_adaptation_v2,
    evaluate_scale_invariance_n48,
    evaluate_siso_1x1,
    evaluate_wired_cascade_12x5,
    INV_ADAPT_V2_PROBE_A_STRESS,
    load_bench_v2_refs,
)
from aio.m4.dev_v2 import STITCH_COMPANION_SEED, _rollout_stitch_pair
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import dumps_strict
from hflash.control.baselines import Hold
from hflash.core.types import L_FAIL
from hflash.plants import prior as PR
from scripts.eval_invariance_adaptation import (
    PROBE_A_VARIANTS,
    _build_probe_b_pair as _build_dev_inv_pair,
    _make_balanced_doublet_prehistory as _make_dev_inv_pre,
    _rollout_episode as _rollout_dev_inv_episode,
)
from scripts.eval_siso_dev import (
    SISO_DEV_CATEGORIES,
    _rollout_unit as _rollout_dev_siso_unit,
    build_siso_unit,
)


# ==============================================================================
# Deterministic Test Controllers
# ==============================================================================
class _NonFinitePulseController(Hold):
    """Injects `bad_value` (`NaN`, `+Inf`, `-Inf`) on selected `(unit, channel)` at specified tick(s)."""

    def __init__(
        self,
        *,
        bad_value: float = float("nan"),
        unit_idx: int = 0,
        chan_selector: Literal["first", "active", "inactive", "index"] = "first",
        chan_idx: int = 0,
        fail_ticks: Optional[set[int]] = None,
        base_action: float = 0.0,
        fail_all_units: bool = False,
    ) -> None:
        self.bad_value = float(bad_value)
        self.unit_idx = int(unit_idx)
        self.chan_selector = chan_selector
        self.chan_idx = int(chan_idx)
        self.fail_ticks = fail_ticks  # None => every tick
        self.base_action = float(base_action)
        self.fail_all_units = bool(fail_all_units)
        self._tick = 0

    def reset(self, spec: Any = None) -> None:
        self._tick = 0

    def act(self, obs: dict[str, Any]) -> torch.Tensor:
        k = self._tick
        self._tick += 1
        a = torch.full_like(obs["mv_pos"], self.base_action)
        if self.fail_ticks is not None and k not in self.fail_ticks:
            return a
        units = range(int(a.shape[0])) if self.fail_all_units else (self.unit_idx,)
        for u in units:
            if u >= int(a.shape[0]):
                continue
            if self.chan_selector == "first":
                j = 0
            elif self.chan_selector == "active":
                j = int((obs["mv_mask"][u] > 0.5).nonzero()[0].item())
            elif self.chan_selector == "inactive":
                j = int((obs["mv_mask"][u] <= 0.5).nonzero()[0].item())
            else:
                j = self.chan_idx
            a[u, j] = self.bad_value
        return a


class _FiniteWaveController(Hold):
    """Deterministic finite smooth public controller (exercises non-zero closed-loop moves)."""

    def __init__(self, amp: float = 0.25) -> None:
        self.amp = float(amp)
        self._tick = 0

    def reset(self, spec: Any = None) -> None:
        self._tick = 0

    def act(self, obs: dict[str, Any]) -> torch.Tensor:
        k = self._tick
        self._tick += 1
        mm = obs["mv_mask"]
        n, nmv = mm.shape
        phase = torch.arange(nmv, device=mm.device, dtype=mm.dtype)[None, :] + 0.3 * float(k)
        return (self.amp * torch.sin(phase) * mm).expand(n, nmv)


# ==============================================================================
# 1. Shared Helper Unit Tests (`_prepare_public_action`)
# ==============================================================================
def test_prepare_public_action_detects_nonfinite_and_preserves_finite() -> None:
    dev = torch.device("cpu")
    dt = torch.float32
    alive = torch.tensor([True, True, True, False], dtype=torch.bool)
    raw = torch.tensor(
        [
            [0.25, -0.5, 2.5],             # unit 0: finite (including out-of-range -> clamped to 1.0, NOT bad)
            [float("nan"), 0.8, -0.4],     # unit 1: NaN on ch 0 -> whole unit bad, zeroed
            [0.1, float("-inf"), 0.2],     # unit 2: -Inf on ch 1 -> whole unit bad, zeroed
            [float("inf"), 0.3, 0.4],      # unit 3: already dead -> alive_pre masks bad_chan/bad_unit, zeroed
        ],
        dtype=dt,
    )
    act, bad_u, bad_ch = _prepare_public_action(raw, 4, 3, dev, dt, alive)

    assert bad_u.tolist() == [False, True, True, False]
    assert bad_ch.tolist() == [
        [False, False, False],
        [True, False, False],
        [False, True, False],
        [False, False, False],
    ]
    assert torch.isfinite(act).all().item()
    assert torch.equal(act[0], torch.tensor([0.25, -0.5, 1.0], dtype=dt))
    assert torch.equal(act[1], torch.zeros(3, dtype=dt))
    assert torch.equal(act[2], torch.zeros(3, dtype=dt))
    assert torch.equal(act[3], torch.zeros(3, dtype=dt))


# ==============================================================================
# 2. Exact Issue #725 Repro + NaN / +Inf / -Inf Parity with H5 PublicRunner
# ==============================================================================
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_issue_725_exact_repro_siso_nan_and_infs_match_h5(bad_val: float) -> None:
    g = build_siso_1x1_units(n_per_cat=1)[0][0]
    hold_h5 = PublicRunner(units="physical").run(g.batch, Hold(), steps=720)
    hold_v2_l, hold_v2_s = _rollout_siso_group(g, Hold(), mode="public", steps=720)

    assert hold_v2_l == pytest.approx(hold_h5.unit_losses.tolist(), abs=1e-12)
    assert hold_v2_s == [True, True, True, True]

    bad_ctl = _NonFinitePulseController(bad_value=bad_val, unit_idx=0, fail_ticks=None)
    bad_h5 = PublicRunner(units="physical").run(g.batch, bad_ctl, steps=720)
    bad_v2_l, bad_v2_s = _rollout_siso_group(g, bad_ctl, mode="public", steps=720)

    assert bad_h5.safe_pct == pytest.approx(75.0, abs=1e-9)
    assert bad_v2_s == [False, True, True, True]
    assert 100.0 * sum(bool(s) for s in bad_v2_s) / len(bad_v2_s) == pytest.approx(bad_h5.safe_pct, abs=1e-9)
    assert bad_v2_l[0] == pytest.approx(float(L_FAIL), abs=1e-12)
    assert bad_v2_l == pytest.approx(bad_h5.unit_losses.tolist(), abs=1e-12)
    # Healthy sibling units 1..3 are bit-exact identical to Hold!
    assert bad_v2_l[1:] == hold_v2_l[1:]


# ==============================================================================
# 3. Single-Tick Transient Latching: Before k_first vs At k_first vs After k_first
# ==============================================================================
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("offset_kind", ["before_k_first", "at_k_first", "after_k_first", "short_horizon_before_k_first"])
def test_siso_latching_before_and_after_k_first_matches_h5(bad_val: float, offset_kind: str) -> None:
    g = build_siso_1x1_units(n_per_cat=1)[0][0]
    kf0 = int(g.batch.k_first[0].item())
    assert kf0 > 10, f"Expected unit 0 k_first > 10 for pre/post test, got {kf0}"

    if offset_kind == "before_k_first":
        steps, fail_k = kf0 + 60, 5
    elif offset_kind == "at_k_first":
        steps, fail_k = kf0 + 60, kf0
    elif offset_kind == "after_k_first":
        steps, fail_k = kf0 + 60, kf0 + 25
    else:
        steps, fail_k = max(10, kf0 - 10), 4

    ctl_pulse = _NonFinitePulseController(bad_value=bad_val, unit_idx=0, fail_ticks={fail_k})
    h5_res = PublicRunner(units="physical").run(g.batch, ctl_pulse, steps=steps)
    v2_l, v2_s = _rollout_siso_group(g, ctl_pulse, mode="public", steps=steps)
    hold_v2_l, _ = _rollout_siso_group(g, Hold(), mode="public", steps=steps)

    assert v2_s == [False, True, True, True]
    assert v2_l[0] == pytest.approx(float(h5_res.unit_losses[0].item()), abs=1e-12)
    if offset_kind in ("before_k_first", "at_k_first", "short_horizon_before_k_first"):
        assert v2_l[0] == pytest.approx(float(L_FAIL), abs=1e-12)
    else:
        # Must strictly reflect pre-failure finite ticks [kf0, fail_k) plus L_FAIL on [fail_k, steps)
        assert 0.0 < v2_l[0] < float(L_FAIL)
        assert v2_l == pytest.approx(h5_res.unit_losses.tolist(), abs=1e-12)
    # Healthy siblings untouched!
    assert v2_l[1:] == hold_v2_l[1:]


# ==============================================================================
# 4. Wired Multi-MV Batch: Single-Channel (Active & Inactive) Non-Finite vs H5
# ==============================================================================
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("chan_selector", ["active", "inactive"])
def test_wired_multi_mv_single_channel_nonfinite_matches_h5(
    bad_val: float, chan_selector: Literal["active", "inactive"]
) -> None:
    wb, _ = build_wired_cascade_12x5_batch(n_units=4, steps=120)
    kf0 = int(wb.k_first[0].item())
    steps = kf0 + 50
    hold_v2 = _rollout_wired_cascade_v2(wb, Hold(), mode="public", steps=steps)

    # A) Failure BEFORE k_first on a single MV channel (active or inactive/padded)
    ctl_pre = _NonFinitePulseController(
        bad_value=bad_val, unit_idx=0, chan_selector=chan_selector, fail_ticks={5}
    )
    h5_pre = PublicRunner(units="physical").run(wb, ctl_pre, steps=steps)
    v2_pre = _rollout_wired_cascade_v2(wb, ctl_pre, mode="public", steps=steps)

    assert v2_pre["safe"] == [False, True, True, True]
    assert v2_pre["safe_pct"] == pytest.approx(75.0, abs=1e-9)
    assert v2_pre["losses"][0] == pytest.approx(float(L_FAIL), abs=1e-12)
    assert v2_pre["losses"] == pytest.approx(h5_pre.unit_losses.tolist(), abs=1e-12)
    assert v2_pre["losses"][1:] == hold_v2["losses"][1:]

    # B) Failure AFTER k_first on a single MV channel -> exact weighted L_FAIL match with H5
    ctl_post = _NonFinitePulseController(
        bad_value=bad_val, unit_idx=0, chan_selector=chan_selector, fail_ticks={kf0 + 15}
    )
    h5_post = PublicRunner(units="physical").run(wb, ctl_post, steps=steps)
    v2_post = _rollout_wired_cascade_v2(wb, ctl_post, mode="public", steps=steps)

    assert v2_post["safe"] == [False, True, True, True]
    assert v2_post["losses"] == pytest.approx(h5_post.unit_losses.tolist(), abs=1e-12)
    assert v2_post["losses"][1:] == hold_v2["losses"][1:]
    assert 0.0 < v2_post["losses"][0] < float(L_FAIL)


def test_wired_all_units_fail_tick0_produces_strict_finite_report() -> None:
    ctl_all_nan = _NonFinitePulseController(bad_value=float("nan"), fail_all_units=True)
    rep = evaluate_wired_cascade_12x5(ctl_all_nan, mode="public", n_units=4, steps=32, device="cpu")
    _ = dumps_strict(rep)
    assert rep["safe_pct"] == 0.0
    assert all(s is False for s in rep["per_unit_safe"])
    assert all(l == pytest.approx(float(L_FAIL), abs=1e-6) for l in rep["per_unit_loss"])


# ==============================================================================
# 5. Scale / Stitch Path (`_rollout_scale_batch` & `evaluate_scale_invariance_n48`)
# ==============================================================================
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_scale_stitch_nonfinite_loop0_and_companion_isolation(bad_val: float) -> None:
    bnd, _ = build_scale_invariance_n48_cases(n_targets=2, n_companions=3, steps=96, device="cpu")
    kf0 = int(bnd.b48.k_first[0].item())
    steps = kf0 + 30
    hold_res = _rollout_scale_batch(bnd.b48, Hold(), regime="P", mode="public", steps=steps)

    # Pick public slot corresponding to canonical Loop 0 AND a companion channel for target 0
    mv_perm0 = bnd.b48.mv_perm[0] if bnd.b48.mv_perm.ndim == 2 else bnd.b48.mv_perm
    pub_loop0 = int((mv_perm0 == 0).nonzero()[0].item())
    pub_comp = int((mv_perm0 == 2).nonzero()[0].item())

    # A) Loop 0 non-finite on target 0 (pre-k_first) -> target 0 fails at 500, target 1 untouched
    ctl_l0 = _NonFinitePulseController(
        bad_value=bad_val, unit_idx=0, chan_selector="index", chan_idx=pub_loop0, fail_ticks={4}
    )
    res_l0 = _rollout_scale_batch(bnd.b48, ctl_l0, regime="P", mode="public", steps=steps)
    assert res_l0["all_safe"] == [False, True]
    assert res_l0["loop0_safe"] == [False, True]
    assert res_l0["loop0_losses"][0] == pytest.approx(float(L_FAIL), abs=1e-12)
    assert res_l0["loop0_losses"][1] == hold_res["loop0_losses"][1]
    assert torch.isfinite(res_l0["a0_traces"]).all().item()

    # B) Single companion channel non-finite on target 0 (post-k_first) -> whole unit 0 fails,
    #    companion safety reflects 2/3 companions safe, target 1 untouched!
    ctl_comp = _NonFinitePulseController(
        bad_value=bad_val, unit_idx=0, chan_selector="index", chan_idx=pub_comp, fail_ticks={kf0 + 10}
    )
    res_comp = _rollout_scale_batch(bnd.b48, ctl_comp, regime="P", mode="public", steps=steps)
    assert res_comp["all_safe"] == [False, True]
    assert res_comp["loop0_safe"] == [False, True]
    assert res_comp["comp_safe_pct"][0] == pytest.approx(100.0 * 2.0 / 3.0, abs=1e-6)
    assert res_comp["comp_safe_pct"][1] == pytest.approx(100.0, abs=1e-6)
    assert res_comp["loop0_losses"][0] > hold_res["loop0_losses"][0]
    assert res_comp["loop0_losses"][0] < float(L_FAIL)
    assert res_comp["loop0_losses"][1] == hold_res["loop0_losses"][1]
    assert torch.isfinite(res_comp["a0_traces"]).all().item()

    # C) End-to-end report with NaN controller serializes strictly (no NaN/Inf in JSON)
    rep = evaluate_scale_invariance_n48(
        _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="first"),
        mode="public",
        n_targets=2,
        n_companions=3,
        steps=32,
        device="cpu",
    )
    _ = dumps_strict(rep)
    assert rep["safe_pct"] == pytest.approx(50.0, abs=1e-2)


# ==============================================================================
# 6. Invariance-Adaptation Path (`_rollout_inv_adapt_batch` & `evaluate_invariance_adaptation_v2`)
# ==============================================================================
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_invariance_adaptation_nonfinite_single_channel_and_sibling_isolation(bad_val: float) -> None:
    pa_batch, pb_batches, _ = build_invariance_adaptation_cases(n_units=2, pre_steps=12, steps=24, device="cpu")
    pre_a = _make_balanced_doublet_prehistory(pa_batch, pre_steps=12, amp=0.50, pulse_ticks=3)

    # Probe A stress variant (`slew_nom_5x` exercises `gauge_action_to_sim`!)
    var_slew = INV_ADAPT_V2_PROBE_A_STRESS[2]
    assert var_slew.kind == "slew_nom_5x"

    hold_pa = _rollout_inv_adapt_batch(pa_batch, Hold(), pre_actions_sim=pre_a, steps=24, mode="public", variant=var_slew)

    # A) Fail at first closed-loop tick (tick 12 after 12 prehistory ticks where Hold fallback runs ctl.act)
    ctl_t0 = _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="active", fail_ticks={12})
    res_t0 = _rollout_inv_adapt_batch(pa_batch, ctl_t0, pre_actions_sim=pre_a, steps=24, mode="public", variant=var_slew)
    assert res_t0["safes"] == [False, True]
    assert res_t0["losses"][0] == pytest.approx(float(L_FAIL), abs=1e-12)
    assert res_t0["losses"][1] == hold_pa["losses"][1]
    assert torch.isfinite(res_t0["du_phys"]).all().item()

    # B) Fail mid-horizon on an inactive/padded MV channel of unit 0 -> unit 0 latches L_FAIL from that tick, unit 1 untouched
    ctl_mid = _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="inactive", fail_ticks={12 + 10})
    res_mid = _rollout_inv_adapt_batch(pa_batch, ctl_mid, pre_actions_sim=pre_a, steps=24, mode="public", variant=var_slew)
    assert res_mid["safes"] == [False, True]
    assert hold_pa["losses"][0] < res_mid["losses"][0] < float(L_FAIL)
    assert res_mid["losses"][1] == hold_pa["losses"][1]
    assert torch.isfinite(res_mid["du_phys"]).all().item()

    # C) Probe B (`real_slower_valve`) + full `evaluate_invariance_adaptation_v2` strict JSON check
    nb, cb = pb_batches["real_slower_valve"]
    pre_b = _make_balanced_doublet_prehistory(nb, pre_steps=12, amp=0.55, pulse_ticks=3)
    hold_pb = _rollout_inv_adapt_batch(cb, Hold(), pre_actions_sim=pre_b, steps=24, mode="public", oracle_fast_linear=False)
    res_pb = _rollout_inv_adapt_batch(
        cb,
        _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="active"),
        pre_actions_sim=pre_b,
        steps=24,
        mode="public",
        oracle_fast_linear=False,
    )
    assert res_pb["safes"] == [False, True]
    assert res_pb["losses"][0] == pytest.approx(float(L_FAIL), abs=1e-12)
    assert res_pb["losses"][1] == hold_pb["losses"][1]

    rep = evaluate_invariance_adaptation_v2(
        _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="active"),
        mode="public",
        n_units=2,
        pre_steps=12,
        steps=20,
        device="cpu",
    )
    _ = dumps_strict(rep)
    assert rep["safe_pct"] == pytest.approx(50.0, abs=1e-2)


# ==============================================================================
# 7. Pure-DEV v2 Paths (`dev_v2._rollout_stitch_pair`, `eval_siso_dev`, `eval_invariance_adaptation`)
# ==============================================================================
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_dev_v2_rollout_paths_latch_nonfinite_actions(bad_val: float) -> None:
    # A) `aio/m4/dev_v2.py::_rollout_stitch_pair` (N=4: loop 0 + 3 companions)
    b0, st0 = build_siso_unit(SISO_DEV_CATEGORIES[0], 0, 991000, steps=32, device="cpu")
    comp = PR.build(3, seed=STITCH_COMPANION_SEED, dims=(1, 1, 1, 0), family="standard_v2", device="cpu", permute_slots=False)

    # Loop 0 non-finite (find permuted slot for canonical 0)
    gen = torch.Generator(device="cpu").manual_seed(995100)
    _ = torch.randperm(4, generator=gen)
    mv_perm = torch.randperm(4, generator=gen)
    pub_l0 = int((mv_perm == 0).nonzero()[0].item())
    pub_c1 = int((mv_perm == 1).nonzero()[0].item())

    r_l0 = _rollout_stitch_pair(
        b0, st0, comp,
        _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="index", chan_idx=pub_l0, fail_ticks={2}),
        n_loops=4, steps=32, units="physical", mode="P", perm_seed=995100,
    )
    assert r_l0["loop0_safe"] is False and r_l0["all_safe"] is False
    assert r_l0["loss"] == pytest.approx(float(L_FAIL), abs=1e-12)

    r_c1 = _rollout_stitch_pair(
        b0, st0, comp,
        _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="index", chan_idx=pub_c1, fail_ticks={2}),
        n_loops=4, steps=32, units="physical", mode="P", perm_seed=995100,
    )
    assert r_c1["companions_safe"] is False and r_c1["all_safe"] is False and r_c1["n_companions_safe"] == 2
    assert r_c1["loss"] == pytest.approx(float(L_FAIL), abs=1e-12)

    # B) `scripts/eval_siso_dev.py::_rollout_unit`
    loss_s, safe_s = _rollout_dev_siso_unit(
        b0, st0,
        _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="first", fail_ticks={2}),
        steps=32, units="physical", unpaired=False, mode="public",
    )
    assert safe_s is False and loss_s == pytest.approx(float(L_FAIL), abs=1e-12)

    # C) `scripts/eval_invariance_adaptation.py::_rollout_episode`
    b_inv, _ = _build_dev_inv_pair("real_slower_valve", 0, 992100, pre_steps=12, steps=20, device="cpu")
    pre_inv = _make_dev_inv_pre(b_inv, pre_steps=12, amp=0.50, pulse_ticks=3)
    res_inv = _rollout_dev_inv_episode(
        b_inv,
        _NonFinitePulseController(bad_value=bad_val, unit_idx=0, chan_selector="active"),
        pre_actions_sim=pre_inv,
        steps=20,
        mode="public",
        variant=PROBE_A_VARIANTS[0],
    )
    assert res_inv["safe"] is False and res_inv["loss"] == pytest.approx(float(L_FAIL), abs=1e-12)


# ==============================================================================
# 8. Normal Finite Controller Bit-Exact Invariance & Locked Refs Parity
# ==============================================================================
def test_finite_controllers_bit_exact_invariance_and_locked_refs_match() -> None:
    # A) SISO finite wave controller matches H5 PublicRunner bit-for-bit
    g = build_siso_1x1_units(n_per_cat=1)[0][0]
    ctl_w = _FiniteWaveController(amp=0.35)
    h5_w = PublicRunner(units="physical").run(g.batch, ctl_w, steps=160)
    v2_w_l, v2_w_s = _rollout_siso_group(g, ctl_w, mode="public", steps=160)
    assert v2_w_s == [True, True, True, True]
    assert v2_w_l == pytest.approx(h5_w.unit_losses.tolist(), abs=1e-12)

    # B) Wired finite wave controller matches H5 PublicRunner bit-for-bit
    wb, _ = build_wired_cascade_12x5_batch(n_units=4, steps=120)
    h5_wb = PublicRunner(units="physical").run(wb, ctl_w, steps=120)
    v2_wb = _rollout_wired_cascade_v2(wb, ctl_w, mode="public", steps=120)
    assert v2_wb["safe"] == [True, True, True, True]
    assert v2_wb["losses"] == pytest.approx(h5_wb.unit_losses.tolist(), abs=1e-12)

    # C) Finite out-of-range actions (e.g., +/- 3.0) are clamped cleanly and NEVER falsely flagged
    ctl_big = _FiniteWaveController(amp=3.0)
    ctl_clamped = _FiniteWaveController(amp=3.0)
    orig_act = ctl_clamped.act
    ctl_clamped.act = lambda obs: orig_act(obs).clamp(-1.0, 1.0)  # type: ignore[method-assign]
    l_big, s_big = _rollout_siso_group(g, ctl_big, mode="public", steps=100)
    l_clm, s_clm = _rollout_siso_group(g, ctl_clamped, mode="public", steps=100)
    assert s_big == [True, True, True, True] == s_clm
    assert l_big == l_clm  # bit-exact!

    # D) Bit-exact Hold invariance (`mode="public"` == `mode="hold"`) across all 4 Bench v2 paths
    #    + locked `bench_v2_refs.json` parity (`0.0` score, `100.0%` safe, cross-arch <= 1e-4)
    refs = load_bench_v2_refs()
    rep_siso_h = evaluate_siso_1x1(None, mode="hold", device="cpu", refs_track=refs["tracks"]["siso-1x1"])
    rep_siso_p = evaluate_siso_1x1(Hold(), mode="public", device="cpu", refs_track=refs["tracks"]["siso-1x1"])
    assert rep_siso_p["bench_score"] == 0.0
    assert rep_siso_p["safe_pct"] == 100.0
    assert rep_siso_p["per_unit_loss"] == rep_siso_h["per_unit_loss"]
    assert rep_siso_p["per_unit_loss"] == pytest.approx(refs["tracks"]["siso-1x1"]["hold_losses"], abs=1e-4)

    w_h = _rollout_wired_cascade_v2(wb, None, mode="hold", steps=48)
    w_p = _rollout_wired_cascade_v2(wb, Hold(), mode="public", steps=48)
    assert w_p["losses"] == w_h["losses"] and w_p["safe"] == w_h["safe"]

    bnd, _ = build_scale_invariance_n48_cases(n_targets=2, n_companions=3, steps=48, device="cpu")
    sc_h = _rollout_scale_batch(bnd.b48, None, regime="P", mode="hold", steps=48)
    sc_p = _rollout_scale_batch(bnd.b48, Hold(), regime="P", mode="public", steps=48)
    assert sc_p["loop0_losses"] == sc_h["loop0_losses"] and sc_p["all_safe"] == sc_h["all_safe"]

    pa_b, _, _ = build_invariance_adaptation_cases(n_units=2, pre_steps=12, steps=24, device="cpu")
    pre_a = _make_balanced_doublet_prehistory(pa_b, pre_steps=12, amp=0.50, pulse_ticks=3)
    ia_h = _rollout_inv_adapt_batch(pa_b, None, pre_actions_sim=pre_a, steps=24, mode="hold")
    ia_p = _rollout_inv_adapt_batch(pa_b, Hold(), pre_actions_sim=pre_a, steps=24, mode="public")
    assert ia_p["losses"] == ia_h["losses"] and ia_p["safes"] == ia_h["safes"]
