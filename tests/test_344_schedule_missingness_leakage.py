"""Regression tests for Issue #344: absent-measurement causality in `aio/schedule_falsify.py`.

Verifies that:
  1. Verbatim #344 two-point absent noise perturbation causes 0.0 diff across all obs, actions, and costs.
  2. Full 2x3x2 missingness counterfactual matrix (redraw all `~present` noise + poison all `~present`
     with `np.nan` across forced-zero & closed-loop M.3 control and `no_notice / lead_48 / cancelled`)
     yields bit-exact identical public obs, controller belief cache, actions, and total cost.
  3. All 6 positive-control runs (perturbing actually-observed step-7 zone CV 2) first differ at step 7
     and produce nonzero action deltas.
  4. Takeover step k=0 never leaks absent pre-takeover step `t = -1` and exposes accurate
     `cv_prev_valid`, `cv_last_valid_span`, and causal `cv_age`.
  5. `hflash.protocol.obs.apply_permutation` permutes `cv_prev_valid` and `cv_last_valid_span` along CV rows.
"""
from __future__ import annotations

import numpy as np
import torch

from aio import schedule_falsify as sf
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.protocol.obs import apply_permutation, build_obs


def _make_tiny_sched_net(seed: int = 3429) -> AIOM3Net:
    torch.manual_seed(seed)
    net = AIOM3Net(
        d=32,
        n_layers=1,
        n_heads=4,
        d_pair=8,
        n_plan_iters=1,
        window=16,
        lags=(1, 2, 4),
        max_lag=4,
        use_belief=True,
        use_schedule=True,
    ).eval()
    with torch.no_grad():
        net.schedule_enc.out_proj.weight.normal_(0.0, 0.20)
    return net


def test_344_verbatim_two_point_absent_noise_zero_leak():
    """Exact #344 reproducer: perturbing absent (t+7, cv0) and (t+6, cv2) yields zero obs/action diffs."""
    torch.set_num_threads(1)
    net = _make_tiny_sched_net(3429)
    base_make = sf.build_schedule_twin_orders

    def trace(delta: float, clamp: bool):
        def perturb(**kw):
            d = base_make(**kw)
            t = sf.PAST_STEPS
            assert not d.present[0, t + 7, 0] and not d.present[0, t + 6, 2]
            d.noise[0, t + 7, 0] += delta
            d.noise[0, t + 6, 2] += delta
            return d

        rec = []

        class Agent(AIOM3Controller):
            def act(self, obs):
                a = super().act(obs)
                rec.append({**{k: v.clone() for k, v in obs.items()}, "a": a.clone()})
                return torch.zeros_like(a) if clamp else a

        try:
            sf.build_schedule_twin_orders = perturb
            sf.run_schedule_notice_falsification(
                lambda: Agent(net, device=torch.device("cpu"), amp=False),
                family="reverse",
                n_pairs=2,
                seed=34201,
                dt_s=2.5,
                horizon=16,
                modes=("no_notice",),
            )
            return rec
        finally:
            sf.build_schedule_twin_orders = base_make

    for clamp in (True, False):
        r0, r1 = trace(0.0, clamp), trace(0.032, clamp)
        assert len(r0) == len(r1) == 16
        for t, (x, y) in enumerate(zip(r0, r1)):
            for k in x:
                assert torch.equal(x[k], y[k]), f"clamp={clamp} step={t} key={k} leaked absent noise!"


def test_344_full_missingness_matrix_nan_poison_and_positive_controls():
    """Verify all 12 absent-noise/NaN runs have 0 leak (obs, belief, act, cost) and all 6 positive controls respond at step 7."""
    torch.set_num_threads(1)
    net = _make_tiny_sched_net(3429)
    rep = sf.run_schedule_missingness_falsification(
        lambda: AIOM3Controller(net, device=torch.device("cpu"), amp=False),
        family="reverse",
        n_pairs=2,
        seed=34201,
        dt_s=2.5,
        horizon=96,
        modes=("no_notice", "lead_48", "cancelled"),
        noise_sigma=0.032,
        perturb_seed=51701,
    )
    assert rep["gates"]["redraw_absent_zero_leak"] is True
    assert rep["gates"]["nan_absent_zero_leak"] is True
    assert rep["gates"]["positive_control_sensitive"] is True
    assert rep["gates"]["all_passed"] is True
    assert len(rep["cases"]) == 6
    for tag, entry in rep["cases"].items():
        for kind in ("redraw_absent", "nan_absent"):
            c = entry[kind]
            assert c["all_finite"] is True, f"{tag}/{kind} non-finite"
            assert c["max_obs_diff"] == 0.0, f"{tag}/{kind} obs diff {c['max_obs_diff']}"
            assert c["max_act_diff"] == 0.0, f"{tag}/{kind} act diff {c['max_act_diff']}"
            assert c["max_cost_diff"] == 0.0, f"{tag}/{kind} cost diff {c['max_cost_diff']}"
            assert c["belief_equal"] is True, f"{tag}/{kind} belief cache differed"
        pos = entry["positive_control"]
        assert pos["first_diff_step"] == 7, f"{tag} positive control differed at {pos['first_diff_step']}"
        assert pos["max_obs_diff"] > 0.0 and pos["max_act_diff"] > 0.0, f"{tag} positive control had zero response"


def test_344_takeover_prefix_and_continuity_flags():
    """Takeover k=0 must use only observed pre-takeover samples and cleanly mark adjacent vs gap diffs."""
    torch.set_num_threads(1)
    net = _make_tiny_sched_net(3429)
    base = sf.build_schedule_twin_orders(family="reverse", n_pairs=1, seed=34201, dt_s=2.5)
    # Pre-takeover step t_idx = PAST_STEPS - 1 (t_grid = -1) is absent for zone CV 2
    assert not bool(base.present[0, sf.PAST_STEPS - 1, 2])
    assert bool(base.present[0, sf.PAST_STEPS, 2])
    assert bool(base.present[0, sf.PAST_STEPS - 7, 2])

    mod_noise = base.noise.copy()
    mod_noise[0, sf.PAST_STEPS - 1, 2] = np.nan
    mod_order = sf._clone_order_with_noise(base, mod_noise)

    def collect(ord_in):
        seen = []

        class Tap(AIOM3Controller):
            def act(self, obs):
                seen.append({k: v.clone() for k, v in obs.items()})
                return torch.zeros((obs["mv_mask"].shape[0], 2), dtype=torch.float32)

        sf.run_schedule_notice_falsification(
            lambda: Tap(net, device=torch.device("cpu"), amp=False),
            horizon=16,
            modes=("no_notice",),
            order=ord_in,
        )
        return seen

    s0 = collect(base)
    s1 = collect(mod_order)
    for t_i in range(16):
        for k in s0[t_i]:
            assert torch.equal(s0[t_i][k], s1[t_i][k]), f"pre-takeover absent step -1 leaked at k={t_i} key={k}"

    # At k=0: CV 0 & CV 1 had adjacent step -1 observed -> cv_prev_valid=1, span=1;
    # CV 2 was last seen at -7 -> cv_prev_valid=0, span=7, cv_prev == cv_value
    o0 = s0[0]
    assert float(o0["cv_prev_valid"][0, 0]) == 1.0 and float(o0["cv_last_valid_span"][0, 0]) == 1.0
    assert float(o0["cv_prev_valid"][0, 1]) == 1.0 and float(o0["cv_last_valid_span"][0, 1]) == 1.0
    assert float(o0["cv_prev_valid"][0, 2]) == 0.0 and float(o0["cv_last_valid_span"][0, 2]) == 7.0
    assert torch.equal(o0["cv_prev"][:, 2], o0["cv_value"][:, 2])

    # At k=7: CV 0 is absent -> cv_known=0, cv_prev_valid=0, cv_age=1; CV 2 arrives with span=7, cv_prev_valid=0
    o7 = s0[7]
    assert float(o7["cv_known"][0, 0]) == 0.0 and float(o7["cv_age"][0, 0]) == 1.0
    assert float(o7["cv_known"][0, 2]) == 1.0 and float(o7["cv_prev_valid"][0, 2]) == 0.0
    assert float(o7["cv_last_valid_span"][0, 2]) == 7.0 and float(o7["cv_age"][0, 2]) == 0.0

    # At k=8: CV 0 recovers after dropout at k=7 -> cv_known=1, cv_prev_valid=0, span=2, cv_prev == cv_value
    o8 = s0[8]
    assert float(o8["cv_known"][0, 0]) == 1.0 and float(o8["cv_prev_valid"][0, 0]) == 0.0
    assert float(o8["cv_last_valid_span"][0, 0]) == 2.0
    assert torch.equal(o8["cv_prev"][:, 0], o8["cv_value"][:, 0])


def test_344_apply_permutation_permutes_prev_continuity_keys():
    """Optional `cv_prev_valid` and `cv_last_valid_span` keys must permute with `row_perm`."""
    obs = build_obs(
        y=np.array([[0.1, 0.2, 0.3]], dtype=np.float32),
        prev_y=np.array([[0.0, 0.2, 0.3]], dtype=np.float32),
        target=np.zeros((1, 3), dtype=np.float32),
        prev_target=np.zeros((1, 3), dtype=np.float32),
        lo=np.full((1, 3), -1.0, dtype=np.float32),
        hi=np.full((1, 3), 1.0, dtype=np.float32),
        scale=np.ones((1, 3), dtype=np.float32),
        cv_mask=np.ones((1, 3), dtype=np.float32),
        cv_is_tracked=np.array([[1.0, 1.0, 0.0]], dtype=np.float32),
        cv_is_zone=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        cv_is_dv=np.zeros((1, 3), dtype=np.float32),
        cv_known=np.ones((1, 3), dtype=np.float32),
        cv_age=np.zeros((1, 3), dtype=np.float32),
        cv_priority=np.ones((1, 3), dtype=np.float32),
        u=np.zeros((1, 2), dtype=np.float32),
        prev_u=np.zeros((1, 2), dtype=np.float32),
        u_lo=-np.ones((1, 2), dtype=np.float32),
        u_hi=np.ones((1, 2), dtype=np.float32),
        slew=np.full((1, 2), 0.2, dtype=np.float32),
        mv_mask=np.ones((1, 2), dtype=np.float32),
        pairing=np.array([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], dtype=np.float32),
        gain_sign=np.ones((1, 2), dtype=np.float32),
        dt=np.array([1.0], dtype=np.float32),
    )
    obs["cv_prev_valid"] = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    obs["cv_last_valid_span"] = np.array([[1.0, 2.0, 7.0]], dtype=np.float32)
    p = apply_permutation(obs, row_perm=np.array([2, 0, 1]))
    assert np.allclose(p["cv_prev_valid"], [[0.0, 1.0, 0.0]])
    assert np.allclose(p["cv_last_valid_span"], [[7.0, 1.0, 2.0]])
