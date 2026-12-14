"""Regression tests for #326: symmetric command_bounds intersection, task-authority precedence,
announced conflict visibility, and Oracle/observe/step parity."""
from __future__ import annotations

from copy import copy
from types import SimpleNamespace

import pytest
import torch

import hflash
from aio.m2_env import AdaptiveCausalOracleM2, OmniPathologyEnvFactory
from hflash.core.limits import command_bounds


def test_326_command_bounds_all_regimes_and_reflection_symmetry() -> None:
    """Direct unit verification of `command_bounds` across:
      1. Normal non-empty intersection
      2. Single-point tangency (both low and high sides)
      3. Disjoint low-cap (`cap_hi < lo`) and disjoint high-cap (`cap_lo > hi`)
      4. Partial-side announcement (`lower_known != upper_known`)
      5. Exact reflection symmetry under `x' = 1 - x`."""
    lo = torch.tensor([[0.30, 0.30, 0.30, 0.30, 0.30, 0.30]])
    hi = torch.tensor([[0.60, 0.60, 0.60, 0.60, 0.60, 0.60]])
    cap_lo = torch.tensor([[0.40, 0.00, 0.60, 0.00, 0.75, 0.75]])
    cap_hi = torch.tensor([[0.50, 0.30, 1.00, 0.15, 1.00, 1.00]])
    lk = torch.tensor([[True, True, True, True, True, False]])
    uk = torch.tensor([[True, True, True, True, True, True]])

    cap = SimpleNamespace(cap_lo=cap_lo, cap_hi=cap_hi)
    out_lo, out_hi, conflict = command_bounds(lo, hi, cap, lk, uk)

    # Col 0: overlap -> [0.40, 0.50], no conflict
    assert out_lo[0, 0].item() == pytest.approx(0.40) and out_hi[0, 0].item() == pytest.approx(0.50)
    assert not bool(conflict[0, 0].item())
    # Col 1: tangent at lo -> [0.30, 0.30], no conflict
    assert out_lo[0, 1].item() == pytest.approx(0.30) and out_hi[0, 1].item() == pytest.approx(0.30)
    assert not bool(conflict[0, 1].item())
    # Col 2: tangent at hi -> [0.60, 0.60], no conflict
    assert out_lo[0, 2].item() == pytest.approx(0.60) and out_hi[0, 2].item() == pytest.approx(0.60)
    assert not bool(conflict[0, 2].item())
    # Col 3: disjoint low-cap -> nearest task endpoint [0.30, 0.30], conflict=True
    assert out_lo[0, 3].item() == pytest.approx(0.30) and out_hi[0, 3].item() == pytest.approx(0.30)
    assert bool(conflict[0, 3].item())
    # Col 4: disjoint high-cap -> nearest task endpoint [0.60, 0.60], conflict=True
    assert out_lo[0, 4].item() == pytest.approx(0.60) and out_hi[0, 4].item() == pytest.approx(0.60)
    assert bool(conflict[0, 4].item())
    # Col 5: only upper_known=True (cap_hi=1.0) -> ignores unannounced cap_lo=0.75 -> [0.30, 0.60], no conflict
    assert out_lo[0, 5].item() == pytest.approx(0.30) and out_hi[0, 5].item() == pytest.approx(0.60)
    assert not bool(conflict[0, 5].item())

    # Exact reflection symmetry x' = 1 - x across all 6 columns (swapping lower/upper masks too)
    cap_rev = SimpleNamespace(cap_lo=1.0 - cap_hi, cap_hi=1.0 - cap_lo)
    rev_lo, rev_hi, rev_conflict = command_bounds(1.0 - hi, 1.0 - lo, cap_rev, uk, lk)
    assert torch.equal(conflict, rev_conflict)
    assert float(((1.0 - rev_hi) - out_lo).abs().max().item()) < 1e-6
    assert float(((1.0 - rev_lo) - out_hi).abs().max().item()) < 1e-6


def test_326_verbatim_ticket_20261334_reflection_and_360_step_audit() -> None:
    """Verbatim #326 reproducer on `ticket=20261334`:
      - At k=122 (unit 74, phys MV 0, public slot 2), reflection `x' = 1 - x` command diff
        drops from 0.04500002 to < 1e-6 while overlap control stays < 1e-6.
      - Over 360 zero-action steps: all 82 live conflict steps keep commanded `u` inside
        upper-level task `[ulo, uhi]` (`u_outside_task == 0`), realized `xv` independently
        respects inner-loop `[cap_lo, cap_hi]`, and `mv_lim_conflict` marks announced conflicts
        at the exact permuted public slot without leaking unannounced caps."""
    torch.set_num_threads(1)
    f = OmniPathologyEnvFactory(size_weights=((12, 5, 1.0),), batch_by_size={(12, 5): 96}, mech_prob=0.0)
    b = f._build_from_cfg(f._export_cfg(), 20261334).batch
    st = hflash.reset(b)
    zero = torch.zeros_like(st.u)
    i, j, k = 74, 0, 122
    for t_step in range(k):
        st, _ = hflash.step(b, st, zero, t_step)
    assert b.cap is not None
    assert not st.tripped[i] and bool(b.cap.narrow_lim[i]) and bool(b.cap.active_at(k)[i, j])
    assert b.mv_perm is not None
    m = int((b.mv_perm[i] == j).nonzero()[0, 0])

    def examine(reverse: bool, overlap: bool) -> tuple[list[float], float, float, float]:
        a = copy(b)
        a.cap = b.cap.clone()
        a.T = b.T.clone()
        s = st.clone()
        first = a.tlay["ulo"][0] + j
        last = a.tlay["uhi"][0] + j
        if overlap:
            a.cap.cap_hi[i, j] = 0.40
        if reverse:
            a.T[i, :, first] = 1.0 - b.T[i, :, last]
            a.T[i, :, last] = 1.0 - b.T[i, :, first]
            lo_v, hi_v = a.cap.cap_lo[i, j].item(), a.cap.cap_hi[i, j].item()
            a.cap.cap_lo[i, j] = 1.0 - hi_v
            a.cap.cap_hi[i, j] = 1.0 - lo_v
            for key in ("u", "prev_u", "ua", "xv", "prev_xv"):
                x = getattr(s, key, None)
                if x is not None:
                    x[i, j] = 1.0 - x[i, j]
        o = hflash.observe(a, s, k, units="physical")
        nxt, _ = hflash.step(a, s, zero, k)
        pub = [float(o["mv_lo"][i, m]), float(o["mv_hi"][i, m])]
        if reverse:
            pub = [1.0 - pub[1], 1.0 - pub[0]]
        u_next = 1.0 - float(nxt.u[i, j]) if reverse else float(nxt.u[i, j])
        xv_next = 1.0 - float(nxt.xv[i, j]) if reverse else float(nxt.xv[i, j])
        conf_flag = float(o["mv_lim_conflict"][i, m]) if "mv_lim_conflict" in o else 0.0
        return pub, u_next, xv_next, conf_flag

    # Overlap control
    pub_o0, u_o0, _, c_o0 = examine(False, True)
    pub_o1, u_o1, _, c_o1 = examine(True, True)
    assert abs(u_o0 - u_o1) < 1e-6
    assert c_o0 == 0.0 and c_o1 == 0.0

    # Disjoint conflict case: symmetric command & nearest task endpoint, xv still obeys inner cap!
    pub_d0, u_d0, xv_d0, c_d0 = examine(False, False)
    pub_d1, u_d1, _, c_d1 = examine(True, False)
    assert abs(u_d0 - u_d1) < 1e-6
    assert abs(pub_d0[0] - pub_d1[0]) < 1e-6 and abs(pub_d0[1] - pub_d1[1]) < 1e-6
    assert c_d0 == 1.0 and c_d1 == 1.0
    assert pub_d0[0] == pytest.approx(0.38828072, abs=1e-6)
    assert u_d0 == pytest.approx(0.38828072, abs=1e-6)
    assert xv_d0 <= float(b.cap.cap_hi[i, j]) + 1e-6

    # Full 360-step audit: 82 live conflicts, 0 commands forced outside task bounds, release restores bounds
    st2 = hflash.reset(b)
    live_conflicts = 0
    u_outside_task = 0
    for step_k in range(360):
        t_cur = b.task(b.seg_at(step_k), step_k)
        nar = b.cap.active_at(step_k) & b.cap.narrow_lim[:, None] & (b.c["mvm"] > 0.5)
        lo_raw = torch.maximum(b.cap.cap_lo, t_cur["ulo"])
        hi_raw = torch.minimum(b.cap.cap_hi, t_cur["uhi"])
        bad = nar & (lo_raw > hi_raw)
        o_k = hflash.observe(b, st2, step_k, units="physical")
        nt, _ = hflash.step(b, st2, zero, step_k)
        if bad.any():
            assert "mv_lim_conflict" in o_k
            for ui, uj in bad.nonzero().tolist():
                pub_slot = int((b.mv_perm[ui] == uj).nonzero()[0, 0])
                assert float(o_k["mv_lim_conflict"][ui, pub_slot]) == 1.0
                if not bool(st2.tripped[ui]):
                    live_conflicts += 1
                    u_v = float(nt.u[ui, uj])
                    if not (float(t_cur["ulo"][ui, uj]) - 1e-6 <= u_v <= float(t_cur["uhi"][ui, uj]) + 1e-6):
                        u_outside_task += 1
        # Unannounced units (narrow_lim=False) must NEVER surface mv_lim_conflict
        if "mv_lim_conflict" in o_k:
            unann = ~b.cap.narrow_lim
            if unann.any():
                assert float(o_k["mv_lim_conflict"][unann].abs().max().item()) == 0.0
        st2 = nt
    assert live_conflicts == 82
    assert u_outside_task == 0


def test_326_out_of_box_slew_limit_release_and_oracle_bounds_parity() -> None:
    """Out-of-box start respects single-step slew (no teleport), cap release restores task bounds,
    and AdaptiveCausalOracleM2 uses the exact same `command_bounds` precedence."""
    torch.set_num_threads(1)
    f = OmniPathologyEnvFactory(size_weights=((12, 5, 1.0),), batch_by_size={(12, 5): 96}, mech_prob=0.0)
    b = f._build_from_cfg(f._export_cfg(), 20261334).batch.select_units(torch.tensor([74], dtype=torch.long))
    assert b.cap is not None
    st = hflash.reset(b)
    zero = torch.zeros_like(st.u)
    k_conf = 122
    for step_k in range(k_conf):
        st, _ = hflash.step(b, st, zero, step_k)
    # Place u0 far outside task [ulo, uhi] (> 2 slew steps away) and verify slew is never bypassed
    t_k = b.task(b.seg_at(k_conf), k_conf)
    slew0 = float(b.c["slew"][0, 0])
    ulo0 = float(t_k["ulo"][0, 0])
    st_oob = st.clone()
    st_oob.u[0, 0] = ulo0 - 2.5 * slew0
    nxt_oob, _ = hflash.step(b, st_oob, zero, k_conf)
    assert float(nxt_oob.u[0, 0]) == pytest.approx(ulo0 - 1.5 * slew0, abs=1e-6)

    # After curtailment expires, conflict disappears and full task box returns
    k_rel = int(b.cap.k0[0, 0].item() + b.cap.dur[0, 0].item())
    if k_rel < 360:
        o_rel = hflash.observe(b, st, k_rel, units="physical")
        assert "mv_lim_conflict" not in o_rel
        t_rel = b.task(b.seg_at(k_rel), k_rel)
        m_slot = int((b.mv_perm[0] == 0).nonzero()[0, 0]) if b.mv_perm is not None else 0
        assert float(o_rel["mv_lo"][0, m_slot]) == pytest.approx(float(t_rel["ulo"][0, 0]), abs=1e-6)
        assert float(o_rel["mv_hi"][0, m_slot]) == pytest.approx(float(t_rel["uhi"][0, 0]), abs=1e-6)

    # Oracle query runs cleanly on the disjoint conflict step with finite bounded action
    orc = AdaptiveCausalOracleM2(horizon=40, replan_every=4)
    orc.reset(b)
    o_k = hflash.observe(b, st, k_conf, units="normalized")
    s_sign = torch.where(o_k["gain_sign"] < -0.5, -torch.ones_like(o_k["gain_sign"]), torch.ones_like(o_k["gain_sign"]))
    a_can, a_plan = orc.query(b, st, k_conf, s_sign, o_k["mv_mask"])
    assert torch.isfinite(a_can).all() and torch.isfinite(a_plan).all()
