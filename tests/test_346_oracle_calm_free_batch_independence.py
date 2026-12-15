"""Regression tests for Issue #346: strict per-unit batch independence in calm free response & teacher oracle."""
from __future__ import annotations

import time
import torch

import hflash
from aio.m2_env import AdaptiveCausalOracleM2, _slice_sim_state_m2, fast_calm_free_response_linear
from hflash.control.oracle import (
    ExactLinearNow,
    _calm_input_sequences,
    calm_free_response_linear,
    compute_phi,
)
from hflash.control.sidecar import TeacherSidecar


def _pub_gain_sign(obs: dict[str, torch.Tensor]) -> torch.Tensor:
    g = obs["gain_sign"].float()
    return torch.where(g.abs() > 0.5, g.sign(), torch.ones_like(g))


def test_346_verbatim_turndown_cold_solo_swapped_and_peer_independence():
    """Exact #346 reproducer (k=2): unit 126 and unit 103 must be bit-exact invariant to peer moves, batching, and order."""
    torch.set_num_threads(1)
    b_all = hflash.build(n=192, dims=(12, 5, 2, 2), family="turndown", seed=56844997, device="cpu", faults=0.0)
    b_pair = b_all.select_units(torch.tensor([126, 103]))
    b_swap = b_all.select_units(torch.tensor([103, 126]))
    b_solo0 = b_all.select_units(torch.tensor([126]))
    b_solo1 = b_all.select_units(torch.tensor([103]))
    b_dup0 = b_all.select_units(torch.tensor([126, 126]))

    def _run_pair(batch, cmd_rows, focal_idx: int):
        s = hflash.reset(batch)
        cmd = torch.stack(cmd_rows, dim=0)
        for t in range(2):
            s, _ = hflash.step(batch, s, cmd, t)
        assert not (s.tripped | s.fail).any()
        obs = hflash.observe(batch, s, 2, units="normalized")
        g = _pub_gain_sign(obs)
        q = AdaptiveCausalOracleM2()
        q.reset(batch)
        a, p = q.query(batch, s, 2, g, obs["mv_mask"].float())
        yf = q._bucket_free[0]["yf"][focal_idx].clone()
        return yf, (a * g)[focal_idx].clone(), p[focal_idx].clone()

    c_neg = torch.full((5,), -1.0)
    c_zero = torch.zeros((5,))

    # Unit 126 (ratio=0.18037 < 0.25) across: peer=0, peer=-1 (ratio=0.2756 > 0.25), solo, dup, swapped
    u126_p0 = _run_pair(b_pair, [c_neg, c_zero], 0)
    u126_pn = _run_pair(b_pair, [c_neg, c_neg], 0)
    u126_solo = _run_pair(b_solo0, [c_neg], 0)
    u126_dup = _run_pair(b_dup0, [c_neg, c_neg], 0)
    u126_swap = _run_pair(b_swap, [c_neg, c_neg], 1)

    for tag, cand in (("peer=-1", u126_pn), ("solo", u126_solo), ("dup", u126_dup), ("swapped", u126_swap)):
        for name, a0, a1 in zip(("free", "action", "plan"), u126_p0, cand):
            diff = float((a0 - a1).abs().max().item())
            assert diff == 0.0, f"Unit 126 {name} drifted under {tag}: max_diff={diff}"
    # 5th MV remains positive (+0.60350), never flipped to -0.81228 by peer 103
    assert float(u126_pn[1][4].item()) > 0.55

    # Unit 103 (when peer=-1 crosses 25% warp threshold -> exact step fallback) must ALSO match solo bit-for-bit!
    u103_joint = _run_pair(b_pair, [c_neg, c_neg], 1)
    u103_solo = _run_pair(b_solo1, [c_neg], 0)
    u103_swap = _run_pair(b_swap, [c_neg, c_neg], 0)
    for tag, cand in (("solo", u103_solo), ("swapped", u103_swap)):
        for name, a0, a1 in zip(("free", "action", "plan"), u103_joint, cand):
            diff = float((a0 - a1).abs().max().item())
            assert diff == 0.0, f"Unit 103 {name} drifted under {tag}: max_diff={diff}"


def test_346_warm_recurrent_periodic_refresh_and_sidecar_exact_independence():
    """Exact #346 comment 1 reproducer (warm=True k=0..16 periodic refresh) + OracleSidecar & ExactLinearNow."""
    torch.set_num_threads(1)
    b = hflash.build(n=192, dims=(12, 5, 2, 2), family="turndown", seed=56844997, device="cpu", faults=0.0)
    b = b.select_units(torch.tensor([126, 103]))

    def _series(peer: float, warm: bool):
        s = hflash.reset(b)
        q = AdaptiveCausalOracleM2()
        q.reset(b)
        k0 = 16 if warm else 2
        past = []
        for k in range(k0 + 1):
            if warm or k == k0:
                o = hflash.observe(b, s, k, units="normalized")
                g = _pub_gain_sign(o)
                a, p = q.query(b, s, k, g, o["mv_mask"].float())
                past.append((a * g)[0].clone())
            if k < k0:
                cmd = torch.zeros((2, 5))
                if k >= k0 - 2:
                    cmd[0] = -1.0
                    cmd[1] = peer
                s, _ = hflash.step(b, s, cmd, k)
                assert not (s.tripped | s.fail).any()
        return s, torch.stack(past), q._bucket_free[0]["yf"][0].clone(), p[0].clone()

    for warm in (True, False):
        s0, act0, yf0, pl0 = _series(0.0, warm)
        s1, act1, yf1, pl1 = _series(-1.0, warm)
        assert float((act0 - act1).abs().max().item()) == 0.0, f"warm={warm} action diff != 0"
        assert float((yf0 - yf1).abs().max().item()) == 0.0, f"warm={warm} free-cache diff != 0"
        assert float((pl0 - pl1).abs().max().item()) == 0.0, f"warm={warm} plan diff != 0"

    # Also verify OracleSidecar & ExactLinearNow on the exact k=2 mixed-warp state!
    s_mix = hflash.reset(b)
    for t in range(2):
        s_mix, _ = hflash.step(b, s_mix, torch.full((2, 5), -1.0), t)
    s_p0 = hflash.reset(b)
    for t in range(2):
        cmd = torch.zeros((2, 5))
        cmd[0] = -1.0
        s_p0, _ = hflash.step(b, s_p0, cmd, t)

    sc = TeacherSidecar(b, horizon=80)
    yf_sc_mix = sc.free_response(s_mix, 2, horizon=80)[0]
    yf_sc_p0 = sc.free_response(s_p0, 2, horizon=80)[0]
    assert float((yf_sc_mix - yf_sc_p0).abs().max().item()) == 0.0

    ex = ExactLinearNow(horizon=80)
    fz = b.freeze_at(2)
    yf_ex_mix = ex._calm_free_response(fz, s_mix, 2, 80)[0]
    yf_ex_p0 = ex._calm_free_response(fz, s_p0, 2, 80)[0]
    assert float((yf_ex_mix - yf_ex_p0).abs().max().item()) == 0.0


def test_346_calm_input_and_integrator_and_pole_branches_per_row_independent():
    """Verify du_need, moving stiction, unstable poles, and integrating/LEV_STOP branches never cross-talk across units."""
    torch.set_num_threads(1)
    base = hflash.build(n=4, dims=(12, 5, 2, 2), family="standard_v2", seed=34601, device="cpu", faults=0.0)
    b2 = base.select_units(torch.tensor([0, 0]))
    st_base = hflash.reset(b2)
    for t in range(3):
        st_base, _ = hflash.step(b2, st_base, torch.full((2, 5), 0.4), t)

    def _check_unit0_invariant(b_mod, st_mod, label: str, H: int = 40):
        fz_m = b_mod.freeze_at(3)
        fz_0 = b_mod.select_units(torch.tensor([0])).freeze_at(3)
        st_0 = _slice_sim_state_m2(st_mod, torch.tensor([0]))

        xv_m, d_m, w_m, _ = _calm_input_sequences(fz_m, st_mod, 3, H)
        xv_0, d_0, w_0, _ = _calm_input_sequences(fz_0, st_0, 3, H)
        assert float((xv_m[0] - xv_0[0]).abs().max().item()) == 0.0, f"{label}: xv_seq cross-talk"
        assert float((w_m[0] - w_0[0]).abs().max().item()) == 0.0, f"{label}: w_seq cross-talk"

        ex_m = ExactLinearNow(horizon=H)
        ex_0 = ExactLinearNow(horizon=H)
        yf_m = fast_calm_free_response_linear(fz_m, st_mod, 3, H, ex_m)
        yf_0 = fast_calm_free_response_linear(fz_0, st_0, 3, H, ex_0)
        assert float((yf_m[0] - yf_0[0]).abs().max().item()) == 0.0, f"{label}: calm_free cross-talk"

    # 1. Peer 1 has nonzero du_need (u outside [ulo, uhi]), unit 0 inside limits
    st_du = st_base.clone()
    st_du.u[1, 0] = -0.35
    _check_unit0_invariant(b2, st_du, "mixed_du_need")

    # 2. Peer 1 has active moving stiction (fs > 0 & ua != u_tgt), unit 0 static stiction (fs > 0 & ua == u_tgt)
    b_st = b2.select_units(torch.tensor([0, 1]))
    fs_a, fs_b, _ = b_st.lay["fs"]
    fd_a, fd_b, _ = b_st.lay["fd"]
    b_st.P[:, :, fs_a:fs_b].fill_(0.05)
    b_st.P[:, :, fd_a:fd_b].fill_(0.02)
    st_ms = st_base.clone()
    st_ms.ua[0] = st_ms.u[0]
    st_ms.ua[1] = (st_ms.u[1] + 0.30).clamp(0.0, 1.0)
    _check_unit0_invariant(b_st, st_ms, "mixed_moving_stiction")

    # 3. Peer 1 has an unstable pole (p1r > 0 -> r_lam > 1.0001), unit 0 stable
    b_pole = b2.select_units(torch.tensor([0, 1]))
    p1_a, p1_b, p1_s = b_pole.lay["p1r"]
    b_pole.P[1, :, p1_a:p1_b].reshape(-1, *p1_s)[:, 0, 0] = 0.05
    _check_unit0_invariant(b_pole, st_base, "mixed_unstable_pole")

    # 4. Unit 0 has pure integrator (lam=0), peer 1 has damped/unstable/LEV_STOP-clamping integrator
    b_ig = b2.select_units(torch.tensor([0, 1]))
    b_ig.c["integ"][:, 0] = 1.0
    b_ig.c["tint"][:, 0] = 10.0
    b_ig.c["lam"][0, 0] = 0.0
    b_ig.c["lam"][1, 0] = 0.08  # a_v = 1.008 > 1.0001 forces exact loop on peer 1 only!
    st_ig = st_base.clone()
    st_ig.v[1, 0] = 55.0  # also hits LEV_STOP clamp on peer 1
    _check_unit0_invariant(b_ig, st_ig, "mixed_integrator_loop_and_lev_stop")


def test_346_mixed_horizons_and_no_redundant_slow_reentry():
    """Verify mixed-horizon buckets stay independent AND all-slow batches do not double-call calm_free_response_linear."""
    torch.set_num_threads(1)
    b_all = hflash.build(n=192, dims=(12, 5, 2, 2), family="turndown", seed=56844997, device="cpu", faults=0.0)
    # Pick unit 126 (H=80) plus a different-horizon peer if available (else still test multi-unit bucket)
    b_mix = b_all.select_units(torch.tensor([126, 0, 103]))
    s_mix = hflash.reset(b_mix)
    cmd = torch.zeros((3, 5))
    cmd[0] = -1.0
    cmd[2] = -1.0
    for t in range(2):
        s_mix, _ = hflash.step(b_mix, s_mix, cmd, t)
    o_mix = hflash.observe(b_mix, s_mix, 2, units="normalized")
    g_mix = _pub_gain_sign(o_mix)
    q_mix = AdaptiveCausalOracleM2()
    q_mix.reset(b_mix)
    a_mix, p_mix = q_mix.query(b_mix, s_mix, 2, g_mix, o_mix["mv_mask"].float())

    b_solo = b_all.select_units(torch.tensor([126]))
    s_solo = hflash.reset(b_solo)
    for t in range(2):
        s_solo, _ = hflash.step(b_solo, s_solo, torch.full((1, 5), -1.0), t)
    o_solo = hflash.observe(b_solo, s_solo, 2, units="normalized")
    g_solo = _pub_gain_sign(o_solo)
    q_solo = AdaptiveCausalOracleM2()
    q_solo.reset(b_solo)
    a_solo, p_solo = q_solo.query(b_solo, s_solo, 2, g_solo, o_solo["mv_mask"].float())

    assert float(((a_mix * g_mix)[0] - (a_solo * g_solo)[0]).abs().max().item()) == 0.0
    assert float((p_mix[0] - p_solo[0]).abs().max().item()) == 0.0

    # All-slow batch (unit 103 alone with ratio=0.2756 > 0.25) must call calm_free_response_linear ONCE, not twice!
    import aio.m2_env as m2e

    b_slow = b_all.select_units(torch.tensor([103]))
    s_slow = hflash.reset(b_slow)
    for t in range(2):
        s_slow, _ = hflash.step(b_slow, s_slow, torch.full((1, 5), -1.0), t)
    fz_slow = b_slow.freeze_at(2)
    orig_fn = m2e.calm_free_response_linear
    calls = {"n": 0}

    def _counted(*args, **kwargs):
        calls["n"] += 1
        return orig_fn(*args, **kwargs)

    m2e.calm_free_response_linear = _counted
    try:
        ex = ExactLinearNow(horizon=80)
        y_slow = fast_calm_free_response_linear(fz_slow, s_slow, 2, 80, ex)
        assert y_slow.shape == (1, 80, 12) and torch.isfinite(y_slow).all()
        assert calls["n"] == 1, f"Expected single calm_free_response_linear probe on all-slow batch, got {calls['n']}"
    finally:
        m2e.calm_free_response_linear = orig_fn


def test_346_comment2_stiction_boundary_no_premature_early_exit():
    """Exact #346 comment 2 boundary case: remaining ua change < 1e-7 still crosses stiction at step 17."""
    from types import SimpleNamespace as NS

    torch.set_num_threads(1)

    def _run(other_ua: float):
        one = torch.ones(2, 1)
        fs = one * (2.0**-5 - 2.0**-24)
        fd = one * (2.0**-6)
        c = dict(aa=one / 2.0, mvm=one, slew=one / 2.0)
        p = dict(fs=fs, fd=fd, gam=one)
        f = NS(
            n=2,
            nmv=1,
            ndq=0,
            c=c,
            dtype=one.dtype,
            device=one.device,
            faults=None,
            params=lambda *_: p,
            task=lambda *_: dict(ulo=one * 0.0, uhi=one),
        )
        ua = torch.tensor([[0.5 - 2.0**-8], [other_ua]])
        s = NS(u=one / 2.0, ua=ua, xv=one * (0.5 - 2.0**-5), d=one[:, :0])
        x, _, _, _ = _calm_input_sequences(f, s, 0, 80)
        y = s.xv.clone()
        a = ua.clone()
        tape = []
        for _ in range(80):
            a = a * 0.5 + s.u * 0.5
            dl = a - y
            y = torch.where(dl.abs() > fs, a - dl.sign() * fd, y).clamp(0.0, 1.0)
            tape.append(y)
        exact = torch.stack(tape, dim=1)
        return x[0, :, 0], exact[0, :, 0]

    short, ex_a = _run(0.5)
    long, ex_b = _run(0.25)
    assert torch.equal(ex_a, ex_b)
    assert torch.equal(short, ex_a), f"peer=0.5 drifted from exact: max_diff={float((short - ex_a).abs().max())}"
    assert torch.equal(long, ex_b), f"peer=0.25 drifted from exact: max_diff={float((long - ex_b).abs().max())}"
    assert int((short != long).sum().item()) == 0
    assert float((short - long).abs().max().item()) == 0.0
    # Step index 15 (16th recursion) still stuck at 0.46875; step index 16 (17th recursion) jumps to ~0.484375!
    assert abs(float(short[15].item()) - 0.46875) < 1e-7
    assert abs(float(short[16].item()) - 0.484375) < 1e-6

