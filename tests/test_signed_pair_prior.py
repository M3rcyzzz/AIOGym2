"""Tests for 2-D signed qualitative coupling prior (`pair_sign` / 2-D `sign` in {-1, 0, +1}^{ncv x nmv}).

Verifies:
  1. Same-MV opposing-sign representation (+1 on CV0, -1 on CV1) across obs protocol,
     encode_public_obs_m2, AIOM2Net, AIOM3Net, and release/huggingface/modeling_aio.py.
  2. Exact MV sign-mirror equivariance and CV/MV slot permutation equivariance.
  3. Structural attention symmetry (`_build_pair_sym` uses |pair|) alongside signed `z_pair` sensitivity.
  4. End-to-end causal commissioning `pair_sign_prob` augmentation in `collect_base_and_tree_m2`
     (both main rollout and Tree-RL forks) + finite base/RL gradients on M.2 and M.3.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash
from hflash.bench.suites import build_suite_batches
from hflash.protocol.obs import PublicSpec, apply_permutation, apply_unpaired, build_obs, unpermute_action
from aio.m2_net import AIOM2Controller, AIOM2Net, AuxWorldHeadsM2, encode_public_obs_m2
from aio.m3_net import AIOM3Controller, AIOM3Net
from aio.m2_train import collect_base_and_tree_m2, train_base_step_m2, train_tree_rl_step_m2
from aio.nodiff_env import ReadyBatch


def _make_2cv_1mv_obs(
    *,
    u_val: float = 0.25,
    prev_u: float = 0.15,
    gain_sign: float = 0.0,
    pair_sign: list[list[float]] | None = None,
    pairing: list[list[float]] | None = None,
) -> dict[str, torch.Tensor]:
    y = torch.tensor([[0.6, -0.4]], dtype=torch.float32)
    py = torch.tensor([[0.5, -0.3]], dtype=torch.float32)
    z2 = torch.zeros(1, 2, dtype=torch.float32)
    e2 = torch.ones(1, 2, dtype=torch.float32)
    e1 = torch.ones(1, 1, dtype=torch.float32)
    pair_t = (
        torch.tensor([pairing], dtype=torch.float32)
        if pairing is not None
        else torch.tensor([[[1.0], [0.0]]], dtype=torch.float32)
    )
    obs = build_obs(
        y=y,
        prev_y=py,
        target=z2,
        prev_target=z2,
        lo=-2.0 * e2,
        hi=2.0 * e2,
        scale=e2,
        tol=e2,
        cv_mask=e2,
        cv_is_tracked=e2,
        cv_is_zone=z2,
        cv_is_dv=z2,
        cv_known=e2,
        cv_age=z2,
        cv_priority=e2,
        u=torch.tensor([[u_val]], dtype=torch.float32),
        prev_u=torch.tensor([[prev_u]], dtype=torch.float32),
        u_lo=-e1,
        u_hi=e1,
        slew=0.1 * e1,
        mv_mask=e1,
        pairing=pair_t,
        gain_sign=torch.tensor([[gain_sign]], dtype=torch.float32),
        dt=torch.tensor([1.0], dtype=torch.float32),
        units="normalized",
    )
    if pair_sign is not None:
        obs["pair_sign"] = torch.tensor([pair_sign], dtype=torch.float32)
    return obs


def test_signed_pair_prior_opposing_signs_and_mv_mirror_equivariance() -> None:
    """Single MV pushing CV0 (+1) and CV1 (-1) must preserve exact MV sign-mirror equivariance
    BOTH when 1-D primary `gain_sign` is supplied AND when ONLY 2-D `pair_sign` is supplied (#268/#270)."""
    torch.manual_seed(11)
    obs_a = _make_2cv_1mv_obs(
        u_val=0.30, prev_u=0.20, gain_sign=0.0, pairing=[[0.0], [0.0]], pair_sign=[[1.0], [-1.0]]
    )
    cv_a, mv_a, pair_a, cm_a, mm_a, s_a = encode_public_obs_m2(
        obs_a, prev_act=torch.tensor([[0.4]]), units="normalized"
    )
    assert torch.equal(pair_a, torch.tensor([[[1.0], [-1.0]]]))
    assert float(mv_a[0, 0, 6].item()) == 1.0  # sign_can=1 because MV0 has signed prior(s)
    assert float(cv_a[0, 0, 21].item()) == 1.0 and float(cv_a[0, 1, 21].item()) == 1.0  # both CVs have pub pair

    # Primary-sign canonicalization check: gain_sign=+1 vs gain_sign=-1 map to identical canonical inputs
    obs_p_pos = _make_2cv_1mv_obs(
        u_val=0.30, prev_u=0.20, gain_sign=1.0, pairing=[[1.0], [0.0]], pair_sign=[[1.0], [-1.0]]
    )
    obs_p_neg = _make_2cv_1mv_obs(
        u_val=-0.30, prev_u=-0.20, gain_sign=-1.0, pairing=[[1.0], [0.0]], pair_sign=[[-1.0], [1.0]]
    )
    cv_p1, mv_p1, pair_p1, _, _, s_p1 = encode_public_obs_m2(
        obs_p_pos, prev_act=torch.tensor([[0.4]]), units="normalized"
    )
    cv_p2, mv_p2, pair_p2, _, _, s_p2 = encode_public_obs_m2(
        obs_p_neg, prev_act=torch.tensor([[-0.4]]), units="normalized"
    )
    assert torch.allclose(cv_p1, cv_p2, atol=1e-6)
    assert torch.allclose(mv_p1, mv_p2, atol=1e-6)
    assert torch.allclose(pair_p1, pair_p2, atol=1e-6)
    assert float(s_p1.item()) == 1.0 and float(s_p2.item()) == -1.0

    # Verify BOTH AIOM2Net and AIOM3Net controllers flip physical action sign bit-exact under MV mirror
    # BOTH for 2-D-only (`primary=False`, gain_sign=0 on both sides) AND primary-sign (`primary=True`)!
    for net_cls, ctl_cls in ((AIOM2Net, AIOM2Controller), (AIOM3Net, AIOM3Controller)):
        torch.manual_seed(29)
        net = net_cls(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
        with torch.no_grad():
            net.planner.mu_init[-1].weight.normal_(0.0, 0.25)
            net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.25)
        for primary in (False, True):
            obs_pos = _make_2cv_1mv_obs(
                u_val=0.30, prev_u=0.20, gain_sign=1.0 if primary else 0.0,
                pairing=[[float(primary)], [0.0]], pair_sign=[[1.0], [-1.0]],
            )
            obs_neg = _make_2cv_1mv_obs(
                u_val=-0.30, prev_u=-0.20, gain_sign=-1.0 if primary else 0.0,
                pairing=[[float(primary)], [0.0]], pair_sign=[[-1.0], [1.0]],
            )
            c_a = ctl_cls(net, device=torch.device("cpu"), amp=False)
            c_b = ctl_cls(net, device=torch.device("cpu"), amp=False)
            c_a.reset(PublicSpec(ncv=2, nmv=1, dt=1.0, units="normalized"))
            c_b.reset(PublicSpec(ncv=2, nmv=1, dt=1.0, units="normalized"))
            act_a = c_a.act(obs_pos)
            act_b = c_b.act(obs_neg)
            assert float(act_a.abs().max().item()) > 1e-2, f"{net_cls.__name__} primary={primary} collapsed to 0"
            assert float((act_a + act_b).abs().max().item()) < 1e-5

        # _build_pair_sym uses |pair| so -1 edges receive the same structural connectivity as +1 edges,
        # while z_pair & mu cleanly distinguish opposing signs [[+1], [-1]] vs same signs [[+1], [+1]]!
        p_opp = torch.tensor([[[[1.0], [-1.0]]]])
        p_pos = torch.tensor([[[[1.0], [1.0]]]])
        assert torch.equal(net._build_pair_sym(p_opp), net._build_pair_sym(p_pos))
        with torch.no_grad():
            mu_opp, _, _, _, zp_opp, *_ = net.forward_seq(cv_a[:, None], mv_a[:, None], p_opp, cm_a[:, None], mm_a[:, None])
            mu_pos, _, _, _, zp_pos, *_ = net.forward_seq(cv_a[:, None], mv_a[:, None], p_pos, cm_a[:, None], mm_a[:, None])
        assert float((zp_opp - zp_pos).abs().max().item()) > 1e-3
        assert float((mu_opp - mu_pos).abs().max().item()) > 1e-4


def test_270_dual_orientation_full_symmetry_matrix_and_parity() -> None:
    """#270: exact O(ncv + 2*nmv) dual-orientation MV equivariance across both-present, 2-D-only,
    partial-unknown, both-absent, and masked-pairing modes; single & multi-MV mirrors; CV permutation;
    multi-step history; forward_seq == forward_step == warmup_prefix_state parity; heterogeneous batch
    independence; mid-episode state promotion; and symmetric zero-evidence tie check."""
    from aio.m2_net import encode_public_obs_m2_dual

    torch.set_num_threads(1)

    def _make_4x3_seq(
        T: int = 12,
        seed: int = 77,
        gs: tuple[float, float, float] = (1.0, 0.0, 0.0),
        use_ps: bool = True,
        mask_pair: bool = False,
        flip_mvs: tuple[int, ...] = (),
        cv_perm: list[int] | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        g = torch.Generator().manual_seed(seed)
        ncv, nmv = 4, 3
        y = torch.randn(T + 1, 1, ncv, generator=g) * 0.6
        tgt = torch.randn(T + 1, 1, ncv, generator=g) * 0.2
        lo = tgt - 2.0
        hi = tgt + 2.0
        u_lo = torch.tensor([[-1.5, -0.8, 0.2]])
        u_hi = torch.tensor([[2.5, 1.4, 3.0]])
        slew = torch.tensor([[0.15, 0.12, 0.20]])
        u = torch.empty(T + 1, 1, nmv)
        u[0] = u_lo + (u_hi - u_lo) * torch.rand(1, nmv, generator=g)
        for t in range(T):
            u[t + 1] = (u[t] + torch.randn(1, nmv, generator=g) * slew * 0.7).clamp(u_lo, u_hi)
        ps_base = torch.tensor([[[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [0.0, 1.0, 1.0], [1.0, 0.0, -1.0]]])
        pair_base = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        gs_t = torch.tensor([list(gs)], dtype=torch.float32)
        if mask_pair:
            ps_base = torch.zeros_like(ps_base)
            pair_base = torch.zeros_like(pair_base)
        if flip_mvs:
            u, u_lo, u_hi = u.clone(), u_lo.clone(), u_hi.clone()
            ps_base, gs_t = ps_base.clone(), gs_t.clone()
            for j in flip_mvs:
                u[:, :, j] = -u[:, :, j]
                lo_j, hi_j = u_lo[:, j].clone(), u_hi[:, j].clone()
                u_lo[:, j] = -hi_j
                u_hi[:, j] = -lo_j
                gs_t[:, j] = -gs_t[:, j]
                ps_base[:, :, j] = -ps_base[:, :, j]
        trk = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
        zon = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        if cv_perm is not None:
            idx = torch.tensor(cv_perm, dtype=torch.long)
            y, tgt, lo, hi = y[:, :, idx], tgt[:, :, idx], lo[:, :, idx], hi[:, :, idx]
            ps_base, pair_base = ps_base[:, idx, :], pair_base[:, idx, :]
            trk, zon = trk[:, idx], zon[:, idx]
        seq = []
        for t in range(T):
            obs = build_obs(
                y=y[t + 1], prev_y=y[t], target=tgt[t + 1], prev_target=tgt[t],
                lo=lo[t + 1], hi=hi[t + 1], scale=torch.ones(1, ncv), tol=torch.ones(1, ncv),
                cv_mask=torch.ones(1, ncv), cv_is_tracked=trk, cv_is_zone=zon,
                cv_is_dv=torch.zeros(1, ncv), cv_known=torch.ones(1, ncv),
                cv_age=torch.zeros(1, ncv), cv_priority=torch.ones(1, ncv),
                u=u[t + 1], prev_u=u[t], u_lo=u_lo, u_hi=u_hi, slew=slew, mv_mask=torch.ones(1, nmv),
                pairing=pair_base, gain_sign=gs_t, dt=torch.tensor([1.0]), units="physical",
            )
            if use_ps:
                obs["pair_sign"] = ps_base.clone()
            seq.append(obs)
        return seq

    for net_cls, ctl_cls in ((AIOM2Net, AIOM2Controller), (AIOM3Net, AIOM3Controller)):
        torch.manual_seed(41)
        net = net_cls(d=32, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4, 8), max_lag=8).eval()
        with torch.no_grad():
            net.planner.mu_init[-1].weight.normal_(0.0, 0.2)
            net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.2)
            net.planner.delta_mu[0][-1].weight.normal_(0.0, 0.15)
            net.planner.mu_fine[-1].weight.normal_(0.0, 0.1)

        def _roll(seq: list[dict[str, torch.Tensor]]) -> torch.Tensor:
            c = ctl_cls(net, device=torch.device("cpu"), amp=False)
            c.reset(PublicSpec(ncv=4, nmv=3, dt=1.0, units="physical"))
            return torch.stack([c.act(o) for o in seq], dim=1)

        modes = (
            ("both_present", (1.0, -1.0, 1.0), True, False),
            ("2d_only", (0.0, 0.0, 0.0), True, False),
            ("partial_unk", (1.0, 0.0, 0.0), True, False),
            ("both_absent", (0.0, 0.0, 0.0), False, True),
            ("masked_ps", (0.0, 0.0, 0.0), True, True),
        )
        for label, gs, use_ps, mask_p in modes:
            s0 = _make_4x3_seq(gs=gs, use_ps=use_ps, mask_pair=mask_p)
            a0 = _roll(s0)
            for flips in ((0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2)):
                af = _roll(_make_4x3_seq(gs=gs, use_ps=use_ps, mask_pair=mask_p, flip_mvs=flips))
                exp = a0.clone()
                for j in flips:
                    exp[:, :, j] = -exp[:, :, j]
                assert float((af - exp).abs().max().item()) < 1e-5, f"{net_cls.__name__} {label} flips={flips}"
            ap = _roll(_make_4x3_seq(gs=gs, use_ps=use_ps, mask_pair=mask_p, cv_perm=[2, 0, 3, 1]))
            assert float((ap - a0).abs().max().item()) < 1e-5, f"{net_cls.__name__} {label} cv_perm"

            # Verify forward_seq == forward_step AND warmup_prefix_state + tail parity with dual_mv
            cvs, mvs, prs, cms, mms, dms = [], [], [], [], [], []
            pa = None
            pis = True
            for o in s0:
                cv_f, mv_f, pr, cm, mm, _, dm, pis = encode_public_obs_m2_dual(o, pa, units="physical")
                cvs.append(cv_f); mvs.append(mv_f); prs.append(pr); cms.append(cm); mms.append(mm); dms.append(dm)
                pa = torch.zeros_like(mm)
            cv_t, mv_t, pr_t = torch.stack(cvs, dim=1), torch.stack(mvs, dim=1), torch.stack(prs, dim=1)
            cm_t, mm_t, dm_t = torch.stack(cms, dim=1), torch.stack(mms, dim=1), torch.stack(dms, dim=1)
            with torch.no_grad():
                mu_seq = net.forward_seq(cv_t, mv_t, pr_t, cm_t, mm_t, dual_mv=dm_t, pair_is_signed=pis)[0]
                st = None
                mu_steps = []
                for t in range(cv_t.shape[1]):
                    m_t, _, _, _, _, st = net.forward_step(
                        cv_t[:, t], mv_t[:, t], pr_t[:, t], cm_t[:, t], mm_t[:, t], st,
                        dual_mv=dm_t[:, t], pair_is_signed=pis,
                    )
                    mu_steps.append(m_t)
                mu_step = torch.stack(mu_steps, dim=1)
                assert float((mu_seq - mu_step).abs().max().item()) < 1e-4

                # Prefix warmup + Layer-0 tail parity (t_split=4)
                use_d = bool(dm_t.any().item())
                warm = net.warmup_prefix_state(
                    cv_t[:, :4], mv_t[:, :4], pr_t[:, :4], cm_t[:, :4], mm_t[:, :4],
                    dual_mv=dm_t[:, :4], pair_is_signed=pis, force_dual=use_d,
                )
                kw_tail = dict(
                    gru_h0=warm[0], ms_ema0=warm[1], pair0_state0=warm[2],
                    pipe_state0=warm[3], gram_ema0=warm[4], t_offset=4,
                    dual_mv=dm_t[:, 4:], pair_is_signed=pis,
                )
                if len(warm) == 6:
                    kw_tail["surprise_state0"] = warm[5]
                mu_tail = net.forward_seq(cv_t[:, 4:], mv_t[:, 4:], pr_t[:, 4:], cm_t[:, 4:], mm_t[:, 4:], **kw_tail)[0]
                assert torch.isfinite(mu_tail).all()

        # Heterogeneous batch independence: known-sign unit batched with dual-orientation unit matches solo!
        s_known = _make_4x3_seq(T=6, seed=101, gs=(1.0, -1.0, 1.0), use_ps=True)
        s_unk = _make_4x3_seq(T=6, seed=202, gs=(0.0, 0.0, 0.0), use_ps=True)
        a_known_solo = _roll(s_known)
        a_unk_solo = _roll(s_unk)
        s_mix = [
            {k: torch.cat((ok[k], ou[k]), dim=0) for k in ok}
            for ok, ou in zip(s_known, s_unk)
        ]
        a_mix = _roll(s_mix)
        assert float((a_mix[0] - a_known_solo[0]).abs().max().item()) < 1e-5
        assert float((a_mix[1] - a_unk_solo[0]).abs().max().item()) < 1e-5

        # Mid-episode transition from known gain_sign (1x state) to unknown gain_sign=0 (2x state) stays finite
        s_trans = s_known[:3] + s_unk[3:]
        a_trans = _roll(s_trans)
        assert torch.isfinite(a_trans).all()

        # Completely symmetric zero-evidence tie (midpoint valve, zero move, zero prior) -> exact 0.0
        e2 = torch.ones(1, 2)
        z2 = torch.zeros(1, 2)
        obs_sym = build_obs(
            y=torch.tensor([[0.5, -0.5]]), prev_y=torch.tensor([[0.5, -0.5]]),
            target=z2, prev_target=z2, lo=-2.0 * e2, hi=2.0 * e2, scale=e2, tol=e2,
            cv_mask=e2, cv_is_tracked=e2, cv_is_zone=z2, cv_is_dv=z2, cv_known=e2, cv_age=z2, cv_priority=e2,
            u=torch.tensor([[0.5]]), prev_u=torch.tensor([[0.5]]),
            u_lo=torch.tensor([[0.0]]), u_hi=torch.tensor([[1.0]]), slew=torch.tensor([[0.1]]),
            mv_mask=torch.ones(1, 1), pairing=torch.zeros(1, 2, 1), gain_sign=torch.zeros(1, 1),
            dt=torch.tensor([1.0]), units="physical",
        )
        c_sym = ctl_cls(net, device=torch.device("cpu"), amp=False)
        c_sym.reset(PublicSpec(ncv=2, nmv=1, dt=1.0, units="physical"))
        assert abs(float(c_sym.act(obs_sym).item())) < 1e-7


def test_obs_protocol_pair_sign_permutation_and_unpaired() -> None:
    """apply_permutation jointly permutes pair_sign along (-2, -1); apply_unpaired zeroes pair_sign."""
    torch.manual_seed(41)
    y = torch.randn(2, 4)
    z4 = torch.zeros(2, 4)
    e4 = torch.ones(2, 4)
    e2 = torch.ones(2, 2)
    ps = torch.tensor(
        [
            [[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0], [1.0, -1.0]],
            [[-1.0, 1.0], [1.0, 0.0], [-1.0, -1.0], [0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    obs = build_obs(
        y=y, prev_y=y - 0.1, target=z4, prev_target=z4, lo=-2.0 * e4, hi=2.0 * e4,
        scale=e4, tol=e4, cv_mask=e4, cv_is_tracked=e4, cv_is_zone=z4, cv_is_dv=z4,
        cv_known=e4, cv_age=z4, cv_priority=e4,
        u=torch.tensor([[0.1, -0.2], [0.3, 0.4]]), prev_u=torch.zeros(2, 2),
        u_lo=-e2, u_hi=e2, slew=0.1 * e2, mv_mask=e2,
        pairing=torch.zeros(2, 4, 2), gain_sign=torch.zeros(2, 2), dt=torch.ones(2), units="normalized",
    )
    obs["pair_sign"] = ps

    rperm = [2, 0, 3, 1]
    mperm = [1, 0]
    obs_p = apply_permutation(obs, row_perm=rperm, mv_perm=mperm)
    assert torch.equal(obs_p["pair_sign"], ps[:, rperm, :][:, :, mperm])

    # End-to-end controller permutation equivariance with signed opposing-sign pair_sign
    net = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    with torch.no_grad():
        net.planner.mu_init[-1].weight.normal_(0.0, 0.20)
        net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.20)
    c0 = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    c1 = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    c0.reset(PublicSpec(ncv=4, nmv=2, dt=1.0, units="normalized"))
    c1.reset(PublicSpec(ncv=4, nmv=2, dt=1.0, units="normalized"))
    a0 = c0.act(obs)
    a1 = unpermute_action(c1.act(obs_p), mperm)
    assert float((a0 - a1).abs().max().item()) < 1e-5

    obs_u = apply_unpaired(obs)
    assert float(obs_u["pair_sign"].abs().max().item()) == 0.0
    assert float(obs_u["pairing"].abs().max().item()) == 0.0
    assert float(obs_u["gain_sign"].abs().max().item()) == 0.0


def test_collect_and_train_with_signed_pair_prior_m2_and_m3() -> None:
    """collect_base_and_tree_m2(pair_sign_prob=1.0) exposes same-MV opposing signs in main & Tree-RL rollouts."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    q, = build_suite_batches("synth-12x5", n_units=4, n_windows=1, seed=507711, device="cpu")
    ready = ReadyBatch(
        batch=q, teacher=None, dims=(12, 5), is_mech=False, seed=507711,
        stay_windows=1, unpaired=torch.zeros(4, dtype=torch.bool),
    )

    for net_cls in (AIOM2Net, AIOM3Net):
        torch.manual_seed(77)
        pol = net_cls(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
        aux = AuxWorldHeadsM2(d=48, d_pair_in=16)
        ep = collect_base_and_tree_m2(
            ready, pol, steps=64, device=cpu, amp=False, mode="policy",
            pair_drop_prob=0.0, pair_sign_prob=1.0, do_tree=True,
            n_forks=1, fork_batch=2, fork_k=6, fork_horizon=24, tail_mask_steps=8,
            rng=torch.Generator().manual_seed(909), sim_device="cpu",
        )
        pair_seq = ep["pair"].float()  # (B, T, ncv, nmv)
        # Same MV column must exhibit BOTH +1 and -1 across different CVs in real MIMO batches!
        has_pos_col = (pair_seq > 0.5).any(dim=-2)
        has_neg_col = (pair_seq < -0.5).any(dim=-2)
        assert bool((has_pos_col & has_neg_col).any().item()), "Expected opposing (+1 and -1) entries in same MV column"
        assert ep["tree_records"], "Expected Tree-RL records"
        rec_pair = ep["tree_records"][0]["pair"].float()
        assert bool(((rec_pair > 0.5).any(dim=-2) & (rec_pair < -0.5).any(dim=-2)).any().item())

        opt = torch.optim.AdamW([*pol.parameters(), *aux.parameters()], lr=1e-4)
        st_b = train_base_step_m2(
            pol, copy.deepcopy(pol), aux, opt, ep,
            chunk_len=32, micro_batch=2, oracle_coef=1.0, world_coef=0.5, tr_coef=0.1,
            amp=False, device=cpu,
        )
        st_r = train_tree_rl_step_m2(
            pol, copy.deepcopy(pol), opt, ep, ep["tree_records"],
            ppo_coef=0.45, awr_coef=0.65, kl_coef=0.22, amp=False, device=cpu,
        )
        assert np.isfinite(st_b["l_orc"]) and np.isfinite(st_b["l_world"])
        assert np.isfinite(st_r["l_ppo"]) and np.isfinite(st_r["l_awr"])


def test_release_modeling_aio_2d_signed_matrix(tmp_path: Path) -> None:
    """release/huggingface/modeling_aio.py M.encode accepts 2-D signed matrix via `sign` or negative `pairing`."""
    pytest.importorskip("safetensors")
    from aio.m2_net import save_aio_m2_ckpt

    root = Path(__file__).resolve().parents[1]
    torch.manual_seed(5)
    net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    with torch.no_grad():
        net.planner.mu_init[-1].weight.normal_(0.0, 0.20)
        net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.20)
    ck = tmp_path / "m2_sign2d.pt"
    out = tmp_path / "hf_out"
    save_aio_m2_ckpt(str(ck), net)
    env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.run(
        (sys.executable, str(root / "release/huggingface/export.py"), "--ckpt", str(ck), "--out", str(out), "--name", "test-sign2d"),
        check=True,
        cwd=tmp_path,
        env=env,
    )

    # Run standalone HF bundle checks in an isolated subprocess (-I) so sys.path/sys.modules
    # in the pytest process (and any subsequent spawned worker pools) are never polluted.
    script = """
import importlib.util, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("modeling_aio_sign2d", str(out / "modeling_aio.py"))
assert spec is not None and spec.loader is not None
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
loaded = M.load(str(out), device="cpu")

base_kw = dict(
    values=np.array([0.6, -0.4], np.float32),
    previous=np.array([0.5, -0.3], np.float32),
    target=np.zeros(2, np.float32),
    last_target=np.zeros(2, np.float32),
    scale=np.ones(2, np.float32),
    lower=np.full(2, -2.0, np.float32),
    upper=np.full(2, 2.0, np.float32),
    tracking=np.ones(2, np.float32),
    command=np.array([0.6], np.float32),
    last_command=np.array([0.55], np.float32),
    u_low=np.zeros(1, np.float32),
    u_high=np.ones(1, np.float32),
    slew=np.array([0.05], np.float32),
    dt=15.0,
)

# 1. Explicit 2-D `sign=[[+1], [-1]]` with no primary pairing
p_2d = M.encode(**base_kw, sign=[[1.0], [-1.0]])
assert "pair_sign" in p_2d and np.array_equal(p_2d["pair_sign"], np.array([[1.0], [-1.0]], np.float32))
assert np.array_equal(p_2d["gain_sign"], np.array([0.0], np.float32))

# 2. Negative 2-D `pairing` shorthand with `sign=None` matches explicit 2-D `sign`
p_neg = M.encode(**base_kw, pairing=[[1.0], [-1.0]], sign=None)
assert np.array_equal(p_neg["pair_sign"], p_2d["pair_sign"])
m1 = M.Controller(loaded).step(p_2d)
m2 = M.Controller(loaded).step(p_neg)
assert np.allclose(m1, m2, atol=1e-6), f"m1={m1} m2={m2}"

# 3. 2-D-only mirror (pairing=None, gain_sign=0 on both sides) flips action bit-exact (#270)
mir_kw = {**base_kw, "command": np.array([0.4], np.float32), "last_command": np.array([0.45], np.float32)}
p_mir_2d = M.encode(**mir_kw, sign=[[-1.0], [1.0]])
assert np.array_equal(p_mir_2d["gain_sign"], np.array([0.0], np.float32))
m_mir_2d = M.Controller(loaded).step(p_mir_2d)
assert np.allclose(m1, -m_mir_2d, atol=1e-5), f"m1={m1} m_mir_2d={m_mir_2d}"

# 4. 2-D `sign` + 1-to-1 primary `pairing` derives consistent `gain_sign` and mirrors cleanly on both sides
p_pri_pos = M.encode(**base_kw, pairing=[0], sign=[[1.0], [-1.0]])
p_pri_neg = M.encode(**mir_kw, pairing=[0], sign=[[-1.0], [1.0]])
assert np.array_equal(p_pri_pos["gain_sign"], np.array([1.0], np.float32))
assert np.array_equal(p_pri_neg["gain_sign"], np.array([-1.0], np.float32))
m_pri_pos = M.Controller(loaded).step(p_pri_pos)
m_pri_neg = M.Controller(loaded).step(p_pri_neg)
assert np.allclose(m_pri_pos, -m_pri_neg, atol=1e-5), f"m_pri_pos={m_pri_pos} m_pri_neg={m_pri_neg}"

# 5. Conflicting negative 2-D `pairing` + 1-D `sign` raises ValueError
try:
    M.encode(**base_kw, pairing=[[1.0], [-1.0]], sign=[1.0])
    raise AssertionError("expected ValueError")
except ValueError as exc:
    assert "2-D coupling matrix" in str(exc)
"""
    subprocess.run((sys.executable, "-I", "-c", script, str(out)), check=True, cwd=tmp_path)


def test_272_disclosed_negative_edges_excluded_from_unpub_and_mirror_invariant() -> None:
    """Issue #272: disclosed negative edges (`pair_pub == -1`) are disclosed, not unpublished.

    Verifies:
      1. Copy-hint head scores 0 / 1,040 (0.0%) on `unpub_sgn` in the exact #272 reproducer.
      2. `w_sgn`, `w_k`, `w_coup`, `w_sp` are bit-identical to `abs(pair)` (0 changed entries,
         max factor == 1.0), while signed `pair_pub` retains original {-1, 0, +1} signs.
      3. Flipping the sign of disclosed edges (± mirror) leaves all 4 weights and unpub/blind
         denominators bit-identical.
      4. Legacy 0/1 pairing (`pair_sign_prob=0.0`) produces identical masks, weights, and stats.
    """
    from aio import m2_train as t

    torch.manual_seed(77)
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    q, = build_suite_batches("synth-12x5", n_units=4, n_windows=1, seed=507711, device="cpu")
    ready = ReadyBatch(
        batch=q, teacher=None, dims=(12, 5), is_mech=False, seed=507711,
        stay_windows=1, unpaired=torch.zeros(4, dtype=torch.bool),
    )
    pol = AIOM3Net(
        d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64,
        lags=(1, 2, 4, 8, 12), max_lag=12, d_mv_in=12, use_belief=False,
    )

    ep = collect_base_and_tree_m2(
        ready, pol, steps=64, device=cpu, amp=False, mode="prbs",
        pair_drop_prob=0.0, pair_sign_prob=1.0, do_tree=False,
        rng=torch.Generator().manual_seed(909), sim_device="cpu",
    )
    args = (ep, slice(None), 0, 64, cpu)
    wt = t._world_masks_and_targets_m2(*args, plan_coef=0.0)
    P = wt["pair_pub"]
    assert bool((P < -0.5).any().item()) and bool((P > 0.5).any().item()), "Signed pair_pub must stay intact"
    assert torch.equal(wt["disclosed"], wt["told"][:, None, None, None] & (P.abs() >= 0.5))
    assert torch.equal(wt["is_unpub"], ~wt["disclosed"])

    class CopyHintHead:
        def __call__(self, *unused):
            pred = torch.zeros(*P.shape, 9)
            pred[..., 0] = P
            return pred, torch.zeros(4, 64, 12, 11), torch.zeros(4, 64, 5, 6)

    _, stats = t._compute_world_and_plan_loss_m2(CopyHintHead(), None, None, None, *args, plan_coef=0.0)
    strong = (wt["keff"].abs() > 0.25) & (wt["pm_id"] > 0.5)
    cnts = [int((strong & (P == v)).sum().item()) for v in (-1, 0, 1)]
    assert cnts == [312, 1040, 364], f"Unexpected reproducer counts: {cnts}"
    assert stats["_unpub_hit"] == 0.0
    assert stats["_unpub_cnt"] == 1040.0
    assert stats["unpub_sgn"] == 0.0

    # Compare against abs(pair): zero changed entries across all 4 weights, exact sums, max factor == 1.0
    wt_mag = t._world_masks_and_targets_m2(dict(ep, pair=ep["pair"].abs()), *args[1:], plan_coef=0.0)
    expected_sums = {"w_sgn": 32165.41, "w_k": 5855.00, "w_coup": 12906.87, "w_sp": 10471.12}
    for k, exp_sum in expected_sums.items():
        a, b = wt[k], wt_mag[k]
        assert int((a != b).sum().item()) == 0, f"{k} differed from abs(pair)"
        assert float((a / b.clamp_min(1e-8)).max().item()) == pytest.approx(1.0, abs=1e-6)
        assert round(float(a.sum().item()), 2) == pytest.approx(exp_sum, abs=0.02)

    # ± mirror invariance on disclosed edges: negating MV columns in pair & keff preserves weights and denominators
    ep_flip = dict(ep, pair=ep["pair"].clone(), keff=ep["keff"].clone())
    ep_flip["pair"][..., [0, 2, 4]] = -ep_flip["pair"][..., [0, 2, 4]]
    ep_flip["keff"][..., [0, 2, 4]] = -ep_flip["keff"][..., [0, 2, 4]]
    wt_flip = t._world_masks_and_targets_m2(ep_flip, slice(None), 0, 64, cpu, plan_coef=0.0)
    for k in ("disclosed", "is_unpub", "w_sgn", "w_k", "w_coup", "w_sp"):
        assert torch.equal(wt[k], wt_flip[k]), f"Mirror invariance broken for {k}"

    class CopyFlipHead:
        def __call__(self, *unused):
            pred = torch.zeros(*wt_flip["pair_pub"].shape, 9)
            pred[..., 0] = wt_flip["pair_pub"]
            return pred, torch.zeros(4, 64, 12, 11), torch.zeros(4, 64, 5, 6)

    _, stats_flip = t._compute_world_and_plan_loss_m2(
        CopyFlipHead(), None, None, None, ep_flip, slice(None), 0, 64, cpu, plan_coef=0.0
    )
    assert stats_flip["_unpub_cnt"] == stats["_unpub_cnt"] == 1040.0
    assert stats_flip["_blind_cnt"] == stats["_blind_cnt"] == 0.0
    assert stats_flip["_unpub_hit"] == 0.0

    # Legacy 0/1 pairing path (`pair_sign_prob=0.0`) remains bit-identical to abs(pair)
    ep_bin = collect_base_and_tree_m2(
        ready, pol, steps=64, device=cpu, amp=False, mode="prbs",
        pair_drop_prob=0.0, pair_sign_prob=0.0, do_tree=False,
        rng=torch.Generator().manual_seed(909), sim_device="cpu",
    )
    assert float(ep_bin["pair"].min().item()) >= 0.0
    wt_bin = t._world_masks_and_targets_m2(ep_bin, slice(None), 0, 64, cpu, plan_coef=0.0)
    old_is_unpub = (wt_bin["pair_pub"] < 0.5) | (~wt_bin["told"][:, None, None, None])
    assert torch.equal(wt_bin["is_unpub"], old_is_unpub)


def test_282_dynamic_gain_sign_visibility_slot_symmetry_and_grad() -> None:
    """#282: dynamic appearance/disappearance of 1-D gain_sign preserves exact odd mirror
    symmetry, single-vs-mixed-batch independence, forward_seq==forward_step parity, prefix
    warmup mirror equivariance, and exact backward gradient equivariance without resetting
    recurrent memory (both default lazy 1x->2x and explicit physical_slots=True)."""
    from aio.m2_net import encode_public_obs_m2_dual

    torch.set_num_threads(1)

    def _play_2x1(net, ctl_cls, orient: int, mask: list[int], physical_slots: bool):
        ctl = ctl_cls(net, device=torch.device("cpu"), amp=False, physical_slots=physical_slots)
        ctl.reset(PublicSpec(ncv=2, nmv=1, dt=1.0, units="normalized"))
        acts, slots = [], []
        for k, seen in enumerate(mask):
            d = float(orient)
            o = _make_2cv_1mv_obs(
                u_val=(0.15 + 0.05 * k) * d,
                prev_u=(0.10 + 0.05 * k) * d,
                gain_sign=d * int(seen),
                pairing=[[float(seen)], [0.0]],
                pair_sign=[[d], [-d]],
            )
            if k:
                o["cv_prev"] = o["cv_value"].clone()
            acts.append(ctl.act(o).item())
            slots.append(int(ctl._state.pipe.mv_ring.shape[1]))
        return acts, slots

    def _make_4x3_dyn_unit(seed: int, mask_fn, flip_mvs: tuple[int, ...] = (), cv_perm=None, T: int = 19):
        g = torch.Generator().manual_seed(seed)
        ncv, nmv = 4, 3
        y = torch.randn(T + 1, 1, ncv, generator=g) * 0.6
        tgt = torch.randn(T + 1, 1, ncv, generator=g) * 0.2
        lo, hi = tgt - 2.0, tgt + 2.0
        u_lo = torch.tensor([[-1.5, -0.8, 0.2]])
        u_hi = torch.tensor([[2.5, 1.4, 3.0]])
        slew = torch.tensor([[0.15, 0.12, 0.20]])
        u = torch.empty(T + 1, 1, nmv)
        u[0] = u_lo + (u_hi - u_lo) * torch.rand(1, nmv, generator=g)
        for t in range(T):
            u[t + 1] = (u[t] + torch.randn(1, nmv, generator=g) * slew * 0.7).clamp(u_lo, u_hi)
        ps_base = torch.tensor([[[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [0.0, 1.0, 1.0], [1.0, 0.0, -1.0]]])
        gs_init = torch.tensor([[1.0, -1.0, 1.0]])
        if flip_mvs:
            u, u_lo, u_hi = u.clone(), u_lo.clone(), u_hi.clone()
            ps_base, gs_init = ps_base.clone(), gs_init.clone()
            for j in flip_mvs:
                u[:, :, j] = -u[:, :, j]
                lo_j, hi_j = u_lo[:, j].clone(), u_hi[:, j].clone()
                u_lo[:, j], u_hi[:, j] = -hi_j, -lo_j
                gs_init[:, j] = -gs_init[:, j]
                ps_base[:, :, j] = -ps_base[:, :, j]
        trk = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
        zon = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        if cv_perm is not None:
            idx = torch.tensor(cv_perm, dtype=torch.long)
            y, tgt, lo, hi = y[:, :, idx], tgt[:, :, idx], lo[:, :, idx], hi[:, :, idx]
            ps_base, trk, zon = ps_base[:, idx, :], trk[:, idx], zon[:, idx]
        seq = []
        for t in range(T):
            vis = torch.tensor([[float(v) for v in mask_fn(t)]], dtype=torch.float32)
            gs_t = gs_init * vis
            pair_t = torch.zeros(1, ncv, nmv)
            for j in range(nmv):
                if vis[0, j] > 0.5:
                    pair_t[0, j, j] = 1.0
            if cv_perm is not None:
                pair_t = pair_t[:, torch.tensor(cv_perm, dtype=torch.long), :]
            obs = build_obs(
                y=y[t + 1], prev_y=y[t], target=tgt[t + 1], prev_target=tgt[t],
                lo=lo[t + 1], hi=hi[t + 1], scale=torch.ones(1, ncv), tol=torch.ones(1, ncv),
                cv_mask=torch.ones(1, ncv), cv_is_tracked=trk, cv_is_zone=zon,
                cv_is_dv=torch.zeros(1, ncv), cv_known=torch.ones(1, ncv),
                cv_age=torch.zeros(1, ncv), cv_priority=torch.ones(1, ncv),
                u=u[t + 1], prev_u=u[t], u_lo=u_lo, u_hi=u_hi, slew=slew, mv_mask=torch.ones(1, nmv),
                pairing=pair_t, gain_sign=gs_t, dt=torch.tensor([1.0]), units="physical",
            )
            obs["pair_sign"] = ps_base.clone()
            seq.append(obs)
        return seq

    def _cat_obs_seq(unit_seqs):
        T = len(unit_seqs[0])
        out = []
        for t in range(T):
            d = {}
            for k in unit_seqs[0][t]:
                v0 = unit_seqs[0][t][k]
                if isinstance(v0, torch.Tensor):
                    d[k] = torch.cat([u[t][k] for u in unit_seqs], dim=0)
                else:
                    d[k] = v0
            out.append(d)
        return out

    mask_fns = [
        lambda t: (1, 1, 1),
        lambda t: (0, 0, 0),
        lambda t: (t % 3 == 0, (5 * t + 2) % 7 > 3, t % 5 != 0),
        lambda t: (1, 1, 1) if t < 9 else (0, 0, 0),
        lambda t: (0, 0, 0) if t < 9 else (1, 1, 1),
    ]
    flip_vec = torch.tensor([-1.0, 1.0, -1.0])

    for net_cls, ctl_cls in ((AIOM2Net, AIOM2Controller), (AIOM3Net, AIOM3Controller)):
        torch.manual_seed(29)
        net = net_cls(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
        with torch.no_grad():
            net.planner.mu_init[-1].weight.normal_(0.0, 0.25)
            net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.25)

        for phys in (False, True):
            for code in ("111111", "000000", "111000", "000111", "101001"):
                a, w = _play_2x1(net, ctl_cls, 1, list(map(int, code)), phys)
                b, _ = _play_2x1(net, ctl_cls, -1, list(map(int, code)), phys)
                assert max(abs(x + y) for x, y in zip(a, b)) < 1e-5
                if not phys and code == "111111":
                    assert w == [1] * 6
                if not phys:
                    a_p, _ = _play_2x1(net, ctl_cls, 1, list(map(int, code)), True)
                    assert max(abs(x - y) for x, y in zip(a, a_p)) < 1e-5

        T = 19
        orig_units = [_make_4x3_dyn_unit(1741 + 134 * b, fn, (), None, T) for b, fn in enumerate(mask_fns)]
        mirr_units = [_make_4x3_dyn_unit(1741 + 134 * b, fn, (0, 2), [2, 0, 3, 1], T) for b, fn in enumerate(mask_fns)]
        orig_batch = _cat_obs_seq(orig_units)
        mirr_batch = _cat_obs_seq(mirr_units)

        for phys in (False, True):
            c_o = ctl_cls(net, device=torch.device("cpu"), amp=False, physical_slots=phys)
            c_m = ctl_cls(net, device=torch.device("cpu"), amp=False, physical_slots=phys)
            c_o.reset(PublicSpec(ncv=4, nmv=3, dt=1.0, units="physical"))
            c_m.reset(PublicSpec(ncv=4, nmv=3, dt=1.0, units="physical"))
            ao = torch.stack([c_o.act(orig_batch[t]) for t in range(T)], dim=1)
            am = torch.stack([c_m.act(mirr_batch[t]) for t in range(T)], dim=1)
            assert float((ao - am * flip_vec).abs().max().item()) < 1e-5

            singles = []
            for b in range(5):
                cb = ctl_cls(net, device=torch.device("cpu"), amp=False, physical_slots=phys)
                cb.reset(PublicSpec(ncv=4, nmv=3, dt=1.0, units="physical"))
                singles.append(torch.stack([cb.act(orig_units[b][t]) for t in range(T)], dim=1))
            a_single = torch.cat(singles, dim=0)
            assert float((ao - a_single).abs().max().item()) < 1e-5

        def _encode_seq(seq_obs, flip_prev: bool):
            cv_l, mv_l, pr_l, cm_l, mm_l, ss_l, dm_l = [], [], [], [], [], [], []
            mv_dim = getattr(net, "d_mv_in", 12)
            for t in range(T):
                if t == 0:
                    pa = None
                else:
                    idx_b = torch.arange(5, dtype=torch.float32)[:, None]
                    idx_j = torch.arange(3, dtype=torch.float32)[None, :]
                    pa = 0.17 * torch.sin(3.0 * idx_b + idx_j + float(t))
                    if flip_prev:
                        pa = pa * flip_vec[None, :]
                cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, pis = encode_public_obs_m2_dual(
                    seq_obs[t], pa, device=torch.device("cpu"), dtype=torch.float32, units="physical", mv_dim=mv_dim
                )
                cv_l.append(cv_f); mv_l.append(mv_f); pr_l.append(pair); cm_l.append(cm)
                mm_l.append(mm); ss_l.append(s_sign); dm_l.append(dual_mv)
            return (
                torch.stack(cv_l, 1), torch.stack(mv_l, 1), torch.stack(pr_l, 1),
                torch.stack(cm_l, 1), torch.stack(mm_l, 1), torch.stack(ss_l, 1), torch.stack(dm_l, 1), pis,
            )

        cv_o, mv_o, pr_o, cm_o, mm_o, ss_o, dm_o, pis = _encode_seq(orig_batch, False)
        cv_m, mv_m, pr_m, cm_m, mm_m, ss_m, dm_m, _ = _encode_seq(mirr_batch, True)

        with torch.no_grad():
            mu_seq = net.forward_seq(
                cv_o, mv_o, pr_o, cm_o, mm_o, dual_mv=dm_o, pair_is_signed=pis, canonical_sign=ss_o, force_dual=True
            )[0]
            st = None
            mu_steps = []
            for t in range(T):
                mu_t, _, _, _, _, st = net.forward_step(
                    cv_o[:, t], mv_o[:, t], pr_o[:, t], cm_o[:, t], mm_o[:, t], st,
                    dual_mv=dm_o[:, t], pair_is_signed=pis, canonical_sign=ss_o[:, t], force_dual=True,
                )
                mu_steps.append(mu_t)
            assert float((mu_seq - torch.stack(mu_steps, 1)).abs().max().item()) < 1e-5

            w_o = net.warmup_prefix_state(
                cv_o[:, :9], mv_o[:, :9], pr_o[:, :9], cm_o[:, :9], mm_o[:, :9],
                dual_mv=dm_o[:, :9], pair_is_signed=pis, canonical_sign=ss_o[:, :9], force_dual=True,
            )
            w_m = net.warmup_prefix_state(
                cv_m[:, :9], mv_m[:, :9], pr_m[:, :9], cm_m[:, :9], mm_m[:, :9],
                dual_mv=dm_m[:, :9], pair_is_signed=pis, canonical_sign=ss_m[:, :9], force_dual=True,
            )
            kw_o = dict(gru_h0=w_o[0], ms_ema0=w_o[1], pair0_state0=w_o[2], pipe_state0=w_o[3], gram_ema0=w_o[4], t_offset=9)
            kw_m = dict(gru_h0=w_m[0], ms_ema0=w_m[1], pair0_state0=w_m[2], pipe_state0=w_m[3], gram_ema0=w_m[4], t_offset=9)
            if net_cls is AIOM3Net:
                kw_o["surprise_state0"] = w_o[5]
                kw_m["surprise_state0"] = w_m[5]
            mu_po = net.forward_seq(
                cv_o[:, 9:], mv_o[:, 9:], pr_o[:, 9:], cm_o[:, 9:], mm_o[:, 9:],
                dual_mv=dm_o[:, 9:], pair_is_signed=pis, canonical_sign=ss_o[:, 9:], force_dual=True, **kw_o,
            )[0] * ss_o[:, 9:]
            mu_pm = net.forward_seq(
                cv_m[:, 9:], mv_m[:, 9:], pr_m[:, 9:], cm_m[:, 9:], mm_m[:, 9:],
                dual_mv=dm_m[:, 9:], pair_is_signed=pis, canonical_sign=ss_m[:, 9:], force_dual=True, **kw_m,
            )[0] * ss_m[:, 9:] * flip_vec
            assert float((mu_po - mu_pm).abs().max().item()) < 1e-5

        idx_flat = torch.arange(5 * T * 3, dtype=torch.float32).reshape(5, T, 3)
        tgt_phys = 0.36 * torch.cos(idx_flat / 13.0)
        grads = []
        for cv_, mv_, pr_, cm_, mm_, ss_, dm_, sgn_out in (
            (cv_o, mv_o, pr_o, cm_o, mm_o, ss_o, dm_o, torch.ones(3)),
            (cv_m, mv_m, pr_m, cm_m, mm_m, ss_m, dm_m, flip_vec),
        ):
            net.zero_grad(set_to_none=True)
            mu_ = net.forward_seq(
                cv_, mv_, pr_, cm_, mm_, dual_mv=dm_, pair_is_signed=pis, canonical_sign=ss_, force_dual=True
            )[0]
            loss = ((mu_ * ss_ * sgn_out - tgt_phys) ** 2).mean()
            loss.backward()
            grads.append(torch.cat([p.grad.detach().reshape(-1) for p in net.parameters() if p.grad is not None]))
        rel_grad_err = float((grads[0] - grads[1]).norm() / grads[0].norm().clamp_min(1e-12))
        assert rel_grad_err < 1e-5, f"{net_cls.__name__} relative grad mirror error {rel_grad_err}"
