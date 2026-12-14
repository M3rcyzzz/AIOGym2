"""Regression tests for #286: causal cap observability prevents clairvoyant opposite labels on identical histories."""
from __future__ import annotations

import pytest
import torch

import hflash
import aio.m2_train as tr
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m3_net import AIOM3Net
from aio.nodiff_env import ReadyBatch
from hflash.bench.loss import window_loss
from hflash.control.baselines import Hold


def test_286_exact_reproducer_zero_contradiction_at_onset_and_causal_next_step() -> None:
    """Exact #286 reproducer: unannounced cap onset at k=58 has 0.0 target/plan contradiction and
    0.0 imitation weight, while k=59 (after mv_sat readback arrives) preserves full causal learning."""
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cpu = torch.device("cpu")
    raw = hflash.build(n=8, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4242, device="cpu", faults=0.0)
    b = raw.select_units([0, 0])
    cap = b.cap
    assert cap is not None
    t = int(cap.k0[0, 0])
    assert t == 58 and not bool(cap.narrow_lim.any()) and bool(cap.expose_obs.all())
    u = float(hflash.reset(b).u[0, 0].item())
    d = u - float(cap.cap_hi[0, 0].item())
    assert 0.18 <= d <= 0.34
    cap.cap_hi[1, 0] = 1.0
    cap.cap_lo[1, 0] = u + d

    ready = ReadyBatch(
        batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=4242,
        stay_windows=1, unpaired=torch.zeros(2, dtype=torch.bool),
    )
    pol = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
    with torch.no_grad():
        for p in pol.parameters():
            p.zero_()

    ep = tr.collect_base_and_tree_m2(
        ready, pol, steps=64, device=cpu, amp=False, mode="policy", base_noise_scale=0.0,
        pair_drop_prob=0.0, pair_sign_prob=0.0, do_tree=False,
        rng=torch.Generator().manual_seed(11), sim_device="cpu",
    )

    # Identical public inputs through step t=58
    pub_keys = ("cv_obs", "mv_obs", "pair", "cm", "mm", "dual_mv", "s_sign", "a_exec")
    for k in pub_keys:
        assert torch.equal(ep[k][0, : t + 1], ep[k][1, : t + 1]), f"Public history diverged on {k} <= {t}"

    # At onset k=58 (before readback arrives): ZERO opposite oracle action/plan contradiction!
    assert torch.equal(ep["oracle_can"][0, : t + 1], ep["oracle_can"][1, : t + 1])
    assert torch.equal(ep["oracle_plan"][0, : t + 1], ep["oracle_plan"][1, : t + 1])

    wt = tr._world_masks_and_targets_m2(ep, slice(None), 0, 64, cpu, plan_coef=0.8)
    tw = tr._tail_weights_m2(ep, slice(None), 4.0, cpu)
    w, o = tr._oracle_weights_and_target_m2(
        ep, slice(None), 0, 64, wt["cm"], wt["mm"], tw, blind_dag_start=40, blind_dag_mult=0.5, device=cpu
    )

    # Unobservable onset capped MV(s) at k=58 have 0 imitation & plan weight, while non-capped active MVs keep full weight
    assert bool(ep["cap_unobs"][0, t, 0].item()) and bool(ep["cap_unobs"][1, t, 0].item())
    assert float(w[:, t, 0].abs().max().item()) == 0.0
    assert float(wt["w_pl"][:, t, 0].abs().max().item()) == 0.0
    uncapped_active = (wt["mm"][:, t] > 0.5) & (~ep["cap_unobs"][:, t])
    assert bool(uncapped_active.any().item()) and float(w[:, t][uncapped_active].min().item()) > 0.0

    # At k=59 (readback arrived with opposite mv_sat & u_ach_gap): causal opposite supervision is active!
    assert float((ep["mv_obs"][0, t + 1, 0, -4:] - ep["mv_obs"][1, t + 1, 0, -4:]).abs().max().item()) > 0.5
    assert not bool(ep["cap_unobs"][0, t + 1, 0].item()) and not bool(ep["cap_unobs"][1, t + 1, 0].item())
    assert float(w[0, t + 1, 0].item()) > 0.0 and float(w[1, t + 1, 0].item()) > 0.0
    assert float(wt["w_pl"][0, t + 1, 0].min().item()) > 0.0
    assert float(o[0, t + 1, 0].item()) * float(o[1, t + 1, 0].item()) < 0.0, (
        f"Expected opposite causal oracle recovery at t+1 after opposite readback, got {o[:, t+1, 0].tolist()}"
    )


def test_286_three_visibility_contracts_and_oracle_still_beats_hold() -> None:
    """Verify announced (`narrow_lim=True`), readback (`expose_obs=True`), and blind (`expose_obs=False`)
    cap contracts plus strong causal Oracle performance on `constraint_conflict_cascade`."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    raw = hflash.build(n=8, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4242, device="cpu", faults=0.0)
    b = raw.select_units([0, 0, 0])
    assert b.cap is not None
    t = int(b.cap.k0[0, 0])
    # Unit 0: announced (narrow_lim=True); Unit 1: unannounced readback; Unit 2: completely blind
    b.cap.narrow_lim[0] = True
    b.cap.expose_obs[0] = True
    b.cap.narrow_lim[1] = False
    b.cap.expose_obs[1] = True
    b.cap.narrow_lim[2] = False
    b.cap.expose_obs[2] = False

    ready = ReadyBatch(
        batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=4242,
        stay_windows=1, unpaired=torch.zeros(3, dtype=torch.bool),
    )
    pol = AIOM3Net(d=32, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1, window=32, lags=(1, 2, 4), max_lag=4)
    with torch.no_grad():
        for p in pol.parameters():
            p.zero_()
    ep = tr.collect_base_and_tree_m2(
        ready, pol, steps=64, device=cpu, amp=False, mode="policy", base_noise_scale=0.0,
        pair_drop_prob=0.0, pair_sign_prob=0.0, do_tree=False,
        rng=torch.Generator().manual_seed(11), sim_device="cpu",
    )
    # Unit 0 (announced): observable immediately at t
    assert not bool(ep["cap_unobs"][0, t, 0].item())
    # Unit 1 (readback): unobservable at t, observable at t+1
    assert bool(ep["cap_unobs"][1, t, 0].item())
    assert not bool(ep["cap_unobs"][1, t + 1, 0].item())
    # Unit 2 (blind: narrow_lim=False, expose_obs=False): zero direct readback at t, t+1, t+2 (#292)
    assert bool(ep["cap_unobs"][2, t, 0].item())
    assert bool(ep["cap_unobs"][2, t + 1, 0].item())
    assert bool(ep["cap_unobs"][2, t + 2, 0].item())

    # Causal Oracle still vastly beats Hold on constraint_conflict_cascade
    b16 = hflash.build(16, family="constraint_conflict_cascade", seed=2026)

    def _run(use_orc: bool) -> tuple[float, int]:
        st = hflash.reset(b16)
        ctl = AdaptiveCausalOracleM2(horizon=60, replan_every=4) if use_orc else Hold()
        ctl.reset(b16 if use_orc else b16.public_spec())
        ls = torch.empty((200, b16.n), dtype=torch.float64)
        fl = torch.zeros_like(ls, dtype=torch.bool)
        trp = torch.zeros_like(fl)
        for k in range(200):
            o = hflash.observe(b16, st, k)
            if use_orc:
                g = o["gain_sign"].float()
                s = torch.where(g.abs() > 0.5, g.sign(), torch.ones_like(g))
                ac, _ = ctl.query(b16, st, k, s, o["mv_mask"].float())
                a = ac * s
            else:
                a = ctl.act(o)
            st, out = hflash.step(b16, st, a, k)
            ls[k] = out.loss
            fl[k] = out.fail
            trp[k] = out.trip
        return float(window_loss(ls, fl, trp, b16.k_first).mean()), int((fl | trp).any(0).sum())

    jh, th = _run(False)
    jo, to = _run(True)
    assert jo < jh * 0.35 and to < th
