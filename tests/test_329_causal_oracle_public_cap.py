"""Regression tests for #329: causal Oracle separates mv_sat direction from unknown hidden cap magnitude,
never leaking private cap_lo/cap_hi into actions, 5-step plans, or coupled MVs."""
from __future__ import annotations

import torch

import aio.m2_train as tr
import hflash
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m3_net import AIOM3Net
from aio.nodiff_env import ReadyBatch


def _make_pair_task(
    row: int = 52,
    sides: tuple[int, ...] = (-1, 1),
    cuts: tuple[float, ...] = (0.2382, 0.2428),
    *,
    narrow_lim: bool = False,
    expose_obs: bool = True,
) -> tuple[hflash.ProcessBatch, torch.Tensor]:
    raw = hflash.build(
        n=128, dims=(12, 5, 2, 2), family="constraint_conflict_cascade",
        seed=319, device="cpu", faults=0.0,
    )
    b = raw.select_units([row] * len(sides) * len(cuts)).to("cpu")
    side = torch.tensor(sides).repeat_interleave(len(cuts))
    cut = torch.tensor(cuts).repeat(len(sides))
    assert b.cap is not None
    b.cap.expose_obs[:] = expose_obs
    b.cap.narrow_lim[:] = narrow_lim
    b.cap.k0[:, 0] = 40
    b.cap.dur[:, 0] = 110
    u = b.start["un"][:, 0]
    b.cap.cap_lo[:, 0] = torch.where(side > 0, (u + cut).clamp(0.20, 0.92), torch.zeros_like(u))
    b.cap.cap_hi[:, 0] = torch.where(side < 0, (u - cut).clamp(0.08, 0.80), torch.ones_like(u))
    assert bool(b.cap.active[:, 0].all())
    return b, side


def _prescribed_move(b: hflash.ProcessBatch, s: hflash.SimState, k: int, side: torch.Tensor) -> torch.Tensor:
    a = torch.zeros_like(s.u)
    goal = side * (0.30 if k < 39 else 0.12)
    if k >= 16:
        a[:, 0] = ((b.start["un"][:, 0] + goal - s.u[:, 0]) / b.c["slew"][:, 0]).clamp(-1.0, 1.0)
    assert b.mv_perm is not None
    return torch.gather(a, -1, b.mv_perm)


def _pair_diff(x: torch.Tensor) -> torch.Tensor:
    assert x.shape[0] == 4
    return (x[::2].float() - x[1::2].float()).abs().reshape(2, -1).amax(1)


def test_329_verbatim_oracle_zero_leak_on_unannounced_cap_magnitude() -> None:
    """Verbatim #329 reproducer (`cap_side.py`): identical public history & identical `mv_sat`/`xv`
    at k=41 MUST produce bit-identical Oracle first moves AND 5-step plans across ALL MVs (both
    upper `+1` and lower `-1` sides), while still executing causal anti-windup toward public `xv`."""
    torch.set_num_threads(1)
    b, side = _make_pair_task()
    s = hflash.reset(b)
    oracle = AdaptiveCausalOracleM2()
    oracle.reset(b)
    assert b.mv_perm is not None
    f = int((b.mv_perm[0] == 0).nonzero().item())

    history = torch.zeros(2)
    past_teacher = torch.zeros(2)
    past_act = torch.zeros(2)
    y = p = None
    for k in range(42):
        o = hflash.observe(b, s, k, units="physical")
        for v in o.values():
            if torch.is_tensor(v) and v.ndim and len(v) == b.n:
                history = torch.maximum(history, _pair_diff(v))
        y, p = oracle.query(b, s, k, torch.ones_like(s.u), o["mv_mask"])
        if k < 41:
            past_teacher = torch.maximum(past_teacher, torch.maximum(_pair_diff(y), _pair_diff(p)))
            a = _prescribed_move(b, s, k, side)
            past_act = torch.maximum(past_act, _pair_diff(a))
            s, _ = hflash.step(b, s, a, k)

    assert y is not None and p is not None
    assert not bool(s.tripped.any())
    # Confirm public history, past actions, and past teacher are identical across each pair
    assert float(history.max().item()) == 0.0
    assert float(past_act.max().item()) == 0.0
    assert float(past_teacher.max().item()) == 0.0
    # Confirm mv_sat is genuinely active (+1 upper pair, -1 lower pair) while hidden caps differ
    assert s.mv_sat is not None
    assert s.mv_sat[:, 0].tolist() == [1.0, 1.0, -1.0, -1.0]
    assert b.cap is not None
    assert float((b.cap.cap_hi[0, 0] - b.cap.cap_hi[1, 0]).abs().item()) > 1e-3
    assert float((b.cap.cap_lo[2, 0] - b.cap.cap_lo[3, 0]).abs().item()) > 1e-3

    # Key #329 invariant: ZERO leakage of hidden cap_lo/cap_hi into Oracle action OR 5-step plan (ALL MVs)!
    assert _pair_diff(y).tolist() == [0.0, 0.0]
    assert _pair_diff(p).tolist() == [0.0, 0.0]
    # Causal anti-windup still actively backs off from saturated side using public xv
    assert float(y[0, f].item()) < -0.5 and float(y[2, f].item()) > 0.5


def test_329_verbatim_training_collection_and_loss_targets_zero_leak() -> None:
    """Verbatim #329 comment #1 (`check44-weight.py`): through real `collect_base_and_tree_m2`,
    `_world_masks_and_targets_m2`, and `_oracle_weights_and_target_m2`, identical public trajectories
    produce identical supervised `oracle_can`, gated action targets, and 5-step `p_tgt` plans."""
    torch.set_num_threads(1)
    torch.manual_seed(7)
    b, side = _make_pair_task()
    assert b.mv_perm is not None
    f = int((b.mv_perm[0] == 0).nonzero().item())
    cpu = torch.device("cpu")
    H = 42

    s = hflash.reset(b)
    tape: list[torch.Tensor] = []
    for k in range(H):
        a = _prescribed_move(b, s, k, side).clamp(-0.999, 0.999)
        tape.append(a)
        s, _ = hflash.step(b, s, a, k)

    history = torch.zeros(2)

    def _check(v: object) -> None:
        if isinstance(v, (tuple, list, dict)):
            for item in (v.values() if isinstance(v, dict) else v):
                _check(item)
        elif torch.is_tensor(v) and v.ndim and len(v) == 4:
            history.copy_(torch.maximum(history, _pair_diff(v)))

    class _Prescribed(AIOM3Net):
        tick = 0

        def forward_step(self, *args, **kw):  # type: ignore[override]
            _check(args[:5])
            _check(kw)
            res = super().forward_step(*args, **kw)
            target = tape[self.tick] * kw["canonical_sign"]
            self.tick += 1
            return (target.atanh(), *res[1:])

    pol = _Prescribed(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
    ready = ReadyBatch(
        batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=319,
        stay_windows=1, unpaired=torch.zeros(4, dtype=torch.bool),
    )
    ep = tr.collect_base_and_tree_m2(
        ready, pol, steps=H, device=cpu, amp=False, mode="policy",
        base_noise_scale=0.0, pair_drop_prob=0.0, pair_sign_prob=0.0,
        do_tree=False, rng=torch.Generator().manual_seed(11), sim_device="cpu",
    )
    assert pol.tick == H
    assert float(history.max().item()) == 0.0
    assert float(_pair_diff(ep["a_exec"]).max().item()) == 0.0

    wt = tr._world_masks_and_targets_m2(ep, slice(None), 0, H, cpu, plan_coef=0.8)
    tw = tr._tail_weights_m2(ep, slice(None), 4.0, cpu)
    w, o = tr._oracle_weights_and_target_m2(
        ep, slice(None), 0, H, wt["cm"], wt["mm"], tw,
        blind_dag_start=40, blind_dag_mult=0.5, device=cpu,
    )
    # At k=40 (onset, before mv_sat arrives): cap_unobs=True masks slot f
    assert bool(ep["cap_unobs"][:, 40, f].all())
    assert float(w[:, 40, f].abs().max().item()) == 0.0
    # At k=41 (mv_sat arrived, identical public obs): ZERO diff in oracle_can, gated targets, and 5-step plan across ALL MVs!
    assert _pair_diff(ep["oracle_can"][:, 41]).tolist() == [0.0, 0.0]
    assert _pair_diff(o[:, 41]).tolist() == [0.0, 0.0]
    assert _pair_diff(wt["p_tgt"][:, 41]).tolist() == [0.0, 0.0]
    assert float(w[:, 41, f].min().item()) > 0.5


def test_329_blind_and_announced_cap_controls() -> None:
    """Blind (`expose_obs=False`) never exposes caps (`diff == 0.0`); announced (`narrow_lim=True`)
    legitimately observes the distinct public `mv_lo/mv_hi` bounds and adapts accordingly."""
    torch.set_num_threads(1)
    # Blind control: zero readback, zero leakage
    b_blind, side = _make_pair_task(narrow_lim=False, expose_obs=False)
    s = hflash.reset(b_blind)
    orc = AdaptiveCausalOracleM2()
    orc.reset(b_blind)
    for k in range(42):
        o = hflash.observe(b_blind, s, k, units="physical")
        y, p = orc.query(b_blind, s, k, torch.ones_like(s.u), o["mv_mask"])
        assert _pair_diff(y).tolist() == [0.0, 0.0]
        assert _pair_diff(p).tolist() == [0.0, 0.0]
        if k < 41:
            s, _ = hflash.step(b_blind, s, _prescribed_move(b_blind, s, k, side), k)

    # Announced control: distinct public mv_lo/mv_hi ARE in obs[k] at k=40 -> Oracle uses exact public bounds
    b_ann, side = _make_pair_task(narrow_lim=True, expose_obs=True)
    s2 = hflash.reset(b_ann)
    orc2 = AdaptiveCausalOracleM2()
    orc2.reset(b_ann)
    for k in range(41):
        o = hflash.observe(b_ann, s2, k, units="physical")
        y2, _ = orc2.query(b_ann, s2, k, torch.ones_like(s2.u), o["mv_mask"])
        if k < 40:
            assert _pair_diff(y2).tolist() == [0.0, 0.0]
            s2, _ = hflash.step(b_ann, s2, _prescribed_move(b_ann, s2, k, side), k)
        else:
            # At k=40, public mv_lo/mv_hi differ between unit 0 & 1 and unit 2 & 3 -> Oracle sees distinct public bounds
            assert float(_pair_diff(o["mv_hi"])[0].item()) > 1e-3
            assert float(_pair_diff(o["mv_lo"])[1].item()) > 1e-3
            assert float(_pair_diff(y2).min().item()) > 0.04

    # Zero-friction hard-clamp control: when xv genuinely hits distinct physical cap_hi/cap_lo,
    # public obs['mv_achieved'] itself differs at k=41 so causal Oracle adapts using public xv.
    b_zero_fric, side = _make_pair_task(narrow_lim=False, expose_obs=True)
    b_zero_fric.P = b_zero_fric.P.clone()
    for k_f in ("fs", "fd"):
        idx0, idx1, *_ = b_zero_fric.lay[k_f]
        b_zero_fric.P[:, :, idx0:idx1] = 0.0
    s3 = hflash.reset(b_zero_fric)
    orc3 = AdaptiveCausalOracleM2()
    orc3.reset(b_zero_fric)
    for k in range(42):
        o = hflash.observe(b_zero_fric, s3, k, units="physical")
        y3, _ = orc3.query(b_zero_fric, s3, k, torch.ones_like(s3.u), o["mv_mask"])
        if k < 41:
            assert _pair_diff(y3).tolist() == [0.0, 0.0]
            s3, _ = hflash.step(b_zero_fric, s3, _prescribed_move(b_zero_fric, s3, k, side), k)
        else:
            # Public mv_achieved itself differs now -> Oracle uses public xv cleanly
            assert float(_pair_diff(o["mv_achieved"]).min().item()) > 1e-3
            assert float(_pair_diff(y3).min().item()) > 0.04
