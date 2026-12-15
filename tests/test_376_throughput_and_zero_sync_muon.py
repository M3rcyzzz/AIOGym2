"""Regression tests for zero-sync MuonAdamW (#281), --no-grad-ckpt, and --tree-micro-units throughput fixes."""
from __future__ import annotations

import collections
import copy

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from aio import m2_train as train
from aio.m2_env import OmniPathologyEnvFactory
from aio.m2_net import AuxWorldHeadsM2
from aio.m3_net import AIOM3Net
from aio.train import MuonAdamW


class _ScalarReadCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.op: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.op[str(args[0].dtype)] += 1
        return func(*args, **(kwargs or {}))


def test_muon_adamw_zero_scalar_reads_and_partial_skip_equivalence() -> None:
    """Verify #281 fix: 0 `_local_scalar_dense` reads in `MuonAdamW.step()` while keeping
    exact standalone per-tensor partial-skip semantics when a subset of grads are non-finite."""
    torch.set_num_threads(1)
    torch.manual_seed(298)
    net = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=8, n_plan_iters=3, use_belief=True)
    aux = AuxWorldHeadsM2(d=48, d_pair_in=8)
    opt = train.build_muon_adamw_m2(net, aux, lr=1e-4)

    for g in opt.param_groups:
        for p in g["params"]:
            p.grad = torch.randn_like(p) * 1e-4

    with _ScalarReadCounter() as trace:
        opt.step()
    assert sum(trace.op.values()) == 0, f"Expected 0 scalar reads, got {dict(trace.op)}"

    # Partial-skip test: poison 1 muon param and 1 adamw param while keeping others finite
    mu_params = [p for g in opt.param_groups if g["kind"] == "muon" for p in g["params"]]
    ad_params = [p for g in opt.param_groups if g["kind"] == "adamw" for p in g["params"]]
    bad_mu, good_mu = mu_params[0], mu_params[1]
    bad_ad, good_ad = ad_params[0], ad_params[1]

    snap_bad_mu = bad_mu.detach().clone()
    snap_bad_ad = bad_ad.detach().clone()
    snap_good_mu = good_mu.detach().clone()
    snap_good_ad = good_ad.detach().clone()

    for g in opt.param_groups:
        for p in g["params"]:
            p.grad = torch.randn_like(p) * 1e-3
    bad_mu.grad = torch.full_like(bad_mu, float("nan"))
    bad_ad.grad = torch.full_like(bad_ad, float("inf"))

    with _ScalarReadCounter() as trace2:
        opt.step()
    assert sum(trace2.op.values()) == 0
    assert torch.equal(bad_mu.detach(), snap_bad_mu)
    assert torch.equal(bad_ad.detach(), snap_bad_ad)
    assert not torch.equal(good_mu.detach(), snap_good_mu)
    assert not torch.equal(good_ad.detach(), snap_good_ad)


def test_no_grad_ckpt_and_tree_micro_units_match_baseline() -> None:
    """Verify `grad_ckpt=False` and `micro_units=2` match `grad_ckpt=True` / `micro_units=1`."""
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    torch.manual_seed(77)
    net_a = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=8, n_plan_iters=1, use_belief=True).to(dev)
    net_b = copy.deepcopy(net_a)
    ema_a = copy.deepcopy(net_a).eval()
    ema_b = copy.deepcopy(net_b).eval()
    aux_a = AuxWorldHeadsM2(d=32, d_pair_in=8).to(dev)
    aux_b = copy.deepcopy(aux_a)
    opt_a = train.build_muon_adamw_m2(net_a, aux_a, opt_kind="muon", lr=1e-4)
    opt_b = train.build_muon_adamw_m2(net_b, aux_b, opt_kind="muon", lr=1e-4)

    fac = OmniPathologyEnvFactory(
        base_seed=4242, mech_batch=2, batch_by_size={(4, 2): 2},
        size_weights=[(4, 2, 1.0)], mech_size_weights=[(4, 2, 1.0)],
    )
    ready = fac.build_one(force_mech=False, force_dims=(4, 2))
    ep = train.collect_base_and_tree_m2(
        ready, net_a, steps=32, device=dev, amp=False, mode="policy", do_tree=True,
        n_forks=1, fork_batch=2, fork_k=6, fork_horizon=16, tail_mask_steps=4,
        sim_device="cpu", rng=torch.Generator().manual_seed(5),
    )

    # Identical RNG seed for chunk selection t0
    torch.manual_seed(123)
    st_a = train.train_base_step_m2(
        net_a, ema_a, aux_a, opt_a, ep, chunk_len=16, micro_batch=2,
        oracle_coef=1.0, world_coef=0.5, tr_coef=0.0, device=dev, amp=False, grad_ckpt=True,
    )
    torch.manual_seed(123)
    st_b = train.train_base_step_m2(
        net_b, ema_b, aux_b, opt_b, ep, chunk_len=16, micro_batch=2,
        oracle_coef=1.0, world_coef=0.5, tr_coef=0.0, device=dev, amp=False, grad_ckpt=False,
    )
    assert abs(st_a["gn"] - st_b["gn"]) < 1e-4
    for (k, va), (_, vb) in zip(net_a.state_dict().items(), net_b.state_dict().items()):
        assert torch.allclose(va, vb, atol=1e-5, rtol=1e-4), f"Mismatch in base param {k}"

    if ep["tree_records"]:
        rec_a = copy.deepcopy(ep["tree_records"])
        rec_b = copy.deepcopy(ep["tree_records"])
        tr_a = train.train_tree_rl_step_m2(
            net_a, ema_a, opt_a, ep, rec_a, micro_units=1, snap_old_lp=True,
            device=dev, amp=False, grad_ckpt=True,
        )
        tr_b = train.train_tree_rl_step_m2(
            net_b, ema_b, opt_b, ep, rec_b, micro_units=2, snap_old_lp=True,
            device=dev, amp=False, grad_ckpt=False,
        )
        assert abs(tr_a["rl_gn"] - tr_b["rl_gn"]) < 1e-4
        for (k, va), (_, vb) in zip(net_a.state_dict().items(), net_b.state_dict().items()):
            assert torch.allclose(va, vb, atol=1e-5, rtol=1e-4), f"Mismatch in tree param {k}"
