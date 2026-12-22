"""Verify forward/backward numerical parity of full mid-stage gradient checkpointing in AIOM2Net and VRAM-adaptive M.2 memory helpers (#413)."""

from __future__ import annotations

import copy

import pytest
import torch

from aio.m2_net import AIOM2Net, CF_M2, MF_M2
from aio.m2_train import (
    _offload_episode_to_cpu,
    _resolve_grad_ckpt_by_ncv,
    _resolve_tree_rl_chunking,
)


def _make_inputs(B: int, T: int, ncv: int, nmv: int, *, seed: int = 42, dual: bool = False):
    g = torch.Generator().manual_seed(seed)
    cv = torch.randn(B, T, ncv, CF_M2, generator=g) * 0.5
    mv = torch.randn(B, T, nmv, MF_M2, generator=g) * 0.5
    pr = torch.randn(B, T, ncv, nmv, generator=g) * 0.3
    cm = torch.ones(B, T, ncv)
    mm = torch.ones(B, T, nmv)
    dl = torch.ones(B, T, nmv, dtype=torch.bool) if dual else None
    cs = torch.where(torch.randn(B, T, nmv, generator=g) >= 0, 1.0, -1.0) if dual else None
    return cv, mv, pr, cm, mm, dl, cs


def _run_forward_backward(
    net: AIOM2Net,
    cv: torch.Tensor,
    mv: torch.Tensor,
    pr: torch.Tensor,
    cm: torch.Tensor,
    mm: torch.Tensor,
    *,
    grad_ckpt: str,
    dual_mv: torch.Tensor | None = None,
    canonical_sign: torch.Tensor | None = None,
    with_warmup: bool = False,
):
    net.zero_grad(set_to_none=True)
    kw: dict = {
        "t_offset": 0,
        "grad_ckpt": grad_ckpt,
        "dual_mv": dual_mv,
        "canonical_sign": canonical_sign,
        "force_dual": dual_mv is not None,
    }
    if with_warmup:
        T_pre = 4
        with torch.no_grad():
            st = None
            for t in range(T_pre):
                _, _, _, _, _, st = net.forward_step(
                    cv[:, t],
                    mv[:, t],
                    pr[:, t],
                    cm[:, t],
                    mm[:, t],
                    st,
                    dual_mv=(dual_mv[:, t] if dual_mv is not None else None),
                    canonical_sign=(canonical_sign[:, t] if canonical_sign is not None else None),
                    force_dual=dual_mv is not None,
                )
        assert st is not None
        kw.update(
            gru_h0=st.gru_h,
            ms_ema0=st.ms_ema,
            pair0_state0=st.pair0,
            pair_mid_state0=st.pair_mid,
            pipe_state0=st.pipe,
            gram_ema0=st.gram_ema,
            t_offset=T_pre,
        )
        cv, mv, pr, cm, mm = cv[:, T_pre:], mv[:, T_pre:], pr[:, T_pre:], cm[:, T_pre:], mm[:, T_pre:]
        if dual_mv is not None:
            dual_mv = dual_mv[:, T_pre:]
            kw["dual_mv"] = dual_mv
        if canonical_sign is not None:
            canonical_sign = canonical_sign[:, T_pre:]
            kw["canonical_sign"] = canonical_sign

    mu, ls, hcv, hmv, zp, mus = net.forward_seq(cv, mv, pr, cm, mm, **kw)
    loss = (
        mu.pow(2).mean()
        + ls.pow(2).mean()
        + hcv.pow(2).mean()
        + hmv.pow(2).mean()
        + zp.pow(2).mean()
        + sum(m.pow(2).mean() for m in mus)
    )
    loss.backward()
    outs = [mu.detach(), ls.detach(), hcv.detach(), hmv.detach(), zp.detach(), *[m.detach() for m in mus]]
    grads = {k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in net.named_parameters()}
    return outs, grads


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("with_warmup", [False, True])
@pytest.mark.parametrize("ckpt_mode", ["half", "full"])
def test_m2_full_grad_ckpt_forward_backward_parity(dual: bool, with_warmup: bool, ckpt_mode: str):
    torch.manual_seed(1234)
    net_off = AIOM2Net(
        d=64,
        n_layers=6,
        n_heads=4,
        d_pair=16,
        n_plan_iters=2,
    )
    net_ckpt = copy.deepcopy(net_off)

    cv, mv, pr, cm, mm, dl, cs = _make_inputs(2, 12, 4, 2, seed=99, dual=dual)
    outs_off, grads_off = _run_forward_backward(
        net_off, cv, mv, pr, cm, mm, grad_ckpt="off", dual_mv=dl, canonical_sign=cs, with_warmup=with_warmup
    )
    outs_ckpt, grads_ckpt = _run_forward_backward(
        net_ckpt, cv, mv, pr, cm, mm, grad_ckpt=ckpt_mode, dual_mv=dl, canonical_sign=cs, with_warmup=with_warmup
    )

    assert len(outs_off) == len(outs_ckpt)
    for a, b in zip(outs_off, outs_ckpt):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), f"max_diff={(a - b).abs().max().item()}"

    checked_groups = set()
    for name, g_off in grads_off.items():
        g_ckpt = grads_ckpt[name]
        if g_off is None:
            assert g_ckpt is None, f"grad mismatch None vs tensor for {name}"
            continue
        assert g_ckpt is not None, f"missing grad under grad_ckpt={ckpt_mode} for {name}"
        assert torch.allclose(g_off, g_ckpt, atol=1e-4, rtol=1e-4), (
            f"grad mismatch for {name}: max_abs={(g_off - g_ckpt).abs().max().item()}"
        )
        if g_off.abs().max().item() > 0:
            checked_groups.add(name.split(".")[0])

    for expected in (
        "pair_mem0",
        "pair_axial0",
        "pair_refiner0",
        "pair_mem_mid",
        "pair_axial1",
        "pair_refiner1",
        "pair_axial2",
        "pipe_mem",
        "planner",
        "blocks",
    ):
        assert expected in checked_groups, f"expected non-zero grad for {expected}, got {sorted(checked_groups)}"


def test_auto_grad_ckpt_tiers_by_vram():
    auto_raw = {4: "auto", 12: "auto", 24: "auto", 48: "auto"}
    assert _resolve_grad_ckpt_by_ncv(auto_raw, default_mode="full", vram_gib=80.0) == {
        4: "off",
        12: "off",
        24: "half",
        48: "half",
    }
    assert _resolve_grad_ckpt_by_ncv(auto_raw, default_mode="full", vram_gib=40.0) == {
        4: "off",
        12: "half",
        24: "full",
        48: "full",
    }
    assert _resolve_grad_ckpt_by_ncv(auto_raw, default_mode="off", vram_gib=22.0) == {
        4: "full",
        12: "full",
        24: "full",
        48: "full",
    }
    # Explicit overrides and empty-string inheritance must preserve existing CLI semantics
    mixed = {4: "", 12: "light", 24: "auto", 48: "off"}
    assert _resolve_grad_ckpt_by_ncv(mixed, default_mode="half", vram_gib=22.0) == {
        4: "half",
        12: "light",
        24: "full",
        48: "off",
    }


def test_tree_rl_chunking_caps_only_on_low_vram():
    # High VRAM (>=35 GiB) and CPU (0.0) pass through user settings unchanged
    assert _resolve_tree_rl_chunking(48, vram_gib=80.0, requested_micro_units=4, requested_max_branch_chunk=12) == (4, 12)
    assert _resolve_tree_rl_chunking(48, vram_gib=0.0, requested_micro_units=4, requested_max_branch_chunk=0) == (4, None)
    # 22 GiB L4 (<35 GiB) caps micro_units and branch chunks per problem size
    assert _resolve_tree_rl_chunking(48, vram_gib=22.0, requested_micro_units=4, requested_max_branch_chunk=12) == (1, 2)
    assert _resolve_tree_rl_chunking(24, vram_gib=22.0, requested_micro_units=4, requested_max_branch_chunk=12) == (1, 4)
    assert _resolve_tree_rl_chunking(12, vram_gib=22.0, requested_micro_units=4, requested_max_branch_chunk=12) == (2, 4)
    assert _resolve_tree_rl_chunking(4, vram_gib=22.0, requested_micro_units=4, requested_max_branch_chunk=12) == (2, 6)
    # Explicit tighter user caps are never enlarged on <35 GiB
    assert _resolve_tree_rl_chunking(12, vram_gib=22.0, requested_micro_units=1, requested_max_branch_chunk=2) == (1, 2)


def test_offload_episode_to_cpu_preserves_metadata_and_tree_records():
    tr_marker = [{"k0": 10}]
    ep = {
        "cv_obs": torch.randn(2, 4, 3),
        "tree_records": tr_marker,
        "ncv": 12,
        "ticket": 7,
    }
    moved = _offload_episode_to_cpu(ep)
    assert moved == 0
    assert ep["tree_records"] is tr_marker
    assert ep["ncv"] == 12
    assert ep["cv_obs"].device.type == "cpu"
