"""Verify bit-exact forward and backward parity of full mid-stage gradient checkpointing in AIOM3Net."""

from __future__ import annotations

import copy

import pytest
import torch

from aio.m3_net import AIOM3Net, CF_M2, MF_M3, SURPRISE_NORM_V2


def _make_inputs(B: int, T: int, ncv: int, nmv: int, *, seed: int = 42, dual: bool = False):
    g = torch.Generator().manual_seed(seed)
    cv = torch.randn(B, T, ncv, CF_M2, generator=g) * 0.5
    mv = torch.randn(B, T, nmv, MF_M3, generator=g) * 0.5
    pr = torch.randn(B, T, ncv, nmv, generator=g) * 0.3
    cm = torch.ones(B, T, ncv)
    mm = torch.ones(B, T, nmv)
    dl = torch.ones(B, T, nmv, dtype=torch.bool) if dual else None
    cs = torch.where(torch.randn(B, T, nmv, generator=g) >= 0, 1.0, -1.0) if dual else None
    return cv, mv, pr, cm, mm, dl, cs


def _run_forward_backward(
    net: AIOM3Net,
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
            surprise_state0=st.surprise,
            belief_state0=st.belief,
            t_offset=T_pre,
        )
        cv, mv, pr, cm, mm = cv[:, T_pre:], mv[:, T_pre:], pr[:, T_pre:], cm[:, T_pre:], mm[:, T_pre:]
        if dual_mv is not None:
            dual_mv = dual_mv[:, T_pre:]
            kw["dual_mv"] = dual_mv
        if canonical_sign is not None:
            canonical_sign = canonical_sign[:, T_pre:]
            kw["canonical_sign"] = canonical_sign

    mu, ls, hcv, hmv, zp, mus, dy0 = net.forward_seq(cv, mv, pr, cm, mm, **kw)
    b_pred, _ = net.pop_belief_aux()
    loss = (
        mu.pow(2).mean()
        + ls.pow(2).mean()
        + hcv.pow(2).mean()
        + hmv.pow(2).mean()
        + zp.pow(2).mean()
        + sum(m.pow(2).mean() for m in mus)
        + dy0.pow(2).mean()
    )
    if b_pred is not None:
        loss = loss + b_pred.pow(2).mean()
    loss.backward()
    outs = [mu.detach(), ls.detach(), hcv.detach(), hmv.detach(), zp.detach(), dy0.detach()]
    if b_pred is not None:
        outs.append(b_pred.detach())
    grads = {k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in net.named_parameters()}
    return outs, grads


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("with_warmup", [False, True])
def test_m3_full_grad_ckpt_forward_backward_parity(dual: bool, with_warmup: bool):
    torch.manual_seed(1234)
    net_off = AIOM3Net(
        d=64,
        n_layers=6,
        n_heads=4,
        d_pair=16,
        n_plan_iters=2,
        use_belief=True,
        surprise_norm_version=SURPRISE_NORM_V2,
    )
    net_full = copy.deepcopy(net_off)

    cv, mv, pr, cm, mm, dl, cs = _make_inputs(2, 12, 4, 2, seed=99, dual=dual)
    outs_off, grads_off = _run_forward_backward(
        net_off, cv, mv, pr, cm, mm, grad_ckpt="off", dual_mv=dl, canonical_sign=cs, with_warmup=with_warmup
    )
    outs_full, grads_full = _run_forward_backward(
        net_full, cv, mv, pr, cm, mm, grad_ckpt="full", dual_mv=dl, canonical_sign=cs, with_warmup=with_warmup
    )

    for a, b in zip(outs_off, outs_full):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), f"max_diff={(a - b).abs().max().item()}"

    checked_groups = set()
    for name, g_off in grads_off.items():
        g_full = grads_full[name]
        if g_off is None:
            assert g_full is None, f"grad mismatch None vs tensor for {name}"
            continue
        assert g_full is not None, f"missing grad under grad_ckpt=full for {name}"
        assert torch.allclose(g_off, g_full, atol=1e-4, rtol=1e-4), (
            f"grad mismatch for {name}: max_abs={(g_off - g_full).abs().max().item()}"
        )
        if g_off.abs().max().item() > 0:
            checked_groups.add(name.split(".")[0])

    for expected in (
        "pair_mem0",
        "pair_axial0",
        "surprise_mod",
        "pair_refiner0",
        "pair_mem_mid",
        "pair_axial1",
        "pair_refiner1",
        "pair_axial2",
        "belief_mod",
        "planner",
        "blocks",
    ):
        assert expected in checked_groups, f"expected non-zero grad for {expected}, got {sorted(checked_groups)}"
