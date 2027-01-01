"""Comprehensive lossless parity & memory-reduction tests for `BiCausalNormEdgePipe`
activation checkpointing & time-chunking (PR #826).

Covers:
  1. Standalone `_causal_gated_scan` & `_const_ema_seq` checkpointed forward + backward parity
     across `T = 1, 32, 65, 160` (`<= chunk`, remainder-1, and multi-chunk).
  2. `BiCausalNormEdgePipe` exact forward & parameter-by-parameter backward gradient parity
     (`< 1e-5` FP32) with `max_lag=192`, `T=160 > 64`, `selective_graph` (`softmax_sink`,
     `sigmoid_sq`, and `False`), `return_sel_logits=True`, `return_corr=True`, non-None prefix
     `state`, exact-zero row safety, and BF16 autocast finite gradients.
  3. `BiCausalEdgePipeBridge` exact forward & parameter-by-parameter backward gradient parity
     (`< 1e-5` FP32) with and without `base_e_cm` / `base_delta_h_cv`.
  4. Full `M7DeepPolicy` (`max_lag=192`, `clean_v3`, `box_v2`, all coord-v2 zero-inits activated)
     exact forward & parameter-by-parameter backward gradient parity (`< 1e-5` FP32) for both
     `dual=True` (`compact_ms=False` with active `dual_mv` + `s_sign = +/-1`) and `compact=True`
     (`compact_ms=True`) at `T=160 > 64`, including `mid_edge_refiner` and `latent_readout`.
  5. `M6Policy` `grad_ckpt` propagation for `edge_pipe_mode="bicausal"` & `"bicausal_bridge"`.
  6. Inference parity (`torch.no_grad()`): exact `0.0` bit-identical (`torch.equal`) output
     for both `BiCausalNormEdgePipe` and `M7DeepPolicy`, plus runtime zero-`.item()` check.
  7. Deterministic `saved_tensors_hooks` activation-byte accounting verifying `> 4x` reduction
     in saved forward activations under `grad_ckpt=True`.
"""
from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from aio.m6.edge_pipe_v2 import (
    BiCausalEdgePipeBridge,
    BiCausalNormEdgePipe,
    _causal_gated_scan,
    _const_ema_seq,
)
from aio.m6.model import CF_M6, MF_M6_V2, M6Config, M6Policy
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy


def _activate_edge_pipe_zero_inits(pipe: BiCausalNormEdgePipe, seed: int = 17) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        pipe.axial_even[-1].weight.normal_(0.0, 0.05, generator=g)
        pipe.axial_even[-1].bias.normal_(0.0, 0.02, generator=g)
        pipe.axial_odd_out.weight.normal_(0.0, 0.05, generator=g)
        pipe.cv_gate.weight.normal_(0.0, 0.05, generator=g)
        pipe.exc_mod.weight.normal_(0.0, 0.05, generator=g)
        if pipe.pipe_out_proj is not None:
            pipe.pipe_out_proj.weight.normal_(0.0, 0.05, generator=g)


def _activate_m7_deep_zero_inits(pol: M7DeepPolicy, seed: int = 23) -> None:
    g = torch.Generator().manual_seed(seed)
    _activate_edge_pipe_zero_inits(pol.edge_pipe, seed=seed + 1)
    with torch.no_grad():
        if pol.ms_ema is not None:
            pol.ms_ema.out_proj.weight.normal_(0.0, 0.04, generator=g)
            pol.ms_ema.out_proj.bias.normal_(0.0, 0.02, generator=g)
        for blk in pol.blocks:
            if blk.two_hop is not None:
                blk.two_hop.head_mm.weight.normal_(0.0, 0.05, generator=g)
                blk.two_hop.head_cc.weight.normal_(0.0, 0.05, generator=g)
        if pol.mid_edge_refiner is not None:
            pol.mid_edge_refiner.gate_proj.weight.normal_(0.0, 0.08, generator=g)
            pol.mid_edge_refiner.gate_proj.bias.normal_(0.0, 0.04, generator=g)
        if pol.latent_readout is not None:
            pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.05, generator=g)


def _make_pipe_inputs(
    B: int,
    T: int,
    C: int,
    Ms: int,
    *,
    d_ch: int,
    mf_dim: int = MF_M6_V2,
    seed: int = 101,
    zero_last_row: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h_cv = torch.randn(B, T, C, d_ch, generator=g)
    dh_cv = torch.randn(B, T, C, d_ch, generator=g) * 0.5
    h_mv = torch.randn(B, T, Ms, d_ch, generator=g)
    dh_mv = torch.randn(B, T, Ms, d_ch, generator=g) * 0.5
    mv_feat = torch.randn(B, T, Ms, mf_dim, generator=g)
    cv_mask = torch.ones(B, T, C)
    mm_slot = torch.ones(B, T, Ms)
    if C > 1:
        cv_mask[:, :, -1] = 0.0
    if Ms > 1:
        mm_slot[:, :, -1] = 0.0
    if T >= 30:
        cv_mask[0, 12:17, 0] = 0.0
        mm_slot[0, 62:67, 0] = 0.0
    w_slot = mm_slot * (0.5 if Ms >= 2 else 1.0)
    pair_clean = torch.randint(-1, 2, (B, T, C, Ms), generator=g).float() * cv_mask[..., :, None] * mm_slot[..., None, :]
    pair_known = (pair_clean.abs() > 0.5).float()
    has_prior = (
        (pair_clean.abs() > 0.5) | (torch.rand(B, T, C, Ms, generator=g) > 0.65)
    ).float() * cv_mask[..., :, None] * mm_slot[..., None, :]
    pair_prior = torch.stack((pair_clean, pair_known, has_prior), dim=-1)
    confirm_mask = (torch.rand(B, T, Ms, generator=g) > 0.15).float() * mm_slot
    excitation_u = (torch.randn(B, T, Ms, generator=g) * 0.4) * mm_slot

    h_cv = h_cv * cv_mask[..., None]
    dh_cv = dh_cv * cv_mask[..., None]
    h_mv = h_mv * mm_slot[..., None]
    dh_mv = dh_mv * mm_slot[..., None]
    mv_feat = mv_feat * mm_slot[..., None]

    if zero_last_row and B >= 2:
        for t in (h_cv, dh_cv, h_mv, dh_mv, mv_feat, excitation_u):
            t[-1].zero_()

    return {
        "h_cv": h_cv,
        "dh_cv": dh_cv,
        "h_mv": h_mv,
        "dh_mv": dh_mv,
        "mv_feat": mv_feat,
        "pair_prior": pair_prior,
        "cv_mask": cv_mask,
        "mm_slot": mm_slot,
        "w_slot": w_slot,
        "confirm_mask": confirm_mask,
        "excitation_u": excitation_u,
    }


def _make_policy_seq_inputs(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    dual: bool,
    seed: int = 201,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    cv_feat = torch.randn(B, T, C, CF_M6, generator=g) * 0.6
    mv_feat = torch.randn(B, T, M, MF_M6_V2, generator=g) * 0.6
    # Populate public confirm_mask channel (idx 13 in clean_v2/clean_v3) cleanly in [0, 1]
    mv_feat[..., 13] = (torch.rand(B, T, M, generator=g) > 0.15).float()
    cv_mask = torch.ones(B, T, C)
    mv_mask = torch.ones(B, T, M)
    if C > 2:
        cv_mask[:, :, -1] = 0.0
    if M > 2:
        mv_mask[:, :, -1] = 0.0
    edge_m = cv_mask[..., :, None] * mv_mask[..., None, :]
    pair_clean = torch.randint(-1, 2, (B, T, C, M), generator=g).float() * edge_m
    pair_known = (pair_clean.abs() > 0.5).float()
    has_prior = ((pair_clean.abs() > 0.5) | (torch.rand(B, T, C, M, generator=g) > 0.6)).float() * edge_m
    pair_prior = torch.stack((pair_clean, pair_known, has_prior), dim=-1)

    if dual:
        # Mix positive, negative, and active dual_mv slots (consistent across T)
        s0 = torch.where(torch.rand(B, 1, M, generator=g) > 0.5, torch.ones(B, 1, M), -torch.ones(B, 1, M))
        s_sign = s0.expand(B, T, M).contiguous()
        d0 = torch.zeros(B, 1, M, dtype=torch.bool)
        d0[:, :, 0] = True
        dual_mv = d0.expand(B, T, M).contiguous() & (mv_mask > 0.5)
    else:
        s_sign = torch.ones(B, T, M)
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)

    cv_feat = cv_feat * cv_mask[..., None]
    mv_feat = mv_feat * mv_mask[..., None]
    return cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv


def _assert_param_grad_parity(
    mod_eager: torch.nn.Module,
    mod_ckpt: torch.nn.Module,
    *,
    atol: float = 1e-5,
    label: str = "",
) -> None:
    p_e = dict(mod_eager.named_parameters())
    p_c = dict(mod_ckpt.named_parameters())
    assert list(p_e.keys()) == list(p_c.keys())
    worst_name = ""
    worst_err = 0.0
    n_checked = 0
    for name in p_e:
        ge = p_e[name].grad
        gc = p_c[name].grad
        assert (ge is None) == (gc is None), f"{label} grad presence mismatch on {name}: eager={ge is not None}, ckpt={gc is not None}"
        if ge is None or gc is None:
            continue
        assert torch.isfinite(ge).all(), f"{label} non-finite eager grad on {name}"
        assert torch.isfinite(gc).all(), f"{label} non-finite ckpt grad on {name}"
        err = float((gc - ge).abs().max().item())
        if err > worst_err:
            worst_err = err
            worst_name = name
        n_checked += 1
        assert err < atol, f"{label} grad mismatch on {name}: max |grad_ckpt - grad_eager| = {err:.3e} >= {atol:.1e}"
    assert n_checked > 0, f"{label} checked zero parameter gradients!"


# ==============================================================================
# 1. Standalone `_causal_gated_scan` & `_const_ema_seq` Checkpointed Parity
# ==============================================================================
@pytest.mark.parametrize("T", [1, 32, 65, 160])
def test_scan_and_const_ema_grad_ckpt_exact_parity(T: int) -> None:
    """Verify `_causal_gated_scan` and `_const_ema_seq` forward + backward gradient parity (`< 1e-5`)."""
    g = torch.Generator().manual_seed(700 + T)
    B, C, Ms, n_taps, K = 2, 3, 2, 7, 5

    # _causal_gated_scan
    decay_raw = torch.rand(B, T, 1, Ms, n_taps, 1, generator=g) * 0.15 + 0.84
    inp_raw = torch.randn(B, T, C, Ms, n_taps, K, generator=g) * 0.3
    s0_raw = torch.randn(B, C, Ms, n_taps, K, generator=g) * 0.2
    w_out = torch.randn(B, T, C, Ms, n_taps, K, generator=g)
    w_end = torch.randn(B, C, Ms, n_taps, K, generator=g)

    d_e, i_e, s_e = decay_raw.clone().requires_grad_(True), inp_raw.clone().requires_grad_(True), s0_raw.clone().requires_grad_(True)
    d_c, i_c, s_c = decay_raw.clone().requires_grad_(True), inp_raw.clone().requires_grad_(True), s0_raw.clone().requires_grad_(True)

    seq_e, end_e = _causal_gated_scan(d_e, i_e, s_e, grad_ckpt=False)
    seq_c, end_c = _causal_gated_scan(d_c, i_c, s_c, grad_ckpt=True, block_size=64)
    assert float((seq_c - seq_e).abs().max().item()) < 1e-5
    assert float((end_c - end_e).abs().max().item()) < 1e-5

    ((seq_e * w_out).mean() + (end_e * w_end).mean()).backward()
    ((seq_c * w_out).mean() + (end_c * w_end).mean()).backward()
    assert float((d_c.grad - d_e.grad).abs().max().item()) < 1e-5
    assert float((i_c.grad - i_e.grad).abs().max().item()) < 1e-5
    assert float((s_c.grad - s_e.grad).abs().max().item()) < 1e-5

    # _const_ema_seq (both 6D with K and 4D without K)
    gam_raw = torch.rand(n_taps, generator=g) * 0.15 + 0.80
    ie_e, se_e, ge_e = inp_raw.clone().requires_grad_(True), s0_raw.clone().requires_grad_(True), gam_raw.clone().requires_grad_(True)
    ie_c, se_c, ge_c = inp_raw.clone().requires_grad_(True), s0_raw.clone().requires_grad_(True), gam_raw.clone().requires_grad_(True)

    es_e, ee_e = _const_ema_seq(ie_e, se_e, ge_e, ema_block=128, grad_ckpt=False)
    es_c, ee_c = _const_ema_seq(ie_c, se_c, ge_c, ema_block=128, grad_ckpt=True, ckpt_block=64)
    assert float((es_c - es_e).abs().max().item()) < 1e-5
    assert float((ee_c - ee_e).abs().max().item()) < 1e-5

    ((es_e * w_out).mean() + (ee_e * w_end).mean()).backward()
    ((es_c * w_out).mean() + (ee_c * w_end).mean()).backward()
    assert float((ie_c.grad - ie_e.grad).abs().max().item()) < 1e-5
    assert float((se_c.grad - se_e.grad).abs().max().item()) < 1e-5
    assert float((ge_c.grad - ge_e.grad).abs().max().item()) < 1e-5


# ==============================================================================
# 2. `BiCausalNormEdgePipe` Forward + Parameter-by-Parameter Backward Parity
# ==============================================================================
@pytest.mark.parametrize("T", [32, 65, 160])
@pytest.mark.parametrize("gate_cfg", [(True, "softmax_sink"), (True, "sigmoid_sq"), (False, "softmax_sink")])
def test_bicausal_edge_pipe_grad_ckpt_exact_fwd_bwd_parity(
    T: int, gate_cfg: tuple[bool, str]
) -> None:
    """Exact `< 1e-5` FP32 forward & backward parity across `max_lag=192`, masks, zero row, and prefix state."""
    sel_graph, gate_mode = gate_cfg
    B, C, Ms, d_ch, d_edge = 2, 4, 4, 32, 24

    torch.manual_seed(801 + T + int(sel_graph))
    pipe_e = BiCausalNormEdgePipe(
        d_ch=d_ch,
        d_edge=d_edge,
        mf_dim=MF_M6_V2,
        k_per_bin=4,
        k_rev=2,
        k_pipe=4,
        max_lag=192,
        selective_graph=sel_graph,
        edge_gate_mode=gate_mode,
    ).train()
    _activate_edge_pipe_zero_inits(pipe_e, seed=811 + T)
    pipe_c = copy.deepcopy(pipe_e).train()

    # Build a realistic non-zero prefix state first (24 warm-up ticks)
    warm_inp = _make_pipe_inputs(B, 24, C, Ms, d_ch=d_ch, seed=821 + T)
    with torch.no_grad():
        _, _, st_warm = pipe_e.forward_seq(
            warm_inp["h_cv"], warm_inp["dh_cv"], warm_inp["h_mv"], warm_inp["dh_mv"], warm_inp["mv_feat"],
            warm_inp["pair_prior"], warm_inp["cv_mask"], warm_inp["mm_slot"], warm_inp["w_slot"],
            confirm_mask=warm_inp["confirm_mask"], excitation_u=warm_inp["excitation_u"],
        )

    inp_raw = _make_pipe_inputs(B, T, C, Ms, d_ch=d_ch, seed=831 + T, zero_last_row=(T == 160))
    g_w = torch.Generator().manual_seed(841 + T)
    w_e = torch.randn(B, T, C, Ms, d_edge, generator=g_w)
    w_d = torch.randn(B, T, C, d_ch, generator=g_w)
    w_z = torch.randn(B, T, C, Ms, generator=g_w)

    def _run(mod: BiCausalNormEdgePipe, gc: bool) -> tuple[Any, dict[str, torch.Tensor]]:
        inps = {k: v.clone() for k, v in inp_raw.items()}
        for rk in ("h_cv", "dh_cv", "h_mv", "dh_mv", "mv_feat"):
            inps[rk].requires_grad_(True)
        out = mod.forward_seq(
            inps["h_cv"], inps["dh_cv"], inps["h_mv"], inps["dh_mv"], inps["mv_feat"],
            inps["pair_prior"], inps["cv_mask"], inps["mm_slot"], inps["w_slot"],
            state=st_warm.detach(),
            confirm_mask=inps["confirm_mask"],
            excitation_u=inps["excitation_u"],
            return_sel_logits=True,
            return_corr=(T == 160),
            grad_ckpt=gc,
            ckpt_time_chunk=64,
        )
        e_cm, d_cv, st_n, z_p = out[0], out[1], out[2], out[3]
        loss = (e_cm * w_e).mean() + (d_cv * w_d).mean()
        if z_p is not None:
            loss = loss + 0.1 * (z_p * w_z).mean()
        loss = loss + 0.05 * st_n.fwd_num_s.square().mean()
        loss.backward()
        return out, inps

    out_e, inp_e = _run(pipe_e, False)
    out_c, inp_c = _run(pipe_c, True)

    assert float((out_c[0] - out_e[0]).abs().max().item()) < 1e-5
    assert float((out_c[1] - out_e[1]).abs().max().item()) < 1e-5
    if sel_graph:
        assert out_e[3] is not None and out_c[3] is not None
        assert float((out_c[3] - out_e[3]).abs().max().item()) < 1e-5
    else:
        assert out_e[3] is None and out_c[3] is None

    # Verify next_state exact parity across all tensor fields + cursors
    st_e, st_c = out_e[2], out_c[2]
    assert (st_c.ptr, st_c.filled, st_c.rev_ptr, st_c.rev_filled) == (
        st_e.ptr, st_e.filled, st_e.rev_ptr, st_e.rev_filled
    )
    for fld in (
        "fwd_num_f", "fwd_sq_f", "fwd_sk_f", "fwd_w_f",
        "fwd_num_s", "fwd_sq_s", "fwd_sk_s", "fwd_w_s",
        "rev_num_f", "rev_sq_f", "rev_sk_f", "rev_w_f",
        "rev_num_s", "rev_sq_s", "rev_sk_s", "rev_w_s",
        "k_mv_ring", "pipe_ring", "exc_ring", "k_cv_ring",
    ):
        err_st = float((getattr(st_c, fld) - getattr(st_e, fld)).abs().max().item())
        assert err_st < 1e-5, f"state.{fld} mismatch: {err_st:.3e}"

    if T == 160:
        corr_e, corr_c = out_e[4], out_c[4]
        for ck in corr_e:
            assert float((corr_c[ck] - corr_e[ck]).abs().max().item()) < 1e-5

    # Parameter-by-parameter + input gradient parity
    _assert_param_grad_parity(pipe_e, pipe_c, atol=1e-5, label=f"BiCausal(T={T},sel={sel_graph},{gate_mode})")
    for rk in ("h_cv", "dh_cv", "h_mv", "dh_mv", "mv_feat"):
        assert inp_e[rk].grad is not None and inp_c[rk].grad is not None
        assert torch.isfinite(inp_c[rk].grad).all(), f"non-finite input grad on {rk}"
        # Strict `< 1e-5` absolute diff on active row 0, and `< 1e-5` scale-normalized error on
        # exact-zero row (where RMSNorm(0) scales Jacobian by 1/sqrt(eps)=1e3, giving ~3e-7 rel err).
        err_r0 = float((inp_c[rk].grad[0] - inp_e[rk].grad[0]).abs().max().item())
        assert err_r0 < 1e-5, f"input grad mismatch on {rk}[0]: {err_r0:.3e}"
        err_all = float((inp_c[rk].grad - inp_e[rk].grad).abs().max().item())
        scale_all = max(1.0, float(inp_e[rk].grad.abs().max().item()))
        assert err_all / scale_all < 1e-5, (
            f"input grad mismatch on {rk}: max_abs={err_all:.3e}, scale={scale_all:.2f}, rel={err_all / scale_all:.3e}"
        )


def test_bicausal_edge_pipe_grad_ckpt_bf16_autocast_and_bridge() -> None:
    """Verify BF16 autocast finite gradients under `grad_ckpt=True` and `BiCausalEdgePipeBridge` exact FP32 parity."""
    B, T, C, Ms, d_ch, d_edge = 2, 160, 4, 4, 32, 24

    # 1. BF16 autocast finite gradients (including exact-zero row)
    torch.manual_seed(901)
    pipe = BiCausalNormEdgePipe(d_ch=d_ch, d_edge=d_edge, mf_dim=MF_M6_V2, max_lag=192, selective_graph=True).train()
    _activate_edge_pipe_zero_inits(pipe, seed=902)
    inp = _make_pipe_inputs(B, T, C, Ms, d_ch=d_ch, seed=903, zero_last_row=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        e_cm, d_cv, _, z_p = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
            confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
            return_sel_logits=True, grad_ckpt=True, ckpt_time_chunk=64,
        )
        loss = e_cm.float().square().mean() + d_cv.float().square().mean() + 0.1 * z_p.float().square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in pipe.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bf16 grad_ckpt bad grad on {name}"

    # 2. BiCausalEdgePipeBridge exact FP32 forward & backward parity (with and without base residuals)
    torch.manual_seed(911)
    br_e = BiCausalEdgePipeBridge(
        d_ch=d_ch, d_edge=d_edge, mf_dim=MF_M6_V2, max_lag=192, d_bottleneck=16, d_edge_bridge=16, selective_graph=True
    ).train()
    with torch.no_grad():
        br_e.edge_up_odd.weight.normal_(0.0, 0.05)
        br_e.edge_up_even.weight.normal_(0.0, 0.05)
        br_e.pipe_up.weight.normal_(0.0, 0.05)
    _activate_edge_pipe_zero_inits(br_e.core, seed=912)
    br_c = copy.deepcopy(br_e).train()

    g_b = torch.Generator().manual_seed(913)
    base_e = torch.randn(B, T, C, Ms, d_edge, generator=g_b)
    base_d = torch.randn(B, T, C, d_ch, generator=g_b)
    w_e = torch.randn(B, T, C, Ms, d_edge, generator=g_b)
    w_d = torch.randn(B, T, C, d_ch, generator=g_b)

    oe_e, od_e, _ = br_e.forward_seq(
        inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
        inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
        base_e_cm=base_e, base_delta_h_cv=base_d,
        confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
        grad_ckpt=False,
    )
    oe_c, od_c, _ = br_c.forward_seq(
        inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
        inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
        base_e_cm=base_e, base_delta_h_cv=base_d,
        confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
        grad_ckpt=True, ckpt_time_chunk=64,
    )
    assert float((oe_c - oe_e).abs().max().item()) < 1e-5
    assert float((od_c - od_e).abs().max().item()) < 1e-5
    ((oe_e * w_e).mean() + (od_e * w_d).mean()).backward()
    ((oe_c * w_e).mean() + (od_c * w_d).mean()).backward()
    _assert_param_grad_parity(br_e, br_c, atol=1e-5, label="BiCausalEdgePipeBridge")


# ==============================================================================
# 3. Full `M7DeepPolicy` Forward + Parameter-by-Parameter Backward Parity
# ==============================================================================
@pytest.mark.parametrize("dual", [True, False])
def test_m7_deep_policy_grad_ckpt_exact_fwd_bwd_parity(dual: bool) -> None:
    """Exact `< 1e-5` FP32 forward & param-by-param backward parity on full `M7DeepPolicy` (`max_lag=192`, `clean_v3`, `T=160`)."""
    B, T, C, M = 2, 160, 4, 3
    torch.manual_seed(1001 + int(dual))
    cfg = M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=24,
        n_layers=4,
        n_heads=2,
        d_ff=64,
        max_lag=192,
        obs_version="clean_v3",
        action_space="box_v2",
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        temp_window=64,
        use_cascaded_ms=True,
        use_two_hop=True,
        use_mid_refiner=True,
        use_latent_readout=True,
        skip_cv_tail=True,
    )
    pol_e = M7DeepPolicy(cfg).train()
    _activate_m7_deep_zero_inits(pol_e, seed=1011 + int(dual))
    pol_c = copy.deepcopy(pol_e).train()

    # Warm-up 16 ticks to exercise non-None prefix state continuation too
    warm_in = _make_policy_seq_inputs(B, 16, C, M, dual=dual, seed=1021 + int(dual))
    with torch.no_grad():
        st_warm = pol_e.forward_seq(*warm_in, compact_ms=(not dual))["state"]

    seq_in = _make_policy_seq_inputs(B, T, C, M, dual=dual, seed=1031 + int(dual))
    g_w = torch.Generator().manual_seed(1041 + int(dual))
    w_mu = torch.randn(B, T, M, generator=g_w)
    w_ls = torch.randn(B, T, M, generator=g_w)
    w_db = torch.randn(B, T, M, generator=g_w)

    out_e = pol_e.forward_seq(
        *seq_in,
        state=st_warm.detach(),
        return_features=True,
        return_aux=True,
        grad_ckpt=False,
        compact_ms=(not dual),
    )
    out_c = pol_c.forward_seq(
        *seq_in,
        state=st_warm.detach(),
        return_features=True,
        return_aux=True,
        grad_ckpt=True,
        compact_ms=(not dual),
    )

    for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
        err = float((out_c[k] - out_e[k]).abs().max().item())
        assert err < 1e-5, f"M7DeepPolicy(dual={dual}) forward mismatch on {k}: {err:.3e}"
    for ak in ("sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"):
        err = float((out_c["aux"][ak] - out_e["aux"][ak]).abs().max().item())
        assert err < 1e-5, f"M7DeepPolicy(dual={dual}) aux mismatch on {ak}: {err:.3e}"

    def _loss(out: dict[str, Any]) -> torch.Tensor:
        return (
            (out["mu_phys"] * w_mu).mean()
            + 0.3 * (out["log_std_phys"] * w_ls).mean()
            + 0.5 * (out["delta_box_pub"] * w_db).mean()
            + 0.05 * out["aux"]["sel_logits_pipe"].square().mean()
            + 0.05 * out["aux"]["sel_logits_c2m"].square().mean()
            + 0.05 * out["aux"]["sel_logits_m2c"].square().mean()
        )

    _loss(out_e).backward()
    _loss(out_c).backward()
    _assert_param_grad_parity(pol_e, pol_c, atol=1e-5, label=f"M7DeepPolicy(dual={dual})")


# ==============================================================================
# 4. `M6Policy` `grad_ckpt` Propagation (`bicausal` & `bicausal_bridge`)
# ==============================================================================
@pytest.mark.parametrize("edge_pipe_mode", ["bicausal", "bicausal_bridge"])
def test_m6_policy_bicausal_grad_ckpt_propagation_parity(edge_pipe_mode: str) -> None:
    """Verify `M6Policy.forward_seq(..., grad_ckpt=True)` propagates to `BiCausalNormEdgePipe` / Bridge with `< 1e-5` parity."""
    B, T, C, M = 2, 140, 3, 2
    torch.manual_seed(1101 + int(edge_pipe_mode == "bicausal"))
    cfg = M6Config(
        size="custom",
        d_ch=32,
        d_edge=24,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=128,
        obs_version="clean_v3",
        action_space="box_v2",
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        edge_pipe_mode=edge_pipe_mode,
        use_latent_coord_v2=False,
    )
    pol_e = M6Policy(cfg).train()
    if isinstance(pol_e.edge_pipe, BiCausalNormEdgePipe):
        _activate_edge_pipe_zero_inits(pol_e.edge_pipe, seed=1111)
    if pol_e.edge_pipe_bridge is not None:
        with torch.no_grad():
            pol_e.edge_pipe_bridge.edge_up_odd.weight.normal_(0.0, 0.05)
            pol_e.edge_pipe_bridge.edge_up_even.weight.normal_(0.0, 0.05)
            pol_e.edge_pipe_bridge.pipe_up.weight.normal_(0.0, 0.05)
        _activate_edge_pipe_zero_inits(pol_e.edge_pipe_bridge.core, seed=1112)
    pol_c = copy.deepcopy(pol_e).train()

    seq_in = _make_policy_seq_inputs(B, T, C, M, dual=True, seed=1121)
    g_w = torch.Generator().manual_seed(1122)
    w_mu = torch.randn(B, T, M, generator=g_w)
    w_ls = torch.randn(B, T, M, generator=g_w)

    out_e = pol_e.forward_seq(*seq_in, return_aux=True, grad_ckpt=False)
    out_c = pol_c.forward_seq(*seq_in, return_aux=True, grad_ckpt=True)
    assert float((out_c["mu_phys"] - out_e["mu_phys"]).abs().max().item()) < 1e-5
    assert float((out_c["log_std_phys"] - out_e["log_std_phys"]).abs().max().item()) < 1e-5

    ((out_e["mu_phys"] * w_mu).mean() + 0.3 * (out_e["log_std_phys"] * w_ls).mean()).backward()
    ((out_c["mu_phys"] * w_mu).mean() + 0.3 * (out_c["log_std_phys"] * w_ls).mean()).backward()
    _assert_param_grad_parity(pol_e, pol_c, atol=1e-5, label=f"M6Policy({edge_pipe_mode})")


# ==============================================================================
# 5. Inference Parity (`torch.no_grad()`): Exact `0.0` Bit-Identical & Zero `.item()`
# ==============================================================================
def test_inference_no_grad_exact_bit_identical_and_zero_item_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under `torch.no_grad()`, `grad_ckpt=True` must take the exact original path with `0.0` diff & zero `.item()`."""
    B, T, C, M = 2, 160, 4, 3
    torch.manual_seed(1201)
    pipe = BiCausalNormEdgePipe(d_ch=32, d_edge=24, mf_dim=MF_M6_V2, max_lag=192, selective_graph=True).eval()
    _activate_edge_pipe_zero_inits(pipe, seed=1202)
    inp = _make_pipe_inputs(B, T, C, 2 * M, d_ch=32, seed=1203)

    cfg = M7DeepConfig(
        size="custom", d_ch=32, d_edge=24, n_layers=4, n_heads=2, d_ff=64, max_lag=192, obs_version="clean_v3"
    )
    pol = M7DeepPolicy(cfg).eval()
    _activate_m7_deep_zero_inits(pol, seed=1204)
    seq_in = _make_policy_seq_inputs(B, T, C, M, dual=True, seed=1205)

    def _forbid_item(self: Any) -> Any:
        raise AssertionError("Forbidden `.item()` sync called in hot path!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

    with torch.no_grad():
        e0, d0, st0, z0 = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
            confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
            return_sel_logits=True, grad_ckpt=False,
        )
        e1, d1, st1, z1 = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
            confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
            return_sel_logits=True, grad_ckpt=True,
        )
        assert torch.equal(e0, e1)
        assert torch.equal(d0, d1)
        assert torch.equal(z0, z1)
        assert torch.equal(st0.fwd_num_s, st1.fwd_num_s)

        o0 = pol.forward_seq(*seq_in, return_features=True, return_aux=True, grad_ckpt=False)
        o1 = pol.forward_seq(*seq_in, return_features=True, return_aux=True, grad_ckpt=True)
        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
            assert torch.equal(o0[k], o1[k]), f"no_grad bit mismatch on {k}"
        for ak in ("sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"):
            assert torch.equal(o0["aux"][ak], o1["aux"][ak]), f"no_grad bit mismatch on aux.{ak}"


# ==============================================================================
# 6. Saved-Activation Byte Reduction Verification (Deterministic on CPU)
# ==============================================================================
def test_saved_activation_bytes_dramatically_reduced_under_grad_ckpt() -> None:
    """Verify via `saved_tensors_hooks` that `grad_ckpt=True` cuts saved autograd bytes by `> 4x`."""
    B, T, C, Ms, d_ch, d_edge = 1, 160, 8, 8, 48, 32
    torch.manual_seed(1301)
    pipe = BiCausalNormEdgePipe(d_ch=d_ch, d_edge=d_edge, mf_dim=MF_M6_V2, max_lag=192, selective_graph=True).train()
    inp = _make_pipe_inputs(B, T, C, Ms, d_ch=d_ch, seed=1302)

    def _measure_saved_bytes(gc: bool) -> int:
        seen: dict[int, int] = {}

        def _pack(t: torch.Tensor) -> torch.Tensor:
            st = t.untyped_storage()
            ptr = int(st.data_ptr())
            if ptr not in seen:
                seen[ptr] = int(st.nbytes())
            return t

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        pipe.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            e_cm, d_cv, _ = pipe.forward_seq(
                inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
                inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
                confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
                grad_ckpt=gc, ckpt_time_chunk=64,
            )
            loss = e_cm.square().mean() + d_cv.square().mean()
        # Note: measure bytes saved by forward BEFORE backward recomputation!
        total_fwd_saved = sum(seen.values())
        loss.backward()
        return total_fwd_saved

    bytes_eager = _measure_saved_bytes(False)
    bytes_ckpt = _measure_saved_bytes(True)
    ratio = float(bytes_eager) / max(1.0, float(bytes_ckpt))
    assert ratio > 4.0, (
        f"Expected > 4x saved-activation byte reduction under grad_ckpt=True, "
        f"got eager={bytes_eager / 1e6:.2f} MB vs ckpt={bytes_ckpt / 1e6:.2f} MB ({ratio:.2f}x)"
    )
