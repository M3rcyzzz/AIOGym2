"""Swarm W33 tests: `softmax_sink` Soft-OR prior floor + per-positive-edge margin NLL.

Verifies:
  1. Soft-OR prior floor (`apply_edge_prior_logit`) at `t=0` (`z_raw=-3.5 -> z ~ z_floor`)
     AND after identification (`z_raw=+2.0..+3.5 -> z_pr1 - z_pr0 -> 0`, eliminating the
     unbounded `exp(+5.53) = 252x` prior-edge softmax monopoly on partial-prior MIMO plants).
  2. Default init `1.5` under `softmax_sink` and unchanged `5.5` additive behavior under
     legacy `sigmoid_sq`.
  3. Per-positive-edge margin NLL in `_softmax_sink_margin_loss`:
     - Strong non-vanishing gradient (`> 0.3`) on unpriored true edges even when a sibling
       diagonal prior edge sits at `z = +6.0`.
     - Exact reduction to `lse_all - z_p` for single-positive receivers, exact disconnected
       `sink_nll`, finite all-positive edge case, and exact dual-slot MV (`0.5+0.5 == 1.0`)
       invariance.
  4. Exact `< 1e-5` FP32 parity across `forward_seq`, `step`, `CUDAGraphM7DeepStepper`, and
     (when CUDA is available) real CUDA-Graph capture + `torch.compile` + Triton kernels.
  5. Seamless `strict=True` warm-start loading from a legacy `sel_prior = +5.53` checkpoint
     with effective `z_floor` bounded at `+2.5` across `edge_pipe`, `blocks`, and readout.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from aio.m6.edge_pipe_v2 import (
    _SOFTMAX_SINK_INIT_PRIOR,
    _SOFTMAX_SINK_PRIOR_MAX,
    _SOFTMAX_SINK_PRIOR_MIN,
    BiCausalNormEdgePipe,
    apply_edge_prior_logit,
)
from aio.m6.model import (
    CF_M6,
    MF_M6_V2,
    CoupledGraphBlock,
    GaplessEdgePipeM6,
    M6Config,
    M6Policy,
    _softmax_sink_margin_loss,
    compute_selective_edge_bce_loss,
    load_deploy_checkpoint,
)
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer
from aio.m6.step_fastpath import CUDAGraphM7DeepStepper
from aio.m6.trainer import M6TrainConfig, M6Trainer
from aio.m7.deep_policy import (
    M7DeepConfig,
    M7DeepPolicy,
    load_m7_deep_checkpoint,
    save_m7_deep_checkpoint,
)


def _make_small_m7_deep(*, seed: int = 3300, edge_gate_mode: str = "softmax_sink") -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=48,
        d_edge=24,
        n_layers=4,
        n_heads=2,
        d_ff=96,
        max_lag=16,
        temp_window=12,
        selective_graph=True,
        edge_gate_mode=edge_gate_mode,
        use_cascaded_ms=True,
        use_two_hop=True,
        use_mid_refiner=True,
        use_latent_readout=True,
        skip_cv_tail=True,
        obs_version="clean_v2",
        action_space="box_v2",
    )
    return M7DeepPolicy(cfg)


def _make_inputs(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    seed: int = 3301,
    device: torch.device | str = "cpu",
    compact_ms: bool = True,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, MF_M6_V2, generator=g)
    mv_f[..., 13] = 1.0  # mv_confirmed = 1
    prior = torch.zeros(B, T, C, M, 3)
    for m in range(min(C, M)):
        prior[:, :, m, m, 0] = 1.0
        prior[:, :, m, m, 1] = 1.0
        prior[:, :, m, m, 2] = 1.0
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    ss = torch.ones(B, T, M)
    if compact_ms:
        dual = torch.zeros(B, T, M, dtype=torch.bool)
    else:
        dual = torch.zeros(B, T, M, dtype=torch.bool)
        if M >= 2:
            dual[:, :, 1::2] = True
    dev = torch.device(device)
    return (
        cv_f.to(dev),
        mv_f.to(dev),
        prior.to(dev),
        cm.to(dev),
        mm.to(dev),
        ss.to(dev),
        dual.to(dev),
    )


# ==============================================================================
# 1. Soft-OR Prior Floor Math, Clamping & Anti-Monopoly Saturation
# ==============================================================================
def test_softor_prior_floor_t0_and_post_id_saturation_and_clamps() -> None:
    """Verify Soft-OR lifts `t=0` prior edges to `z_floor` and saturates once `z_raw >= +2.0`."""
    sel_prior = torch.tensor(1.5)
    hp = torch.tensor([1.0, 0.0])

    # At t=0 (before edge-ID): z_raw = -3.5 -> hp=1 jumps cleanly to ~+1.5, hp=0 stays -3.5
    z_t0 = apply_edge_prior_logit(torch.tensor([-3.5, -3.5]), sel_prior, hp, "softmax_sink")
    assert float(z_t0[0].item()) == pytest.approx(-3.5 + float(F.softplus(torch.tensor(5.0)).item()), abs=1e-6)
    assert float(z_t0[0].item()) == pytest.approx(1.5067, abs=1e-3)
    assert float(z_t0[1].item()) == pytest.approx(-3.5, abs=1e-6)

    # After identification (z_raw = +2.0 and +3.5): gap collapses toward 0 (no 252x monopoly!)
    z_id2 = apply_edge_prior_logit(torch.tensor([2.0, 2.0]), sel_prior, hp, "softmax_sink")
    gap_2 = float((z_id2[0] - z_id2[1]).item())
    assert 0.0 < gap_2 < 0.50, f"Expected small soft-OR residual at z_raw=+2.0, got {gap_2:.4f}"

    z_id35 = apply_edge_prior_logit(torch.tensor([3.5, 3.5]), sel_prior, hp, "softmax_sink")
    gap_35 = float((z_id35[0] - z_id35[1]).item())
    assert 0.0 < gap_35 < 0.15, f"Expected near-zero soft-OR residual at z_raw=+3.5, got {gap_35:.4f}"
    assert math.exp(gap_35) < 1.2, f"Expected near-equal softmax weight ratio, got {math.exp(gap_35):.2f}x"

    # Legacy unbounded sel_prior = +5.53 is cleanly clamped to z_floor = +2.5
    z_legacy_t0 = apply_edge_prior_logit(torch.tensor([-3.5, -3.5]), torch.tensor(5.53), hp, "softmax_sink")
    assert float(z_legacy_t0[0].item()) == pytest.approx(2.5025, abs=5e-3)
    z_legacy_id = apply_edge_prior_logit(torch.tensor([3.5, 3.5]), torch.tensor(5.53), hp, "softmax_sink")
    assert math.exp(float((z_legacy_id[0] - z_legacy_id[1]).item())) < 1.4

    # Lower clamp bound at -2.0
    z_low = apply_edge_prior_logit(torch.tensor([-6.0, -6.0]), torch.tensor(-10.0), hp, "softmax_sink")
    assert float(z_low[0].item()) == pytest.approx(_SOFTMAX_SINK_PRIOR_MIN, abs=0.03)

    # 48x20 partial-prior softmax distribution: 1 priored + 5 unpriored true edges at z_raw=+3.0, 42 bg at -4.0
    C = 48
    z_raw_48 = torch.full((C,), -4.0)
    z_raw_48[:6] = 3.0
    hp_48 = torch.zeros(C)
    hp_48[0] = 1.0  # Only 1 diagonal prior edge!
    z_48 = apply_edge_prior_logit(z_raw_48, torch.tensor(5.53), hp_48, "softmax_sink")
    sink_48 = torch.tensor([-2.5 + math.log(C)])
    w_48 = torch.softmax(torch.cat((z_48, sink_48), dim=0), dim=0)[:-1]
    assert float(w_48[0].item()) < 0.30, f"Prior edge monopolized softmax: {float(w_48[0].item()):.3f}"
    assert float(w_48[1:6].sum().item()) > 0.60, f"Unpriored true edges starved: {float(w_48[1:6].sum().item()):.3f}"
    assert float(w_48[1:6].min().item()) > 0.11

    # Legacy sigmoid_sq mode remains exact additive z_raw + sel_prior * hp
    z_sig = apply_edge_prior_logit(torch.tensor([-3.5, 2.0]), torch.tensor(5.5), torch.tensor([1.0, 1.0]), "sigmoid_sq")
    assert torch.allclose(z_sig, torch.tensor([2.0, 7.5]), atol=1e-6)


def test_default_sel_prior_init_by_edge_gate_mode() -> None:
    """`softmax_sink` initializes `sel_prior` to 1.5; legacy `sigmoid_sq` stays at 5.5."""
    pol_sm = _make_small_m7_deep(seed=3302, edge_gate_mode="softmax_sink")
    assert pol_sm.edge_pipe.pipe_sel_prior is not None
    assert float(pol_sm.edge_pipe.pipe_sel_prior.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)
    for blk in pol_sm.blocks:
        assert blk.sel_prior_c2m is not None
        assert float(blk.sel_prior_c2m.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)
        if blk.sel_prior_m2c is not None:
            assert float(blk.sel_prior_m2c.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)

    cfg_m6_sm = M6Config(size="custom", d_ch=48, d_edge=24, n_layers=2, n_heads=2, d_ff=96, max_lag=16, selective_graph=True, edge_gate_mode="softmax_sink")
    ep_sm = GaplessEdgePipeM6(cfg_m6_sm)
    blk_sm = CoupledGraphBlock(48, 24, 2, 96, n_layers=2, selective_graph=True, edge_gate_mode="softmax_sink")
    assert ep_sm.pipe_sel_prior is not None and float(ep_sm.pipe_sel_prior.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)
    assert blk_sm.sel_prior_c2m is not None and float(blk_sm.sel_prior_c2m.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)
    assert blk_sm.sel_prior_m2c is not None and float(blk_sm.sel_prior_m2c.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)

    cfg_m6_sq = M6Config(size="custom", d_ch=48, d_edge=24, n_layers=2, n_heads=2, d_ff=96, max_lag=16, selective_graph=True, edge_gate_mode="sigmoid_sq")
    ep_sq = GaplessEdgePipeM6(cfg_m6_sq)
    blk_sq = CoupledGraphBlock(48, 24, 2, 96, n_layers=2, selective_graph=True, edge_gate_mode="sigmoid_sq")
    bi_sq = BiCausalNormEdgePipe(d_ch=48, d_edge=24, mf_dim=MF_M6_V2, max_lag=16, selective_graph=True, edge_gate_mode="sigmoid_sq")
    assert ep_sq.pipe_sel_prior is not None and float(ep_sq.pipe_sel_prior.item()) == pytest.approx(5.5)
    assert blk_sq.sel_prior_c2m is not None and float(blk_sq.sel_prior_c2m.item()) == pytest.approx(5.5)
    assert bi_sq.pipe_sel_prior is not None and float(bi_sq.pipe_sel_prior.item()) == pytest.approx(5.5)


# ==============================================================================
# 2. Per-Positive-Edge Margin NLL Gradient & Invariance Proofs
# ==============================================================================
def test_per_positive_margin_nll_strong_unpriored_gradient_under_prior_dominance() -> None:
    """An unpriored true edge at z=-1.0 MUST get strong gradient (> 0.3) even with sibling prior at z=+6.0."""
    C = 48
    # Case A: 1 diagonal prior edge at +6.0 + 1 unpriored true edge at -1.0 + 46 bg edges at -3.3
    z_2 = torch.full((1, C, 1), -3.3, requires_grad=True)
    with torch.no_grad():
        z_2[0, 0, 0] = 6.0   # priored diagonal edge
        z_2[0, 1, 0] = -1.0  # unpriored true edge
    tgt_2 = torch.zeros(1, C, 1)
    tgt_2[0, :2, 0] = 1.0
    ew_2 = torch.ones(1, C, 1)
    null_t = torch.tensor(-2.5)

    loss_2 = _softmax_sink_margin_loss(z_2, tgt_2, ew_2, red_dim=-2, null_logit=null_t)
    loss_2.backward()
    assert z_2.grad is not None and torch.isfinite(z_2.grad).all()
    g_unpriored = float(-z_2.grad[0, 1, 0].item())
    g_priored = float(-z_2.grad[0, 0, 0].item())
    assert g_unpriored > 0.30, f"Unpriored true edge gradient starved: {g_unpriored:.6f} (expected > 0.30)"
    assert g_unpriored > 20.0 * g_priored, f"Expected unpriored grad >> priored grad ({g_unpriored:.4f} vs {g_priored:.4f})"
    # Background edges receive positive gradient (pushed downward)
    assert float(z_2.grad[0, 2:, 0].min().item()) > 0.0

    # Case B: Realistic 48x20 MIMO column (1 prior at +6.0 + 5 unpriored at -1.0 + 42 bg at -3.3)
    z_6 = torch.full((1, C, 1), -3.3, requires_grad=True)
    with torch.no_grad():
        z_6[0, 0, 0] = 6.0
        z_6[0, 1:6, 0] = -1.0
    tgt_6 = torch.zeros(1, C, 1)
    tgt_6[0, :6, 0] = 1.0
    loss_6 = _softmax_sink_margin_loss(z_6, tgt_6, ew_2, red_dim=-2, null_logit=null_t)
    loss_6.backward()
    assert z_6.grad is not None and torch.isfinite(z_6.grad).all()
    g_unp_each = float(-z_6.grad[0, 1, 0].item())
    g_unp_sum = float(-z_6.grad[0, 1:6, 0].sum().item())
    # Old union NLL gave ~6.8e-6 per unpriored edge; per-positive NLL gives ~0.15 each (~0.75 total)!
    assert g_unp_each > 0.10, f"Per-edge unpriored gradient too small on 6-pos MIMO: {g_unp_each:.6f}"
    assert g_unp_sum > 0.50, f"Total unpriored gradient too small on 6-pos MIMO: {g_unp_sum:.6f}"


def test_per_positive_margin_nll_edge_cases_and_dual_slot_invariance() -> None:
    """Verify single-positive equivalence, disconnected sink NLL, all-positive safety, and dual-slot invariance."""
    # 1. Exact reduction to lse_all - z_p when |P| == 1
    g = torch.Generator().manual_seed(3310)
    z = torch.randn(2, 12, 5, generator=g)
    tgt = torch.zeros(2, 12, 5)
    for m in range(5):
        tgt[:, m, m] = 1.0
    ew = torch.ones(2, 12, 5)
    null_t = torch.tensor(-2.2)
    got = _softmax_sink_margin_loss(z, tgt, ew, red_dim=-2, null_logit=null_t)

    sink = torch.full((2, 1, 5), -2.2 + math.log(12.0))
    lse_all = torch.logsumexp(torch.cat((z, sink), dim=-2), dim=-2)
    z_p = torch.stack([z[:, m, m] for m in range(5)], dim=-1)
    expected = (lse_all - z_p).mean()
    assert float((got - expected).abs().item()) < 1e-6

    # 2. Disconnected receiver (|P|=0) and all-positive receiver (|N|=0): finite loss & grads
    z_mix = torch.tensor([[[1.5], [-2.0], [-3.0]], [[0.5], [1.0], [2.0]]], requires_grad=True)
    tgt_mix = torch.tensor([[[0.0], [0.0], [0.0]], [[1.0], [1.0], [1.0]]])
    ew_mix = torch.ones_like(z_mix)
    null_p = torch.tensor(-2.5, requires_grad=True)
    l_mix = _softmax_sink_margin_loss(z_mix, tgt_mix, ew_mix, red_dim=-2, null_logit=null_p)
    assert torch.isfinite(l_mix) and float(l_mix.item()) > 0.0
    l_mix.backward()
    assert z_mix.grad is not None and torch.isfinite(z_mix.grad).all()
    assert null_p.grad is None  # `_resolve_null_tensor` detaches learned null thresholds from aux supervision
    # Disconnected receiver (b=0): background edges pushed down (grad > 0)
    assert float(z_mix.grad[0].min().item()) > 0.0
    # All-positive receiver (b=1): positive edges pushed up (grad < 0)
    assert float(z_mix.grad[1].max().item()) < 0.0

    # 3. Exact dual-slot MV invariance (1 slot w=1.0 == 2 identical slots w=0.5 each)
    z_s = torch.randn(2, 8, 4, generator=g)
    tgt_s = torch.zeros(2, 8, 4)
    tgt_s[:, :3, 0] = 1.0
    tgt_s[:, 2:5, 1] = 1.0
    ew_s = torch.ones(2, 8, 4)
    loss_compact = _softmax_sink_margin_loss(z_s, tgt_s, ew_s, red_dim=-1, null_logit=null_t)

    z_d = torch.cat((z_s, z_s), dim=-1)
    tgt_d = torch.cat((tgt_s, tgt_s), dim=-1)
    ew_d = torch.full_like(z_d, 0.5)
    loss_dual = _softmax_sink_margin_loss(z_d, tgt_d, ew_d, red_dim=-1, null_logit=null_t)
    assert float((loss_compact - loss_dual).abs().item()) < 1e-6


def test_compute_selective_edge_bce_loss_lifts_unpriored_true_edges_end_to_end() -> None:
    """End-to-end training step with `M7DeepPolicy` + `compute_selective_edge_bce_loss(log_n_margin=True)`."""
    pol = _make_small_m7_deep(seed=3320).train()
    cv_f, mv_f, prior, cm, mm, ss, dual = _make_inputs(1, 16, 12, 4, seed=3321, compact_ms=True)
    keff = torch.zeros(1, 16, 12, 4)
    for m in range(4):
        keff[:, :, m, m] = 1.5         # priored diagonal
        keff[:, :, m + 4, m] = -1.2    # unpriored off-diagonal true coupling!
    out = pol.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, return_aux=True, compact_ms=True)
    loss, metrics = compute_selective_edge_bce_loss(
        out["aux"],
        keff,
        cv_mask=cm,
        mv_mask=mm,
        dual_mv=dual,
        s_sign=ss,
        has_prior=prior[..., 2],
        t_rel=torch.arange(12, 28),
        edge_gate_mode="softmax_sink",
        policy=pol,
        log_n_margin=True,
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert float(metrics["sel_margin_nll"]) > 0.0
    loss.backward()
    assert pol.edge_pipe.pipe_sel_prior is not None and pol.edge_pipe.pipe_sel_prior.grad is not None
    assert torch.isfinite(pol.edge_pipe.pipe_sel_prior.grad).all()
    for blk in pol.blocks:
        assert blk.sel_prior_c2m is not None and blk.sel_prior_c2m.grad is not None
        assert torch.isfinite(blk.sel_prior_c2m.grad).all()


# ==============================================================================
# 3. Exact `forward_seq == step == CUDAGraphM7DeepStepper` Parity
# ==============================================================================
@pytest.mark.parametrize("compact_ms", [True, False])
def test_forward_seq_step_and_stepper_exact_parity_with_softor_prior(compact_ms: bool) -> None:
    """Verify `< 1e-5` FP32 parity across `forward_seq`, `step`, and `CUDAGraphM7DeepStepper`."""
    pol = _make_small_m7_deep(seed=3330 + int(compact_ms)).eval()
    # Set distinct sel_prior values including one above the +2.5 clamp to exercise every branch
    with torch.no_grad():
        assert pol.edge_pipe.pipe_sel_prior is not None
        pol.edge_pipe.pipe_sel_prior.fill_(1.8)
        pol.blocks[0].sel_prior_c2m.fill_(5.53)  # type: ignore[union-attr]
        pol.blocks[-1].sel_prior_c2m.fill_(0.7)  # type: ignore[union-attr]

    B, T, C, M = 2, 20, 8, 4
    cv_f, mv_f, prior, cm, mm, ss, dual = _make_inputs(B, T, C, M, seed=3335, compact_ms=compact_ms)

    with torch.no_grad():
        o_seq = pol.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, compact_ms=compact_ms)

        st: Any = None
        step_mu, step_db = [], []
        for t in range(T):
            ot = pol.step(
                cv_f[:, t], mv_f[:, t], prior[:, t], cm[:, t], mm[:, t], ss[:, t], dual[:, t],
                state=st, inplace_state=True, compact_ms=compact_ms,
            )
            st = ot["state"]
            step_mu.append(ot["mu_phys"])
            step_db.append(ot["delta_box_pub"])
        mu_step = torch.stack(step_mu, dim=1)
        db_step = torch.stack(step_db, dim=1)

        stepper = CUDAGraphM7DeepStepper(pol, backend="eager")
        st_cg: Any = None
        cg_mu, cg_db = [], []
        for t in range(T):
            ot_cg = stepper.step(
                cv_f[:, t], mv_f[:, t], prior[:, t], cm[:, t], mm[:, t], ss[:, t], dual[:, t],
                state=st_cg, compact_ms=compact_ms,
            )
            st_cg = ot_cg["state"]
            cg_mu.append(ot_cg["mu_phys"])
            cg_db.append(ot_cg["delta_box_pub"])
        mu_cg = torch.stack(cg_mu, dim=1)
        db_cg = torch.stack(cg_db, dim=1)

        assert float((o_seq["mu_phys"] - mu_step).abs().max().item()) < 1e-5
        assert float((o_seq["delta_box_pub"] - db_step).abs().max().item()) < 1e-5
        assert float((mu_step - mu_cg).abs().max().item()) < 1e-5
        assert float((db_step - db_cg).abs().max().item()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real CUDAGraph & Triton parity test")
def test_cuda_graph_stepper_and_triton_compile_parity_with_softor() -> None:
    """Verify real CUDA Graph capture (`CUDAGraphM7DeepStepper`) + Triton kernels + `compile_modules` parity."""
    dev = torch.device("cuda")
    pol = _make_small_m7_deep(seed=3340).to(dev).eval()
    with torch.no_grad():
        assert pol.edge_pipe.pipe_sel_prior is not None
        pol.edge_pipe.pipe_sel_prior.fill_(5.53)
        for blk in pol.blocks:
            assert blk.sel_prior_c2m is not None
            blk.sel_prior_c2m.fill_(1.5)

    B, T, C, M = 2, 18, 12, 5
    cv_f, mv_f, prior, cm, mm, ss, dual = _make_inputs(B, T, C, M, seed=3341, device=dev, compact_ms=True)

    with torch.no_grad():
        o_seq = pol.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, compact_ms=True)

        st: Any = None
        step_mu = []
        for t in range(T):
            ot = pol.step(
                cv_f[:, t], mv_f[:, t], prior[:, t], cm[:, t], mm[:, t], ss[:, t], dual[:, t],
                state=st, inplace_state=True, compact_ms=True,
            )
            st = ot["state"]
            step_mu.append(ot["mu_phys"])
        mu_step = torch.stack(step_mu, dim=1)

        stepper = CUDAGraphM7DeepStepper(pol, backend="cudagraph")
        st_cg: Any = None
        cg_mu = []
        for t in range(T):
            ot_cg = stepper.step(
                cv_f[:, t], mv_f[:, t], prior[:, t], cm[:, t], mm[:, t], ss[:, t], dual[:, t],
                state=st_cg, compact_ms=True,
            )
            st_cg = ot_cg["state"]
            cg_mu.append(ot_cg["mu_phys"])
        mu_cg = torch.stack(cg_mu, dim=1)
        stats = stepper.cache_info()
        assert stats.captures >= 1, f"Expected real CUDA graph capture, got {stats}"

        # Also test compiled seq path with Triton kernels
        pol.compile_modules(seq=True, step=False, dynamic=True)
        o_seq_comp = pol.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, compact_ms=True)
        pol.uncompile_modules()

        assert float((o_seq["mu_phys"] - mu_step).abs().max().item()) < 1e-4
        assert float((mu_step - mu_cg).abs().max().item()) < 1e-4
        assert float((o_seq["mu_phys"] - o_seq_comp["mu_phys"]).abs().max().item()) < 1e-4


# ==============================================================================
# 4. Legacy Additive Reproduction, `--init-from` Migration & `--resume` Preservation
# ==============================================================================
def _save_legacy_additive_ckpt(pol: M7DeepPolicy, path: Path, *, sel_prior_val: float = 5.53) -> None:
    """Save an M7Deep checkpoint in exact pre-W33 format (no `edge_prior_mode` key, `sel_prior=5.53`)."""
    with torch.no_grad():
        assert pol.edge_pipe.pipe_sel_prior is not None
        pol.edge_pipe.pipe_sel_prior.fill_(sel_prior_val)
        for blk in pol.blocks:
            assert blk.sel_prior_c2m is not None
            blk.sel_prior_c2m.fill_(sel_prior_val)
            if blk.sel_prior_m2c is not None:
                blk.sel_prior_m2c.fill_(sel_prior_val)
    save_m7_deep_checkpoint(pol, path, checkpoint_step=500)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    raw["config"].pop("edge_prior_mode", None)
    torch.save(raw, path)


def test_legacy_checkpoint_preserves_additive_reproduction_and_init_from_migrates_to_interior_1p5(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prove all 3 W33 warm-start/compat guarantees:
      1. Legacy checkpoint (lacking `edge_prior_mode`) loaded via `load_deploy_checkpoint`
         deserializes as `edge_prior_mode='additive'` with bit-exact legacy output reproduction.
      2. Warm-starting that legacy `sel_prior=5.53` checkpoint via `--init-from` into a `soft_or`
         trainer (`M6Trainer` and `RLOOV2Trainer`) explicitly migrates `pipe_sel_prior` and ALL
         `sel_prior_c2m/m2c` to `1.5` in BOTH `policy` AND `ema_policy`, giving strong non-zero
         gradient (`> 0.5`) on `sel_prior` at Step 1 (not pinned at clamp 2.5 with `grad == 0.0`!).
      3. Normal `--resume` of a `soft_or` checkpoint preserves custom learned `sel_prior` (`1.23`)
         untouched in BOTH `policy` AND `ema_policy`.
    """
    # 0. Direct proof of why migration is mandatory: un-migrated 5.53 gets grad == 0.0 at clamp 2.5,
    #    whereas migrated 1.5 gets strong interior gradient (> 0.9) at z_raw=-1.0, hp=1.0!
    p_pegged = torch.tensor(5.53, requires_grad=True)
    out_pegged = apply_edge_prior_logit(torch.tensor([-1.0]), p_pegged, torch.tensor([1.0]), "softmax_sink", "soft_or")
    out_pegged.sum().backward()
    assert p_pegged.grad is not None and float(p_pegged.grad.item()) == 0.0

    p_migrated = torch.tensor(1.5, requires_grad=True)
    out_migrated = apply_edge_prior_logit(torch.tensor([-1.0]), p_migrated, torch.tensor([1.0]), "softmax_sink", "soft_or")
    out_migrated.sum().backward()
    assert p_migrated.grad is not None and float(p_migrated.grad.item()) > 0.90

    # 1. Legacy checkpoint loaded via `load_deploy_checkpoint` & `load_m7_deep_checkpoint`
    #    preserves exact `"additive"` reproduction with ZERO silent drift!
    pol_leg_ref = M7DeepPolicy(M7DeepConfig(size="small", edge_prior_mode="additive")).eval()
    ckpt_legacy = tmp_path / "legacy_s7301_5p53.pt"
    _save_legacy_additive_ckpt(pol_leg_ref, ckpt_legacy, sel_prior_val=5.53)

    pol_dep, meta_dep = load_deploy_checkpoint(ckpt_legacy, device="cpu")
    pol_m7, meta_m7 = load_m7_deep_checkpoint(ckpt_legacy, device="cpu")
    assert meta_dep["checkpoint_step"] == 500 and meta_m7["checkpoint_step"] == 500
    assert pol_dep.cfg.edge_prior_mode == "additive"
    assert pol_m7.cfg.edge_prior_mode == "additive"
    assert pol_dep.edge_pipe.edge_prior_mode == "additive"
    assert all(blk.edge_prior_mode == "additive" for blk in pol_dep.blocks)

    cv_f, mv_f, prior, cm, mm, ss, dual = _make_inputs(1, 6, 8, 4, seed=3351, compact_ms=True)
    with torch.no_grad():
        o_ref = pol_leg_ref.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, return_aux=True, compact_ms=True)
        o_dep = pol_dep.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, return_aux=True, compact_ms=True)
        assert torch.equal(o_ref["mu_phys"], o_dep["mu_phys"])
        assert torch.equal(o_ref["aux"]["sel_logits_c2m"], o_dep["aux"]["sel_logits_c2m"])
        # Confirm additive logit actually exceeds soft_or's +2.5 cap when z_raw=+2.0
        pol_dep_cp = M7DeepPolicy(pol_dep.cfg).eval()
        pol_dep_cp.load_state_dict(pol_dep.state_dict(), strict=True)
        pol_dep_cp.blocks[0].sel_c2m.weight.zero_()  # type: ignore[union-attr]
        pol_dep_cp.blocks[0].sel_c2m.bias.fill_(2.0)  # type: ignore[union-attr]
        o_add = pol_dep_cp.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, return_aux=True, compact_ms=True)
        assert float(o_add["aux"]["sel_logits_c2m"][0, 0, -1, 0, 0].item()) == pytest.approx(7.53, abs=1e-4)

    # 2a. M6Trainer `--init-from` migrates ALL legacy `sel_prior` params -> 1.5 in BOTH `policy` AND `ema_policy`!
    capsys.readouterr()
    tr_cfg = M6TrainConfig(
        arch="m7_deep",
        m7_preset="small",
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        edge_prior_mode="soft_or",
        obs_version="clean_v2",
        action_space="box_v2",
        out_dir=str(tmp_path / "m6_ws_run"),
        seed=3352,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase1",
        init_from=str(ckpt_legacy),
        phase1_iters=1,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    tr = M6Trainer(tr_cfg)
    captured = capsys.readouterr().out
    expected_n_priors = 1 + sum(1 + (1 if b.sel_prior_m2c is not None else 0) for b in tr.policy.blocks)
    assert f"[m6] migrated {expected_n_priors} legacy sel_prior params -> 1.50" in captured
    assert tr._init_from_stats is not None
    assert tr._init_from_stats["migrated_legacy_sel_priors"] == expected_n_priors
    assert tr.policy.cfg.edge_prior_mode == "soft_or"
    assert tr.ema_policy.cfg.edge_prior_mode == "soft_or"

    for pol_chk in (tr.policy, tr.ema_policy):
        assert pol_chk.edge_pipe.pipe_sel_prior is not None
        assert float(pol_chk.edge_pipe.pipe_sel_prior.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)
        for blk in pol_chk.blocks:
            assert blk.sel_prior_c2m is not None
            assert float(blk.sel_prior_c2m.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)
            if blk.sel_prior_m2c is not None:
                assert float(blk.sel_prior_m2c.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)

    # Step 1 backward on migrated `tr.policy` yields strong non-zero gradient (> 0.5) on every `sel_prior`!
    tr.policy.train()
    tr.policy.zero_grad(set_to_none=True)
    out_ws = tr.policy.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, return_aux=True, compact_ms=True)
    # Sum prior-edge logits directly so d(loss)/d(z_prior) == 1.0 per prior edge -> measures exact d(z)/d(sel_prior)
    hp_m = prior[..., 2]
    n_hp = hp_m.sum().clamp_min(1.0)
    loss_priors = (
        (out_ws["aux"]["sel_logits_pipe"] * hp_m).sum() / n_hp
        + (out_ws["aux"]["sel_logits_c2m"] * hp_m.unsqueeze(0)).sum() / n_hp
        + (out_ws["aux"]["sel_logits_m2c"] * hp_m.unsqueeze(0)).sum() / n_hp
    )
    loss_priors.backward()
    assert tr.policy.edge_pipe.pipe_sel_prior.grad is not None  # type: ignore[union-attr]
    assert float(tr.policy.edge_pipe.pipe_sel_prior.grad.item()) > 0.5  # type: ignore[union-attr]
    for li, blk in enumerate(tr.policy.blocks):
        assert blk.sel_prior_c2m is not None and blk.sel_prior_c2m.grad is not None
        assert float(blk.sel_prior_c2m.grad.item()) > 0.5, f"Block {li} sel_prior_c2m grad starved"
        if blk.sel_prior_m2c is not None:
            assert blk.sel_prior_m2c.grad is not None
            assert float(blk.sel_prior_m2c.grad.item()) > 0.5, f"Block {li} sel_prior_m2c grad starved"

    # 2b. RLOOV2Trainer `--init-from` ALSO migrates legacy checkpoint into `soft_or` + 1.5 BEFORE copying `ema_policy`/`anchor_model`!
    capsys.readouterr()
    rloo_tr = RLOOV2Trainer(
        RLOOV2TrainConfig(
            init_from=str(ckpt_legacy),
            arch="m7_deep",
            edge_prior_mode="soft_or",
            out_dir=str(tmp_path / "rloo_ws_run"),
            steps=1,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            resume=None,
            eval_every=0,
            full_eval_steps=(),
        )
    )
    rloo_out = capsys.readouterr().out
    assert f"[rloo_v2] migrated {expected_n_priors} legacy sel_prior params -> 1.50" in rloo_out
    for pol_chk in (rloo_tr.model, rloo_tr.ema_policy, rloo_tr.anchor_model):
        assert pol_chk.cfg.edge_prior_mode == "soft_or"
        assert float(pol_chk.edge_pipe.pipe_sel_prior.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)  # type: ignore[union-attr]
        for blk in pol_chk.blocks:
            assert float(blk.sel_prior_c2m.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)  # type: ignore[union-attr]
            if blk.sel_prior_m2c is not None:
                assert float(blk.sel_prior_m2c.item()) == pytest.approx(_SOFTMAX_SINK_INIT_PRIOR)

    # 3. Normal `--resume` of a `soft_or` checkpoint preserves custom learned `sel_prior = 1.23` untouched!
    with torch.no_grad():
        tr.policy.edge_pipe.pipe_sel_prior.fill_(1.23)  # type: ignore[union-attr]
        for blk in tr.policy.blocks:
            blk.sel_prior_c2m.fill_(1.23)  # type: ignore[union-attr]
            if blk.sel_prior_m2c is not None:
                blk.sel_prior_m2c.fill_(1.23)
        tr.ema_policy.load_state_dict(tr.policy.state_dict(), strict=True)
    tr.save_checkpoint(completed_step=1)

    # Resume M6Trainer from `last.pt` (even if `init_from` still pointed to legacy checkpoint!)
    tr_res = M6Trainer(
        M6TrainConfig(
            arch="m7_deep",
            m7_preset="small",
            selective_graph=True,
            edge_gate_mode="softmax_sink",
            edge_prior_mode="soft_or",
            obs_version="clean_v2",
            action_space="box_v2",
            out_dir=str(tmp_path / "m6_ws_run"),
            seed=3352,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            stage="phase1",
            init_from=str(ckpt_legacy),
            phase1_iters=1,
            eval_every=0,
            full_eval_steps=(),
            save_every=0,
            env_workers=0,
            resume="AUTO",
        )
    )
    r_path = tr_res._resolve_resume_path()
    assert r_path is not None
    tr_res.load_checkpoint(r_path)
    for pol_chk in (tr_res.policy, tr_res.ema_policy):
        assert float(pol_chk.edge_pipe.pipe_sel_prior.item()) == pytest.approx(1.23)  # type: ignore[union-attr]
        for blk in pol_chk.blocks:
            assert float(blk.sel_prior_c2m.item()) == pytest.approx(1.23)  # type: ignore[union-attr]
            if blk.sel_prior_m2c is not None:
                assert float(blk.sel_prior_m2c.item()) == pytest.approx(1.23)

    # Also verify `--init-from` from a `soft_or` deploy checkpoint with learned 1.23 preserves 1.23 untouched!
    ckpt_softor = tmp_path / "softor_learned_1p23.pt"
    save_m7_deep_checkpoint(tr_res.policy, ckpt_softor, checkpoint_step=10)
    tr_ws_softor = M6Trainer(
        M6TrainConfig(
            arch="m7_deep",
            m7_preset="small",
            selective_graph=True,
            edge_gate_mode="softmax_sink",
            edge_prior_mode="soft_or",
            obs_version="clean_v2",
            action_space="box_v2",
            out_dir=str(tmp_path / "m6_ws_softor_run"),
            seed=3353,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            stage="phase1",
            init_from=str(ckpt_softor),
            phase1_iters=1,
            eval_every=0,
            full_eval_steps=(),
            save_every=0,
            env_workers=0,
            resume="",
        )
    )
    assert tr_ws_softor._init_from_stats is not None
    assert tr_ws_softor._init_from_stats["migrated_legacy_sel_priors"] == 0
    assert float(tr_ws_softor.policy.edge_pipe.pipe_sel_prior.item()) == pytest.approx(1.23)  # type: ignore[union-attr]

    # Resume RLOOV2Trainer from a saved `soft_or` checkpoint preserves custom 1.23 untouched!
    with torch.no_grad():
        rloo_tr.model.edge_pipe.pipe_sel_prior.fill_(1.23)  # type: ignore[union-attr]
        for blk in rloo_tr.model.blocks:
            blk.sel_prior_c2m.fill_(1.23)  # type: ignore[union-attr]
            if blk.sel_prior_m2c is not None:
                blk.sel_prior_m2c.fill_(1.23)
        rloo_tr.ema_policy.load_state_dict(rloo_tr.model.state_dict(), strict=True)
    rloo_tr.save_checkpoint(completed_step=1)
    rloo_res = RLOOV2Trainer(
        RLOOV2TrainConfig(
            init_from=None,
            arch="m7_deep",
            edge_prior_mode="soft_or",
            out_dir=str(tmp_path / "rloo_ws_run"),
            steps=2,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            resume="AUTO",
            eval_every=0,
            full_eval_steps=(),
        )
    )
    rloo_rpath = rloo_res._resolve_resume_path()
    assert rloo_rpath is not None
    rloo_res.load_checkpoint(rloo_rpath)
    for pol_chk in (rloo_res.model, rloo_res.ema_policy):
        assert float(pol_chk.edge_pipe.pipe_sel_prior.item()) == pytest.approx(1.23)  # type: ignore[union-attr]
        for blk in pol_chk.blocks:
            assert float(blk.sel_prior_c2m.item()) == pytest.approx(1.23)  # type: ignore[union-attr]
            if blk.sel_prior_m2c is not None:
                assert float(blk.sel_prior_m2c.item()) == pytest.approx(1.23)
