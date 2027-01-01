"""Comprehensive unit tests for AIO M.6.4 zero-init warm-startable coordination modules.

Verifies Swarm O's Upgrade 2 (`aio/m6/latent_coord_v2.py`):
  1. Exact Step-0 zero-init identity (`max_diff == 0.0`) individually, composed together, and
     wrapped around an unmodified `M6Policy` (FP32 & BF16).
  2. Exact `forward_seq == step` parity (`< 1e-5` FP32) for `CascadedMSVelocityEMA` over `T=64`
     with masks, non-zero carry state, multi-chunk GEMM scan, mid-sequence episode resets,
     and matching autograd gradients (`seq` vs unrolled `step`).
  3. Exact CV/MV permutation equivariance (`< 1e-5`), exact 2-hop symmetry, exact odd MV+edge
     sign equivariance (global, per-MV subset, and M.6 dual-slot mirror), and exact padded-slot
     zero invariance across `(1x1, 12x5, 24x10, 48x20)` plant shapes.
  4. Non-zero finite Step-1 gradients flowing into EVERY internal parameter (no zero-init dead
     saddle points) under both FP32 and BF16 (including reset-gated scan).
  5. Exact parameter count budget at flagship dims (`d_ch=1536, d_edge=320, H=16` and `H=24`)
     confirming total overhead `< 6.5M` (`< 2.6%` of 250M), strict weight-tying in
     `TwoIterLatentReadout`, zero `.item()` sync calls, and deploy-key isolation hygiene.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from aio.m6.latent_coord_v2 import (
    CascadedMSState,
    CascadedMSVelocityEMA,
    MidEdgeRefiner,
    TwoHopBiasOutput,
    TwoHopSharedNeighborBias,
    TwoIterLatentReadout,
    latent_coord_v2_param_breakdown,
)
from aio.m6.model import FORBIDDEN_DEPLOY_KEY_FRAGMENTS, M6Config, M6Policy


PLANT_SHAPES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (12, 5),
    (24, 10),
    (48, 20),
)


def _activate_zero_inits(
    ms: CascadedMSVelocityEMA,
    twohop: TwoHopSharedNeighborBias,
    mid_ref: MidEdgeRefiner,
    readout: TwoIterLatentReadout,
    seed: int = 999,
) -> None:
    """Perturb zero-init output layers to non-zero values for non-trivial equivariance/parity checks."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        ms.out_proj.weight.normal_(0.0, 0.05, generator=g)
        assert ms.out_proj.bias is not None
        ms.out_proj.bias.normal_(0.0, 0.02, generator=g)
        twohop.head_mm.weight.normal_(0.0, 0.1, generator=g)
        twohop.head_cc.weight.normal_(0.0, 0.1, generator=g)
        mid_ref.gate_proj.weight.normal_(0.0, 0.1, generator=g)
        mid_ref.gate_proj.bias.normal_(0.0, 0.05, generator=g)
        readout.delta_a_head.weight.normal_(0.0, 0.1, generator=g)


# ==============================================================================
# 1. Exact Step-0 Zero-Init Identity (`max_diff == 0.0`) Individually & Composed
# ==============================================================================
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_step0_zero_init_identity_individual_and_composed(dtype: torch.dtype) -> None:
    torch.manual_seed(6401)
    B, T, C, Ms = 2, 8, 12, 10
    d_ch, d_edge, H = 64, 32, 4

    ms = CascadedMSVelocityEMA(d_ch).to(dtype=dtype)
    twohop = TwoHopSharedNeighborBias(d_edge, H).to(dtype=dtype)
    mid_ref = MidEdgeRefiner(d_ch, d_edge).to(dtype=dtype)
    readout = TwoIterLatentReadout(d_ch, d_edge, n_iters=2).to(dtype=dtype)

    h_cv = torch.randn(B, T, C, d_ch, dtype=dtype)
    h_mv = torch.randn(B, T, Ms, d_ch, dtype=dtype)
    h_all = torch.cat((h_cv, h_mv), dim=2)
    e_cm = torch.randn(B, T, C, Ms, d_edge, dtype=dtype)
    a_init = torch.randn(B, T, Ms, dtype=dtype)
    cv_mask = torch.ones(B, T, C, dtype=dtype)
    mv_mask = torch.ones(B, T, Ms, dtype=dtype)
    cv_mask[:, :, -1] = 0.0
    mv_mask[:, :, -1] = 0.0
    on = torch.cat((cv_mask, mv_mask), dim=-1)

    with torch.no_grad():
        # 1a. CascadedMSVelocityEMA: seq & step
        delta_seq, st_seq = ms.forward_seq(h_all, mask=on)
        assert float(delta_seq.abs().max()) == 0.0
        assert float(((h_all + delta_seq) - h_all).abs().max()) == 0.0

        delta_step, _ = ms.step(h_all[:, 0], state=st_seq, mask=on[:, 0])
        assert float(delta_step.abs().max()) == 0.0
        assert float(((h_all[:, 0] + delta_step) - h_all[:, 0]).abs().max()) == 0.0

        # 1b. TwoHopSharedNeighborBias
        b_cc, b_mm = twohop(e_cm, cv_mask, mv_mask)
        assert b_cc.shape == (B, T, C, C, H)
        assert b_mm.shape == (B, T, Ms, Ms, H)
        assert float(b_cc.abs().max()) == 0.0
        assert float(b_mm.abs().max()) == 0.0

        # 1c. MidEdgeRefiner
        e_ref = mid_ref(h_cv, h_mv, e_cm, cv_mask, mv_mask)
        assert e_ref.shape == e_cm.shape
        assert float((e_ref - e_cm).abs().max()) == 0.0

        # 1d. TwoIterLatentReadout (both (B, T, Ms) and (B, Ms, 1))
        a_out = readout(h_cv, h_mv, e_cm, a_init, cv_mask, mv_mask)
        assert a_out.shape == a_init.shape
        assert float((a_out - a_init).abs().max()) == 0.0

        a_init_step = a_init[:, 0].unsqueeze(-1)
        a_out_step = readout(h_cv[:, 0], h_mv[:, 0], e_cm[:, 0], a_init_step, cv_mask[:, 0], mv_mask[:, 0])
        assert a_out_step.shape == a_init_step.shape
        assert float((a_out_step - a_init_step).abs().max()) == 0.0

        # 1e. Full Upgrade-2 composition end-to-end
        d_all, _ = ms.forward_seq(h_all, mask=on)
        h_comp = h_all + d_all
        h_cv_c, h_mv_c = h_comp[:, :, :C], h_comp[:, :, C:]
        e_comp = mid_ref(h_cv_c, h_mv_c, e_cm, cv_mask, mv_mask)
        bias_comp = twohop(e_comp, cv_mask, mv_mask)
        a_comp = readout(h_cv_c, h_mv_c, e_comp, a_init, cv_mask, mv_mask)

        assert isinstance(bias_comp, TwoHopBiasOutput)
        assert float((h_comp - h_all).abs().max()) == 0.0
        assert float((e_comp - e_cm).abs().max()) == 0.0
        assert float(bias_comp.b_cc.abs().max()) == 0.0
        assert float(bias_comp.b_mm.abs().max()) == 0.0
        assert float((a_comp - a_init).abs().max()) == 0.0


def test_step0_exact_warmstart_parity_with_m6_policy_outputs() -> None:
    """Composing Upgrade 2 on top of an unmodified `M6Policy` yields exact 0.0 Step-0 diff."""
    torch.manual_seed(6404)
    cfg = M6Config(
        size="custom",
        d_ch=64,
        d_edge=32,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=16,
        obs_version="clean_v2",
        action_space="box_v2",
    )
    pol = M6Policy(cfg).eval()
    ms = CascadedMSVelocityEMA(cfg.d_ch).eval()
    twohop = TwoHopSharedNeighborBias(cfg.d_edge, cfg.n_heads).eval()
    mid_ref = MidEdgeRefiner(cfg.d_ch, cfg.d_edge).eval()
    readout = TwoIterLatentReadout(cfg.d_ch, cfg.d_edge, n_iters=2).eval()

    B, T, C, M = 2, 6, 4, 3
    cv_feat = torch.randn(B, T, C, cfg.cf_dim)
    mv_feat = torch.randn(B, T, M, cfg.mf_dim)
    pair_prior = torch.zeros(B, T, C, M, 3)
    cv_mask = torch.ones(B, T, C)
    mv_mask = torch.ones(B, T, M)
    s_sign = torch.ones(B, T, M)
    dual_mv = torch.zeros(B, T, M, dtype=torch.bool)

    with torch.no_grad():
        base_out = pol.forward_seq(
            cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv, return_features=True
        )
        h_cv = base_out["h_cv"]
        h_mv = base_out["h_mv_phys"]
        e_cm = base_out["e_cm_phys"]
        mu_init = base_out["mu_phys"]

        h_cat = torch.cat((h_cv, h_mv), dim=2)
        on = torch.cat((cv_mask, mv_mask), dim=-1)
        h_ms = h_cat + ms.forward_seq(h_cat, mask=on)[0]
        e_mid = mid_ref(h_ms[:, :, :C], h_ms[:, :, C:], e_cm, cv_mask, mv_mask)
        b_cc, b_mm = twohop(e_mid, cv_mask, mv_mask)
        mu_ref = readout(h_ms[:, :, :C], h_ms[:, :, C:], e_mid, mu_init, cv_mask, mv_mask)

        assert float((h_ms - h_cat).abs().max()) == 0.0
        assert float((e_mid - e_cm).abs().max()) == 0.0
        assert float(b_cc.abs().max()) == 0.0
        assert float(b_mm.abs().max()) == 0.0
        assert float((mu_ref - mu_init).abs().max()) == 0.0


# ==============================================================================
# 2. Exact `forward_seq == step` Parity (`< 1e-5` FP32) Over T=64 w/ Masks & Resets
# ==============================================================================
@pytest.mark.parametrize("use_init_state", [False, True])
@pytest.mark.parametrize("use_resets", [False, True])
@pytest.mark.parametrize("ema_block", [16, 128])
def test_cascaded_ms_seq_step_parity_t64_masks_and_resets(
    use_init_state: bool,
    use_resets: bool,
    ema_block: int,
) -> None:
    torch.manual_seed(6402)
    B, T, N, d_ch = 3, 64, 17, 64
    ms = CascadedMSVelocityEMA(d_ch)
    with torch.no_grad():
        ms.out_proj.weight.normal_(0.0, 0.05)
        assert ms.out_proj.bias is not None
        ms.out_proj.bias.normal_(0.0, 0.02)

    x = torch.randn(B, T, N, d_ch)
    # Time-varying and statically padded active-node masks
    mask = torch.ones(B, T, N)
    mask[0, :, -3:] = 0.0
    mask[1, 10:25, 2] = 0.0
    mask[2, :, -1:] = 0.0

    state0: CascadedMSState | None = None
    if use_init_state:
        state0 = CascadedMSState(
            e1=torch.randn(B, N, ms.d_ms) * 0.5,
            e2=torch.randn(B, N, ms.d_ms) * 0.5,
        )

    reset: torch.Tensor | None = None
    if use_resets:
        reset = torch.zeros(B, T, dtype=torch.bool)
        reset[0, 17] = True
        reset[0, 45] = True
        reset[1, 0] = True
        reset[1, 31] = True
        reset[2, 63] = True

    with torch.no_grad():
        y_seq, st_seq = ms.forward_seq(x, state=state0, mask=mask, reset=reset, ema_block=ema_block)

        st_cur = state0.clone() if state0 is not None else None
        step_outs: list[torch.Tensor] = []
        for t in range(T):
            r_t = reset[:, t] if reset is not None else None
            y_t, st_cur = ms.step(x[:, t], state=st_cur, mask=mask[:, t], reset=r_t)
            step_outs.append(y_t)
        assert st_cur is not None
        y_step = torch.stack(step_outs, dim=1)

    max_out_diff = float((y_seq - y_step).abs().max())
    max_e1_diff = float((st_seq.e1 - st_cur.e1).abs().max())
    max_e2_diff = float((st_seq.e2 - st_cur.e2).abs().max())

    assert max_out_diff < 1e-5, f"seq vs step output diff too large: {max_out_diff}"
    assert max_e1_diff < 1e-5, f"seq vs step e1 state diff too large: {max_e1_diff}"
    assert max_e2_diff < 1e-5, f"seq vs step e2 state diff too large: {max_e2_diff}"

    # Verify masked-off slots output exact 0.0
    assert float(y_seq[mask < 0.5].abs().max()) == 0.0
    assert float(y_step[mask < 0.5].abs().max()) == 0.0


def test_cascaded_ms_state_utilities_grad_parity_and_velocity_response() -> None:
    torch.manual_seed(6403)
    B, N, d_ch = 4, 8, 64
    ms = CascadedMSVelocityEMA(d_ch)
    with torch.no_grad():
        ms.out_proj.weight.normal_(0.0, 0.05)

    st = CascadedMSState(e1=torch.randn(B, N, ms.d_ms), e2=torch.randn(B, N, ms.d_ms))

    with torch.no_grad():
        # reset_rows zeroes exactly selected batch rows
        row_mask = torch.tensor([True, False, True, False])
        st_reset = st.reset_rows(row_mask)
        assert float(st_reset.e1[row_mask].abs().max()) == 0.0
        assert float(st_reset.e2[row_mask].abs().max()) == 0.0
        assert float((st_reset.e1[~row_mask] - st.e1[~row_mask]).abs().max()) == 0.0

        # clone_expand & select
        st_exp = st.clone_expand(2)
        assert st_exp.e1.shape == (2 * B, N, ms.d_ms)
        st_sel = st_exp.select(torch.tensor([0, 2, 4, 6]))
        assert float((st_sel.e1 - st.e1).abs().max()) == 0.0

        # 3D step == 4D (T=1) step == forward dispatch
        x_step = torch.randn(B, N, d_ch)
        y3, s3 = ms.step(x_step, state=st)
        y4, s4 = ms.step(x_step.unsqueeze(1), state=st)
        yf, _ = ms(x_step, state=st)
        assert y4.shape == (B, 1, N, d_ch)
        assert float((y3 - y4[:, 0]).abs().max()) < 1e-6
        assert float((y3 - yf).abs().max()) < 1e-6
        assert float((s3.e1 - s4.e1).abs().max()) < 1e-6

        # Velocity (`e1 - e2`) vanishes on steady constant input yet is cleanly non-zero on a drifting trajectory
        t_idx = torch.arange(200, dtype=torch.float32).view(1, 200, 1, 1)
        base_vec = torch.randn(1, 1, 1, d_ch)
        drift_vec = torch.randn(1, 1, 1, d_ch)
        x_const = base_vec.expand(1, 200, 1, d_ch)
        x_drift = base_vec + (t_idx / 40.0) * drift_vec
        _, st_c = ms.forward_seq(x_const)
        _, st_d = ms.forward_seq(x_drift)
        q = ms.d_ms // 4  # fast timescale band (tau=3 / 6)
        vel_const_fast = float((st_c.e1[0, 0, :q] - st_c.e2[0, 0, :q]).abs().max())
        vel_drift_fast = float((st_d.e1[0, 0, :q] - st_d.e2[0, 0, :q]).abs().max())
        assert vel_const_fast < 1e-5
        assert vel_drift_fast > 1e-3

    # Exact backward gradient parity between vectorized reset-gated `forward_seq` and unrolled `step`
    x_seq = torch.randn(2, 16, 4, d_ch)
    reset = torch.zeros(2, 16, dtype=torch.bool)
    reset[0, 7] = True
    reset[1, 11] = True
    weights = torch.randn_like(x_seq)

    ms.zero_grad(set_to_none=True)
    y_seq, _ = ms.forward_seq(x_seq, reset=reset)
    (y_seq * weights).sum().backward()
    grads_seq = {k: p.grad.clone() for k, p in ms.named_parameters() if p.grad is not None}

    ms.zero_grad(set_to_none=True)
    st_u: CascadedMSState | None = None
    ys_u: list[torch.Tensor] = []
    for t in range(16):
        yt, st_u = ms.step(x_seq[:, t], state=st_u, reset=reset[:, t])
        ys_u.append(yt)
    (torch.stack(ys_u, dim=1) * weights).sum().backward()
    for k, p in ms.named_parameters():
        assert p.grad is not None
        assert float((p.grad - grads_seq[k]).abs().max()) < 1e-4, f"Grad parity mismatch on {k}"


# ==============================================================================
# 3. Permutation Equivariance, Sign/Mirror Equivariance & Padded-Slot Invariance
#    Across (1x1, 12x5, 24x10, 48x20)
# ==============================================================================
@pytest.mark.parametrize("n_cv,n_mv", PLANT_SHAPES)
def test_permutation_equivariance_and_padded_slot_invariance(n_cv: int, n_mv: int) -> None:
    torch.manual_seed(6410 + n_cv * 100 + n_mv)
    B, T = 2, 5
    d_ch, d_edge, H = 64, 32, 4

    ms = CascadedMSVelocityEMA(d_ch)
    twohop = TwoHopSharedNeighborBias(d_edge, H)
    mid_ref = MidEdgeRefiner(d_ch, d_edge)
    readout = TwoIterLatentReadout(d_ch, d_edge, n_iters=2)
    _activate_zero_inits(ms, twohop, mid_ref, readout, seed=6411)

    h_cv = torch.randn(B, T, n_cv, d_ch)
    h_mv = torch.randn(B, T, n_mv, d_ch)
    e_cm = torch.randn(B, T, n_cv, n_mv, d_edge)
    a_init = torch.randn(B, T, n_mv) * 0.5
    cv_mask = torch.ones(B, T, n_cv)
    mv_mask = torch.ones(B, T, n_mv)

    perm_cv = torch.randperm(n_cv)
    perm_mv = torch.randperm(n_mv)

    with torch.no_grad():
        # --- 3A. CV & MV permutation equivariance ---
        # CascadedMSVelocityEMA
        h_all = torch.cat((h_cv, h_mv), dim=2)
        h_all_p = torch.cat((h_cv[:, :, perm_cv], h_mv[:, :, perm_mv]), dim=2)
        y_ms, _ = ms.forward_seq(h_all)
        y_ms_p, _ = ms.forward_seq(h_all_p)
        y_ms_exp = torch.cat((y_ms[:, :, :n_cv][:, :, perm_cv], y_ms[:, :, n_cv:][:, :, perm_mv]), dim=2)
        assert float((y_ms_p - y_ms_exp).abs().max()) < 1e-5

        # TwoHopSharedNeighborBias (also check exact symmetry & seq[:, 0] == step parity!)
        b_cc, b_mm = twohop(e_cm, cv_mask, mv_mask)
        assert float((b_cc - b_cc.transpose(-3, -2)).abs().max()) == 0.0
        assert float((b_mm - b_mm.transpose(-3, -2)).abs().max()) == 0.0
        b_cc_0, b_mm_0 = twohop(e_cm[:, 0], cv_mask[:, 0], mv_mask[:, 0])
        assert float((b_cc[:, 0] - b_cc_0).abs().max()) < 1e-6
        assert float((b_mm[:, 0] - b_mm_0).abs().max()) < 1e-6

        e_perm = e_cm[:, :, perm_cv][:, :, :, perm_mv]
        b_cc_p, b_mm_p = twohop(e_perm, cv_mask[:, :, perm_cv], mv_mask[:, :, perm_mv])
        b_cc_exp = b_cc[:, :, perm_cv][:, :, :, perm_cv]
        b_mm_exp = b_mm[:, :, perm_mv][:, :, :, perm_mv]
        assert float((b_cc_p - b_cc_exp).abs().max()) < 1e-5
        assert float((b_mm_p - b_mm_exp).abs().max()) < 1e-5

        # MidEdgeRefiner (also check seq[:, 0] == step parity)
        e_ref = mid_ref(h_cv, h_mv, e_cm, cv_mask, mv_mask)
        e_ref_0 = mid_ref(h_cv[:, 0], h_mv[:, 0], e_cm[:, 0], cv_mask[:, 0], mv_mask[:, 0])
        assert float((e_ref[:, 0] - e_ref_0).abs().max()) < 1e-6
        e_ref_p = mid_ref(h_cv[:, :, perm_cv], h_mv[:, :, perm_mv], e_perm, cv_mask[:, :, perm_cv], mv_mask[:, :, perm_mv])
        e_ref_exp = e_ref[:, :, perm_cv][:, :, :, perm_mv]
        assert float((e_ref_p - e_ref_exp).abs().max()) < 1e-5

        # TwoIterLatentReadout (also check seq[:, 0] == step parity)
        a_out = readout(h_cv, h_mv, e_cm, a_init, cv_mask, mv_mask)
        a_out_0 = readout(h_cv[:, 0], h_mv[:, 0], e_cm[:, 0], a_init[:, 0], cv_mask[:, 0], mv_mask[:, 0])
        assert float((a_out[:, 0] - a_out_0).abs().max()) < 1e-6
        a_out_p = readout(
            h_cv[:, :, perm_cv], h_mv[:, :, perm_mv], e_perm, a_init[:, :, perm_mv],
            cv_mask[:, :, perm_cv], mv_mask[:, :, perm_mv],
        )
        assert float((a_out_p - a_out[:, :, perm_mv]).abs().max()) < 1e-5

        # --- 3B. Padded-slot zero invariance (with large adversarial garbage in padded slots!) ---
        pad_c, pad_m = 3, 2
        h_cv_pad = torch.cat((h_cv, torch.randn(B, T, pad_c, d_ch) * 50.0), dim=2)
        h_mv_pad = torch.cat((h_mv, torch.randn(B, T, pad_m, d_ch) * 50.0), dim=2)
        e_pad = torch.randn(B, T, n_cv + pad_c, n_mv + pad_m, d_edge) * 50.0
        e_pad[:, :, :n_cv, :n_mv] = e_cm
        a_pad = torch.cat((a_init, torch.randn(B, T, pad_m) * 50.0), dim=2)
        cm_pad = torch.cat((cv_mask, torch.zeros(B, T, pad_c)), dim=2)
        mm_pad = torch.cat((mv_mask, torch.zeros(B, T, pad_m)), dim=2)

        # CascadedMSVelocityEMA padded invariance
        h_all_pad = torch.cat((h_cv_pad, h_mv_pad), dim=2)
        on_pad = torch.cat((cm_pad, mm_pad), dim=2)
        y_ms_pad, _ = ms.forward_seq(h_all_pad, mask=on_pad)
        assert float((y_ms_pad[:, :, :n_cv] - y_ms[:, :, :n_cv]).abs().max()) < 1e-6
        assert float((y_ms_pad[:, :, n_cv + pad_c : n_cv + pad_c + n_mv] - y_ms[:, :, n_cv:]).abs().max()) < 1e-6
        assert float(y_ms_pad[on_pad < 0.5].abs().max()) == 0.0

        # TwoHopSharedNeighborBias padded invariance
        b_cc_pad, b_mm_pad = twohop(e_pad, cm_pad, mm_pad)
        assert float((b_cc_pad[:, :, :n_cv, :n_cv] - b_cc).abs().max()) < 1e-5
        assert float((b_mm_pad[:, :, :n_mv, :n_mv] - b_mm).abs().max()) < 1e-5
        assert float(b_cc_pad[:, :, n_cv:, :].abs().max()) == 0.0
        assert float(b_cc_pad[:, :, :, n_cv:].abs().max()) == 0.0
        assert float(b_mm_pad[:, :, n_mv:, :].abs().max()) == 0.0
        assert float(b_mm_pad[:, :, :, n_mv:].abs().max()) == 0.0

        # MidEdgeRefiner padded invariance
        e_ref_pad = mid_ref(h_cv_pad, h_mv_pad, e_pad, cm_pad, mm_pad)
        assert float((e_ref_pad[:, :, :n_cv, :n_mv] - e_ref).abs().max()) < 1e-5
        assert float((e_ref_pad[:, :, n_cv:, :] - e_pad[:, :, n_cv:, :]).abs().max()) == 0.0
        assert float((e_ref_pad[:, :, :, n_mv:] - e_pad[:, :, :, n_mv:]).abs().max()) == 0.0

        # TwoIterLatentReadout padded invariance
        a_out_pad = readout(h_cv_pad, h_mv_pad, e_pad, a_pad, cm_pad, mm_pad)
        assert float((a_out_pad[:, :, :n_mv] - a_out).abs().max()) < 1e-5
        assert float((a_out_pad[:, :, n_mv:] - a_pad[:, :, n_mv:]).abs().max()) == 0.0


def test_exact_sign_and_dual_slot_mirror_equivariance_and_max_alarm() -> None:
    torch.manual_seed(6420)
    B, C, M = 2, 24, 10
    d_ch, d_edge, H = 64, 32, 4

    ms = CascadedMSVelocityEMA(d_ch)
    twohop = TwoHopSharedNeighborBias(d_edge, H)
    mid_ref = MidEdgeRefiner(d_ch, d_edge)
    readout = TwoIterLatentReadout(d_ch, d_edge, n_iters=2)
    _activate_zero_inits(ms, twohop, mid_ref, readout, seed=6421)

    h_cv = torch.randn(B, C, d_ch)
    h_mv = torch.randn(B, M, d_ch)
    e_cm = torch.randn(B, C, M, d_edge)
    a_init = torch.randn(B, M) * 0.5
    cv_mask = torch.ones(B, C)
    mv_mask = torch.ones(B, M)

    with torch.no_grad():
        # 1. Global MV + edge sign flip: (h_cv, -h_mv, -e_cm, -a_init)
        b_cc, b_mm = twohop(e_cm, cv_mask, mv_mask)
        b_cc_neg, b_mm_neg = twohop(-e_cm, cv_mask, mv_mask)
        assert float((b_cc_neg - b_cc).abs().max()) < 1e-5
        assert float((b_mm_neg - b_mm).abs().max()) < 1e-5

        e_ref = mid_ref(h_cv, h_mv, e_cm, cv_mask, mv_mask)
        e_ref_neg = mid_ref(h_cv, -h_mv, -e_cm, cv_mask, mv_mask)
        assert float((e_ref_neg + e_ref).abs().max()) < 1e-5

        a_out = readout(h_cv, h_mv, e_cm, a_init, cv_mask, mv_mask)
        a_out_neg = readout(h_cv, -h_mv, -e_cm, -a_init, cv_mask, mv_mask)
        assert float((a_out - a_init).abs().max()) > 1e-3
        assert float((a_out_neg + a_out).abs().max()) < 1e-5

        # 2. Arbitrary per-MV subset sign flip (flip odd-indexed MVs only!)
        sgn = torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)
        h_mv_sub = h_mv * sgn[None, :, None]
        e_cm_sub = e_cm * sgn[None, None, :, None]
        a_init_sub = a_init * sgn[None, :]
        a_out_sub = readout(h_cv, h_mv_sub, e_cm_sub, a_init_sub, cv_mask, mv_mask)
        assert float((a_out_sub - a_out * sgn[None, :]).abs().max()) < 1e-5

        # 3. M.6 dual-slot `[+phys, -phys]` mirror swap equivariance (`Ms = 2*M`)
        h_mv_dual = torch.cat((h_mv, -h_mv), dim=1)
        e_cm_dual = torch.cat((e_cm, -e_cm), dim=2)
        a_init_dual = torch.cat((a_init, -a_init), dim=1)
        mm_dual = torch.ones(B, 2 * M)
        w_dual = torch.full((B, 2 * M), 0.5)
        dual_mv = torch.ones(B, M, dtype=torch.bool)

        a_dual = readout(h_cv, h_mv_dual, e_cm_dual, a_init_dual, cv_mask, mm_dual, mv_weight=w_dual, dual_mv=dual_mv)
        h_mv_swap = torch.cat((h_mv_dual[:, M:], h_mv_dual[:, :M]), dim=1)
        e_cm_swap = torch.cat((e_cm_dual[:, :, M:], e_cm_dual[:, :, :M]), dim=2)
        a_init_swap = torch.cat((a_init_dual[:, M:], a_init_dual[:, :M]), dim=1)
        a_swap = readout(h_cv, h_mv_swap, e_cm_swap, a_init_swap, cv_mask, mm_dual, mv_weight=w_dual, dual_mv=dual_mv)

        a_phys = 0.5 * (a_dual[:, :M] - a_dual[:, M:])
        a_phys_swap = 0.5 * (a_swap[:, :M] - a_swap[:, M:])
        assert float((a_phys_swap + a_phys).abs().max()) < 1e-5

        # TwoHopSharedNeighborBias dual-slot mirror invariance on b_cc
        b_cc_d, b_mm_d = twohop(e_cm_dual, cv_mask, mm_dual, mv_weight=w_dual)
        b_cc_sw, _ = twohop(e_cm_swap, cv_mask, mm_dual, mv_weight=w_dual)
        assert float((b_cc_d - b_cc_sw).abs().max()) < 1e-5
        assert b_mm_d.shape == (B, 2 * M, 2 * M, H)

        # 4. Per-MV edge-weighted neighborhood alarm: responds to COUPLED runaway, ZERO leakage from disconnected CV!
        e_sparse = torch.zeros(B, C, M, d_edge)
        e_sparse[:, 0, 0, :] = torch.randn(B, d_edge)
        e_sparse[:, 1, 0, :] = torch.randn(B, d_edge)
        a_calm = readout(h_cv, h_mv, e_sparse, a_init, cv_mask, mv_mask)
        # 4a. Disconnected CV 23 runaway MUST NOT leak into MV 0 (zero cross-loop broadcast!)
        h_cv_disconn = h_cv.clone()
        h_cv_disconn[:, 23, :] = h_cv_disconn[:, 23, :] + 15.0
        a_disconn = readout(h_cv_disconn, h_mv, e_sparse, a_init, cv_mask, mv_mask)
        assert float((a_disconn[:, 0] - a_calm[:, 0]).abs().max()) < 1e-6
        # 4b. Coupled CV 1 runaway MUST trigger strong per-MV neighborhood alarm on MV 0!
        h_cv_coupled = h_cv.clone()
        h_cv_coupled[:, 1, :] = h_cv_coupled[:, 1, :] + 15.0
        a_alarm = readout(h_cv_coupled, h_mv, e_sparse, a_init, cv_mask, mv_mask)
        assert float((a_alarm[:, 0] - a_calm[:, 0]).abs().max()) > 1e-4

        # 5. All-masked-CV edge case: exact finite output, zero NaNs
        z_cv_mask = torch.zeros(B, C)
        a_z = readout(h_cv, h_mv, e_cm, a_init, z_cv_mask, mv_mask)
        b_cc_z, b_mm_z = twohop(e_cm, z_cv_mask, mv_mask)
        assert torch.isfinite(a_z).all()
        assert torch.isfinite(b_cc_z).all() and float(b_cc_z.abs().max()) == 0.0
        assert torch.isfinite(b_mm_z).all() and float(b_mm_z.abs().max()) == 0.0


# ==============================================================================
# 4. Non-Zero Finite Step-1 Gradients Into All Internal Weights (FP32 & BF16)
# ==============================================================================
@pytest.mark.parametrize("use_bf16", [False, True])
def test_step1_nonzero_finite_gradients_all_modules_fp32_and_bf16(use_bf16: bool) -> None:
    torch.manual_seed(6430 + int(use_bf16))
    B, T, C, Ms = 2, 12, 6, 4
    d_ch, d_edge, H = 64, 32, 4

    ms = CascadedMSVelocityEMA(d_ch)
    ms_reset = CascadedMSVelocityEMA(d_ch)
    twohop = TwoHopSharedNeighborBias(d_edge, H)
    mid_ref = MidEdgeRefiner(d_ch, d_edge)
    readout = TwoIterLatentReadout(d_ch, d_edge, n_iters=2)

    modules: dict[str, torch.nn.Module] = {
        "CascadedMSVelocityEMA": ms,
        "CascadedMSVelocityEMA_reset": ms_reset,
        "TwoHopSharedNeighborBias": twohop,
        "MidEdgeRefiner": mid_ref,
        "TwoIterLatentReadout": readout,
    }

    h_cv = torch.randn(B, T, C, d_ch)
    h_mv = torch.randn(B, T, Ms, d_ch)
    h_all = torch.cat((h_cv, h_mv), dim=2)
    e_cm = torch.randn(B, T, C, Ms, d_edge)
    a_init = torch.randn(B, T, Ms) * 0.4
    cv_mask = torch.ones(B, T, C)
    mv_mask = torch.ones(B, T, Ms)
    on = torch.cat((cv_mask, mv_mask), dim=-1)
    reset = torch.zeros(B, T, dtype=torch.bool)
    reset[0, 5] = True
    reset[1, 8] = True

    target_h = torch.randn_like(h_all)
    target_bcc = torch.randn(B, T, C, C, H)
    target_bmm = torch.randn(B, T, Ms, Ms, H)
    target_e = torch.randn_like(e_cm)
    target_a = torch.randn_like(a_init)

    def _run_loss(name: str, mod: torch.nn.Module) -> torch.Tensor:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            if name == "CascadedMSVelocityEMA":
                delta, _ = mod.forward_seq(h_all, mask=on)  # type: ignore[operator]
                return ((h_all + delta - target_h).float()).square().mean()
            if name == "CascadedMSVelocityEMA_reset":
                delta, _ = mod.forward_seq(h_all, mask=on, reset=reset)  # type: ignore[operator]
                return ((h_all + delta - target_h).float()).square().mean()
            if name == "TwoHopSharedNeighborBias":
                b_cc, b_mm = mod(e_cm, cv_mask, mv_mask)
                return ((b_cc - target_bcc).float().square().mean() + (b_mm - target_bmm).float().square().mean())
            if name == "MidEdgeRefiner":
                e_out = mod(h_cv, h_mv, e_cm, cv_mask, mv_mask)
                return (e_out - target_e).float().square().mean()
            if name == "TwoIterLatentReadout":
                a_out = mod(h_cv, h_mv, e_cm, a_init, cv_mask, mv_mask)
                return (a_out - target_a).float().square().mean()
            raise AssertionError(name)

    zero_init_param_names: dict[str, tuple[str, ...]] = {
        "CascadedMSVelocityEMA": ("out_proj.weight", "out_proj.bias"),
        "CascadedMSVelocityEMA_reset": ("out_proj.weight", "out_proj.bias"),
        "TwoHopSharedNeighborBias": ("head_mm.weight", "head_cc.weight"),
        "MidEdgeRefiner": ("gate_proj.weight", "gate_proj.bias"),
        "TwoIterLatentReadout": ("delta_a_head.weight",),
    }

    for name, mod in modules.items():
        opt = torch.optim.SGD(mod.parameters(), lr=0.1)

        # --- Step 0: zero-init output layers MUST immediately get non-zero finite gradients ---
        opt.zero_grad(set_to_none=True)
        loss0 = _run_loss(name, mod)
        assert torch.isfinite(loss0)
        loss0.backward()
        for pname in zero_init_param_names[name]:
            p = dict(mod.named_parameters())[pname]
            assert p.grad is not None, f"{name}.{pname} missing Step-0 grad (bf16={use_bf16})"
            assert torch.isfinite(p.grad).all(), f"{name}.{pname} non-finite Step-0 grad"
            assert float(p.grad.abs().max()) > 0.0, f"{name}.{pname} dead zero Step-0 grad"
        opt.step()

        # --- Step 1: EVERY internal parameter MUST receive non-zero finite gradients ---
        opt.zero_grad(set_to_none=True)
        loss1 = _run_loss(name, mod)
        assert torch.isfinite(loss1)
        loss1.backward()
        dead_params: list[str] = []
        for pname, p in mod.named_parameters():
            assert p.grad is not None, f"{name}.{pname} missing Step-1 grad (bf16={use_bf16})"
            assert torch.isfinite(p.grad).all(), f"{name}.{pname} non-finite Step-1 grad (bf16={use_bf16})"
            if float(p.grad.abs().max()) == 0.0:
                dead_params.append(pname)
        assert not dead_params, f"{name} had dead zero Step-1 grads (bf16={use_bf16}): {dead_params}"


# ==============================================================================
# 5. Flagship Parameter Budget (`< 6.5M` / `< 2.6%` of 250M) & Hygiene Checks
# ==============================================================================
def test_flagship_param_count_budget_weight_tying_and_deploy_hygiene() -> None:
    # Prompt flagship spec: d_ch=1536, d_edge=320, H=16 (and also M6_SIZES flagship H=24)
    bd_h16 = latent_coord_v2_param_breakdown(d_ch=1536, d_edge=320, n_heads=16, n_twohop_layers=8)
    bd_h24 = latent_coord_v2_param_breakdown(d_ch=1536, d_edge=320, n_heads=24, n_twohop_layers=8)

    assert bd_h16["total_single_twohop"] < 6_500_000, f"Single TwoHop total too large: {bd_h16}"
    assert bd_h16["total_all_layers"] < 6_500_000, f"All-8-layer TwoHop total too large: {bd_h16}"
    assert bd_h24["total_all_layers"] < 6_500_000, f"Flagship H=24 total too large: {bd_h24}"
    assert 4_500_000 < bd_h16["total_all_layers"] < 6_500_000
    assert bd_h16["total_all_layers"] / 250_000_000.0 < 0.026

    # Strict weight-tying check: n_iters=1 vs n_iters=2 vs n_iters=3 have identical param counts
    with torch.device("meta"):
        r1 = TwoIterLatentReadout(1536, 320, n_iters=1)
        r2 = TwoIterLatentReadout(1536, 320, n_iters=2)
        r3 = TwoIterLatentReadout(1536, 320, n_iters=3)
    assert sum(p.numel() for p in r1.parameters()) == sum(p.numel() for p in r2.parameters())
    assert sum(p.numel() for p in r2.parameters()) == sum(p.numel() for p in r3.parameters())

    # Deploy-key isolation check: zero forbidden training-only fragments in any state_dict key
    with torch.device("meta"):
        mods: list[torch.nn.Module] = [
            CascadedMSVelocityEMA(1536),
            TwoHopSharedNeighborBias(320, 16),
            MidEdgeRefiner(1536, 320),
            TwoIterLatentReadout(1536, 320),
        ]
    for mod in mods:
        for key in mod.state_dict().keys():
            for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
                assert frag not in key.lower(), f"Forbidden deploy key fragment {frag!r} in {key!r}"

    # Static AST audit: ZERO `.item()` GPU-CPU synchronizations in `aio/m6/latent_coord_v2.py`
    src_path = Path(__file__).resolve().parent.parent / "aio" / "m6" / "latent_coord_v2.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    item_calls: list[int] = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "item"
    ]
    assert not item_calls, f"Found forbidden .item() GPU-CPU sync calls at lines: {item_calls}"
