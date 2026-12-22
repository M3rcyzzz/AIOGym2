"""Comprehensive performance, >65535 SDPA guard, BF16 precision & compile tests for AIO M.5 (`core_v5.py`).

Covers all Blackwell G4 throughput & numerical invariants:
  1. `_SDPA_MAX_BATCH` chunking guard across `temp_blocks`, `space_blocks`, `axial_blocks`, and
     `TransformerBlock` (exact `< 1e-6` forward + backward gradient parity, `grad_ckpt=False/True`).
  2. FP32 `< 1e-5` step-vs-sequence replay parity AND tightened BF16 batch-size (`B=1` vs `B=8`) /
     step-vs-sequence parity while verifying heavy GEMMs remain on BF16 Tensor Cores under autocast.
  3. `CascadedMultiScaleMemory.forward_sequence` vectorized Toeplitz scan vs `step_from_u` (`< 1e-5`
     fwd & `< 1e-6` backward gradients, extreme decay logits, padded channels, arbitrary `T`).
  4. `FastGRUCell.step` & `FastGRUCell.forward_sequence` fused kernels vs `step_from_ih` (`< 1e-6`
     fwd & backward gradients, padded channels, arbitrary `T`).
  5. `_EdgeC2MReduce` / `_EdgeM2CReduce` `L == 1` fast path (`grad` + `no_grad`) & `L == 8` path vs
     naive FP32 reference (`< 1e-6` fwd & backward gradients + BF16 reduction precision proof).
  6. `M5Policy.compile_modules()` dynamic multi-shape (`12x5`, `24x10`, `48x20`, `7x3`, `18x6`),
     zero graph breaks, zero shape recompilations, `grad_ckpt`, `deepcopy`, deploy export, and
     zero per-tick CPU syncs.
"""
from __future__ import annotations

import copy

import pytest
import torch

import aio.m4.core_v5 as core_v5
from aio.m4.core_v5 import (
    CascadedMultiScaleMemory,
    FastGRUCell,
    M5Config,
    M5Policy,
    M5TrainWrapper,
    RMSNorm,
    TransformerBlock,
    _EdgeC2MReduce,
    _EdgeM2CReduce,
    _edge_c2m_reduce,
    _edge_m2c_reduce,
    export_deploy_state_dict,
)
from aio.m4.m5_trainer import (
    M5Ticket,
    M5TrainConfig,
    build_hflash_batch_for_ticket,
    rollout_m5_batch,
)
from aio.m4.obs_v2 import ObsV2Step, slice_obs_v2_step
from tests.test_m5_arch_and_obs import _make_random_obs_v2_seq


def _slice_obs_batch(obs: ObsV2Step, sl: slice) -> ObsV2Step:
    return ObsV2Step(**{k: getattr(obs, k)[sl] for k in obs.__dataclass_fields__})


def _slice_m5_state(st: core_v5.M5State, sl: slice) -> core_v5.M5State:
    kw = {}
    for k in st.__dataclass_fields__:
        if k == "cached_edge_proj":
            kw[k] = None
        else:
            v = getattr(st, k)
            kw[k] = v[sl].clone() if isinstance(v, torch.Tensor) else v
    return core_v5.M5State(**kw)


# ==============================================================================
# 1. >65535 SDPA / Attention Batch Overflow Guard (Exact Forward & Gradients)
# ==============================================================================
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_sdpa_and_attention_batch_chunking_exact_fwd_and_grad(
    grad_ckpt: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(101)
    # Direct TransformerBlock guard: B=25 > threshold=7 (non-divisible chunks: 7, 7, 7, 4)
    blk = TransformerBlock(d=32, heads=4)
    x_raw = torch.randn(25, 6, 32)
    mask_raw = torch.zeros(25, 1, 6, 6)
    mask_raw[:, :, :, -1] = -1e4

    blk_ref = copy.deepcopy(blk)
    x1 = x_raw.clone().requires_grad_(True)
    y1 = blk_ref(x1, attn_mask=mask_raw)
    y1.pow(2).mean().backward()

    x2 = x_raw.clone().requires_grad_(True)
    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_SDPA_MAX_BATCH", 7)
        y2 = blk(x2, attn_mask=mask_raw)
        y2.pow(2).mean().backward()

    assert torch.allclose(y1, y2, atol=1e-6), f"TransformerBlock fwd diff={(y1 - y2).abs().max():.2e}"
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6), f"TransformerBlock x.grad diff={(x1.grad - x2.grad).abs().max():.2e}"
    for (n1, p1), (_, p2) in zip(blk_ref.named_parameters(), blk.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6), (
            f"TransformerBlock grad mismatch on {n1}: {(p1.grad - p2.grad).abs().max():.2e}"
        )

    # Full M5Policy._compute_slow_context & forward_sequence:
    # B=3, T=16, refresh=4 -> R=4 -> B*R=12; C=6, M=3 -> N=9 -> B*R*N = 108 > 16!
    # Also sp_step = min(16, (31)//4) = 7 < 12 (exercises space_blocks chunking!),
    # and ax_factor = max(6, 3, 4) = 6 -> B*R*6 = 72 > 16 (exercises axial_blocks chunking!).
    torch.manual_seed(202)
    cfg = M5Config(size="tiny", refresh=4, window=16, patch=4, use_temporal_transformer=True, grad_ckpt=grad_ckpt)
    net_ref = M5Policy(cfg).train()
    net_chk = copy.deepcopy(net_ref).train()

    obs_seq, prior, dt = _make_random_obs_v2_seq(3, 16, 6, 3, seed=55, with_dv=True, with_zone=True)
    mu1, ls1, st1 = net_ref.forward_sequence(obs_seq, prior, dt)
    (mu1.pow(2).mean() + ls1.pow(2).mean()).backward()

    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_SDPA_MAX_BATCH", 16)
        mu2, ls2, st2 = net_chk.forward_sequence(obs_seq, prior, dt)
        (mu2.pow(2).mean() + ls2.pow(2).mean()).backward()

    assert float((mu1 - mu2).detach().abs().max()) < 1e-6, f"Chunked mu diff={(mu1 - mu2).detach().abs().max():.2e}"
    assert float((ls1 - ls2).detach().abs().max()) < 1e-6, f"Chunked ls diff={(ls1 - ls2).detach().abs().max():.2e}"
    assert torch.allclose(st1.cached_edge.detach(), st2.cached_edge.detach(), atol=2e-6, rtol=1e-6)
    for (n1, p1), (_, p2) in zip(net_ref.named_parameters(), net_chk.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing grad on {n1}"
            diff = float((p1.grad - p2.grad).abs().max())
            assert diff < 1e-6, f"Chunked grad mismatch on {n1} (grad_ckpt={grad_ckpt}): {diff:.2e}"


# ==============================================================================
# 2. FP32 Exact Replay & BF16 Precision / Batch-Size Parity + Tensor-Core GEMM Check
# ==============================================================================
def test_fp32_and_bf16_replay_and_batch_size_parity() -> None:
    torch.manual_seed(41)
    # 2A. FP32 exact step vs sequence parity (< 1e-5) with mid-refresh warm state + padded channels
    cfg_small = M5Config(size="tiny", refresh=4, window=16, patch=4, use_temporal_transformer=True)
    net = M5Policy(cfg_small).eval()
    b, t_len, c, m = 4, 20, 12, 5
    obs_seq, prior, dt = _make_random_obs_v2_seq(b, t_len, c, m, seed=77, with_dv=True, with_zone=True, err_scale=3.0)
    # Pad last 2 CVs and last MV on batch items 1 and 3 to exercise masked channels in MS + GRU!
    obs_seq.cv_mask[1::2, :, -2:] = 0.0
    obs_seq.mv_mask[1::2, :, -1:] = 0.0
    obs_seq.cv_feat[1::2, :, -2:] = 0.0
    obs_seq.mv_feat[1::2, :, -1:] = 0.0

    warm_seq, _, _ = _make_random_obs_v2_seq(b, 7, c, m, seed=88, with_dv=True, with_zone=True)
    warm_seq.cv_mask[1::2, :, -2:] = 0.0
    warm_seq.mv_mask[1::2, :, -1:] = 0.0

    with torch.no_grad():
        _, _, warm_st = net.forward_sequence(warm_seq, prior, dt)
        mu_seq_f32, ls_seq_f32, end_seq_f32 = net.forward_sequence(obs_seq, prior, dt, init_state=warm_st.clone())
        st = warm_st.clone()
        ms_f32, ls_f32 = [], []
        for ti in range(t_len):
            a_t, l_t, st = net.step_act(slice_obs_v2_step(obs_seq, ti), prior, dt, st)
            ms_f32.append(a_t)
            ls_f32.append(l_t)
        mu_step_f32 = torch.stack(ms_f32, dim=1)
        ls_step_f32 = torch.stack(ls_f32, dim=1)

    assert float((mu_seq_f32 - mu_step_f32).abs().max()) < 1e-5
    assert float((ls_seq_f32 - ls_step_f32).abs().max()) < 1e-5
    assert float((end_seq_f32.gru_h - st.gru_h).abs().max()) < 1e-5
    assert float((end_seq_f32.ms_e1 - st.ms_e1).abs().max()) < 1e-5
    assert float((end_seq_f32.ms_e2 - st.ms_e2).abs().max()) < 1e-5
    # Verify padded MV actions stay strictly 0
    assert float(mu_seq_f32[1::2, :, -1:].abs().max()) == 0.0

    # 2B. Verify BF16 autocast keeps heavy GEMMs on BF16 Tensor Cores while tightening BF16 replay drift
    torch.manual_seed(41)
    t_cfg = M5TrainConfig(
        size="small",
        refresh=8,
        window=128,
        patch=8,
        steps=64,
        groups=2,
        batch=4,
        micro_batch=4,
        time_chunk=64,
        max_prehistory=0,
        use_critic=True,
        use_aux_sysid=True,
        use_work_order=False,
        device="cpu",
    )
    wrapper = M5TrainWrapper(t_cfg.to_m5_config(), priv_dim=16, use_critic=True).eval()
    ticket = M5Ticket(
        step_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        prior_mode="none",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=False,
        use_work_order=False,
        batch_size=4,
        env_seed=10_000_123,
        wo_seed=10_000_456,
        action_seed=10_000_789,
    )
    batch, state, _ = build_hflash_batch_for_ticket(ticket, steps=t_cfg.steps, device="cpu")
    buf = rollout_m5_batch(wrapper, batch, state, ticket, t_cfg, device=torch.device("cpu"), use_bf16=False)
    pol = wrapper.policy

    # Record output dtypes of heavy Linear layers under CPU BF16 autocast
    heavy_dtypes: dict[str, torch.dtype] = {}
    heavy_names = (
        "temp_blocks.0.qkv",
        "edge_mlp.0",
        "axial_blocks.0.mlp.0",
        "c2m_val_c",
        "refine_steps.0.cv_resid.0",
    )
    hooks = []
    for nm in heavy_names:
        mod = pol.get_submodule(nm)
        hooks.append(
            mod.register_forward_hook(
                lambda _m, _i, out, _nm=nm: heavy_dtypes.__setitem__(_nm, out.dtype)
            )
        )

    obs_u4 = _slice_obs_batch(buf.obs_seq, slice(4, 5))
    st_u4_init = _slice_m5_state(buf.init_m5_state, slice(4, 5))

    with torch.no_grad():
        mu_f32_h, _, _ = pol.forward_sequence(buf.obs_seq, buf.prior, buf.dt, init_state=buf.init_m5_state)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mu_seq_b8, _, _ = pol.forward_sequence(buf.obs_seq, buf.prior, buf.dt, init_state=buf.init_m5_state)
            mu_seq_b1, _, _ = pol.forward_sequence(obs_u4, buf.prior[4:5], buf.dt[4:5], init_state=st_u4_init)
            st8 = buf.init_m5_state.clone()
            st1 = st_u4_init.clone()
            m8_l, m1_l = [], []
            for ti in range(t_cfg.steps):
                a8, _, st8 = pol.step_act(slice_obs_v2_step(buf.obs_seq, ti), buf.prior, buf.dt, st8)
                a1, _, st1 = pol.step_act(slice_obs_v2_step(obs_u4, ti), buf.prior[4:5], buf.dt[4:5], st1)
                m8_l.append(a8)
                m1_l.append(a1)
            mu_st_b8 = torch.stack(m8_l, dim=1)
            mu_st_b1 = torch.stack(m1_l, dim=1)

    for h in hooks:
        h.remove()

    # Every heavy GEMM MUST still execute in bfloat16 Tensor Core dtype!
    for nm in heavy_names:
        assert heavy_dtypes.get(nm) == torch.bfloat16, f"Heavy GEMM {nm} lost BF16 autocast: {heavy_dtypes.get(nm)}"

    # Baseline on this exact Hflash 12x5 batch was:
    #   FP32 vs BF16 = 3.55e-2, step(8) vs seq(8) = 3.44e-2, step(8) vs step(1) = 3.44e-2
    fp32_vs_bf16 = float((mu_f32_h - mu_seq_b8).abs().max())
    step8_vs_seq8 = float((mu_st_b8 - mu_seq_b8).abs().max())
    step8_vs_step1 = float((mu_st_b8[4:5] - mu_st_b1).abs().max())
    seq8_vs_seq1 = float((mu_seq_b8[4:5] - mu_seq_b1).abs().max())
    p99_step_seq = float((mu_st_b8 - mu_seq_b8).abs().quantile(0.99))
    assert fp32_vs_bf16 < 2.0e-2, f"BF16 vs FP32 regressed: {fp32_vs_bf16:.3e}"
    assert step8_vs_seq8 < 1.5e-2, f"BF16 step(8) vs seq(8) regressed: {step8_vs_seq8:.3e}"
    assert step8_vs_step1 < 1.5e-2, f"BF16 step(8) vs step(1) regressed: {step8_vs_step1:.3e}"
    assert seq8_vs_seq1 < 3e-3, f"BF16 seq(8) vs seq(1) regressed: {seq8_vs_seq1:.3e}"
    assert p99_step_seq < 4e-3, f"BF16 p99 step vs seq regressed: {p99_step_seq:.3e}"

    # 2C. Pure `.bfloat16()` weights on RMSNorm / TransformerBlock / AxialPairMix preserve input dtype cleanly!
    rn_bf = RMSNorm(16).bfloat16()
    x_bf = torch.randn(2, 16, dtype=torch.bfloat16)
    y_bf = rn_bf(x_bf)
    assert y_bf.dtype == torch.bfloat16 and torch.isfinite(y_bf).all()
    # Under autocast with FP32 weights, RMSNorm preserves FP32 for downstream SiLU/residuals
    rn_f32 = RMSNorm(16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert rn_f32(x_bf).dtype == torch.float32


# ==============================================================================
# 3. CascadedMultiScaleMemory Vectorized Sequence Scan Exact Forward & Backward
# ==============================================================================
@pytest.mark.parametrize("t_len", [0, 1, 17, 64, 128])
def test_cascaded_multi_scale_memory_vectorized_scan_exact_fwd_and_grad(t_len: int) -> None:
    torch.manual_seed(303 + t_len)
    b, n, d_ch, d_ms = 3, 9, 64, 16
    ms_ref = CascadedMultiScaleMemory(d_ch, d_ms)
    # Test extreme decay_logits near clamping boundaries (tau ~ 0.8 and tau ~ 200) for zero NaN!
    with torch.no_grad():
        ms_ref.decay_logits.copy_(torch.tensor([-2.0, 1.5, 6.0]))
    ms_vec = copy.deepcopy(ms_ref)

    u_raw = torch.randn(b, t_len, n, d_ms)
    mask = torch.ones(b, t_len, n)
    mask[:, :, -2:] = 0.0
    u_raw = u_raw * mask[..., None]
    e1_0_raw = torch.randn(b, n, 3, d_ms) * mask[:, :1, :, None].squeeze(1)[..., None] if t_len > 0 else torch.randn(b, n, 3, d_ms)
    e2_0_raw = torch.randn(b, n, 3, d_ms) * mask[:, :1, :, None].squeeze(1)[..., None] if t_len > 0 else torch.randn(b, n, 3, d_ms)

    u1 = u_raw.clone().requires_grad_(True)
    e1a = e1_0_raw.clone().requires_grad_(True)
    e2a = e2_0_raw.clone().requires_grad_(True)
    c1, c2 = e1a, e2a
    feats = []
    for ti in range(t_len):
        f_t, c1, c2 = ms_ref.step_from_u(u1[:, ti], c1, c2, mask[:, ti])
        feats.append(f_t)
    f_ref = torch.stack(feats, dim=1) if t_len > 0 else u1.new_empty((b, 0, n, 9 * d_ms))
    loss_ref = (f_ref.pow(2).mean() if t_len > 0 else 0.0) + c1.pow(2).mean() + c2.pow(2).mean()
    loss_ref.backward()

    u2 = u_raw.clone().requires_grad_(True)
    e1b = e1_0_raw.clone().requires_grad_(True)
    e2b = e2_0_raw.clone().requires_grad_(True)
    f_vec, c1_v, c2_v = ms_vec.forward_sequence(u2, e1b, e2b, mask)
    loss_vec = (f_vec.pow(2).mean() if t_len > 0 else 0.0) + c1_v.pow(2).mean() + c2_v.pow(2).mean()
    loss_vec.backward()

    assert torch.isfinite(f_vec).all() and torch.isfinite(c1_v).all() and torch.isfinite(c2_v).all()
    if t_len > 0:
        assert float((f_ref - f_vec).detach().abs().max()) < 5e-6, f"T={t_len} feat diff={(f_ref - f_vec).detach().abs().max():.2e}"
        assert float((u1.grad - u2.grad).abs().max()) < 1e-6, f"T={t_len} u.grad diff={(u1.grad - u2.grad).abs().max():.2e}"
    assert float((c1 - c1_v).detach().abs().max()) < 2e-6
    assert float((c2 - c2_v).detach().abs().max()) < 2e-6
    assert float((e1a.grad - e1b.grad).abs().max()) < 1e-6
    assert float((e2a.grad - e2b.grad).abs().max()) < 1e-6
    if t_len > 0:
        assert ms_ref.decay_logits.grad is not None and ms_vec.decay_logits.grad is not None
        assert torch.isfinite(ms_vec.decay_logits.grad).all()
        assert float((ms_ref.decay_logits.grad - ms_vec.decay_logits.grad).abs().max()) < 1e-6


# ==============================================================================
# 4. FastGRUCell Fused step() & forward_sequence() Exact Forward & Backward
# ==============================================================================
@pytest.mark.parametrize("t_len", [0, 1, 17, 64])
def test_fast_gru_cell_fused_step_and_sequence_exact_fwd_and_grad(t_len: int) -> None:
    torch.manual_seed(404 + t_len)
    b, n, d = 3, 8, 48
    gru_ref = FastGRUCell(d)
    gru_seq = copy.deepcopy(gru_ref)

    x_raw = torch.randn(b, t_len, n, d)
    mask = torch.ones(b, t_len, n)
    mask[:, :, -2:] = 0.0
    h0_raw = torch.randn(b, n, d) * (mask[:, 0, :, None] if t_len > 0 else 1.0)

    x1 = x_raw.clone().requires_grad_(True)
    h1 = h0_raw.clone().requires_grad_(True)
    if t_len > 0:
        ih1 = gru_ref.precompute_ih(x1)
        h_cur = h1
        outs = []
        for ti in range(t_len):
            h_cur = gru_ref.step_from_ih(ih1[:, ti], h_cur, mask[:, ti])
            outs.append(h_cur)
        y_ref = torch.stack(outs, dim=1)
    else:
        y_ref = x1.new_empty((b, 0, n, d))
        h_cur = h1
    ((y_ref.pow(2).mean() if t_len > 0 else 0.0) + h_cur.pow(2).mean()).backward()

    x2 = x_raw.clone().requires_grad_(True)
    h2 = h0_raw.clone().requires_grad_(True)
    y_vec, h_end = gru_seq.forward_sequence(x2, h2, mask)
    ((y_vec.pow(2).mean() if t_len > 0 else 0.0) + h_end.pow(2).mean()).backward()

    if t_len > 0:
        assert float((y_ref - y_vec).detach().abs().max()) < 1e-6
        assert float((x1.grad - x2.grad).abs().max()) < 1e-6
    assert float((h_cur - h_end).detach().abs().max()) < 1e-6
    assert float((h1.grad - h2.grad).abs().max()) < 1e-6
    for (nm, p1), (_, p2) in zip(gru_ref.named_parameters(), gru_seq.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None
            assert float((p1.grad - p2.grad).abs().max()) < 1e-6, f"GRU grad mismatch on {nm}"

    # Verify fused step() matches step_from_ih() on single tick
    if t_len > 0:
        with torch.no_grad():
            s_ref = gru_ref.step_from_ih(gru_ref.precompute_ih(x_raw[:, 0]), h0_raw, mask[:, 0])
            s_fused = gru_seq.step(x_raw[:, 0], h0_raw, mask[:, 0])
            assert float((s_ref - s_fused).abs().max()) < 1e-6


# ==============================================================================
# 5. _EdgeC2MReduce & _EdgeM2CReduce L==1 Fast Path & L==8 Path Exact Fwd & Grad
# ==============================================================================
@pytest.mark.parametrize("l_len", [1, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_edge_c2m_and_m2c_reduce_l1_and_l8_exact_fwd_and_grad(
    l_len: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(505 + l_len)
    b, s, c, m, h, dh = 2, 3, 12, 5, 4, 16

    # --- C2M ---
    xc_raw = torch.randn(b, s, l_len, c, h, dh, dtype=dtype)
    ec_raw = torch.randn(b, s, c, m, h, dh, dtype=dtype)
    wc_raw = torch.softmax(torch.randn(b, s, l_len, c, m, h, dtype=torch.float32), dim=3)

    # Naive FP32 exact reference
    xc1 = xc_raw.clone().requires_grad_(True)
    ec1 = ec_raw.clone().requires_grad_(True)
    wc1 = wc_raw.clone().requires_grad_(True)
    out_c2m_ref = ((xc1[:, :, :, :, None].float() * ec1[:, :, None].float()) * wc1.float().unsqueeze(-1)).sum(dim=3)
    grad_out_c = torch.randn_like(out_c2m_ref)
    (out_c2m_ref * grad_out_c).sum().backward()

    xc2 = xc_raw.clone().requires_grad_(True)
    ec2 = ec_raw.clone().requires_grad_(True)
    wc2 = wc_raw.clone().requires_grad_(True)
    out_c2m = _edge_c2m_reduce(xc2, ec2, wc2)
    assert out_c2m.dtype == torch.float32
    (out_c2m * grad_out_c).sum().backward()

    tol = 1e-6 if dtype == torch.float32 else 1e-5
    grad_tol = 1e-5 if dtype == torch.float32 else 2e-2  # BF16 input grad quantizes to 7-bit BF16 on cast
    assert float((out_c2m_ref - out_c2m).detach().abs().max()) < tol
    assert float((xc1.grad.float() - xc2.grad.float()).abs().max()) < grad_tol
    assert float((ec1.grad.float() - ec2.grad.float()).abs().max()) < grad_tol
    assert float((wc1.grad - wc2.grad).abs().max()) < 1e-5

    # Verify no_grad fast path on L==1 matches exact reference!
    if l_len == 1:
        with torch.no_grad():
            out_c2m_ng = _edge_c2m_reduce(xc_raw, ec_raw, wc_raw)
        assert float((out_c2m_ref.detach() - out_c2m_ng).abs().max()) < tol

    # --- M2C ---
    xm_raw = torch.randn(b, s, l_len, m, h, dh, dtype=dtype)
    em_raw = torch.randn(b, s, c, m, h, dh, dtype=dtype)
    wm_raw = torch.softmax(torch.randn(b, s, l_len, c, m, h, dtype=torch.float32), dim=4)

    xm1 = xm_raw.clone().requires_grad_(True)
    em1 = em_raw.clone().requires_grad_(True)
    wm1 = wm_raw.clone().requires_grad_(True)
    out_m2c_ref = ((xm1[:, :, :, None, :].float() * em1[:, :, None].float()) * wm1.float().unsqueeze(-1)).sum(dim=4)
    grad_out_m = torch.randn_like(out_m2c_ref)
    (out_m2c_ref * grad_out_m).sum().backward()

    xm2 = xm_raw.clone().requires_grad_(True)
    em2 = em_raw.clone().requires_grad_(True)
    wm2 = wm_raw.clone().requires_grad_(True)
    out_m2c = _edge_m2c_reduce(xm2, em2, wm2)
    assert out_m2c.dtype == torch.float32
    (out_m2c * grad_out_m).sum().backward()

    assert float((out_m2c_ref - out_m2c).detach().abs().max()) < tol
    assert float((xm1.grad.float() - xm2.grad.float()).abs().max()) < grad_tol
    assert float((em1.grad.float() - em2.grad.float()).abs().max()) < grad_tol
    assert float((wm1.grad - wm2.grad).abs().max()) < 1e-5

    if l_len == 1:
        with torch.no_grad():
            out_m2c_ng = _edge_m2c_reduce(xm_raw, em_raw, wm_raw)
        assert float((out_m2c_ref.detach() - out_m2c_ng).abs().max()) < tol

    # Prove FP32 reduction in _EdgeC2MReduce is strictly more accurate than naive BF16 summation on C=48!
    if dtype == torch.bfloat16 and l_len == 1:
        xc48 = torch.randn(2, 1, 1, 48, 4, 32, dtype=torch.bfloat16)
        ec48 = torch.randn(2, 1, 48, 20, 4, 32, dtype=torch.bfloat16)
        wc48 = torch.softmax(torch.randn(2, 1, 1, 48, 20, 4, dtype=torch.float32), dim=3)
        exact = ((xc48[:, :, :, :, None].float() * ec48[:, :, None].float()) * wc48.unsqueeze(-1)).sum(dim=3)
        naive_bf16 = ((xc48[:, :, :, :, None] * ec48[:, :, None]) * wc48.bfloat16().unsqueeze(-1)).sum(dim=3).float()
        ours = _EdgeC2MReduce.apply(xc48, ec48, wc48)
        err_naive = float((exact - naive_bf16).abs().max())
        err_ours = float((exact - ours).abs().max())
        assert err_ours < 1e-6 and err_naive > 50.0 * max(err_ours, 1e-7), (
            f"Expected FP32 reduction ({err_ours:.2e}) << BF16 sum ({err_naive:.2e})"
        )


# ==============================================================================
# 6. compile_modules() Dynamic Multi-Shape, Zero Graph Breaks & Zero CPU Sync
# ==============================================================================
def test_compile_modules_dynamic_multi_shape_zero_graph_breaks_and_deploy_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    torch.manual_seed(606)
    cfg = M5Config(size="tiny", refresh=4, window=16, patch=4, use_temporal_transformer=True)
    net_eager = M5Policy(cfg)
    net_comp = copy.deepcopy(net_eager).compile_modules(backend="aot_eager", dynamic=True)

    # deepcopy & export_deploy_state_dict must work cleanly with zero _orig_mod pollution
    dup = copy.deepcopy(net_comp)
    assert len(dup._compiled_fns) == 0
    sd = export_deploy_state_dict(net_comp)
    assert set(sd.keys()) == set(net_eager.state_dict().keys())
    assert all("_orig_mod" not in k for k in sd)

    # Run across 5 diverse plant shapes (12x5, 24x10, 48x20, mech 7x3, comp 18x6)
    shapes = ((12, 5), (24, 10), (48, 20), (7, 3), (18, 6))
    for c, m in shapes:
        obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, c, m, seed=600 + c, with_dv=True, with_zone=True)
        net_eager.train()
        net_comp.train()
        net_eager.zero_grad()
        net_comp.zero_grad()

        mu_e, ls_e, _ = net_eager.forward_sequence(obs_seq, prior, dt)
        mu_c, ls_c, _ = net_comp.forward_sequence(obs_seq, prior, dt)
        assert float((mu_e - mu_c).detach().abs().max()) < 1e-5, f"compiled fwd mismatch {c}x{m}"
        assert float((ls_e - ls_c).detach().abs().max()) < 1e-5, f"compiled ls mismatch {c}x{m}"

        (mu_e.pow(2).mean() + ls_e.pow(2).mean()).backward()
        (mu_c.pow(2).mean() + ls_c.pow(2).mean()).backward()
        max_g = max(
            float((pe.grad - pc.grad).abs().max())
            for pe, pc in zip(net_eager.parameters(), net_comp.parameters())
            if pe.grad is not None
        )
        assert max_g < 1e-4, f"compiled grad mismatch {c}x{m}: {max_g:.2e}"

        net_eager.eval()
        net_comp.eval()
        with torch.no_grad():
            ste, stc = None, None
            for ti in range(4):
                obs_t = slice_obs_v2_step(obs_seq, ti)
                ae, _, ste = net_eager.step_act(obs_t, prior, dt, ste)
                ac, _, stc = net_comp.step_act(obs_t, prior, dt, stc)
                assert float((ae - ac).abs().max()) < 1e-5, f"compiled step_act mismatch {c}x{m} t={ti}"

    # Zero graph breaks & bounded frame count (no per-shape recompilation thrash across 5 shapes!)
    graph_breaks = dict(torch._dynamo.utils.counters["graph_break"])
    frames_total = int(torch._dynamo.utils.counters["frames"].get("total", 0))
    assert len(graph_breaks) == 0, f"Unexpected graph breaks in compile_modules: {graph_breaks}"
    assert frames_total <= 12, f"Shape recompilation thrash detected across 5 shapes: frames={frames_total}"

    # Uncompile returns cleanly to eager mode
    net_comp.uncompile_modules()
    assert len(net_comp._compiled_fns) == 0

    # Zero CPU syncs (.item/.cpu/.tolist/.nonzero) in BOTH step_act AND forward_sequence!
    def _forbid(self, *args, **kwargs):
        raise AssertionError("Forbidden host CPU sync (.item/.cpu/.tolist/.nonzero)!")

    obs_sync, prior_sync, dt_sync = _make_random_obs_v2_seq(2, 16, 12, 5, seed=707, with_dv=True, with_zone=True)
    net_eager.eval()
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid)
        mp.setattr(torch.Tensor, "cpu", _forbid)
        mp.setattr(torch.Tensor, "tolist", _forbid)
        mp.setattr(torch.Tensor, "nonzero", _forbid)
        with torch.no_grad():
            net_eager.forward_sequence(obs_sync, prior_sync, dt_sync)
            st = None
            for ti in range(9):  # covers tick 0 refresh, fast ticks 1..7, tick 8 refresh
                _, _, st = net_eager.step_act(slice_obs_v2_step(obs_sync, ti), prior_sync, dt_sync, st)
