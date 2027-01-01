"""Tests for PR #825: Roof-Line Throughput, Moving-EMA Active Anchor, and Opt-In Cold-Start B3 Supervision.

Verifies all 4 clean deliverables:
  1. Zero-copy GQA-as-`q_len=n_rep` temporal SDPA exact parity (`< 1e-6` FP32, `0.0` BF16) for
     both `M6Policy` and `M7DeepPolicy` (masked and unmasked, `_forward_step_core`,
     `_forward_step_core_inplace`, and eager `forward_step`), plus static `forward_seq` prefix padding.
  2. `B >= 1` compile guards across `M6Policy` and `M7DeepPolicy` (`mb == 1` actually compiles!),
     dead `--grad-ckpt-min-nodes` / `--grad-ckpt-max-edges` / `--grad-ckpt-auto` CLI fix,
     BF16 frozen `anchor_model` (`gru` FP32), `ep == 0` cached `pol_st_k0` skipping redundant
     prefix replay, deferred hot-loop sync parity, and `CUDAGraphM6Stepper(max_cache_size=4)` cap.
  3. Opt-in Moving-EMA Active Anchor (`--anchor-active-mode {frozen,ema}`): bit-exact `"frozen"`
     legacy parity vs `"ema"` keeping `unit_quiet_mask == True` quiet plants permanently anchored
     to Step-0 frozen `anchor_model` while active (`~unit_quiet_mask`) plants track moving EMA
     refreshed every `--anchor-ema-refresh-steps N` steps, plus checkpoint save/load round-trip.
  4. Opt-in Phase-1 Non-Quiet Cold-Start `dual_mv` Supervision (`--b3-allow-cold-dual-oracle`):
     100% legacy parity when `False`; when `True`, quiet plants remain strictly blocked, and
     non-quiet cold-start `dual_mv`/blind units undergo a strictly public, sign-agnostic,
     zero-mean reversible commissioning probe with ZERO privileged Oracle execution and ZERO
     Oracle action labels before `cum_du > 1e-3` AND `k_sim >= max(blind_start, k_first_exc + probe_steps)`.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters

from aio.m6.b3_fastpath import (
    ColdDualCausalProbeGate,
    compute_b3_handoff_eligibility,
    run_fast_best_of_3_rollout,
)
from aio.m6.model import (
    CF_M6,
    MF_M6_V2,
    CausalTemporalAttn,
    M6Config,
    M6Policy,
    _apply_rope_1d,
    _m6_compile_shape_ok,
)
from aio.m6.rloo_v2 import compute_delta_box_anchor_loss_with_breakdown
from aio.m6.rloo_v2_trainer import (
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    _cast_seq_inputs_for_model,
    _convert_model_to_bf16_keep_gru_fp32,
    _copy_policy_weights_inplace,
    _resolve_microbatch_size,
    _should_use_grad_ckpt,
    build_hflash_linear_arena_batch,
)
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy
from hflash.core.step import observe as hflash_observe, reset as hflash_reset
from scripts.train_m6 import (
    build_arg_parser as build_m6_arg_parser,
    build_m6_train_config_from_args,
)
from scripts.train_m6_rloo_v2 import (
    build_arg_parser as build_rloo_arg_parser,
    build_config_from_args as build_rloo_config_from_args,
)


def _make_seq_inputs(
    B: int, T: int, C: int, M: int, mf_dim: int, *, seed: int = 123, dual_all: bool = False
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cv = torch.randn(B, T, C, CF_M6, generator=g)
    mv = torch.randn(B, T, M, mf_dim, generator=g)
    pp = torch.zeros(B, T, C, M, 3)
    pp[..., 0] = (torch.rand(B, T, C, M, generator=g) > 0.5).float() * 2.0 - 1.0
    pp[..., 1] = (torch.rand(B, T, C, M, generator=g) > 0.3).float()
    pp[..., 2] = pp[..., 1]
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    ss = torch.where(torch.rand(B, T, M, generator=g) > 0.5, 1.0, -1.0)
    dual = torch.ones(B, T, M, dtype=torch.bool) if dual_all else torch.zeros(B, T, M, dtype=torch.bool)
    return cv, mv, pp, cm, mm, ss, dual


def _ref_step_sdpa_enable_gqa(
    attn: CausalTemporalAttn,
    x: torch.Tensor,
    on: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    t_ptr: int,
    t0: int,
    step_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Reference single-tick temporal attention using legacy `enable_gqa=(n_rep > 1)`."""
    B, N, _ = x.shape
    H, H_kv, dh, W = attn.n_heads, attn.n_kv_heads, attn.head_dim, attn.window
    dt = x.dtype
    xn = attn.norm(x)
    q = attn.q_norm(attn.q_proj(xn).reshape(B, N, H, dh)).unsqueeze(-2)
    k_cur = attn.k_norm(attn.k_proj(xn).reshape(B, N, H_kv, dh))
    v_cur = attn.v_proj(xn).reshape(B, N, H_kv, dh)

    ang = torch.tensor(float(t0), device=x.device, dtype=torch.float32) * attn._inv_freq
    cos, sin = ang.cos().to(dt), ang.sin().to(dt)
    q = _apply_rope_1d(q, cos, sin)
    k_cur = _apply_rope_1d(k_cur, cos, sin)

    kr = k_ring.to(device=x.device, dtype=dt).clone()
    vr = v_ring.to(device=x.device, dtype=dt).clone()
    kr[:, :, :, t_ptr] = k_cur
    vr[:, :, :, t_ptr] = v_cur

    y = F.scaled_dot_product_attention(
        q.reshape(B * N, H, 1, dh),
        kr.to(q.dtype).reshape(B * N, H_kv, W, dh),
        vr.to(q.dtype).reshape(B * N, H_kv, W, dh),
        attn_mask=step_mask,
        enable_gqa=(attn.n_rep > 1),
    )
    return x + attn.out_proj(y.reshape(B, N, attn.d_ch)) * on[..., None]


# ==============================================================================
# 1. Zero-Copy GQA-as-`q_len=n_rep` Temporal SDPA Parity (`M6Policy` & `M7DeepPolicy`)
# ==============================================================================
@pytest.mark.parametrize("n_heads,d_ch", [(8, 64), (12, 96), (4, 32), (2, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("masked", [True, False])
def test_gqa_qlen_temporal_sdpa_exact_parity(n_heads: int, d_ch: int, dtype: torch.dtype, masked: bool) -> None:
    """Verify GQA-as-`q_len=n_rep` temporal SDPA matches `enable_gqa=True` (`< 1e-6` FP32, `0.0` BF16)."""
    torch.manual_seed(8251)
    B, N, W = 2, 7, 16
    attn = CausalTemporalAttn(d_ch=d_ch, n_heads=n_heads, window=W, n_layers=2).eval().to(dtype)

    g = torch.Generator().manual_seed(42)
    x = torch.randn(B, N, d_ch, generator=g).to(dtype)
    on = torch.ones(B, N, dtype=dtype)
    on[0, -1] = 0
    k_ring = torch.randn(B, N, attn.n_kv_heads, W, attn.head_dim, generator=g).to(dtype)
    v_ring = torch.randn(B, N, attn.n_kv_heads, W, attn.head_dim, generator=g).to(dtype)
    t_ptr = 5
    t0 = 13
    t_filled = torch.tensor([5, 9], dtype=torch.long) if masked else torch.full((B,), W, dtype=torch.long)

    if masked:
        filled_n = (t_filled + 1).clamp_max(W)
        slot_age = torch.remainder(t_ptr - attn._ar_w, W)
        valid = slot_age[None, :] < filled_n[:, None]
        step_mask: torch.Tensor | None = valid[:, None, None, None, :].expand(B, N, 1, 1, W).reshape(B * N, 1, 1, W)
    else:
        step_mask = None

    with torch.no_grad():
        y_ref = _ref_step_sdpa_enable_gqa(attn, x, on, k_ring, v_ring, t_ptr, t0, step_mask)

        # Path A: `_forward_step_core` (out-of-place)
        t_ptr_t = torch.tensor([t_ptr], dtype=torch.long)
        t0_t = torch.tensor([t0], dtype=torch.long)
        y_core, _, _ = attn._forward_step_core(
            x, on, k_ring.clone(), v_ring.clone(), t_ptr_t, t_filled, t0_t,
            step_mask=step_mask, all_full=(not masked),
        )

        # Path B: `_forward_step_core_inplace` (CUDA graph hot path)
        y_ip = attn._forward_step_core_inplace(
            x, on, k_ring.clone(), v_ring.clone(), t_ptr_t, t0_t, step_mask=step_mask
        )

        # Path C: `forward_step` eager fallback
        y_eager, _, _ = attn.forward_step(
            x, on, k_ring.clone(), v_ring.clone(), t_ptr, t_filled, t0,
            all_full=(not masked), inplace_state=False, attn_mask=step_mask, mask_ready=True,
        )

    tol = 0.0 if dtype == torch.bfloat16 else 1e-6
    for nm, y_got in (("core", y_core), ("inplace", y_ip), ("eager", y_eager)):
        diff = float((y_got.float() - y_ref.float()).abs().max().item())
        assert diff <= tol, f"[{nm} H={n_heads} H_kv={attn.n_kv_heads} {dtype} masked={masked}] max|diff|={diff} > {tol}"


def test_gqa_qlen_end_to_end_m6_and_m7_deep_seq_step_parity() -> None:
    """Verify full `M6Policy` and `M7DeepPolicy` multi-tick `step` == `forward_seq` parity under GQA `n_rep > 1`."""
    torch.manual_seed(8252)
    B, T, C, M = 2, 10, 4, 3

    m6_cfg = M6Config(
        size="small", d_ch=64, d_edge=32, n_layers=2, n_heads=8, d_ff=128,
        temp_window=8, use_temporal=True, selective_graph=True,
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
    )
    m6_pol = M6Policy(m6_cfg).eval()
    assert any(b.temp_attn is not None and b.temp_attn.n_rep > 1 for b in m6_pol.blocks)

    m7_cfg = M7DeepConfig(
        size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=8, d_ff=128,
        max_lag=16, temp_window=8, obs_version="clean_v3", action_space="box_v2",
    )
    m7_pol = M7DeepPolicy(m7_cfg).eval()
    assert any(b.temp_attn is not None and b.temp_attn.n_rep > 1 for b in m7_pol.blocks)

    inp = _make_seq_inputs(B, T, C, M, MF_M6_V2, seed=77, dual_all=False)
    for name, pol in (("M6Policy", m6_pol), ("M7DeepPolicy", m7_pol)):
        with torch.no_grad():
            o_seq = pol.forward_seq(*inp, compact_ms=True)
            st = None
            step_a = []
            for t in range(T):
                r = pol.step(*(x[:, t] for x in inp), st, inplace_state=True, compact_ms=True)
                st = r["state"]
                step_a.append(r["a_can"])
            a_step = torch.stack(step_a, dim=1)
        diff = float((o_seq["a_can"] - a_step).abs().max().item())
        assert diff < 1e-5, f"{name} forward_seq vs step diff={diff}"


def test_causal_temporal_attn_static_prefix_left_pad_parity() -> None:
    """Verify static-compiled (`dynamic=False`) left-padding of short prefix KV (`L_p < W, L_p + T >= W`) is lossless."""
    torch._dynamo.reset()
    torch.manual_seed(8253)
    B, C, M = 1, 4, 3
    cfg = M6Config(
        size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
        temp_window=8, use_temporal=True, selective_graph=True,
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
    )
    pol_e = M6Policy(cfg).eval()
    pol_c = copy.deepcopy(pol_e).compile_modules(seq=True, step=False, dynamic=False, backend="aot_eager").eval()
    try:
        # Prefix length 3 (< W=8), main sequence T=8 (L_p + T = 11 >= W=8)
        inp_pre = _make_seq_inputs(B, 3, C, M, MF_M6_V2, seed=11)
        inp_seg = _make_seq_inputs(B, 8, C, M, MF_M6_V2, seed=12)
        with torch.no_grad():
            st_e = pol_e.forward_seq(*inp_pre, compact_ms=True)["state"]
            st_c = pol_c.forward_seq(*inp_pre, compact_ms=True)["state"]
            oe = pol_e.forward_seq(*inp_seg, state=st_e, compact_ms=True)
            oc = pol_c.forward_seq(*inp_seg, state=st_c, compact_ms=True)
        assert float((oe["a_can"] - oc["a_can"]).abs().max().item()) < 1e-5
        assert oe["state"].t_k_ring is not None and oc["state"].t_k_ring is not None
        assert float((oe["state"].t_k_ring - oc["state"].t_k_ring).abs().max().item()) < 1e-5
    finally:
        pol_c.uncompile_modules()


# ==============================================================================
# 2. `B >= 1` Compile Guards, `--grad-ckpt-min-nodes`, BF16 Anchor, `pol_st_k0`, Stepper Cap
# ==============================================================================
def test_b1_compile_guards_m6_and_m7_deep() -> None:
    """Verify `B == 1` (`mb == 1`) is actually compiled on BOTH `M6Policy` and `M7DeepPolicy` with exact parity."""
    assert _m6_compile_shape_ok(1, 12, 5, 16) is True
    assert _m6_compile_shape_ok(1, 48, 20, 192) is True
    assert _m6_compile_shape_ok(0, 12, 5, 16) is False
    assert _m6_compile_shape_ok(1, 1, 5, 16) is False
    assert _m6_compile_shape_ok(1, 12, 1, 16) is False
    assert _m6_compile_shape_ok(1, 12, 5, 1) is False

    B, T, C, M = 1, 6, 4, 3
    inp = _make_seq_inputs(B, T, C, M, MF_M6_V2, seed=8254)

    m6_e = M6Policy(
        M6Config(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
            temp_window=8, use_temporal=True, selective_graph=True,
            obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
        )
    ).train()
    m7_e = M7DeepPolicy(
        M7DeepConfig(
            size="custom", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
            max_lag=16, temp_window=8, obs_version="clean_v3", action_space="box_v2",
        )
    ).train()

    for label, pol_e in (("M6Policy", m6_e), ("M7DeepPolicy", m7_e)):
        torch._dynamo.reset()
        counters.clear()
        pol_c = copy.deepcopy(pol_e).compile_modules(seq=True, step=False, dynamic=False, backend="aot_eager").train()
        try:
            pol_e.zero_grad(set_to_none=True)
            pol_c.zero_grad(set_to_none=True)
            oe = pol_e.forward_seq(*inp, grad_ckpt=False, compact_ms=True)
            oc = pol_c.forward_seq(*inp, grad_ckpt=False, compact_ms=True)
            assert int(counters["frames"].get("total", 0)) > 0, f"{label} did not dispatch compiled hooks for B=1!"
            assert float((oe["a_can"] - oc["a_can"]).abs().max().item()) < 1e-5
            oe["a_can"].square().mean().backward()
            oc["a_can"].square().mean().backward()
            for (nk, pe), (_, pc) in zip(pol_e.named_parameters(), pol_c.named_parameters()):
                if pe.grad is not None:
                    assert pc.grad is not None, f"{label} missing grad on {nk}"
                    assert float((pe.grad - pc.grad).abs().max().item()) < 1e-4
        finally:
            pol_c.uncompile_modules()


def test_rloo_v2_grad_ckpt_cli_precedence_and_edge_threshold() -> None:
    """Verify dead `--grad-ckpt-min-nodes` bug is fixed with 100% legacy CLI compatibility."""
    ap = build_rloo_arg_parser()

    # 1. Default (no flags): 100% legacy parity (`grad_ckpt=True`)
    cfg_def = build_rloo_config_from_args(ap.parse_args([]))
    assert cfg_def.grad_ckpt is True
    assert cfg_def.grad_ckpt_min_nodes == 48
    assert cfg_def.grad_ckpt_max_edges is None
    assert _should_use_grad_ckpt(12, 5, cfg_def, compact_ms=True) is True

    # 2. Passing `--grad-ckpt-min-nodes 64` (without `--grad-ckpt`) now sets `grad_ckpt=None` and works!
    cfg_mn = build_rloo_config_from_args(ap.parse_args(["--grad-ckpt-min-nodes", "64"]))
    assert cfg_mn.grad_ckpt is None
    assert cfg_mn.grad_ckpt_min_nodes == 64
    assert _should_use_grad_ckpt(12, 5, cfg_mn, compact_ms=True) is False   # 12 + 5 = 17 < 64
    assert _should_use_grad_ckpt(24, 10, cfg_mn, compact_ms=False) is False  # 24 + 20 = 44 < 64
    assert _should_use_grad_ckpt(48, 20, cfg_mn, compact_ms=True) is True    # 48 + 20 = 68 >= 64

    # 3. `--grad-ckpt-max-edges 1000` enables edge-count gating cleanly
    cfg_me = build_rloo_config_from_args(ap.parse_args(["--grad-ckpt-max-edges", "1000"]))
    assert cfg_me.grad_ckpt is None
    assert cfg_me.grad_ckpt_max_edges == 1000
    assert _should_use_grad_ckpt(24, 10, cfg_me, compact_ms=False) is False  # 480 <= 1000
    assert _should_use_grad_ckpt(48, 20, cfg_me, compact_ms=True) is False   # 960 <= 1000
    assert _should_use_grad_ckpt(48, 20, cfg_me, compact_ms=False) is True   # 1920 > 1000

    # 4. Explicit `--no-grad-ckpt` / `--grad-ckpt` override thresholds; `--grad-ckpt-auto` + `--grad-ckpt` errors
    cfg_no = build_rloo_config_from_args(ap.parse_args(["--no-grad-ckpt", "--grad-ckpt-min-nodes", "1"]))
    assert cfg_no.grad_ckpt is False
    assert _should_use_grad_ckpt(48, 20, cfg_no, compact_ms=False) is False

    cfg_auto = build_rloo_config_from_args(ap.parse_args(["--grad-ckpt-auto"]))
    assert cfg_auto.grad_ckpt is None
    assert _should_use_grad_ckpt(12, 5, cfg_auto, compact_ms=True) is False  # 17 < 48
    assert _should_use_grad_ckpt(48, 20, cfg_auto, compact_ms=True) is True  # 68 >= 48

    with pytest.raises(ValueError, match="Cannot combine --grad-ckpt-auto"):
        build_rloo_config_from_args(ap.parse_args(["--grad-ckpt-auto", "--grad-ckpt"]))

    # 5. Microbatch power-of-2 snapping under bucketing prevents `mb=5 -> 8` pad explosion while keeping legacy `5`
    cfg_leg = RLOOV2TrainConfig(microbatch_units=2, group_size=8, shape_bucketing=False, compile_model=False)
    cfg_bkt = RLOOV2TrainConfig(microbatch_units=2, group_size=8, shape_bucketing=True, compile_model=False)
    assert _resolve_microbatch_size(48, 12, 5, compact_ms=False, cfg=cfg_leg, t_len=192, gpu_mem_gib=47.6) == 5
    assert _resolve_microbatch_size(48, 12, 5, compact_ms=False, cfg=cfg_bkt, t_len=192, gpu_mem_gib=47.6) == 4


def test_bf16_keep_gru_fp32_helper_and_inplace_weight_sync() -> None:
    """Verify BF16 conversion keeps `gru` FP32, preserves `data_ptr()` on sync, and matches FP32 on M6 & M7Deep."""
    torch.manual_seed(8255)
    inp = _make_seq_inputs(2, 5, 4, 3, MF_M6_V2, seed=55)
    for pol_fp32 in (
        M6Policy(
            M6Config(
                size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
                temp_window=8, use_temporal=True, selective_graph=True,
                obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
            )
        ).eval(),
        M7DeepPolicy(
            M7DeepConfig(
                size="custom", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
                max_lag=16, temp_window=8, obs_version="clean_v3", action_space="box_v2",
            )
        ).eval(),
    ):
        pol_bf16 = _convert_model_to_bf16_keep_gru_fp32(copy.deepcopy(pol_fp32).eval())
        assert pol_bf16.cv_proj.weight.dtype == torch.bfloat16
        assert all(p.dtype == torch.float32 for p in pol_bf16.gru.parameters())
        assert all(not p.requires_grad for p in pol_bf16.parameters())

        ptrs_before = tuple(p.data_ptr() for p in pol_bf16.parameters())
        with torch.no_grad():
            o_fp32 = pol_fp32.forward_seq(*inp, compact_ms=True)
            o_bf16 = pol_bf16.forward_seq(*_cast_seq_inputs_for_model(pol_bf16, inp), compact_ms=True)
        assert float((o_fp32["a_can"] - o_bf16["a_can"]).abs().max().item()) < 2e-2

        # In-place weight sync updates values cleanly while keeping every single data_ptr() intact
        with torch.no_grad():
            pol_fp32.cv_proj.weight.add_(0.25)
        _copy_policy_weights_inplace(pol_bf16, pol_fp32)
        assert tuple(p.data_ptr() for p in pol_bf16.parameters()) == ptrs_before
        assert float((pol_bf16.cv_proj.weight.float() - pol_fp32.cv_proj.weight.bfloat16().float()).abs().max().item()) == 0.0


def test_rloo_v2_ep0_cached_pol_st_deferred_syncs_and_stepper_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `ep=0` reuses rollout `pol_st_k0`, deferred anchor breakdown is bit-exact, and stepper max_cache_size==4."""
    torch.manual_seed(8256)
    m6_cfg = M6Config(
        size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
        temp_window=8, use_temporal=True, selective_graph=True,
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
    )
    base_pol = M6Policy(m6_cfg)

    # 1. Verify `compute_delta_box_anchor_loss_with_breakdown(..., return_tensors=True)` is bit-exact vs default
    yc = torch.randn(4, 6, 3, requires_grad=True)
    ya = torch.randn(4, 6, 3)
    mm = torch.ones(4, 6, 3, dtype=torch.bool)
    al = torch.ones(4, 6, dtype=torch.bool)
    qm = torch.tensor([[True] * 6, [True] * 6, [False] * 6, [False] * 6])
    l_f, bd_f = compute_delta_box_anchor_loss_with_breakdown(yc, ya, mm, al, anchor_space="y_tanh", unit_quiet_mask=qm)
    l_t, bd_t = compute_delta_box_anchor_loss_with_breakdown(
        yc, ya, mm, al, anchor_space="y_tanh", unit_quiet_mask=qm, return_tensors=True
    )
    assert torch.equal(l_f, l_t)
    assert abs(float(bd_t["quiet_sum_t"].item()) - bd_f["quiet_sum"]) < 1e-6
    assert abs(float(bd_t["quiet_count_t"].item()) - bd_f["quiet_count"]) < 1e-6
    assert abs(float(bd_t["active_sum_t"].item()) - bd_f["active_sum"]) < 1e-6
    assert abs(float(bd_t["active_count_t"].item()) - bd_f["active_count"]) < 1e-6

    # 2. Verify CUDAGraphM6Stepper max_cache_size == 4
    tr_cg = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "cg"), device="cpu", bf16=False, grad_ckpt=False,
            group_size=2, t_bptt=4, t_tail=0, cuda_graph_rollout=True, shape_bucketing=True,
        ),
        model=copy.deepcopy(base_pol),
    )
    assert tr_cg._rollout_stepper is not None
    assert tr_cg._rollout_stepper.cache.max_size == 4

    # 3. Verify `ep == 0` skips `_build_prefix_state(self.model, ...)` via cached `pol_st_k0` with exact numerical parity
    cfg_a = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "cached"), device="cpu", bf16=False, grad_ckpt=False,
        group_size=2, t_bptt=6, t_tail=2, ppo_epochs=2, target_kl=0.0, lr=1e-4,
        batch_units=2, microbatch_units=2, use_handover_curriculum=False,
    )
    tr_cached = RLOOV2Trainer(cfg_a, model=copy.deepcopy(base_pol))
    tr_recomp = RLOOV2Trainer(
        RLOOV2TrainConfig(**{**cfg_a.__dict__, "out_dir": str(tmp_path / "recomp")}),
        model=copy.deepcopy(base_pol),
    )
    batch, state, _ = build_hflash_linear_arena_batch(
        batch_units=2, dims=(4, 3, 0, 0), steps=20, seed=10_000_825, family="standard_v2", device=torch.device("cpu")
    )
    rollout, _ = tr_cached._rollout_crn_group(
        batch, state, step_idx=0, prehistory_steps=5, prehistory_mode="policy", prior_mode="full", quiet=False,
    )
    assert rollout["pol_st_k0"] is not None

    model_prefix_calls: list[int] = []
    orig_build = tr_cached._build_prefix_state

    def _spy_build(model: Any, *args: Any, **kwargs: Any) -> Any:
        if model is tr_cached.model:
            model_prefix_calls.append(1)
        return orig_build(model, *args, **kwargs)

    monkeypatch.setattr(tr_cached, "_build_prefix_state", _spy_build)
    u_cached = tr_cached.step_update(rollout)
    # Only ep==1 calls `_build_prefix_state(self.model, ...)`; ep==0 reused `pol_st_k0`!
    assert len(model_prefix_calls) == 1

    # Compare against rollout without cached `pol_st_k0` (recomputed prefix on both epochs)
    rollout_nocache = dict(rollout)
    rollout_nocache["pol_st_k0"] = None
    u_recomp = tr_recomp.step_update(rollout_nocache)
    assert abs(u_cached["ppo_loss"] - u_recomp["ppo_loss"]) < 1e-5
    assert abs(u_cached["anchor_loss"] - u_recomp["anchor_loss"]) < 1e-5
    for (n1, p1), (_, p2) in zip(tr_cached.model.named_parameters(), tr_recomp.model.named_parameters()):
        assert float((p1 - p2).abs().max().item()) < 1e-5, f"Weight drift on {n1} from pol_st_k0 cache"


# ==============================================================================
# 3. Opt-In Moving-EMA Active Anchor (`--anchor-active-mode {frozen,ema}`)
# ==============================================================================
def test_moving_ema_active_anchor_parity_and_quiet_pinning(tmp_path: Path) -> None:
    """Verify `"frozen"` default parity and `"ema"` pinning quiet units to Step-0 while active units track moving EMA."""
    ap = build_rloo_arg_parser()
    cfg_cli_def = build_rloo_config_from_args(ap.parse_args([]))
    assert cfg_cli_def.anchor_active_mode == "frozen"
    assert cfg_cli_def.anchor_ema_refresh_steps == 10

    cfg_cli_ema = build_rloo_config_from_args(
        ap.parse_args(["--anchor-active-mode", "ema", "--anchor-ema-refresh-steps", "4"])
    )
    assert cfg_cli_ema.anchor_active_mode == "ema"
    assert cfg_cli_ema.anchor_ema_refresh_steps == 4

    with pytest.raises(ValueError, match="anchor_active_mode"):
        RLOOV2TrainConfig(anchor_active_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="anchor_ema_refresh_steps"):
        RLOOV2TrainConfig(anchor_ema_refresh_steps=0)

    torch.manual_seed(8257)
    m6_cfg = M6Config(
        size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
        temp_window=8, use_temporal=True, selective_graph=True,
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
    )
    base_pol = M6Policy(m6_cfg)
    step0_sd = {k: v.detach().clone() for k, v in base_pol.state_dict().items()}

    # Build a mixed quiet + active rollout (Unit 0 quiet=True, Unit 1 quiet=False)
    batch, state, _ = build_hflash_linear_arena_batch(
        batch_units=2, dims=(4, 3, 0, 0), steps=20, seed=10_000_826, family="standard_v2", device=torch.device("cpu")
    )
    unit_quiet = torch.tensor([True, False], dtype=torch.bool)

    tr_frozen = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "frozen"), device="cpu", bf16=False, grad_ckpt=False,
            group_size=2, t_bptt=6, t_tail=0, ppo_epochs=1, target_kl=0.0, lr=5e-3,
            ema_tau=0.5, anchor_weight=0.5, anchor_space="y_tanh",
            anchor_active_mode="frozen", use_handover_curriculum=False,
        ),
        model=copy.deepcopy(base_pol),
    )
    tr_ema = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "ema"), device="cpu", bf16=False, grad_ckpt=False,
            group_size=2, t_bptt=6, t_tail=0, ppo_epochs=1, target_kl=0.0, lr=5e-3,
            ema_tau=0.5, anchor_weight=0.5, anchor_space="y_tanh",
            anchor_active_mode="ema", anchor_ema_refresh_steps=2, use_handover_curriculum=False,
        ),
        model=copy.deepcopy(base_pol),
    )
    assert tr_frozen.active_anchor_model is None
    assert tr_ema.active_anchor_model is not None

    rollout, _ = tr_ema._rollout_crn_group(
        batch, state, step_idx=0, prehistory_steps=2, prehistory_mode="policy",
        prior_mode="full", quiet=False, unit_quiet_mask=unit_quiet,
    )
    # Force strong non-zero advantage so weights actually move meaningfully on Step 1 & Step 2
    rollout["adv"] = torch.tensor([1.0, -1.0, 1.0, -1.0]).unsqueeze(-1).expand_as(rollout["adv"]).clone()

    # Step 1: before refresh (`anchor_ema_refresh_steps=2`), `"ema"` matches `"frozen"` bit-identically!
    u_frz_1 = tr_frozen.step_update(rollout)
    u_ema_1 = tr_ema.step_update(rollout)
    assert u_ema_1["anchor_ema_refreshes"] == 0
    assert abs(u_ema_1["anchor_loss"] - u_frz_1["anchor_loss"]) < 1e-6
    for (k, p_frz), (_, p_ema) in zip(tr_frozen.model.named_parameters(), tr_ema.model.named_parameters()):
        assert float((p_frz - p_ema).abs().max().item()) < 1e-6, f"Step 1 mismatch on {k}"

    # Step 2: triggers first refresh of `active_anchor_model` from `ema_policy`!
    act_ptrs_before = tuple(p.data_ptr() for p in tr_ema.active_anchor_model.parameters())
    u_ema_2 = tr_ema.step_update(rollout)
    assert u_ema_2["anchor_ema_refreshes"] == 1
    assert tuple(p.data_ptr() for p in tr_ema.active_anchor_model.parameters()) == act_ptrs_before

    # Permanent Step-0 frozen `anchor_model` MUST be 100% unchanged!
    for k, v0 in step0_sd.items():
        assert torch.equal(tr_ema.anchor_model.state_dict()[k], v0)
    # `active_anchor_model` MUST now equal `ema_policy` and strictly differ from Step-0 frozen `anchor_model`!
    max_diff_ema = max(
        float((p_a - p_e).abs().max().item())
        for p_a, p_e in zip(tr_ema.active_anchor_model.parameters(), tr_ema.ema_policy.parameters())
    )
    max_diff_step0 = max(
        float((p_a - p_0).abs().max().item())
        for p_a, p_0 in zip(tr_ema.active_anchor_model.parameters(), tr_ema.anchor_model.parameters())
    )
    assert max_diff_ema == 0.0
    assert max_diff_step0 > 1e-4

    # Directly verify mixed quiet/active target routing on Step 3:
    # Quiet rows [0, 1] MUST match permanent Step-0 `anchor_model`; Active rows [2, 3] MUST match `active_anchor_model`!
    y_mixed, _ = tr_ema._compute_anchor_targets_for_rollout(
        prefix=rollout["prefix"],
        obs_feats=rollout["obs_features"],
        quiet_mask_all=rollout["quiet_mask"],
        u_base=2, G=2, k0=2, T=6, bg=4, mb=4,
        use_compact=True, use_b_buck=False, need_sig_anc=False,
    )
    y_all_frz, _ = tr_ema._compute_anchor_targets_for_rollout(
        prefix=rollout["prefix"],
        obs_feats=rollout["obs_features"],
        quiet_mask_all=torch.ones_like(rollout["quiet_mask"]),
        u_base=2, G=2, k0=2, T=6, bg=4, mb=4,
        use_compact=True, use_b_buck=False, need_sig_anc=False,
    )
    y_all_act, _ = tr_ema._compute_anchor_targets_for_rollout(
        prefix=rollout["prefix"],
        obs_feats=rollout["obs_features"],
        quiet_mask_all=torch.zeros_like(rollout["quiet_mask"]),
        u_base=2, G=2, k0=2, T=6, bg=4, mb=4,
        use_compact=True, use_b_buck=False, need_sig_anc=False,
    )
    assert torch.equal(y_mixed[:2], y_all_frz[:2]), "Quiet units MUST use permanent Step-0 frozen anchor!"
    assert torch.equal(y_mixed[2:], y_all_act[2:]), "Active units MUST use moving EMA active anchor!"
    assert float((y_all_act[2:] - y_all_frz[2:]).abs().max().item()) > 1e-5

    # Verify save_checkpoint / load_checkpoint round-trip preserves active_anchor_model & refresh counters
    tr_ema.save_checkpoint(completed_step=2)
    tr_resumed = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "ema"), device="cpu", bf16=False, grad_ckpt=False,
            group_size=2, t_bptt=6, t_tail=0, ppo_epochs=1, target_kl=0.0, lr=5e-3,
            ema_tau=0.5, anchor_weight=0.5, anchor_space="y_tanh",
            anchor_active_mode="ema", anchor_ema_refresh_steps=2, use_handover_curriculum=False,
        ),
        model=copy.deepcopy(base_pol),
    )
    tr_resumed.load_checkpoint(tr_ema.last_ckpt_path)
    assert tr_resumed._anchor_ema_refresh_count == 1
    assert tr_resumed._anchor_ema_steps_since_refresh == 0
    assert tr_resumed.active_anchor_model is not None
    for k, v in tr_ema.active_anchor_model.state_dict().items():
        assert torch.equal(tr_resumed.active_anchor_model.state_dict()[k], v)


# ==============================================================================
# 4. Opt-In Phase-1 Non-Quiet Cold-Start `dual_mv` Supervision (`--b3-allow-cold-dual-oracle`)
# ==============================================================================
def test_b3_cold_dual_oracle_cli_eligibility_and_zero_leakage() -> None:
    """Verify `--b3-allow-cold-dual-oracle` legacy parity, quiet block, and strict Art. 3 zero-leakage gating."""
    # 1. CLI default False (100% legacy parity) & opt-in True
    ap = build_m6_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.b3_allow_cold_dual_oracle is False
    cfg_on = build_m6_train_config_from_args(ap.parse_args(["--b3-allow-cold-dual-oracle"]))
    assert cfg_on.b3_allow_cold_dual_oracle is True

    # 2. Eligibility gate: Unit 0 = quiet cold dual_mv; Unit 1 = non-quiet cold dual_mv; Unit 2 = non-quiet known sign
    mm = torch.ones((3, 2), dtype=torch.bool)
    sk = torch.tensor([[False, False], [False, False], [True, True]], dtype=torch.bool)
    cum_du = torch.zeros((3, 2), dtype=torch.float32)
    quiet_u = torch.tensor([True, False, False], dtype=torch.bool)

    elig_leg, q_leg, blind_leg = compute_b3_handoff_eligibility(
        mm_orig=mm, mv_sign_known_0=sk, cum_du_bm=cum_du, pre_steps=0, quiet=quiet_u, ncv=3,
        allow_cold_dual_oracle=False,
    )
    assert elig_leg.tolist() == [False, False, True]
    assert q_leg.tolist() == [True, False, False]
    assert blind_leg.tolist() == [True, True, False]

    elig_opt, q_opt, blind_opt = compute_b3_handoff_eligibility(
        mm_orig=mm, mv_sign_known_0=sk, cum_du_bm=cum_du, pre_steps=0, quiet=quiet_u, ncv=3,
        allow_cold_dual_oracle=True,
    )
    # Quiet unit 0 STILL strictly blocked; non-quiet cold dual unit 1 admitted behind ColdDualCausalProbeGate!
    assert elig_opt.tolist() == [False, True, True]
    assert torch.equal(q_opt, q_leg)
    assert torch.equal(blind_opt, blind_leg)

    # 3. Direct zero-leakage & write-lock verification on ColdDualCausalProbeGate
    batch, state, _ = build_hflash_linear_arena_batch(
        batch_units=2, dims=(4, 2, 0, 0), steps=24, seed=10_000_827, family="standard_v2", device=torch.device("cpu")
    )
    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=True)
    # Force active tracking error above deadband on Unit 0, and write-lock Unit 1 (`mv_write_auth = 0`)
    obs_test = dict(obs0)
    obs_test["cv_value"] = obs0["cv_target"] + 2.0 * obs0["cv_tol"]
    obs_test["mv_write_auth"] = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float32)

    gate = ColdDualCausalProbeGate(
        need_id_km=torch.ones((2, 2), dtype=torch.bool),
        cum_du_km=torch.zeros((2, 2), dtype=torch.float32),
        pre_steps=0,
        blind_start=6,
        probe_steps=4,
        probe_amp=0.15,
    )
    mm_t = torch.ones((2, 2), dtype=torch.float32)
    al_t = torch.ones((2,), dtype=torch.bool)
    fake_ora_a = torch.full((2, 2), 0.77)
    fake_ora_can = torch.full((2, 2), 0.77)
    fake_ora_plan = torch.full((2, 2, 5), 0.77)
    fake_auth = torch.ones((2, 2), dtype=torch.bool)

    u0_probe_hist: list[torch.Tensor] = []
    for k in range(8):
        mv_ready, ora_alive = gate.pre_oracle_masks(k_sim=k, mm_ora=mm_t, alive_ora=al_t)
        if k < 6:
            # STRICT Art. 3: BEFORE `blind_start=6`, ZERO Oracle ready, ZERO Oracle query alive!
            assert not bool(mv_ready.any().item())
            assert not bool(ora_alive.any().item())
        else:
            # Unit 0 excited on ticks 0..3 -> ready at k=6; Unit 1 write-locked (`cum_du==0`) -> NEVER ready!
            assert mv_ready[0].all().item() is True
            assert mv_ready[1].any().item() is False
            assert ora_alive.tolist() == [True, False]

        a_out, ac_out, ap_out, auth_out = gate.apply_gate_and_step(
            obs_ora=obs_test, mm_ora=mm_t, alive_ora=al_t, k_sim=k, mv_causal_ready=mv_ready,
            a_ora=fake_ora_a, a_ora_can=fake_ora_can, a_ora_plan=fake_ora_plan, auth_ora=fake_auth, fp64=True,
        )
        if k < 4:
            u0_probe_hist.append(a_out[0].clone())
        if k < 6:
            # ZERO Oracle labels or privileged Oracle actions before causal identification!
            assert not bool(auth_out.any().item())
            assert float(ac_out.abs().max().item()) == 0.0
            assert float(ap_out.abs().max().item()) == 0.0
            assert float((a_out - 0.77).abs().min().item()) > 0.5
        else:
            # Unit 0 unlocks post-excitation; write-locked Unit 1 stays strictly blocked!
            assert auth_out[0].all().item() is True
            assert auth_out[1].any().item() is False
            assert float(a_out[1].abs().max().item()) == 0.0

    # Commissioning probe on Unit 0 is strictly zero-mean reversible across its 4 ticks!
    probe_sum = torch.stack(u0_probe_hist, dim=0).sum(dim=0)
    assert float(probe_sum.abs().max().item()) < 1e-6
    eff_blind = gate.effective_blind_mask(torch.tensor([True, True], dtype=torch.bool))
    assert eff_blind.tolist() == [False, True]

    # 4. End-to-end `run_fast_best_of_3_rollout` on cold-start blind (`prior_mode="none"`, `pre_steps=0`)
    torch.manual_seed(8258)
    m6_cfg = M6Config(
        size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64,
        temp_window=8, use_temporal=True, selective_graph=True,
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
    )
    pol = M6Policy(m6_cfg).eval()
    ema_pol = copy.deepcopy(pol).eval()
    prior_b = torch.zeros((2, 4, 2, 3), dtype=torch.float32)

    # 4a. Legacy default (`allow_cold_dual_oracle=False`): Oracle completely skipped (`b3_k_ora == 0`)
    _, tel_off, _ = run_fast_best_of_3_rollout(
        batch=batch, state=hflash_reset(batch), pre_steps=0, t_ctrl=14,
        prior_b=prior_b, prior_mode="none", prehistory_mode="none", quiet=False,
        policy=pol, m6_cfg=m6_cfg, device=torch.device("cpu"),
        use_omni=False, ema_policy=ema_pol, compact_ms=False,
        allow_cold_dual_oracle=False, blind_start=8, cold_probe_steps=4,
    )
    assert tel_off["b3_k_ora"] == 0
    assert tel_off["b3_ora_eligible_frac"] == 0.0

    # 4b. Quiet batch with `allow_cold_dual_oracle=True`: STILL strictly blocked (`b3_k_ora == 0`)!
    _, tel_q, _ = run_fast_best_of_3_rollout(
        batch=batch, state=hflash_reset(batch), pre_steps=0, t_ctrl=14,
        prior_b=prior_b, prior_mode="none", prehistory_mode="none", quiet=True,
        policy=pol, m6_cfg=m6_cfg, device=torch.device("cpu"),
        use_omni=False, ema_policy=ema_pol, compact_ms=False,
        allow_cold_dual_oracle=True, blind_start=8, cold_probe_steps=4,
    )
    assert tel_q["b3_k_ora"] == 0
    assert tel_q["b3_ora_eligible_frac"] == 0.0

    # 4c. Non-quiet cold-start blind with `allow_cold_dual_oracle=True`: admits K=2 behind ColdDualCausalProbeGate!
    traj_on, tel_on, _ = run_fast_best_of_3_rollout(
        batch=batch, state=hflash_reset(batch), pre_steps=0, t_ctrl=14,
        prior_b=prior_b, prior_mode="none", prehistory_mode="none", quiet=False,
        policy=pol, m6_cfg=m6_cfg, device=torch.device("cpu"),
        use_omni=False, ema_policy=ema_pol, compact_ms=False,
        allow_cold_dual_oracle=True, blind_start=8, cold_probe_steps=4,
    )
    assert tel_on["b3_k_ora"] == 2
    assert traj_on["action_mask"].shape[1] == 14
