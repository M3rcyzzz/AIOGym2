"""Comprehensive tests for #584 Pillar 2: Analytic Scale Profile, Cache/Edge-Tiling Optimizations & Anti-Sparsity Counterexamples.

Verifies:
  1. Exact analytic operator FLOPs/MACs and cache-VRAM reproduction of #584 reference figures
     (`large` `200x80`: AxialPairMix edge MLPs = 85.67%, Gram contraction = 1.34%; FP32 `ref_pair_stats`
     for `B=4, T=1024, refresh=8` = 253.12 MiB at `48x20` and 4.12 GiB at `200x80`).
  2. Zero-bloat `RefreshStatsCache` (`fp32` | `bf16` | `recompute`):
     - `bf16` exact 2x memory reduction with `< 5e-3` max stat rounding & zero recompute
     - `recompute` >= 16x memory reduction on `T=1024` with bit-exact `0.0` FP32 numerical parity!
  3. Edge-chunked / tiled `AxialPairMix`, `edge_mlp`, `edge_encoder`, and `tiled_policy_context`:
     - `< 1e-6` forward AND backward parameter/input gradient parity vs unchunked dense execution
     - Deterministic `saved_tensors_hooks` proof of `>= 3x` saved activation memory reduction on `C=200`.
  4. Deduplicated sibling prehistory (`G=4`) & quiet-segment refresh-edge projections:
     - `4x` prehistory encoding reduction with `< 1e-6` state parity & `< 1e-5` gradient parity
     - Safe fallback when siblings differ; quiet-segment `_precompute_edge_cache` reuse parity.
  5. All 3 mandatory #584 anti-sparsity-shortcut counterexamples (gate + actual `M5Policy` / `AxialPairMix` audits):
     - `unknown_strong_edge` (`|K|=2.5` prior-unknown vs `0.1` prior diagonal)
     - `weak_coupling_accumulation` (`16 x 0.08 = 1.28 > 1.0` on shared CV in `48x20`)
     - `shared_resource_bottleneck` (two locally decoupled areas coupled via `sum(u) <= U_max`).
  6. Zero-update profiler contract (`scripts/profile_584_scale_g4.py`):
     - All 7 measurements reported, `optimizer_steps == 0`, weights unchanged, and explicit
       `"validation_scope": "hardware_stress_only_not_control_validation"` tagging on non-Hflash shapes.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

from aio.m4.core_v5 import AxialPairMix, M5Config, M5Policy, _PAIR_STAT_DIM
from aio.m4.obs_v2 import ObsV2Step
from aio.m4.scale_opt_v5 import (
    RefreshStatsCache,
    build_all_anti_sparsity_counterexamples,
    build_counterexample_shared_resource_bottleneck,
    build_counterexample_unknown_strong_edge,
    build_counterexample_weak_coupling_accumulation,
    chunked_axial_pair_mix,
    chunked_edge_encoder,
    chunked_edge_mlp,
    deduplicate_refresh_edge_projections,
    deduplicate_sibling_prehistory_cache,
    estimate_axial_pair_mix_macs,
    estimate_m5_scale_profile,
    estimate_ref_cache_bytes,
    evaluate_sparsity_proposal,
    history_aware_edge_mask,
    score_mask_on_counterexample,
    tiled_policy_context,
)
from tests.test_m5_arch_and_obs import _make_random_obs_v2_seq


# ==============================================================================
# 1. Exact Analytic Operator FLOPs / Cache-VRAM Model (#584 Reference Numbers)
# ==============================================================================
def test_analytic_scale_profile_reproduces_584_reference_figures() -> None:
    cfg_large = M5Config(size="large", refresh=8)
    prof_200 = estimate_m5_scale_profile(cfg_large, C=200, M=80, B=4, T=1024, refresh=8, time_chunk=128, c_tile=32)
    ax = prof_200["axial_pair_mix_per_block"]

    # Exact formula check: CM*(23*d^2 + 2*d*h) + M^2*g*h + C*M^2*d
    c, m, d, g, h = 200, 80, cfg_large.d_edge, cfg_large.d_gram, 4
    assert ax["edge_mlp_macs"] == c * m * 20 * d * d
    assert ax["edge_total_macs"] == c * m * (23 * d * d + 2 * d * h)
    assert ax["gram_att_macs"] == m * m * g * h
    assert ax["gram_contraction_macs"] == c * m * m * d
    assert ax["total_macs"] == ax["edge_total_macs"] + ax["gram_att_macs"] + ax["gram_contraction_macs"]

    # Exact #584 reference percentages on large 200x80: edge MLPs = 85.67%, Gram contraction = 1.34%
    assert abs(ax["edge_mlp_frac"] - 0.8567) < 5e-4, f"Expected 85.67%, got {100 * ax['edge_mlp_frac']:.4f}%"
    assert abs(ax["gram_contraction_frac"] - 0.0134) < 5e-4, f"Expected 1.34%, got {100 * ax['gram_contraction_frac']:.4f}%"

    # Exact #584 reference FP32 ref_pair_stats cache sizes for B=4, T=1024, refresh=8
    prof_48 = estimate_m5_scale_profile(cfg_large, C=48, M=20, B=4, T=1024, refresh=8, time_chunk=128, c_tile=16)
    fp32_48 = prof_48["ref_cache"]["fp32"]
    fp32_200 = prof_200["ref_cache"]["fp32"]
    bf16_200 = prof_200["ref_cache"]["bf16"]
    recomp_200 = prof_200["ref_cache"]["recompute"]

    assert abs(fp32_48["pair_mib"] - 253.125) < 1e-6, f"Expected 253.125 MiB, got {fp32_48['pair_mib']}"
    assert abs(fp32_200["pair_gib"] - 4.119873) < 1e-3, f"Expected ~4.12 GiB, got {fp32_200['pair_gib']}"
    assert abs(bf16_200["pair_gib"] - 2.059937) < 1e-3
    assert abs(bf16_200["compression_ratio_vs_fp32"] - 2.0) < 1e-9

    # Boundary-only recompute on T=1024, time_chunk=128: >16x smaller (~23.7x, ~0.174 GiB < 0.25 GiB!)
    assert recomp_200["total_gib"] < 0.25, f"Expected < 0.25 GiB, got {recomp_200['total_gib']:.4f} GiB"
    assert recomp_200["compression_ratio_vs_fp32"] >= 16.0
    # Transient active-chunk footprint at time_chunk=64 is exactly 1/16 of 4.12 GiB (~0.257 GiB)
    recomp_tc64 = estimate_ref_cache_bytes(b=4, t=1024, c=200, m=80, refresh=8, policy="recompute", time_chunk=64)
    assert abs((recomp_tc64["transient_chunk_bytes"] / (1024.0 ** 3)) - 0.258) < 0.01

    # Analytic edge activation tiling savings on 200x80 with c_tile=32 should be in 3x-6x range
    act_est = prof_200["edge_activation_vram_estimate"]
    assert 3.0 <= act_est["axial_reduction_x"] <= 6.5
    assert act_est["lag_pool_reduction_x"] >= 4.0

    # Verify helper also works for custom d_edge & string size shortcut
    ax_custom = estimate_axial_pair_mix_macs(200, 80, d_edge=96, d_gram=32)
    assert ax_custom.edge_mlp_frac > 0.80
    prof_small = estimate_m5_scale_profile("small", C=12, M=5, B=4, T=256)
    assert prof_small["sequence_macs"]["total_flops"] == 2 * prof_small["sequence_macs"]["total_macs"]


# ==============================================================================
# 2A. Zero-Bloat Refresh Cache Policies (`fp32` | `bf16` | `recompute`)
# ==============================================================================
def test_refresh_stats_cache_fp32_bf16_and_bit_exact_recompute() -> None:
    torch.manual_seed(58410)
    cfg = M5Config(size="tiny", window=16, patch=4, refresh=4, use_temporal_transformer=True)
    policy = M5Policy(cfg).eval()

    b, t_len, c, m = 2, 40, 12, 5
    # Warm up 3 ticks so init_state has mid-refresh offset (tick=3, has_ctx=True)
    warm_obs, prior, dt = _make_random_obs_v2_seq(b, 3, c, m, seed=11, with_dv=True, with_zone=True)
    obs_seq, _, _ = _make_random_obs_v2_seq(b, t_len, c, m, seed=22, with_dv=True, with_zone=True)
    obs_seq.cv_mask[1, :, -2:] = 0.0
    obs_seq.mv_mask[1, :, -1:] = 0.0
    with torch.no_grad():
        _, _, init_st = policy.forward_sequence(warm_obs, prior, dt)

    cache_fp32 = RefreshStatsCache.build_from_sequence(policy, obs_seq, init_st, policy_mode="fp32", time_chunk=16)
    cache_bf16 = RefreshStatsCache.build_from_sequence(policy, obs_seq, init_st, policy_mode="bf16", time_chunk=16)
    cache_rec = RefreshStatsCache.build_from_sequence(policy, obs_seq, init_st, policy_mode="recompute", time_chunk=16)

    # Exact 2.0x memory reduction for bf16 vs fp32
    assert cache_fp32.memory_bytes() == 2 * cache_bf16.memory_bytes()
    assert cache_bf16.ref_pair_stats is not None and cache_bf16.ref_pair_stats.dtype == torch.bfloat16
    assert cache_rec.ref_pair_stats is None and cache_rec.ref_gram_raw is None
    assert cache_rec.memory_bytes() < cache_fp32.memory_bytes()

    # Check chunk retrieval across both aligned (0..16, 16..32, 32..40) AND unaligned sub-chunks (8..24)
    max_bf16_stat_err = 0.0
    for b_sl in (slice(0, 2), slice(1, 2)):
        for t0, t1 in ((0, 16), (16, 32), (32, 40), (8, 24)):
            ps_f, gr_f = cache_fp32.get_chunk(policy=policy, obs_seq=obs_seq, b_sl=b_sl, t0=t0, t1=t1)
            ps_b, gr_b = cache_bf16.get_chunk(policy=policy, obs_seq=obs_seq, b_sl=b_sl, t0=t0, t1=t1)
            ps_r, gr_r = cache_rec.get_chunk(policy=policy, obs_seq=obs_seq, b_sl=b_sl, t0=t0, t1=t1)

            # Bit-exact 0.0 FP32 equality for recompute vs fp32!
            assert torch.equal(ps_r, ps_f), f"recompute pair_stats not bit-exact on [{t0}:{t1}]"
            assert torch.equal(gr_r, gr_f), f"recompute gram_raw not bit-exact on [{t0}:{t1}]"

            # Tight BF16 rounding bound (< 5e-3 for normalized stats in [-1, 1] / symlog)
            stat_err = max(float((ps_b - ps_f).abs().max()), float((gr_b - gr_f).abs().max()))
            max_bf16_stat_err = max(max_bf16_stat_err, stat_err)
    assert max_bf16_stat_err < 5e-3, f"BF16 stat error too high: {max_bf16_stat_err:.4e}"

    # Verify full forward_sequence + backward parity across all 3 cache policies vs uncached reference!
    def _run_chunked_grad(cache_obj: RefreshStatsCache | None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        net = copy.deepcopy(policy).train()
        st = init_st.clone()
        mus = []
        loss_tot = torch.tensor(0.0)
        for t0, t1 in ((0, 16), (16, 32), (32, 40)):
            obs_c = ObsV2Step(**{k: getattr(obs_seq, k)[:, t0:t1] for k in obs_seq.__dataclass_fields__})
            pg = (
                None
                if cache_obj is None
                else cache_obj.get_chunk(
                    policy=net, obs_seq=obs_seq, b_sl=slice(0, b), t0=t0, t1=t1, as_fp32=False
                )
            )
            mu_c, ls_c, st = net.forward_sequence(obs_c, prior, dt, init_state=st, precomputed_pair_gram=pg)
            mus.append(mu_c)
            loss_tot = loss_tot + mu_c.pow(2).mean() + ls_c.pow(2).mean()
        loss_tot.backward()
        grads = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}
        return torch.cat(mus, dim=1).detach(), grads

    mu_ref, grads_ref = _run_chunked_grad(None)
    mu_fp32, grads_fp32 = _run_chunked_grad(cache_fp32)
    mu_rec, grads_rec = _run_chunked_grad(cache_rec)
    mu_bf16, _ = _run_chunked_grad(cache_bf16)

    assert torch.equal(mu_fp32, mu_ref), "fp32 cache diverged from uncached forward_sequence"
    assert torch.equal(mu_rec, mu_fp32), "recompute cache diverged from fp32 cache!"
    for k, g_ref in grads_ref.items():
        assert torch.equal(grads_rec[k], grads_fp32[k]), f"recompute grad not bit-exact on {k}"
        assert torch.allclose(grads_rec[k], g_ref, atol=1e-6), f"recompute grad diff on {k}"
    assert float((mu_bf16 - mu_fp32).abs().max()) < 5e-3

    # Verify >16x actual byte savings on T=1024, refresh=8, time_chunk=128
    cfg_r8 = M5Config(size="tiny", window=16, patch=4, refresh=8, use_temporal_transformer=False)
    pol_r8 = M5Policy(cfg_r8).eval()
    obs_1024, _, _ = _make_random_obs_v2_seq(1, 1024, 24, 10, seed=584, with_dv=False, with_zone=False)
    c_f32_1k = RefreshStatsCache.build_from_sequence(pol_r8, obs_1024, None, policy_mode="fp32", time_chunk=128)
    c_rec_1k = RefreshStatsCache.build_from_sequence(pol_r8, obs_1024, None, policy_mode="recompute", time_chunk=128)
    ratio_1k = c_f32_1k.memory_bytes() / c_rec_1k.memory_bytes()
    assert ratio_1k >= 16.0, f"Expected >=16x cache reduction on T=1024, got {ratio_1k:.2f}x"


# ==============================================================================
# 2B. Edge-Chunked / Tiled `AxialPairMix`, `edge_mlp`, `edge_encoder` & Memory Savings
# ==============================================================================
@pytest.mark.parametrize("c_tile", [7, 16, 32])
@pytest.mark.parametrize("checkpoint_tiles", [False, True])
def test_chunked_axial_pair_mix_exact_fwd_and_grad_parity(c_tile: int, checkpoint_tiles: bool) -> None:
    torch.manual_seed(58420 + c_tile)
    b, c, m, d_edge, d_gram = 2, 25, 10, 48, 16  # non-divisible C=25 tests ragged last tile!
    blk_ref = AxialPairMix(d_edge, d_gram).train()
    blk_tiled = copy.deepcopy(blk_ref).train()

    e_raw = torch.randn(b, c, m, d_edge)
    zg_raw = torch.randn(b, m, m, d_gram)
    cm = torch.ones(b, c)
    mm = torch.ones(b, m)
    cm[1, -3:] = 0.0
    mm[1, -2:] = 0.0

    e1 = e_raw.clone().requires_grad_(True)
    zg1 = zg_raw.clone().requires_grad_(True)
    y1 = blk_ref(e1, zg1, cm, mm)
    (y1.pow(2).mean() + 0.1 * y1.mean()).backward()

    e2 = e_raw.clone().requires_grad_(True)
    zg2 = zg_raw.clone().requires_grad_(True)
    y2 = chunked_axial_pair_mix(blk_tiled, e2, zg2, cm, mm, c_tile=c_tile, checkpoint_tiles=checkpoint_tiles)
    (y2.pow(2).mean() + 0.1 * y2.mean()).backward()

    fwd_diff = float((y1 - y2).detach().abs().max())
    assert fwd_diff < 1e-6, f"AxialPairMix fwd diff={fwd_diff:.2e} (c_tile={c_tile}, ckpt={checkpoint_tiles})"
    assert float((e1.grad - e2.grad).abs().max()) < 1e-6
    assert float((zg1.grad - zg2.grad).abs().max()) < 1e-6
    for (nm, p1), (_, p2) in zip(blk_ref.named_parameters(), blk_tiled.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        gdiff = float((p1.grad - p2.grad).abs().max())
        assert gdiff < 1e-6, f"AxialPairMix grad diff on {nm}: {gdiff:.2e}"


@pytest.mark.parametrize("checkpoint_tiles", [False, True])
def test_chunked_edge_mlp_and_full_tiled_policy_exact_parity(checkpoint_tiles: bool) -> None:
    torch.manual_seed(58430)
    cfg = M5Config(size="tiny", window=16, patch=4, refresh=4, use_temporal_transformer=True)
    pol_ref = M5Policy(cfg).train()
    pol_tiled = copy.deepcopy(pol_ref).train()

    # 1. Direct chunked_edge_mlp parity (both single tensor and broadcastable parts tuple)
    b, c, m, de = 2, 19, 7, cfg.d_edge
    ec_p = torch.randn(b, c, m, de)
    em_p = torch.randn(b, 1, m, de)
    el_p = torch.randn(b, c, m, de)
    ep_p = torch.randn(b, c, m, de)
    eg_p = torch.randn(b, 1, m, de)
    pr_p = torch.randn(b, c, m, 3)

    x_full = torch.cat((ec_p, em_p.expand(b, c, m, de), el_p, ep_p, eg_p.expand(b, c, m, de), pr_p), dim=-1)
    x1 = x_full.clone().requires_grad_(True)
    y_ref = pol_ref.edge_mlp(x1).float()
    y_ref.pow(2).mean().backward()

    x2 = x_full.clone().requires_grad_(True)
    y_t1 = chunked_edge_mlp(pol_tiled.edge_mlp, x2, c_tile=6, checkpoint_tiles=checkpoint_tiles)
    y_t1.pow(2).mean().backward()
    assert float((y_ref - y_t1).detach().abs().max()) < 1e-6
    assert float((x1.grad - x2.grad).abs().max()) < 1e-6

    with torch.no_grad():
        y_parts = chunked_edge_mlp(
            pol_ref.edge_mlp, (ec_p, em_p, el_p, ep_p, eg_p, pr_p), c_tile=6, checkpoint_tiles=False
        )
        assert float((y_ref.detach() - y_parts).abs().max()) < 1e-6

    # 2. Direct chunked_edge_encoder parity
    pol_ref.zero_grad(set_to_none=True)
    pol_tiled.zero_grad(set_to_none=True)
    hc_r = torch.randn(b, c, cfg.d_ch)
    hm_r = torch.randn(b, m, cfg.d_ch)
    ps_r = torch.randn(b, c, m, _PAIR_STAT_DIM)
    zg_r = torch.randn(b, m, m, cfg.d_gram)
    pr_r = torch.zeros(b, c, m, 3)
    pr_r[..., 0] = 1.0
    cm_r = torch.ones(b, c)
    mm_r = torch.ones(b, m)
    cm_r[1, -2:] = 0.0

    e_enc_full = chunked_edge_encoder(pol_ref, hc_r, hm_r, ps_r, zg_r, pr_r, cm_r, mm_r, c_tile=c, checkpoint_tiles=False)
    e_enc_tiled = chunked_edge_encoder(
        pol_tiled, hc_r, hm_r, ps_r, zg_r, pr_r, cm_r, mm_r, c_tile=6, checkpoint_tiles=checkpoint_tiles
    )
    assert float((e_enc_full - e_enc_tiled).detach().abs().max()) < 1e-6

    # 3. Full M5Policy.forward_sequence parity inside tiled_policy_context!
    pol_ref.zero_grad(set_to_none=True)
    pol_tiled.zero_grad(set_to_none=True)
    obs_seq, prior, dt = _make_random_obs_v2_seq(2, 12, 17, 6, seed=99, with_dv=True, with_zone=True)
    obs_seq.cv_mask[1, :, -2:] = 0.0
    obs_seq.mv_mask[1, :, -1:] = 0.0

    mu1, ls1, st1 = pol_ref.forward_sequence(obs_seq, prior, dt)
    (mu1.pow(2).mean() + ls1.pow(2).mean()).backward()

    sd_keys_before = set(pol_tiled.state_dict().keys())
    orig_impl = pol_tiled._compute_slow_context_impl
    with tiled_policy_context(pol_tiled, c_tile=6, checkpoint_tiles=checkpoint_tiles):
        mu2, ls2, st2 = pol_tiled.forward_sequence(obs_seq, prior, dt)
        (mu2.pow(2).mean() + ls2.pow(2).mean()).backward()
    assert pol_tiled._compute_slow_context_impl == orig_impl
    assert set(pol_tiled.state_dict().keys()) == sd_keys_before

    assert float((mu1 - mu2).detach().abs().max()) < 1e-6
    assert float((ls1 - ls2).detach().abs().max()) < 1e-6
    assert float((st1.cached_edge - st2.cached_edge).detach().abs().max()) < 1e-6
    for (nm, p1), (_, p2) in zip(pol_ref.named_parameters(), pol_tiled.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing grad on {nm}"
            assert float((p1.grad - p2.grad).abs().max()) < 1e-6, (
                f"Full tiled policy grad diff on {nm}: {(p1.grad - p2.grad).abs().max():.2e}"
            )


def test_chunked_axial_and_edge_encoder_cuts_saved_activation_memory_3x_to_6x() -> None:
    """Deterministic `saved_tensors_hooks` proof of >=3x saved activation memory cut on 200x80!"""
    torch.manual_seed(58440)
    b, c, m, d_edge, d_gram = 1, 200, 80, 64, 16
    blk = AxialPairMix(d_edge, d_gram).train()
    e_in = torch.randn(b, c, m, d_edge, requires_grad=True)
    zg_in = torch.randn(b, m, m, d_gram, requires_grad=True)
    cm = torch.ones(b, c)
    mm = torch.ones(b, m)

    def _measure_saved_activation_bytes(fn: Any) -> int:
        seen: dict[int, int] = {}

        def _pack(t: torch.Tensor) -> torch.Tensor:
            # Exclude model parameters; track unique storage bytes of saved activations!
            if not isinstance(t, torch.nn.Parameter):
                ptr = t.untyped_storage().data_ptr()
                nbytes = int(t.untyped_storage().nbytes())
                seen[ptr] = max(seen.get(ptr, 0), nbytes)
            return t

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            out = fn()
        # Exclude input tensors e_in / zg_in that caller already holds
        seen.pop(e_in.untyped_storage().data_ptr(), None)
        seen.pop(zg_in.untyped_storage().data_ptr(), None)
        del out
        return sum(seen.values())

    dense_bytes = _measure_saved_activation_bytes(lambda: blk(e_in, zg_in, cm, mm))
    tiled_bytes = _measure_saved_activation_bytes(
        lambda: chunked_axial_pair_mix(blk, e_in, zg_in, cm, mm, c_tile=32, checkpoint_tiles=True)
    )
    reduction_x = dense_bytes / max(1, tiled_bytes)
    assert reduction_x >= 3.0, (
        f"Expected >=3x saved activation reduction on 200x80 AxialPairMix, got {reduction_x:.2f}x "
        f"(dense={dense_bytes / 1e6:.2f}MB vs tiled={tiled_bytes / 1e6:.2f}MB)"
    )


# ==============================================================================
# 2C. Deduplicated Sibling Prehistory & Quiet-Segment Refresh-Edge Projections
# ==============================================================================
def test_deduplicate_sibling_prehistory_and_quiet_edge_projections() -> None:
    torch.manual_seed(58450)
    cfg = M5Config(size="tiny", window=16, patch=4, refresh=4, use_temporal_transformer=True)
    pol_ref = M5Policy(cfg).train()
    pol_ded = copy.deepcopy(pol_ref).train()

    b_base, g, t_pre, c, m = 2, 4, 16, 12, 5
    obs_base, prior_base, dt_base = _make_random_obs_v2_seq(b_base, t_pre, c, m, seed=71, with_dv=True, with_zone=True)
    # Replicate B_base -> B_base * G identical sibling prehistories
    obs_sib = ObsV2Step(
        **{k: getattr(obs_base, k).repeat_interleave(g, dim=0).clone() for k in obs_base.__dataclass_fields__}
    )
    prior_sib = prior_base.repeat_interleave(g, dim=0).clone()
    dt_sib = dt_base.repeat_interleave(g, dim=0).clone()

    # 1. Exact state + gradient parity with 4x compute reduction!
    _, _, st_ref = pol_ref.forward_sequence(obs_sib, prior_sib, dt_sib)
    (st_ref.cached_edge.pow(2).mean() + st_ref.gru_h.pow(2).mean()).backward()

    st_ded, info = deduplicate_sibling_prehistory_cache(
        pol_ded, obs_sib, prior_sib, dt_sib, groups=g, precompute_edge_proj=True
    )
    (st_ded.cached_edge.pow(2).mean() + st_ded.gru_h.pow(2).mean()).backward()

    assert info["deduplicated"] is True
    assert info["effective_batch_encoded"] == b_base
    assert info["full_batch"] == b_base * g
    assert info["compute_reduction_x"] == float(g)
    assert st_ded.cached_edge_proj is not None

    for fld in ("du_ring", "pair_fast", "pair_slow", "pair_excit", "gram_excit", "ms_e1", "ms_e2", "gru_h", "cached_edge", "cached_ctx_cv", "cached_ctx_mv"):
        diff = float((getattr(st_ref, fld) - getattr(st_ded, fld)).detach().abs().max())
        assert diff < 1e-6, f"Sibling prehistory dedup mismatch on {fld}: {diff:.2e}"
    for (nm, p1), (_, p2) in zip(pol_ref.named_parameters(), pol_ded.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None
            assert float((p1.grad - p2.grad).abs().max()) < 1e-5, f"Sibling dedup grad diff on {nm}"

    # Verify next tick step_act reuses cached_edge_proj cleanly with exact parity
    obs_next, _, _ = _make_random_obs_v2_seq(b_base * g, 1, c, m, seed=72)
    step_next = ObsV2Step(**{k: getattr(obs_next, k)[:, 0] for k in obs_next.__dataclass_fields__})
    with torch.no_grad():
        mu_n1, _, _ = pol_ref.step_act(step_next, prior_sib, dt_sib, st_ref.detach())
        mu_n2, _, _ = pol_ded.step_act(step_next, prior_sib, dt_sib, st_ded.detach())
        assert float((mu_n1 - mu_n2).abs().max()) < 1e-5

    # 2. Safe fallback when siblings actually differ!
    obs_diff = ObsV2Step(**{k: getattr(obs_sib, k).clone() for k in obs_sib.__dataclass_fields__})
    obs_diff.cv_feat[1, 0, 0, 0] += 0.5
    with torch.no_grad():
        st_fb, info_fb = deduplicate_sibling_prehistory_cache(pol_ded, obs_diff, prior_sib, dt_sib, groups=g)
        _, _, st_fb_ref = pol_ref.forward_sequence(obs_diff, prior_sib, dt_sib)
    assert info_fb["deduplicated"] is False
    assert float((st_fb.cached_edge - st_fb_ref.cached_edge).abs().max()) < 1e-6

    # 3. Quiet-segment + sibling refresh-edge projection deduplication (`deduplicate_refresh_edge_projections`)
    pol_ref.zero_grad(set_to_none=True)
    pol_ded.zero_grad(set_to_none=True)
    s_cnt = 6
    edge_seg = torch.randn(b_base * g, s_cnt, c, m, cfg.d_edge)
    # Siblings share identical s=0 handover refresh, and s=2,3,4 are quiet unchanged copies of s=1
    for b0 in range(0, b_base * g, g):
        edge_seg[b0 : b0 + g, 0] = edge_seg[b0, 0]
    edge_seg[:, 2] = edge_seg[:, 1]
    edge_seg[:, 3] = edge_seg[:, 1]
    edge_seg[:, 4] = edge_seg[:, 1]

    e1 = edge_seg.clone().requires_grad_(True)
    ec_ref = pol_ref._precompute_edge_cache(e1)
    sum(t.float().pow(2).mean() for t in ec_ref.to_flat_tensors()).backward()

    e2 = edge_seg.clone().requires_grad_(True)
    ec_ded, q_stats = deduplicate_refresh_edge_projections(pol_ded, e2, groups=g, quiet_atol=1e-6)
    sum(t.float().pow(2).mean() for t in ec_ded.to_flat_tensors()).backward()

    assert q_stats["sibling_reused"] >= b_base * (g - 1)
    assert q_stats["quiet_reused"] >= b_base * g * 3
    assert q_stats["savings_frac"] >= 0.55
    for t_r, t_d in zip(ec_ref.to_flat_tensors(), ec_ded.to_flat_tensors()):
        assert float((t_r - t_d).detach().abs().max()) < 1e-6
    for (nm, p1), (_, p2) in zip(pol_ref.named_parameters(), pol_ded.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None
            assert float((p1.grad - p2.grad).abs().max()) < 1e-5, f"Quiet edge dedup grad diff on {nm}"


# ==============================================================================
# 3. Three Mandatory Anti-Sparsity-Shortcut Counterexamples (#584)
# ==============================================================================
def test_counterexample_1_unknown_strong_edge_gate_and_policy_audit() -> None:
    for c, m in ((24, 10), (48, 20)):
        ce = build_counterexample_unknown_strong_edge(c=c, m=m, t=96, seed=5841)
        # Verify structural properties: dominant |K|=2.5 is non-diagonal & prior-unknown (1, 0, 0)
        for i_s, j_s in ce.meta["unknown_edges"]:
            assert i_s != j_s
            assert abs(float(ce.k_true[i_s, j_s])) == pytest.approx(2.5)
            assert float(ce.prior[i_s, j_s, 0]) == 1.0
            assert float(ce.prior[i_s, j_s, 1]) == 0.0
            assert float(ce.prior[i_s, j_s, 2]) == 0.0
            assert abs(float(ce.k_true[j_s, j_s])) == pytest.approx(0.1)
            assert float(ce.prior[j_s, j_s, 2]) == 1.0

        # Naive prior-only mask MUST lose >80% of coupling energy (actually 99.84%!)
        res_naive = score_mask_on_counterexample(ce, ce.naive_sparse_mask)
        assert res_naive["energy_lost_frac"] > 0.80, f"Expected >80% loss, got {res_naive}"
        assert res_naive["passed"] is False

        # History-aware mask using actual M5Policy pair-stats captures 100% of unknown strong edges!
        cfg = M5Config(size="tiny", window=16, patch=4, refresh=8, use_temporal_transformer=False)
        pol = M5Policy(cfg).eval()
        hist_mask = history_aware_edge_mask(pol, ce, corr_threshold=0.20)
        res_hist = score_mask_on_counterexample(ce, hist_mask)
        assert res_hist["metric_value"] >= 0.99
        assert res_hist["unknown_edge_energy_captured_frac"] >= 0.99
        assert res_hist["passed"] is True

    # Neural sensitivity audit on M5Policy: dense routing sees unknown strong CV i_strong; prior-only kills it!
    torch.manual_seed(58411)
    ce24 = build_counterexample_unknown_strong_edge(c=24, m=10, t=32, seed=5841)
    pol = M5Policy(M5Config(size="tiny", window=16, patch=4, refresh=8, use_temporal_transformer=False)).eval()
    dt = torch.ones((1,))
    prior_dense = ce24.prior.unsqueeze(0)
    prior_naive = prior_dense.clone()
    prior_naive[..., 0] = ce24.naive_sparse_mask.float().unsqueeze(0)

    i_unk, j_unk = ce24.meta["unknown_edges"][0]
    err_base = ce24.obs_seq.err_eff.clone().requires_grad_(True)
    obs_dense = ObsV2Step(**{**{k: getattr(ce24.obs_seq, k) for k in ce24.obs_seq.__dataclass_fields__}, "err_eff": err_base})
    mu_d, _, _ = pol.forward_sequence(obs_dense, prior_dense, dt)
    grad_d = torch.autograd.grad(mu_d[0, -1, j_unk], err_base)[0][0, -1, i_unk].abs().item()

    err_naive = ce24.obs_seq.err_eff.clone().requires_grad_(True)
    obs_naive = ObsV2Step(**{**{k: getattr(ce24.obs_seq, k) for k in ce24.obs_seq.__dataclass_fields__}, "err_eff": err_naive})
    mu_n, _, _ = pol.forward_sequence(obs_naive, prior_naive, dt)
    grad_n = torch.autograd.grad(mu_n[0, -1, j_unk], err_naive)[0][0, -1, i_unk].abs().item()

    assert grad_d > 1e-5, f"Dense M5Policy failed to route unknown strong CV ({i_unk}->{j_unk}): grad={grad_d}"
    assert grad_n < 1e-8 or grad_d > 10.0 * grad_n


def test_counterexample_2_weak_coupling_accumulation_gate_and_axial_audit() -> None:
    ce = build_counterexample_weak_coupling_accumulation(c=48, m=20, t=96, seed=5842)
    i_shared = int(ce.meta["shared_cv_idx"])
    coh = list(ce.meta["coherent_mv_indices"])

    assert len(coh) == 16
    assert torch.allclose(ce.k_true[i_shared, coh], torch.full((16,), 0.08))
    assert ce.meta["collective_gain_sum"] == pytest.approx(1.28)
    assert float(ce.k_true[i_shared, coh].sum()) > 1.0

    # 1. Naive magnitude threshold (|K| >= 0.15) drops 100% (>75%)
    res_mag = score_mask_on_counterexample(ce, ce.naive_sparse_mask)
    assert res_mag["collective_response_dropped_frac"] > 0.75
    assert res_mag["metric_value"] == pytest.approx(0.0)
    assert res_mag["passed"] is False

    # 2. Naive top-k=3 per CV drops 81.25% (>75%)
    res_topk = score_mask_on_counterexample(ce, ce.meta["naive_topk_mask"])
    assert res_topk["collective_response_dropped_frac"] > 0.75
    assert res_topk["metric_value"] == pytest.approx(3.0 / 16.0)
    assert res_topk["passed"] is False

    # 3. Dense / row-sum-preserving mask captures 100% (1.28 / 1.28)
    res_dense = score_mask_on_counterexample(ce, ce.prior[..., 0] > 0.5)
    assert res_dense["metric_value"] == pytest.approx(1.0)
    assert res_dense["captured_collective_gain"] == pytest.approx(1.28)
    assert res_dense["passed"] is True

    # 4. AxialPairMix dense row mixing vs top-3 masked row mixing Jacobian test
    torch.manual_seed(58422)
    blk = AxialPairMix(d_edge=32, d_gram=16).eval()
    e_base = torch.randn(1, ce.c, ce.m, 32)
    zg = torch.randn(1, ce.m, ce.m, 16)
    cm = torch.ones(1, ce.c)
    mm_dense = torch.ones(1, ce.m)
    mm_topk3 = torch.zeros(1, ce.m)
    mm_topk3[:, :3] = 1.0

    e_d = e_base.clone().requires_grad_(True)
    y_d = blk(e_d, zg, cm, mm_dense)
    g_d = torch.autograd.grad(y_d[0, i_shared].sum(), e_d)[0][0, i_shared, coh].norm(dim=-1)

    e_t = e_base.clone().requires_grad_(True)
    y_t = blk(e_t, zg, cm, mm_topk3)
    g_t = torch.autograd.grad(y_t[0, i_shared].sum(), e_t)[0][0, i_shared, coh].norm(dim=-1)

    # All 16 coherent edges contribute under dense mixing, whereas top-3 zeroes out 13/16 (>81%)!
    assert int((g_d > 1e-6).sum()) == 16
    assert int((g_t > 1e-6).sum()) == 3


def test_counterexample_3_shared_resource_bottleneck_gate_and_gram_audit() -> None:
    ce = build_counterexample_shared_resource_bottleneck(c=24, m=10, t=96, seed=5843)
    assert ce.area_cv is not None and ce.area_mv is not None
    k_local = ce.meta["k_local"]
    cross_mask = ce.meta["cross_area_mask"]

    # Confirm strictly ZERO direct local cross-area process connection
    assert float((k_local * cross_mask.float()).abs().max()) == 0.0
    # Confirm active header cap U_max is respected and creates nonzero cross-area effective coupling & MV-Gram!
    assert ce.meta["u_real_max_sum"] <= ce.meta["u_max"] + 1e-5
    assert float((ce.k_true * cross_mask.float()).abs().max()) > 0.05
    cross_mv_mask = ce.area_mv[:, None] != ce.area_mv[None, :]
    assert float((ce.mv_gram_true * cross_mv_mask.float()).abs().max()) > 1e-3

    # 1. Local-neighborhood-only mask loses 100% of cross-area bottleneck redistribution -> FAILS!
    res_local = score_mask_on_counterexample(ce, ce.naive_sparse_mask)
    assert res_local["metric_value"] == pytest.approx(0.0)
    assert res_local["cross_area_surge_response_ratio"] == pytest.approx(0.0)
    assert res_local["passed"] is False

    # 2. Global dense mask preserves 100% of cross-area redistribution -> PASSES!
    res_global = score_mask_on_counterexample(ce, ce.prior[..., 0] > 0.5)
    assert res_global["metric_value"] == pytest.approx(1.0)
    assert res_global["cross_area_surge_response_ratio"] == pytest.approx(1.0)
    assert res_global["passed"] is True

    # 3. AxialPairMix MV-Gram + axial mixing preserves cross-area signal from Area A -> Area B,
    #    whereas local-area-only block-diagonal isolation drops cross-area gradient to exact 0.0!
    torch.manual_seed(58433)
    blk = AxialPairMix(d_edge=32, d_gram=16).eval()
    e_in = torch.randn(1, ce.c, ce.m, 32, requires_grad=True)
    zg_in = torch.randn(1, ce.m, ce.m, 16, requires_grad=True)
    cm = torch.ones(1, ce.c)
    mm = torch.ones(1, ce.m)

    y_global = blk(e_in, zg_in, cm, mm)
    area_b_cv = ce.area_cv == 1
    area_b_mv = ce.area_mv == 1
    area_a_mv = ce.area_mv == 0
    # Sensitivity of Area B edge embeddings to Area A MV-Gram co-movement & Area A edges
    obj_b = y_global[0][area_b_cv][:, area_b_mv].sum()
    g_e_global, g_zg_global = torch.autograd.grad(obj_b, (e_in, zg_in))
    cross_gram_sens = float(g_zg_global[0][area_b_mv][:, area_a_mv].abs().max())
    cross_edge_sens = float(g_e_global[0][area_b_cv][:, area_a_mv].abs().max())
    assert cross_gram_sens > 1e-5, f"Global AxialPairMix lost cross-area MV-Gram signal: {cross_gram_sens}"
    assert cross_edge_sens > 1e-5, f"Global AxialPairMix lost cross-area edge mixing: {cross_edge_sens}"

    # Local-only isolated execution (running Area B completely disconnected from Area A) -> 0.0 cross sensitivity!
    e_iso = e_in.detach().clone().requires_grad_(True)
    zg_iso = zg_in.detach().clone().requires_grad_(True)
    y_b_iso = blk(
        e_iso[:, area_b_cv][:, :, area_b_mv],
        zg_iso[:, area_b_mv][:, :, area_b_mv],
        cm[:, area_b_cv],
        mm[:, area_b_mv],
    )
    g_e_iso, g_zg_iso = torch.autograd.grad(y_b_iso.sum(), (e_iso, zg_iso))
    assert float(g_zg_iso[0][area_b_mv][:, area_a_mv].abs().max()) == 0.0
    assert float(g_e_iso[0][area_b_cv][:, area_a_mv].abs().max()) == 0.0


def test_unified_sparsity_proposal_gate_rejects_naive_and_accepts_dense() -> None:
    ces = build_all_anti_sparsity_counterexamples(t=64)

    rep_naive = evaluate_sparsity_proposal(lambda ce: ce.naive_sparse_mask, counterexamples=ces, proposal_name="naive")
    assert rep_naive["all_passed"] is False
    assert rep_naive["n_passed"] == 0

    rep_dense = evaluate_sparsity_proposal(
        lambda ce: ce.prior[..., 0] > 0.5, counterexamples=ces, proposal_name="dense_exact"
    )
    assert rep_dense["all_passed"] is True
    assert rep_dense["n_passed"] == 3


# ==============================================================================
# 4. Zero-Update Scale Profiler Contract Test (`scripts/profile_584_scale_g4.py`)
# ==============================================================================
def test_profile_584_scale_script_zero_update_and_validation_scope_tagging(tmp_path: Path) -> None:
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import profile_584_scale_g4 as prof_mod

    out_json = tmp_path / "scale_report.json"
    report = prof_mod.main(
        [
            "--device",
            "cpu",
            "--sizes",
            "tiny",
            "--shapes",
            "12x5,20x8",
            "--horizons",
            "16",
            "--batch",
            "2",
            "--refresh",
            "4",
            "--c-tile",
            "6",
            "--out",
            str(out_json),
        ]
    )

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["optimizer_steps"] == 0
    assert loaded["training_performed"] is False
    assert len(loaded["cells"]) == 2

    c_hflash = loaded["cells"][0]
    c_stress = loaded["cells"][1]

    # Hflash-backed shape 12x5 reports all 7 measurements with real positive build_s & sim_s
    assert c_hflash["shape"] == "12x5"
    assert c_hflash["hflash_backed"] is True
    assert c_hflash["validation_scope"] == "hflash_physics_and_policy_benchmark"
    assert c_hflash["weights_unchanged"] is True
    ms_h = c_hflash["measurements"]
    for key in ("build_s", "sim_s", "step_act_s", "replay_fwd_s", "backward_s", "end_to_end_live_steps_per_s"):
        assert ms_h[key] is not None and ms_h[key] > 0.0
    assert ms_h["ref_cache_mb"] > 0.0
    assert "fp32" in c_hflash["cache_ablation"]
    assert "bf16" in c_hflash["cache_ablation"]
    assert "recompute" in c_hflash["cache_ablation"]
    assert c_hflash["cache_ablation"]["recompute"]["max_mu_diff_vs_fp32"] == 0.0
    assert c_hflash["edge_tiling_ablation"]["max_mu_diff_vs_unchunked"] < 1e-5

    # Non-Hflash synthetic stress shape explicitly tagged hardware_stress_only_not_control_validation!
    assert c_stress["shape"] == "20x8"
    assert c_stress["hflash_backed"] is False
    assert c_stress["validation_scope"] == "hardware_stress_only_not_control_validation"
    assert c_stress["weights_unchanged"] is True
    assert c_stress["measurements"]["build_s"] is None
    assert c_stress["measurements"]["sim_s"] is None
    assert c_stress["measurements"]["step_act_s"] > 0.0
    assert c_stress["measurements"]["replay_fwd_s"] > 0.0
    assert c_stress["measurements"]["backward_s"] > 0.0
    assert c_stress["edge_tiling_ablation"]["max_mu_diff_vs_unchunked"] < 1e-5
    assert report["optimizer_steps"] == 0
