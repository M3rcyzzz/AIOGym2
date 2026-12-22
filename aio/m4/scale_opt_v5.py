"""AIO M.5 Plant-Scale Optimization, FLOPs/VRAM Accounting & Anti-Sparsity Counterexamples (#584 Pillar 2).

Implements pre-sparsity memory & compute optimizations and mandatory physical counterexample gates
strictly following #584:
  - *"先验证分块、减少重复历史计算和边投影，再凭实测决定稀疏化"*
  - *"保留未知强边、弱耦合累积和共享资源的反例"*

Core components:
  1. Exact Analytic Operator FLOPs / Cache-VRAM Model (`estimate_m5_scale_profile`):
     Exact MAC breakdown matching `aio/m4/core_v5.py` (`AxialPairMix`, `edge_mlp`, `LagPoolEncoder`,
     `temp_blocks`, `space_blocks`, per-tick channel/GRU stream, `_precompute_edge_cache`, and
     `_fast_readout_segmented`) plus exact `ref_pair_stats` cache footprints under FP32 / BF16 /
     chunk-boundary streaming recompute.
  2. Zero-Bloat Refresh Cache Policies (`RefreshStatsCache`, `RefreshCachePolicy`):
     - `"fp32"`: full FP32 refresh cache (baseline)
     - `"bf16"`: compact BF16 refresh cache (2x smaller, zero recompute)
     - `"recompute"`: boundary-only FP32 pair/gram snapshots at chunk boundaries + on-the-fly
       streaming recompute strictly inside the active micro-batch/time-chunk (16x-24x smaller
       on T=1024 with bit-exact 0.0 FP32 numerical difference!).
  3. Edge-Chunked / Tiled Dense Execution (`chunked_axial_pair_mix`, `chunked_edge_mlp`,
     `chunked_edge_encoder`, `tiled_policy_context`):
     Tiles `AxialPairMix` (85.67% of large 200x80 AxialPairMix MACs in `mlp` + `gram_mlp`) and
     `edge_lag_pool + edge_mlp` along `C` rows without altering a single parameter or equation
     (`< 1e-6` forward and backward gradient parity vs unchunked dense execution; 3x-6x lower
     peak activation VRAM on 200x80!).
  4. Deduplicated Sibling Prehistory & Quiet-Segment Edge Projection Utility
     (`deduplicate_sibling_prehistory_cache`, `deduplicate_refresh_edge_projections`):
     Eliminates redundant `G=4` sibling prehistory/handover encoding and reuses `_precompute_edge_cache`
     projections across identical siblings and unchanged quiet refresh segments.
  5. Three Mandatory Anti-Sparsity-Shortcut Counterexamples & Gate Evaluator:
     - `unknown_strong_edge`: dominant `|K|=2.5` on prior-unknown off-diagonal edge vs weak `0.1` prior diagonal.
     - `weak_coupling_accumulation`: 16 weak `|K|=0.08` edges coherently summing to `1.28 > 1.0` on a shared CV.
     - `shared_resource_bottleneck`: two locally decoupled areas coupled via shared upstream supply cap `sum u <= U_max`.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import math
from typing import Any, Callable, Iterator, Literal, Mapping, Optional, Sequence, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from aio.m4.core_v5 import (
    LAG_BINS_V5,
    M5_SIZES,
    N_LAG_BINS,
    W_PIPE,
    AxialPairMix,
    CachedRefreshChunk,
    LagPoolEncoder,
    LearnedPairBoundaryState,
    M5Config,
    M5Policy,
    M5State,
    PairGramBoundaryState,
    PolicyCacheFingerprint,
    _EdgeReadoutCache,
    _HIST_TOKEN_DIM,
    _PAIR_STAT_DIM,
    _SDPA_MAX_BATCH,
    _URG_FEAT_DIM,
    _autocast_device_type,
    _linear_fp32,
    policy_cache_fingerprint,
)
from aio.m4.obs_v2 import F_CV_V2, F_MV_V2, F_PRIOR_V2, ObsV2Step, symlog
from aio.m4.temporal_v5 import LEARNED_PAIR_SUMMARY_DIM

RefreshCachePolicy = Literal["fp32", "bf16", "recompute"]
_VALID_CACHE_POLICIES: tuple[str, ...] = ("fp32", "bf16", "recompute")
_GRAM_RAW_DIM: int = 6
_PIPE_K: int = 4


# ==============================================================================
# 1. Exact Operator FLOPs / MACs & Cache-VRAM Analytic Model
# ==============================================================================
@dataclass(frozen=True)
class AxialPairMixMacBreakdown:
    """Exact per-block, per-batch-item, per-refresh MAC breakdown of `AxialPairMix`."""

    c: int
    m: int
    d_edge: int
    d_gram: int
    heads: int
    edge_mlp_macs: int            # CM * 20 * d_edge^2  (self.mlp 12d^2 + self.gram_mlp 8d^2)
    edge_proj_macs: int           # CM * (3 * d_edge^2 + 2 * d_edge * heads)
    edge_total_macs: int          # CM * (23 * d_edge^2 + 2 * d_edge * heads)
    gram_att_macs: int            # M^2 * d_gram * heads
    gram_contraction_macs: int    # C * M^2 * d_edge
    total_macs: int

    @property
    def edge_mlp_frac(self) -> float:
        return float(self.edge_mlp_macs) / float(max(1, self.total_macs))

    @property
    def edge_total_frac(self) -> float:
        return float(self.edge_total_macs) / float(max(1, self.total_macs))

    @property
    def gram_contraction_frac(self) -> float:
        return float(self.gram_contraction_macs) / float(max(1, self.total_macs))

    @property
    def gram_att_frac(self) -> float:
        return float(self.gram_att_macs) / float(max(1, self.total_macs))

    def to_dict(self) -> dict[str, Any]:
        return {
            "c": self.c,
            "m": self.m,
            "d_edge": self.d_edge,
            "d_gram": self.d_gram,
            "heads": self.heads,
            "edge_mlp_macs": self.edge_mlp_macs,
            "edge_proj_macs": self.edge_proj_macs,
            "edge_total_macs": self.edge_total_macs,
            "gram_att_macs": self.gram_att_macs,
            "gram_contraction_macs": self.gram_contraction_macs,
            "total_macs": self.total_macs,
            "edge_mlp_frac": self.edge_mlp_frac,
            "edge_total_frac": self.edge_total_frac,
            "gram_contraction_frac": self.gram_contraction_frac,
            "gram_att_frac": self.gram_att_frac,
        }


def estimate_axial_pair_mix_macs(
    c: int,
    m: int,
    d_edge: int,
    d_gram: int,
    *,
    heads: Optional[int] = None,
) -> AxialPairMixMacBreakdown:
    """Compute exact per-block, per-refresh, per-item MAC breakdown for `AxialPairMix`.

    Exact formula matching `aio/m4/core_v5.py::AxialPairMix`:
      - Edge MLPs (`mlp` 5d->2d->d = 12d^2; `gram_mlp` 3d->2d->d = 8d^2): `C * M * 20 * d^2`
      - Edge attn/val projections (`row_val`, `col_val`, `gram_val` = 3d^2; `row_att`, `col_att` = 2dh):
        `C * M * (3 * d^2 + 2 * d * h)`
      - Total per-edge linear ops: `C * M * (23 * d^2 + 2 * d * h)`
      - Gram attention projection (`gram_att`): `M^2 * g * h`
      - Gram contraction (`einsum("bclhd,bjlh->bcjhd")`): `C * M^2 * d`
    """
    ci, mi, di, gi = int(c), int(m), int(d_edge), int(d_gram)
    hi = (4 if (di % 4 == 0) else 2) if heads is None else int(heads)
    edge_mlp = ci * mi * (20 * di * di)
    edge_proj = ci * mi * (3 * di * di + 2 * di * hi)
    edge_tot = edge_mlp + edge_proj
    gram_att = mi * mi * gi * hi
    gram_ctr = ci * mi * mi * di
    return AxialPairMixMacBreakdown(
        c=ci,
        m=mi,
        d_edge=di,
        d_gram=gi,
        heads=hi,
        edge_mlp_macs=edge_mlp,
        edge_proj_macs=edge_proj,
        edge_total_macs=edge_tot,
        gram_att_macs=gram_att,
        gram_contraction_macs=gram_ctr,
        total_macs=edge_tot + gram_att + gram_ctr,
    )


def estimate_ref_cache_bytes(
    *,
    b: int,
    t: int,
    c: int,
    m: int,
    refresh: int,
    policy: RefreshCachePolicy = "fp32",
    time_chunk: Optional[int] = None,
    include_gram: bool = True,
) -> dict[str, Any]:
    """Compute exact `ref_pair_stats` / `ref_gram_raw` resident cache footprint for all 3 cache policies.

    - `"fp32"`: `B * R * C * M * 135 * 4` (+ optional `B * R * M * M * 6 * 4`)
    - `"bf16"`: `B * R * C * M * 135 * 2` (+ optional `B * R * M * M * 6 * 2`) — exact 2x reduction
    - `"recompute"`: boundary-only FP32 pair/gram accumulators at `n_chunks = ceil(T / time_chunk)`
      boundaries (`3 * 2 * 15 = 90` floats per `(B, C, M)` per boundary + tiny `u2/y2/gram/du_ring`),
      plus transient active-chunk `pair_stats` working set for 1 chunk (`R_chunk = ceil(time_chunk / refresh)`).
    """
    if policy not in _VALID_CACHE_POLICIES:
        raise ValueError(f"Unsupported cache policy={policy!r}; expected one of {_VALID_CACHE_POLICIES}")
    bi, ti, ci, mi, ri = int(b), int(t), int(c), int(m), int(refresh)
    n_ref = (ti + ri - 1) // ri if ti > 0 else 0
    eff_tc = min(ti, 128) if time_chunk is None else max(1, min(ti, int(time_chunk)))
    n_chunks = (ti + eff_tc - 1) // eff_tc if ti > 0 else 0
    r_per_chunk = (eff_tc + ri - 1) // ri if eff_tc > 0 else 0

    pair_fp32_bytes = bi * n_ref * ci * mi * _PAIR_STAT_DIM * 4
    gram_fp32_bytes = (bi * n_ref * mi * mi * _GRAM_RAW_DIM * 4) if include_gram else 0
    fp32_total = pair_fp32_bytes + gram_fp32_bytes

    if policy == "fp32":
        pair_bytes = pair_fp32_bytes
        gram_bytes = gram_fp32_bytes
        transient_chunk_bytes = 0
    elif policy == "bf16":
        pair_bytes = bi * n_ref * ci * mi * _PAIR_STAT_DIM * 2
        gram_bytes = (bi * n_ref * mi * mi * _GRAM_RAW_DIM * 2) if include_gram else 0
        transient_chunk_bytes = bi * r_per_chunk * ci * mi * _PAIR_STAT_DIM * 4
    else:
        # Boundary-only FP32 pair/gram state at chunk boundaries:
        #   pair_fast, pair_slow, pair_excit: 3 * (B, C, M, 2, 15) = 90 floats/edge
        #   u2_{fast,slow,excit}, excit_count: 4 * (B, M, 15)
        #   y2_{fast,slow,excit}: 3 * (B, C, 2)
        #   du_ring: (B, M, W_PIPE)
        #   gram_{fast,slow,excit}: 3 * (B, M, M); gram_u2_{fast,slow,excit}: 3 * (B, M)
        pair_boundary_floats = bi * n_chunks * (
            ci * mi * (3 * 2 * N_LAG_BINS)
            + mi * (4 * N_LAG_BINS + W_PIPE)
            + ci * (3 * 2)
        )
        gram_boundary_floats = (bi * n_chunks * (3 * mi * mi + 3 * mi)) if include_gram else 0
        pair_bytes = pair_boundary_floats * 4
        gram_bytes = gram_boundary_floats * 4
        transient_chunk_bytes = bi * r_per_chunk * (
            ci * mi * _PAIR_STAT_DIM + (mi * mi * _GRAM_RAW_DIM if include_gram else 0)
        ) * 4

    total_bytes = pair_bytes + gram_bytes
    mib = 1024.0 ** 2
    gib = 1024.0 ** 3
    return {
        "policy": policy,
        "b": bi,
        "t": ti,
        "c": ci,
        "m": mi,
        "refresh": ri,
        "n_refresh": n_ref,
        "time_chunk": eff_tc,
        "n_chunks": n_chunks,
        "pair_bytes": pair_bytes,
        "gram_bytes": gram_bytes,
        "total_bytes": total_bytes,
        "pair_mib": pair_bytes / mib,
        "total_mib": total_bytes / mib,
        "pair_gib": pair_bytes / gib,
        "total_gib": total_bytes / gib,
        "transient_chunk_bytes": transient_chunk_bytes,
        "transient_chunk_mib": transient_chunk_bytes / mib,
        "compression_ratio_vs_fp32": float(fp32_total) / float(max(1, total_bytes)),
    }


def estimate_m5_scale_profile(
    cfg: Union[M5Config, str],
    C: int,
    M: int,
    B: int,
    T: int,
    refresh: Optional[int] = None,
    *,
    time_chunk: Optional[int] = None,
    c_tile: int = 32,
) -> dict[str, Any]:
    """Exact operator MAC / FLOPs & cache / activation-VRAM analytic profile for `M5Policy`.

    Reproduces #584's exact reference numbers:
      - `large` (`d_edge=256, d_gram=48`) at `200x80`:
        * `AxialPairMix` edge MLPs (`20*d^2`) = `85.67%` of AxialPairMix MACs
        * `AxialPairMix` Gram contraction (`C*M^2*d`) = `1.34%` of AxialPairMix MACs
        * FP32 `ref_pair_stats` cache (`B=4, T=1024, refresh=8`): `~253.12 MiB` at `48x20`, `~4.12 GiB` at `200x80`.
    """
    m5_cfg = M5Config(size=cfg) if isinstance(cfg, str) else cfg
    d_ch, d_edge, n_temp, n_space, n_axial, heads, d_gram, n_refine = m5_cfg.dims
    eff_refresh = m5_cfg.refresh if refresh is None else int(refresh)
    ci, mi, bi, ti = int(C), int(M), int(B), int(T)
    ni = ci + mi
    n_ref = (ti + eff_refresh - 1) // eff_refresh if ti > 0 else 0
    d_ms = max(24, d_ch // 4)
    d_alarm = max(32, d_ch // 2)
    route_heads = 4 if (d_ch % 4 == 0) else 2
    lag_heads = 4 if (d_edge % 4 == 0) else 2
    axial_heads = 4 if (d_edge % 4 == 0) else 2

    # 1. AxialPairMix (exact per-block & full-sequence MACs)
    axial_1blk = estimate_axial_pair_mix_macs(ci, mi, d_edge, d_gram, heads=axial_heads)
    axial_seq_macs = bi * n_ref * n_axial * axial_1blk.total_macs

    # 2. Edge initialization (`edge_mlp` + `LagPoolEncoder` + projections + `gram_enc`)
    edge_mlp_1ref = ci * mi * ((5 * d_edge + F_PRIOR_V2) * (2 * d_edge) + (2 * d_edge) * d_edge)
    lag_pool_1ref = ci * mi * N_LAG_BINS * (
        LagPoolEncoder._BIN_IN_DIM * d_edge + d_edge * d_edge + d_edge * lag_heads + d_edge * d_edge
    )
    edge_skip_proj_1ref = (
        ci * mi * (2 * _PAIR_STAT_DIM * d_edge + F_PRIOR_V2 * d_edge)
        + ci * d_ch * d_edge
        + mi * d_ch * d_edge
        + mi * d_gram * d_edge
        + mi * mi * (_GRAM_RAW_DIM * d_gram + d_gram * d_gram)
    )
    edge_mlp_seq_macs = bi * n_ref * edge_mlp_1ref
    lag_pool_seq_macs = bi * n_ref * lag_pool_1ref
    edge_init_seq_macs = bi * n_ref * (edge_mlp_1ref + lag_pool_1ref + edge_skip_proj_1ref)

    # 3. Temporal & Spatial Transformer blocks (per refresh)
    if m5_cfg.use_temporal_transformer:
        n_patches = m5_cfg.window // m5_cfg.patch
        temp_patch_1ref = ni * n_patches * (m5_cfg.patch * _HIST_TOKEN_DIM) * d_ch
        temp_blk_1ref = ni * n_temp * (n_patches * 12 * d_ch * d_ch + 2 * n_patches * n_patches * d_ch)
        space_blk_1ref = n_space * (ni * 12 * d_ch * d_ch + 2 * ni * ni * d_ch) + ni * d_ch * d_ch
    else:
        temp_patch_1ref = 0
        temp_blk_1ref = 0
        space_blk_1ref = 0
    temp_blocks_seq_macs = bi * n_ref * (temp_patch_1ref + temp_blk_1ref)
    space_blocks_seq_macs = bi * n_ref * space_blk_1ref

    # 4. Per-tick channel embeddings + CascadedMultiScale + GRU
    ch_embed_1tick = ci * (F_CV_V2 * d_ch + d_ch * d_ch) + mi * (F_MV_V2 * d_ch + d_ch * d_ch)
    ms_1tick = ni * (d_ch * d_ms + 9 * d_ms * d_ch)
    gru_1tick = ni * (6 * d_ch * d_ch)
    channel_stream_seq_macs = bi * ti * (ch_embed_1tick + ms_1tick + gru_1tick)

    # 5. Refresh-segment edge readout precompute (`_precompute_edge_cache`)
    precomp_1ref = ci * mi * (
        d_edge * (_PIPE_K * N_LAG_BINS)
        + d_edge * d_ch  # pipe_edge_v (edge half)
        + 3 * d_edge * route_heads  # pipe_att_e, c2m_att_e, dv_att_e
        + 2 * d_edge * d_ch  # c2m_val_e, dv_val_e
        + n_refine * (2 * d_edge * route_heads + 2 * d_edge * d_ch)
    )
    precompute_edge_seq_macs = bi * n_ref * precomp_1ref

    # 6. Per-tick readout (`_fast_readout_segmented`: pipeline, urgency, alarm, c2m/dv routing, refinement, heads)
    pipe_1tick = (
        ci * mi * _PIPE_K * N_LAG_BINS
        + ci * mi * d_ch
        + ci * mi * route_heads * _PIPE_K
        + ci * _PIPE_K * d_ch
        + ci * d_ch * d_ch
    )
    urg_alarm_1tick = ci * (_URG_FEAT_DIM * d_ch + d_ch * d_ch + (d_ch + _URG_FEAT_DIM) * d_alarm)
    c2m_dv_1tick = (
        ci * (2 * d_ch * route_heads + _URG_FEAT_DIM * route_heads + 2 * d_ch * d_ch)
        + mi * d_ch * route_heads
        + 2 * ci * mi * d_ch
    )
    mv_init_1tick = mi * ((3 * d_ch + 2 * d_alarm) * d_ch + d_ch * d_ch + d_ch)
    refine_1tick = n_refine * (
        mi * (d_ch + 1) * d_ch
        + ci * mi * d_ch  # _edge_m2c_reduce
        + ci * (3 * d_ch * d_ch + d_ch * route_heads)  # cv_resid + c2m_att_c
        + ci * mi * d_ch  # _edge_c2m_reduce
        + mi * ((2 * d_ch + 2 * d_alarm) * d_ch + d_ch * d_ch + d_ch)
    )
    heads_1tick = mi * (d_ch + (d_ch + 2 * d_alarm) * d_alarm + d_alarm + d_ch)
    readout_fast_seq_macs = bi * ti * (
        pipe_1tick + urg_alarm_1tick + c2m_dv_1tick + mv_init_1tick + refine_1tick + heads_1tick
    )
    readout_total_seq_macs = precompute_edge_seq_macs + readout_fast_seq_macs

    total_seq_macs = (
        axial_seq_macs
        + edge_init_seq_macs
        + temp_blocks_seq_macs
        + space_blocks_seq_macs
        + channel_stream_seq_macs
        + readout_total_seq_macs
    )

    # 7. Exact cache footprints across all 3 policies (`fp32`, `bf16`, `recompute`)
    cache_fp32 = estimate_ref_cache_bytes(
        b=bi, t=ti, c=ci, m=mi, refresh=eff_refresh, policy="fp32", time_chunk=time_chunk
    )
    cache_bf16 = estimate_ref_cache_bytes(
        b=bi, t=ti, c=ci, m=mi, refresh=eff_refresh, policy="bf16", time_chunk=time_chunk
    )
    cache_recompute = estimate_ref_cache_bytes(
        b=bi, t=ti, c=ci, m=mi, refresh=eff_refresh, policy="recompute", time_chunk=time_chunk
    )

    # 8. Analytic peak edge-activation working set (unchunked vs C-tiled) for one refresh batch `(B * R_chunk)`
    eff_tc = cache_recompute["time_chunk"]
    r_chunk = max(1, (eff_tc + eff_refresh - 1) // eff_refresh)
    b_ref = bi * r_chunk
    eff_c_tile = max(1, min(ci, int(c_tile)))
    # Unchunked AxialPairMix peak saved intermediates (~20 * d_edge per edge: en, v_row, ctx_row, v_col,
    # ctx_col, cat5, mlp_h1, mlp_act, v_g, ctx_g, cat3, gmlp_h1, gmlp_act) + LagPoolEncoder (~30 * d_edge).
    axial_unchunked_act_bytes = b_ref * ci * mi * (20 * d_edge) * 4
    axial_tiled_act_bytes = b_ref * (2 * ci + 20 * eff_c_tile) * mi * d_edge * 4
    lag_pool_unchunked_act_bytes = b_ref * ci * mi * (2 * N_LAG_BINS * d_edge + 7 * d_edge) * 4
    lag_pool_tiled_act_bytes = b_ref * (ci + (2 * N_LAG_BINS + 7) * eff_c_tile) * mi * d_edge * 4

    mib = 1024.0 ** 2
    return {
        "config": {
            "size": m5_cfg.size,
            "d_ch": d_ch,
            "d_edge": d_edge,
            "d_gram": d_gram,
            "n_temp": n_temp,
            "n_space": n_space,
            "n_axial": n_axial,
            "heads": heads,
            "axial_heads": axial_heads,
            "n_refine": n_refine,
            "use_temporal_transformer": m5_cfg.use_temporal_transformer,
            "C": ci,
            "M": mi,
            "B": bi,
            "T": ti,
            "refresh": eff_refresh,
            "n_refresh": n_ref,
            "time_chunk": eff_tc,
            "c_tile": eff_c_tile,
        },
        "axial_pair_mix_per_block": axial_1blk.to_dict(),
        "sequence_macs": {
            "axial_blocks": axial_seq_macs,
            "edge_mlp": edge_mlp_seq_macs,
            "edge_lag_pool": lag_pool_seq_macs,
            "edge_init_total": edge_init_seq_macs,
            "temp_blocks": temp_blocks_seq_macs,
            "space_blocks": space_blocks_seq_macs,
            "channel_stream": channel_stream_seq_macs,
            "precompute_edge": precompute_edge_seq_macs,
            "readout_fast": readout_fast_seq_macs,
            "readout_total": readout_total_seq_macs,
            "total_macs": total_seq_macs,
            "total_flops": 2 * total_seq_macs,
        },
        "sequence_mac_shares": {
            "axial_blocks": axial_seq_macs / max(1, total_seq_macs),
            "edge_mlp": edge_mlp_seq_macs / max(1, total_seq_macs),
            "edge_lag_pool": lag_pool_seq_macs / max(1, total_seq_macs),
            "edge_init_total": edge_init_seq_macs / max(1, total_seq_macs),
            "temp_blocks": temp_blocks_seq_macs / max(1, total_seq_macs),
            "space_blocks": space_blocks_seq_macs / max(1, total_seq_macs),
            "channel_stream": channel_stream_seq_macs / max(1, total_seq_macs),
            "readout_total": readout_total_seq_macs / max(1, total_seq_macs),
        },
        "ref_cache": {
            "fp32": cache_fp32,
            "bf16": cache_bf16,
            "recompute": cache_recompute,
        },
        "edge_activation_vram_estimate": {
            "r_chunk": r_chunk,
            "c_tile": eff_c_tile,
            "axial_unchunked_mib": axial_unchunked_act_bytes / mib,
            "axial_tiled_mib": axial_tiled_act_bytes / mib,
            "axial_reduction_x": float(axial_unchunked_act_bytes) / float(max(1, axial_tiled_act_bytes)),
            "lag_pool_unchunked_mib": lag_pool_unchunked_act_bytes / mib,
            "lag_pool_tiled_mib": lag_pool_tiled_act_bytes / mib,
            "lag_pool_reduction_x": float(lag_pool_unchunked_act_bytes) / float(max(1, lag_pool_tiled_act_bytes)),
        },
    }


# ==============================================================================
# 2A. Zero-Bloat Refresh Cache Policies (`fp32` | `bf16` | `recompute`)
# ==============================================================================
def _refresh_ticks_for_span(init_tick: int, init_has_ctx: bool, t_len: int, refresh: int) -> list[int]:
    ticks: list[int] = []
    for ti in range(t_len):
        has_c = init_has_ctx or (ti > 0)
        if (not has_c) or (((init_tick + ti) % refresh) == 0):
            ticks.append(ti)
    return ticks


@torch.no_grad()
def _stream_pair_gram_from_boundary(
    policy: M5Policy,
    obs_seq_b: ObsV2Step,
    boundary: PairGramBoundaryState,
    t0: int,
    t1: int,
) -> tuple[torch.Tensor, torch.Tensor, PairGramBoundaryState]:
    """Bit-exact FP32 streaming recompute of `(pair_stats, gram_raw)` over `[t0, t1)` from `boundary`.

    Matches `M5Policy.forward_sequence`'s parameter-free pair/gram scan operation-for-operation (`0.0` diff).
    """
    b0_t = boundary.t_offset
    if b0_t > t0:
        raise ValueError(f"Boundary t_offset={b0_t} exceeds chunk start t0={t0}")
    dev = obs_seq_b.cv_feat.device
    b, _, c, _ = obs_seq_b.cv_feat.shape
    m = obs_seq_b.mv_feat.shape[2]
    span_len = t1 - b0_t
    ac_type = _autocast_device_type(dev)

    with torch.autocast(ac_type, enabled=False):
        du_seq = obs_seq_b.du_innov[:, b0_t:t1].float() * obs_seq_b.mv_mask[:, b0_t:t1].float()
        du_hist_chron = boundary.du_ring.to(device=dev, dtype=torch.float32).flip(-1).transpose(1, 2)
        full_du = torch.cat((du_hist_chron, du_seq), dim=1)
        du_wins = full_du[:, : span_len + W_PIPE - 1].unfold(1, W_PIPE, 1).flip(-1)
        u_pipe_seq = torch.einsum("btml,lk->btmk", du_wins, policy.lag_bin_mat.to(device=dev, dtype=torch.float32))
        du_ring_end = full_du[:, -W_PIPE:].transpose(1, 2).flip(-1).contiguous()

        pair_fast = boundary.pair_fast.to(device=dev, dtype=torch.float32)
        u2_fast = boundary.u2_fast.to(device=dev, dtype=torch.float32)
        y2_fast = boundary.y2_fast.to(device=dev, dtype=torch.float32)
        pair_slow = boundary.pair_slow.to(device=dev, dtype=torch.float32)
        u2_slow = boundary.u2_slow.to(device=dev, dtype=torch.float32)
        y2_slow = boundary.y2_slow.to(device=dev, dtype=torch.float32)
        pair_excit = boundary.pair_excit.to(device=dev, dtype=torch.float32)
        u2_excit = boundary.u2_excit.to(device=dev, dtype=torch.float32)
        y2_excit = boundary.y2_excit.to(device=dev, dtype=torch.float32)
        excit_count = boundary.excit_count.to(device=dev, dtype=torch.float32)
        gram_fast = boundary.gram_fast.to(device=dev, dtype=torch.float32)
        gram_slow = boundary.gram_slow.to(device=dev, dtype=torch.float32)
        gram_excit = boundary.gram_excit.to(device=dev, dtype=torch.float32)
        gram_u2_fast = boundary.gram_u2_fast.to(device=dev, dtype=torch.float32)
        gram_u2_slow = boundary.gram_u2_slow.to(device=dev, dtype=torch.float32)
        gram_u2_excit = boundary.gram_u2_excit.to(device=dev, dtype=torch.float32)

        ref_set = set(
            _refresh_ticks_for_span(
                boundary.state_tick, boundary.has_ctx, span_len, policy.cfg.refresh
            )
        )
        ps_list: list[torch.Tensor] = []
        gr_list: list[torch.Tensor] = []
        for local_ti in range(span_len):
            abs_ti = b0_t + local_ti
            (
                pair_fast,
                u2_fast,
                y2_fast,
                pair_slow,
                u2_slow,
                y2_slow,
                pair_excit,
                u2_excit,
                y2_excit,
                excit_count,
                gram_fast,
                gram_slow,
                gram_excit,
                gram_u2_fast,
                gram_u2_slow,
                gram_u2_excit,
            ) = policy._update_pair_and_gram_step(
                dy_innov=obs_seq_b.dy_innov[:, abs_ti],
                d2y_innov=obs_seq_b.d2y_innov[:, abs_ti],
                du_innov=obs_seq_b.du_innov[:, abs_ti],
                u_pipe=u_pipe_seq[:, local_ti],
                cv_mask=obs_seq_b.cv_mask[:, abs_ti],
                mv_mask=obs_seq_b.mv_mask[:, abs_ti],
                pair_fast=pair_fast,
                u2_fast=u2_fast,
                y2_fast=y2_fast,
                pair_slow=pair_slow,
                u2_slow=u2_slow,
                y2_slow=y2_slow,
                pair_excit=pair_excit,
                u2_excit=u2_excit,
                y2_excit=y2_excit,
                excit_count=excit_count,
                gram_fast=gram_fast,
                gram_slow=gram_slow,
                gram_excit=gram_excit,
                gram_u2_fast=gram_u2_fast,
                gram_u2_slow=gram_u2_slow,
                gram_u2_excit=gram_u2_excit,
            )
            if (abs_ti >= t0) and (local_ti in ref_set):
                ps_t, gr_t = policy._assemble_pair_and_gram_features(
                    pair_fast,
                    u2_fast,
                    y2_fast,
                    pair_slow,
                    u2_slow,
                    y2_slow,
                    pair_excit,
                    u2_excit,
                    y2_excit,
                    excit_count,
                    gram_fast,
                    gram_slow,
                    gram_excit,
                    gram_u2_fast,
                    gram_u2_slow,
                    gram_u2_excit,
                    obs_seq_b.cv_mask[:, abs_ti].float(),
                    obs_seq_b.mv_mask[:, abs_ti].float(),
                )
                ps_list.append(ps_t)
                gr_list.append(gr_t)

    if ps_list:
        ps_out = torch.stack(ps_list, dim=1)
        gr_out = torch.stack(gr_list, dim=1)
    else:
        ps_out = torch.empty((b, 0, c, m, _PAIR_STAT_DIM), device=dev, dtype=torch.float32)
        gr_out = torch.empty((b, 0, m, m, _GRAM_RAW_DIM), device=dev, dtype=torch.float32)

    end_boundary = PairGramBoundaryState(
        t_offset=t1,
        state_tick=boundary.state_tick + span_len,
        has_ctx=True if span_len > 0 else boundary.has_ctx,
        du_ring=du_ring_end,
        pair_fast=pair_fast,
        u2_fast=u2_fast,
        y2_fast=y2_fast,
        pair_slow=pair_slow,
        u2_slow=u2_slow,
        y2_slow=y2_slow,
        pair_excit=pair_excit,
        u2_excit=u2_excit,
        y2_excit=y2_excit,
        excit_count=excit_count,
        gram_fast=gram_fast,
        gram_slow=gram_slow,
        gram_excit=gram_excit,
        gram_u2_fast=gram_u2_fast,
        gram_u2_slow=gram_u2_slow,
        gram_u2_excit=gram_u2_excit,
    )
    return ps_out, gr_out, end_boundary


@torch.no_grad()
def _stream_learned_pair_from_boundary(
    policy: M5Policy,
    obs_seq_b: ObsV2Step,
    boundary: LearnedPairBoundaryState,
    t0: int,
    t1: int,
) -> tuple[torch.Tensor, torch.Tensor, LearnedPairBoundaryState]:
    """Exact FP32 streaming recompute of `(pair_summary, gram_raw)` over `[t0, t1)` for `learned_gated`."""
    if policy.pair_mem is None:
        raise ValueError("_stream_learned_pair_from_boundary requires pair_mem_mode='learned_gated'")
    b0_t = boundary.t_offset
    if b0_t > t0:
        raise ValueError(f"Boundary t_offset={b0_t} exceeds chunk start t0={t0}")
    dev = obs_seq_b.cv_feat.device
    span_len = t1 - b0_t
    ac_type = _autocast_device_type(dev)
    all_local_refs = _refresh_ticks_for_span(boundary.state_tick, boundary.has_ctx, span_len, policy.cfg.refresh)
    wanted_local_refs = [lti for lti in all_local_refs if (b0_t + lti) >= t0]
    lp_in = boundary.state.to(device=dev, dtype=torch.float32)

    with torch.autocast(ac_type, enabled=False):
        ps_out, gr_out, lp_end = policy.pair_mem.forward_sequence(
            obs_seq_b.dy_innov[:, b0_t:t1],
            obs_seq_b.d2y_innov[:, b0_t:t1],
            obs_seq_b.du_innov[:, b0_t:t1],
            obs_seq_b.cv_mask[:, b0_t:t1],
            obs_seq_b.mv_mask[:, b0_t:t1],
            lp_in,
            wanted_local_refs,
        )

    end_boundary = LearnedPairBoundaryState(
        t_offset=t1,
        state_tick=boundary.state_tick + span_len,
        has_ctx=True if span_len > 0 else boundary.has_ctx,
        state=lp_end.detach().to(dtype=torch.float32).clone(),
    )
    return ps_out, gr_out, end_boundary


BoundaryState = Union[PairGramBoundaryState, LearnedPairBoundaryState]


@dataclass
class RefreshStatsCache:
    """Zero-bloat, policy-bound refresh pair/gram cache supporting `fp32`, `bf16`, and `recompute` across all 4 modes.

    Guarantees:
      1. Exact continuation parity: carries terminal pair/gram state snapshots so running 32 steps
         WITH cache and immediately continuing 32 steps WITHOUT cache matches raw 64 steps to `< 1e-5` FP32
         across all 4 `(temporal_mode x pair_mem_mode)` combos (unless `cache_only_noncontinuable=True`,
         which explicitly marks returned `M5State.pair_state_stale=True` and raises on uncached continuation).
      2. Parameter-dependent cache isolation: records exact `PolicyCacheFingerprint` at build time:
         - `fixed_stats`: `parameter_dependent=False` (safe to share across online/EMA policies).
         - `learned_gated`: `parameter_dependent=True` (verifies policy identity, EMA tag, and exact
           `pair_mem` weight digest on consumption — raising `ValueError` on any mismatch or weight change!).
    """

    policy: RefreshCachePolicy
    ref_ticks: tuple[int, ...]
    ref_pair_stats: Optional[torch.Tensor] = None
    ref_gram_raw: Optional[torch.Tensor] = None
    boundaries: dict[int, BoundaryState] = field(default_factory=dict)
    end_states: dict[int, BoundaryState] = field(default_factory=dict)
    time_chunk: Optional[int] = None
    fingerprint: Optional[PolicyCacheFingerprint] = None
    parameter_dependent: bool = False
    init_tick: Optional[int] = None
    init_has_ctx: Optional[bool] = None
    seq_len: Optional[int] = None
    cache_only_noncontinuable: bool = False

    def memory_bytes(self, *, include_end_states: bool = False) -> int:
        total = 0
        if self.ref_pair_stats is not None:
            total += int(self.ref_pair_stats.numel()) * int(self.ref_pair_stats.element_size())
        if self.ref_gram_raw is not None:
            total += int(self.ref_gram_raw.numel()) * int(self.ref_gram_raw.element_size())
        for b_st in self.boundaries.values():
            total += b_st.memory_bytes()
        if include_end_states:
            for k, e_st in self.end_states.items():
                if k not in self.boundaries:
                    total += e_st.memory_bytes()
        return total

    def total_memory_bytes(self) -> int:
        return self.memory_bytes(include_end_states=True)

    def memory_mib(self, *, include_end_states: bool = False) -> float:
        return self.memory_bytes(include_end_states=include_end_states) / (1024.0 ** 2)

    def verify_policy(self, policy: Any, *, ema_tag: Optional[str] = None) -> None:
        if self.fingerprint is not None:
            self.fingerprint.verify_compatible(policy, ema_tag=ema_tag)
        elif self.parameter_dependent:
            raise ValueError("Parameter-dependent RefreshStatsCache is missing a PolicyCacheFingerprint")

    def matches_policy(self, policy: Any, *, ema_tag: Optional[str] = None) -> bool:
        try:
            self.verify_policy(policy, ema_tag=ema_tag)
            return True
        except ValueError:
            return False

    @classmethod
    def from_rollout_tensors(
        cls,
        *,
        policy_mode: RefreshCachePolicy,
        ref_ticks: Sequence[int],
        ref_pair_stats: Optional[torch.Tensor] = None,
        ref_gram_raw: Optional[torch.Tensor] = None,
        boundaries: Optional[Mapping[int, BoundaryState]] = None,
        end_states: Optional[Mapping[int, BoundaryState]] = None,
        time_chunk: Optional[int] = None,
        fingerprint: Optional[PolicyCacheFingerprint] = None,
        init_tick: Optional[int] = None,
        init_has_ctx: Optional[bool] = None,
        seq_len: Optional[int] = None,
        cache_only_noncontinuable: bool = False,
    ) -> RefreshStatsCache:
        if policy_mode not in _VALID_CACHE_POLICIES:
            raise ValueError(f"Unsupported policy_mode={policy_mode!r}; expected one of {_VALID_CACHE_POLICIES}")
        rt = tuple(int(x) for x in ref_ticks)
        param_dep = bool(fingerprint.parameter_dependent) if fingerprint is not None else False
        end_map = {} if cache_only_noncontinuable else {int(k): v for k, v in (end_states or {}).items()}
        if policy_mode == "fp32":
            if ref_pair_stats is None or ref_gram_raw is None:
                raise ValueError("fp32 cache requires ref_pair_stats and ref_gram_raw")
            return cls(
                policy="fp32",
                ref_ticks=rt,
                ref_pair_stats=ref_pair_stats.detach().to(dtype=torch.float32).contiguous(),
                ref_gram_raw=ref_gram_raw.detach().to(dtype=torch.float32).contiguous(),
                boundaries={},
                end_states=end_map,
                time_chunk=time_chunk,
                fingerprint=fingerprint,
                parameter_dependent=param_dep,
                init_tick=init_tick,
                init_has_ctx=init_has_ctx,
                seq_len=seq_len,
                cache_only_noncontinuable=bool(cache_only_noncontinuable),
            )
        if policy_mode == "bf16":
            if ref_pair_stats is None or ref_gram_raw is None:
                raise ValueError("bf16 cache requires ref_pair_stats and ref_gram_raw")
            return cls(
                policy="bf16",
                ref_ticks=rt,
                ref_pair_stats=ref_pair_stats.detach().to(dtype=torch.bfloat16).contiguous(),
                ref_gram_raw=ref_gram_raw.detach().to(dtype=torch.bfloat16).contiguous(),
                boundaries={},
                end_states=end_map,
                time_chunk=time_chunk,
                fingerprint=fingerprint,
                parameter_dependent=param_dep,
                init_tick=init_tick,
                init_has_ctx=init_has_ctx,
                seq_len=seq_len,
                cache_only_noncontinuable=bool(cache_only_noncontinuable),
            )
        if not boundaries:
            raise ValueError("recompute cache requires at least one boundary state (e.g. at t=0)")
        b_map = {int(k): v for k, v in boundaries.items()}
        return cls(
            policy="recompute",
            ref_ticks=rt,
            ref_pair_stats=None,
            ref_gram_raw=None,
            boundaries=b_map,
            end_states=end_map,
            time_chunk=time_chunk,
            fingerprint=fingerprint,
            parameter_dependent=param_dep,
            init_tick=init_tick,
            init_has_ctx=init_has_ctx,
            seq_len=seq_len,
            cache_only_noncontinuable=bool(cache_only_noncontinuable),
        )

    @classmethod
    @torch.no_grad()
    def build_from_sequence(
        cls,
        policy: M5Policy,
        obs_seq: ObsV2Step,
        init_state: Optional[M5State] = None,
        *,
        policy_mode: RefreshCachePolicy = "fp32",
        time_chunk: int = 128,
        ema_tag: Optional[str] = None,
        cache_only_noncontinuable: bool = False,
    ) -> RefreshStatsCache:
        """Build a policy-bound `RefreshStatsCache` from `(obs_seq, init_state)` under `fp32 | bf16 | recompute`.

        Supports BOTH `pair_mem_mode == 'fixed_stats'` (`parameter_dependent=False`) AND
        `pair_mem_mode == 'learned_gated'` (`parameter_dependent=True`).
        """
        if policy_mode not in _VALID_CACHE_POLICIES:
            raise ValueError(f"Unsupported policy_mode={policy_mode!r}; expected one of {_VALID_CACHE_POLICIES}")
        b, t_len, c, _ = obs_seq.cv_feat.shape
        m = obs_seq.mv_feat.shape[2]
        dev = obs_seq.cv_feat.device
        st0 = policy.init_state(b, c, m, device=dev) if init_state is None else init_state
        st0.validate_for_config(policy.cfg, batch=b, nc=c, nm=m)
        if st0.pair_state_stale:
            raise RuntimeError("Cannot build RefreshStatsCache from a stale M5State (pair_state_stale=True)")

        fp = policy_cache_fingerprint(policy, ema_tag=ema_tag)
        is_learned = policy.cfg.pair_mem_mode == "learned_gated"
        stat_dim = LEARNED_PAIR_SUMMARY_DIM if is_learned else _PAIR_STAT_DIM
        ref_ticks = tuple(_refresh_ticks_for_span(st0.tick, st0.has_ctx, t_len, policy.cfg.refresh))
        eff_tc = max(1, min(t_len, int(time_chunk))) if t_len > 0 else 1

        cur_b: BoundaryState = (
            LearnedPairBoundaryState.from_m5_state(st0, t_offset=0)
            if is_learned
            else PairGramBoundaryState.from_m5_state(st0, t_offset=0)
        )

        if policy_mode == "recompute":
            boundaries: dict[int, BoundaryState] = {0: cur_b}
            end_states: dict[int, BoundaryState] = {} if cache_only_noncontinuable else {0: cur_b}
            for t0 in range(0, t_len, eff_tc):
                t1 = min(t_len, t0 + eff_tc)
                if is_learned:
                    assert isinstance(cur_b, LearnedPairBoundaryState)
                    _, _, cur_b = _stream_learned_pair_from_boundary(policy, obs_seq, cur_b, t0, t1)
                else:
                    assert isinstance(cur_b, PairGramBoundaryState)
                    _, _, cur_b = _stream_pair_gram_from_boundary(policy, obs_seq, cur_b, t0, t1)
                if not cache_only_noncontinuable:
                    end_states[t1] = cur_b
                if t1 < t_len:
                    boundaries[t1] = cur_b
            return cls(
                policy="recompute",
                ref_ticks=ref_ticks,
                ref_pair_stats=None,
                ref_gram_raw=None,
                boundaries=boundaries,
                end_states=end_states,
                time_chunk=eff_tc,
                fingerprint=fp,
                parameter_dependent=fp.parameter_dependent,
                init_tick=int(st0.tick),
                init_has_ctx=bool(st0.has_ctx),
                seq_len=int(t_len),
                cache_only_noncontinuable=bool(cache_only_noncontinuable),
            )

        target_dt = torch.float32 if policy_mode == "fp32" else torch.bfloat16
        ps_chunks: list[torch.Tensor] = []
        gr_chunks: list[torch.Tensor] = []
        end_states_mat: dict[int, BoundaryState] = {} if cache_only_noncontinuable else {0: cur_b}
        for t0 in range(0, t_len, eff_tc):
            t1 = min(t_len, t0 + eff_tc)
            if is_learned:
                assert isinstance(cur_b, LearnedPairBoundaryState)
                ps_c, gr_c, cur_b = _stream_learned_pair_from_boundary(policy, obs_seq, cur_b, t0, t1)
            else:
                assert isinstance(cur_b, PairGramBoundaryState)
                ps_c, gr_c, cur_b = _stream_pair_gram_from_boundary(policy, obs_seq, cur_b, t0, t1)
            if not cache_only_noncontinuable:
                end_states_mat[t1] = cur_b
            if ps_c.shape[1] > 0:
                ps_chunks.append(ps_c.to(dtype=target_dt))
                gr_chunks.append(gr_c.to(dtype=target_dt))
        if ps_chunks:
            ps_all = torch.cat(ps_chunks, dim=1).contiguous()
            gr_all = torch.cat(gr_chunks, dim=1).contiguous()
        else:
            ps_all = torch.empty((b, 0, c, m, stat_dim), device=dev, dtype=target_dt)
            gr_all = torch.empty((b, 0, m, m, _GRAM_RAW_DIM), device=dev, dtype=target_dt)
        return cls(
            policy=policy_mode,
            ref_ticks=ref_ticks,
            ref_pair_stats=ps_all,
            ref_gram_raw=gr_all,
            boundaries={},
            end_states=end_states_mat,
            time_chunk=eff_tc,
            fingerprint=fp,
            parameter_dependent=fp.parameter_dependent,
            init_tick=int(st0.tick),
            init_has_ctx=bool(st0.has_ctx),
            seq_len=int(t_len),
            cache_only_noncontinuable=bool(cache_only_noncontinuable),
        )

    def _resolve_terminal_state(
        self,
        *,
        policy: M5Policy,
        obs_seq: ObsV2Step,
        b_sl: slice,
        t1: int,
    ) -> Optional[BoundaryState]:
        if self.cache_only_noncontinuable:
            return None
        if t1 in self.end_states:
            return self.end_states[t1].slice_batch(b_sl)
        if t1 in self.boundaries:
            return self.boundaries[t1].slice_batch(b_sl)
        # Fallback for unaligned chunk end `t1`: advance strictly from nearest snapshot `bk <= t1`
        pool: dict[int, BoundaryState] = {}
        pool.update(self.boundaries)
        pool.update(self.end_states)
        cand = [k for k in pool.keys() if k <= t1]
        if not cand:
            return None
        bk = max(cand)
        b_st = pool[bk].slice_batch(b_sl)
        if bk == t1:
            return b_st
        obs_b = ObsV2Step(**{k: getattr(obs_seq, k)[b_sl] for k in obs_seq.__dataclass_fields__})
        if isinstance(b_st, LearnedPairBoundaryState):
            _, _, end_b = _stream_learned_pair_from_boundary(policy, obs_b, b_st, t1, t1)
            return end_b
        _, _, end_b_fix = _stream_pair_gram_from_boundary(policy, obs_b, b_st, t1, t1)
        return end_b_fix

    def get_chunk(
        self,
        *,
        policy: M5Policy,
        obs_seq: ObsV2Step,
        b_sl: slice,
        t0: int,
        t1: int,
        as_fp32: bool = True,
        ema_tag: Optional[str] = None,
    ) -> CachedRefreshChunk:
        """Retrieve policy-verified `CachedRefreshChunk` `(pair_stats, gram_raw)` + exact terminal state for `[b_sl, t0:t1)`."""
        self.verify_policy(policy, ema_tag=ema_tag)
        chunk_ref_ticks = tuple(rt for rt in self.ref_ticks if t0 <= rt < t1)

        if self.policy in ("fp32", "bf16"):
            assert self.ref_pair_stats is not None and self.ref_gram_raw is not None
            r_sel = [idx for idx, rt in enumerate(self.ref_ticks) if t0 <= rt < t1]
            if not r_sel:
                ps = self.ref_pair_stats[b_sl, 0:0]
                gr = self.ref_gram_raw[b_sl, 0:0]
            else:
                r0, r1 = r_sel[0], r_sel[-1] + 1
                ps = self.ref_pair_stats[b_sl, r0:r1]
                gr = self.ref_gram_raw[b_sl, r0:r1]
            if as_fp32:
                ps, gr = ps.float(), gr.float()
            term_st = self._resolve_terminal_state(policy=policy, obs_seq=obs_seq, b_sl=b_sl, t1=t1)
            return CachedRefreshChunk(
                ps,
                gr,
                terminal_pair_state=term_st,
                fingerprint=self.fingerprint,
                ref_ticks=chunk_ref_ticks,
                chunk_span=(t0, t1),
                cache_only_noncontinuable=self.cache_only_noncontinuable,
            )

        # Recompute strictly inside `[b_sl, t0:t1]` starting from the nearest boundary <= t0
        cand_keys = [k for k in self.boundaries.keys() if k <= t0]
        if not cand_keys:
            raise KeyError(f"No boundary state <= t0={t0} found in recompute cache (have {sorted(self.boundaries)})")
        bk = max(cand_keys)
        b_state = self.boundaries[bk].slice_batch(b_sl)
        obs_b = ObsV2Step(**{k: getattr(obs_seq, k)[b_sl] for k in obs_seq.__dataclass_fields__})
        if isinstance(b_state, LearnedPairBoundaryState):
            ps, gr, end_b_lp = _stream_learned_pair_from_boundary(policy, obs_b, b_state, t0, t1)
            term_rec: Optional[BoundaryState] = None if self.cache_only_noncontinuable else end_b_lp
        else:
            ps, gr, end_b_fix = _stream_pair_gram_from_boundary(policy, obs_b, b_state, t0, t1)
            term_rec = None if self.cache_only_noncontinuable else end_b_fix
        return CachedRefreshChunk(
            ps,
            gr,
            terminal_pair_state=term_rec,
            fingerprint=self.fingerprint,
            ref_ticks=chunk_ref_ticks,
            chunk_span=(t0, t1),
            cache_only_noncontinuable=self.cache_only_noncontinuable,
        )


# ==============================================================================
# 2B. Edge-Chunked / Tiled Dense `AxialPairMix` & `edge_mlp` / `edge_encoder`
# ==============================================================================
def chunked_edge_mlp(
    edge_mlp: nn.Module,
    x_or_parts: Union[torch.Tensor, Sequence[torch.Tensor]],
    *,
    c_tile: int = 32,
    checkpoint_tiles: bool = False,
) -> torch.Tensor:
    """Compute `edge_mlp` over `(B, C, M, D_in)` in `C`-row tiles with exact `< 1e-6` fwd/grad parity.

    Accepts either:
      - a single tensor `x` of shape `(B, C, M, D_in)`, OR
      - a sequence of tensors broadcastable along `C` (either `(B, C, M, d_i)` or `(B, 1, M, d_i)`),
        avoiding materializing the full `(B, C, M, sum d_i)` concatenation tensor across all `C` rows!
    """
    if isinstance(x_or_parts, torch.Tensor):
        parts: tuple[torch.Tensor, ...] = (x_or_parts,)
    else:
        parts = tuple(x_or_parts)
        if not parts:
            raise ValueError("x_or_parts must be non-empty")

    c = max(int(p.shape[1]) for p in parts)
    tile = max(1, int(c_tile))
    use_ckpt = bool(checkpoint_tiles and torch.is_grad_enabled())

    if tile >= c and not use_ckpt:
        cat_in = parts[0] if len(parts) == 1 else torch.cat(
            [p.expand(-1, c, -1, -1) if p.shape[1] == 1 else p for p in parts], dim=-1
        )
        return edge_mlp(cat_in).float()

    def _run_tile(*tile_parts: torch.Tensor) -> torch.Tensor:
        ct = max(int(p.shape[1]) for p in tile_parts)
        if len(tile_parts) == 1:
            inp = tile_parts[0]
        else:
            inp = torch.cat(
                [p.expand(-1, ct, -1, -1) if p.shape[1] == 1 else p for p in tile_parts], dim=-1
            )
        return edge_mlp(inp).float()

    out_tiles: list[torch.Tensor] = []
    for c0 in range(0, c, tile):
        c1 = min(c, c0 + tile)
        t_parts = tuple(p if p.shape[1] == 1 else p[:, c0:c1] for p in parts)
        if use_ckpt:
            out_t = checkpoint(_run_tile, *t_parts, use_reentrant=False)
        else:
            out_t = _run_tile(*t_parts)
        out_tiles.append(out_t)
    return out_tiles[0] if len(out_tiles) == 1 else torch.cat(out_tiles, dim=1)


def chunked_edge_encoder(
    policy: M5Policy,
    hc: torch.Tensor,
    hm: torch.Tensor,
    pair_stats: torch.Tensor,
    z_gram: torch.Tensor,
    prior: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    *,
    c_tile: int = 32,
    checkpoint_tiles: bool = False,
) -> torch.Tensor:
    """Exact `C`-row tiled edge initializer matching `_compute_slow_context_impl` lines 1762-1788.

    Eliminates full-`C` materialization of `LagPoolEncoder`'s `(B, C, M, 15, d_edge)` activation
    and `edge_mlp`'s `(B, C, M, 5*d_edge + 3)` concat, cutting peak VRAM by `C / c_tile` (`~6x` on C=200)!
    """
    b, c, _ = hc.shape
    m = hm.shape[1]
    cm_f = cv_mask.float()
    mm_f = mv_mask.float()
    ac_type = _autocast_device_type(hc.device)
    gram_mv_sum = (z_gram * mm_f[:, None, :, None]).sum(dim=2) / mm_f.sum(dim=1, keepdim=True).clamp_min(1.0)[:, :, None]

    # Exact FP32 per-channel projections matching `M5Policy._compute_slow_context_impl`
    if policy.edge_cv_proj[0].weight.dtype == torch.float32:
        with torch.autocast(ac_type, enabled=False):
            ec_c = policy.edge_cv_proj(hc)           # (B, C, d_edge)
            em_m = policy.edge_mv_proj(hm)           # (B, M, d_edge)
            eg_m = policy.edge_gram_proj(gram_mv_sum)  # (B, M, d_edge)
    else:
        wdt = policy.edge_cv_proj[0].weight.dtype
        ec_c = policy.edge_cv_proj(hc.to(wdt)).float()
        em_m = policy.edge_mv_proj(hm.to(wdt)).float()
        eg_m = policy.edge_gram_proj(gram_mv_sum.to(wdt)).float()

    em_1 = em_m[:, None, :, :]  # (B, 1, M, d_edge)
    eg_1 = eg_m[:, None, :, :]  # (B, 1, M, d_edge)
    tile = max(1, int(c_tile))
    use_ckpt = bool(checkpoint_tiles and torch.is_grad_enabled())

    def _edge_init_tile(
        ec_t: torch.Tensor,
        em_b: torch.Tensor,
        eg_b: torch.Tensor,
        ps_t: torch.Tensor,
        pr_t: torch.Tensor,
        cm_t: torch.Tensor,
        mm_b: torch.Tensor,
    ) -> torch.Tensor:
        ct = ec_t.shape[1]
        ec_exp = ec_t[:, :, None, :].expand(b, ct, m, policy.d_edge)
        em_exp = em_b.expand(b, ct, m, policy.d_edge)
        eg_exp = eg_b.expand(b, ct, m, policy.d_edge)
        ps_f = ps_t.float()
        pr_f = pr_t.float()
        if policy.cfg.pair_mem_mode == "learned_gated":
            assert policy.edge_learned_pool is not None
            el_t = policy.edge_learned_pool(ps_f)
        else:
            assert policy.edge_lag_pool is not None
            el_t = policy.edge_lag_pool(ps_f.view(b, ct, m, N_LAG_BINS, LagPoolEncoder.BIN_FEAT_DIM))
        ep_t = policy.edge_pair_proj(ps_f).float()
        e_t = (
            policy.edge_mlp(torch.cat((ec_exp, em_exp, el_t, ep_t, eg_exp, pr_f), dim=-1)).float()
            + el_t
            + policy.prior_skip(pr_f).float()
            + policy.pair_skip(ps_f).float()
        )
        pm_t = (cm_t[:, :, None] * mm_b[:, None, :])[..., None]
        return e_t * pm_t

    out_tiles: list[torch.Tensor] = []
    for c0 in range(0, c, tile):
        c1 = min(c, c0 + tile)
        args = (
            ec_c[:, c0:c1],
            em_1,
            eg_1,
            pair_stats[:, c0:c1],
            prior[:, c0:c1],
            cm_f[:, c0:c1],
            mm_f,
        )
        if use_ckpt:
            out_tiles.append(checkpoint(_edge_init_tile, *args, use_reentrant=False))
        else:
            out_tiles.append(_edge_init_tile(*args))
    return out_tiles[0] if len(out_tiles) == 1 else torch.cat(out_tiles, dim=1)


def chunked_axial_pair_mix(
    block: AxialPairMix,
    e: torch.Tensor,
    z_gram: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    *,
    c_tile: int = 32,
    checkpoint_tiles: bool = False,
) -> torch.Tensor:
    """Exact `C`-row tiled execution of `AxialPairMix` with `< 1e-6` forward & backward gradient parity.

    Tiles row attention, column-value reduction, `mlp` (`12*d^2`), MV-Gram contraction, and
    `gram_mlp` (`8*d^2`) in `C`-row blocks of size `c_tile` while keeping 100% dense exact attention!
    When `checkpoint_tiles=True` during training (`torch.is_grad_enabled()`), per-tile intermediates
    (`5*d_edge`, `3*d_edge`, `2*d_edge`) are freed immediately after each tile, cutting peak
    activation memory on `200x80` by `3x-6x`.
    """
    b, c, m, de = e.shape
    tile = max(1, int(c_tile))
    use_ckpt = bool(checkpoint_tiles and torch.is_grad_enabled())
    if tile >= c and not use_ckpt:
        return block(e, z_gram, cv_mask, mv_mask)

    h_cnt, dh = block.heads, block.dh
    cm_f = cv_mask.float()
    mm_f = mv_mask.float()
    mm_ok = (mm_f > 0.5)[:, None, :, None]  # (B, 1, M, 1)
    n_m = mm_f.sum(dim=-1).clamp_min(1.0)
    s_row = 1.0 + F.softplus(block.logn_row.float()) * torch.log(n_m)[:, None, None, None]
    n_c = cm_f.sum(dim=-1).clamp_min(1.0)
    s_col = 1.0 + F.softplus(block.logn_col.float()) * torch.log(n_c)[:, None, None, None]

    # Pass 1: Compact column attention logits `(B, C, M, H)` across `C`-tiles
    def _col_logit_tile(e_t: torch.Tensor, cm_t: torch.Tensor, mm_b: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        pm_t = (cm_t[:, :, None] * mm_b[:, None, :])[..., None]
        en_t = block.norm(e_t.float()) * pm_t
        cm_ok_t = (cm_t > 0.5)[:, :, None, None]
        return (_linear_fp32(block.col_att, en_t) * sc).masked_fill(~cm_ok_t, -1e4)

    e_col_tiles: list[torch.Tensor] = []
    for c0 in range(0, c, tile):
        c1 = min(c, c0 + tile)
        if use_ckpt:
            e_col_tiles.append(checkpoint(_col_logit_tile, e[:, c0:c1], cm_f[:, c0:c1], mm_f, s_col, use_reentrant=False))
        else:
            e_col_tiles.append(_col_logit_tile(e[:, c0:c1], cm_f[:, c0:c1], mm_f, s_col))
    e_col = e_col_tiles[0] if len(e_col_tiles) == 1 else torch.cat(e_col_tiles, dim=1)
    w_col = torch.softmax(e_col, dim=1) * cm_f[:, :, None, None]  # (B, C, M, H)

    # Pass 2: Tiled column-value reduction -> compact `ctx_col_1: (B, 1, M, d_edge)`
    def _col_val_tile(e_t: torch.Tensor, cm_t: torch.Tensor, mm_b: torch.Tensor, wc_t: torch.Tensor) -> torch.Tensor:
        ct = e_t.shape[1]
        pm_t = (cm_t[:, :, None] * mm_b[:, None, :])[..., None]
        en_t = block.norm(e_t.float()) * pm_t
        v_col_t = block.col_val(en_t).float().view(b, ct, m, h_cnt, dh)
        return (v_col_t * wc_t.unsqueeze(-1)).sum(dim=1)  # (B, M, H, dh)

    ctx_col_acc: Optional[torch.Tensor] = None
    for c0 in range(0, c, tile):
        c1 = min(c, c0 + tile)
        if use_ckpt:
            part = checkpoint(_col_val_tile, e[:, c0:c1], cm_f[:, c0:c1], mm_f, w_col[:, c0:c1], use_reentrant=False)
        else:
            part = _col_val_tile(e[:, c0:c1], cm_f[:, c0:c1], mm_f, w_col[:, c0:c1])
        ctx_col_acc = part if ctx_col_acc is None else (ctx_col_acc + part)
    assert ctx_col_acc is not None
    ctx_col_1 = ctx_col_acc.reshape(b, 1, m, de)

    # Global MV-Gram attention weights `(B, M, M, H)` (independent of C)
    e_g = _linear_fp32(block.gram_att, z_gram).masked_fill(~mm_ok, -1e4)
    w_g = torch.softmax(e_g, dim=2) * mm_f[:, None, :, None]

    # Pass 3: Tiled Row-Attn + Edge MLP (`12d^2`) + MV-Gram Contraction + Gram MLP (`8d^2`)
    def _row_and_gram_tile(
        e_t: torch.Tensor,
        cm_t: torch.Tensor,
        mm_b: torch.Tensor,
        sr: torch.Tensor,
        cc_1: torch.Tensor,
        wg: torch.Tensor,
    ) -> torch.Tensor:
        ct = e_t.shape[1]
        pm_t = (cm_t[:, :, None] * mm_b[:, None, :])[..., None]
        ef_t = e_t.float()
        en_t = block.norm(ef_t) * pm_t
        mm_ok_t = (mm_b > 0.5)[:, None, :, None]

        # Row attention across MVs per CV
        e_row_t = (_linear_fp32(block.row_att, en_t) * sr).masked_fill(~mm_ok_t, -1e4)
        w_row_t = torch.softmax(e_row_t, dim=2) * mm_b[:, None, :, None]
        v_row_t = block.row_val(en_t).float().view(b, ct, m, h_cnt, dh)
        ctx_row_t = (v_row_t * w_row_t.unsqueeze(-1)).sum(dim=2).reshape(b, ct, 1, de).expand(b, ct, m, de)
        ctx_col_t = cc_1.expand(b, ct, m, de)

        upd_t = block.mlp(
            torch.cat((en_t, ctx_row_t, ctx_col_t, en_t * ctx_row_t, en_t * ctx_col_t), dim=-1)
        ).float()

        # MV-Gram decorrelation branch
        v_g_t = block.gram_val(en_t).float().view(b, ct, m, h_cnt, dh)
        ctx_g_t = torch.einsum("bclhd,bjlh->bcjhd", v_g_t, wg).reshape(b, ct, m, de)
        upd_t = upd_t + block.gram_mlp(torch.cat((en_t, ctx_g_t, en_t * ctx_g_t), dim=-1)).float()
        return (ef_t + upd_t) * pm_t

    out_tiles: list[torch.Tensor] = []
    for c0 in range(0, c, tile):
        c1 = min(c, c0 + tile)
        if use_ckpt:
            out_t = checkpoint(
                _row_and_gram_tile,
                e[:, c0:c1],
                cm_f[:, c0:c1],
                mm_f,
                s_row,
                ctx_col_1,
                w_g,
                use_reentrant=False,
            )
        else:
            out_t = _row_and_gram_tile(e[:, c0:c1], cm_f[:, c0:c1], mm_f, s_row, ctx_col_1, w_g)
        out_tiles.append(out_t)
    return out_tiles[0] if len(out_tiles) == 1 else torch.cat(out_tiles, dim=1)


def compute_tiled_slow_context(
    policy: M5Policy,
    h_cv: torch.Tensor,
    h_mv: torch.Tensor,
    pair_stats: torch.Tensor,
    gram_raw: torch.Tensor,
    prior: torch.Tensor,
    dt: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    hist_window: Optional[torch.Tensor],
    *,
    c_tile: int = 32,
    checkpoint_tiles: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in `C`-row tiled slow context matching `M5Policy._compute_slow_context_impl` to `< 1e-6`."""
    b, c, _ = h_cv.shape
    m = h_mv.shape[1]
    n = c + m
    use_ckpt = bool(policy.cfg.grad_ckpt and policy.training and torch.is_grad_enabled())
    tile_ckpt = bool(torch.is_grad_enabled()) if checkpoint_tiles is None else bool(checkpoint_tiles)
    max_sdpa = max(1, int(_SDPA_MAX_BATCH))

    # 1. Optional 128-tick patched Temporal + Spatial Transformer (identical to core_v5)
    if policy.cfg.use_temporal_transformer and hist_window is not None and policy.temp_patch is not None:
        assert (
            policy.temp_pos is not None
            and policy.temp_norm is not None
            and policy.space_norm is not None
            and policy.ctx_out is not None
        )
        p_len = policy.cfg.patch
        n_patches = policy.cfg.window // p_len
        bn = b * n
        patches = hist_window.reshape(bn, n_patches, p_len * _HIST_TOKEN_DIM)
        add = torch.cat(
            (policy.role_emb[0].float().expand(b, c, -1), policy.role_emb[1].float().expand(b, m, -1)),
            dim=1,
        )
        log_dt = torch.log(dt.reshape(b, 1).float().clamp_min(1e-4))
        add_flat = (add + _linear_fp32(policy.clock_emb, log_dt)[:, None, :]).reshape(bn, 1, policy.d_ch)
        t_pos = policy.temp_pos.float()

        if bn <= max_sdpa:
            x_t = policy.temp_patch(patches).float() + t_pos + add_flat
            for blk in policy.temp_blocks:
                x_t = checkpoint(blk, x_t, use_reentrant=False) if use_ckpt else blk(x_t)
            x_s = policy.temp_norm(x_t[:, -1]).reshape(b, n, policy.d_ch)
        else:
            t_chunks: list[torch.Tensor] = []
            for s0 in range(0, bn, max_sdpa):
                s1 = min(bn, s0 + max_sdpa)
                x_c = policy.temp_patch(patches[s0:s1]).float() + t_pos + add_flat[s0:s1]
                for blk in policy.temp_blocks:
                    x_c = checkpoint(blk, x_c, use_reentrant=False) if use_ckpt else blk(x_c)
                t_chunks.append(policy.temp_norm(x_c[:, -1]))
            x_s = torch.cat(t_chunks, dim=0).reshape(b, n, policy.d_ch)

        full_mask = torch.cat((cv_mask.float(), mv_mask.float()), dim=1)
        key_ok = (full_mask > 0.5)[:, None, None, :]
        eye = torch.eye(n, device=x_s.device, dtype=torch.bool)[None, None, :, :]
        sp_mask = torch.where(key_ok | eye, 0.0, -1e4).to(x_s.dtype)
        sp_heads = policy.space_blocks[0].heads if len(policy.space_blocks) > 0 else 1
        sp_step = min(max_sdpa, max(1, (2 * max_sdpa - 1) // max(1, sp_heads)))
        if b <= sp_step:
            for blk in policy.space_blocks:
                if use_ckpt:
                    x_s = checkpoint(blk, x_s, sp_mask, use_reentrant=False)
                else:
                    x_s = blk(x_s, attn_mask=sp_mask)
        else:
            sp_chunks: list[torch.Tensor] = []
            for s0 in range(0, b, sp_step):
                s1 = min(b, s0 + sp_step)
                xc = x_s[s0:s1]
                mc = sp_mask[s0:s1]
                for blk in policy.space_blocks:
                    if use_ckpt:
                        xc = checkpoint(blk, xc, mc, use_reentrant=False)
                    else:
                        xc = blk(xc, attn_mask=mc)
                sp_chunks.append(xc)
            x_s = torch.cat(sp_chunks, dim=0)
        x_ctx = policy.ctx_out(policy.space_norm(x_s)).float() * full_mask[:, :, None]
        ctx_cv = x_ctx[:, :c]
        ctx_mv = x_ctx[:, c:]
    else:
        ctx_cv = torch.zeros_like(h_cv, dtype=torch.float32)
        ctx_mv = torch.zeros_like(h_mv, dtype=torch.float32)

    # 2. Tiled edge initialization (`LagPoolEncoder` + `edge_mlp`)
    hc = h_cv.float() + ctx_cv
    hm = h_mv.float() + ctx_mv
    cm_f = cv_mask.float()
    mm_f = mv_mask.float()
    z_gram = policy.gram_enc(gram_raw.float()).float()
    e = chunked_edge_encoder(
        policy,
        hc,
        hm,
        pair_stats,
        z_gram,
        prior,
        cm_f,
        mm_f,
        c_tile=c_tile,
        checkpoint_tiles=tile_ckpt,
    )

    # 3. Tiled `AxialPairMix` blocks (100% dense exact attention!)
    for ax in policy.axial_blocks:
        e = chunked_axial_pair_mix(
            ax,
            e,
            z_gram,
            cm_f,
            mm_f,
            c_tile=c_tile,
            checkpoint_tiles=tile_ckpt,
        )
    pm = (cm_f[:, :, None] * mm_f[:, None, :])[..., None]
    e = policy.edge_out_norm(e).float() * pm
    return e, ctx_cv, ctx_mv


@contextmanager
def tiled_policy_context(
    policy: M5Policy,
    *,
    c_tile: int = 32,
    checkpoint_tiles: Optional[bool] = None,
) -> Iterator[M5Policy]:
    """Context manager enabling exact `C`-row edge tiling on `policy` without modifying `core_v5.py`."""
    orig_impl = policy._compute_slow_context_impl
    orig_compiled = policy._compiled_fns.pop("slow_context", None)

    def _tiled_impl(
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        pair_stats: torch.Tensor,
        gram_raw: torch.Tensor,
        prior: torch.Tensor,
        dt: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        hist_window: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_tiled_slow_context(
            policy,
            h_cv,
            h_mv,
            pair_stats,
            gram_raw,
            prior,
            dt,
            cv_mask,
            mv_mask,
            hist_window,
            c_tile=c_tile,
            checkpoint_tiles=checkpoint_tiles,
        )

    policy._compute_slow_context_impl = _tiled_impl  # type: ignore[method-assign]
    try:
        yield policy
    finally:
        policy._compute_slow_context_impl = orig_impl  # type: ignore[method-assign]
        if orig_compiled is not None:
            policy._compiled_fns["slow_context"] = orig_compiled


# ==============================================================================
# 2C. Deduplicated Sibling Prehistory & Quiet-Segment Edge Projections
# ==============================================================================
def _expand_m5_state_siblings(st: M5State, groups: int) -> M5State:
    if groups <= 1:
        return st
    return st.repeat_interleave(groups, dim=0)


def deduplicate_refresh_edge_projections(
    policy: M5Policy,
    edge_seg: torch.Tensor,
    *,
    groups: int = 1,
    quiet_atol: float = 1e-6,
) -> tuple[_EdgeReadoutCache, dict[str, Any]]:
    """Precompute `_EdgeReadoutCache` once per unique `(batch, segment)` slice across siblings & quiet spans.

    Avoids redundant `_precompute_edge_cache` GEMMs across:
      1. Identical `G`-sibling groups at the same refresh segment `s` (e.g. `t=0` handover refresh), AND
      2. Consecutive unchanged / quiet refresh segments where `max |edge_seg[b, s] - edge_seg[b, s_prev]| <= quiet_atol`.

    Preserves exact autograd connectivity via `index_select` on the computed unique projections.
    """
    b, s, c, m, d_e = edge_seg.shape
    total_slices = b * s
    if total_slices == 0:
        return policy._precompute_edge_cache(edge_seg), {
            "total_slices": 0,
            "unique_slices": 0,
            "reused_slices": 0,
            "sibling_reused": 0,
            "quiet_reused": 0,
            "savings_frac": 0.0,
        }

    # Build canonical representative mapping over (b, s) under no_grad (pure indexing, preserves grad on gather!)
    g = max(1, int(groups))
    can_group = (g > 1) and (b % g == 0)
    unique_coords: list[tuple[int, int]] = []
    coord_to_uid: dict[tuple[int, int], int] = {}
    gather_idx: list[int] = [0] * total_slices
    sibling_reused = 0
    quiet_reused = 0

    with torch.no_grad():
        e_det = edge_seg.detach()
        for bi in range(b):
            root_b = (bi // g) * g if can_group else bi
            prev_uid: Optional[int] = None
            prev_vec: Optional[torch.Tensor] = None
            for si in range(s):
                flat_pos = bi * s + si
                cur_vec = e_det[bi, si]
                reused_uid: Optional[int] = None

                # 1. Check sibling root reuse first (e.g. shared t=0 handover refresh)
                if can_group and bi != root_b:
                    root_uid = coord_to_uid.get((root_b, si))
                    if root_uid is not None:
                        diff_sib = float((cur_vec - e_det[root_b, si]).abs().max().item())
                        if diff_sib <= quiet_atol:
                            reused_uid = root_uid
                            sibling_reused += 1

                # 2. Check unchanged consecutive quiet segment reuse
                if reused_uid is None and prev_uid is not None and prev_vec is not None:
                    diff_prev = float((cur_vec - prev_vec).abs().max().item())
                    if diff_prev <= quiet_atol:
                        reused_uid = prev_uid
                        quiet_reused += 1

                if reused_uid is None:
                    reused_uid = len(unique_coords)
                    unique_coords.append((bi, si))
                coord_to_uid[(bi, si)] = reused_uid
                gather_idx[flat_pos] = reused_uid
                prev_uid = reused_uid
                prev_vec = cur_vec

    u_cnt = len(unique_coords)
    if u_cnt == total_slices:
        cache = policy._precompute_edge_cache(edge_seg)
        return cache, {
            "total_slices": total_slices,
            "unique_slices": u_cnt,
            "reused_slices": 0,
            "sibling_reused": 0,
            "quiet_reused": 0,
            "savings_frac": 0.0,
        }

    dev = edge_seg.device
    flat_edge = edge_seg.reshape(total_slices, c, m, d_e)
    u_flat_idx = torch.tensor([bi * s + si for (bi, si) in unique_coords], device=dev, dtype=torch.long)
    g_idx = torch.tensor(gather_idx, device=dev, dtype=torch.long)

    # Run _precompute_edge_cache ONLY on unique `(1, U, C, M, d_edge)` slices!
    u_edge = flat_edge.index_select(0, u_flat_idx).unsqueeze(0)
    u_cache = policy._precompute_edge_cache(u_edge)
    expanded_flat: list[torch.Tensor] = []
    for t_u in u_cache.to_flat_tensors():
        # t_u: (1, U, C, M, ...) -> select along dim=1 -> reshape (B, S, C, M, ...)
        t_sel = t_u.squeeze(0).index_select(0, g_idx)
        expanded_flat.append(t_sel.reshape(b, s, *t_u.shape[2:]))

    cache = _EdgeReadoutCache.from_flat_tensors(tuple(expanded_flat), len(policy.refine_steps))
    reused = total_slices - u_cnt
    return cache, {
        "total_slices": total_slices,
        "unique_slices": u_cnt,
        "reused_slices": reused,
        "sibling_reused": sibling_reused,
        "quiet_reused": quiet_reused,
        "savings_frac": float(reused) / float(total_slices),
    }


def deduplicate_sibling_prehistory_cache(
    policy: M5Policy,
    obs_pre_seq: ObsV2Step,
    prior: torch.Tensor,
    dt: torch.Tensor,
    *,
    groups: int = 4,
    init_state: Optional[M5State] = None,
    precompute_edge_proj: bool = True,
    verify_sibling_equality: bool = True,
    sibling_atol: float = 1e-6,
    quiet_atol: float = 1e-6,
) -> tuple[M5State, dict[str, Any]]:
    """Encode shared prehistory ONCE per base unit (`B`) instead of `B * G` redundant sibling forks.

    Also deduplicates refresh-edge projections (`_precompute_edge_cache`) across siblings and quiet
    unchanged refresh segments, attaching `cached_edge_proj` directly onto the returned `M5State`
    so the first post-handover ticks reuse precomputed projections with zero redundant GEMMs!

    If `obs_pre_seq` has batch `B * G` whose siblings are verified identical (`<= sibling_atol`),
    collapses to the `B` unique roots, runs `forward_sequence` ONCE (`G`-fold speedup & VRAM cut),
    and expands the resulting `M5State` + `_EdgeReadoutCache` back to `B * G` with exact parity.
    If siblings differ, safely falls back to full `B * G` encoding without silent corruption.
    """
    ng, t_pre, c, _ = obs_pre_seq.cv_feat.shape
    m = obs_pre_seq.mv_feat.shape[2]
    g = max(1, int(groups))
    can_dedup = (g > 1) and (ng % g == 0)

    if can_dedup and verify_sibling_equality:
        b_base = ng // g
        with torch.no_grad():
            for field_name in ("cv_feat", "mv_feat", "dy_innov", "d2y_innov", "du_innov"):
                t_val = getattr(obs_pre_seq, field_name)
                t_g = t_val.view(b_base, g, *t_val.shape[1:])
                if float((t_g - t_g[:, :1]).abs().max().item()) > sibling_atol:
                    can_dedup = False
                    break
            if can_dedup:
                pr_g = prior.view(b_base, g, *prior.shape[1:])
                if float((pr_g - pr_g[:, :1]).abs().max().item()) > sibling_atol:
                    can_dedup = False

    if can_dedup:
        b_base = ng // g
        root_sl = slice(0, ng, g)
        obs_root = ObsV2Step(**{k: getattr(obs_pre_seq, k)[root_sl] for k in obs_pre_seq.__dataclass_fields__})
        prior_root = prior[root_sl]
        dt_root = dt[root_sl] if (dt.ndim >= 1 and dt.shape[0] == ng) else dt
        st_root_in: Optional[M5State] = None
        if init_state is not None:
            st_root_in = replace(init_state.slice_batch(root_sl), cached_edge_proj=None)

        _, _, end_root, feats_root = policy.forward_sequence(
            obs_root,
            prior_root,
            dt_root,
            init_state=st_root_in,
            return_features=True,
            expand_edge_feat=False,
        )
        quiet_stats: dict[str, Any] = {}
        if precompute_edge_proj:
            edge_seg_root = feats_root["edge_feat_seg"]
            ec_root_all, quiet_stats = deduplicate_refresh_edge_projections(
                policy, edge_seg_root, groups=1, quiet_atol=quiet_atol
            )
            # Attach the final refresh segment's precomputed edge projections to end_root
            last_s = edge_seg_root.shape[1] - 1
            end_root.cached_edge_proj = ec_root_all.slice_segments(slice(last_s, last_s + 1))

        end_expanded = _expand_m5_state_siblings(end_root, g)
        return end_expanded, {
            "deduplicated": True,
            "groups": g,
            "effective_batch_encoded": b_base,
            "full_batch": ng,
            "prehistory_steps": t_pre,
            "compute_reduction_x": float(g),
            "edge_proj_dedup": quiet_stats,
        }

    # Fallback: encode full batch (still applies quiet-segment edge projection dedup)
    _, _, end_full, feats_full = policy.forward_sequence(
        obs_pre_seq,
        prior,
        dt,
        init_state=init_state,
        return_features=True,
        expand_edge_feat=False,
    )
    quiet_stats_full: dict[str, Any] = {}
    if precompute_edge_proj:
        edge_seg_full = feats_full["edge_feat_seg"]
        ec_all, quiet_stats_full = deduplicate_refresh_edge_projections(
            policy, edge_seg_full, groups=g, quiet_atol=quiet_atol
        )
        last_s = edge_seg_full.shape[1] - 1
        end_full.cached_edge_proj = ec_all.slice_segments(slice(last_s, last_s + 1))
    return end_full, {
        "deduplicated": False,
        "groups": g,
        "effective_batch_encoded": ng,
        "full_batch": ng,
        "prehistory_steps": t_pre,
        "compute_reduction_x": 1.0,
        "edge_proj_dedup": quiet_stats_full,
    }


# ==============================================================================
# 3. Three Mandatory Anti-Sparsity-Shortcut Counterexamples & Gate Evaluator
# ==============================================================================
@dataclass(frozen=True)
class AntiSparsityCounterexample:
    """Deterministic physical/MIMO counterexample guarding against unsafe sparsity shortcuts (#584)."""

    name: str
    description: str
    c: int
    m: int
    t: int
    k_true: torch.Tensor             # (C, M) true effective coupling matrix
    prior: torch.Tensor              # (C, M, 3) qualitative prior (possible, signed_dir, dir_known)
    naive_sparse_mask: torch.Tensor  # (C, M) bool mask of naive shortcut that MUST fail
    du_seq: torch.Tensor             # (T, M) realized MV excitation / control increments
    dy_seq: torch.Tensor             # (T, C) true CV response increments
    obs_seq: ObsV2Step               # (1, T, ...) valid ObsV2Step sequence for direct M5Policy audit
    mv_gram_true: torch.Tensor       # (M, M) empirical / true MV-MV co-movement matrix
    area_cv: Optional[torch.Tensor] = None  # (C,) process area IDs (shared_resource_bottleneck)
    area_mv: Optional[torch.Tensor] = None  # (M,) process area IDs (shared_resource_bottleneck)
    meta: dict[str, Any] = field(default_factory=dict)


def _pack_counterexample_obs_v2(
    dy_seq: torch.Tensor,
    du_seq: torch.Tensor,
    *,
    y_seq: Optional[torch.Tensor] = None,
    u_seq: Optional[torch.Tensor] = None,
) -> ObsV2Step:
    """Pack `(T, C)` / `(T, M)` counterexample trajectories into a clean `(1, T, ...)` `ObsV2Step`."""
    t_len, c = dy_seq.shape
    m = du_seq.shape[1]
    dev = dy_seq.device
    dt = torch.float32

    if y_seq is None:
        y_seq = torch.cumsum(dy_seq, dim=0)
    if u_seq is None:
        u_seq = torch.cumsum(du_seq, dim=0).clamp(-1.0, 1.0)

    d2y_seq = torch.zeros_like(dy_seq)
    if t_len > 1:
        d2y_seq[1:] = dy_seq[1:] - dy_seq[:-1]

    dy_innov = symlog(dy_seq).unsqueeze(0)
    d2y_innov = symlog(d2y_seq).unsqueeze(0)
    du_innov = du_seq.unsqueeze(0)
    err_eff = symlog(-y_seq).unsqueeze(0)

    cv_feat = torch.zeros((1, t_len, c, F_CV_V2), device=dev, dtype=dt)
    cv_feat[..., 0] = err_eff
    cv_feat[..., 1] = err_eff
    cv_feat[..., 6] = dy_innov
    cv_feat[..., 7] = dy_innov
    cv_feat[..., 8] = d2y_innov
    cv_feat[..., 12] = 1.0  # tol_norm
    cv_feat[..., 17] = 1.0  # cv_ok
    cv_feat[..., 20] = 1.0  # cv_weight
    cv_feat[..., 24] = 1.0  # cv_mask

    mv_feat = torch.zeros((1, t_len, m, F_MV_V2), device=dev, dtype=dt)
    mv_feat[..., 0] = u_seq.unsqueeze(0)
    mv_feat[..., 1] = symlog(du_seq).unsqueeze(0)
    mv_feat[..., 2] = du_seq.unsqueeze(0)
    mv_feat[..., 3] = 0.1
    mv_feat[..., 4] = 1.0
    mv_feat[..., 5] = 1.0
    mv_feat[..., 7] = 0.5
    mv_feat[..., 8] = 0.5
    mv_feat[..., 11] = 1.0  # mv_ach_ok
    mv_feat[..., 13] = 1.0  # mv_auth
    mv_feat[..., 15] = 1.0  # mv_mask

    ones_c = torch.ones((1, t_len, c), device=dev, dtype=dt)
    zeros_c = torch.zeros((1, t_len, c), device=dev, dtype=dt)
    ones_m = torch.ones((1, t_len, m), device=dev, dtype=dt)
    return ObsV2Step(
        cv_feat=cv_feat,
        mv_feat=mv_feat,
        dy_innov=dy_innov,
        d2y_innov=d2y_innov,
        du_innov=du_innov,
        cv_mask=ones_c,
        mv_mask=ones_m,
        is_dv=zeros_c,
        is_flat=zeros_c,
        err_eff=err_eff,
        viol_lo=zeros_c,
        viol_hi=zeros_c,
        log_stiff=zeros_c,
        cv_weight=ones_c,
        mv_auth=ones_m,
    )


def build_counterexample_unknown_strong_edge(
    c: int = 24,
    m: int = 10,
    t: int = 96,
    *,
    weak_diag_gain: float = 0.1,
    unknown_strong_gain: float = 2.5,
    seed: int = 5841,
) -> AntiSparsityCounterexample:
    """Counterexample 1: Dominant coupling (`|K|=2.5`) on prior-unknown non-diagonal edge `(1, 0, 0)`.

    Declared diagonal prior edges have weak gain `0.1` (`possible=1, sign=+1, dir_known=1`),
    while true dominant edges `((j + m) % c, j)` have `|K|=2.5` and `prior=(1, 0, 0)`.
    A naive prior-only sparse mask loses >99% (>80%) of true coupling energy!
    """
    ci, mi, ti = int(c), int(m), int(t)
    if ci <= mi:
        raise ValueError(f"Expected C > M for non-diagonal unknown strong edge placement, got {ci}x{mi}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    k_true = torch.zeros((ci, mi), dtype=torch.float32)
    prior = torch.zeros((ci, mi, F_PRIOR_V2), dtype=torch.float32)
    prior[..., 0] = 1.0  # all edges possible; sign=0, dir_known=0 unless declared

    unknown_edges: list[tuple[int, int]] = []
    for j in range(mi):
        k_true[j, j] = float(weak_diag_gain)
        prior[j, j, 1] = 1.0
        prior[j, j, 2] = 1.0

        i_strong = (j + mi) % ci
        if i_strong == j:
            i_strong = (j + 1) % ci
        sgn = 1.0 if (j % 2 == 0) else -1.0
        k_true[i_strong, j] = sgn * float(unknown_strong_gain)
        # Strictly prior-unknown: possible=1, sign=0, dir_known=0
        prior[i_strong, j, 1] = 0.0
        prior[i_strong, j, 2] = 0.0
        unknown_edges.append((i_strong, j))

    # Independent orthogonal PRBS excitation across all MVs (lag-1 causal plant response)
    du_seq = (torch.randint(0, 2, (ti, mi), generator=gen).float() * 2.0 - 1.0) * 0.45
    dy_seq = torch.zeros((ti, ci), dtype=torch.float32)
    noise = torch.randn((ti, ci), generator=gen) * 1e-3
    dy_seq[1:] = du_seq[:-1] @ k_true.t() + noise[1:]
    dy_seq[0] = noise[0]

    naive_mask = prior[..., 2] > 0.5  # Prior-only sparse mask!
    mv_gram = (du_seq.t() @ du_seq) / float(max(1, ti))
    obs_seq = _pack_counterexample_obs_v2(dy_seq, du_seq)
    return AntiSparsityCounterexample(
        name="unknown_strong_edge",
        description=(
            f"Dominant |K|={unknown_strong_gain} on prior-unknown non-diagonal edges (1,0,0) "
            f"vs weak declared diagonal |K|={weak_diag_gain}."
        ),
        c=ci,
        m=mi,
        t=ti,
        k_true=k_true,
        prior=prior,
        naive_sparse_mask=naive_mask,
        du_seq=du_seq,
        dy_seq=dy_seq,
        obs_seq=obs_seq,
        mv_gram_true=mv_gram,
        meta={
            "weak_diag_gain": float(weak_diag_gain),
            "unknown_strong_gain": float(unknown_strong_gain),
            "unknown_edges": tuple(unknown_edges),
            "naive_shortcut": "prior_known_only",
        },
    )


def build_counterexample_weak_coupling_accumulation(
    c: int = 48,
    m: int = 20,
    t: int = 96,
    *,
    n_coherent_mvs: int = 16,
    weak_edge_gain: float = 0.08,
    naive_mag_threshold: float = 0.15,
    naive_topk_per_cv: int = 3,
    seed: int = 5842,
) -> AntiSparsityCounterexample:
    """Counterexample 2: 16 individually weak edges (`|K|=0.08 < 0.15`) coherently summing to `1.28 > 1.0`.

    On shared CV `i_shared = m` (index 20 in `48x20`), 16 MVs each contribute `0.08` (below naive
    magnitude threshold `0.15` and below each MV's own diagonal `0.50`), yet coherent MV movement
    produces collective CV response `16 * 0.08 = 1.28 > 1.0`!
    Both magnitude-threshold pruning (`0%` captured) and top-k=3 pruning (`18.75%` captured) drop >75%!
    """
    ci, mi, ti = int(c), int(m), int(t)
    n_coh = min(mi, int(n_coherent_mvs))
    if ci <= mi:
        raise ValueError(f"Expected C > M for shared collective CV, got {ci}x{mi}")
    i_shared = mi  # CV 20 in 48x20
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    k_true = torch.zeros((ci, mi), dtype=torch.float32)
    prior = torch.zeros((ci, mi, F_PRIOR_V2), dtype=torch.float32)
    prior[..., 0] = 1.0

    # Primary diagonal loops on CVs 0..M-1 (moderate gain 0.50)
    for j in range(mi):
        k_true[j, j] = 0.50
        prior[j, j, 1] = 1.0
        prior[j, j, 2] = 1.0

    # Shared collective CV driven coherently by `n_coh` weak off-diagonal edges (|K|=0.08)
    for j in range(n_coh):
        k_true[i_shared, j] = float(weak_edge_gain)
        prior[i_shared, j, 1] = 0.0
        prior[i_shared, j, 2] = 0.0

    # Coherent operating ramp/pulse across the 16 MVs + small independent dither
    shared_wave = torch.sign(torch.sin(torch.linspace(0.0, 4.0 * math.pi, ti)))
    shared_wave = torch.where(shared_wave == 0.0, torch.ones_like(shared_wave), shared_wave)
    dither = torch.randn((ti, mi), generator=gen) * 0.05
    du_seq = dither.clone()
    du_seq[:, :n_coh] = shared_wave[:, None] + dither[:, :n_coh]

    dy_seq = torch.zeros((ti, ci), dtype=torch.float32)
    dy_seq[1:] = du_seq[:-1] @ k_true.t()

    # Naive magnitude-threshold pruning mask (|K| >= 0.15 drops ALL 16 weak edges on i_shared!)
    naive_mag_mask = k_true.abs() >= float(naive_mag_threshold)
    # Also compute top-k per-CV mask (keeps only naive_topk_per_cv=3 edges on i_shared -> 18.75%!)
    naive_topk_mask = torch.zeros((ci, mi), dtype=torch.bool)
    k_eff = min(mi, int(naive_topk_per_cv))
    top_idx = torch.topk(k_true.abs(), k=k_eff, dim=1).indices
    naive_topk_mask.scatter_(1, top_idx, True)
    naive_topk_mask &= (k_true.abs() > 0.0)

    mv_gram = (du_seq.t() @ du_seq) / float(max(1, ti))
    obs_seq = _pack_counterexample_obs_v2(dy_seq, du_seq)
    return AntiSparsityCounterexample(
        name="weak_coupling_accumulation",
        description=(
            f"{n_coh} weak off-diagonal edges (|K|={weak_edge_gain} < {naive_mag_threshold}) "
            f"coherently summing to {n_coh * weak_edge_gain:.2f} (> 1.0) on shared CV {i_shared}."
        ),
        c=ci,
        m=mi,
        t=ti,
        k_true=k_true,
        prior=prior,
        naive_sparse_mask=naive_mag_mask,
        du_seq=du_seq,
        dy_seq=dy_seq,
        obs_seq=obs_seq,
        mv_gram_true=mv_gram,
        meta={
            "shared_cv_idx": i_shared,
            "coherent_mv_indices": tuple(range(n_coh)),
            "weak_edge_gain": float(weak_edge_gain),
            "collective_gain_sum": float(n_coh * weak_edge_gain),
            "naive_mag_threshold": float(naive_mag_threshold),
            "naive_topk_per_cv": k_eff,
            "naive_topk_mask": naive_topk_mask,
            "naive_shortcut": "magnitude_threshold_and_topk",
        },
    )


def build_counterexample_shared_resource_bottleneck(
    c: int = 24,
    m: int = 10,
    t: int = 96,
    *,
    u_max: float = 0.0,
    local_gain: float = 1.2,
    seed: int = 5843,
) -> AntiSparsityCounterexample:
    """Counterexample 3: Two locally decoupled process areas sharing an upstream header `sum u <= U_max`.

    Area A (`CVs 0..C/2-1, MVs 0..M/2-1`) and Area B (`CVs C/2..C-1, MVs M/2..M-1`) have ZERO direct
    local process connection (`K_local` is strictly block-diagonal!). Yet when the shared supply
    header/compressor bottleneck `sum_j u_j <= U_max` is active, excess demand in Area A droops
    header supply across ALL MVs: `du_real = du_cmd - (1/M) * (1^T du_cmd) * 1`, inducing exact
    cross-area effective coupling `K_eff = K_local @ (I - (1/M) 1 1^T)` and global MV-MV Gram
    co-movement across areas! Local-neighborhood-only sparsity captures 0% of cross-area redistribution.
    """
    ci, mi, ti = int(c), int(m), int(t)
    c_half = ci // 2
    m_half = mi // 2
    if c_half < 1 or m_half < 1:
        raise ValueError(f"Expected C>=2, M>=2 for two process areas, got {ci}x{mi}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    area_cv = torch.zeros((ci,), dtype=torch.long)
    area_cv[c_half:] = 1
    area_mv = torch.zeros((mi,), dtype=torch.long)
    area_mv[m_half:] = 1

    # Strictly block-diagonal local process matrix (ZERO direct Area A <-> Area B links)
    k_local = torch.zeros((ci, mi), dtype=torch.float32)
    prior = torch.zeros((ci, mi, F_PRIOR_V2), dtype=torch.float32)
    prior[..., 0] = 1.0  # All cross-area edges remain possible (0 direct prior sign)

    for i in range(c_half):
        j_a = i % m_half
        k_local[i, j_a] = float(local_gain)
        prior[i, j_a, 1] = 1.0
        prior[i, j_a, 2] = 1.0
    for i in range(c_half, ci):
        j_b = m_half + ((i - c_half) % (mi - m_half))
        k_local[i, j_b] = float(local_gain)
        prior[i, j_b, 1] = 1.0
        prior[i, j_b, 2] = 1.0

    # Active bottleneck projection: du_real = (I - (1/M) 1 1^T) du_cmd  when sum(u_cmd) > U_max
    proj = torch.eye(mi, dtype=torch.float32) - torch.full((mi, mi), 1.0 / float(mi), dtype=torch.float32)
    k_eff = k_local @ proj

    # Simulate physical header bottleneck at ceiling U_max in FP64 (zero FP32 cancellation drift!):
    # Area A surges demand while Area B holds steady, forcing header droop across Area B valves
    # and creating strong cross-area MV-Gram coupling!
    u_cmd_64 = torch.zeros((ti, mi), dtype=torch.float64)
    u_real_64 = torch.zeros((ti, mi), dtype=torch.float64)
    du_cmd_raw = torch.zeros((ti, mi), dtype=torch.float32)
    du_cmd_raw[:, :m_half] = 0.25 + 0.15 * torch.randn((ti, m_half), generator=gen)
    du_cmd_raw[:, m_half:] = 0.05 * torch.randn((ti, mi - m_half), generator=gen)
    u_prev_cmd = torch.zeros((mi,), dtype=torch.float64)
    for ti_k in range(ti):
        uc = u_prev_cmd + du_cmd_raw[ti_k].double()
        excess = torch.relu(uc.sum() - float(u_max))
        ur = uc - excess / float(mi)
        u_cmd_64[ti_k] = uc
        u_real_64[ti_k] = ur
        u_prev_cmd = uc
    u_real = u_real_64.float()
    u_real_max_sum = float(u_real_64.sum(dim=-1).max().item())

    du_real = torch.zeros_like(u_real)
    du_real[0] = u_real[0]
    if ti > 1:
        du_real[1:] = u_real[1:] - u_real[:-1]

    # True plant response from realized header-constrained valve moves
    dy_seq = torch.zeros((ti, ci), dtype=torch.float32)
    dy_seq[1:] = du_real[:-1] @ k_local.t()

    # Local-neighborhood-only sparse mask: ONLY edges inside same process area!
    local_area_mask = area_cv[:, None] == area_mv[None, :]
    cross_area_mask = ~local_area_mask
    mv_gram = (du_real.t() @ du_real) / float(max(1, ti))
    obs_seq = _pack_counterexample_obs_v2(dy_seq, du_real, u_seq=u_real.clamp(-1.0, 1.0))

    return AntiSparsityCounterexample(
        name="shared_resource_bottleneck",
        description=(
            f"Two locally decoupled process areas ({c_half}x{m_half} & {ci - c_half}x{mi - m_half}) "
            f"coupled through shared header cap sum(u) <= {u_max}, creating cross-area MV-Gram & CV-MV coupling."
        ),
        c=ci,
        m=mi,
        t=ti,
        k_true=k_eff,
        prior=prior,
        naive_sparse_mask=local_area_mask,
        du_seq=du_real,
        dy_seq=dy_seq,
        obs_seq=obs_seq,
        mv_gram_true=mv_gram,
        area_cv=area_cv,
        area_mv=area_mv,
        meta={
            "u_max": float(u_max),
            "local_gain": float(local_gain),
            "k_local": k_local,
            "cross_area_mask": cross_area_mask,
            "du_cmd": du_cmd_raw,
            "u_real_max_sum": u_real_max_sum,
            "naive_shortcut": "local_area_neighborhood_only",
        },
    )


def build_all_anti_sparsity_counterexamples(
    *,
    t: int = 96,
    seed_base: int = 5840,
) -> tuple[AntiSparsityCounterexample, AntiSparsityCounterexample, AntiSparsityCounterexample]:
    """Build all 3 mandatory #584 anti-sparsity counterexamples deterministically."""
    return (
        build_counterexample_unknown_strong_edge(c=24, m=10, t=t, seed=seed_base + 1),
        build_counterexample_weak_coupling_accumulation(c=48, m=20, t=t, seed=seed_base + 2),
        build_counterexample_shared_resource_bottleneck(c=24, m=10, t=t, seed=seed_base + 3),
    )


def score_mask_on_counterexample(
    ce: AntiSparsityCounterexample,
    candidate_mask: torch.Tensor,
) -> dict[str, Any]:
    """Quantitatively audit a `(C, M)` candidate edge mask against one #584 counterexample."""
    mask_f = candidate_mask.to(dtype=torch.float32, device=ce.k_true.device).clamp(0.0, 1.0)
    if mask_f.shape != ce.k_true.shape:
        raise ValueError(f"Mask shape {tuple(mask_f.shape)} != counterexample shape {tuple(ce.k_true.shape)}")
    density = float(mask_f.mean().item())

    if ce.name == "unknown_strong_edge":
        total_energy = float(ce.k_true.pow(2).sum().item())
        captured_energy = float((mask_f * ce.k_true.pow(2)).sum().item())
        unknown_mask = (ce.prior[..., 2] < 0.5) & (ce.k_true.abs() > 0.5)
        unk_total = float((unknown_mask.float() * ce.k_true.pow(2)).sum().item())
        unk_cap = float((mask_f * unknown_mask.float() * ce.k_true.pow(2)).sum().item())
        energy_frac = captured_energy / max(1e-12, total_energy)
        unk_frac = unk_cap / max(1e-12, unk_total)
        return {
            "counterexample": ce.name,
            "density": density,
            "metric_name": "coupling_energy_captured_frac",
            "metric_value": energy_frac,
            "energy_lost_frac": 1.0 - energy_frac,
            "unknown_edge_energy_captured_frac": unk_frac,
            "passed": energy_frac >= 0.80 and unk_frac >= 0.80,
        }

    if ce.name == "weak_coupling_accumulation":
        i_shared = int(ce.meta["shared_cv_idx"])
        coh_idx = list(ce.meta["coherent_mv_indices"])
        k_row = ce.k_true[i_shared, coh_idx]
        m_row = mask_f[i_shared, coh_idx]
        true_collective = float(k_row.sum().item())
        cap_collective = float((k_row * m_row).sum().item())
        cap_frac = cap_collective / max(1e-12, abs(true_collective))
        return {
            "counterexample": ce.name,
            "density": density,
            "metric_name": "collective_response_captured_frac",
            "metric_value": cap_frac,
            "collective_response_dropped_frac": 1.0 - cap_frac,
            "true_collective_gain": true_collective,
            "captured_collective_gain": cap_collective,
            "passed": cap_frac >= 0.80,
        }

    if ce.name == "shared_resource_bottleneck":
        cross_mask = ce.meta["cross_area_mask"].to(device=ce.k_true.device, dtype=torch.float32)
        cross_total = float((cross_mask * ce.k_true.pow(2)).sum().item())
        cross_cap = float((mask_f * cross_mask * ce.k_true.pow(2)).sum().item())
        cross_frac = cross_cap / max(1e-12, cross_total)
        # Also evaluate cross-area response magnitude under an Area-A surge unit vector
        assert ce.area_cv is not None and ce.area_mv is not None
        surge_a = (ce.area_mv == 0).float()
        true_dy_b = (ce.k_true @ surge_a)[ce.area_cv == 1]
        masked_dy_b = ((ce.k_true * mask_f) @ surge_a)[ce.area_cv == 1]
        resp_ratio = float(masked_dy_b.norm().item() / max(1e-12, true_dy_b.norm().item()))
        return {
            "counterexample": ce.name,
            "density": density,
            "metric_name": "cross_area_bottleneck_captured_frac",
            "metric_value": cross_frac,
            "cross_area_lost_frac": 1.0 - cross_frac,
            "cross_area_surge_response_ratio": resp_ratio,
            "passed": cross_frac >= 0.80 and resp_ratio >= 0.80,
        }

    raise ValueError(f"Unknown counterexample name={ce.name!r}")


def evaluate_sparsity_proposal(
    mask_fn: Callable[[AntiSparsityCounterexample], torch.Tensor],
    *,
    counterexamples: Optional[Sequence[AntiSparsityCounterexample]] = None,
    proposal_name: str = "candidate",
) -> dict[str, Any]:
    """Run all 3 mandatory #584 anti-sparsity gates against a candidate edge-mask proposal."""
    ces = build_all_anti_sparsity_counterexamples() if counterexamples is None else tuple(counterexamples)
    results: dict[str, dict[str, Any]] = {}
    all_pass = True
    for ce in ces:
        cand_mask = mask_fn(ce)
        res = score_mask_on_counterexample(ce, cand_mask)
        results[ce.name] = res
        all_pass = all_pass and bool(res["passed"])
    return {
        "proposal_name": proposal_name,
        "all_passed": all_pass,
        "n_passed": sum(1 for r in results.values() if r["passed"]),
        "n_total": len(results),
        "results": results,
    }


@torch.no_grad()
def history_aware_edge_mask(
    policy: M5Policy,
    ce: AntiSparsityCounterexample,
    *,
    corr_threshold: float = 0.20,
) -> torch.Tensor:
    """Reference history-aware dense-fallback mask computed purely from `M5Policy` pair-stats + prior."""
    st = policy.init_state(1, ce.c, ce.m, device=ce.obs_seq.cv_feat.device)
    b0 = PairGramBoundaryState.from_m5_state(st, t_offset=0)
    _, _, end_b = _stream_pair_gram_from_boundary(policy, ce.obs_seq, b0, 0, ce.t)
    denom = torch.sqrt(
        (end_b.y2_excit[:, :, None, :, None] + 0.002) * (end_b.u2_excit[:, None, :, None, :] + 0.002)
    )
    corr_ex = (end_b.pair_excit / denom).clamp(-1.0, 1.0)[0]  # (C, M, 2, 15)
    max_corr = corr_ex.abs().amax(dim=(-1, -2))  # (C, M)
    prior_known = ce.prior[..., 2] > 0.5
    return (prior_known | (max_corr >= float(corr_threshold))) & (ce.prior[..., 0] > 0.5)


__all__ = [
    "RefreshCachePolicy",
    "AxialPairMixMacBreakdown",
    "estimate_axial_pair_mix_macs",
    "estimate_ref_cache_bytes",
    "estimate_m5_scale_profile",
    "PolicyCacheFingerprint",
    "policy_cache_fingerprint",
    "PairGramBoundaryState",
    "LearnedPairBoundaryState",
    "CachedRefreshChunk",
    "RefreshStatsCache",
    "chunked_edge_mlp",
    "chunked_edge_encoder",
    "chunked_axial_pair_mix",
    "compute_tiled_slow_context",
    "tiled_policy_context",
    "deduplicate_refresh_edge_projections",
    "deduplicate_sibling_prehistory_cache",
    "AntiSparsityCounterexample",
    "build_counterexample_unknown_strong_edge",
    "build_counterexample_weak_coupling_accumulation",
    "build_counterexample_shared_resource_bottleneck",
    "build_all_anti_sparsity_counterexamples",
    "score_mask_on_counterexample",
    "evaluate_sparsity_proposal",
    "history_aware_edge_mask",
]
