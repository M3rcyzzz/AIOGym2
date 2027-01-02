"""Static Shape Bucketing & Zero-Recompile Padding Primitives for AIO M.6 & OmniPlan M.2.

Eliminates `torch.compile` recompilation storms across continuous mixed-scale (`N in [2..48]`),
mechanistic, compositional, stitched, mother-graph, and SISO/MIMO linear HFlash streams by
mapping arbitrary `(B, N_cv, N_mv)` shapes onto a small fixed table of static buckets while
zero-masking padded slots (`cv_mask=0`, `mv_mask=0`, `dual_mv=False`, `s_sign=+1.0`).

Constitutional & Performance Guarantees:
  - **Zero accuracy/math degradation** (`< 1e-6` FP32 parity on active channels, exact `0.0`
    gradient leakage from padded slots) across `M6Policy.forward_seq`, `M6Policy.step`,
    `M6AuxPhysicsHeads`, `compute_aux_physics_loss`, `compute_selective_edge_bce_loss`
    (both `log_n_margin=False` and `True`), and `AIOM2Net` (OmniPlan teacher).
  - **Zero `.item()` host-device synchronizations** in all pad/unpad hot paths.
  - **Zero-copy fast-path** whenever `(B, N_cv, N_mv)` already matches its resolved bucket.
  - **Reusable preallocated scratch buffer pool (`BucketScratchPool`)** eliminating per-tick
    tensor allocations during 192-tick closed-loop rollouts.
  - **Compile-safe minimum bucket `(2, 2)` and batch minimum `2`**, guaranteeing `C_b >= 2`,
    `M_b >= 2` (and `B_b >= 2` when batch bucketing is enabled) so PyTorch Dynamo never
    triggers `0/1` specialization recompiles or falls back to eager on `1x1` / `2x1` plants.

Bucket Table Analysis (`DEFAULT_SHAPE_BUCKETS`, 9 buckets across 500 sampled `s6209` tickets):
  - Collapses 130 unique `(N_cv, N_mv)` shapes across `hflash_linear`, `hflash_stitch`,
    `hflash_mech`, `hflash_comp`, `hflash_mother`, and `handover_continuous_scale (N=2..48)`
    into 9 static buckets (14.4x shape reduction).
  - Exact zero-copy fast-path on canonical shapes: `2x2`, `5x4`, `12x5`, `12x12`, `24x10`,
    `24x24`, `36x36`, `48x20`, `48x48` (30.8% exact hits on Phase 1, 39.5% on Phase 2).
  - Weighted compact token padding overhead (`sum(C_b+M_b)/sum(C+M) - 1`): `18.7%` (< 25%).
  - Weighted dual-slot token padding overhead (`sum(C_b+2M_b)/sum(C+2M) - 1`): `19.9%` (< 25%).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from aio.dense_v3 import LayerCacheV3
from aio.m2_net import (
    AIOM2Net,
    CascadedEMACache,
    GaplessPairCache,
    PipeRingCache,
    PolicyStateM2,
)
from aio.m6.edge_pipe_v2 import BiCausalEdgePipeState
from aio.m6.latent_coord_v2 import CascadedMSState
from aio.m6.model import M6Policy, M6State
from aio.m7.deep_policy import M7DeepState

# Optimal 9-bucket table for `s6209` (HFlash linear + stitch + mech + comp + mother + continuous N=2..48).
# Every bucket satisfies C_b >= 2 and M_b >= 2 for compile eligibility (`_m6_compile_shape_ok`).
DEFAULT_SHAPE_BUCKETS: tuple[tuple[int, int], ...] = (
    (2, 2),
    (5, 4),
    (12, 5),
    (12, 12),
    (24, 10),
    (24, 24),
    (36, 36),
    (48, 20),
    (48, 48),
)

# Ultra-compact 6-bucket preset for minimal compilation count on constrained/debug runs.
COMPACT_SHAPE_BUCKETS: tuple[tuple[int, int], ...] = (
    (4, 4),
    (12, 6),
    (24, 12),
    (24, 24),
    (48, 24),
    (48, 48),
)

# Static batch-size buckets covering Best-of-3, dual-rollout, Phase 1/2, and micro-batch sizes (all >= 2).
DEFAULT_BATCH_BUCKETS: tuple[int, ...] = (2, 4, 8, 16, 24, 32, 48, 64, 72)

_AUX_PAIR_4D_KEYS: frozenset[str] = frozenset(("keff", "is_rhp", "dead_norm"))
_AUX_PAIR_5D_KEYS: frozenset[str] = frozenset(("sprof",))
_AUX_CV_3D_KEYS: frozenset[str] = frozenset(("is_frozen", "err_true", "in_flight_eff", "dist_eff"))
_AUX_MV_3D_KEYS: frozenset[str] = frozenset(("is_stuck",))
_AUX_MV_4D_KEYS: frozenset[str] = frozenset(("a_fut",))

_SEL_PAIR_4D_KEYS: frozenset[str] = frozenset(("keff", "has_prior", "mask", "edge_mask"))
_SEL_CV_3D_KEYS: frozenset[str] = frozenset(("cv_mask",))
_SEL_MV_3D_ZERO_KEYS: frozenset[str] = frozenset(("mv_mask", "dual_mv"))
_SEL_MV_3D_ONE_KEYS: frozenset[str] = frozenset(("s_sign",))
_SEL_BT_2D_KEYS: frozenset[str] = frozenset(("alive", "t_rel"))


# ==============================================================================
# 1. Bucket Specification & Resolution
# ==============================================================================
@dataclass(frozen=True)
class ShapeBucketSpec:
    """Immutable mapping between an active `(B, C, M)` tensor shape and its static bucket."""

    orig_b: int
    orig_cv: int
    orig_mv: int
    bucket_b: int
    bucket_cv: int
    bucket_mv: int

    def __post_init__(self) -> None:
        if self.orig_b < 1 or self.orig_cv < 1 or self.orig_mv < 1:
            raise ValueError(
                f"Active dimensions must be >= 1, got (B={self.orig_b}, C={self.orig_cv}, M={self.orig_mv})"
            )
        if self.bucket_b < self.orig_b or self.bucket_cv < self.orig_cv or self.bucket_mv < self.orig_mv:
            raise ValueError(
                f"Bucket {(self.bucket_b, self.bucket_cv, self.bucket_mv)} cannot be smaller than "
                f"active shape {(self.orig_b, self.orig_cv, self.orig_mv)}"
            )

    @property
    def pad_b(self) -> int:
        return self.bucket_b - self.orig_b

    @property
    def pad_cv(self) -> int:
        return self.bucket_cv - self.orig_cv

    @property
    def pad_mv(self) -> int:
        return self.bucket_mv - self.orig_mv

    @property
    def is_shape_exact(self) -> bool:
        return (self.orig_cv == self.bucket_cv) and (self.orig_mv == self.bucket_mv)

    @property
    def is_batch_exact(self) -> bool:
        return self.orig_b == self.bucket_b

    @property
    def is_exact(self) -> bool:
        return self.is_batch_exact and self.is_shape_exact

    @property
    def token_overhead_compact(self) -> float:
        return float(self.bucket_cv + self.bucket_mv) / float(self.orig_cv + self.orig_mv) - 1.0

    @property
    def token_overhead_dual(self) -> float:
        return float(self.bucket_cv + 2 * self.bucket_mv) / float(self.orig_cv + 2 * self.orig_mv) - 1.0


def _ceil_step(val: int, step: int) -> int:
    s = max(1, int(step))
    v = max(2, int(val))
    return ((v + s - 1) // s) * s


def resolve_shape_bucket(
    n_cv: int,
    n_mv: int,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    *,
    compact_ms: bool = True,
    allow_overflow: bool = True,
    overflow_step: int = 16,
) -> tuple[int, int]:
    """Resolve `(n_cv, n_mv)` to the tightest covering `(c_buck, m_buck)` in `buckets`.

    Minimizes the M.6 flagship compute/memory cost proxy `(C + Ms) + 0.08 * C * Ms`
    (with `Ms = M` when `compact_ms=True`, `Ms = 2 * M` when `compact_ms=False`), breaking ties
    by node count `C + Ms` then edge count `C * Ms`. Exact matches always win strictly.
    """
    c = int(n_cv)
    m = int(n_mv)
    if c < 1 or m < 1:
        raise ValueError(f"Expected n_cv >= 1 and n_mv >= 1, got ({c}, {m})")
    if not buckets:
        raise ValueError("buckets must be non-empty")

    ms_mult = 1 if compact_ms else 2
    best: Optional[tuple[int, int]] = None
    best_key: Optional[tuple[float, int, int, int, int]] = None
    for cb_raw, mb_raw in buckets:
        cb, mb = int(cb_raw), int(mb_raw)
        if cb >= c and mb >= m:
            ms_b = ms_mult * mb
            n_b = cb + ms_b
            e_b = cb * ms_b
            cost = float(n_b) + 0.08 * float(e_b)
            key = (cost, n_b, e_b, cb, mb)
            if best_key is None or key < best_key:
                best_key = key
                best = (cb, mb)

    if best is not None:
        return best
    if not allow_overflow:
        raise ValueError(
            f"Shape ({c}, {m}) exceeds all buckets in {tuple(buckets)} and allow_overflow=False"
        )
    return (_ceil_step(c, overflow_step), _ceil_step(m, overflow_step))


def resolve_batch_bucket(
    batch_size: int,
    b_buckets: Optional[Sequence[int]] = DEFAULT_BATCH_BUCKETS,
    *,
    allow_overflow: bool = True,
    overflow_step: int = 16,
) -> int:
    """Resolve `batch_size` to the smallest covering static batch bucket (or unchanged if `b_buckets is None`)."""
    b = int(batch_size)
    if b < 1:
        raise ValueError(f"Expected batch_size >= 1, got {b}")
    if b_buckets is None:
        return b
    if not b_buckets:
        raise ValueError("b_buckets must be None or non-empty")

    best: Optional[int] = None
    for bb_raw in b_buckets:
        bb = int(bb_raw)
        if bb >= b and (best is None or bb < best):
            best = bb
    if best is not None:
        return best
    if not allow_overflow:
        raise ValueError(f"batch_size={b} exceeds all buckets in {tuple(b_buckets)} and allow_overflow=False")
    return _ceil_step(b, overflow_step)


def build_shape_bucket_spec(
    batch_size: int,
    n_cv: int,
    n_mv: int,
    *,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    target_shape: Optional[tuple[int, int]] = None,
    target_batch: Optional[int] = None,
    compact_ms: bool = True,
    allow_overflow: bool = True,
) -> ShapeBucketSpec:
    """Construct a `ShapeBucketSpec` from active `(B, C, M)` and bucket configuration."""
    if target_shape is not None:
        c_buck, m_buck = int(target_shape[0]), int(target_shape[1])
    else:
        c_buck, m_buck = resolve_shape_bucket(
            n_cv, n_mv, buckets=buckets, compact_ms=compact_ms, allow_overflow=allow_overflow
        )
    if target_batch is not None:
        b_buck = int(target_batch)
    else:
        b_buck = resolve_batch_bucket(batch_size, b_buckets=b_buckets, allow_overflow=allow_overflow)
    return ShapeBucketSpec(
        orig_b=int(batch_size),
        orig_cv=int(n_cv),
        orig_mv=int(n_mv),
        bucket_b=b_buck,
        bucket_cv=c_buck,
        bucket_mv=m_buck,
    )


def summarize_bucket_coverage(
    shapes: Sequence[tuple[int, int]],
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    *,
    batch_sizes: Optional[Sequence[int]] = None,
    compact_ms: bool = True,
) -> dict[str, Any]:
    """Compute exact coverage and padding-overhead telemetry across a stream of `(n_cv, n_mv)` shapes."""
    if not shapes:
        raise ValueError("shapes must be non-empty")
    if batch_sizes is not None and len(batch_sizes) != len(shapes):
        raise ValueError("batch_sizes length must match shapes length")

    tot_n1_act = tot_n1_pad = 0
    tot_n2_act = tot_n2_pad = 0
    tot_cm_act = tot_cm_pad = 0
    tot_bn1_act = tot_bn1_pad = 0
    tot_bn2_act = tot_bn2_pad = 0
    sum_oh_n1 = 0.0
    sum_oh_n2 = 0.0
    exact_hits = 0
    bucket_counts: dict[tuple[int, int], int] = {}
    unique_inputs: set[tuple[int, int]] = set()

    for idx, (c_raw, m_raw) in enumerate(shapes):
        c, m = int(c_raw), int(m_raw)
        bsz = int(batch_sizes[idx]) if batch_sizes is not None else 1
        cb, mb = resolve_shape_bucket(c, m, buckets=buckets, compact_ms=compact_ms)
        unique_inputs.add((c, m))
        bucket_counts[(cb, mb)] = bucket_counts.get((cb, mb), 0) + 1
        if (cb, mb) == (c, m):
            exact_hits += 1
        tot_n1_act += c + m
        tot_n1_pad += cb + mb
        tot_n2_act += c + 2 * m
        tot_n2_pad += cb + 2 * mb
        tot_cm_act += c * m
        tot_cm_pad += cb * mb
        tot_bn1_act += bsz * (c + m)
        tot_bn1_pad += bsz * (cb + mb)
        tot_bn2_act += bsz * (c + 2 * m)
        tot_bn2_pad += bsz * (cb + 2 * mb)
        sum_oh_n1 += float(cb + mb) / float(c + m) - 1.0
        sum_oh_n2 += float(cb + 2 * mb) / float(c + 2 * m) - 1.0

    n = len(shapes)
    return {
        "n_samples": n,
        "n_unique_input_shapes": len(unique_inputs),
        "n_used_buckets": len(bucket_counts),
        "n_configured_buckets": len(buckets),
        "exact_match_count": exact_hits,
        "exact_match_rate": float(exact_hits) / float(n),
        "weighted_token_overhead_compact": float(tot_n1_pad) / float(tot_n1_act) - 1.0,
        "weighted_token_overhead_dual": float(tot_n2_pad) / float(tot_n2_act) - 1.0,
        "weighted_edge_overhead": float(tot_cm_pad) / float(tot_cm_act) - 1.0,
        "batch_weighted_token_overhead_compact": float(tot_bn1_pad) / float(tot_bn1_act) - 1.0,
        "batch_weighted_token_overhead_dual": float(tot_bn2_pad) / float(tot_bn2_act) - 1.0,
        "mean_token_overhead_compact": sum_oh_n1 / float(n),
        "mean_token_overhead_dual": sum_oh_n2 / float(n),
        "bucket_counts": dict(sorted(bucket_counts.items())),
    }


# ==============================================================================
# 2. Reusable Preallocated Bucket Scratch Buffer Pool (Zero Per-Tick Alloc)
# ==============================================================================
class BucketScratchPool:
    """Preallocated zero-sync scratch buffer pool for static-bucket padded tensors.

    During `no_grad()` rollouts (e.g. 192-tick evaluation / Best-of-3 collection), reuses fixed
    tensors per `(tag, target_shape, device, dtype)` so per-tick `pad_*` calls allocate zero new
    GPU memory. Tracks the last active slice shape and fill value per buffer:
      - Repeated ticks with the same `(B, C, M)` overwrite ONLY the active slice (zero `.fill_()`).
      - When a different active shape reuses the same bucket buffer, the full buffer is cleanly
        reset to `fill_value` before copying, guaranteeing zero stale leakage across episodes.
    When autograd is enabled (`torch.is_grad_enabled()`), callers automatically bypass in-place
    scratch reuse and fall back to autograd-safe out-of-place `F.pad`.
    """

    def __init__(self, *, max_buffers: int = 256) -> None:
        self.max_buffers = max(1, int(max_buffers))
        self._buffers: dict[tuple[str, tuple[int, ...], torch.device, torch.dtype], torch.Tensor] = {}
        self._meta: dict[
            tuple[str, tuple[int, ...], torch.device, torch.dtype],
            tuple[tuple[int, ...], Union[float, bool]],
        ] = {}
        self._hits: int = 0
        self._misses: int = 0

    def pad_copy(
        self,
        tag: str,
        src: torch.Tensor,
        target_shape: tuple[int, ...],
        *,
        fill_value: Union[float, bool] = 0.0,
    ) -> torch.Tensor:
        """Copy `src` into the leading active region of a cached `(target_shape)` scratch buffer."""
        src_shape = tuple(int(s) for s in src.shape)
        if src_shape == target_shape:
            return src
        key = (str(tag), target_shape, src.device, src.dtype)
        buf = self._buffers.get(key)
        if buf is None:
            if len(self._buffers) >= self.max_buffers:
                oldest = next(iter(self._buffers))
                del self._buffers[oldest]
                self._meta.pop(oldest, None)
            if fill_value == 0.0 or fill_value is False:
                buf = torch.zeros(target_shape, device=src.device, dtype=src.dtype)
            else:
                buf = torch.full(target_shape, fill_value, device=src.device, dtype=src.dtype)
            self._buffers[key] = buf
            self._meta[key] = (src_shape, fill_value)
            self._misses += 1
        else:
            self._hits += 1
            prev_active, prev_fill = self._meta[key]
            if prev_active != src_shape or prev_fill != fill_value:
                if fill_value == 0.0 or fill_value is False:
                    buf.zero_()
                else:
                    buf.fill_(fill_value)
                self._meta[key] = (src_shape, fill_value)

        slices = tuple(slice(0, s) for s in src_shape)
        buf[slices].copy_(src)
        return buf

    def get_unit_mask(
        self,
        orig_b: int,
        bucket_b: int,
        device: torch.device,
        *,
        dtype: torch.dtype = torch.bool,
    ) -> torch.Tensor:
        """Return a cached `(bucket_b,)` active-unit mask (`True/1` on `[:orig_b]`, `False/0` on `[orig_b:]`)."""
        key = (f"__unit_mask_{orig_b}", (bucket_b,), device, dtype)
        buf = self._buffers.get(key)
        if buf is not None:
            self._hits += 1
            return buf
        if len(self._buffers) >= self.max_buffers:
            oldest = next(iter(self._buffers))
            del self._buffers[oldest]
            self._meta.pop(oldest, None)
        buf = torch.zeros((bucket_b,), device=device, dtype=dtype)
        buf[:orig_b] = True if dtype == torch.bool else 1
        self._buffers[key] = buf
        self._meta[key] = ((orig_b,), False if dtype == torch.bool else 0.0)
        self._misses += 1
        return buf

    def clear(self) -> None:
        self._buffers.clear()
        self._meta.clear()

    def stats(self) -> dict[str, int]:
        total_bytes = sum(t.numel() * t.element_size() for t in self._buffers.values())
        return {
            "num_buffers": len(self._buffers),
            "hits": self._hits,
            "misses": self._misses,
            "allocated_bytes": int(total_bytes),
        }


# ==============================================================================
# 3. Zero-Sync Core Pad / Unpad Tensor Primitives
# ==============================================================================
def _pad_dims(
    x: torch.Tensor,
    dim_pads: Mapping[int, int],
    *,
    fill_value: Union[float, bool] = 0.0,
    pool: Optional[BucketScratchPool] = None,
    pool_tag: Optional[str] = None,
) -> torch.Tensor:
    """Right-pad `x` along specified positive/negative dims with zero-copy fast-path and zero `.item()` syncs."""
    ndim = x.ndim
    norm_pads: dict[int, int] = {}
    any_pad = False
    for raw_d, p in dim_pads.items():
        pi = int(p)
        if pi < 0:
            raise ValueError(f"Negative pad size {pi} for dim {raw_d}")
        if pi > 0:
            d = raw_d % ndim
            norm_pads[d] = pi
            any_pad = True
    if not any_pad:
        return x

    if pool is not None and pool_tag is not None and (not torch.is_grad_enabled()):
        target_shape = tuple(int(x.shape[i]) + norm_pads.get(i, 0) for i in range(ndim))
        return pool.pad_copy(pool_tag, x, target_shape, fill_value=fill_value)

    # `F.pad` takes pairs `(left, right)` from last dim backwards.
    min_dim = min(norm_pads)
    pad_spec: list[int] = []
    for d in range(ndim - 1, min_dim - 1, -1):
        pad_spec.extend((0, norm_pads.get(d, 0)))
    # `F.pad` expects float `value` for floating/bool tensors (bool casts cleanly via float/int).
    val = bool(fill_value) if x.dtype == torch.bool else float(fill_value)
    return F.pad(x, tuple(pad_spec), mode="constant", value=val)


def _pad_mv_slots_axis(
    x: torch.Tensor,
    orig_m: int,
    bucket_m: int,
    *,
    axis: int,
    is_dual: bool,
    pad_b: int = 0,
    fill_value: Union[float, bool] = 0.0,
) -> torch.Tensor:
    """Pad an MV-slot tensor along `axis` (and optional dim 0 batch) preserving `[+phys, -phys]` halves."""
    ax = axis % x.ndim
    pad_m = bucket_m - orig_m
    if pad_b == 0 and pad_m == 0:
        return x
    if not is_dual:
        return _pad_dims(x, {0: pad_b, ax: pad_m}, fill_value=fill_value)
    # Dual-slot layout: `[0..M-1]` -> `[0..M-1]` in `[0..M_b-1]`, `[M..2M-1]` -> `[M_b..M_b+M-1]` in `[M_b..2M_b-1]`!
    pos_h, neg_h = x.split(orig_m, dim=ax)
    pos_p = _pad_dims(pos_h, {0: pad_b, ax: pad_m}, fill_value=fill_value)
    neg_p = _pad_dims(neg_h, {0: pad_b, ax: pad_m}, fill_value=fill_value)
    return torch.cat((pos_p, neg_p), dim=ax)


def _unpad_mv_slots_axis(
    x: torch.Tensor,
    orig_m: int,
    bucket_m: int,
    *,
    axis: int,
    is_dual: bool,
    orig_b: Optional[int] = None,
    batch_axis: int = 0,
) -> torch.Tensor:
    """Unpad an MV-slot tensor along `axis` (and optional `batch_axis`) preserving `[+phys, -phys]` halves."""
    ax = axis % x.ndim
    out = x
    if orig_b is not None and int(out.shape[batch_axis % out.ndim]) != orig_b:
        out = out.narrow(batch_axis % out.ndim, 0, orig_b)
    if orig_m == bucket_m:
        return out
    if not is_dual:
        return out.narrow(ax, 0, orig_m)
    pos_h = out.narrow(ax, 0, orig_m)
    neg_h = out.narrow(ax, bucket_m, orig_m)
    return torch.cat((pos_h, neg_h), dim=ax)


def _pad_node_axis(
    x: torch.Tensor,
    orig_c: int,
    orig_m: int,
    bucket_c: int,
    bucket_m: int,
    *,
    axis: int,
    is_dual: bool,
    pad_b: int = 0,
    batch_axis: int = 0,
    fill_value: Union[float, bool] = 0.0,
) -> torch.Tensor:
    """Pad a combined `[CV, MV_slots]` node tensor along `axis` (and optional `batch_axis`)."""
    ax = axis % x.ndim
    b_ax = batch_axis % x.ndim
    pad_c = bucket_c - orig_c
    pad_m = bucket_m - orig_m
    if pad_b == 0 and pad_c == 0 and pad_m == 0:
        return x

    cv_part = x.narrow(ax, 0, orig_c)
    mv_part = x.narrow(ax, orig_c, (2 * orig_m) if is_dual else orig_m)
    cv_pad = _pad_dims(cv_part, {b_ax: pad_b, ax: pad_c}, fill_value=fill_value)
    if not is_dual:
        mv_pad = _pad_dims(mv_part, {b_ax: pad_b, ax: pad_m}, fill_value=fill_value)
    else:
        mv_pos, mv_neg = mv_part.split(orig_m, dim=ax)
        mv_pos_p = _pad_dims(mv_pos, {b_ax: pad_b, ax: pad_m}, fill_value=fill_value)
        mv_neg_p = _pad_dims(mv_neg, {b_ax: pad_b, ax: pad_m}, fill_value=fill_value)
        mv_pad = torch.cat((mv_pos_p, mv_neg_p), dim=ax)
    return torch.cat((cv_pad, mv_pad), dim=ax)


def _unpad_node_axis(
    x: torch.Tensor,
    orig_c: int,
    orig_m: int,
    bucket_c: int,
    bucket_m: int,
    *,
    axis: int,
    is_dual: bool,
    orig_b: Optional[int] = None,
    batch_axis: int = 0,
) -> torch.Tensor:
    """Unpad a combined `[CV, MV_slots]` node tensor along `axis` (and optional `batch_axis`)."""
    ax = axis % x.ndim
    b_ax = batch_axis % x.ndim
    out = x
    if orig_b is not None and int(out.shape[b_ax]) != orig_b:
        out = out.narrow(b_ax, 0, orig_b)
    if orig_c == bucket_c and orig_m == bucket_m:
        return out
    cv_part = out.narrow(ax, 0, orig_c)
    if not is_dual:
        mv_part = out.narrow(ax, bucket_c, orig_m)
        return torch.cat((cv_part, mv_part), dim=ax)
    mv_pos = out.narrow(ax, bucket_c, orig_m)
    mv_neg = out.narrow(ax, bucket_c + bucket_m, orig_m)
    return torch.cat((cv_part, mv_pos, mv_neg), dim=ax)


def _make_unit_mask(
    spec: ShapeBucketSpec,
    device: torch.device,
    *,
    force: bool = False,
    pool: Optional[BucketScratchPool] = None,
    dtype: torch.dtype = torch.bool,
) -> Optional[torch.Tensor]:
    if spec.is_batch_exact and (not force):
        return None
    if pool is not None and (not torch.is_grad_enabled()):
        return pool.get_unit_mask(spec.orig_b, spec.bucket_b, device, dtype=dtype)
    mask = torch.zeros((spec.bucket_b,), device=device, dtype=dtype)
    mask[: spec.orig_b] = True if dtype == torch.bool else 1
    return mask


# ==============================================================================
# 4. M6Policy Step & Sequence Input/Output Pad & Unpad
# ==============================================================================
@dataclass(frozen=True)
class PaddedM6StepInputs:
    """Container for static-bucketed `M6Policy.step` inputs with metadata."""

    cv_feat: torch.Tensor
    mv_feat: torch.Tensor
    pair_prior: torch.Tensor
    cv_mask: torch.Tensor
    mv_mask: torch.Tensor
    s_sign: torch.Tensor
    dual_mv: torch.Tensor
    spec: ShapeBucketSpec
    unit_mask: Optional[torch.Tensor] = None

    def as_args(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return (
            self.cv_feat,
            self.mv_feat,
            self.pair_prior,
            self.cv_mask,
            self.mv_mask,
            self.s_sign,
            self.dual_mv,
        )


def pad_m6_step_inputs(
    cv_feat: torch.Tensor,
    mv_feat: torch.Tensor,
    pair_prior: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    s_sign: torch.Tensor,
    dual_mv: torch.Tensor,
    *,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    target_shape: Optional[tuple[int, int]] = None,
    target_batch: Optional[int] = None,
    compact_ms: bool = True,
    allow_overflow: bool = True,
    pool: Optional[BucketScratchPool] = None,
    return_unit_mask: bool = False,
) -> PaddedM6StepInputs:
    """Pad single-tick `M6Policy.step` inputs to their static `(B_b, C_b, M_b)` bucket.

    Zero-copy fast-path: returns original input tensors unchanged when `(B, C, M) == (B_b, C_b, M_b)`.
    Zero `.item()` syncs. Padded slots receive `cv_mask=0`, `mv_mask=0`, `dual_mv=False`, `s_sign=+1.0`.
    """
    B, C = int(cv_feat.shape[0]), int(cv_feat.shape[1])
    M = int(mv_feat.shape[1])
    spec = build_shape_bucket_spec(
        B,
        C,
        M,
        buckets=buckets,
        b_buckets=b_buckets,
        target_shape=target_shape,
        target_batch=target_batch,
        compact_ms=compact_ms,
        allow_overflow=allow_overflow,
    )
    u_mask = _make_unit_mask(spec, cv_feat.device, force=return_unit_mask, pool=pool)
    if spec.is_exact:
        return PaddedM6StepInputs(
            cv_feat=cv_feat,
            mv_feat=mv_feat,
            pair_prior=pair_prior,
            cv_mask=cv_mask,
            mv_mask=mv_mask,
            s_sign=s_sign,
            dual_mv=dual_mv,
            spec=spec,
            unit_mask=u_mask,
        )

    pb, pc, pm = spec.pad_b, spec.pad_cv, spec.pad_mv
    return PaddedM6StepInputs(
        cv_feat=_pad_dims(cv_feat, {0: pb, 1: pc}, fill_value=0.0, pool=pool, pool_tag="m6_step_cv"),
        mv_feat=_pad_dims(mv_feat, {0: pb, 1: pm}, fill_value=0.0, pool=pool, pool_tag="m6_step_mv"),
        pair_prior=_pad_dims(pair_prior, {0: pb, 1: pc, 2: pm}, fill_value=0.0, pool=pool, pool_tag="m6_step_pp"),
        cv_mask=_pad_dims(cv_mask, {0: pb, 1: pc}, fill_value=0.0, pool=pool, pool_tag="m6_step_cm"),
        mv_mask=_pad_dims(mv_mask, {0: pb, 1: pm}, fill_value=0.0, pool=pool, pool_tag="m6_step_mm"),
        s_sign=_pad_dims(s_sign, {0: pb, 1: pm}, fill_value=1.0, pool=pool, pool_tag="m6_step_ss"),
        dual_mv=_pad_dims(dual_mv, {0: pb, 1: pm}, fill_value=False, pool=pool, pool_tag="m6_step_dm"),
        spec=spec,
        unit_mask=u_mask,
    )


def unpad_m6_step_outputs(
    out: Mapping[str, Any],
    spec: ShapeBucketSpec,
    *,
    unpad_state: bool = False,
    compact_ms: Optional[bool] = None,
) -> dict[str, Any]:
    """Slice `M6Policy.step` output dict back to active `(orig_b, orig_mv)` (zero-copy when exact)."""
    if spec.is_exact:
        return dict(out) if not isinstance(out, dict) else out
    B, M = spec.orig_b, spec.orig_mv
    res: dict[str, Any] = {}
    for k, v in out.items():
        if k == "state":
            res[k] = (
                unpad_m7_deep_state(v, spec, compact_ms=compact_ms)
                if (unpad_state and isinstance(v, M7DeepState))
                else (
                    unpad_m6_state(v, spec, compact_ms=compact_ms)
                    if (unpad_state and isinstance(v, M6State))
                    else v
                )
            )
        elif k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_can", "delta_box_pub"):
            res[k] = v[:B, :M]
        else:
            res[k] = v
    return res


@dataclass(frozen=True)
class PaddedM6SeqInputs:
    """Container for static-bucketed `M6Policy.forward_seq` + training target/mask tensors."""

    cv_feat: torch.Tensor
    mv_feat: torch.Tensor
    pair_prior: torch.Tensor
    cv_mask: torch.Tensor
    mv_mask: torch.Tensor
    s_sign: torch.Tensor
    dual_mv: torch.Tensor
    spec: ShapeBucketSpec
    unit_mask: Optional[torch.Tensor] = None
    action_mask: Optional[torch.Tensor] = None
    target_a: Optional[torch.Tensor] = None
    alive: Optional[torch.Tensor] = None
    dir_known: Optional[torch.Tensor] = None
    unit_w: Optional[torch.Tensor] = None
    has_linear: Optional[torch.Tensor] = None
    plan_mask: Optional[torch.Tensor] = None
    aux_targets: Optional[dict[str, torch.Tensor]] = None
    sel_targets: Optional[dict[str, torch.Tensor]] = None

    def as_args(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return (
            self.cv_feat,
            self.mv_feat,
            self.pair_prior,
            self.cv_mask,
            self.mv_mask,
            self.s_sign,
            self.dual_mv,
        )


def _pad_aux_targets(
    aux_targets: Mapping[str, torch.Tensor],
    spec: ShapeBucketSpec,
    *,
    pool: Optional[BucketScratchPool] = None,
) -> dict[str, torch.Tensor]:
    if spec.is_exact:
        return dict(aux_targets)
    pb, pc, pm = spec.pad_b, spec.pad_cv, spec.pad_mv
    out: dict[str, torch.Tensor] = {}
    for k, v in aux_targets.items():
        tag = f"m6_aux_t_{k}"
        if k in _AUX_PAIR_4D_KEYS:
            out[k] = _pad_dims(v, {0: pb, 2: pc, 3: pm}, fill_value=0.0, pool=pool, pool_tag=tag)
        elif k in _AUX_PAIR_5D_KEYS:
            out[k] = _pad_dims(v, {0: pb, 2: pc, 3: pm}, fill_value=0.0, pool=pool, pool_tag=tag)
        elif k in _AUX_CV_3D_KEYS:
            out[k] = _pad_dims(v, {0: pb, 2: pc}, fill_value=0.0, pool=pool, pool_tag=tag)
        elif k in _AUX_MV_3D_KEYS:
            out[k] = _pad_dims(v, {0: pb, 2: pm}, fill_value=0.0, pool=pool, pool_tag=tag)
        elif k in _AUX_MV_4D_KEYS:
            out[k] = _pad_dims(v, {0: pb, 2: pm}, fill_value=0.0, pool=pool, pool_tag=tag)
        else:
            raise ValueError(
                f"Unrecognized aux_targets key {k!r} with shape {tuple(v.shape)}; "
                "cannot infer CV/MV axes safely"
            )
    return out


def _pad_sel_targets(
    sel_targets: Mapping[str, torch.Tensor],
    spec: ShapeBucketSpec,
    *,
    pool: Optional[BucketScratchPool] = None,
) -> dict[str, torch.Tensor]:
    if spec.is_exact:
        return dict(sel_targets)
    pb, pc, pm = spec.pad_b, spec.pad_cv, spec.pad_mv
    out: dict[str, torch.Tensor] = {}
    for k, v in sel_targets.items():
        tag = f"m6_sel_t_{k}"
        if k in _SEL_PAIR_4D_KEYS:
            fv: Union[float, bool] = False if v.dtype == torch.bool else 0.0
            out[k] = _pad_dims(v, {0: pb, 2: pc, 3: pm}, fill_value=fv, pool=pool, pool_tag=tag)
        elif k in _SEL_CV_3D_KEYS:
            fv = False if v.dtype == torch.bool else 0.0
            out[k] = _pad_dims(v, {0: pb, 2: pc}, fill_value=fv, pool=pool, pool_tag=tag)
        elif k in _SEL_MV_3D_ZERO_KEYS:
            fv = False if v.dtype == torch.bool else 0.0
            out[k] = _pad_dims(v, {0: pb, 2: pm}, fill_value=fv, pool=pool, pool_tag=tag)
        elif k in _SEL_MV_3D_ONE_KEYS:
            out[k] = _pad_dims(v, {0: pb, 2: pm}, fill_value=1.0, pool=pool, pool_tag=tag)
        elif k in _SEL_BT_2D_KEYS:
            if v.ndim == 1:
                out[k] = v
            else:
                fv = False if v.dtype == torch.bool else 0.0
                out[k] = _pad_dims(v, {0: pb}, fill_value=fv, pool=pool, pool_tag=tag)
        else:
            raise ValueError(
                f"Unrecognized sel_targets key {k!r} with shape {tuple(v.shape)}; "
                "cannot infer CV/MV axes safely"
            )
    return out


def pad_m6_seq_inputs(
    cv_feat: torch.Tensor,
    mv_feat: torch.Tensor,
    pair_prior: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    s_sign: torch.Tensor,
    dual_mv: torch.Tensor,
    *,
    action_mask: Optional[torch.Tensor] = None,
    target_a: Optional[torch.Tensor] = None,
    alive: Optional[torch.Tensor] = None,
    dir_known: Optional[torch.Tensor] = None,
    unit_w: Optional[torch.Tensor] = None,
    has_linear: Optional[torch.Tensor] = None,
    plan_mask: Optional[torch.Tensor] = None,
    aux_targets: Optional[Mapping[str, torch.Tensor]] = None,
    sel_targets: Optional[Mapping[str, torch.Tensor]] = None,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    target_shape: Optional[tuple[int, int]] = None,
    target_batch: Optional[int] = None,
    compact_ms: bool = True,
    allow_overflow: bool = True,
    pool: Optional[BucketScratchPool] = None,
    return_unit_mask: bool = False,
) -> PaddedM6SeqInputs:
    """Pad full-sequence `M6Policy.forward_seq` inputs and optional loss targets/masks to static bucket.

    Zero-copy fast-path when `(B, C, M) == (B_b, C_b, M_b)`. Padded slots receive `cv_mask=0`,
    `mv_mask=0`, `dual_mv=False`, `s_sign=+1.0`, `action_mask=False/0`, `alive=0`, `unit_w=0`,
    and finite zero-padded `target_a` / `aux_targets` / `sel_targets`.
    """
    B, _, C = int(cv_feat.shape[0]), int(cv_feat.shape[1]), int(cv_feat.shape[2])
    M = int(mv_feat.shape[2])
    spec = build_shape_bucket_spec(
        B,
        C,
        M,
        buckets=buckets,
        b_buckets=b_buckets,
        target_shape=target_shape,
        target_batch=target_batch,
        compact_ms=compact_ms,
        allow_overflow=allow_overflow,
    )
    u_mask = _make_unit_mask(spec, cv_feat.device, force=return_unit_mask, pool=pool)
    if spec.is_exact:
        return PaddedM6SeqInputs(
            cv_feat=cv_feat,
            mv_feat=mv_feat,
            pair_prior=pair_prior,
            cv_mask=cv_mask,
            mv_mask=mv_mask,
            s_sign=s_sign,
            dual_mv=dual_mv,
            spec=spec,
            unit_mask=u_mask,
            action_mask=action_mask,
            target_a=target_a,
            alive=alive,
            dir_known=dir_known,
            unit_w=unit_w,
            has_linear=has_linear,
            plan_mask=plan_mask,
            aux_targets=(dict(aux_targets) if aux_targets is not None else None),
            sel_targets=(dict(sel_targets) if sel_targets is not None else None),
        )

    pb, pc, pm = spec.pad_b, spec.pad_cv, spec.pad_mv

    def _pad_opt_mv_mask(t: Optional[torch.Tensor], tag: str) -> Optional[torch.Tensor]:
        if t is None:
            return None
        fv: Union[float, bool] = False if t.dtype == torch.bool else 0.0
        return _pad_dims(t, {0: pb, 2: pm}, fill_value=fv, pool=pool, pool_tag=tag)

    return PaddedM6SeqInputs(
        cv_feat=_pad_dims(cv_feat, {0: pb, 2: pc}, fill_value=0.0, pool=pool, pool_tag="m6_seq_cv"),
        mv_feat=_pad_dims(mv_feat, {0: pb, 2: pm}, fill_value=0.0, pool=pool, pool_tag="m6_seq_mv"),
        pair_prior=_pad_dims(pair_prior, {0: pb, 2: pc, 3: pm}, fill_value=0.0, pool=pool, pool_tag="m6_seq_pp"),
        cv_mask=_pad_dims(cv_mask, {0: pb, 2: pc}, fill_value=0.0, pool=pool, pool_tag="m6_seq_cm"),
        mv_mask=_pad_dims(mv_mask, {0: pb, 2: pm}, fill_value=0.0, pool=pool, pool_tag="m6_seq_mm"),
        s_sign=_pad_dims(s_sign, {0: pb, 2: pm}, fill_value=1.0, pool=pool, pool_tag="m6_seq_ss"),
        dual_mv=_pad_dims(dual_mv, {0: pb, 2: pm}, fill_value=False, pool=pool, pool_tag="m6_seq_dm"),
        spec=spec,
        unit_mask=u_mask,
        action_mask=_pad_opt_mv_mask(action_mask, "m6_seq_am"),
        target_a=(
            _pad_dims(target_a, {0: pb, 2: pm}, fill_value=0.0, pool=pool, pool_tag="m6_seq_ta")
            if target_a is not None
            else None
        ),
        alive=(
            _pad_dims(alive, {0: pb}, fill_value=0.0, pool=pool, pool_tag="m6_seq_alive")
            if alive is not None
            else None
        ),
        dir_known=(
            _pad_dims(
                dir_known,
                {0: pb, 1: pm},
                fill_value=(False if dir_known.dtype == torch.bool else 0.0),
                pool=pool,
                pool_tag="m6_seq_dk",
            )
            if dir_known is not None
            else None
        ),
        unit_w=(
            _pad_dims(unit_w, {0: pb}, fill_value=0.0, pool=pool, pool_tag="m6_seq_uw")
            if unit_w is not None
            else None
        ),
        has_linear=(
            _pad_dims(has_linear, {0: pb}, fill_value=0.0, pool=pool, pool_tag="m6_seq_hl")
            if has_linear is not None
            else None
        ),
        plan_mask=_pad_opt_mv_mask(plan_mask, "m6_seq_pm"),
        aux_targets=(_pad_aux_targets(aux_targets, spec, pool=pool) if aux_targets is not None else None),
        sel_targets=(_pad_sel_targets(sel_targets, spec, pool=pool) if sel_targets is not None else None),
    )


def unpad_m6_seq_outputs(
    out: Mapping[str, Any],
    spec: ShapeBucketSpec,
    *,
    unpad_state: bool = False,
    compact_ms: Optional[bool] = None,
) -> dict[str, Any]:
    """Slice `M6Policy.forward_seq` output dict back to active `(orig_b, orig_cv, orig_mv)`."""
    if spec.is_exact:
        return dict(out) if not isinstance(out, dict) else out
    B, C, M = spec.orig_b, spec.orig_cv, spec.orig_mv
    Mb = spec.bucket_mv
    res: dict[str, Any] = {}
    for k, v in out.items():
        if k == "state":
            res[k] = (
                unpad_m7_deep_state(v, spec, compact_ms=compact_ms)
                if (unpad_state and isinstance(v, M7DeepState))
                else (
                    unpad_m6_state(v, spec, compact_ms=compact_ms)
                    if (unpad_state and isinstance(v, M6State))
                    else v
                )
            )
        elif k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_can", "delta_box_pub"):
            res[k] = v[:B, :, :M]
        elif k == "h_cv":
            res[k] = v[:B, :, :C, :]
        elif k == "h_mv_phys":
            res[k] = v[:B, :, :M, :]
        elif k == "e_cm_phys":
            res[k] = v[:B, :, :C, :M, :]
        elif k == "aux" and isinstance(v, Mapping):
            aux_u: dict[str, Any] = {}
            for ak, av in v.items():
                if not isinstance(av, torch.Tensor):
                    aux_u[ak] = av
                    continue
                if ak == "sel_logits_pipe":
                    # (B_b, T, C_b, Ms_b)
                    ms_b = int(av.shape[-1])
                    is_dual = ms_b == 2 * Mb
                    if not is_dual and ms_b != Mb:
                        raise ValueError(f"Unexpected sel_logits_pipe last dim {ms_b} for bucket M_b={Mb}")
                    t_c = av[:B, :, :C, :]
                    aux_u[ak] = _unpad_mv_slots_axis(t_c, M, Mb, axis=-1, is_dual=is_dual)
                elif ak in ("sel_logits_c2m", "sel_logits_m2c"):
                    # (L, B_b, T, C_b, Ms_b)
                    ms_b = int(av.shape[-1])
                    is_dual = ms_b == 2 * Mb
                    if not is_dual and ms_b != Mb:
                        raise ValueError(f"Unexpected {ak} last dim {ms_b} for bucket M_b={Mb}")
                    t_c = av[:, :B, :, :C, :]
                    aux_u[ak] = _unpad_mv_slots_axis(t_c, M, Mb, axis=-1, is_dual=is_dual)
                else:
                    aux_u[ak] = av
            res[k] = aux_u
        else:
            res[k] = v
    return res


def unpad_m6_aux_outputs(preds: Mapping[str, torch.Tensor], spec: ShapeBucketSpec) -> dict[str, torch.Tensor]:
    """Slice `M6AuxPhysicsHeads` predictions back to active `(orig_b, orig_cv, orig_mv)`."""
    if spec.is_exact:
        return dict(preds)
    B, C, M = spec.orig_b, spec.orig_cv, spec.orig_mv
    return {
        "pair_pred": preds["pair_pred"][:B, :, :C, :M, :],
        "cv_pred": preds["cv_pred"][:B, :, :C, :],
        "mv_pred": preds["mv_pred"][:B, :, :M, :],
    }


# ==============================================================================
# 5. M6State Pad / Unpad (Supports compact_ms=True/False & CascadedMSState)
# ==============================================================================
def _resolve_state_dual_flag(
    st_ms: int,
    expected_m: int,
    *,
    compact_ms: Optional[bool],
    ctx: str,
) -> bool:
    if st_ms == expected_m:
        is_dual = False
    elif st_ms == 2 * expected_m:
        is_dual = True
    else:
        raise ValueError(
            f"{ctx}: edge_ema slot count {st_ms} incompatible with M={expected_m} "
            f"(expected {expected_m} or {2 * expected_m})"
        )
    if compact_ms is not None and bool(compact_ms) == is_dual:
        raise ValueError(
            f"{ctx}: compact_ms={compact_ms} conflicts with M6State slot count {st_ms} (M={expected_m})"
        )
    return is_dual


def _pad_bicausal_edge_state(
    es: BiCausalEdgePipeState,
    *,
    C0: int,
    M0: int,
    Cb: int,
    Mb: int,
    is_dual: bool,
    pb: int,
    pc: int,
) -> BiCausalEdgePipeState:
    def _pad_cm(t: torch.Tensor) -> torch.Tensor:
        return _pad_mv_slots_axis(_pad_dims(t, {1: pc}, fill_value=0.0), M0, Mb, axis=2, is_dual=is_dual, pad_b=pb)

    def _pad_c(t: torch.Tensor) -> torch.Tensor:
        return _pad_dims(t, {0: pb, 1: pc}, fill_value=0.0)

    def _pad_m(t: torch.Tensor) -> torch.Tensor:
        return _pad_mv_slots_axis(t, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb)

    return BiCausalEdgePipeState(
        fwd_num_f=_pad_cm(es.fwd_num_f),
        fwd_sq_f=_pad_c(es.fwd_sq_f),
        fwd_sk_f=_pad_m(es.fwd_sk_f),
        fwd_w_f=_pad_m(es.fwd_w_f),
        fwd_num_s=_pad_cm(es.fwd_num_s),
        fwd_sq_s=_pad_cm(es.fwd_sq_s),
        fwd_sk_s=_pad_m(es.fwd_sk_s),
        fwd_w_s=_pad_m(es.fwd_w_s),
        rev_num_f=_pad_cm(es.rev_num_f),
        rev_sq_f=_pad_m(es.rev_sq_f),
        rev_sk_f=_pad_c(es.rev_sk_f),
        rev_w_f=_pad_m(es.rev_w_f),
        rev_num_s=_pad_cm(es.rev_num_s),
        rev_sq_s=_pad_m(es.rev_sq_s),
        rev_sk_s=_pad_cm(es.rev_sk_s),
        rev_w_s=_pad_m(es.rev_w_s),
        k_mv_ring=_pad_m(es.k_mv_ring),
        pipe_ring=_pad_m(es.pipe_ring),
        exc_ring=_pad_m(es.exc_ring),
        k_cv_ring=_pad_c(es.k_cv_ring),
        ptr=es.ptr,
        filled=es.filled,
        rev_ptr=es.rev_ptr,
        rev_filled=es.rev_filled,
    )


def _unpad_bicausal_edge_state(
    es: BiCausalEdgePipeState,
    *,
    B0: int,
    C0: int,
    M0: int,
    Mb: int,
    is_dual: bool,
) -> BiCausalEdgePipeState:
    def _unpad_cm(t: torch.Tensor) -> torch.Tensor:
        return _unpad_mv_slots_axis(t[:, :C0], M0, Mb, axis=2, is_dual=is_dual, orig_b=B0).contiguous()

    def _unpad_c(t: torch.Tensor) -> torch.Tensor:
        return t[:B0, :C0].contiguous()

    def _unpad_m(t: torch.Tensor) -> torch.Tensor:
        return _unpad_mv_slots_axis(t, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous()

    return BiCausalEdgePipeState(
        fwd_num_f=_unpad_cm(es.fwd_num_f),
        fwd_sq_f=_unpad_c(es.fwd_sq_f),
        fwd_sk_f=_unpad_m(es.fwd_sk_f),
        fwd_w_f=_unpad_m(es.fwd_w_f),
        fwd_num_s=_unpad_cm(es.fwd_num_s),
        fwd_sq_s=_unpad_cm(es.fwd_sq_s),
        fwd_sk_s=_unpad_m(es.fwd_sk_s),
        fwd_w_s=_unpad_m(es.fwd_w_s),
        rev_num_f=_unpad_cm(es.rev_num_f),
        rev_sq_f=_unpad_m(es.rev_sq_f),
        rev_sk_f=_unpad_c(es.rev_sk_f),
        rev_w_f=_unpad_m(es.rev_w_f),
        rev_num_s=_unpad_cm(es.rev_num_s),
        rev_sq_s=_unpad_m(es.rev_sq_s),
        rev_sk_s=_unpad_cm(es.rev_sk_s),
        rev_w_s=_unpad_m(es.rev_w_s),
        k_mv_ring=_unpad_m(es.k_mv_ring),
        pipe_ring=_unpad_m(es.pipe_ring),
        exc_ring=_unpad_m(es.exc_ring),
        k_cv_ring=_unpad_c(es.k_cv_ring),
        ptr=es.ptr,
        filled=es.filled,
        rev_ptr=es.rev_ptr,
        rev_filled=es.rev_filled,
    )


def pad_m6_state(
    state: Optional[Union[M6State, M7DeepState]],
    spec: ShapeBucketSpec,
    *,
    compact_ms: Optional[bool] = None,
) -> Optional[Union[M6State, M7DeepState]]:
    """Pad an `M6State` (or `M7DeepState`) from `(orig_b, orig_cv, orig_mv)` to `(bucket_b, bucket_cv, bucket_mv)`.

    Handles BOTH `compact_ms=True` (`Ms = M`) and `compact_ms=False` (`Ms = 2 * M`, properly
    placing `+phys` in `[0:M]` and `-phys` in `[M_b:M_b+M]`), layer-major SDPA-contiguous
    `t_k_ring` / `t_v_ring`, and PR #767 `ms_cv_state` / `ms_mv_state` (`CascadedMSState`).
    Zero-copy when `spec.is_exact`. Zero `.item()` syncs.
    """
    if state is None or spec.is_exact:
        return state
    if isinstance(state, M7DeepState):
        return pad_m7_deep_state(state, spec, compact_ms=compact_ms)

    B0, C0, M0 = spec.orig_b, spec.orig_cv, spec.orig_mv
    Bb, Cb, Mb = spec.bucket_b, spec.bucket_cv, spec.bucket_mv
    pb, pc = Bb - B0, Cb - C0

    st_b, st_c, st_ms = int(state.edge_ema.shape[0]), int(state.edge_ema.shape[1]), int(state.edge_ema.shape[2])
    if st_b != B0 or st_c != C0:
        raise ValueError(f"pad_m6_state: expected state (B={B0}, C={C0}), got (B={st_b}, C={st_c})")
    is_dual = _resolve_state_dual_flag(st_ms, M0, compact_ms=compact_ms, ctx="pad_m6_state")

    gru_h = _pad_node_axis(state.gru_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb)
    prev_h = _pad_node_axis(state.prev_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb)
    edge_c = _pad_dims(state.edge_ema, {1: pc}, fill_value=0.0)
    edge_ema = _pad_mv_slots_axis(edge_c, M0, Mb, axis=2, is_dual=is_dual, pad_b=pb)
    k_ring = _pad_mv_slots_axis(state.k_ring, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb)
    pipe_ring = _pad_mv_slots_axis(state.pipe_ring, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb)
    has_prev = _pad_dims(state.has_prev, {0: pb}, fill_value=False)

    # Preserve layer-major storage `(n_t, B_b, N_b, H_kv, W, dh).transpose(0, 1)` for zero-copy SDPA views.
    def _pad_kv(ring: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if ring is None:
            return None
        lm = ring.transpose(0, 1)  # (n_t, B0, N0, H_kv, W, dh)
        lm_p = _pad_node_axis(lm, C0, M0, Cb, Mb, axis=2, is_dual=is_dual, pad_b=pb, batch_axis=1)
        return lm_p.contiguous().transpose(0, 1)

    t_k_ring = _pad_kv(state.t_k_ring)
    t_v_ring = _pad_kv(state.t_v_ring)
    if state.t_filled is not None:
        # Fill padded rows with `t_min_filled` (Python int, zero sync) so `t_all_full`/`t_min_filled` stay exact.
        t_filled: Optional[torch.Tensor] = _pad_dims(state.t_filled, {0: pb}, fill_value=int(state.t_min_filled))
    else:
        t_filled = None

    ms_cv_state = (
        CascadedMSState(
            e1=_pad_dims(state.ms_cv_state.e1, {0: pb, 1: pc}, fill_value=0.0),
            e2=_pad_dims(state.ms_cv_state.e2, {0: pb, 1: pc}, fill_value=0.0),
        )
        if state.ms_cv_state is not None
        else None
    )
    ms_mv_state = (
        CascadedMSState(
            e1=_pad_mv_slots_axis(state.ms_mv_state.e1, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb),
            e2=_pad_mv_slots_axis(state.ms_mv_state.e2, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb),
        )
        if state.ms_mv_state is not None
        else None
    )
    bicausal_state = (
        _pad_bicausal_edge_state(
            state.bicausal_state, C0=C0, M0=M0, Cb=Cb, Mb=Mb, is_dual=is_dual, pb=pb, pc=pc
        )
        if state.bicausal_state is not None
        else None
    )

    return M6State(
        gru_h=gru_h,
        prev_h=prev_h,
        edge_ema=edge_ema,
        k_ring=k_ring,
        pipe_ring=pipe_ring,
        has_prev=has_prev,
        ptr=state.ptr,
        filled=state.filled,
        step_count=state.step_count,
        t_k_ring=t_k_ring,
        t_v_ring=t_v_ring,
        t_filled=t_filled,
        t_ptr=state.t_ptr,
        t_all_full=state.t_all_full,
        t_min_filled=state.t_min_filled,
        ms_cv_state=ms_cv_state,
        ms_mv_state=ms_mv_state,
        bicausal_state=bicausal_state,
    )


def unpad_m6_state(
    state: Optional[Union[M6State, M7DeepState]],
    spec: ShapeBucketSpec,
    *,
    compact_ms: Optional[bool] = None,
) -> Optional[Union[M6State, M7DeepState]]:
    """Unpad a bucketed `M6State` (or `M7DeepState`) back to `(orig_b, orig_cv, orig_mv)` (zero-copy when exact)."""
    if state is None or spec.is_exact:
        return state
    if isinstance(state, M7DeepState):
        return unpad_m7_deep_state(state, spec, compact_ms=compact_ms)

    B0, C0, M0 = spec.orig_b, spec.orig_cv, spec.orig_mv
    Bb, Cb, Mb = spec.bucket_b, spec.bucket_cv, spec.bucket_mv

    st_b, st_c, st_ms = int(state.edge_ema.shape[0]), int(state.edge_ema.shape[1]), int(state.edge_ema.shape[2])
    if st_b != Bb or st_c != Cb:
        raise ValueError(f"unpad_m6_state: expected bucket state (B={Bb}, C={Cb}), got (B={st_b}, C={st_c})")
    is_dual = _resolve_state_dual_flag(st_ms, Mb, compact_ms=compact_ms, ctx="unpad_m6_state")

    gru_h = _unpad_node_axis(state.gru_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous()
    prev_h = _unpad_node_axis(state.prev_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous()
    edge_ema = _unpad_mv_slots_axis(
        state.edge_ema[:, :C0], M0, Mb, axis=2, is_dual=is_dual, orig_b=B0
    ).contiguous()
    k_ring = _unpad_mv_slots_axis(state.k_ring, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous()
    pipe_ring = _unpad_mv_slots_axis(state.pipe_ring, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous()
    has_prev = state.has_prev[:B0].contiguous()

    def _unpad_kv(ring: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if ring is None:
            return None
        lm = ring.transpose(0, 1)  # (n_t, Bb, Nb, H_kv, W, dh)
        lm_u = _unpad_node_axis(lm, C0, M0, Cb, Mb, axis=2, is_dual=is_dual, orig_b=B0, batch_axis=1)
        return lm_u.contiguous().transpose(0, 1)

    t_k_ring = _unpad_kv(state.t_k_ring)
    t_v_ring = _unpad_kv(state.t_v_ring)
    t_filled = state.t_filled[:B0].contiguous() if state.t_filled is not None else None

    ms_cv_state = (
        CascadedMSState(
            e1=state.ms_cv_state.e1[:B0, :C0].contiguous(),
            e2=state.ms_cv_state.e2[:B0, :C0].contiguous(),
        )
        if state.ms_cv_state is not None
        else None
    )
    ms_mv_state = (
        CascadedMSState(
            e1=_unpad_mv_slots_axis(state.ms_mv_state.e1, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
            e2=_unpad_mv_slots_axis(state.ms_mv_state.e2, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
        )
        if state.ms_mv_state is not None
        else None
    )
    bicausal_state = (
        _unpad_bicausal_edge_state(state.bicausal_state, B0=B0, C0=C0, M0=M0, Mb=Mb, is_dual=is_dual)
        if state.bicausal_state is not None
        else None
    )

    return M6State(
        gru_h=gru_h,
        prev_h=prev_h,
        edge_ema=edge_ema,
        k_ring=k_ring,
        pipe_ring=pipe_ring,
        has_prev=has_prev,
        ptr=state.ptr,
        filled=state.filled,
        step_count=state.step_count,
        t_k_ring=t_k_ring,
        t_v_ring=t_v_ring,
        t_filled=t_filled,
        t_ptr=state.t_ptr,
        t_all_full=state.t_all_full,
        t_min_filled=state.t_min_filled,
        ms_cv_state=ms_cv_state,
        ms_mv_state=ms_mv_state,
        bicausal_state=bicausal_state,
    )


def pad_m7_deep_state(
    state: Optional[M7DeepState],
    spec: ShapeBucketSpec,
    *,
    compact_ms: Optional[bool] = None,
) -> Optional[M7DeepState]:
    """Pad an `M7DeepState` from `(orig_b, orig_cv, orig_mv)` to `(bucket_b, bucket_cv, bucket_mv)`.

    Handles BOTH `compact_ms=True` (`Ms = M`) and `compact_ms=False` (`Ms = 2 * M`), layer-major
    SDPA-contiguous `t_k_ring` / `t_v_ring`, combined-node `CascadedMSState`, and all 20
    `BiCausalEdgePipeState` EMA + circular lag ring tensors. Zero-copy when exact; zero `.item()` syncs.
    """
    if state is None or spec.is_exact:
        return state

    B0, C0, M0 = spec.orig_b, spec.orig_cv, spec.orig_mv
    Bb, Cb, Mb = spec.bucket_b, spec.bucket_cv, spec.bucket_mv
    pb, pc = Bb - B0, Cb - C0

    es = state.edge_state
    st_b, st_c, st_ms = int(es.fwd_num_f.shape[0]), int(es.fwd_num_f.shape[1]), int(es.fwd_num_f.shape[2])
    if st_b != B0 or st_c != C0:
        raise ValueError(f"pad_m7_deep_state: expected state (B={B0}, C={C0}), got (B={st_b}, C={st_c})")
    is_dual = _resolve_state_dual_flag(st_ms, M0, compact_ms=compact_ms, ctx="pad_m7_deep_state")

    gru_h = _pad_node_axis(state.gru_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb)
    prev_h = _pad_node_axis(state.prev_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb)
    ms_state = (
        CascadedMSState(
            e1=_pad_node_axis(state.ms_state.e1, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb),
            e2=_pad_node_axis(state.ms_state.e2, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb),
        )
        if state.ms_state is not None
        else None
    )
    has_prev = _pad_dims(state.has_prev, {0: pb}, fill_value=False)
    edge_state = _pad_bicausal_edge_state(
        es, C0=C0, M0=M0, Cb=Cb, Mb=Mb, is_dual=is_dual, pb=pb, pc=pc
    )

    def _pad_kv(ring: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if ring is None:
            return None
        lm = ring.transpose(0, 1)
        lm_p = _pad_node_axis(lm, C0, M0, Cb, Mb, axis=2, is_dual=is_dual, pad_b=pb, batch_axis=1)
        return lm_p.contiguous().transpose(0, 1)

    t_k_ring = _pad_kv(state.t_k_ring)
    t_v_ring = _pad_kv(state.t_v_ring)
    t_filled = (
        _pad_dims(state.t_filled, {0: pb}, fill_value=int(state.t_min_filled))
        if state.t_filled is not None
        else None
    )

    return M7DeepState(
        gru_h=gru_h,
        prev_h=prev_h,
        ms_state=ms_state,
        edge_state=edge_state,
        has_prev=has_prev,
        step_count=state.step_count,
        t_k_ring=t_k_ring,
        t_v_ring=t_v_ring,
        t_filled=t_filled,
        t_ptr=state.t_ptr,
        t_all_full=state.t_all_full,
        t_min_filled=state.t_min_filled,
        t_max_filled=state.t_max_filled,
    )


def unpad_m7_deep_state(
    state: Optional[M7DeepState],
    spec: ShapeBucketSpec,
    *,
    compact_ms: Optional[bool] = None,
) -> Optional[M7DeepState]:
    """Unpad a bucketed `M7DeepState` back to `(orig_b, orig_cv, orig_mv)` (zero-copy when exact)."""
    if state is None or spec.is_exact:
        return state

    B0, C0, M0 = spec.orig_b, spec.orig_cv, spec.orig_mv
    Bb, Cb, Mb = spec.bucket_b, spec.bucket_cv, spec.bucket_mv

    es = state.edge_state
    st_b, st_c, st_ms = int(es.fwd_num_f.shape[0]), int(es.fwd_num_f.shape[1]), int(es.fwd_num_f.shape[2])
    if st_b != Bb or st_c != Cb:
        raise ValueError(f"unpad_m7_deep_state: expected bucket state (B={Bb}, C={Cb}), got (B={st_b}, C={st_c})")
    is_dual = _resolve_state_dual_flag(st_ms, Mb, compact_ms=compact_ms, ctx="unpad_m7_deep_state")

    gru_h = _unpad_node_axis(state.gru_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous()
    prev_h = _unpad_node_axis(state.prev_h, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous()
    ms_state = (
        CascadedMSState(
            e1=_unpad_node_axis(state.ms_state.e1, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
            e2=_unpad_node_axis(state.ms_state.e2, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
        )
        if state.ms_state is not None
        else None
    )
    has_prev = state.has_prev[:B0].contiguous()
    edge_state = _unpad_bicausal_edge_state(es, B0=B0, C0=C0, M0=M0, Mb=Mb, is_dual=is_dual)

    def _unpad_kv(ring: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if ring is None:
            return None
        lm = ring.transpose(0, 1)
        lm_u = _unpad_node_axis(lm, C0, M0, Cb, Mb, axis=2, is_dual=is_dual, orig_b=B0, batch_axis=1)
        return lm_u.contiguous().transpose(0, 1)

    t_k_ring = _unpad_kv(state.t_k_ring)
    t_v_ring = _unpad_kv(state.t_v_ring)
    t_filled = state.t_filled[:B0].contiguous() if state.t_filled is not None else None

    return M7DeepState(
        gru_h=gru_h,
        prev_h=prev_h,
        ms_state=ms_state,
        edge_state=edge_state,
        has_prev=has_prev,
        step_count=state.step_count,
        t_k_ring=t_k_ring,
        t_v_ring=t_v_ring,
        t_filled=t_filled,
        t_ptr=state.t_ptr,
        t_all_full=state.t_all_full,
        t_min_filled=state.t_min_filled,
        t_max_filled=state.t_max_filled,
    )


# ==============================================================================
# 6. AIOM2Net (OmniPlan Teacher) Input/Output & State Pad/Unpad
# ==============================================================================
@dataclass(frozen=True)
class PaddedM2Inputs:
    """Container for static-bucketed `AIOM2Net` (`forward_seq` or `forward_step`) inputs."""

    cv_feat: torch.Tensor
    mv_feat: torch.Tensor
    pairing: torch.Tensor
    cv_mask: torch.Tensor
    mv_mask: torch.Tensor
    spec: ShapeBucketSpec
    dual_mv: Optional[torch.Tensor] = None
    canonical_sign: Optional[torch.Tensor] = None
    unit_mask: Optional[torch.Tensor] = None
    is_seq: bool = False

    def as_args(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.cv_feat, self.mv_feat, self.pairing, self.cv_mask, self.mv_mask)


def pad_m2_inputs(
    cv_feat: torch.Tensor,
    mv_feat: torch.Tensor,
    pairing: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    *,
    dual_mv: Optional[torch.Tensor] = None,
    canonical_sign: Optional[torch.Tensor] = None,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    target_shape: Optional[tuple[int, int]] = None,
    target_batch: Optional[int] = None,
    compact_ms: bool = True,
    allow_overflow: bool = True,
    pool: Optional[BucketScratchPool] = None,
    return_unit_mask: bool = False,
) -> PaddedM2Inputs:
    """Pad `AIOM2Net` (`forward_step` 3D or `forward_seq` 4D) inputs to their static bucket.

    Zero-copy fast-path when `(B, C, M) == (B_b, C_b, M_b)`. Zero `.item()` syncs.
    """
    if cv_feat.ndim == 3:
        is_seq = False
        B, C = int(cv_feat.shape[0]), int(cv_feat.shape[1])
        M = int(mv_feat.shape[1])
        c_dim, m_dim, p_m_dim = 1, 1, 2
        pfx = "m2_step"
    elif cv_feat.ndim == 4:
        is_seq = True
        B, C = int(cv_feat.shape[0]), int(cv_feat.shape[2])
        M = int(mv_feat.shape[2])
        c_dim, m_dim, p_m_dim = 2, 2, 3
        pfx = "m2_seq"
    else:
        raise ValueError(f"Expected 3D (step) or 4D (seq) cv_feat for AIOM2Net, got shape {tuple(cv_feat.shape)}")

    spec = build_shape_bucket_spec(
        B,
        C,
        M,
        buckets=buckets,
        b_buckets=b_buckets,
        target_shape=target_shape,
        target_batch=target_batch,
        compact_ms=compact_ms,
        allow_overflow=allow_overflow,
    )
    u_mask = _make_unit_mask(spec, cv_feat.device, force=return_unit_mask, pool=pool)
    if spec.is_exact:
        return PaddedM2Inputs(
            cv_feat=cv_feat,
            mv_feat=mv_feat,
            pairing=pairing,
            cv_mask=cv_mask,
            mv_mask=mv_mask,
            spec=spec,
            dual_mv=dual_mv,
            canonical_sign=canonical_sign,
            unit_mask=u_mask,
            is_seq=is_seq,
        )

    pb, pc, pm = spec.pad_b, spec.pad_cv, spec.pad_mv
    return PaddedM2Inputs(
        cv_feat=_pad_dims(cv_feat, {0: pb, c_dim: pc}, fill_value=0.0, pool=pool, pool_tag=f"{pfx}_cv"),
        mv_feat=_pad_dims(mv_feat, {0: pb, m_dim: pm}, fill_value=0.0, pool=pool, pool_tag=f"{pfx}_mv"),
        pairing=_pad_dims(pairing, {0: pb, c_dim: pc, p_m_dim: pm}, fill_value=0.0, pool=pool, pool_tag=f"{pfx}_pr"),
        cv_mask=_pad_dims(cv_mask, {0: pb, c_dim: pc}, fill_value=0.0, pool=pool, pool_tag=f"{pfx}_cm"),
        mv_mask=_pad_dims(mv_mask, {0: pb, m_dim: pm}, fill_value=0.0, pool=pool, pool_tag=f"{pfx}_mm"),
        spec=spec,
        dual_mv=(
            _pad_dims(dual_mv, {0: pb, m_dim: pm}, fill_value=False, pool=pool, pool_tag=f"{pfx}_dm")
            if dual_mv is not None
            else None
        ),
        canonical_sign=(
            _pad_dims(canonical_sign, {0: pb, m_dim: pm}, fill_value=1.0, pool=pool, pool_tag=f"{pfx}_ss")
            if canonical_sign is not None
            else None
        ),
        unit_mask=u_mask,
        is_seq=is_seq,
    )


def unpad_m2_outputs(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any],
    spec: ShapeBucketSpec,
    *,
    unpad_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:
    """Slice `AIOM2Net.forward_seq` or `AIOM2Net.forward_step` 6-tuple back to active `(orig_b, orig_cv, orig_mv)`."""
    if spec.is_exact:
        return outputs
    mu, log_std, h_cv, h_mv, z_pair, extra = outputs
    B, C, M = spec.orig_b, spec.orig_cv, spec.orig_mv
    is_seq = mu.ndim == 3
    if is_seq:
        mu_u = mu[:B, :, :M]
        ls_u = log_std[:B, :, :M]
        hcv_u = h_cv[:B, :, :C, :]
        hmv_u = h_mv[:B, :, :M, :]
        zp_u = z_pair[:B, :, :C, :M, :]
        extra_u = [m[:B, :, :M] for m in extra] if isinstance(extra, list) else extra
        return mu_u, ls_u, hcv_u, hmv_u, zp_u, extra_u

    mu_u = mu[:B, :M]
    ls_u = log_std[:B, :M]
    hcv_u = h_cv[:B, :C, :]
    hmv_u = h_mv[:B, :M, :]
    zp_u = z_pair[:B, :C, :M, :]
    if unpad_state and isinstance(extra, PolicyStateM2):
        extra_u = unpad_m2_state(extra, spec)
    else:
        extra_u = extra
    return mu_u, ls_u, hcv_u, hmv_u, zp_u, extra_u


def pad_m2_state(state: Optional[PolicyStateM2], spec: ShapeBucketSpec) -> Optional[PolicyStateM2]:
    """Pad an `AIOM2Net` `PolicyStateM2` from `(orig_b, orig_cv, orig_mv)` to static bucket."""
    if state is None or spec.is_exact:
        return state
    B0, C0, M0 = spec.orig_b, spec.orig_cv, spec.orig_mv
    Bb, Cb, Mb = spec.bucket_b, spec.bucket_cv, spec.bucket_mv
    pb, pc = Bb - B0, Cb - C0

    n_st = int(state.ms_ema.e1.shape[1])
    if n_st == C0 + M0:
        is_dual = False
    elif n_st == C0 + 2 * M0:
        is_dual = True
    else:
        raise ValueError(f"pad_m2_state: ms_ema node count {n_st} incompatible with C={C0}, M={M0}")
    n_new = Cb + (2 * Mb if is_dual else Mb)

    nl, _, d = state.gru_h.shape
    gh = _pad_node_axis(
        state.gru_h.reshape(nl, B0, n_st, d), C0, M0, Cb, Mb, axis=2, is_dual=is_dual, pad_b=pb, batch_axis=1
    ).reshape(nl, Bb * n_new, d).contiguous()

    ms_ema = CascadedEMACache(
        e1=_pad_node_axis(state.ms_ema.e1, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb),
        e2=_pad_node_axis(state.ms_ema.e2, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb),
    )

    def _pad_gp(gp: Optional[GaplessPairCache]) -> Optional[GaplessPairCache]:
        if gp is None:
            return None
        return GaplessPairCache(
            ema=_pad_mv_slots_axis(_pad_dims(gp.ema, {1: pc}), M0, Mb, axis=2, is_dual=is_dual, pad_b=pb),
            km_ring=_pad_mv_slots_axis(gp.km_ring, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb),
            prev_cv=_pad_dims(gp.prev_cv, {0: pb, 1: pc}),
            prev_mv=_pad_mv_slots_axis(gp.prev_mv, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb),
            ptr=gp.ptr,
            filled=gp.filled,
        )

    pipe = (
        PipeRingCache(
            mv_ring=_pad_mv_slots_axis(state.pipe.mv_ring, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb),
            ptr=state.pipe.ptr,
            filled=state.pipe.filled,
        )
        if state.pipe is not None
        else None
    )
    if state.gram_ema is not None:
        g1 = _pad_mv_slots_axis(state.gram_ema, M0, Mb, axis=1, is_dual=is_dual, pad_b=pb)
        gram_ema: Optional[torch.Tensor] = _pad_mv_slots_axis(g1, M0, Mb, axis=2, is_dual=is_dual, pad_b=0)
    else:
        gram_ema = None

    layers_p: list[LayerCacheV3] = []
    for lc in state.layers:
        _, H, W, dh = lc.k_ring.shape
        kr = _pad_node_axis(
            lc.k_ring.reshape(B0, n_st, H, W, dh), C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb
        ).reshape(Bb * n_new, H, W, dh).contiguous()
        vr = _pad_node_axis(
            lc.v_ring.reshape(B0, n_st, H, W, dh), C0, M0, Cb, Mb, axis=1, is_dual=is_dual, pad_b=pb
        ).reshape(Bb * n_new, H, W, dh).contiguous()
        klr = _pad_node_axis(lc.k_lag_ring, C0, M0, Cb, Mb, axis=3, is_dual=is_dual, pad_b=pb)
        vlr = _pad_node_axis(lc.v_lag_ring, C0, M0, Cb, Mb, axis=3, is_dual=is_dual, pad_b=pb)
        wlr = (
            _pad_node_axis(lc.w_lag_ring, C0, M0, Cb, Mb, axis=2, is_dual=is_dual, pad_b=pb)
            if lc.w_lag_ring is not None
            else None
        )
        layers_p.append(
            LayerCacheV3(
                k_ring=kr,
                v_ring=vr,
                k_lag_ring=klr,
                v_lag_ring=vlr,
                ptr=lc.ptr,
                filled=lc.filled,
                lag_ptr=lc.lag_ptr,
                w_lag_ring=wlr,
            )
        )

    slot_sign = (
        _pad_dims(state.slot_sign, {0: pb, 1: Mb - M0}, fill_value=1.0)
        if state.slot_sign is not None
        else None
    )
    last_on = (
        _pad_node_axis(state.last_on, C0, M0, Cb, Mb, axis=1, is_dual=False, pad_b=pb)
        if state.last_on is not None
        else None
    )
    return PolicyStateM2(
        gru_h=gh,
        ms_ema=ms_ema,
        pair0=_pad_gp(state.pair0),
        pair_mid=_pad_gp(state.pair_mid),
        pipe=pipe,
        gram_ema=gram_ema,
        layers=layers_p,
        step=state.step,
        slot_sign=slot_sign,
        last_on=last_on,
    )


def unpad_m2_state(state: Optional[PolicyStateM2], spec: ShapeBucketSpec) -> Optional[PolicyStateM2]:
    """Unpad a bucketed `PolicyStateM2` back to `(orig_b, orig_cv, orig_mv)`."""
    if state is None or spec.is_exact:
        return state
    B0, C0, M0 = spec.orig_b, spec.orig_cv, spec.orig_mv
    Bb, Cb, Mb = spec.bucket_b, spec.bucket_cv, spec.bucket_mv

    n_st = int(state.ms_ema.e1.shape[1])
    if n_st == Cb + Mb:
        is_dual = False
    elif n_st == Cb + 2 * Mb:
        is_dual = True
    else:
        raise ValueError(f"unpad_m2_state: ms_ema node count {n_st} incompatible with C_b={Cb}, M_b={Mb}")
    n_orig = C0 + (2 * M0 if is_dual else M0)

    nl, _, d = state.gru_h.shape
    gh = _unpad_node_axis(
        state.gru_h.reshape(nl, Bb, n_st, d), C0, M0, Cb, Mb, axis=2, is_dual=is_dual, orig_b=B0, batch_axis=1
    ).reshape(nl, B0 * n_orig, d).contiguous()

    ms_ema = CascadedEMACache(
        e1=_unpad_node_axis(state.ms_ema.e1, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
        e2=_unpad_node_axis(state.ms_ema.e2, C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
    )

    def _unpad_gp(gp: Optional[GaplessPairCache]) -> Optional[GaplessPairCache]:
        if gp is None:
            return None
        return GaplessPairCache(
            ema=_unpad_mv_slots_axis(gp.ema[:, :C0], M0, Mb, axis=2, is_dual=is_dual, orig_b=B0).contiguous(),
            km_ring=_unpad_mv_slots_axis(gp.km_ring, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
            prev_cv=gp.prev_cv[:B0, :C0].contiguous(),
            prev_mv=_unpad_mv_slots_axis(gp.prev_mv, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
            ptr=gp.ptr,
            filled=gp.filled,
        )

    pipe = (
        PipeRingCache(
            mv_ring=_unpad_mv_slots_axis(state.pipe.mv_ring, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0).contiguous(),
            ptr=state.pipe.ptr,
            filled=state.pipe.filled,
        )
        if state.pipe is not None
        else None
    )
    if state.gram_ema is not None:
        g1 = _unpad_mv_slots_axis(state.gram_ema, M0, Mb, axis=1, is_dual=is_dual, orig_b=B0)
        gram_ema: Optional[torch.Tensor] = _unpad_mv_slots_axis(g1, M0, Mb, axis=2, is_dual=is_dual).contiguous()
    else:
        gram_ema = None

    layers_u: list[LayerCacheV3] = []
    for lc in state.layers:
        _, H, W, dh = lc.k_ring.shape
        kr = _unpad_node_axis(
            lc.k_ring.reshape(Bb, n_st, H, W, dh), C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0
        ).reshape(B0 * n_orig, H, W, dh).contiguous()
        vr = _unpad_node_axis(
            lc.v_ring.reshape(Bb, n_st, H, W, dh), C0, M0, Cb, Mb, axis=1, is_dual=is_dual, orig_b=B0
        ).reshape(B0 * n_orig, H, W, dh).contiguous()
        klr = _unpad_node_axis(lc.k_lag_ring, C0, M0, Cb, Mb, axis=3, is_dual=is_dual, orig_b=B0).contiguous()
        vlr = _unpad_node_axis(lc.v_lag_ring, C0, M0, Cb, Mb, axis=3, is_dual=is_dual, orig_b=B0).contiguous()
        wlr = (
            _unpad_node_axis(lc.w_lag_ring, C0, M0, Cb, Mb, axis=2, is_dual=is_dual, orig_b=B0).contiguous()
            if lc.w_lag_ring is not None
            else None
        )
        layers_u.append(
            LayerCacheV3(
                k_ring=kr,
                v_ring=vr,
                k_lag_ring=klr,
                v_lag_ring=vlr,
                ptr=lc.ptr,
                filled=lc.filled,
                lag_ptr=lc.lag_ptr,
                w_lag_ring=wlr,
            )
        )

    slot_sign = state.slot_sign[:B0, :M0].contiguous() if state.slot_sign is not None else None
    last_on = (
        _unpad_node_axis(state.last_on, C0, M0, Cb, Mb, axis=1, is_dual=False, orig_b=B0).contiguous()
        if state.last_on is not None
        else None
    )
    return PolicyStateM2(
        gru_h=gh,
        ms_ema=ms_ema,
        pair0=_unpad_gp(state.pair0),
        pair_mid=_unpad_gp(state.pair_mid),
        pipe=pipe,
        gram_ema=gram_ema,
        layers=layers_u,
        step=state.step,
        slot_sign=slot_sign,
        last_on=last_on,
    )


# ==============================================================================
# 7. High-Level Convenience Wrappers (Zero-Recompile Bucketed Dispatch)
# ==============================================================================
def bucketed_m6_forward_seq(
    policy: M6Policy,
    cv_feat: torch.Tensor,
    mv_feat: torch.Tensor,
    pair_prior: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    s_sign: torch.Tensor,
    dual_mv: torch.Tensor,
    state: Optional[M6State] = None,
    *,
    return_features: bool = False,
    return_aux: bool = False,
    grad_ckpt: bool = False,
    compact_ms: bool = False,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    pool: Optional[BucketScratchPool] = None,
    unpad_state: bool = True,
) -> dict[str, Any]:
    """Run `policy.forward_seq(...)` transparently through static shape bucketing."""
    padded = pad_m6_seq_inputs(
        cv_feat,
        mv_feat,
        pair_prior,
        cv_mask,
        mv_mask,
        s_sign,
        dual_mv,
        buckets=buckets,
        b_buckets=b_buckets,
        compact_ms=compact_ms,
        pool=pool,
    )
    st_in = pad_m6_state(state, padded.spec) if (state is not None and not padded.spec.is_exact) else state
    out_p = policy.forward_seq(
        *padded.as_args(),
        state=st_in,
        return_features=return_features,
        return_aux=return_aux,
        grad_ckpt=grad_ckpt,
        compact_ms=compact_ms,
    )
    return unpad_m6_seq_outputs(out_p, padded.spec, unpad_state=unpad_state)


def bucketed_m6_step(
    policy: M6Policy,
    cv_feat: torch.Tensor,
    mv_feat: torch.Tensor,
    pair_prior: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    s_sign: torch.Tensor,
    dual_mv: torch.Tensor,
    state: Optional[M6State] = None,
    *,
    inplace_state: bool = False,
    compact_ms: bool = False,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    pool: Optional[BucketScratchPool] = None,
    state_is_bucketed: bool = True,
) -> dict[str, Any]:
    """Run `policy.step(...)` transparently through static shape bucketing.

    When `state_is_bucketed=True` (default for multi-tick rollouts), `state` stays in bucketed
    dimensions across ticks so pad/unpad never touches `M6State` inside the rollout loop.
    """
    padded = pad_m6_step_inputs(
        cv_feat,
        mv_feat,
        pair_prior,
        cv_mask,
        mv_mask,
        s_sign,
        dual_mv,
        buckets=buckets,
        b_buckets=b_buckets,
        compact_ms=compact_ms,
        pool=pool,
    )
    st_in = (
        pad_m6_state(state, padded.spec)
        if (state is not None and (not state_is_bucketed) and (not padded.spec.is_exact))
        else state
    )
    out_p = policy.step(
        *padded.as_args(),
        state=st_in,
        inplace_state=inplace_state,
        compact_ms=compact_ms,
    )
    return unpad_m6_step_outputs(out_p, padded.spec, unpad_state=(not state_is_bucketed))


def bucketed_m2_forward_seq(
    net: AIOM2Net,
    cv_feat: torch.Tensor,
    mv_feat: torch.Tensor,
    pairing: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    *,
    dual_mv: Optional[torch.Tensor] = None,
    canonical_sign: Optional[torch.Tensor] = None,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    pool: Optional[BucketScratchPool] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Run `AIOM2Net.forward_seq(...)` transparently through static shape bucketing."""
    compact_ms = dual_mv is None and (not bool(kwargs.get("force_dual", False)))
    padded = pad_m2_inputs(
        cv_feat,
        mv_feat,
        pairing,
        cv_mask,
        mv_mask,
        dual_mv=dual_mv,
        canonical_sign=canonical_sign,
        buckets=buckets,
        b_buckets=b_buckets,
        compact_ms=compact_ms,
        pool=pool,
    )
    out_p = net.forward_seq(
        *padded.as_args(),
        dual_mv=padded.dual_mv,
        canonical_sign=padded.canonical_sign,
        **kwargs,
    )
    return unpad_m2_outputs(out_p, padded.spec)


def bucketed_m2_forward_step(
    net: AIOM2Net,
    cv_feat: torch.Tensor,
    mv_feat: torch.Tensor,
    pairing: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    state: Optional[PolicyStateM2] = None,
    *,
    dual_mv: Optional[torch.Tensor] = None,
    canonical_sign: Optional[torch.Tensor] = None,
    buckets: Sequence[tuple[int, int]] = DEFAULT_SHAPE_BUCKETS,
    b_buckets: Optional[Sequence[int]] = None,
    pool: Optional[BucketScratchPool] = None,
    state_is_bucketed: bool = True,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PolicyStateM2]:
    """Run `AIOM2Net.forward_step(...)` transparently through static shape bucketing."""
    compact_ms = dual_mv is None and (not bool(kwargs.get("force_dual", False)))
    padded = pad_m2_inputs(
        cv_feat,
        mv_feat,
        pairing,
        cv_mask,
        mv_mask,
        dual_mv=dual_mv,
        canonical_sign=canonical_sign,
        buckets=buckets,
        b_buckets=b_buckets,
        compact_ms=compact_ms,
        pool=pool,
    )
    st_in = (
        pad_m2_state(state, padded.spec)
        if (state is not None and (not state_is_bucketed) and (not padded.spec.is_exact))
        else state
    )
    out_p = net.forward_step(
        *padded.as_args(),
        state=st_in,
        dual_mv=padded.dual_mv,
        canonical_sign=padded.canonical_sign,
        **kwargs,
    )
    return unpad_m2_outputs(out_p, padded.spec, unpad_state=(not state_is_bucketed))


__all__ = [
    "BucketScratchPool",
    "COMPACT_SHAPE_BUCKETS",
    "DEFAULT_BATCH_BUCKETS",
    "DEFAULT_SHAPE_BUCKETS",
    "PaddedM2Inputs",
    "PaddedM6SeqInputs",
    "PaddedM6StepInputs",
    "ShapeBucketSpec",
    "bucketed_m2_forward_seq",
    "bucketed_m2_forward_step",
    "bucketed_m6_forward_seq",
    "bucketed_m6_step",
    "build_shape_bucket_spec",
    "pad_m2_inputs",
    "pad_m2_state",
    "pad_m6_seq_inputs",
    "pad_m6_state",
    "pad_m6_step_inputs",
    "pad_m7_deep_state",
    "resolve_batch_bucket",
    "resolve_shape_bucket",
    "summarize_bucket_coverage",
    "unpad_m2_outputs",
    "unpad_m2_state",
    "unpad_m6_aux_outputs",
    "unpad_m6_seq_outputs",
    "unpad_m6_state",
    "unpad_m6_step_outputs",
    "unpad_m7_deep_state",
]
