"""Comprehensive verification suite for Static Shape Bucketing (`aio/m6/shape_bucket.py`).

Covers:
  1. Optimal bucket table coverage & `< 25%` padding overhead across 500 sampled `s6209` tickets
     (HFlash linear `1x1..48x20`, stitch, all 34 train & 54 registry mech plants, comp, mother,
     and continuous mixed-scale `N in [2..48]`), plus `resolve_shape_bucket` / `resolve_batch_bucket`
     edge cases and zero-copy fast-path identity.
  2. Exact `< 1e-6` (FP32) output AND gradient parity + exact `0.0` padded-slot gradient leakage
     across `1x1`, `2x2`, `7x5`, `12x5`, `19x14`, `24x10`, `37x30`, `42x41`, `48x20` for:
       - `M6Policy.forward_seq` (`compact_ms=True/False`, `return_aux=True/False`,
         `selective_graph=True/False`, `softmax_sink`/`sigmoid_sq`, `use_latent_coord_v2=True/False`,
         and optional static batch bucketing `b_buckets` with `unit_mask`).
       - `M6Policy.step` over `T=24` ticks (`compact_ms=True/False`, `inplace_state=True/False`,
         with `BucketScratchPool` reuse across shapes & ticks).
       - `pad_m6_state` / `unpad_m6_state` mid-rollout transitions (`compact_ms=True/False`,
         `ms_cv_state`/`ms_mv_state`, layer-major KV contiguity, and `B`-padding).
       - `M6AuxPhysicsHeads` + `compute_aux_physics_loss` outputs, loss, and gradients.
       - `compute_selective_edge_bce_loss` (`log_n_margin=False/True`, `softmax_sink`/`sigmoid_sq`,
         `compact_ms=True/False`), including explicit verification that `log(N)` uses active
         `cv_mask.sum()` / `w_slot.sum()`, NEVER padded `C_b` / `M_b`.
       - `AIOM2Net` (OmniPlan teacher) `forward_seq`, `forward_step`, and `pad_m2_state`/`unpad_m2_state`
         (both single-slot and dual-slot + `B`-padding).
  3. Zero-recompile stress test under `torch.compile(backend="aot_eager")`: streams 15+10 diverse
     continuous-scale `(N_cv, N_mv)` shapes (and varying `B`) through bucketed compiled `M6Policy`,
     asserting exact compile count bounded by used buckets, `0` repeat recompiles, and `0` graph breaks.
  4. Zero host-device syncs: static AST check (no `.item()` in `shape_bucket.py`) AND runtime
     `TorchDispatchMode` asserting `aten._local_scalar_dense == 0` across all pad/unpad/pool paths.
"""
from __future__ import annotations

import ast
import collections
from pathlib import Path
import random
from typing import Any

import pytest
import torch
import torch._dynamo as dynamo
from torch._dynamo.backends.debugging import aot_eager as _aot_eager_backend
from torch._dynamo.utils import counters
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from aio.m2_net import AIOM2Net, CF_M2, MF_M2
from aio.m6.curriculum_defs import _SEARCH_MECH_PLANT_DECK, sample_search_ticket
from aio.m6.handover_curriculum import sample_continuous_mixed_scale_spec
from aio.m6.model import (
    CF_M6,
    MF_M6,
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    compute_aux_physics_loss,
    compute_selective_edge_bce_loss,
)
from aio.m6.shape_bucket import (
    COMPACT_SHAPE_BUCKETS,
    DEFAULT_BATCH_BUCKETS,
    DEFAULT_SHAPE_BUCKETS,
    BucketScratchPool,
    bucketed_m2_forward_seq,
    bucketed_m2_forward_step,
    bucketed_m6_forward_seq,
    bucketed_m6_step,
    build_shape_bucket_spec,
    pad_m2_inputs,
    pad_m2_state,
    pad_m6_seq_inputs,
    pad_m6_state,
    pad_m6_step_inputs,
    resolve_batch_bucket,
    resolve_shape_bucket,
    summarize_bucket_coverage,
    unpad_m2_outputs,
    unpad_m2_state,
    unpad_m6_aux_outputs,
    unpad_m6_seq_outputs,
    unpad_m6_state,
    unpad_m6_step_outputs,
)
from aio.m6.trainer import M6TrainConfig, _mix_hash
from hflash.plants.compositional_mech import compositional_mech_dims
from hflash.plants.registry import REGISTRY, get_plant

PARITY_SHAPES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 2),
    (7, 5),
    (12, 5),
    (19, 14),
    (24, 10),
    (37, 30),
    (42, 41),
    (48, 20),
)

# Strictly larger buckets for exact-match shapes so every one of the 9 shapes is tested with real padding too.
FORCED_PAD_TARGET: dict[tuple[int, int], tuple[int, int]] = {
    (1, 1): (2, 2),
    (2, 2): (5, 4),
    (7, 5): (12, 5),
    (12, 5): (12, 12),
    (19, 14): (24, 24),
    (24, 10): (24, 24),
    (37, 30): (48, 48),
    (42, 41): (48, 48),
    (48, 20): (48, 48),
}


class _LocalScalarDenseCounter(TorchDispatchMode):
    """Runtime guard asserting exact `aten._local_scalar_dense == 0` host-device syncs."""

    def __init__(self) -> None:
        super().__init__()
        self.count: int = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


def _make_m6_policy(
    *,
    seed: int = 6209,
    selective_graph: bool = True,
    edge_gate_mode: str = "softmax_sink",
    phys_log_n: bool = True,
    use_latent_coord_v2: bool = False,
    n_layers: int = 2,
    d_ch: int = 32,
    d_edge: int = 16,
    n_heads: int = 2,
    temp_window: int = 12,
    max_lag: int = 8,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=d_ch,
        d_edge=d_edge,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=2 * d_ch,
        max_lag=max_lag,
        temp_window=temp_window,
        use_temporal=True,
        selective_graph=selective_graph,
        edge_gate_mode=edge_gate_mode,
        phys_log_n=phys_log_n,
        use_latent_coord_v2=use_latent_coord_v2,
    )
    pol = M6Policy(cfg)
    if use_latent_coord_v2:
        # Activate zero-initialized v2 coordination heads so every branch is exercised numerically.
        with torch.no_grad():
            assert pol.ms_ema is not None and pol.mid_edge_refiner is not None and pol.latent_readout is not None
            pol.ms_ema.out_proj.weight.normal_(std=0.05)
            pol.mid_edge_refiner.gate_proj.weight.normal_(std=0.10)
            pol.latent_readout.delta_a_head.weight.normal_(std=0.05)
            for blk in pol.blocks:
                assert blk.two_hop_bias is not None
                blk.two_hop_bias.head_mm.weight.normal_(std=0.05)
                blk.two_hop_bias.head_cc.weight.normal_(std=0.05)
    return pol


def _make_m6_seq_batch(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    compact_ms: bool,
    seed: int,
    partial_mask: bool = False,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cv_feat = torch.randn(B, T, C, CF_M6, generator=g)
    mv_feat = torch.randn(B, T, M, MF_M6, generator=g)
    pair_prior = torch.zeros(B, T, C, M, 3)
    pair_prior[..., 0] = (torch.randint(-1, 2, (B, T, C, M), generator=g)).float()
    pair_prior[..., 1] = (pair_prior[..., 0].abs() > 0.5).float()
    pair_prior[..., 2] = pair_prior[..., 1]
    cv_mask = torch.ones(B, T, C)
    mv_mask = torch.ones(B, T, M)
    if partial_mask and C >= 3 and M >= 2:
        cv_mask[0, :, -1] = 0.0
        mv_mask[-1, :, -1] = 0.0
    if compact_ms:
        s_sign = torch.ones(B, T, M)
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    else:
        ss0 = torch.where(torch.rand(B, 1, M, generator=g) > 0.5, 1.0, -1.0)
        s_sign = ss0.expand(B, T, M).clone()
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
        dual_mv[0, :, 0] = True
        s_sign[0, :, 0] = 1.0
    cv_feat = cv_feat * cv_mask[..., None]
    mv_feat = mv_feat * mv_mask[..., None]
    pair_prior = pair_prior * (cv_mask[..., :, None] * mv_mask[..., None, :])[..., None]
    return cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv


def _make_aux_targets(B: int, T: int, C: int, M: int, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    keff = torch.randn(B, T, C, M, generator=g)
    keff = torch.where(keff.abs() > 0.7, keff, torch.zeros_like(keff))
    # Guarantee at least one active edge per (B, T) so positive & negative BCE branches are both active.
    keff[:, :, 0, 0] = 1.25
    return {
        "keff": keff,
        "is_rhp": (torch.rand(B, T, C, M, generator=g) > 0.8).float(),
        "is_frozen": (torch.rand(B, T, C, generator=g) > 0.85).float(),
        "is_stuck": (torch.rand(B, T, M, generator=g) > 0.85).float(),
        "sprof": torch.randn(B, T, C, M, 4, generator=g),
        "dead_norm": torch.rand(B, T, C, M, generator=g),
        "err_true": torch.randn(B, T, C, generator=g),
        "in_flight_eff": torch.randn(B, T, C, generator=g),
        "dist_eff": torch.randn(B, T, C, generator=g),
        "a_fut": torch.tanh(torch.randn(B, T, M, 5, generator=g)),
    }


def _make_m2_batch(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    has_dual: bool,
    seed: int,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cv = torch.randn(B, T, C, CF_M2, generator=g)
    mv = torch.randn(B, T, M, MF_M2, generator=g)
    pr = torch.randint(-1, 2, (B, T, C, M), generator=g).float()
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    if has_dual:
        ss0 = torch.where(torch.rand(B, 1, M, generator=g) > 0.5, 1.0, -1.0)
        ss = ss0.expand(B, T, M).clone()
        dual = torch.zeros(B, T, M, dtype=torch.bool)
        dual[0, :, 0] = True
        ss[0, :, 0] = 1.0
    else:
        ss = torch.ones(B, T, M)
        dual = torch.zeros(B, T, M, dtype=torch.bool)
    return cv, mv, pr, cm, mm, ss, dual


# ==============================================================================
# 1. Bucket Table Optimality, s6209 Coverage & Zero-Copy Fast-Path
# ==============================================================================
def test_bucket_table_resolution_overflow_and_zero_copy_fastpath() -> None:
    # Every default bucket satisfies C_b >= 2 and M_b >= 2 (compile-eligible even for 1x1 / 2x1).
    for cb, mb in DEFAULT_SHAPE_BUCKETS:
        assert cb >= 2 and mb >= 2
    assert resolve_shape_bucket(1, 1) == (2, 2)
    assert resolve_shape_bucket(2, 1) == (2, 2)
    # Exact canonical hits
    for exact_s in DEFAULT_SHAPE_BUCKETS:
        assert resolve_shape_bucket(*exact_s) == exact_s
    # All 54 registry mech plants (train + eval) fit cleanly inside DEFAULT_SHAPE_BUCKETS without overflow.
    for name in REGISTRY:
        p = get_plant(name)
        cb, mb = resolve_shape_bucket(int(p.ncv), int(p.nmv), allow_overflow=False)
        assert (cb, mb) in DEFAULT_SHAPE_BUCKETS
        assert cb >= int(p.ncv) and mb >= int(p.nmv)

    # Overflow handling for >48x48 external industrial plants
    assert resolve_shape_bucket(60, 28, allow_overflow=True) == (64, 32)
    with pytest.raises(ValueError, match="allow_overflow=False"):
        resolve_shape_bucket(60, 28, allow_overflow=False)

    # Batch bucket resolution
    assert resolve_batch_bucket(5, b_buckets=None) == 5
    assert resolve_batch_bucket(1, DEFAULT_BATCH_BUCKETS) == 2
    assert resolve_batch_bucket(21, DEFAULT_BATCH_BUCKETS) == 24
    assert resolve_batch_bucket(64, DEFAULT_BATCH_BUCKETS) == 64
    assert resolve_batch_bucket(80, DEFAULT_BATCH_BUCKETS, allow_overflow=True) == 80
    with pytest.raises(ValueError, match="allow_overflow=False"):
        resolve_batch_bucket(80, DEFAULT_BATCH_BUCKETS, allow_overflow=False)

    # Zero-copy fast-path verification for step, seq, and m2 inputs/outputs
    cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(2, 6, 12, 5, compact_ms=True, seed=11)
    p_seq = pad_m6_seq_inputs(cv, mv, pp, cm, mm, ss, dm)
    assert p_seq.spec.is_exact
    assert p_seq.cv_feat is cv
    assert p_seq.mv_feat is mv
    assert p_seq.pair_prior is pp
    assert p_seq.cv_mask is cm
    assert p_seq.mv_mask is mm
    assert p_seq.s_sign is ss
    assert p_seq.dual_mv is dm

    p_step = pad_m6_step_inputs(cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0])
    assert p_step.spec.is_exact
    assert p_step.cv_feat is cv[:, 0] or p_step.cv_feat.data_ptr() == cv[:, 0].data_ptr()
    assert p_step.mv_feat.data_ptr() == mv[:, 0].data_ptr()

    m2_cv, m2_mv, m2_pr, m2_cm, m2_mm, m2_ss, m2_dm = _make_m2_batch(2, 4, 24, 10, has_dual=False, seed=12)
    p_m2 = pad_m2_inputs(m2_cv, m2_mv, m2_pr, m2_cm, m2_mm, dual_mv=m2_dm, canonical_sign=m2_ss)
    assert p_m2.spec.is_exact
    assert p_m2.cv_feat is m2_cv and p_m2.mv_feat is m2_mv and p_m2.pairing is m2_pr

    # Compact preset also covers 1x1..48x48 cleanly
    for c, m in PARITY_SHAPES:
        cb, mb = resolve_shape_bucket(c, m, buckets=COMPACT_SHAPE_BUCKETS, allow_overflow=False)
        assert cb >= c and mb >= m


def test_s6209_500_ticket_padding_overhead_under_25_percent() -> None:
    """Verify exact padding overhead `< 25%` across 500 sampled `s6209` tickets (all 6 domains)."""
    mech_shapes = {name: (int(get_plant(name).ncv), int(get_plant(name).nmv)) for name in set(_SEARCH_MECH_PLANT_DECK)}
    cfg = M6TrainConfig(
        seed=6209,
        handover_curriculum=True,
        handover_continuous_scale_prob=0.35,
        handover_max_loops=48,
        include_siso=True,
        use_mother_graph=True,
        phase1_best_of_3=True,
        phase1_batch_size=64,
        max_batch_24=32,
        max_batch_48=16,
        max_batch_mech=32,
        max_batch_mech_heavy=16,
        max_batch_comp=24,
        max_batch_mother=16,
    )
    p1_cfg = cfg.to_phase1_ticket_config()

    shapes: list[tuple[int, int]] = []
    bszs: list[int] = []
    for step_idx in range(1, 501):
        tkt = sample_search_ticket(step_idx - 1, p1_cfg)
        hc_rng = random.Random(_mix_hash(int(cfg.seed), int(step_idx), "m63_handover_curr_v1") & 0x7FFFFFFF)
        if hc_rng.random() < float(cfg.handover_continuous_scale_prob):
            spec = sample_continuous_mixed_scale_spec(hc_rng, max_loops=int(cfg.handover_max_loops))
            c, m = int(spec.total_cv), int(spec.total_mv)
            b_cap = int(cfg.phase1_batch_size)
            if c >= 40:
                b_cap = min(b_cap, int(cfg.max_batch_48))
            elif c >= 20:
                b_cap = min(b_cap, int(cfg.max_batch_24))
            bsz = max(1, b_cap // 3)
        else:
            dom = str(tkt.domain)
            bsz = max(1, int(tkt.batch_size) // 3)
            if dom == "hflash_linear":
                assert tkt.dims is not None
                c, m = int(tkt.dims[0]), int(tkt.dims[1])
            elif dom == "hflash_mech":
                c, m = mech_shapes[str(tkt.family)]
            elif dom == "hflash_mother":
                c, m = (8, 4)
            elif dom == "hflash_comp":
                assert tkt.comp_z is not None and tkt.comp_topology is not None
                c, m = compositional_mech_dims(str(tkt.family).split(":")[0], int(tkt.comp_z), str(tkt.comp_topology))
            elif dom == "hflash_stitch":
                assert tkt.dims is not None
                n = int(tkt.dims[0])
                c, m = (n, n) if tkt.family == "independent_stitch" else (n, n - (1 if tkt.env_seed % 3 == 0 else 0))
            else:
                raise AssertionError(f"Unexpected domain {dom}")
        shapes.append((c, m))
        bszs.append(bsz)

    stats = summarize_bucket_coverage(shapes, buckets=DEFAULT_SHAPE_BUCKETS, batch_sizes=bszs, compact_ms=True)
    assert stats["n_samples"] == 500
    assert stats["n_unique_input_shapes"] >= 100
    assert stats["n_used_buckets"] <= len(DEFAULT_SHAPE_BUCKETS)
    assert stats["weighted_token_overhead_compact"] < 0.25, f"compact overhead too high: {stats}"
    assert stats["weighted_token_overhead_dual"] < 0.25, f"dual overhead too high: {stats}"
    assert stats["batch_weighted_token_overhead_compact"] < 0.25, f"batch-weighted compact overhead too high: {stats}"
    assert stats["batch_weighted_token_overhead_dual"] < 0.25, f"batch-weighted dual overhead too high: {stats}"
    assert stats["exact_match_rate"] >= 0.25


# ==============================================================================
# 2. Exact < 1e-6 Output & Gradient Parity: M6Policy.forward_seq + Aux + SelBCE
# ==============================================================================
@pytest.mark.parametrize("shape", PARITY_SHAPES, ids=[f"{c}x{m}" for c, m in PARITY_SHAPES])
@pytest.mark.parametrize("compact_ms", [True, False], ids=["compact", "dual"])
@pytest.mark.parametrize("return_aux", [False, True], ids=["noaux", "aux"])
def test_m6_forward_seq_aux_and_sel_bce_exact_parity_and_grads(
    shape: tuple[int, int],
    compact_ms: bool,
    return_aux: bool,
) -> None:
    """Verify `< 1e-6` FP32 output, loss, AND gradient parity + exact `0.0` padded-slot grad leakage."""
    C, M = shape
    Cb, Mb = FORCED_PAD_TARGET[shape]
    B, T = 2, 14

    pol = _make_m6_policy(
        seed=1000 + 31 * C + M,
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        phys_log_n=True,
        use_latent_coord_v2=False,
    )
    aux = M6AuxPhysicsHeads(pol.cfg.d_ch, pol.cfg.d_edge)

    cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(B, T, C, M, compact_ms=compact_ms, seed=2000 + C * 17 + M)
    aux_t = _make_aux_targets(B, T, C, M, seed=3000 + C * 13 + M)
    alive = torch.ones(B, T)
    has_linear = torch.ones(B)
    tgt_a = torch.tanh(torch.randn(B, T, M, generator=torch.Generator().manual_seed(4000 + C + M)))
    am = torch.ones(B, T, M)

    # Also test gradient w.r.t. input tensors to prove exact 0.0 gradient leakage on padded slots!
    cv0 = cv.clone().requires_grad_(True)
    mv0 = mv.clone().requires_grad_(True)

    pol.zero_grad(set_to_none=True)
    aux.zero_grad(set_to_none=True)
    o0 = pol.forward_seq(
        cv0, mv0, pp, cm, mm, ss, dm,
        return_features=True, return_aux=return_aux, compact_ms=compact_ms,
    )
    ap0 = aux(o0["h_cv"], o0["h_mv_phys"], o0["e_cm_phys"])
    l_pi0 = (F.smooth_l1_loss(o0["a_can"], tgt_a, reduction="none") * am).sum() / am.sum()
    l_aux0, _ = compute_aux_physics_loss(
        ap0,
        aux_t,
        {
            "alive": alive,
            "cv_mask": cm,
            "mv_mask": mm,
            "is_unpub": ~(pp[..., 1] > 0.5),
            "has_linear": has_linear,
            "plan_mask": am,
        },
        return_metrics=False,
    )
    l_sel0_m0 = torch.zeros(())
    l_sel0_m1 = torch.zeros(())
    if return_aux:
        l_sel0_m0, _ = compute_selective_edge_bce_loss(
            o0["aux"],
            aux_t["keff"],
            cv_mask=cm,
            mv_mask=mm,
            dual_mv=dm,
            s_sign=ss,
            alive=alive,
            has_prior=pp[..., 2],
            edge_gate_mode="softmax_sink",
            policy=pol,
            log_n_margin=False,
            return_metrics=False,
        )
        l_sel0_m1, _ = compute_selective_edge_bce_loss(
            o0["aux"],
            aux_t["keff"],
            cv_mask=cm,
            mv_mask=mm,
            dual_mv=dm,
            s_sign=ss,
            alive=alive,
            has_prior=pp[..., 2],
            edge_gate_mode="softmax_sink",
            policy=pol,
            log_n_margin=True,
            return_metrics=False,
        )
    (l_pi0 + l_aux0 + l_sel0_m0 + l_sel0_m1).backward()
    grads0 = {
        n: p.grad.detach().clone()
        for n, p in list(pol.named_parameters()) + list(aux.named_parameters())
        if p.grad is not None
    }
    assert cv0.grad is not None and mv0.grad is not None
    cv_g0, mv_g0 = cv0.grad.detach().clone(), mv0.grad.detach().clone()

    # Bucket-padded run (forcing strict padding target (Cb, Mb))
    padded = pad_m6_seq_inputs(
        cv, mv, pp, cm, mm, ss, dm,
        action_mask=am,
        target_a=tgt_a,
        alive=alive,
        has_linear=has_linear,
        plan_mask=am,
        aux_targets=aux_t,
        sel_targets={"keff": aux_t["keff"], "alive": alive, "has_prior": pp[..., 2]},
        target_shape=(Cb, Mb),
        compact_ms=compact_ms,
    )
    assert padded.cv_feat.shape == (B, T, Cb, CF_M6)
    assert padded.mv_feat.shape == (B, T, Mb, MF_M6)
    cv_p = padded.cv_feat.detach().clone().requires_grad_(True)
    mv_p = padded.mv_feat.detach().clone().requires_grad_(True)

    pol.zero_grad(set_to_none=True)
    aux.zero_grad(set_to_none=True)
    o1 = pol.forward_seq(
        cv_p, mv_p, padded.pair_prior, padded.cv_mask, padded.mv_mask, padded.s_sign, padded.dual_mv,
        return_features=True, return_aux=return_aux, compact_ms=compact_ms,
    )
    ap1 = aux(o1["h_cv"], o1["h_mv_phys"], o1["e_cm_phys"])
    assert padded.target_a is not None and padded.action_mask is not None
    assert padded.alive is not None and padded.has_linear is not None and padded.plan_mask is not None
    assert padded.aux_targets is not None and padded.sel_targets is not None
    l_pi1 = (F.smooth_l1_loss(o1["a_can"], padded.target_a, reduction="none") * padded.action_mask).sum() / padded.action_mask.sum()
    l_aux1, _ = compute_aux_physics_loss(
        ap1,
        padded.aux_targets,
        {
            "alive": padded.alive,
            "cv_mask": padded.cv_mask,
            "mv_mask": padded.mv_mask,
            "is_unpub": ~(padded.pair_prior[..., 1] > 0.5),
            "has_linear": padded.has_linear,
            "plan_mask": padded.plan_mask,
        },
        return_metrics=False,
    )
    l_sel1_m0 = torch.zeros(())
    l_sel1_m1 = torch.zeros(())
    if return_aux:
        l_sel1_m0, _ = compute_selective_edge_bce_loss(
            o1["aux"],
            padded.sel_targets["keff"],
            cv_mask=padded.cv_mask,
            mv_mask=padded.mv_mask,
            dual_mv=padded.dual_mv,
            s_sign=padded.s_sign,
            alive=padded.sel_targets["alive"],
            has_prior=padded.sel_targets["has_prior"],
            edge_gate_mode="softmax_sink",
            policy=pol,
            log_n_margin=False,
            return_metrics=False,
        )
        l_sel1_m1, _ = compute_selective_edge_bce_loss(
            o1["aux"],
            padded.sel_targets["keff"],
            cv_mask=padded.cv_mask,
            mv_mask=padded.mv_mask,
            dual_mv=padded.dual_mv,
            s_sign=padded.s_sign,
            alive=padded.sel_targets["alive"],
            has_prior=padded.sel_targets["has_prior"],
            edge_gate_mode="softmax_sink",
            policy=pol,
            log_n_margin=True,
            return_metrics=False,
        )
    (l_pi1 + l_aux1 + l_sel1_m0 + l_sel1_m1).backward()
    grads1 = {
        n: p.grad.detach().clone()
        for n, p in list(pol.named_parameters()) + list(aux.named_parameters())
        if p.grad is not None
    }
    assert cv_p.grad is not None and mv_p.grad is not None

    # 1. Exact < 1e-6 forward output parity via unpad_m6_seq_outputs & unpad_m6_aux_outputs
    o1_u = unpad_m6_seq_outputs(o1, padded.spec)
    ap1_u = unpad_m6_aux_outputs(ap1, padded.spec)
    for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
        diff = (o0[k] - o1_u[k]).abs().max().item()
        assert diff < 1e-6, f"{shape} compact={compact_ms} aux={return_aux} key={k} diff={diff:.3e}"
    for k in ("pair_pred", "cv_pred", "mv_pred"):
        diff = (ap0[k] - ap1_u[k]).abs().max().item()
        assert diff < 1e-6, f"{shape} aux_head key={k} diff={diff:.3e}"
    if return_aux:
        for ak in ("sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"):
            diff = (o0["aux"][ak] - o1_u["aux"][ak]).abs().max().item()
            assert diff < 1e-6, f"{shape} aux[{ak}] diff={diff:.3e}"

    # 2. Exact < 1e-6 loss parity
    assert abs(l_pi0.item() - l_pi1.item()) < 1e-6
    assert abs(l_aux0.item() - l_aux1.item()) < 1e-6
    if return_aux:
        assert abs(l_sel0_m0.item() - l_sel1_m0.item()) < 1e-6
        assert abs(l_sel0_m1.item() - l_sel1_m1.item()) < 1e-6

    # 3. Exact < 1e-6 parameter gradient parity
    assert set(grads0.keys()) == set(grads1.keys())
    for name in grads0:
        gdiff = (grads0[name] - grads1[name]).abs().max().item()
        assert gdiff < 1e-6, f"{shape} param grad {name} diff={gdiff:.3e}"

    # 4. Exact 0.0 gradient leakage on padded CV & MV slots + < 1e-6 active input grad parity!
    assert (cv_g0 - cv_p.grad[:, :, :C, :]).abs().max().item() < 1e-6
    assert (mv_g0 - mv_p.grad[:, :, :M, :]).abs().max().item() < 1e-6
    if Cb > C:
        assert cv_p.grad[:, :, C:, :].abs().max().item() == 0.0
    if Mb > M:
        assert mv_p.grad[:, :, M:, :].abs().max().item() == 0.0


def test_m6_forward_seq_variants_sigmoid_sq_no_sel_coord_v2_and_batch_bucketing() -> None:
    """Verify `< 1e-6` output & grad parity across `sigmoid_sq`, `selective_graph=False`, `latent_coord_v2=True`, and `b_buckets`."""
    B, T, C, M = 3, 12, 7, 5
    for sel_g, gate_m, phys_ln, v2 in (
        (False, "sigmoid_sq", False, False),
        (True, "sigmoid_sq", False, False),
        (True, "softmax_sink", True, True),
    ):
        pol = _make_m6_policy(
            seed=5555 + int(v2) * 10 + int(sel_g),
            selective_graph=sel_g,
            edge_gate_mode=gate_m,
            phys_log_n=phys_ln,
            use_latent_coord_v2=v2,
            n_layers=4,
        )
        for compact in (True, False):
            cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(B, T, C, M, compact_ms=compact, seed=77, partial_mask=True)
            aux_t = _make_aux_targets(B, T, C, M, seed=88)
            alive = torch.ones(B, T)
            tgt_a = torch.tanh(torch.randn(B, T, M, generator=torch.Generator().manual_seed(99)))
            am = torch.ones(B, T, M)

            pol.zero_grad(set_to_none=True)
            o0 = pol.forward_seq(cv, mv, pp, cm, mm, ss, dm, return_features=True, return_aux=sel_g, compact_ms=compact)
            l0 = (F.smooth_l1_loss(o0["a_can"], tgt_a, reduction="none") * am).sum() / am.sum()
            if sel_g:
                ls0, _ = compute_selective_edge_bce_loss(
                    o0["aux"], aux_t["keff"], cv_mask=cm, mv_mask=mm, dual_mv=dm, s_sign=ss,
                    alive=alive, has_prior=pp[..., 2], edge_gate_mode=gate_m, policy=pol,
                    log_n_margin=(gate_m == "softmax_sink"), return_metrics=False,
                )
                l0 = l0 + ls0
            l0.backward()
            g0 = {n: p.grad.detach().clone() for n, p in pol.named_parameters() if p.grad is not None}

            # Bucket BOTH shape (7x5 -> 12x12) AND batch (B=3 -> 4 via b_buckets)
            padded = pad_m6_seq_inputs(
                cv, mv, pp, cm, mm, ss, dm,
                action_mask=am, target_a=tgt_a, alive=alive,
                sel_targets={"keff": aux_t["keff"], "alive": alive, "has_prior": pp[..., 2]},
                b_buckets=DEFAULT_BATCH_BUCKETS,
                target_shape=(12, 12),
                compact_ms=compact,
            )
            assert padded.spec.bucket_b == 4
            assert padded.unit_mask is not None
            assert padded.unit_mask.tolist() == [True, True, True, False]

            cv_p = padded.cv_feat.detach().clone().requires_grad_(True)
            mv_p = padded.mv_feat.detach().clone().requires_grad_(True)
            pol.zero_grad(set_to_none=True)
            o1 = pol.forward_seq(
                cv_p, mv_p, padded.pair_prior, padded.cv_mask, padded.mv_mask, padded.s_sign, padded.dual_mv,
                return_features=True, return_aux=sel_g, compact_ms=compact,
            )
            assert padded.target_a is not None and padded.action_mask is not None and padded.sel_targets is not None
            l1 = (F.smooth_l1_loss(o1["a_can"], padded.target_a, reduction="none") * padded.action_mask).sum() / padded.action_mask.sum()
            if sel_g:
                ls1, _ = compute_selective_edge_bce_loss(
                    o1["aux"], padded.sel_targets["keff"], cv_mask=padded.cv_mask, mv_mask=padded.mv_mask,
                    dual_mv=padded.dual_mv, s_sign=padded.s_sign, alive=padded.sel_targets["alive"],
                    has_prior=padded.sel_targets["has_prior"], edge_gate_mode=gate_m, policy=pol,
                    log_n_margin=(gate_m == "softmax_sink"), return_metrics=False,
                )
                l1 = l1 + ls1
            l1.backward()
            g1 = {n: p.grad.detach().clone() for n, p in pol.named_parameters() if p.grad is not None}

            o1_u = unpad_m6_seq_outputs(o1, padded.spec)
            assert (o0["mu_phys"] - o1_u["mu_phys"]).abs().max().item() < 1e-6
            assert (o0["a_can"] - o1_u["a_can"]).abs().max().item() < 1e-6
            assert abs(l0.item() - l1.item()) < 1e-6
            for n in g0:
                assert (g0[n] - g1[n]).abs().max().item() < 1e-6, f"v2={v2} gate={gate_m} compact={compact} grad {n}"
            # Exact 0.0 gradient on padded batch row B=3 and padded CV/MV slots!
            assert cv_p.grad is not None and mv_p.grad is not None
            assert cv_p.grad[B:].abs().max().item() == 0.0
            assert mv_p.grad[B:].abs().max().item() == 0.0
            assert cv_p.grad[:, :, C:].abs().max().item() == 0.0
            assert mv_p.grad[:, :, M:].abs().max().item() == 0.0


def test_selective_edge_bce_log_n_uses_active_mask_sum_not_padded_bucket_size() -> None:
    """CRITICAL CHECK: verify `compute_selective_edge_bce_loss(log_n_margin=True)` uses active `cv_mask.sum()`, NOT `C_b`."""
    B, T, C, M = 2, 16, 7, 5
    g = torch.Generator(device="cpu").manual_seed(62091)
    keff = torch.randn(B, T, C, M, generator=g)
    keff = torch.where(keff.abs() > 0.7, keff, torch.zeros_like(keff))
    keff[:, :, 0, 0] = 1.5
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    hp = (torch.rand(B, T, C, M, generator=g) > 0.6).float()
    alive = torch.ones(B, T)

    for compact in (True, False):
        ms = M if compact else 2 * M
        ss = torch.ones(B, T, M) if compact else torch.where(torch.rand(B, 1, M, generator=g) > 0.5, 1.0, -1.0).expand(B, T, M).clone()
        dm = torch.zeros(B, T, M, dtype=torch.bool)
        if not compact:
            dm[0, :, 1] = True
            ss[0, :, 1] = 1.0

        L = 2
        z_pipe = torch.randn(B, T, C, ms, generator=g, requires_grad=True)
        z_c2m = torch.randn(L, B, T, C, ms, generator=g, requires_grad=True)
        z_m2c = torch.randn(L, B, T, C, ms, generator=g, requires_grad=True)
        aux0 = {"sel_logits_pipe": z_pipe, "sel_logits_c2m": z_c2m, "sel_logits_m2c": z_m2c}

        for gate_m in ("softmax_sink", "sigmoid_sq"):
            for log_n_m in (False, True):
                z_pipe.grad = z_c2m.grad = z_m2c.grad = None
                loss0, met0 = compute_selective_edge_bce_loss(
                    aux0, keff, cv_mask=cm, mv_mask=mm, dual_mv=dm, s_sign=ss,
                    alive=alive, has_prior=hp, edge_gate_mode=gate_m,
                    log_n_margin=log_n_m, return_metrics=True,
                )
                loss0.backward()
                gp0, gc0, gm0 = z_pipe.grad.clone(), z_c2m.grad.clone(), z_m2c.grad.clone()

                # Extreme padding: (7, 5) -> (48, 48)! If log(N) used C_b=48 instead of active C=7,
                # log(48) - log(7) = +1.925 would cause a massive (>0.5) loss divergence.
                Cb, Mb = 48, 48
                if compact:
                    zp_p = F.pad(z_pipe.detach(), (0, Mb - M, 0, Cb - C)).requires_grad_(True)
                    zc_p = F.pad(z_c2m.detach(), (0, Mb - M, 0, Cb - C)).requires_grad_(True)
                    zm_p = F.pad(z_m2c.detach(), (0, Mb - M, 0, Cb - C)).requires_grad_(True)
                else:
                    def _pad_dual_z(z: torch.Tensor) -> torch.Tensor:
                        a, b = z.split(M, dim=-1)
                        return torch.cat((F.pad(a, (0, Mb - M, 0, Cb - C)), F.pad(b, (0, Mb - M, 0, Cb - C))), dim=-1)

                    zp_p = _pad_dual_z(z_pipe.detach()).requires_grad_(True)
                    zc_p = _pad_dual_z(z_c2m.detach()).requires_grad_(True)
                    zm_p = _pad_dual_z(z_m2c.detach()).requires_grad_(True)

                keff_p = F.pad(keff, (0, Mb - M, 0, Cb - C))
                cm_p = F.pad(cm, (0, Cb - C))
                mm_p = F.pad(mm, (0, Mb - M))
                dm_p = F.pad(dm, (0, Mb - M), value=False)
                ss_p = F.pad(ss, (0, Mb - M), value=1.0)
                hp_p = F.pad(hp, (0, Mb - M, 0, Cb - C))

                aux1 = {"sel_logits_pipe": zp_p, "sel_logits_c2m": zc_p, "sel_logits_m2c": zm_p}
                loss1, met1 = compute_selective_edge_bce_loss(
                    aux1, keff_p, cv_mask=cm_p, mv_mask=mm_p, dual_mv=dm_p, s_sign=ss_p,
                    alive=alive, has_prior=hp_p, edge_gate_mode=gate_m,
                    log_n_margin=log_n_m, return_metrics=True,
                )
                loss1.backward()

                assert abs(loss0.item() - loss1.item()) < 1e-6, (
                    f"log(N) mismatch! compact={compact} gate={gate_m} log_n={log_n_m}: "
                    f"unpad={loss0.item():.6f} vs pad48x48={loss1.item():.6f}"
                )
                for mk in ("sel_bce", "sel_bce_pipe", "sel_bce_c2m", "sel_bce_m2c", "sel_bg_mass", "sel_margin_nll", "sel_bg_frac"):
                    assert abs(met0[mk] - met1[mk]) < 1e-6, f"metric {mk} mismatch"
                # Active logit grads match < 1e-6; padded logit grads are exact 0.0!
                assert zp_p.grad is not None and zc_p.grad is not None and zm_p.grad is not None
                if compact:
                    assert (gp0 - zp_p.grad[:, :, :C, :M]).abs().max().item() < 1e-6
                    assert zp_p.grad[:, :, C:, :].abs().max().item() == 0.0
                    assert zp_p.grad[:, :, :, M:].abs().max().item() == 0.0
                else:
                    gp1_u = torch.cat((zp_p.grad[:, :, :C, :M], zp_p.grad[:, :, :C, Mb : Mb + M]), dim=-1)
                    assert (gp0 - gp1_u).abs().max().item() < 1e-6
                    assert zp_p.grad[:, :, C:, :].abs().max().item() == 0.0
                    assert zp_p.grad[:, :, :, M:Mb].abs().max().item() == 0.0
                    assert zp_p.grad[:, :, :, Mb + M :].abs().max().item() == 0.0


# ==============================================================================
# 3. Exact < 1e-6 Parity: M6Policy.step over T=24 Ticks + State Pad/Unpad + Pool
# ==============================================================================
@pytest.mark.parametrize("shape", PARITY_SHAPES, ids=[f"{c}x{m}" for c, m in PARITY_SHAPES])
@pytest.mark.parametrize("compact_ms", [True, False], ids=["compact", "dual"])
def test_m6_step_24_ticks_exact_parity_with_scratch_pool(shape: tuple[int, int], compact_ms: bool) -> None:
    """Verify `< 1e-6` FP32 parity across `T=24` rollout ticks for all 9 shapes (with `BucketScratchPool`)."""
    C, M = shape
    Cb, Mb = FORCED_PAD_TARGET[shape]
    B, T = 2, 24

    pol = _make_m6_policy(
        seed=6209 + C * 7 + M,
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        phys_log_n=True,
        use_latent_coord_v2=(C == 7 and M == 5),
        temp_window=12,
        max_lag=8,
    ).eval()
    cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(B, T, C, M, compact_ms=compact_ms, seed=7000 + C * 19 + M)
    pool = BucketScratchPool()

    st_ref = None
    st_pad = None
    max_mu_diff = 0.0
    max_a_diff = 0.0
    with torch.no_grad():
        for t in range(T):
            r0 = pol.step(
                cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t],
                state=st_ref, inplace_state=True, compact_ms=compact_ms,
            )
            st_ref = r0["state"]

            p_in = pad_m6_step_inputs(
                cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t],
                target_shape=(Cb, Mb), compact_ms=compact_ms, pool=pool,
            )
            r1_raw = pol.step(*p_in.as_args(), state=st_pad, inplace_state=True, compact_ms=compact_ms)
            r1 = unpad_m6_step_outputs(r1_raw, p_in.spec, unpad_state=False)
            st_pad = r1["state"]

            max_mu_diff = max(max_mu_diff, (r0["mu_phys"] - r1["mu_phys"]).abs().max().item())
            max_a_diff = max(max_a_diff, (r0["a_pub"] - r1["a_pub"]).abs().max().item())

    assert max_mu_diff < 1e-6, f"{shape} compact={compact_ms} T=24 max mu diff={max_mu_diff:.3e}"
    assert max_a_diff < 1e-6, f"{shape} compact={compact_ms} T=24 max a_pub diff={max_a_diff:.3e}"
    # Scratch pool allocates ONLY tensors whose padded axis actually grew (partial-axis zero-copy!):
    # CV-only (cv_feat, cv_mask) = 2, MV-only (mv_feat, mv_mask, s_sign, dual_mv) = 4, pair_prior = 1.
    expected_bufs = (2 if Cb > C else 0) + (4 if Mb > M else 0) + (1 if (Cb > C or Mb > M) else 0)
    pstats = pool.stats()
    assert pstats["misses"] == expected_bufs
    assert pstats["hits"] == expected_bufs * (T - 1)


def test_bucket_scratch_pool_zero_stale_leakage_across_shrinking_shapes() -> None:
    """Verify reusing the same bucket buffer for a larger shape then a smaller shape has exact 0.0 stale leakage."""
    pol = _make_m6_policy(seed=8181).eval()
    pool = BucketScratchPool()
    B = 2
    with torch.no_grad():
        # First write a large active shape (11, 10) into bucket (12, 12)
        cv_big, mv_big, pp_big, cm_big, mm_big, ss_big, dm_big = _make_m6_seq_batch(B, 2, 11, 10, compact_ms=False, seed=1)
        p_big = pad_m6_step_inputs(
            cv_big[:, 0], mv_big[:, 0], pp_big[:, 0], cm_big[:, 0], mm_big[:, 0], ss_big[:, 0], dm_big[:, 0],
            target_shape=(12, 12), pool=pool,
        )
        assert p_big.cv_feat.shape == (B, 12, CF_M6)
        assert p_big.cv_mask[:, 10].min().item() == 1.0

        # Immediately write a smaller shape (6, 4) into the SAME bucket (12, 12) via the SAME pool
        cv_sm, mv_sm, pp_sm, cm_sm, mm_sm, ss_sm, dm_sm = _make_m6_seq_batch(B, 4, 6, 4, compact_ms=False, seed=2)
        st_ref = st_pad = None
        for t in range(4):
            r0 = pol.step(cv_sm[:, t], mv_sm[:, t], pp_sm[:, t], cm_sm[:, t], mm_sm[:, t], ss_sm[:, t], dm_sm[:, t], state=st_ref)
            st_ref = r0["state"]
            p_sm = pad_m6_step_inputs(
                cv_sm[:, t], mv_sm[:, t], pp_sm[:, t], cm_sm[:, t], mm_sm[:, t], ss_sm[:, t], dm_sm[:, t],
                target_shape=(12, 12), pool=pool,
            )
            # Stale slots [6:12] / [4:12] MUST be completely cleared!
            assert p_sm.cv_feat[:, 6:].abs().max().item() == 0.0
            assert p_sm.mv_feat[:, 4:].abs().max().item() == 0.0
            assert p_sm.cv_mask[:, 6:].abs().max().item() == 0.0
            assert p_sm.mv_mask[:, 4:].abs().max().item() == 0.0
            assert (p_sm.s_sign[:, 4:] == 1.0).all().item()
            assert (~p_sm.dual_mv[:, 4:]).all().item()

            r1 = unpad_m6_step_outputs(pol.step(*p_sm.as_args(), state=st_pad), p_sm.spec)
            st_pad = r1["state"]
            assert (r0["mu_phys"] - r1["mu_phys"]).abs().max().item() < 1e-6


@pytest.mark.parametrize("compact_ms", [True, False], ids=["compact", "dual"])
@pytest.mark.parametrize("use_v2", [False, True], ids=["v1", "coord_v2"])
def test_m6_state_pad_unpad_mid_rollout_exact_parity(compact_ms: bool, use_v2: bool) -> None:
    """Run unpadded(8) -> pad_m6_state -> bucketed(8) -> unpad_m6_state -> unpadded(8) vs unpadded(24) (< 1e-6)."""
    B, T, C, M = 2, 24, 7, 5
    pol = _make_m6_policy(
        seed=9090 + int(compact_ms) + 2 * int(use_v2),
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        phys_log_n=True,
        use_latent_coord_v2=use_v2,
        n_layers=4,
        temp_window=10,
        max_lag=8,
    ).eval()
    cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(B, T, C, M, compact_ms=compact_ms, seed=9191)
    spec = build_shape_bucket_spec(B, C, M, b_buckets=DEFAULT_BATCH_BUCKETS, target_shape=(12, 12), target_batch=4)

    with torch.no_grad():
        # Reference continuous unpadded 24-tick rollout
        st_ref = None
        mus_ref = []
        for t in range(T):
            r = pol.step(cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t], state=st_ref, compact_ms=compact_ms)
            st_ref = r["state"]
            mus_ref.append(r["mu_phys"])

        # Phase A: ticks 0..7 unpadded
        st = None
        mus_mix = []
        for t in range(8):
            r = pol.step(cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t], state=st, compact_ms=compact_ms)
            st = r["state"]
            mus_mix.append(r["mu_phys"])

        # Transition: pad_m6_state (both C/M and B!)
        st_b = pad_m6_state(st, spec, compact_ms=compact_ms)
        assert st_b is not None
        assert st_b.t_k_ring is not None and st_b.t_k_ring.transpose(0, 1).is_contiguous()
        if use_v2:
            assert st_b.ms_cv_state is not None and st_b.ms_mv_state is not None
            assert st_b.ms_cv_state.e1.shape[:2] == (4, 12)
            assert st_b.ms_mv_state.e1.shape[:2] == (4, 12 if compact_ms else 24)

        # Phase B: ticks 8..15 bucketed (B=4, C=12, M=12)
        for t in range(8, 16):
            p_in = pad_m6_step_inputs(
                cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t],
                target_shape=(12, 12), target_batch=4, compact_ms=compact_ms,
            )
            r = unpad_m6_step_outputs(pol.step(*p_in.as_args(), state=st_b, compact_ms=compact_ms), p_in.spec)
            st_b = r["state"]
            mus_mix.append(r["mu_phys"])

        # Transition: unpad_m6_state back to (B=2, C=7, M=5)
        st_u = unpad_m6_state(st_b, spec, compact_ms=compact_ms)
        assert st_u is not None
        assert st_u.t_k_ring is not None and st_u.t_k_ring.transpose(0, 1).is_contiguous()

        # Phase C: ticks 16..23 unpadded
        for t in range(16, T):
            r = pol.step(cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t], state=st_u, compact_ms=compact_ms)
            st_u = r["state"]
            mus_mix.append(r["mu_phys"])

    max_diff = max((a - b).abs().max().item() for a, b in zip(mus_ref, mus_mix))
    assert max_diff < 1e-6, f"mid-rollout state pad/unpad max diff={max_diff:.3e}"


# ==============================================================================
# 4. Exact < 1e-6 Parity: AIOM2Net (OmniPlan Teacher) seq, step & state
# ==============================================================================
@pytest.mark.parametrize("shape", PARITY_SHAPES, ids=[f"{c}x{m}" for c, m in PARITY_SHAPES])
@pytest.mark.parametrize("has_dual", [False, True], ids=["single", "dual"])
def test_aiom2_omniplan_seq_step_and_grad_exact_parity(shape: tuple[int, int], has_dual: bool) -> None:
    """Verify `< 1e-6` FP32 output & gradient parity for `AIOM2Net` (OmniPlan teacher) across all 9 shapes."""
    C, M = shape
    Cb, Mb = FORCED_PAD_TARGET[shape]
    B, T = 2, 8

    torch.manual_seed(3000 + C * 11 + M)
    net = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4), max_lag=4)
    cv, mv, pr, cm, mm, ss, dual = _make_m2_batch(B, T, C, M, has_dual=has_dual, seed=3100 + C * 17 + M)

    # 1. forward_seq + gradient parity
    net.train()
    net.zero_grad(set_to_none=True)
    mu0, ls0, hcv0, hmv0, zp0, mus0 = net.forward_seq(
        cv, mv, pr, cm, mm,
        dual_mv=(dual if has_dual else None),
        canonical_sign=(ss if has_dual else None),
        force_dual=has_dual,
    )
    (mu0.pow(2).mean() + hcv0.pow(2).mean() + zp0.pow(2).mean()).backward()
    g0 = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    p_in = pad_m2_inputs(
        cv, mv, pr, cm, mm,
        dual_mv=(dual if has_dual else None),
        canonical_sign=(ss if has_dual else None),
        target_shape=(Cb, Mb),
        compact_ms=(not has_dual),
    )
    net.zero_grad(set_to_none=True)
    out1 = net.forward_seq(
        *p_in.as_args(),
        dual_mv=p_in.dual_mv,
        canonical_sign=p_in.canonical_sign,
        force_dual=has_dual,
    )
    mu1, ls1, hcv1, hmv1, zp1, mus1 = unpad_m2_outputs(out1, p_in.spec)
    (mu1.pow(2).mean() + hcv1.pow(2).mean() + zp1.pow(2).mean()).backward()
    g1 = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    assert (mu0 - mu1).abs().max().item() < 1e-6
    assert (ls0 - ls1).abs().max().item() < 1e-6
    assert (hcv0 - hcv1).abs().max().item() < 1e-6
    assert (hmv0 - hmv1).abs().max().item() < 1e-6
    assert (zp0 - zp1).abs().max().item() < 1e-6
    for m0, m1 in zip(mus0, mus1):
        assert (m0 - m1).abs().max().item() < 1e-6
    for n in g0:
        assert (g0[n] - g1[n]).abs().max().item() < 1e-6, f"AIOM2Net grad mismatch on {n}"

    # 2. forward_step rollout parity (8 ticks) with BucketScratchPool
    net.eval()
    pool = BucketScratchPool()
    st0 = st1 = None
    max_step_diff = 0.0
    with torch.no_grad():
        for t in range(T):
            m0_s, _, _, _, _, st0 = net.forward_step(
                cv[:, t], mv[:, t], pr[:, t], cm[:, t], mm[:, t], st0,
                dual_mv=(dual[:, t] if has_dual else None),
                canonical_sign=(ss[:, t] if has_dual else None),
                force_dual=has_dual,
                known_no_dual=(not has_dual),
            )
            ps = pad_m2_inputs(
                cv[:, t], mv[:, t], pr[:, t], cm[:, t], mm[:, t],
                dual_mv=(dual[:, t] if has_dual else None),
                canonical_sign=(ss[:, t] if has_dual else None),
                target_shape=(Cb, Mb),
                compact_ms=(not has_dual),
                pool=pool,
            )
            out_s = net.forward_step(
                *ps.as_args(), st1,
                dual_mv=ps.dual_mv,
                canonical_sign=ps.canonical_sign,
                force_dual=has_dual,
                known_no_dual=(not has_dual),
            )
            m1_s, _, _, _, _, st1 = unpad_m2_outputs(out_s, ps.spec, unpad_state=False)
            max_step_diff = max(max_step_diff, (m0_s - m1_s).abs().max().item())
    assert max_step_diff < 1e-6, f"AIOM2Net step {shape} dual={has_dual} max diff={max_step_diff:.3e}"


@pytest.mark.parametrize("has_dual", [False, True], ids=["single", "dual"])
def test_aiom2_state_pad_unpad_and_batch_bucketing_exact_parity(has_dual: bool) -> None:
    """Verify `pad_m2_state`/`unpad_m2_state` mid-rollout transitions + `B`-bucketing `< 1e-6` parity."""
    B, T, C, M = 2, 12, 7, 5
    torch.manual_seed(4242 + int(has_dual))
    net = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4), max_lag=4).eval()
    cv, mv, pr, cm, mm, ss, dual = _make_m2_batch(B, T, C, M, has_dual=has_dual, seed=4343)
    spec = build_shape_bucket_spec(B, C, M, target_shape=(12, 12), target_batch=4)

    kw_base = dict(force_dual=has_dual, known_no_dual=(not has_dual))
    with torch.no_grad():
        st_ref = None
        ref_mus = []
        for t in range(T):
            mu, _, _, _, _, st_ref = net.forward_step(
                cv[:, t], mv[:, t], pr[:, t], cm[:, t], mm[:, t], st_ref,
                dual_mv=(dual[:, t] if has_dual else None),
                canonical_sign=(ss[:, t] if has_dual else None),
                **kw_base,
            )
            ref_mus.append(mu)

        st = None
        mix_mus = []
        for t in range(4):
            mu, _, _, _, _, st = net.forward_step(
                cv[:, t], mv[:, t], pr[:, t], cm[:, t], mm[:, t], st,
                dual_mv=(dual[:, t] if has_dual else None),
                canonical_sign=(ss[:, t] if has_dual else None),
                **kw_base,
            )
            mix_mus.append(mu)

        st_b = pad_m2_state(st, spec)
        for t in range(4, 8):
            ps = pad_m2_inputs(
                cv[:, t], mv[:, t], pr[:, t], cm[:, t], mm[:, t],
                dual_mv=(dual[:, t] if has_dual else None),
                canonical_sign=(ss[:, t] if has_dual else None),
                target_shape=(12, 12), target_batch=4,
            )
            mu, _, _, _, _, st_b = unpad_m2_outputs(
                net.forward_step(*ps.as_args(), st_b, dual_mv=ps.dual_mv, canonical_sign=ps.canonical_sign, **kw_base),
                ps.spec,
            )
            mix_mus.append(mu)

        st_u = unpad_m2_state(st_b, spec)
        for t in range(8, T):
            mu, _, _, _, _, st_u = net.forward_step(
                cv[:, t], mv[:, t], pr[:, t], cm[:, t], mm[:, t], st_u,
                dual_mv=(dual[:, t] if has_dual else None),
                canonical_sign=(ss[:, t] if has_dual else None),
                **kw_base,
            )
            mix_mus.append(mu)

    assert max((a - b).abs().max().item() for a, b in zip(ref_mus, mix_mus)) < 1e-6


# ==============================================================================
# 5. Zero-Recompile Stress Test under `torch.compile(backend="aot_eager")`
# ==============================================================================
def test_zero_recompile_stress_15_continuous_scale_shapes_aot_eager() -> None:
    """Stream 15+10 diverse continuous-scale `(N_cv, N_mv)` shapes -> compile count <= len(used_buckets), 0 repeats."""
    shapes_wave1: list[tuple[int, int]] = [
        (2, 2), (3, 2), (5, 4), (9, 6), (11, 5),
        (17, 11), (22, 10), (28, 25), (31, 20), (37, 30),
        (42, 41), (1, 1), (7, 5), (19, 14), (48, 20),
    ]
    shapes_wave2: list[tuple[int, int]] = [
        (2, 1), (4, 3), (8, 5), (10, 9), (16, 10),
        (21, 19), (33, 30), (40, 18), (45, 44), (12, 5),
    ]
    assert len(shapes_wave1) == 15
    used_buckets = {resolve_shape_bucket(c, m, compact_ms=True) for c, m in shapes_wave1}
    assert all(resolve_shape_bucket(c, m, compact_ms=True) in used_buckets for c, m in shapes_wave2)

    # Part A: Single compiled bucketed step core -> exact compile count <= len(used_buckets) & 0 repeats!
    pol_single = _make_m6_policy(seed=7101, selective_graph=True, edge_gate_mode="softmax_sink", n_layers=2).eval()
    dynamo.reset()
    counters.clear()

    single_compile_count = 0

    def _counting_backend_single(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Any:
        nonlocal single_compile_count
        single_compile_count += 1
        return _aot_eager_backend(gm, example_inputs)

    @torch.compile(backend=_counting_backend_single, dynamic=False)
    def _compiled_step_pre(
        cv_f: torch.Tensor, mv_f: torch.Tensor, pp: torch.Tensor, cm: torch.Tensor, mm: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return pol_single._step_pre_gru_compact_core(cv_f, mv_f, pp, cm, mm)

    B = 2
    pool = BucketScratchPool()
    with torch.no_grad():
        for c, m in shapes_wave1:
            cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(B, 1, c, m, compact_ms=True, seed=c * 100 + m)
            p = pad_m6_step_inputs(
                cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0],
                compact_ms=True, pool=pool,
            )
            _ = _compiled_step_pre(p.cv_feat, p.mv_feat, p.pair_prior, p.cv_mask, p.mv_mask)
        compiles_after_w1 = single_compile_count
        assert compiles_after_w1 <= len(used_buckets), f"compiled {compiles_after_w1} > {len(used_buckets)} buckets"
        assert sum(counters["graph_break"].values()) == 0

        for c, m in shapes_wave2:
            cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(B, 1, c, m, compact_ms=True, seed=5000 + c * 100 + m)
            p = pad_m6_step_inputs(
                cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0],
                compact_ms=True, pool=pool,
            )
            _ = _compiled_step_pre(p.cv_feat, p.mv_feat, p.pair_prior, p.cv_mask, p.mv_mask)
        assert single_compile_count == compiles_after_w1, (
            f"Repeat recompile detected in wave 2: {single_compile_count} > {compiles_after_w1}"
        )
        assert sum(counters["graph_break"].values()) == 0

    # Part B: Full M6Policy.compile_modules(seq=True, step=True, dynamic=False, backend=...) across 15+10 shapes
    # AND varying batch sizes B in {1, 2, 3, 4} bucketed via b_buckets=(2, 4)!
    pol_full = _make_m6_policy(seed=7102, selective_graph=True, edge_gate_mode="softmax_sink", n_layers=2).eval()
    dynamo.reset()
    counters.clear()

    full_compile_count = 0

    def _counting_backend_full(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Any:
        nonlocal full_compile_count
        full_compile_count += 1
        return _aot_eager_backend(gm, example_inputs)

    backend_name = "_shape_bucket_counting_aot_eager_test"
    dynamo.register_backend(_counting_backend_full, name=backend_name)
    pol_full.compile_modules(seq=True, step=True, dynamic=False, backend=backend_name, step_fused=True)

    pool_full = BucketScratchPool()
    # 2 compiled hooks per step (`step_pre_gru_compact` + `step_post_gru_compact_inplace`)
    with torch.no_grad():
        for idx, (c, m) in enumerate(shapes_wave1):
            b_cur = 1 if (idx % 2 == 0) else 2  # Both map to bucket B_b = 2!
            st = None
            for t in range(3):
                cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(b_cur, 1, c, m, compact_ms=True, seed=100 * idx + t)
                out = bucketed_m6_step(
                    pol_full, cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0],
                    state=st, inplace_state=True, compact_ms=True, b_buckets=(2, 4), pool=pool_full,
                )
                st = out["state"]
                assert out["mu_phys"].shape == (b_cur, m)

        c_step_w1 = full_compile_count
        # Exactly 2 compiled step subgraphs * len(used_buckets)
        assert c_step_w1 <= 2 * len(used_buckets), f"step compiles {c_step_w1} > {2 * len(used_buckets)}"
        assert sum(counters["graph_break"].values()) == 0

        # Wave 2: 10 MORE unseen shapes with B in {1, 2} -> ZERO new compiles!
        for idx, (c, m) in enumerate(shapes_wave2):
            b_cur = 2 if (idx % 2 == 0) else 1
            st = None
            for t in range(3):
                cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(b_cur, 1, c, m, compact_ms=True, seed=9000 + 100 * idx + t)
                out = bucketed_m6_step(
                    pol_full, cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0],
                    state=st, inplace_state=True, compact_ms=True, b_buckets=(2, 4), pool=pool_full,
                )
                st = out["state"]
                assert out["mu_phys"].shape == (b_cur, m)

        assert full_compile_count == c_step_w1, (
            f"Unexpected repeat step recompile: {full_compile_count} > {c_step_w1}"
        )
        assert sum(counters["graph_break"].values()) == 0

        # Also verify forward_seq on Wave 1 then Wave 2 -> ZERO repeat recompiles on Wave 2!
        # Use a small subset of 4 buckets for fast CPU forward_seq compile verification across 8 distinct shapes.
        seq_w1 = [(1, 1), (3, 2), (7, 5), (10, 8)]       # -> buckets (2,2), (5,4), (12,5), (12,12)
        seq_w2 = [(2, 1), (4, 4), (11, 5), (9, 7)]       # -> SAME 4 buckets!
        c_before_seq = full_compile_count
        for idx, (c, m) in enumerate(seq_w1):
            cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(2, 6, c, m, compact_ms=True, seed=300 + idx)
            out = bucketed_m6_forward_seq(
                pol_full, cv, mv, pp, cm, mm, ss, dm, compact_ms=True, b_buckets=(2, 4),
            )
            assert out["a_pub"].shape == (2, 6, m)
        c_after_seq_w1 = full_compile_count
        assert c_after_seq_w1 > c_before_seq
        assert sum(counters["graph_break"].values()) == 0

        for idx, (c, m) in enumerate(seq_w2):
            cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(1, 6, c, m, compact_ms=True, seed=400 + idx)
            out = bucketed_m6_forward_seq(
                pol_full, cv, mv, pp, cm, mm, ss, dm, compact_ms=True, b_buckets=(2, 4),
            )
            assert out["a_pub"].shape == (1, 6, m)
        assert full_compile_count == c_after_seq_w1, (
            f"Unexpected repeat seq recompile: {full_compile_count} > {c_after_seq_w1}"
        )
        assert sum(counters["graph_break"].values()) == 0

    pol_full.uncompile_modules()


# ==============================================================================
# 6. Zero Host-Device Syncs (`aten._local_scalar_dense == 0` + AST Scan)
# ==============================================================================
def test_zero_item_syncs_ast_and_local_scalar_dense() -> None:
    """Verify ZERO `.item()` calls in `aio/m6/shape_bucket.py` (AST) AND `aten._local_scalar_dense == 0` at runtime."""
    # 1. Static AST scan of `aio/m6/shape_bucket.py`
    src_path = Path(__file__).resolve().parent.parent / "aio" / "m6" / "shape_bucket.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    item_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert item_calls == [], f"Forbidden .item() sync calls found in shape_bucket.py at lines {item_calls}"

    # 2. Runtime TorchDispatchMode asserting aten._local_scalar_dense == 0 across ALL pad/unpad/pool paths
    pol = _make_m6_policy(seed=6601, use_latent_coord_v2=True).eval()
    net = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=16, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=4).eval()
    pool = BucketScratchPool()

    cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(3, 6, 7, 5, compact_ms=False, seed=6602)
    aux_t = _make_aux_targets(3, 6, 7, 5, seed=6603)
    alive = torch.ones(3, 6)
    am = torch.ones(3, 6, 5)
    tgt_a = torch.zeros(3, 6, 5)

    m2_cv, m2_mv, m2_pr, m2_cm, m2_mm, m2_ss, m2_dm = _make_m2_batch(3, 6, 7, 5, has_dual=True, seed=6604)

    with torch.no_grad():
        st_m6_init = pol.step(cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0], compact_ms=False)["state"]
        _, _, _, _, _, st_m2_init = net.forward_step(
            m2_cv[:, 0], m2_mv[:, 0], m2_pr[:, 0], m2_cm[:, 0], m2_mm[:, 0], None,
            dual_mv=m2_dm[:, 0], canonical_sign=m2_ss[:, 0], force_dual=True,
        )

    counter = _LocalScalarDenseCounter()
    with torch.no_grad(), counter:
        # Step pad/unpad (with scratch pool & batch bucketing)
        for t in range(3):
            p_st = pad_m6_step_inputs(
                cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t],
                b_buckets=DEFAULT_BATCH_BUCKETS, pool=pool, return_unit_mask=True,
            )
            fake_out = {
                "mu_phys": torch.zeros(p_st.spec.bucket_b, p_st.spec.bucket_mv),
                "log_std_phys": torch.zeros(p_st.spec.bucket_b, p_st.spec.bucket_mv),
                "a_can": torch.zeros(p_st.spec.bucket_b, p_st.spec.bucket_mv),
                "a_pub": torch.zeros(p_st.spec.bucket_b, p_st.spec.bucket_mv),
                "state": None,
            }
            _ = unpad_m6_step_outputs(fake_out, p_st.spec)

        # Seq pad/unpad (including aux_targets & sel_targets)
        p_sq = pad_m6_seq_inputs(
            cv, mv, pp, cm, mm, ss, dm,
            action_mask=am, target_a=tgt_a, alive=alive,
            dir_known=torch.ones(3, 5, dtype=torch.bool),
            unit_w=torch.ones(3), has_linear=torch.ones(3), plan_mask=am,
            aux_targets=aux_t,
            sel_targets={"keff": aux_t["keff"], "alive": alive, "has_prior": pp[..., 2]},
            b_buckets=DEFAULT_BATCH_BUCKETS, pool=pool, return_unit_mask=True,
        )
        fake_seq_out = {
            "mu_phys": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_mv),
            "log_std_phys": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_mv),
            "a_can": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_mv),
            "a_pub": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_mv),
            "h_cv": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_cv, 32),
            "h_mv_phys": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_mv, 32),
            "e_cm_phys": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_cv, p_sq.spec.bucket_mv, 16),
            "aux": {
                "sel_logits_pipe": torch.zeros(p_sq.spec.bucket_b, 6, p_sq.spec.bucket_cv, 2 * p_sq.spec.bucket_mv),
                "sel_logits_c2m": torch.zeros(2, p_sq.spec.bucket_b, 6, p_sq.spec.bucket_cv, 2 * p_sq.spec.bucket_mv),
                "sel_logits_m2c": torch.zeros(2, p_sq.spec.bucket_b, 6, p_sq.spec.bucket_cv, 2 * p_sq.spec.bucket_mv),
            },
            "state": None,
        }
        _ = unpad_m6_seq_outputs(fake_seq_out, p_sq.spec)

        # M6State pad/unpad (including CascadedMSState & B-padding)
        st_m6_p = pad_m6_state(st_m6_init, p_sq.spec)
        _ = unpad_m6_state(st_m6_p, p_sq.spec)

        # M2 inputs/outputs & PolicyStateM2 pad/unpad
        p_m2 = pad_m2_inputs(
            m2_cv, m2_mv, m2_pr, m2_cm, m2_mm,
            dual_mv=m2_dm, canonical_sign=m2_ss, b_buckets=DEFAULT_BATCH_BUCKETS, pool=pool,
        )
        fake_m2_out = (
            torch.zeros(p_m2.spec.bucket_b, 6, p_m2.spec.bucket_mv),
            torch.zeros(p_m2.spec.bucket_b, 6, p_m2.spec.bucket_mv),
            torch.zeros(p_m2.spec.bucket_b, 6, p_m2.spec.bucket_cv, 32),
            torch.zeros(p_m2.spec.bucket_b, 6, p_m2.spec.bucket_mv, 32),
            torch.zeros(p_m2.spec.bucket_b, 6, p_m2.spec.bucket_cv, p_m2.spec.bucket_mv, 16),
            [torch.zeros(p_m2.spec.bucket_b, 6, p_m2.spec.bucket_mv)],
        )
        _ = unpad_m2_outputs(fake_m2_out, p_m2.spec)
        st_m2_p = pad_m2_state(st_m2_init, p_m2.spec)
        _ = unpad_m2_state(st_m2_p, p_m2.spec)

    assert counter.count == 0, f"Expected 0 aten._local_scalar_dense syncs, got {counter.count}"


def test_bucketed_wrappers_smoke_m6_and_m2() -> None:
    """Smoke-test high-level convenience wrappers `bucketed_m6_*` and `bucketed_m2_*`."""
    pol = _make_m6_policy(seed=501).eval()
    net = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=16, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=4).eval()
    cv, mv, pp, cm, mm, ss, dm = _make_m6_seq_batch(2, 6, 7, 5, compact_ms=True, seed=502)
    m2_cv, m2_mv, m2_pr, m2_cm, m2_mm, _, _ = _make_m2_batch(2, 6, 7, 5, has_dual=False, seed=503)

    with torch.no_grad():
        r_m6_e = pol.forward_seq(cv, mv, pp, cm, mm, ss, dm, compact_ms=True)
        r_m6_b = bucketed_m6_forward_seq(pol, cv, mv, pp, cm, mm, ss, dm, compact_ms=True)
        assert (r_m6_e["a_pub"] - r_m6_b["a_pub"]).abs().max().item() < 1e-6

        mu_e = net.forward_seq(m2_cv, m2_mv, m2_pr, m2_cm, m2_mm)[0]
        mu_b = bucketed_m2_forward_seq(net, m2_cv, m2_mv, m2_pr, m2_cm, m2_mm)[0]
        assert (mu_e - mu_b).abs().max().item() < 1e-6

        st_e = st_b = None
        for t in range(4):
            me, _, _, _, _, st_e = net.forward_step(
                m2_cv[:, t], m2_mv[:, t], m2_pr[:, t], m2_cm[:, t], m2_mm[:, t], st_e, known_no_dual=True
            )
            mb, _, _, _, _, st_b = bucketed_m2_forward_step(
                net, m2_cv[:, t], m2_mv[:, t], m2_pr[:, t], m2_cm[:, t], m2_mm[:, t], st_b, known_no_dual=True
            )
            assert (me - mb).abs().max().item() < 1e-6
