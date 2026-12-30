"""Tests for Zero-Sync CUDA-Graph / Compiled Rollout Stepper, Frame Buffer & Feature Packer.

Verifies all Constitution §3.3 and G4 Roof-Line Perf-3 guarantees:
  1. Exact `< 1e-5` FP32 parity across `T = 160` ticks (explicitly crossing `W = 128` temporal
     window wraparound AND `max_lag = 128` edge-pipe wraparound) for `compact_ms=True` & `False`,
     `use_temporal=True/False`, `use_latent_coord_v2=True/False`, partial masks, and mid-rollout
     per-row resets (`reset_mask`), plus `< 1e-2` BF16 autocast parity.
  2. Exact `0` per-tick `aten._local_scalar_dense` host-device syncs across `CUDAGraphM6Stepper`,
     `ZeroSyncAIOM2Stepper`, `PreallocatedRolloutFrameBuffer`, and `FusedObsFeaturePacker`.
  3. Exact `0` repeat recompiles and `0` graph breaks across `T = 192` ticks (crossing `t = 0`,
     `t = 1`, `W = 128` wraparound, `max_lag + 1 = 129` wraparound, `reset_mask`, `reset()`, and
     stride-0 expanded masks) under `torch.compile(backend="aot_eager")`.
  4. Bit-for-bit (`0.000e+00`) parity of `PreallocatedRolloutFrameBuffer` vs `torch.stack` and
     `stack_tri_frames`, with 100% static `data_ptr()` invariance across episodes.
  5. Exact `< 1e-5` FP32 parity and zero-sync static-buffer invariance of `FusedObsFeaturePacker`
     across `clean_v2`, `m2_legacy`, and `m2_teacher` (both `normalized` and `physical` units).
  6. Exact `capture_cuda_graph_step` protocol (private side stream, 3 warmup ticks, pre/post state
     reset, shared pool, replay, graceful fallback on capture error, plus live CUDA / MPS checks).
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from typing import Any, Callable, Iterator, Optional

import pytest
import torch
from torch._dynamo.utils import counters
from torch.utils._python_dispatch import TorchDispatchMode

from aio.m2_net import AIOM2Net, CF_M2, MF_M2, encode_public_obs_m2_dual
from aio.m6.dual_rollout import stack_tri_frames
from aio.m6.model import (
    CF_M6,
    M6Config,
    M6ObsTracker,
    M6Policy,
    extract_m6_clean_v2_step_features,
    extract_m6_step_features,
)
from aio.m6.step_fastpath import (
    CUDAGraphM6Stepper,
    FusedObsFeaturePacker,
    PreallocatedRolloutFrameBuffer,
    StepBucketKey,
    TensorCursorRingBridge,
    ZeroSyncAIOM2Stepper,
    capture_cuda_graph_step,
)


class _SyncCounter(TorchDispatchMode):
    """Counts every `aten._local_scalar_dense` host-device sync inside a block."""

    def __init__(self) -> None:
        self.count: int = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
    ) -> Any:
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


def _make_cfg(
    *,
    temp_window: int = 128,
    max_lag: int = 128,
    use_temporal: bool = True,
    use_latent_coord_v2: bool = False,
    selective_graph: bool = True,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    edge_gate_mode: str = "softmax_sink",
) -> M6Config:
    return M6Config(
        size="small",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        k_per_bin=2,
        k_pipe=4,
        max_lag=max_lag,
        temp_window=temp_window,
        use_temporal=use_temporal,
        selective_graph=selective_graph,
        obs_version=obs_version,
        action_space=action_space,
        edge_gate_mode=edge_gate_mode if selective_graph else "sigmoid_sq",
        use_latent_coord_v2=use_latent_coord_v2,
    )


def _make_step_stream(
    B: int,
    T: int,
    C: int,
    M: int,
    mf_dim: int,
    *,
    seed: int,
    compact_ms: bool,
    partial_masks: bool = True,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> list[tuple[torch.Tensor, ...]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Time-invariant sign & mask per unit when compact_ms=True (per M6Policy.step contract)
    cm_base = torch.ones(B, C, dtype=dtype)
    mm_base = torch.ones(B, M, dtype=dtype)
    if partial_masks and C >= 3 and M >= 2:
        cm_base[-1, -1] = 0.0
        mm_base[-1, -1] = 0.0
    ss_base = torch.where(torch.rand(B, M, generator=g) > 0.5, 1.0, -1.0).to(dtype)
    if compact_ms:
        dual_base = torch.zeros(B, M, dtype=torch.bool)
    else:
        dual_base = (torch.rand(B, M, generator=g) > 0.45) & (mm_base > 0.5)
        if M >= 1:
            dual_base[0, 0] = True

    ticks: list[tuple[torch.Tensor, ...]] = []
    for _ in range(T):
        cv = torch.randn(B, C, CF_M6, generator=g, dtype=dtype) * cm_base[..., None]
        mv = torch.randn(B, M, mf_dim, generator=g, dtype=dtype) * mm_base[..., None]
        pp = torch.zeros(B, C, M, 3, dtype=dtype)
        edge_m = cm_base[:, :, None] * mm_base[:, None, :]
        pp[..., 0] = ((torch.rand(B, C, M, generator=g) > 0.5).to(dtype) * 2.0 - 1.0) * edge_m
        pp[..., 1] = (torch.rand(B, C, M, generator=g) > 0.35).to(dtype) * edge_m
        pp[..., 2] = pp[..., 1]
        ticks.append(
            tuple(
                t.to(device=device)
                for t in (cv, mv, pp, cm_base.clone(), mm_base.clone(), ss_base.clone(), dual_base.clone())
            )
        )
    return ticks


def _make_synthetic_obs(
    B: int,
    C: int,
    M: int,
    *,
    seed: int,
    with_write_point: bool = True,
    with_pair_sign: bool = True,
    with_readback: bool = True,
    with_cmd_real: bool = True,
    units: str = "normalized",
    scale_mult: float = 1.0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dt_v = torch.full((B,), 5.0 if units == "physical" else 1.0, dtype=torch.float32)
    y = (torch.randn(B, C, generator=g) * 0.8) * scale_mult
    tgt = (torch.randn(B, C, generator=g) * 0.5) * scale_mult
    lo = tgt - (0.5 + torch.rand(B, C, generator=g)) * scale_mult
    hi = tgt + (0.5 + torch.rand(B, C, generator=g)) * scale_mult
    tol = (0.2 + 0.3 * torch.rand(B, C, generator=g)) * scale_mult
    band = (0.4 + 0.4 * torch.rand(B, C, generator=g)) * scale_mult
    cv_mask = torch.ones(B, C, dtype=torch.float32)
    mv_mask = torch.ones(B, M, dtype=torch.float32)
    if C >= 3:
        cv_mask[-1, -1] = 0.0
    if M >= 3:
        mv_mask[-1, -1] = 0.0
    is_trk = (torch.rand(B, C, generator=g) > 0.3).float() * cv_mask
    is_zon = (1.0 - is_trk) * cv_mask
    is_dv = torch.zeros(B, C, dtype=torch.float32)
    known = (torch.rand(B, C, generator=g) > 0.15).float() * cv_mask
    age = (torch.rand(B, C, generator=g) * 4.0) * (dt_v[:, None] if units == "physical" else 1.0)
    prio = 1.0 + torch.rand(B, C, generator=g) * 3.0

    u_lo = (-1.0 - torch.rand(B, M, generator=g) * 0.5) * scale_mult
    u_hi = (1.0 + torch.rand(B, M, generator=g) * 0.5) * scale_mult
    u = u_lo + torch.rand(B, M, generator=g) * (u_hi - u_lo)
    slew_nom = (0.1 + 0.05 * torch.rand(B, M, generator=g)) * scale_mult
    slew = slew_nom * (0.5 + 0.5 * torch.rand(B, M, generator=g))
    gain_sign = torch.where(
        torch.rand(B, M, generator=g) > 0.25,
        torch.where(torch.rand(B, M, generator=g) > 0.5, 1.0, -1.0),
        torch.zeros(B, M),
    ) * mv_mask
    pairing = (torch.rand(B, C, M, generator=g) > 0.5).float() * cv_mask[:, :, None] * mv_mask[:, None, :]

    obs: dict[str, torch.Tensor] = {
        "cv_value": y,
        "cv_target": tgt,
        "cv_lo": lo,
        "cv_hi": hi,
        "cv_tol": tol,
        "cv_band": band,
        "cv_mask": cv_mask,
        "cv_is_tracked": is_trk,
        "cv_is_zone": is_zon,
        "cv_is_dv": is_dv,
        "cv_known": known,
        "cv_age": age,
        "cv_priority": prio,
        "dt": dt_v,
        "mv_pos": u,
        "mv_lo": u_lo,
        "mv_hi": u_hi,
        "mv_slew": slew,
        "mv_slew_nom": slew_nom,
        "mv_mask": mv_mask,
        "gain_sign": gain_sign,
        "pairing": pairing,
    }
    if with_pair_sign:
        obs["pair_sign"] = (
            torch.where(torch.rand(B, C, M, generator=g) > 0.5, 1.0, -1.0) * pairing
        )
    if with_write_point:
        wp_lo = u_lo - 0.1 * scale_mult
        wp_hi = u_hi + 0.1 * scale_mult
        wp_pos = wp_lo + torch.rand(B, M, generator=g) * (wp_hi - wp_lo)
        obs["mv_write_point_pos"] = wp_pos
        obs["mv_write_point_lo"] = wp_lo
        obs["mv_write_point_hi"] = wp_hi
        obs["mv_write_point_slew_nom"] = slew_nom
        obs["mv_write_point_slew"] = slew
    if with_readback:
        u_ref = obs["mv_write_point_pos"] if with_write_point else u
        u_ach = u_ref + torch.randn(B, M, generator=g) * 0.05 * scale_mult
        if with_write_point:
            obs["mv_write_point_achieved"] = u_ach
        else:
            obs["mv_achieved"] = u_ach
        obs["mv_ach_known"] = (torch.rand(B, M, generator=g) > 0.2).float() * mv_mask
        obs["mv_ach_same_dim"] = (torch.rand(B, M, generator=g) > 0.25).float() * mv_mask
        obs["mv_sat"] = (torch.rand(B, M, generator=g) * 2.0 - 1.0) * mv_mask
        obs["mv_confirmed"] = (torch.rand(B, M, generator=g) > 0.15).float() * mv_mask
        obs["mv_lim_conflict"] = (torch.rand(B, M, generator=g) > 0.85).float() * mv_mask
        obs["mv_write_auth"] = (torch.rand(B, M, generator=g) > 0.1).float() * mv_mask
        obs["mv_write_window_open"] = (torch.rand(B, M, generator=g) > 0.15).float() * mv_mask
    if with_cmd_real:
        obs["mv_du_cmd"] = torch.randn(B, M, generator=g) * 0.25
        obs["mv_du_real"] = torch.randn(B, M, generator=g) * 0.25
        obs["mv_du_cmd_valid"] = (torch.rand(B, M, generator=g) > 0.2).float() * mv_mask
        obs["mv_du_real_valid"] = (torch.rand(B, M, generator=g) > 0.2).float() * mv_mask
    return obs


def _activate_zero_init_layers(pol: M6Policy, seed: int = 99) -> M6Policy:
    """Perturb zero-init residual outputs so axial_mix, pipe_out, and latent_coord_v2 run non-trivially."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.04, generator=g)
        pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.04, generator=g)
        if pol.ms_ema is not None:
            pol.ms_ema.out_proj.weight.normal_(0.0, 0.04, generator=g)
        if pol.mid_edge_refiner is not None:
            for p in pol.mid_edge_refiner.parameters():
                if p.abs().max().item() == 0.0:
                    p.normal_(0.0, 0.04, generator=g)
        if pol.latent_readout is not None:
            for p in pol.latent_readout.parameters():
                if p.abs().max().item() == 0.0:
                    p.normal_(0.0, 0.04, generator=g)
        for blk in pol.blocks:
            if blk.two_hop_bias is not None:
                for p in blk.two_hop_bias.parameters():
                    if p.abs().max().item() == 0.0:
                        p.normal_(0.0, 0.04, generator=g)
    return pol


# ==============================================================================
# 1. Exact < 1e-5 FP32 Parity Across T = 160 Ticks (Crossing W = 128 Wraparound)
# ==============================================================================
@pytest.mark.parametrize("compact_ms", [True, False])
@pytest.mark.parametrize("use_temporal,use_latent_coord_v2", [(True, False), (True, True), (False, False)])
def test_cudagraph_m6_stepper_160_tick_wraparound_parity_resets_and_masks(
    compact_ms: bool,
    use_temporal: bool,
    use_latent_coord_v2: bool,
) -> None:
    """Exact < 1e-5 FP32 parity across T = 160 ticks crossing W = 128 & max_lag = 128 with resets & masks."""
    torch.manual_seed(6209)
    cfg = _make_cfg(
        temp_window=128,
        max_lag=128,
        use_temporal=use_temporal,
        use_latent_coord_v2=use_latent_coord_v2,
    )
    pol = _activate_zero_init_layers(M6Policy(cfg), seed=6209).eval()
    stepper = CUDAGraphM6Stepper(pol, backend="eager")

    B, T, C, M = 3, 160, 4, 3
    ticks = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=1601, compact_ms=compact_ms, partial_masks=True)

    reset_schedule = {
        45: torch.tensor([True, False, False]),
        128: torch.tensor([False, True, False]),  # exact W = 128 wraparound boundary reset!
        142: torch.tensor([False, False, True]),
    }

    se = None
    max_err_a_can = 0.0
    max_err_a_pub = 0.0
    max_err_mu = 0.0
    max_err_ls = 0.0
    max_err_db = 0.0
    initial_ptrs: dict[str, int] = {}

    with torch.no_grad():
        for t_i in range(T):
            rm = reset_schedule.get(t_i)
            if rm is not None and se is not None:
                se = M6Policy.reset_state_rows(se, rm)
            re = pol.step(*ticks[t_i], se, inplace_state=False, compact_ms=compact_ms)
            se = re["state"]

            rf = stepper.step(
                *ticks[t_i],
                compact_ms=compact_ms,
                reset_mask=rm,
                return_state=True,
                clone_outputs=True,
            )

            max_err_a_can = max(max_err_a_can, float((re["a_can"] - rf["a_can"]).abs().max().item()))
            max_err_a_pub = max(max_err_a_pub, float((re["a_pub"] - rf["a_pub"]).abs().max().item()))
            max_err_mu = max(max_err_mu, float((re["mu_phys"] - rf["mu_phys"]).abs().max().item()))
            max_err_ls = max(max_err_ls, float((re["log_std_phys"] - rf["log_std_phys"]).abs().max().item()))
            max_err_db = max(max_err_db, float((re["delta_box_pub"] - rf["delta_box_pub"]).abs().max().item()))

            st_f = rf["state"]
            assert st_f.ptr == se.ptr
            assert st_f.filled == se.filled
            assert st_f.step_count == se.step_count
            assert st_f.t_ptr == se.t_ptr
            assert st_f.t_all_full == se.t_all_full
            assert st_f.t_min_filled == se.t_min_filled

            cur_ptrs = stepper.buffer_ptrs()
            if t_i == 0:
                initial_ptrs = cur_ptrs
            else:
                assert cur_ptrs == initial_ptrs, f"Static buffer pointer changed at tick {t_i}"

    assert max_err_a_can < 1e-5, f"a_can max err {max_err_a_can:.3e} >= 1e-5"
    assert max_err_a_pub < 1e-5, f"a_pub max err {max_err_a_pub:.3e} >= 1e-5"
    assert max_err_mu < 1e-5, f"mu_phys max err {max_err_mu:.3e} >= 1e-5"
    assert max_err_ls < 1e-5, f"log_std_phys max err {max_err_ls:.3e} >= 1e-5"
    assert max_err_db < 1e-5, f"delta_box_pub max err {max_err_db:.3e} >= 1e-5"

    # Full episode reset must preserve all buffer addresses and match tick-0 fresh eager output
    stepper.reset()
    assert stepper.buffer_ptrs() == initial_ptrs
    with torch.no_grad():
        re0 = pol.step(*ticks[0], None, inplace_state=False, compact_ms=compact_ms)
        rf0 = stepper.step(*ticks[0], compact_ms=compact_ms)
        assert float((re0["a_can"] - rf0["a_can"]).abs().max().item()) < 1e-5


def test_cudagraph_m6_stepper_bf16_autocast_parity_and_external_state_handoff() -> None:
    """Verify Constitution §3.3 BF16 autocast parity (< 1e-2) and prefix forward_seq -> step handoff."""
    torch.manual_seed(6210)
    cfg = _make_cfg(temp_window=16, max_lag=16, use_temporal=True, use_latent_coord_v2=True)
    pol = M6Policy(cfg).eval()

    # 1. BF16 autocast parity on CPU
    B, T, C, M = 2, 24, 4, 3
    ticks = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=210, compact_ms=True)
    stepper_bf16 = CUDAGraphM6Stepper(pol, backend="eager", autocast_dtype=torch.bfloat16)
    se = None
    max_bf16_err = 0.0
    with torch.no_grad():
        for t_i in range(T):
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                re = pol.step(*ticks[t_i], se, inplace_state=False, compact_ms=True)
            se = re["state"]
            rf = stepper_bf16.step(*ticks[t_i], compact_ms=True)
            max_bf16_err = max(max_bf16_err, float((re["a_can"] - rf["a_can"]).abs().max().item()))
    assert max_bf16_err < 1e-2, f"BF16 autocast max err {max_bf16_err:.3e} >= 1e-2"

    # 2. External prefix M6State from forward_seq -> CUDAGraphM6Stepper -> export_state -> eager step
    stepper_fp32 = CUDAGraphM6Stepper(pol, backend="eager")
    prefix = tuple(torch.stack([ticks[k][j] for k in range(10)], dim=1) for j in range(7))
    with torch.no_grad():
        st_pref = pol.forward_seq(*prefix, compact_ms=True)["state"]
        se2 = st_pref
        sf2 = st_pref
        for t_i in range(10, T):
            re = pol.step(*ticks[t_i], se2, inplace_state=False, compact_ms=True)
            rf = stepper_fp32.step(*ticks[t_i], state=sf2, compact_ms=True)
            se2, sf2 = re["state"], rf["state"]
            assert float((re["a_can"] - rf["a_can"]).abs().max().item()) < 1e-5
        exported = stepper_fp32.export_state(clone=True)
        re_next = pol.step(*ticks[0], se2, inplace_state=False, compact_ms=True)
        rf_next = pol.step(*ticks[0], exported, inplace_state=False, compact_ms=True)
        assert float((re_next["a_can"] - rf_next["a_can"]).abs().max().item()) < 1e-5


def test_cudagraph_m6_stepper_siso_and_lru_cache_eviction_and_inplace_weight_update() -> None:
    """Verify SISO (C=1, M=1, B=1), LRU cache eviction, and in-place optimizer weight updates."""
    torch.manual_seed(6211)
    cfg = _make_cfg(temp_window=8, max_lag=8, use_temporal=True, action_space="slew_v1", obs_version="m2_legacy")
    pol = M6Policy(cfg).eval()
    stepper = CUDAGraphM6Stepper(pol, max_cache_size=2, backend="eager")

    # Bucket 1: SISO B=1, C=1, M=1
    t_siso = _make_step_stream(1, 12, 1, 1, cfg.mf_dim, seed=11, compact_ms=True, partial_masks=False)
    se = None
    with torch.no_grad():
        for t_i in range(12):
            re = pol.step(*t_siso[t_i], se, inplace_state=False, compact_ms=True)
            se = re["state"]
            rf = stepper.step(*t_siso[t_i], compact_ms=True)
            assert float((re["a_can"] - rf["a_can"]).abs().max().item()) < 1e-5
    assert stepper.cache_info().size == 1

    # Bucket 2: (2, 4, 3, compact=True)
    t_b2 = _make_step_stream(2, 4, 4, 3, cfg.mf_dim, seed=12, compact_ms=True)
    stepper.step(*t_b2[0], compact_ms=True)
    assert stepper.cache_info().size == 2 and stepper.cache_info().evictions == 0

    # Touch Bucket 1 so Bucket 2 is LRU, then add Bucket 3 -> evicts Bucket 2!
    stepper.step(*t_siso[0], state=None, compact_ms=True)
    t_b3 = _make_step_stream(2, 4, 5, 3, cfg.mf_dim, seed=13, compact_ms=False)
    stepper.step(*t_b3[0], compact_ms=False)
    info = stepper.cache_info()
    assert info.size == 2 and info.evictions == 1
    assert any(k.n_cv == 1 and k.n_mv == 1 for k in info.keys)
    assert any(k.n_cv == 5 and not k.compact_ms for k in info.keys)

    # In-place weight update (like MuonAdamW / EMA lerp_) immediately reflected with ZERO cache miss!
    misses_before = stepper.cache_info().misses
    with torch.no_grad():
        for p in pol.parameters():
            p.mul_(0.7)
        stepper.reset()
        re_upd = pol.step(*t_b3[0], None, inplace_state=False, compact_ms=False)
        rf_upd = stepper.step(*t_b3[0], compact_ms=False)
        assert float((re_upd["a_can"] - rf_upd["a_can"]).abs().max().item()) < 1e-5
    assert stepper.cache_info().misses == misses_before


# ==============================================================================
# 2. Exact ZERO Per-Tick `aten._local_scalar_dense` Host-Device Syncs
# ==============================================================================
def test_zero_per_tick_host_device_syncs_across_all_fastpath_components() -> None:
    """Verify EXACT 0 `aten._local_scalar_dense` syncs in M6 stepper, AIOM2 stepper, frame buffer & packer."""
    torch.manual_seed(6212)
    cfg = _make_cfg(temp_window=16, max_lag=16, use_temporal=True, use_latent_coord_v2=True)
    pol = M6Policy(cfg).eval()
    B, C, M, T = 2, 4, 3, 24

    # 2a. CUDAGraphM6Stepper (compact_ms=True & False, crossing W=16, with reset_mask & export_state)
    for compact_ms in (True, False):
        stepper = CUDAGraphM6Stepper(pol, backend="eager")
        ticks = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=200 + int(compact_ms), compact_ms=compact_ms)
        # Warm bucket creation on tick 0, then verify 0 syncs on ticks 0..T-1 including reset_mask
        stepper.step(*ticks[0], compact_ms=compact_ms)
        stepper.reset()
        rm = torch.tensor([True, False])
        with torch.no_grad(), _SyncCounter() as sc:
            for t_i in range(T):
                stepper.step(
                    *ticks[t_i],
                    compact_ms=compact_ms,
                    reset_mask=(rm if t_i == 16 else None),
                    return_state=True,
                    clone_outputs=False,
                )
            _ = stepper.export_state(clone=False)
        assert sc.count == 0, f"Detected {sc.count} host-device syncs in CUDAGraphM6Stepper (compact_ms={compact_ms})"

    # 2b. PreallocatedRolloutFrameBuffer
    fbuf = PreallocatedRolloutFrameBuffer.for_m6_rollout(
        T, B, C, M, mf_dim=cfg.mf_dim, include_outputs=True, include_training_masks=False
    )
    ticks_c = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=202, compact_ms=True)
    stepper_c = CUDAGraphM6Stepper(pol, backend="eager")
    stepper_c.step(*ticks_c[0], compact_ms=True)
    stepper_c.reset()
    with torch.no_grad(), _SyncCounter() as sc_fb:
        for t_i in range(T):
            stepper_c.step_into(fbuf, t_i, *ticks_c[t_i], compact_ms=True, record_inputs=True)
        _ = fbuf.get("cv_feat", time_dim=1)
        _ = fbuf.get("a_can", time_dim=0)
    assert sc_fb.count == 0, f"Detected {sc_fb.count} syncs in step_into + PreallocatedRolloutFrameBuffer"

    # 2c. FusedObsFeaturePacker (clean_v2, m2_legacy, m2_teacher)
    obs_seq = [_make_synthetic_obs(B, C, M, seed=300 + t_i) for t_i in range(8)]
    rm = torch.tensor([False, True])
    act_dummy = torch.zeros(B, M)
    for ov in ("clean_v2", "m2_legacy", "m2_teacher"):
        packer = FusedObsFeaturePacker(B, C, M, obs_version=ov, units="normalized")
        # Prime staging pool on tick 0, then reset & measure 0 syncs across full sequence
        packer.pack(obs_seq[0])
        packer.reset()
        with torch.no_grad(), _SyncCounter() as sc_pk:
            for t_i, ob in enumerate(obs_seq):
                if t_i == 4:
                    packer.reset_rows(rm)
                packer.pack(ob, clone_outputs=False)
                packer.update_prev_action(act_dummy, prev_du_req_box=(act_dummy if ov == "clean_v2" else None))
        assert sc_pk.count == 0, f"Detected {sc_pk.count} syncs in FusedObsFeaturePacker(obs_version={ov!r})"

    # 2d. ZeroSyncAIOM2Stepper (both use_dual=False & use_dual=True) + < 1e-5 parity vs eager AIOM2Net!
    net_m2 = AIOM2Net(d=64, n_layers=2, n_heads=2, d_pair=16, n_plan_iters=1, window=8).eval()
    m2_stepper = ZeroSyncAIOM2Stepper(net_m2, amp=False)
    g = torch.Generator(device="cpu").manual_seed(777)
    for use_dual in (False, True):
        m2_stepper.reset(use_dual=use_dual)
        st_eager = None
        max_m2_err = 0.0
        with torch.no_grad():
            for t_i in range(14):
                cv = torch.randn(B, C, CF_M2, generator=g)
                mv = torch.randn(B, M, MF_M2, generator=g)
                pr = (torch.rand(B, C, M, generator=g) > 0.5).float() * 2.0 - 1.0
                cm = torch.ones(B, C)
                mm = torch.ones(B, M)
                ss = torch.where(torch.rand(B, M, generator=g) > 0.5, 1.0, -1.0) if use_dual else torch.ones(B, M)
                dl = (torch.rand(B, M, generator=g) > 0.5) if use_dual else torch.zeros(B, M, dtype=torch.bool)
                if use_dual:
                    dl[:, 0] = True

                mu_e, _, _, _, _, st_eager = net_m2.forward_step(
                    cv, mv, pr, cm, mm, st_eager,
                    dual_mv=dl, pair_is_signed=True, canonical_sign=ss,
                    force_dual=use_dual, known_no_dual=(not use_dual),
                )
                a_pub_e = (torch.tanh(mu_e.float()) * mm) * ss

                with _SyncCounter() as sc_m2:
                    res_m2 = m2_stepper.step(
                        cv, mv, pr, cm, mm,
                        dual_mv=dl, canonical_sign=ss, pair_is_signed=True, use_dual=use_dual,
                    )
                assert sc_m2.count == 0, f"Detected {sc_m2.count} syncs in ZeroSyncAIOM2Stepper(use_dual={use_dual})"
                max_m2_err = max(max_m2_err, float((a_pub_e - res_m2["a_pub"]).abs().max().item()))
        assert max_m2_err < 1e-5, f"AIOM2Net stepper max err {max_m2_err:.3e} >= 1e-5 (use_dual={use_dual})"


# ==============================================================================
# 3. Exact ZERO Repeat Recompiles Across T = 192 Ticks Under torch.compile(aot_eager)
# ==============================================================================
@pytest.mark.parametrize("compact_ms", [True, False])
def test_zero_recompiles_across_192_ticks_crossing_w128_wraparound_aot_eager(compact_ms: bool) -> None:
    """Prove via torch._dynamo counters: ZERO recompiles & ZERO graph breaks across T=192 ticks (W=128!)."""
    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(6213 + int(compact_ms))

    cfg = _make_cfg(
        temp_window=128,
        max_lag=128,
        use_temporal=True,
        use_latent_coord_v2=True,
    )
    pol = _activate_zero_init_layers(M6Policy(cfg), seed=6213 + int(compact_ms)).eval()
    stepper = CUDAGraphM6Stepper(pol, backend="aot_eager")

    B, T, C, M = 2, 192, 4, 3
    ticks = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=1920 + int(compact_ms), compact_ms=compact_ms)

    se = None
    frames_after_warmup = -1
    ugraphs_after_warmup = -1
    max_err = 0.0
    initial_ptrs: dict[str, int] = {}

    with torch.no_grad():
        for t_i in range(T):
            cv, mv, pp, cm, mm, ss, dl = ticks[t_i]
            # Inject stride-0 expanded masks on select ticks to verify zero stride-guard recompiles!
            if t_i in (5, 127, 128, 129, 160):
                cm_in = torch.ones(1, C).expand(B, C)
                mm_in = torch.ones(1, M).expand(B, M)
            else:
                cm_in, mm_in = cm, mm
            rm = torch.tensor([True, False]) if t_i == 135 else None
            if rm is not None and se is not None:
                se = M6Policy.reset_state_rows(se, rm)

            re = pol.step(cv, mv, pp, cm_in, mm_in, ss, dl, se, inplace_state=False, compact_ms=compact_ms)
            se = re["state"]
            rf = stepper.step(
                cv, mv, pp, cm_in, mm_in, ss, dl,
                compact_ms=compact_ms,
                reset_mask=rm,
                clone_outputs=True,
            )
            max_err = max(max_err, float((re["a_can"] - rf["a_can"]).abs().max().item()))

            if t_i == 0:
                frames_after_warmup = int(counters["frames"].get("total", 0))
                ugraphs_after_warmup = int(counters["stats"].get("unique_graphs", 0))
                initial_ptrs = stepper.buffer_ptrs()
                assert frames_after_warmup == 1, f"Expected 1 compiled frame, got {frames_after_warmup}"
                assert ugraphs_after_warmup == 1, f"Expected 1 unique graph, got {ugraphs_after_warmup}"
                assert sum(counters["graph_break"].values()) == 0
            else:
                assert int(counters["frames"].get("total", 0)) == frames_after_warmup, (
                    f"Recompile at tick {t_i}: frames {counters['frames'].get('total', 0)} > {frames_after_warmup}"
                )
                assert int(counters["stats"].get("unique_graphs", 0)) == ugraphs_after_warmup
                assert sum(counters["graph_break"].values()) == 0
                assert stepper.buffer_ptrs() == initial_ptrs

        # Episode reset + repeat ticks must ALSO incur ZERO new compiles!
        stepper.reset()
        se2 = None
        for t_i in range(4):
            re2 = pol.step(*ticks[t_i], se2, inplace_state=False, compact_ms=compact_ms)
            se2 = re2["state"]
            rf2 = stepper.step(*ticks[t_i], compact_ms=compact_ms)
            max_err = max(max_err, float((re2["a_can"] - rf2["a_can"]).abs().max().item()))

    assert max_err < 1e-5, f"Compiled aot_eager max err {max_err:.3e} >= 1e-5"
    assert int(counters["frames"].get("total", 0)) == frames_after_warmup
    assert int(counters["stats"].get("unique_graphs", 0)) == 1
    assert sum(counters["graph_break"].values()) == 0
    assert stepper.cache_info().backends[stepper.active_bucket_key] == "aot_eager"


# ==============================================================================
# 4. PreallocatedRolloutFrameBuffer Bit-for-Bit Parity (`0.000e+00`)
# ==============================================================================
def test_preallocated_rollout_frame_buffer_bit_exact_and_broadcast_and_gather() -> None:
    """Verify bit-for-bit (0.000e+00) parity vs torch.stack & stack_tri_frames + pointer invariance."""
    torch.manual_seed(6214)
    B_base, T_pre, T_ctrl, C, M = 3, 12, 36, 4, 3
    B3 = 3 * B_base
    T_tot = T_pre + T_ctrl

    fbuf = PreallocatedRolloutFrameBuffer.for_m6_rollout(
        T_tot, B3, C, M, mf_dim=20, include_training_masks=True, include_aux=True
    )
    ptrs_init = fbuf.buffer_ptrs()

    lists: dict[str, list[torch.Tensor]] = {k: [] for k in fbuf.fields}
    for k in range(T_tot):
        cur_b = B_base if k < T_pre else B3
        frame = {
            "cv_feat": torch.randn(cur_b, C, CF_M6),
            "mv_feat": torch.randn(cur_b, M, 20),
            "pair_prior": torch.randn(cur_b, C, M, 3),
            "cv_mask": torch.ones(cur_b, C),
            "mv_mask": torch.ones(cur_b, M),
            "s_sign": torch.where(torch.rand(cur_b, M) > 0.5, 1.0, -1.0),
            "dual_mv": torch.rand(cur_b, M) > 0.5,
            "oracle_a_can": torch.randn(cur_b, M),
            "auth_mask": torch.rand(cur_b, M) > 0.2,
            "alive": torch.rand(cur_b) > 0.1,
            "cost": torch.rand(cur_b),
            "keff": torch.randn(cur_b, C, M),
            "dead_norm": torch.rand(cur_b, C, M),
            "sprof": torch.randn(cur_b, C, M, 4),
            "is_rhp": (torch.rand(cur_b, C, M) > 0.7).float(),
            "is_frozen": (torch.rand(cur_b, C) > 0.8).float(),
            "err_true": torch.randn(cur_b, C),
            "in_flight_eff": torch.randn(cur_b, C),
            "dist_eff": torch.randn(cur_b, C),
            "is_stuck": (torch.rand(cur_b, M) > 0.8).float(),
        }
        for nm, val in frame.items():
            lists[nm].append(val)
        fbuf.append(frame, allow_broadcast=True)

    assert fbuf.length == T_tot
    for nm in fbuf.fields:
        expected_bt = stack_tri_frames(lists[nm], B_base)  # (B3, T_tot, ...)
        expected_tb = expected_bt.transpose(0, 1)          # (T_tot, B3, ...)
        got_tb = fbuf.get(nm, time_dim=0)
        got_bt = fbuf.get(nm, time_dim=1)
        assert torch.equal(got_tb, expected_tb), f"Mismatch in time_dim=0 for {nm}"
        assert torch.equal(got_bt, expected_bt), f"Mismatch in time_dim=1 for {nm}"

    # Verify gather_rows matches direct index_select bit-for-bit
    keep_rows = torch.tensor([0, 2, 4, 7], dtype=torch.long)
    gathered = fbuf.gather_rows(keep_rows, time_dim=1, half_keys=("keff", "sprof"))
    for nm in fbuf.fields:
        ref = stack_tri_frames(lists[nm], B_base).index_select(0, keep_rows)
        if nm in ("keff", "sprof"):
            ref = ref.half()
        assert torch.equal(gathered[nm], ref), f"gather_rows mismatch on {nm}"

    # Verify standard non-broadcast bit-exact parity vs torch.stack(list, dim=0/1)
    fbuf2 = PreallocatedRolloutFrameBuffer(16, 4, {"x": ((3, 5), torch.float32), "m": ((3,), torch.bool)})
    xs = [torch.randn(4, 3, 5) for _ in range(16)]
    ms = [torch.rand(4, 3) > 0.5 for _ in range(16)]
    for k in range(16):
        fbuf2.record(k, {"x": xs[k], "m": ms[k]})
    assert torch.equal(fbuf2.get("x", time_dim=0), torch.stack(xs, dim=0))
    assert torch.equal(fbuf2.get("x", time_dim=1), torch.stack(xs, dim=1))
    assert torch.equal(fbuf2.get("m", time_dim=0), torch.stack(ms, dim=0))
    assert torch.equal(fbuf2.get("m", time_dim=1), torch.stack(ms, dim=1))

    # Reset reuses exact preallocated storage pointers
    fbuf.reset()
    assert fbuf.length == 0
    assert fbuf.buffer_ptrs() == ptrs_init


# ==============================================================================
# 5. FusedObsFeaturePacker Exact Parity & Static Buffer Invariance
# ==============================================================================
@pytest.mark.parametrize("units", ["normalized", "physical"])
@pytest.mark.parametrize("with_wp,with_ps", [(True, True), (False, False)])
def test_fused_obs_feature_packer_clean_v2_parity_and_compiled_zero_recompiles(
    units: str,
    with_wp: bool,
    with_ps: bool,
) -> None:
    """Exact < 1e-5 parity vs `extract_m6_clean_v2_step_features` across ticks, resets & units."""
    B, C, M, T = 3, 5, 4, 16
    scale = 100.0 if units == "physical" else 1.0
    obs_seq = [
        _make_synthetic_obs(
            B, C, M, seed=500 + t_i, with_write_point=with_wp, with_pair_sign=with_ps,
            with_readback=True, with_cmd_real=True, units=units, scale_mult=scale,
        )
        for t_i in range(T)
    ]

    packer = FusedObsFeaturePacker(
        B, C, M, obs_version="clean_v2", action_space="box_v2", units=units, compile_pack=False
    )
    ptrs_init = packer.buffer_ptrs()
    ref_tr: Optional[M6ObsTracker] = None
    g = torch.Generator(device="cpu").manual_seed(909)
    max_cv_err = max_mv_err = max_pp_err = 0.0

    for t_i, ob in enumerate(obs_seq):
        if t_i == 7:
            rm = torch.tensor([True, False, False])
            packer.reset_rows(rm)
            assert ref_tr is not None
            ref_tr = ref_tr.reset_rows(rm)

        ref = extract_m6_clean_v2_step_features(ob, ref_tr, units=units, action_space="box_v2")
        ref_tr = ref[7]
        got = packer.pack(ob, clone_outputs=False)

        assert packer.buffer_ptrs() == ptrs_init
        max_cv_err = max(max_cv_err, float((ref[0] - got[0]).abs().max().item()))
        max_mv_err = max(max_mv_err, float((ref[1] - got[1]).abs().max().item()))
        max_pp_err = max(max_pp_err, float((ref[2] - got[2]).abs().max().item()))
        assert torch.equal(ref[3], got[3])
        assert torch.equal(ref[4], got[4])
        assert torch.equal(ref[5], got[5])
        assert torch.equal(ref[6], got[6])

        act = torch.randn(B, M, generator=g).clamp(-1.0, 1.0)
        du_box = torch.randn(B, M, generator=g).clamp(-0.5, 0.5)
        ref_tr = ref_tr.with_prev_act(act, prev_du_req_box=du_box)
        packer.update_prev_action(act, prev_du_req_box=du_box)

    assert max_cv_err < 1e-5
    assert max_mv_err < 1e-5
    assert max_pp_err < 1e-5

    # Also test compiled clean_v2 packer (aot_eager): ZERO repeat recompiles across T ticks!
    if units == "normalized" and with_wp and with_ps:
        torch._dynamo.reset()
        counters.clear()
        c_packer = FusedObsFeaturePacker(
            B, C, M, obs_version="clean_v2", action_space="box_v2", units="normalized",
            compile_pack=True, compile_backend="aot_eager",
        )
        c_tr: Optional[M6ObsTracker] = None
        frames_w = -1
        for t_i, ob in enumerate(obs_seq):
            ref = extract_m6_clean_v2_step_features(ob, c_tr, units="normalized", action_space="box_v2")
            c_tr = ref[7]
            got = c_packer.pack(ob, clone_outputs=False)
            assert float((ref[0] - got[0]).abs().max().item()) < 1e-5
            assert float((ref[1] - got[1]).abs().max().item()) < 1e-5
            assert float((ref[2] - got[2]).abs().max().item()) < 1e-5
            if t_i == 0:
                frames_w = int(counters["frames"].get("total", 0))
            else:
                assert int(counters["frames"].get("total", 0)) == frames_w
            assert sum(counters["graph_break"].values()) == 0


def test_fused_obs_feature_packer_m2_legacy_and_m2_teacher_parity() -> None:
    """Exact < 1e-5 parity vs `extract_m6_step_features(m2_legacy)` and `encode_public_obs_m2_dual`."""
    B, C, M, T = 2, 4, 3, 10
    obs_seq = [_make_synthetic_obs(B, C, M, seed=800 + t_i, with_write_point=True) for t_i in range(T)]
    g = torch.Generator(device="cpu").manual_seed(808)

    # 1. m2_legacy (16-D MV)
    pk_leg = FusedObsFeaturePacker(B, C, M, obs_version="m2_legacy", units="normalized")
    tr_leg: Optional[M6ObsTracker] = None
    for ob in obs_seq:
        ref = extract_m6_step_features(ob, tr_leg, units="normalized", obs_version="m2_legacy")
        tr_leg = ref[7]
        got = pk_leg.pack(ob, clone_outputs=False)
        assert float((ref[0] - got[0]).abs().max().item()) < 1e-5
        assert float((ref[1] - got[1]).abs().max().item()) < 1e-5
        assert float((ref[2] - got[2]).abs().max().item()) < 1e-5
        assert torch.equal(ref[6], got[6])
        act = torch.randn(B, M, generator=g).clamp(-1.0, 1.0)
        tr_leg = tr_leg.with_prev_act(act)
        pk_leg.update_prev_action(act)

    # 2. m2_teacher (12-D MV matching encode_public_obs_m2_dual)
    pk_tea = FusedObsFeaturePacker(B, C, M, obs_version="m2_teacher", units="normalized")
    prev_act: Optional[torch.Tensor] = None
    for t_i, ob in enumerate(obs_seq):
        ob_m2 = dict(ob)
        ob_m2["cv_prev"] = obs_seq[max(0, t_i - 1)]["cv_value"]
        ob_m2["cv_prev_target"] = obs_seq[max(0, t_i - 1)]["cv_target"]
        ob_m2["mv_prev_pos"] = obs_seq[max(0, t_i - 1)]["mv_pos"]
        ref_t = encode_public_obs_m2_dual(ob_m2, prev_act, dtype=torch.float32, units="normalized")
        got_t = pk_tea.pack(ob_m2, prev_act=prev_act, clone_outputs=False)
        assert float((ref_t[0] - got_t[0]).abs().max().item()) < 1e-5
        assert float((ref_t[1] - got_t[1]).abs().max().item()) < 1e-5
        assert float((ref_t[2] - got_t[2]).abs().max().item()) < 1e-5
        assert torch.equal(ref_t[6], got_t[6])
        assert ref_t[7] == got_t[7]
        prev_act = torch.randn(B, M, generator=g).clamp(-1.0, 1.0)


# ==============================================================================
# 6. CUDA Graph Capture Helper Logic (Mocked on CPU + Live if CUDA/MPS Present)
# ==============================================================================
class _MockCUDAStream:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    def wait_stream(self, other: "_MockCUDAStream") -> None:
        self.log.append(f"{self.name}.wait_stream({other.name})")


class _MockCUDAGraph:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self._captured_fn: Optional[Callable[[], None]] = None
        self.replay_count: int = 0

    def replay(self) -> None:
        assert self._captured_fn is not None, "replay() called before capture!"
        self.replay_count += 1
        self._captured_fn()


class _MockCUDAApi:
    """Deterministic stand-in for `torch.cuda` verifying exact stream/warmup/capture/replay contract."""

    def __init__(self, *, fail_capture: bool = False) -> None:
        self.log: list[str] = []
        self.fail_capture = fail_capture
        self._cur_stream = _MockCUDAStream("cur", self.log)
        self._pool = ("mock_pool", 1)
        self.graphs: list[_MockCUDAGraph] = []

    def current_stream(self, device: Any) -> _MockCUDAStream:
        self.log.append("current_stream")
        return self._cur_stream

    def Stream(self, device: Any = None) -> _MockCUDAStream:
        self.log.append("new_side_stream")
        return _MockCUDAStream("side", self.log)

    def graph_pool_handle(self) -> tuple[str, int]:
        self.log.append("graph_pool_handle")
        return self._pool

    def CUDAGraph(self) -> _MockCUDAGraph:
        g = _MockCUDAGraph(self.log)
        self.graphs.append(g)
        self.log.append("new_graph")
        return g

    @contextmanager
    def stream(self, s: _MockCUDAStream) -> Iterator[None]:
        self.log.append(f"enter_stream:{s.name}")
        try:
            yield
        finally:
            self.log.append(f"exit_stream:{s.name}")

    @contextmanager
    def graph(self, g: _MockCUDAGraph, pool: Any = None, stream: Any = None) -> Iterator[None]:
        self.log.append(f"enter_graph:pool={pool is not None}:stream={getattr(stream, 'name', None)}")
        if self.fail_capture:
            raise RuntimeError("simulated CUDA graph capture error")
        try:
            yield
        finally:
            self.log.append("exit_graph")


def test_cuda_graph_capture_protocol_and_replay_parity_and_fallback() -> None:
    """Verify exact 3-warmup side-stream CUDA-Graph capture, state reset, replay parity, and graceful fallback."""
    torch.manual_seed(6215)
    cfg = _make_cfg(temp_window=128, max_lag=128, use_temporal=True, use_latent_coord_v2=True)
    pol = M6Policy(cfg).eval()
    B, C, M, T = 2, 4, 3, 140
    ticks = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=1515, compact_ms=True)

    # 6a. Direct capture_cuda_graph_step unit verification
    bridge = TensorCursorRingBridge(pol, B, C, M, compact_ms=True, device=torch.device("cpu"), kv_dtype=torch.float32)
    call_steps: list[int] = []

    def _dummy_step() -> None:
        call_steps.append(int(bridge.step_meta[3].item()))
        bridge.step_meta[3] += 1

    mock_api = _MockCUDAApi()
    g_obj = capture_cuda_graph_step(_dummy_step, bridge, torch.device("cpu"), warmup_steps=3, pool=("p", 0), cuda_api=mock_api)
    assert isinstance(g_obj, _MockCUDAGraph)
    # 3 warmup ticks starting from 0 -> [0, 1, 2], then bridge.reset() -> capture tick sees [0], then reset -> 0!
    assert call_steps == [0, 1, 2, 0]
    assert int(bridge.step_meta[3].item()) == 0
    assert "side.wait_stream(cur)" in mock_api.log
    assert "cur.wait_stream(side)" in mock_api.log
    assert "enter_graph:pool=True:stream=side" in mock_api.log

    # 6b. End-to-end CUDAGraphM6Stepper with mocked CUDA Graph capture + replay across W=128 wraparound!
    mock_api2 = _MockCUDAApi()

    class _ReplayCapturingApi(_MockCUDAApi):
        def __init__(self) -> None:
            super().__init__()
            self._recording = False
            self._cur_graph: Optional[_MockCUDAGraph] = None

        @contextmanager
        def graph(self, g: _MockCUDAGraph, pool: Any = None, stream: Any = None) -> Iterator[None]:
            self._cur_graph = g
            with super().graph(g, pool=pool, stream=stream):
                yield
            self._cur_graph = None

    rec_api = _ReplayCapturingApi()
    stepper = CUDAGraphM6Stepper(pol, backend="cudagraph", warmup_steps=3, cuda_api=rec_api)
    # Trigger capture on tick 0, then bind captured raw step fn to mock graph for replay simulation
    key0 = stepper.make_key(B, C, M, compact_ms=True, dtype=torch.float32, device=torch.device("cpu"))
    entry = stepper.cache.get_or_create(key0, torch.device("cpu"))
    assert entry.effective_backend == "cudagraph"
    assert stepper.cache_info().captures == 1
    assert entry.cuda_graph is not None
    w_ih, w_hh, b_ih, b_hh = entry._gru_weights()
    entry.cuda_graph._captured_fn = lambda: entry._raw_step_fn(w_ih, w_hh, b_ih, b_hh)

    se = None
    max_err = 0.0
    with torch.no_grad():
        for t_i in range(T):
            re = pol.step(*ticks[t_i], se, inplace_state=False, compact_ms=True)
            se = re["state"]
            rf = stepper.step(*ticks[t_i], compact_ms=True)
            max_err = max(max_err, float((re["a_can"] - rf["a_can"]).abs().max().item()))
    assert entry.cuda_graph.replay_count == T
    assert max_err < 1e-5, f"Mocked CUDA Graph replay max err {max_err:.3e} >= 1e-5"

    # 6c. Graceful fallback when CUDA Graph capture raises an exception
    fail_api = _MockCUDAApi(fail_capture=True)
    stepper_fb = CUDAGraphM6Stepper(pol, backend="cudagraph", cuda_api=fail_api)
    with torch.no_grad():
        re0 = pol.step(*ticks[0], None, inplace_state=False, compact_ms=True)
        rf0 = stepper_fb.step(*ticks[0], compact_ms=True)
    assert stepper_fb.cache_info().fallbacks == 1
    assert stepper_fb.cache_info().captures == 0
    assert stepper_fb.cache_info().backends[stepper_fb.active_bucket_key] in ("aot_eager", "reduce-overhead", "eager")
    assert float((re0["a_can"] - rf0["a_can"]).abs().max().item()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Live CUDA GPU not available")
def test_live_cuda_graph_stepper_160_ticks_parity_and_bf16() -> None:
    """Live CUDA Graph capture & replay on GPU across T = 160 ticks (crossing W = 128) in FP32 & BF16."""
    dev = torch.device("cuda")
    torch.manual_seed(6216)
    cfg = _make_cfg(temp_window=128, max_lag=128, use_temporal=True, use_latent_coord_v2=True)
    pol = M6Policy(cfg).to(dev).eval()
    B, C, M, T = 2, 4, 3, 160
    ticks = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=1616, compact_ms=True, device="cuda")

    stepper = CUDAGraphM6Stepper(pol, backend="cudagraph", warmup_steps=3)
    se = None
    max_err = 0.0
    with torch.no_grad():
        for t_i in range(T):
            re = pol.step(*ticks[t_i], se, inplace_state=False, compact_ms=True)
            se = re["state"]
            rf = stepper.step(*ticks[t_i], compact_ms=True)
            max_err = max(max_err, float((re["a_can"] - rf["a_can"]).abs().max().item()))
    assert stepper.cache_info().captures == 1
    assert stepper.cache_info().backends[stepper.active_bucket_key] == "cudagraph"
    assert max_err < 1e-5


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS not available")
def test_live_mps_graceful_eager_fallback_parity() -> None:
    """Verify automatic graceful fallback to static-buffer eager on MPS with < 1e-5 parity."""
    dev = torch.device("mps")
    torch.manual_seed(6217)
    cfg = _make_cfg(temp_window=16, max_lag=16, use_temporal=True, use_latent_coord_v2=False)
    pol = M6Policy(cfg).to(dev).eval()
    B, C, M, T = 2, 4, 3, 24
    ticks = _make_step_stream(B, T, C, M, cfg.mf_dim, seed=1617, compact_ms=True, device="mps")

    stepper = CUDAGraphM6Stepper(pol, backend="auto")
    se = None
    max_err = 0.0
    with torch.no_grad():
        for t_i in range(T):
            re = pol.step(*ticks[t_i], se, inplace_state=False, compact_ms=True)
            se = re["state"]
            rf = stepper.step(*ticks[t_i], compact_ms=True)
            max_err = max(max_err, float((re["a_can"] - rf["a_can"]).abs().max().item()))
    assert stepper.cache_info().backends[stepper.active_bucket_key] == "eager"
    assert max_err < 1e-5


def test_real_hflash_rollout_end_to_end_fastpath_parity_and_compiled_policy_coexistence() -> None:
    """End-to-end test on live `hflash` simulator obs: Packer + CUDAGraphM6Stepper + FrameBuffer + AIOM2Stepper."""
    from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
    from hflash.plants import prior as PR

    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(6218)

    batch = PR.build(n=2, seed=6218, dims="12x5", device="cpu", dtype=torch.float32)
    st_sim = hflash_reset(batch)
    B, C, M, T = int(batch.n), int(batch.ncv), int(batch.nmv), 24

    cfg = _make_cfg(temp_window=12, max_lag=12, use_temporal=True, use_latent_coord_v2=True)
    pol_eager = _activate_zero_init_layers(M6Policy(cfg), seed=6218).eval()
    # Verify CUDAGraphM6Stepper coexists cleanly with a policy whose compile_modules() was already called!
    pol_comp = copy.deepcopy(pol_eager).compile_modules(seq=True, step=True, backend="aot_eager").eval()
    stepper = CUDAGraphM6Stepper(pol_comp, backend="eager")

    packer = FusedObsFeaturePacker(B, C, M, obs_version="clean_v2", action_space="box_v2", units="normalized")
    packer_m2 = FusedObsFeaturePacker(B, C, M, obs_version="m2_teacher", units="normalized")
    fbuf = PreallocatedRolloutFrameBuffer.for_m6_rollout(
        T, B, C, M, mf_dim=cfg.mf_dim, include_outputs=True, include_training_masks=False
    )

    net_m2 = AIOM2Net(d=64, n_layers=2, n_heads=2, d_pair=16, n_plan_iters=1, window=12).eval()
    m2_stepper = ZeroSyncAIOM2Stepper(net_m2, amp=False)
    m2_stepper.reset(use_dual=False)

    st_m6_e = None
    st_m2_e = None
    obs_tr_e: Optional[M6ObsTracker] = None
    prev_act_m2: Optional[torch.Tensor] = None
    ref_cv_list: list[torch.Tensor] = []
    ref_a_can_list: list[torch.Tensor] = []

    max_m6_err = 0.0
    max_m2_err = 0.0
    with torch.no_grad():
        for k in range(T):
            obs = hflash_observe(batch, st_sim, k, units="normalized", unpaired=False)
            # Eager reference M6 feature extraction + step
            ef = extract_m6_step_features(
                obs, obs_tr_e, units="normalized", obs_version="clean_v2", action_space="box_v2"
            )
            obs_tr_e = ef[7]
            re_m6 = pol_eager.step(*ef[:7], st_m6_e, inplace_state=False, compact_ms=True)
            st_m6_e = re_m6["state"]
            ref_cv_list.append(ef[0])
            ref_a_can_list.append(re_m6["a_can"])

            # Fastpath: Packer -> CUDAGraphM6Stepper.step_into -> PreallocatedRolloutFrameBuffer (0 syncs!)
            with _SyncCounter() as sc:
                pf = packer.pack(obs, clone_outputs=False)
                rf_m6 = stepper.step_into(fbuf, k, *pf, compact_ms=True, record_inputs=True)
            if k > 0:
                assert sc.count == 0, f"Unexpected syncs={sc.count} on live hflash tick {k}"
            max_m6_err = max(max_m6_err, float((re_m6["a_can"] - rf_m6["a_can"]).abs().max().item()))

            # Eager vs Fastpath AIOM2Net teacher step on live hflash obs
            enc_e = encode_public_obs_m2_dual(obs, prev_act_m2, dtype=torch.float32, units="normalized")
            mu_e, _, _, _, _, st_m2_e = net_m2.forward_step(
                enc_e[0], enc_e[1], enc_e[2], enc_e[3], enc_e[4], st_m2_e,
                dual_mv=enc_e[6], pair_is_signed=enc_e[7], canonical_sign=enc_e[5],
                force_dual=False, known_no_dual=True,
            )
            a_pub_m2_e = (torch.tanh(mu_e.float()) * enc_e[4]) * enc_e[5]

            with _SyncCounter() as sc_t:
                enc_f = packer_m2.pack(obs, prev_act=prev_act_m2, clone_outputs=False)
                rf_m2 = m2_stepper.step(
                    enc_f[0], enc_f[1], enc_f[2], enc_f[3], enc_f[4],
                    dual_mv=enc_f[6], canonical_sign=enc_f[5], pair_is_signed=enc_f[7], use_dual=False,
                )
            if k > 0:
                assert sc_t.count == 0, f"Unexpected syncs={sc_t.count} in AIOM2 teacher fastpath on tick {k}"
            max_m2_err = max(max_m2_err, float((a_pub_m2_e - rf_m2["a_pub"]).abs().max().item()))

            # Advance simulator & update trackers identically
            a_exec = re_m6["a_pub"].clamp(-1.0, 1.0)
            du_req = re_m6["delta_box_pub"]
            obs_tr_e = obs_tr_e.with_prev_act(a_exec, prev_du_req_box=du_req)
            packer.update_prev_action(a_exec, prev_du_req_box=du_req)
            prev_act_m2 = a_exec.detach().clone()
            st_sim, _ = hflash_step(batch, st_sim, a_exec.to(batch.dtype), k, guard_mode="adaptive_fast", unpermute=True)

    assert max_m6_err < 1e-5, f"Live hflash M6 parity err {max_m6_err:.3e} >= 1e-5"
    assert max_m2_err < 1e-5, f"Live hflash AIOM2 teacher parity err {max_m2_err:.3e} >= 1e-5"
    assert float((fbuf.get("cv_feat", time_dim=1) - torch.stack(ref_cv_list, dim=1)).abs().max().item()) < 1e-5
    assert float((fbuf.get("a_can", time_dim=1) - torch.stack(ref_a_can_list, dim=1)).abs().max().item()) < 1e-5


def test_fused_obs_feature_packer_unbatched_slew_v1_and_stride0_compiled() -> None:
    """Verify unbatched (B=1) obs, clean_v2+slew_v1 action space, and stride-0 obs under compiled pack."""
    # 1. Unbatched B=1 + clean_v2 + slew_v1
    B, C, M = 1, 4, 3
    ob_b = _make_synthetic_obs(B, C, M, seed=910, with_write_point=False, with_pair_sign=True)
    ob_1d = {k: (v[0] if (isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == 1) else v) for k, v in ob_b.items()}
    pk = FusedObsFeaturePacker(1, C, M, obs_version="clean_v2", action_space="slew_v1", units="normalized")
    tr: Optional[M6ObsTracker] = None
    for step_i in range(4):
        ref = extract_m6_clean_v2_step_features(ob_1d, tr, units="normalized", action_space="slew_v1")
        tr = ref[7]
        got = pk.pack(ob_1d, clone_outputs=False)
        assert float((ref[0] - got[0]).abs().max().item()) < 1e-5
        assert float((ref[1] - got[1]).abs().max().item()) < 1e-5
        act = torch.full((1, M), 0.1 * (step_i + 1))
        tr = tr.with_prev_act(act)
        pk.update_prev_action(act)

    # 2. Stride-0 expanded obs fields under compiled pack -> ZERO recompiles!
    torch._dynamo.reset()
    counters.clear()
    pk_c = FusedObsFeaturePacker(
        2, C, M, obs_version="clean_v2", action_space="box_v2", units="normalized",
        compile_pack=True, compile_backend="aot_eager",
    )
    ob2 = _make_synthetic_obs(2, C, M, seed=911)
    pk_c.pack(ob2)
    frames_w = int(counters["frames"].get("total", 0))
    ob2_strided = dict(ob2)
    ob2_strided["cv_mask"] = torch.ones(1, C).expand(2, C)
    ob2_strided["mv_mask"] = torch.ones(1, M).expand(2, M)
    pk_c.pack(ob2_strided)
    assert int(counters["frames"].get("total", 0)) == frames_w
    assert sum(counters["graph_break"].values()) == 0

