"""Regression & CUDA stress tests for Swarm W37: CUDA-Graph Multi-Stepper Pool & Capture Safety.

Covers both verified root causes of the `gcp-g4` (`s7601`, Step 13) `CUDA_ERROR_ILLEGAL_ADDRESS` crash
plus cache-eviction synchronization and exception-preservation safeguards:

  1. Autocast weight-cache UAF (`cache_enabled=False` inside `_step_core` & `capture_cuda_graph_step`):
     When `CUDAGraphM6Stepper` / `CUDAGraphM7DeepStepper` captures inside an active outer
     `torch.amp.autocast("cuda", dtype=torch.bfloat16)` block, default `cache_enabled=True` caused
     warmup ticks to populate PyTorch's global `at::autocast::cached_casts` in the default allocator
     and graph capture to bake raw pointers to those cached BF16 weight copies. Exiting the outer
     `autocast` called `torch.clear_autocast_cache()`, freeing all 26/52 cached weight tensors ->
     silent weight corruption & stale weights across `optimizer.step()`, followed by
     `CUDA_ERROR_ILLEGAL_ADDRESS` on the next `torch.cuda.empty_cache()` (including inside the next
     `torch.cuda.graph.__enter__()`).
  2. Per-live-graph CUDA capture stream isolation (`_ACTIVE_CAPTURE_STREAMS` + `weakref.finalize` +
     deterministic `graph.reset()` on eviction/invalidation):
     PyTorch's `CUDAGraph::~CUDAGraph()` (`reset()`) unconditionally releases the per-stream 32 MiB
     cuBLAS workspace of its capture stream without refcounting sibling live graphs captured on the
     same `cudaStream_t`. Because `torch.cuda.Stream()` cycles through a 32-stream ring, wraparound
     after 32 captures (or reusing a shared capture stream) caused evicting an older graph to free
     another live graph's cuBLAS workspace (`CUDA_ERROR_ILLEGAL_ADDRESS` after `empty_cache()`).
  3. GPU synchronization before releasing evicted/invalidated `CUDAGraph`s (`_release_bucket_graphs`):
     Ensures async replays on the default stream complete before `graph.reset()` releases pool memory,
     with zero overhead on cache hits.
  4. Fatal capture error preservation in `_initialize_backend`:
     If `bridge.reset()` fails while handling a capture error (e.g. sticky CUDA fault), re-raise
     the original capture exception rather than masking it with `self.gru_h.zero_()`.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
from typing import Any, Iterator
from unittest import mock

import pytest
import torch

import aio.m6.step_fastpath as sf_mod
from aio.m6.model import M6Config, M6Policy
from aio.m6.step_fastpath import (
    CUDAGraphM6Stepper,
    CUDAGraphM7DeepStepper,
    TensorCursorRingBridge,
    capture_cuda_graph_step,
)
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy


def _make_tiny_m7(*, seed: int = 3701) -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        k_per_bin=2,
        k_rev=2,
        k_pipe=4,
        max_lag=12,
        temp_window=12,
        obs_version="clean_v3",
        action_space="box_v2",
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        edge_prior_mode="soft_or",
        use_cascaded_ms=True,
        use_two_hop=True,
        use_mid_refiner=True,
        use_latent_readout=True,
        n_readout_iters=1,
    )
    return M7DeepPolicy(cfg).eval()


def _make_tiny_m6(*, seed: int = 3702) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=12,
        temp_window=12,
        use_temporal=True,
        use_latent_coord_v2=True,
    )
    return M6Policy(cfg).eval()


def _make_step_inputs(
    B: int,
    C: int,
    M: int,
    cf_dim: int,
    mf_dim: int,
    device: torch.device,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(B, C, cf_dim, generator=g).to(device=device, dtype=torch.float32),
        torch.randn(B, M, mf_dim, generator=g).to(device=device, dtype=torch.float32),
        torch.randn(B, C, M, 3, generator=g).to(device=device, dtype=torch.float32),
        torch.ones(B, C, device=device, dtype=torch.float32),
        torch.ones(B, M, device=device, dtype=torch.float32),
        torch.ones(B, M, device=device, dtype=torch.float32),
        torch.zeros(B, M, device=device, dtype=torch.bool),
    )


class _SyncTrackedGraph:
    def __init__(self, log: list[str], gid: int) -> None:
        self.log = log
        self.gid = gid
        self.captured_fn: Any = None
        self.replays: int = 0
        self.reset_calls: int = 0

    def replay(self) -> None:
        self.replays += 1
        self.log.append(f"replay:{self.gid}")
        if self.captured_fn is not None:
            self.captured_fn()

    def reset(self) -> None:
        self.reset_calls += 1
        self.log.append(f"reset:{self.gid}")


class _SyncTrackedStream:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    def wait_stream(self, other: "_SyncTrackedStream") -> None:
        self.log.append(f"{self.name}.wait({other.name})")


class _SyncTrackedCudaAPI:
    """Mock CUDA API recording exact ordering of synchronize(), graph.reset(), captures, and replays."""

    def __init__(self, *, fail_capture_exc: Exception | None = None) -> None:
        self.log: list[str] = []
        self.fail_capture_exc = fail_capture_exc
        self._cur = _SyncTrackedStream("cur", self.log)
        self._pool = ("tracked_pool", 1)
        self.graphs: list[_SyncTrackedGraph] = []
        self.sync_calls: int = 0

    def current_stream(self, device: Any = None) -> _SyncTrackedStream:
        return self._cur

    def Stream(self, device: Any = None) -> _SyncTrackedStream:  # noqa: N802
        return _SyncTrackedStream("side", self.log)

    def graph_pool_handle(self) -> tuple[str, int]:
        return self._pool

    def synchronize(self, device: Any = None) -> None:
        self.sync_calls += 1
        self.log.append("synchronize")

    def CUDAGraph(self) -> _SyncTrackedGraph:  # noqa: N802
        g = _SyncTrackedGraph(self.log, len(self.graphs))
        self.graphs.append(g)
        return g

    @contextmanager
    def stream(self, _s: _SyncTrackedStream) -> Iterator[None]:
        yield

    @contextmanager
    def graph(self, g: _SyncTrackedGraph, pool: Any = None, stream: Any = None) -> Iterator[None]:
        self.log.append(f"capture:{g.gid}:pool={pool is not None}")
        if self.fail_capture_exc is not None:
            raise self.fail_capture_exc
        yield


# ==============================================================================
# 1. CPU Deterministic Mock Unit Tests (always run in CPU CI)
# ==============================================================================
def test_capture_cuda_graph_step_disables_and_restores_autocast_cache() -> None:
    """`capture_cuda_graph_step` must disable global autocast weight caching during warmup & capture
    and restore the exact prior setting on both normal return and exception."""
    pol = _make_tiny_m6(seed=3710)
    bridge = TensorCursorRingBridge(
        pol, 2, 4, 3, compact_ms=True, device=torch.device("cpu"), kv_dtype=torch.float32
    )
    seen_cache_flags: list[bool] = []

    def _step() -> None:
        seen_cache_flags.append(bool(torch.is_autocast_cache_enabled()))

    api = _SyncTrackedCudaAPI()
    prev = torch.is_autocast_cache_enabled()
    try:
        torch.set_autocast_cache_enabled(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True, cache_enabled=True):
            assert torch.is_autocast_cache_enabled() is True
            capture_cuda_graph_step(_step, bridge, torch.device("cpu"), warmup_steps=3, pool=("p", 0), cuda_api=api)
            assert torch.is_autocast_cache_enabled() is True
        assert seen_cache_flags == [False, False, False, False]

        # Must also restore cache_enabled=True when capture raises an exception
        fail_api = _SyncTrackedCudaAPI(fail_capture_exc=RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="boom"):
            capture_cuda_graph_step(_step, bridge, torch.device("cpu"), warmup_steps=2, pool=("p", 0), cuda_api=fail_api)
        assert torch.is_autocast_cache_enabled() is True
    finally:
        torch.set_autocast_cache_enabled(prev)


@pytest.mark.parametrize("arch", ["m6", "m7"])
def test_step_core_runs_with_autocast_cache_disabled_m6_and_m7(arch: str) -> None:
    """Both `_M6StepBucket` and `_M7DeepStepBucket` `_step_core` must run with `cache_enabled=False`
    even when invoked from inside an outer `torch.amp.autocast(..., cache_enabled=True)` block."""
    pol: Any = _make_tiny_m7(seed=3711) if arch == "m7" else _make_tiny_m6(seed=3712)
    stepper: Any = (
        CUDAGraphM7DeepStepper(pol, backend="eager", autocast_dtype=torch.bfloat16)
        if arch == "m7"
        else CUDAGraphM6Stepper(pol, backend="eager", autocast_dtype=torch.bfloat16)
    )
    inp = _make_step_inputs(2, 4, 3, pol.cfg.cf_dim, pol.cfg.mf_dim, torch.device("cpu"), seed=37)

    observed: list[bool] = []
    orig_pre = pol._step_pre_gru_compact_core

    def _spy_pre(*args: Any, **kwargs: Any) -> Any:
        observed.append(bool(torch.is_autocast_cache_enabled()))
        return orig_pre(*args, **kwargs)

    with mock.patch.object(pol, "_step_pre_gru_compact_core", side_effect=_spy_pre):
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True, cache_enabled=True):
            assert torch.is_autocast_cache_enabled() is True
            stepper.step(*inp, state=None, compact_ms=True)
            assert torch.is_autocast_cache_enabled() is True
    assert observed == [False]


@pytest.mark.parametrize("arch", ["m6", "m7"])
def test_lru_eviction_and_invalidation_sync_and_reset_before_releasing_graphs(arch: str) -> None:
    """Eviction, `invalidate_cache`, and stale-param invalidation must synchronize BEFORE calling
    `graph.reset()` and dropping references, while cache HITS perform ZERO synchronizations."""
    pol: Any = _make_tiny_m7(seed=3720) if arch == "m7" else _make_tiny_m6(seed=3721)
    api = _SyncTrackedCudaAPI()
    stepper: Any = (
        CUDAGraphM7DeepStepper(pol, max_cache_size=2, backend="cudagraph", cuda_api=api)
        if arch == "m7"
        else CUDAGraphM6Stepper(pol, max_cache_size=2, backend="cudagraph", cuda_api=api)
    )
    orig_capture = sf_mod.capture_cuda_graph_step

    def _bind_capture(step_fn: Any, bridge: Any, device: Any, **kw: Any) -> Any:
        g = orig_capture(step_fn, bridge, device, **kw)
        g.captured_fn = step_fn
        return g

    in1 = _make_step_inputs(2, 4, 3, pol.cfg.cf_dim, pol.cfg.mf_dim, torch.device("cpu"), seed=1)
    in2 = _make_step_inputs(2, 6, 4, pol.cfg.cf_dim, pol.cfg.mf_dim, torch.device("cpu"), seed=2)
    in3 = _make_step_inputs(2, 5, 3, pol.cfg.cf_dim, pol.cfg.mf_dim, torch.device("cpu"), seed=3)

    with mock.patch.object(sf_mod, "capture_cuda_graph_step", _bind_capture):
        # Populate 2 buckets + hit both repeatedly -> ZERO synchronize() calls!
        stepper.step(*in1, state=None, compact_ms=True)
        stepper.step(*in2, state=None, compact_ms=True)
        for _ in range(5):
            stepper.step(*in1, compact_ms=True)
            stepper.step(*in2, compact_ms=True)
        assert api.sync_calls == 0, f"Cache hits must never synchronize, got {api.sync_calls}"

        # 3rd shape evicts LRU bucket 0 -> must synchronize BEFORE reset:0 and BEFORE capture:2!
        stepper.step(*in3, state=None, compact_ms=True)
        assert api.sync_calls == 1
        assert api.graphs[0].reset_calls == 1
        sync_i = api.log.index("synchronize")
        reset_i = api.log.index("reset:0")
        cap2_i = api.log.index("capture:2:pool=True")
        assert sync_i < reset_i < cap2_i, f"Wrong eviction order: {api.log}"

        # Explicit invalidate_cache() must synchronize and reset remaining 2 live graphs!
        stepper.invalidate_cache()
        assert api.sync_calls == 2
        assert api.graphs[1].reset_calls == 1
        assert api.graphs[2].reset_calls == 1

        # Re-capture, swap parameter storage pointer, and verify validate_params_or_invalidate syncs + resets!
        stepper.step(*in1, state=None, compact_ms=True)
        assert api.sync_calls == 2
        pol.cv_proj.weight = torch.nn.Parameter(pol.cv_proj.weight.detach().clone())
        stepper.reset()
        assert api.sync_calls == 3
        assert api.graphs[3].reset_calls == 1


@pytest.mark.parametrize("arch", ["m6", "m7"])
def test_initialize_backend_preserves_original_error_when_reset_fails(arch: str) -> None:
    """When capture fails with a sticky fatal error and `bridge.reset()` also fails, `_initialize_backend`
    must re-raise the ORIGINAL capture exception instead of masking it behind `gru_h.zero_()`."""
    pol: Any = _make_tiny_m7(seed=3730) if arch == "m7" else _make_tiny_m6(seed=3731)
    orig_exc = RuntimeError("ORIGINAL_STICKY_CUDA_ILLEGAL_ACCESS")
    api = _SyncTrackedCudaAPI(fail_capture_exc=orig_exc)
    stepper: Any = (
        CUDAGraphM7DeepStepper(pol, max_cache_size=2, backend="cudagraph", cuda_api=api)
        if arch == "m7"
        else CUDAGraphM6Stepper(pol, max_cache_size=2, backend="cudagraph", cuda_api=api)
    )
    inp = _make_step_inputs(2, 4, 3, pol.cfg.cf_dim, pol.cfg.mf_dim, torch.device("cpu"), seed=33)

    bridge_cls = sf_mod.TensorCursorRingBridgeM7Deep if arch == "m7" else sf_mod.TensorCursorRingBridge
    orig_reset = bridge_cls.reset
    call_n = {"n": 0}

    def _fail_on_recovery_reset(self: Any) -> None:
        call_n["n"] += 1
        # Call #1 is pre-capture reset inside capture_cuda_graph_step; call #2 is recovery reset in except block!
        if call_n["n"] >= 2:
            raise RuntimeError("SECONDARY_GRU_H_ZERO_FAILURE")
        orig_reset(self)

    with mock.patch.object(bridge_cls, "reset", _fail_on_recovery_reset):
        with pytest.raises(RuntimeError, match="ORIGINAL_STICKY_CUDA_ILLEGAL_ACCESS"):
            stepper.step(*inp, state=None, compact_ms=True)


def test_multi_stepper_shared_pool_mock_parity_and_weight_update() -> None:
    """Three steppers (`stu`, `ema`, `fref`) sharing one `graph_pool` across changing shapes, LRU
    evictions, and in-place weight mutations match eager `M7DeepPolicy.step` to `< 1e-5`."""
    pol = _make_tiny_m7(seed=3740)
    ema = copy.deepcopy(pol).eval()
    fref = copy.deepcopy(pol).eval()
    api = _SyncTrackedCudaAPI()
    shared_pool = api.graph_pool_handle()

    stu_s = CUDAGraphM7DeepStepper(pol, max_cache_size=2, backend="cudagraph", graph_pool=shared_pool, cuda_api=api)
    ema_s = CUDAGraphM7DeepStepper(ema, max_cache_size=2, backend="cudagraph", graph_pool=shared_pool, cuda_api=api)
    fref_s = CUDAGraphM7DeepStepper(fref, max_cache_size=2, backend="cudagraph", graph_pool=shared_pool, cuda_api=api)

    orig_capture = sf_mod.capture_cuda_graph_step

    def _bind_capture(step_fn: Any, bridge: Any, device: Any, **kw: Any) -> Any:
        g = orig_capture(step_fn, bridge, device, **kw)
        g.captured_fn = step_fn
        return g

    shapes = [(2, 4, 3), (2, 6, 4), (2, 5, 3), (2, 4, 3), (2, 6, 4)]
    with mock.patch.object(sf_mod, "capture_cuda_graph_step", _bind_capture):
        for it, (B, C, M) in enumerate(shapes):
            cm = (it % 2 == 0)
            sec_s = fref_s if (it % 2 == 0) else ema_s
            sec_p = fref if (it % 2 == 0) else ema
            stu_st = sec_st = eg_stu_st = eg_sec_st = None
            for tick in range(4):
                inp = _make_step_inputs(B, C, M, pol.cfg.cf_dim, pol.cfg.mf_dim, torch.device("cpu"), seed=it * 10 + tick)
                o_stu = stu_s.step(*inp, state=stu_st, compact_ms=cm)
                o_sec = sec_s.step(*inp, state=sec_st, compact_ms=cm)
                e_stu = pol.step(*inp, eg_stu_st, inplace_state=False, compact_ms=cm)
                e_sec = sec_p.step(*inp, eg_sec_st, inplace_state=False, compact_ms=cm)
                stu_st, sec_st = o_stu["state"], o_sec["state"]
                eg_stu_st, eg_sec_st = e_stu["state"], e_sec["state"]
                assert float((o_stu["a_can"] - e_stu["a_can"]).abs().max().item()) < 1e-5
                assert float((o_sec["a_can"] - e_sec["a_can"]).abs().max().item()) < 1e-5
            # In-place weight update on student + EMA without recapture
            with torch.no_grad():
                for ps, pe in zip(pol.parameters(), ema.parameters()):
                    ps.mul_(0.98)
                    pe.mul_(0.99).add_(ps, alpha=0.01)
    assert stu_s.cache_info().evictions >= 1
    assert api.sync_calls >= 1


# ==============================================================================
# 2. Live CUDA Regression & Multi-Stepper Stress Tests
# ==============================================================================
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Live CUDA GPU not available")
@pytest.mark.parametrize("arch", ["m6", "m7"])
def test_cuda_autocast_liveness_weight_update_and_32stream_wrap(arch: str) -> None:
    """Live CUDA proof for BOTH `CUDAGraphM6Stepper` and `CUDAGraphM7DeepStepper`:
      - Pre-populated outer `autocast(bf16, cache_enabled=True)` + `check_input_liveness=True` -> 0 dead tensors!
      - In-place weight mutation + `torch.cuda.empty_cache()` + memory overwrite -> `< 1e-2` parity vs eager!
      - 32-stream ring wraparound + sibling stepper invalidation + `empty_cache()` -> 0 illegal address errors!
      - Zero leaked entries in `_ACTIVE_CAPTURE_STREAMS` after invalidation/GC!
    """
    dev = torch.device("cuda:0")
    polA: Any = M7DeepPolicy(M7DeepConfig.from_preset("small")).to(dev).eval() if arch == "m7" else _make_tiny_m6(seed=3750).to(dev).eval()
    polB: Any = copy.deepcopy(polA).to(dev).eval()
    pool = torch.cuda.graph_pool_handle()
    stepper_cls: Any = CUDAGraphM7DeepStepper if arch == "m7" else CUDAGraphM6Stepper

    # Wrap torch.cuda.graph with check_input_liveness=True if supported by this PyTorch build
    orig_graph = torch.cuda.graph
    supports_liveness = "check_input_liveness" in getattr(orig_graph.__init__, "__code__", object()).co_varnames
    if supports_liveness:
        def _checked_graph(g: Any, pool: Any = None, stream: Any = None, **kw: Any) -> Any:
            return orig_graph(g, pool=pool, stream=stream, check_input_liveness=True, **kw)
        cm_patch: Any = mock.patch.object(torch.cuda, "graph", _checked_graph)
    else:
        cm_patch = contextmanager(lambda: (yield))()

    sA = stepper_cls(polA, max_cache_size=2, autocast_dtype=torch.bfloat16, graph_pool=pool)
    sB = stepper_cls(polB, max_cache_size=2, autocast_dtype=torch.bfloat16, graph_pool=pool)
    inp = _make_step_inputs(2, 8, 4, polA.cfg.cf_dim, polA.cfg.mf_dim, dev, seed=375)

    try:
        with cm_patch:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Pre-populate global autocast cache BEFORE capture!
                _ = polA.step(*inp, None, compact_ms=True)
                _ = polB.step(*inp, None, compact_ms=True)
                sA.step(*inp, state=None, compact_ms=True)
                # Force 32-stream ring wraparound attempt before capturing sB!
                _burn = [torch.cuda.Stream(device=dev) for _ in range(31)]
                sB.step(*inp, state=None, compact_ms=True)
                del _burn

            # Evict/invalidate sA + empty_cache + mutate polB weights + overwrite freed memory!
            sA.invalidate_cache()
            gc.collect()
            torch.cuda.empty_cache()
            with torch.no_grad():
                for p in polB.parameters():
                    p.mul_(1.15)
            junk = [torch.full((512, 512), 77.0, device=dev, dtype=torch.bfloat16) for _ in range(4)]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_cg = sB.step(*inp, state=None, compact_ms=True)["a_can"].clone()
                out_eg = polB.step(*inp, None, compact_ms=True)["a_can"].clone()
            torch.cuda.synchronize(dev)
            del junk
            diff = float((out_cg - out_eg).abs().max().item())
            assert diff < 1e-2, f"{arch} parity diff after autocast exit + weight update + empty_cache: {diff:.3e}"
    finally:
        sA.invalidate_cache()
        sB.invalidate_cache()
        gc.collect()
        torch.cuda.empty_cache()

    assert len(sf_mod._ACTIVE_CAPTURE_STREAMS.get(0, set())) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Live CUDA GPU not available")
def test_cuda_multistepper_b3_compile_eviction_stress_20_iters() -> None:
    """24-iteration live CUDA stress reproducing the full `M6Trainer` B3 multi-stepper loop:
      - `stu_stepper` + `ema_stepper` + `fref_stepper` sharing ONE `graph_pool_handle()`
      - `max_cache_size=2` forcing continuous LRU evictions across changing `(B, C, M)` + SISO `(4, 1, 1)`
        + `compact_ms` toggling (crossing PyTorch's 32-stream ring wraparound!)
      - `torch.compile(seq=True, step=True)` on `stu` with `forward_seq` + `backward` + `optimizer.step()`
        + EMA update + periodic `torch.cuda.empty_cache()`
      - Strict VRAM red-line assertion (`peak_allocated < 10 GiB`) and 0 capture fallbacks!
    """
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(3760)
    cfg = M7DeepConfig.from_preset("small")
    pol = M7DeepPolicy(cfg).to(dev)
    ema = copy.deepcopy(pol).to(dev).eval().requires_grad_(False)
    fref = copy.deepcopy(pol).to(dev).eval().requires_grad_(False)

    use_compile = sf_mod._has_inductor_triton()
    if use_compile:
        pol.compile_modules(seq=True, step=True, mode="default", dynamic=True, backend="inductor", allow_b1=True)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)

    pool = torch.cuda.graph_pool_handle()
    stu_s = CUDAGraphM7DeepStepper(pol, max_cache_size=2, autocast_dtype=torch.bfloat16, graph_pool=pool)
    ema_s = CUDAGraphM7DeepStepper(ema, max_cache_size=2, autocast_dtype=torch.bfloat16, graph_pool=pool)
    fref_s = CUDAGraphM7DeepStepper(fref, max_cache_size=2, autocast_dtype=torch.bfloat16, graph_pool=pool)

    shapes = [
        (4, 12, 6),
        (4, 16, 8),
        (4, 6, 4),
        (2, 20, 10),
        (4, 1, 1),
        (4, 10, 5),
        (2, 24, 12),
        (4, 8, 4),
    ]
    try:
        for it in range(24):
            B, C, M = shapes[it % len(shapes)]
            compact_ms = (it % 3 != 0)
            use_fref = (it % 4 == 0)
            sec_s = fref_s if use_fref else ema_s

            pol.eval()
            stu_s.reset()
            sec_s.reset()
            pol_st = sec_st = None
            for tick in range(6):
                inp = _make_step_inputs(B, C, M, cfg.cf_dim, cfg.mf_dim, dev, seed=it * 100 + tick)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pol_st = stu_s.step(*inp, state=pol_st, compact_ms=compact_ms, clone_outputs=False)["state"]
                    sec_st = sec_s.step(*inp, state=sec_st, compact_ms=compact_ms, clone_outputs=False)["state"]

            # Training step (`forward_seq` compiled + backward + optimizer.step + EMA update)
            if C >= 2 and M >= 2:
                pol.train()
                T = 8
                seq_in = (
                    torch.randn(B, T, C, cfg.cf_dim, device=dev),
                    torch.randn(B, T, M, cfg.mf_dim, device=dev),
                    torch.randn(B, T, C, M, 3, device=dev),
                    torch.ones(B, T, C, device=dev),
                    torch.ones(B, T, M, device=dev),
                    torch.ones(B, T, M, device=dev),
                    torch.zeros(B, T, M, device=dev, dtype=torch.bool),
                )
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = pol.forward_seq(*seq_in, compact_ms=compact_ms)
                    loss = out["a_can"].float().square().mean()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for pe, ps in zip(ema.parameters(), pol.parameters()):
                        pe.mul_(0.99).add_(ps, alpha=0.01)

            if it % 4 == 3:
                torch.cuda.empty_cache()

        # Final parity check on both student (after 20+ optimizer.step updates) and frozen ref!
        pol.eval()
        inp_chk = _make_step_inputs(4, 12, 6, cfg.cf_dim, cfg.mf_dim, dev, seed=9999)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_stu = stu_s.step(*inp_chk, state=None, compact_ms=True)["a_can"].clone()
            e_stu = pol.step(*inp_chk, None, compact_ms=True)["a_can"].clone()
            o_ref = fref_s.step(*inp_chk, state=None, compact_ms=True)["a_can"].clone()
            e_ref = fref.step(*inp_chk, None, compact_ms=True)["a_can"].clone()
        torch.cuda.synchronize(dev)

        assert float((o_stu - e_stu).abs().max().item()) < 1e-2
        assert float((o_ref - e_ref).abs().max().item()) < 1e-2
        assert stu_s.cache_info().fallbacks == 0
        assert ema_s.cache_info().fallbacks == 0
        assert fref_s.cache_info().fallbacks == 0
        assert stu_s.cache_info().evictions >= 15
        peak_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
        assert peak_gib < 10.0, f"Peak VRAM {peak_gib:.2f} GiB exceeded 10 GiB red line"
    finally:
        stu_s.invalidate_cache()
        ema_s.invalidate_cache()
        fref_s.invalidate_cache()
        gc.collect()
        torch.cuda.empty_cache()
