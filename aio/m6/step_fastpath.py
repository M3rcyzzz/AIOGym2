"""Zero-Sync CUDA-Graph / Compiled Rollout Stepper, Frame Buffer & Feature Packer for AIO M.6.

Eliminates per-tick Python launch overhead, dynamic tensor allocations, and host-device
`.item()` synchronizations during long-horizon (e.g. 192-tick) rollouts on static-bucketed
plant shapes while preserving exact Constitution §3.3 parity (`< 1e-5` FP32, `< 1e-2` BF16)
with eager `M6Policy.step`, `extract_m6_step_features`, and `AIOM2Net.forward_step`.

Key Architectural Components
----------------------------
1. `TensorCursorRingBridge`:
   Solves the `M6State` Python-integer cursor constraint for static CUDA Graphs and
   `torch.compile(mode="reduce-overhead", dynamic=False)` CUDA Graph Trees.

   Constraint: `M6State` stores ring-buffer cursors as Python scalars (`ptr: int`,
   `filled: int`, `step_count: int`, `t_ptr: int`, `t_all_full: bool`, `t_min_filled: int`).
   A captured `torch.cuda.CUDAGraph` (or static Inductor CUDA Graph Tree) cannot mutate
   Python integers or re-branch on `t_all_full: False -> True` at `t = W - 1`.

   Solution: `TensorCursorRingBridge` owns fixed-address GPU-resident state buffers plus a
   4-element `int64` GPU cursor tensor `step_meta = [ptr, filled, t_ptr, step_count]` and
   GPU `t_filled: (B,) int64`. Every ring read/write, RoPE position, sliding-window causal
   attention mask, and modulo wraparound (`W_temp = 128`, `max_lag + 1 = 129`) executes
   entirely in-graph on GPU tensors, while O(1) Python shadow integers mirror the exact
   cursors on the host so `export_state()` builds a standard `M6State` with ZERO `.item()`
   synchronizations.

2. `CompiledStepCache` & `CUDAGraphM6Stepper`:
   - LRU cache keyed by `StepBucketKey(B, C, M, compact_ms, dtype, use_temporal,
     use_latent_coord_v2, autocast_dtype)` holding static input/output/state buffers.
   - Replaces `nn.GRU` with single-step `torch._VF.gru_cell` using the policy's live GRU
     parameter tensors (`0.0` FP32 diff vs `nn.GRU`, ZERO Dynamo graph breaks, 100%
     `fullgraph`-capturable into 1 single compiled graph or 1 single `torch.cuda.CUDAGraph`).
   - Automatic backend resolution:
       * CUDA: captures a real `torch.cuda.CUDAGraph` (after 3 warmup ticks on a private
         side stream) with automatic fallback to `torch.compile(mode="reduce-overhead",
         dynamic=False)` and then static-buffer eager mode.
       * CPU / MPS: clean eager fallback by default, or explicit `backend="aot_eager"` /
         `backend="reduce-overhead"` for compiled verification.
   - Supports in-place episode resets (`reset()`), per-row resets (`reset_rows(mask)`),
     external state loading (`load_state(m6_state)`), and in-place parameter updates
     (`optimizer.step()`, EMA, `load_state_dict()`) without recapturing or reallocating.

3. `ZeroSyncAIOM2Stepper`:
   Eliminates the 2 per-tick `.item()` host-device syncs in `AIOM2Net._forward_step_backbone`
   (`dual_mv.any().item()` and canonical sign-flip checks — ~384 syncs per 192-tick rollout!)
   by hoisting dual-slot dispatch once per episode (`force_dual=True` vs `known_no_dual=True`)
   with exact `< 1e-5` FP32 parity against eager `AIOM2Net.forward_step`.

4. `PreallocatedRolloutFrameBuffer`:
   Preallocates contiguous `(T, B, ...)` frame tensors ONCE before the rollout loop and
   writes tick `k` via `buf[k].copy_(x)` instead of building 15+ Python lists of 192 tensors
   and stacking them at the end (eliminates 2,880+ allocations and the `torch.stack` peak
   memory spike while matching `torch.stack` bit-for-bit).

5. `FusedObsFeaturePacker`:
   Zero-sync, zero-extra-allocation vectorized feature packer turning `hflash` `Obs` dicts
   into contiguous `(B, C, F_cv)` / `(B, M, F_mv)` / `(B, C, M, 3)` tensors in preallocated
   scratch buffers with in-place causal tracker updates and optional compiled kernel fusion.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
from typing import Any, Callable, Literal, Mapping, NamedTuple, Optional, Sequence, Union
import weakref

import torch
import torch.nn.functional as F

from aio.dense_apc import symlog
from aio.m2_net import (
    AIOM2Net,
    CF_M2,
    MF_M2,
    MF_M3,
    PolicyStateM2,
    resolve_mv_unit_slew,
)
from aio.m6.edge_pipe_v2 import BiCausalEdgePipeState
from aio.m6.latent_coord_v2 import CascadedMSState
from aio.m6.model import (
    CF_M6,
    MF_M6,
    MF_M6_V2,
    M6ObsTracker,
    M6Policy,
    M6State,
    _configure_m6_dynamo,
    _obs_for_mv_slew,
    slew_action_to_box_v2,
    y_to_box_v2,
)
from aio.m7.deep_policy import M7DeepPolicy, M7DeepState


def _has_inductor_triton() -> bool:
    """Return True iff TorchInductor can use Triton on CUDA (False on Windows / non-Triton builds)."""
    try:
        from torch._inductor.utils import has_triton

        return bool(has_triton())
    except Exception:
        return False

StepperBackend = Literal["auto", "cudagraph", "reduce-overhead", "aot_eager", "inductor", "eager"]
PackerObsVersion = Literal["clean_v2", "clean_v3", "m2_legacy", "m2_teacher"]

_UNSET: Any = object()
_SEQ_BUFFER_KEYS: tuple[str, ...] = (
    "cv_feat",
    "mv_feat",
    "pair_prior",
    "cv_mask",
    "mv_mask",
    "s_sign",
    "dual_mv",
)


class StepBucketKey(NamedTuple):
    """LRU cache key for static-bucketed `M6Policy` rollout execution."""

    batch_size: int
    n_cv: int
    n_mv: int
    compact_ms: bool
    dtype: torch.dtype
    use_temporal: bool
    use_latent_coord_v2: bool
    autocast_dtype: Optional[torch.dtype] = None
    edge_prior_mode: str = "soft_or"


def _current_autocast_state(device: torch.device) -> tuple[bool, Optional[torch.dtype]]:
    """Query active PyTorch autocast state for `device` with zero sync and MPS-safe guard."""
    dev_type = device.type
    if dev_type not in ("cuda", "cpu", "xpu", "hpu", "mps"):
        return False, None
    try:
        enabled = bool(torch.is_autocast_enabled(dev_type))
        if not enabled:
            return False, None
        return True, torch.get_autocast_dtype(dev_type)
    except Exception:
        return False, None


def _gru_step_cell_exact(
    x: torch.Tensor,
    h: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor,
    b_hh: torch.Tensor,
) -> torch.Tensor:
    """Exact single-step FP32 GRU cell matching `nn.GRU(x.unsqueeze(1), h.unsqueeze(0))` bit-for-bit.

    Uses `torch._VF.gru_cell` on the policy's live weight tensors passed as explicit arguments so
    TorchDynamo never touches the `nn.GRU` module wrapper (eliminating the `Attempted to wrap
    RNN, GRU, or LSTM` graph break) and CUDA Graph / Inductor capture the entire `M6Policy.step`
    as a single uninterrupted graph.
    """
    return torch._VF.gru_cell(x, h, w_ih.float(), w_hh.float(), b_ih.float(), b_hh.float())


# ==============================================================================
# 1. Static State & GPU Tensor-Cursor Ring Bridge (`TensorCursorRingBridge`)
# ==============================================================================
class TensorCursorRingBridge:
    """Fixed-address GPU state & ring-cursor bridge for static CUDA-Graph / compiled `M6Policy.step`.

    All recurrent buffers and ring cursors live in preallocated contiguous tensors whose
    `data_ptr()` addresses remain invariant across ticks, episode resets (`reset()`), and
    per-row resets (`reset_rows(mask)`).

    GPU `step_meta` layout (`int64`, shape `(4,)`):
      - `step_meta[0]`: `ptr` in `[0, max_lag]` (edge/pipe ring write cursor)
      - `step_meta[1]`: `filled` in `[0, max_lag]` (edge/pipe valid history count)
      - `step_meta[2]`: `t_ptr` in `[0, temp_window - 1]` (temporal KV ring write cursor; 0 if disabled)
      - `step_meta[3]`: `step_count` in `[0, inf)` (monotone RoPE step position `t0`)
    """

    def __init__(
        self,
        policy: M6Policy,
        batch_size: int,
        n_cv: int,
        n_mv: int,
        *,
        compact_ms: bool,
        device: torch.device,
        kv_dtype: torch.dtype,
    ) -> None:
        cfg = policy.cfg
        self.batch_size: int = int(batch_size)
        self.n_cv: int = int(n_cv)
        self.n_mv: int = int(n_mv)
        self.compact_ms: bool = bool(compact_ms)
        self.m_slots: int = self.n_mv if self.compact_ms else (2 * self.n_mv)
        self.n_nodes: int = self.n_cv + self.m_slots
        self.device: torch.device = torch.device(device)
        self.kv_dtype: torch.dtype = kv_dtype

        self.d_ch: int = int(cfg.d_ch)
        self.max_lag: int = int(policy.edge_pipe.max_lag)
        self.w_pipe: int = self.max_lag + 1
        self.n_temp_layers: int = int(cfg.n_temp_layers)
        self.temp_window: int = int(cfg.temp_window)
        self.use_latent_coord_v2: bool = policy.ms_ema is not None

        dev = self.device
        B, C, Ms, N = self.batch_size, self.n_cv, self.m_slots, self.n_nodes

        # Fixed-address contiguous recurrent state buffers (all FP32 except KV ring & bool mask)
        self.gru_h: torch.Tensor = torch.zeros(B, N, self.d_ch, device=dev, dtype=torch.float32)
        self.prev_h: torch.Tensor = torch.zeros(B, N, self.d_ch, device=dev, dtype=torch.float32)
        self.edge_ema: torch.Tensor = torch.zeros(B, C, Ms, policy.edge_pipe.c_ema, device=dev, dtype=torch.float32)
        self.k_ring: torch.Tensor = torch.zeros(B, Ms, self.w_pipe, policy.edge_pipe.k_p, device=dev, dtype=torch.float32)
        self.pipe_ring: torch.Tensor = torch.zeros(B, Ms, self.w_pipe, policy.edge_pipe.k_pipe, device=dev, dtype=torch.float32)
        self.has_prev: torch.Tensor = torch.zeros(B, device=dev, dtype=torch.bool)
        # GPU-resident ring cursor vector `[ptr, filled, t_ptr, step_count]`
        self.step_meta: torch.Tensor = torch.zeros(4, device=dev, dtype=torch.long)

        # Layer-major contiguous temporal KV cache `(n_temp, B, N, H_kv, W, dh)`
        if self.n_temp_layers > 0:
            self.t_k_lm: Optional[torch.Tensor] = torch.zeros(
                self.n_temp_layers, B, N, cfg.n_kv_heads, self.temp_window, cfg.head_dim,
                device=dev, dtype=self.kv_dtype,
            )
            self.t_v_lm: Optional[torch.Tensor] = torch.zeros(
                self.n_temp_layers, B, N, cfg.n_kv_heads, self.temp_window, cfg.head_dim,
                device=dev, dtype=self.kv_dtype,
            )
            self.t_filled: Optional[torch.Tensor] = torch.zeros(B, device=dev, dtype=torch.long)
        else:
            self.t_k_lm = None
            self.t_v_lm = None
            self.t_filled = None

        # Optional M.6.4 cascaded multi-scale EMA states
        if self.use_latent_coord_v2:
            assert policy.ms_ema is not None
            d_ms = int(policy.ms_ema.d_ms)
            self.ms_cv_e1: Optional[torch.Tensor] = torch.zeros(B, C, d_ms, device=dev, dtype=torch.float32)
            self.ms_cv_e2: Optional[torch.Tensor] = torch.zeros(B, C, d_ms, device=dev, dtype=torch.float32)
            self.ms_mv_e1: Optional[torch.Tensor] = torch.zeros(B, Ms, d_ms, device=dev, dtype=torch.float32)
            self.ms_mv_e2: Optional[torch.Tensor] = torch.zeros(B, Ms, d_ms, device=dev, dtype=torch.float32)
        else:
            self.ms_cv_e1 = None
            self.ms_cv_e2 = None
            self.ms_mv_e1 = None
            self.ms_mv_e2 = None

        # Host shadow counters kept in exact O(1) lockstep with GPU `step_meta` (zero `.item()` syncs!)
        self._ptr: int = 0
        self._filled: int = 0
        self._t_ptr: int = 0
        self._step_count: int = 0
        self._t_min_filled: int = 0
        self._t_all_full: bool = False

    def reset(self) -> None:
        """Zero all static recurrent buffers and cursors in-place (preserves every `data_ptr()`)."""
        self.gru_h.zero_()
        self.prev_h.zero_()
        self.edge_ema.zero_()
        self.k_ring.zero_()
        self.pipe_ring.zero_()
        self.has_prev.zero_()
        self.step_meta.zero_()
        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            self.t_k_lm.zero_()
            self.t_v_lm.zero_()
            self.t_filled.zero_()
        if self.ms_cv_e1 is not None:
            assert self.ms_cv_e2 is not None and self.ms_mv_e1 is not None and self.ms_mv_e2 is not None
            self.ms_cv_e1.zero_()
            self.ms_cv_e2.zero_()
            self.ms_mv_e1.zero_()
            self.ms_mv_e2.zero_()
        self._ptr = 0
        self._filled = 0
        self._t_ptr = 0
        self._step_count = 0
        self._t_min_filled = 0
        self._t_all_full = False

    def reset_rows(self, mask: torch.Tensor) -> None:
        """Zero batch rows where `mask` is True in-place (exact parity with `M6Policy.reset_state_rows`, zero sync)."""
        rm = (mask.to(device=self.device) > 0.5) if mask.dtype != torch.bool else mask.to(device=self.device)
        rm = rm.reshape(self.batch_size)
        self.gru_h.masked_fill_(rm[:, None, None], 0.0)
        self.prev_h.masked_fill_(rm[:, None, None], 0.0)
        self.edge_ema.masked_fill_(rm[:, None, None, None], 0.0)
        self.k_ring.masked_fill_(rm[:, None, None, None], 0.0)
        self.pipe_ring.masked_fill_(rm[:, None, None, None], 0.0)
        self.has_prev.masked_fill_(rm, False)
        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            self.t_k_lm.masked_fill_(rm[None, :, None, None, None, None], 0.0)
            self.t_v_lm.masked_fill_(rm[None, :, None, None, None, None], 0.0)
            self.t_filled.masked_fill_(rm, 0)
        if self.ms_cv_e1 is not None:
            assert self.ms_cv_e2 is not None and self.ms_mv_e1 is not None and self.ms_mv_e2 is not None
            self.ms_cv_e1.masked_fill_(rm[:, None, None], 0.0)
            self.ms_cv_e2.masked_fill_(rm[:, None, None], 0.0)
            self.ms_mv_e1.masked_fill_(rm[:, None, None], 0.0)
            self.ms_mv_e2.masked_fill_(rm[:, None, None], 0.0)
        # Matches M6Policy.reset_state_rows: ptr/filled/step_count/t_ptr unchanged; t_all_full/t_min_filled cleared.
        self._t_all_full = False
        self._t_min_filled = 0

    def advance_shadow_counters(self) -> None:
        """Advance host shadow counters by 1 tick in exact lockstep with the in-graph `step_meta` update."""
        self._ptr = (self._ptr + 1) % self.w_pipe
        self._filled = min(self._filled + 1, self.max_lag)
        self._step_count += 1
        if self.n_temp_layers > 0:
            self._t_ptr = (self._t_ptr + 1) % self.temp_window
            self._t_min_filled = min(
                self.temp_window if self._t_all_full else (self._t_min_filled + 1),
                self.temp_window,
            )
            self._t_all_full = self._t_all_full or (self._t_min_filled >= self.temp_window)

    def load_state(self, state: M6State) -> None:
        """Copy an external `M6State` into fixed-address static buffers (preserves every `data_ptr()`)."""
        if tuple(state.gru_h.shape) != tuple(self.gru_h.shape):
            raise ValueError(
                f"Incompatible M6State gru_h shape {tuple(state.gru_h.shape)}; expected {tuple(self.gru_h.shape)}"
            )
        if tuple(state.edge_ema.shape) != tuple(self.edge_ema.shape):
            raise ValueError(
                f"Incompatible M6State edge_ema shape {tuple(state.edge_ema.shape)}; expected {tuple(self.edge_ema.shape)}"
            )
        self.gru_h.copy_(state.gru_h.to(device=self.device, dtype=torch.float32))
        self.prev_h.copy_(state.prev_h.to(device=self.device, dtype=torch.float32))
        self.edge_ema.copy_(state.edge_ema.to(device=self.device, dtype=torch.float32))
        self.k_ring.copy_(state.k_ring.to(device=self.device, dtype=torch.float32))
        self.pipe_ring.copy_(state.pipe_ring.to(device=self.device, dtype=torch.float32))
        self.has_prev.copy_(state.has_prev.to(device=self.device, dtype=torch.bool))

        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            if state.t_k_ring is None or state.t_v_ring is None or state.t_filled is None:
                self.t_k_lm.zero_()
                self.t_v_lm.zero_()
                self.t_filled.zero_()
            else:
                self.t_k_lm.copy_(state.t_k_ring.transpose(0, 1).to(device=self.device, dtype=self.kv_dtype))
                self.t_v_lm.copy_(state.t_v_ring.transpose(0, 1).to(device=self.device, dtype=self.kv_dtype))
                self.t_filled.copy_(state.t_filled.to(device=self.device, dtype=torch.long))

        if self.ms_cv_e1 is not None:
            assert self.ms_cv_e2 is not None and self.ms_mv_e1 is not None and self.ms_mv_e2 is not None
            if state.ms_cv_state is not None and state.ms_mv_state is not None:
                self.ms_cv_e1.copy_(state.ms_cv_state.e1.to(device=self.device, dtype=torch.float32))
                self.ms_cv_e2.copy_(state.ms_cv_state.e2.to(device=self.device, dtype=torch.float32))
                self.ms_mv_e1.copy_(state.ms_mv_state.e1.to(device=self.device, dtype=torch.float32))
                self.ms_mv_e2.copy_(state.ms_mv_state.e2.to(device=self.device, dtype=torch.float32))
            else:
                self.ms_cv_e1.zero_()
                self.ms_cv_e2.zero_()
                self.ms_mv_e1.zero_()
                self.ms_mv_e2.zero_()

        self._ptr = int(state.ptr)
        self._filled = int(state.filled)
        self._t_ptr = int(state.t_ptr) if self.n_temp_layers > 0 else 0
        self._step_count = int(state.step_count)
        self._t_min_filled = int(state.t_min_filled) if self.n_temp_layers > 0 else 0
        self._t_all_full = bool(state.t_all_full) if self.n_temp_layers > 0 else False

        meta_cpu = torch.tensor(
            [self._ptr, self._filled, self._t_ptr, self._step_count], dtype=torch.long
        )
        self.step_meta.copy_(meta_cpu, non_blocking=(self.device.type == "cuda"))

    def export_state(self, *, clone: bool = True) -> M6State:
        """Build a standard `M6State` from static buffers + host shadow cursors (ZERO `.item()` syncs)."""
        fn = (lambda t: t.detach().clone()) if clone else (lambda t: t.detach())
        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            # Preserve exact M6Policy.init_state layer-major layout: `t_k_ring.transpose(0, 1).is_contiguous()`
            t_k_out: Optional[torch.Tensor] = fn(self.t_k_lm).transpose(0, 1)
            t_v_out: Optional[torch.Tensor] = fn(self.t_v_lm).transpose(0, 1)
            t_f_out: Optional[torch.Tensor] = fn(self.t_filled)
        else:
            t_k_out = t_v_out = t_f_out = None
        if self.ms_cv_e1 is not None:
            assert self.ms_cv_e2 is not None and self.ms_mv_e1 is not None and self.ms_mv_e2 is not None
            ms_cv_out: Optional[CascadedMSState] = CascadedMSState(e1=fn(self.ms_cv_e1), e2=fn(self.ms_cv_e2))
            ms_mv_out: Optional[CascadedMSState] = CascadedMSState(e1=fn(self.ms_mv_e1), e2=fn(self.ms_mv_e2))
        else:
            ms_cv_out = ms_mv_out = None
        return M6State(
            gru_h=fn(self.gru_h),
            prev_h=fn(self.prev_h),
            edge_ema=fn(self.edge_ema),
            k_ring=fn(self.k_ring),
            pipe_ring=fn(self.pipe_ring),
            has_prev=fn(self.has_prev),
            ptr=self._ptr,
            filled=self._filled,
            step_count=self._step_count,
            t_k_ring=t_k_out,
            t_v_ring=t_v_out,
            t_filled=t_f_out,
            t_ptr=self._t_ptr,
            t_all_full=self._t_all_full,
            t_min_filled=self._t_min_filled,
            ms_cv_state=ms_cv_out,
            ms_mv_state=ms_mv_out,
        )

    def buffer_ptrs(self) -> dict[str, int]:
        """Return `data_ptr()` for every static recurrent buffer (for static-address invariance checks)."""
        ptrs: dict[str, int] = {
            "gru_h": self.gru_h.data_ptr(),
            "prev_h": self.prev_h.data_ptr(),
            "edge_ema": self.edge_ema.data_ptr(),
            "k_ring": self.k_ring.data_ptr(),
            "pipe_ring": self.pipe_ring.data_ptr(),
            "has_prev": self.has_prev.data_ptr(),
            "step_meta": self.step_meta.data_ptr(),
        }
        if self.t_k_lm is not None and self.t_v_lm is not None and self.t_filled is not None:
            ptrs["t_k_lm"] = self.t_k_lm.data_ptr()
            ptrs["t_v_lm"] = self.t_v_lm.data_ptr()
            ptrs["t_filled"] = self.t_filled.data_ptr()
        if (
            self.ms_cv_e1 is not None
            and self.ms_cv_e2 is not None
            and self.ms_mv_e1 is not None
            and self.ms_mv_e2 is not None
        ):
            ptrs["ms_cv_e1"] = self.ms_cv_e1.data_ptr()
            ptrs["ms_cv_e2"] = self.ms_cv_e2.data_ptr()
            ptrs["ms_mv_e1"] = self.ms_mv_e1.data_ptr()
            ptrs["ms_mv_e2"] = self.ms_mv_e2.data_ptr()
        return ptrs


# ==============================================================================
# 2. CUDA Graph Capture Helper & Static Bucket Entry (`CompiledStepCache`)
# ==============================================================================
_ACTIVE_CAPTURE_STREAMS: dict[int, set[int]] = {}
_CAPTURE_STREAM_PROBE_LIMIT: int = 64


def _release_capture_stream_id(dev_idx: int, stream_id: int) -> None:
    active = _ACTIVE_CAPTURE_STREAMS.get(dev_idx)
    if active is not None:
        active.discard(stream_id)


def _acquire_capture_stream(
    device: torch.device,
    cuda_api: Optional[Any],
) -> tuple[Any, Optional[int], Optional[int]]:
    """Acquire a private CUDA capture stream not currently pinned by any other live `CUDAGraph`.

    PyTorch's `CUDAGraph::~CUDAGraph()` (`reset()`) unconditionally frees the per-stream 32 MiB
    cuBLAS workspace of its capture stream without refcounting sibling live graphs captured on
    the same `cudaStream_t`. Because `torch.cuda.Stream()` cycles through a fixed 32-stream ring,
    naive allocation wraps around after 32 captures and causes evicting an older graph to free
    another live graph's cuBLAS workspace (`CUDA_ERROR_ILLEGAL_ADDRESS` after the next
    `torch.cuda.empty_cache()`, including inside `torch.cuda.graph.__enter__`).
    """
    if cuda_api is not None:
        return cuda_api.Stream(device=device), None, None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    active = _ACTIVE_CAPTURE_STREAMS.setdefault(dev_idx, set())
    for attempt in range(2):
        for _ in range(_CAPTURE_STREAM_PROBE_LIMIT):
            stream = torch.cuda.Stream(device=device)
            sid = int(stream.cuda_stream)
            if sid not in active:
                return stream, dev_idx, sid
        if attempt == 0:
            gc.collect()
    raise RuntimeError(
        f"All CUDA capture streams on cuda:{dev_idx} are currently pinned by live CUDA graphs "
        f"({len(active)} active); refusing to reuse a live capture stream to prevent cuBLAS workspace UAF."
    )


def _sync_before_graph_release(
    entries: Sequence[Any],
    device: Optional[torch.device],
    cuda_api: Optional[Any],
) -> None:
    """Synchronize GPU before destroying cached `CUDAGraph`s so in-flight replays never hit released pool memory."""
    if not any(getattr(e, "cuda_graph", None) is not None for e in entries):
        return
    api = torch.cuda if cuda_api is None else cuda_api
    if not hasattr(api, "synchronize"):
        return
    if cuda_api is None:
        if not torch.cuda.is_available():
            return
        dev = device
        if dev is None:
            for e in entries:
                if getattr(e, "cuda_graph", None) is not None and getattr(e, "device", None) is not None:
                    dev = e.device
                    break
        if dev is not None and dev.type == "cuda":
            api.synchronize(dev)
    else:
        api.synchronize(device)


def _release_bucket_graphs(
    entries: Sequence[Any],
    device: Optional[torch.device],
    cuda_api: Optional[Any],
) -> None:
    """Synchronize GPU and deterministically reset/release cached `CUDAGraph`s before dropping bucket refs."""
    _sync_before_graph_release(entries, device, cuda_api)
    for entry in entries:
        graph = getattr(entry, "cuda_graph", None)
        if graph is None:
            continue
        if hasattr(graph, "reset"):
            graph.reset()
        entry.cuda_graph = None


def capture_cuda_graph_step(
    step_fn: Callable[[], None],
    bridge: TensorCursorRingBridge,
    device: torch.device,
    *,
    warmup_steps: int = 3,
    pool: Optional[Any] = None,
    cuda_api: Optional[Any] = None,
) -> Any:
    """Capture a single-tick static step into a `torch.cuda.CUDAGraph` on a private side stream.

    Protocol (PyTorch CUDA-Graph best practice):
      1. Disable global autocast weight caching (`torch.set_autocast_cache_enabled(False)`) for
         warmup and capture so FP32->BF16 weight casts never bake dangling pointers to default-
         allocator autocast-cache buffers (which `torch.clear_autocast_cache()` frees when an
         outer `torch.amp.autocast` exits, causing `cudaErrorIllegalAddress` and stale weights).
      2. Acquire a private `side_stream` whose underlying `cudaStream_t` is not pinned by any
         other live `CUDAGraph` (preventing PyTorch's `~CUDAGraph()` cuBLAS-workspace UAF on
         32-stream ring wraparound or shared capture streams).
      3. Wait on `current_stream` and run `warmup_steps` (default 3) ticks on `side_stream` so
         cuBLAS/cuDNN workspaces and allocators initialize on the private stream.
      4. Synchronize `current_stream` with `side_stream` and reset `bridge` to clean tick-0 state.
      5. Capture 1 tick inside `cuda_api.graph(graph, pool=pool, stream=side_stream)`.
      6. Synchronize `current_stream` with `side_stream` and reset `bridge` again so the first
         live `graph.replay()` starts from pristine tick-0 state.

    `cuda_api` defaults to `torch.cuda` and may be injected for deterministic mock testing on
    CPU-only environments.
    """
    api = torch.cuda if cuda_api is None else cuda_api
    n_warm = max(1, int(warmup_steps))
    cur_stream = api.current_stream(device)
    side_stream, dev_idx, stream_id = _acquire_capture_stream(device, cuda_api)

    prev_ac_cache = torch.is_autocast_cache_enabled() if hasattr(torch, "is_autocast_cache_enabled") else None
    if prev_ac_cache is not None and hasattr(torch, "set_autocast_cache_enabled"):
        torch.set_autocast_cache_enabled(False)
    try:
        side_stream.wait_stream(cur_stream)
        with api.stream(side_stream):
            for _ in range(n_warm):
                step_fn()
        cur_stream.wait_stream(side_stream)

        bridge.reset()

        graph = api.CUDAGraph()
        side_stream.wait_stream(cur_stream)
        with api.stream(side_stream):
            with api.graph(graph, pool=pool, stream=side_stream):
                step_fn()
        cur_stream.wait_stream(side_stream)

        bridge.reset()
        if dev_idx is not None and stream_id is not None:
            _ACTIVE_CAPTURE_STREAMS.setdefault(dev_idx, set()).add(stream_id)
            weakref.finalize(graph, _release_capture_stream_id, dev_idx, stream_id)
        return graph
    finally:
        if prev_ac_cache is not None and hasattr(torch, "set_autocast_cache_enabled"):
            torch.set_autocast_cache_enabled(prev_ac_cache)


class _M6StepBucket:
    """Static buffers + captured CUDA Graph or compiled step callable for one `StepBucketKey`."""

    def __init__(
        self,
        policy: M6Policy,
        key: StepBucketKey,
        device: torch.device,
        *,
        requested_backend: StepperBackend,
        warmup_steps: int = 3,
        fullgraph: bool = False,
        graph_pool: Optional[Any] = None,
        cuda_api: Optional[Any] = None,
    ) -> None:
        self.policy = policy
        self.key = key
        self.device = torch.device(device)
        self.is_box_v2: bool = policy.cfg.action_space == "box_v2"
        self.ac_enabled: bool = key.autocast_dtype is not None
        self.ac_dtype: torch.dtype = key.autocast_dtype if key.autocast_dtype is not None else key.dtype
        kv_dt = self.ac_dtype if self.ac_enabled else key.dtype

        B, C, M = key.batch_size, key.n_cv, key.n_mv
        in_dt = key.dtype
        dev = self.device

        self.bridge = TensorCursorRingBridge(
            policy, B, C, M, compact_ms=key.compact_ms, device=dev, kv_dtype=kv_dt
        )

        # Static contiguous input buffers
        self.in_cv_feat: torch.Tensor = torch.zeros(B, C, policy.cfg.cf_dim, device=dev, dtype=in_dt)
        self.in_mv_feat: torch.Tensor = torch.zeros(B, M, policy.cfg.mf_dim, device=dev, dtype=in_dt)
        self.in_pair_prior: torch.Tensor = torch.zeros(B, C, M, 3, device=dev, dtype=in_dt)
        self.in_cv_mask: torch.Tensor = torch.ones(B, C, device=dev, dtype=in_dt)
        self.in_mv_mask: torch.Tensor = torch.ones(B, M, device=dev, dtype=in_dt)
        self.in_s_sign: torch.Tensor = torch.ones(B, M, device=dev, dtype=in_dt)
        self.in_dual_mv: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.bool)

        # Static contiguous output buffers (FP32, matching M6Policy.step readout outputs)
        self.out_mu_phys: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_log_std_phys: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_a_can: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_a_pub: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_delta_box_can: Optional[torch.Tensor] = (
            torch.zeros(B, M, device=dev, dtype=torch.float32) if self.is_box_v2 else None
        )
        self.out_delta_box_pub: Optional[torch.Tensor] = (
            torch.zeros(B, M, device=dev, dtype=torch.float32) if self.is_box_v2 else None
        )

        # Parameter storage fingerprint (validated on reset/load_state, NEVER per tick)
        self.param_ptrs: tuple[int, ...] = tuple(p.data_ptr() for p in policy.parameters())
        self.last_state_view: Optional[M6State] = None
        self.last_state_step: int = -1

        self.effective_backend: str = "eager"
        self.cuda_graph: Optional[Any] = None
        self.fallback_reason: Optional[str] = None
        self._mark_cudagraph_step: bool = False
        self._raw_step_fn = self._build_step_fn()
        self._exec_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None] = self._raw_step_fn

        self._initialize_backend(
            requested_backend=requested_backend,
            warmup_steps=warmup_steps,
            fullgraph=fullgraph,
            graph_pool=graph_pool,
            cuda_api=cuda_api,
        )

    def _build_step_fn(self) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]:
        """Build the pure-tensor static-buffer step body (zero Python cursor ops, zero GRU graph breaks)."""
        policy = self.policy
        bridge = self.bridge
        B = bridge.batch_size
        N = bridge.n_nodes
        d_ch = bridge.d_ch
        w_pipe = bridge.w_pipe
        max_lag = bridge.max_lag
        n_temp = bridge.n_temp_layers
        w_temp = bridge.temp_window
        use_compact = self.key.compact_ms
        use_v2 = bridge.use_latent_coord_v2
        is_box_v2 = self.is_box_v2
        dev_type = self.device.type
        ac_enabled = self.ac_enabled
        ac_dtype = self.ac_dtype
        in_dt = self.key.dtype

        cv_feat = self.in_cv_feat
        mv_feat = self.in_mv_feat
        pair_prior = self.in_pair_prior
        cv_mask = self.in_cv_mask
        mv_mask = self.in_mv_mask
        s_sign = self.in_s_sign
        dual_mv = self.in_dual_mv

        gru_h = bridge.gru_h
        prev_h = bridge.prev_h
        edge_ema = bridge.edge_ema
        k_ring = bridge.k_ring
        pipe_ring = bridge.pipe_ring
        has_prev = bridge.has_prev
        step_meta = bridge.step_meta
        t_k_lm = bridge.t_k_lm
        t_v_lm = bridge.t_v_lm
        t_filled = bridge.t_filled
        ms_cv_e1 = bridge.ms_cv_e1
        ms_cv_e2 = bridge.ms_cv_e2
        ms_mv_e1 = bridge.ms_mv_e1
        ms_mv_e2 = bridge.ms_mv_e2

        out_mu = self.out_mu_phys
        out_ls = self.out_log_std_phys
        out_ac = self.out_a_can
        out_ap = self.out_a_pub
        out_dbc = self.out_delta_box_can
        out_dbp = self.out_delta_box_pub

        def _step_core(
            w_ih: torch.Tensor,
            w_hh: torch.Tensor,
            b_ih: torch.Tensor,
            b_hh: torch.Tensor,
        ) -> None:
            with torch.amp.autocast(device_type=dev_type, dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False):
                if use_compact:
                    mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = policy._step_pre_gru_compact_core(
                        cv_feat, mv_feat, pair_prior, cv_mask, mv_mask
                    )
                else:
                    mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = policy._step_pre_gru_core(
                        cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv
                    )

                h0 = gru_h.reshape(B * N, d_ch)
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    h_new = _gru_step_cell_exact(x_gru[:, 0], h0, w_ih, w_hh, b_ih, b_hh)
                g_out = h_new.unsqueeze(1)

                if n_temp > 0:
                    assert t_filled is not None
                    t_filled.add_(1).clamp_max_(w_temp)

                post_fn = (
                    policy._step_post_gru_compact_core_inplace
                    if use_compact
                    else policy._step_post_gru_core_inplace
                )
                post_res = post_fn(
                    g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot,
                    cv_mask, mv_mask, s_sign, dual_mv,
                    prev_h, has_prev, edge_ema, k_ring, pipe_ring, step_meta, in_dt,
                    t_k_lm, t_v_lm, t_filled,
                    ms_cv_e1, ms_cv_e2, ms_mv_e1, ms_mv_e2,
                )
                if use_v2:
                    mu_p, ls_p, a_can, a_pub, h, ema_n, mc1, mc2, mm1, mm2 = post_res
                else:
                    mu_p, ls_p, a_can, a_pub, h, ema_n = post_res

                # Commit recurrent states in-place on fixed GPU addresses
                gru_h.copy_(h_new.reshape(B, N, d_ch))
                prev_h.copy_(h.float())
                edge_ema.copy_(ema_n)
                has_prev.fill_(True)
                if use_v2:
                    assert (
                        ms_cv_e1 is not None
                        and ms_cv_e2 is not None
                        and ms_mv_e1 is not None
                        and ms_mv_e2 is not None
                    )
                    ms_cv_e1.copy_(mc1)
                    ms_cv_e2.copy_(mc2)
                    ms_mv_e1.copy_(mm1)
                    ms_mv_e2.copy_(mm2)

                # Advance GPU ring cursors `[ptr, filled, t_ptr, step_count]` in-place (zero host sync!)
                next_ptr = torch.remainder(step_meta[0] + 1, w_pipe)
                next_filled = (step_meta[1] + 1).clamp_max(max_lag)
                next_t_ptr = torch.remainder(step_meta[2] + 1, w_temp) if n_temp > 0 else step_meta[2]
                next_step_count = step_meta[3] + 1
                step_meta.copy_(torch.stack((next_ptr, next_filled, next_t_ptr, next_step_count)))

                # Commit step outputs in-place
                out_mu.copy_(mu_p)
                out_ls.copy_(ls_p)
                out_ac.copy_(a_can)
                out_ap.copy_(a_pub)
                if is_box_v2:
                    assert out_dbc is not None and out_dbp is not None
                    db_can = y_to_box_v2(a_can)
                    out_dbc.copy_(db_can)
                    out_dbp.copy_(db_can * s_sign.float())

        return _step_core

    def _gru_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.policy.gru
        return g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0

    def _initialize_backend(
        self,
        *,
        requested_backend: StepperBackend,
        warmup_steps: int,
        fullgraph: bool,
        graph_pool: Optional[Any],
        cuda_api: Optional[Any],
    ) -> None:
        is_cuda = (self.device.type == "cuda" and torch.cuda.is_available()) or (cuda_api is not None)
        target = requested_backend
        if target == "auto":
            target = "cudagraph" if is_cuda else "eager"

        if target == "cudagraph":
            if is_cuda:
                try:
                    w_ih, w_hh, b_ih, b_hh = self._gru_weights()
                    self.cuda_graph = capture_cuda_graph_step(
                        lambda: self._raw_step_fn(w_ih, w_hh, b_ih, b_hh),
                        self.bridge,
                        self.device,
                        warmup_steps=warmup_steps,
                        pool=graph_pool,
                        cuda_api=cuda_api,
                    )
                    self.effective_backend = "cudagraph"
                    return
                except Exception as exc:
                    self.fallback_reason = f"cudagraph capture failed ({type(exc).__name__}: {exc})"
                    try:
                        self.bridge.reset()
                    except Exception:
                        raise exc from None
                    target = "reduce-overhead"
            else:
                self.fallback_reason = f"device={self.device.type} does not support CUDA Graphs"
                target = "eager"

        if target in ("reduce-overhead", "inductor"):
            if self.device.type == "mps":
                self.fallback_reason = "MPS falls back cleanly to eager static-buffer execution"
                self.effective_backend = "eager"
                return
            if hasattr(torch, "compile"):
                try:
                    _configure_m6_dynamo()
                    compile_mode = "reduce-overhead" if target == "reduce-overhead" else "default"
                    if self.device.type == "cuda":
                        if not _has_inductor_triton():
                            self.fallback_reason = "Inductor CUDA requires Triton (unavailable on this host); falling back to eager"
                            self.effective_backend = "eager"
                            return
                        self._exec_fn = torch.compile(
                            self._raw_step_fn,
                            mode=compile_mode,
                            dynamic=False,
                            fullgraph=bool(fullgraph),
                            backend="inductor",
                        )
                        self._mark_cudagraph_step = compile_mode == "reduce-overhead"
                        self.effective_backend = compile_mode
                    else:
                        # CPU graceful compile fallback using aot_eager (no Triton/C++ inductor stall)
                        self._exec_fn = torch.compile(
                            self._raw_step_fn,
                            dynamic=False,
                            fullgraph=bool(fullgraph),
                            backend="aot_eager",
                        )
                        self.effective_backend = "aot_eager"
                    return
                except Exception as exc:
                    self.fallback_reason = f"torch.compile({target}) failed ({type(exc).__name__}: {exc})"
            self.effective_backend = "eager"
            return

        if target == "aot_eager":
            if self.device.type == "mps":
                self.fallback_reason = "MPS falls back cleanly to eager static-buffer execution"
                self.effective_backend = "eager"
                return
            if hasattr(torch, "compile"):
                _configure_m6_dynamo()
                self._exec_fn = torch.compile(
                    self._raw_step_fn,
                    dynamic=False,
                    fullgraph=bool(fullgraph),
                    backend="aot_eager",
                )
                self.effective_backend = "aot_eager"
                return
            self.effective_backend = "eager"
            return

        self.effective_backend = "eager"

    def params_valid(self) -> bool:
        """Check whether policy parameter storage pointers are unchanged since capture."""
        cur = tuple(p.data_ptr() for p in self.policy.parameters())
        return cur == self.param_ptrs

    def run_step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
    ) -> None:
        """Copy inputs into fixed buffers (skipped if already aliased) and execute one tick."""
        non_blocking = self.device.type == "cuda"
        if cv_feat.data_ptr() != self.in_cv_feat.data_ptr():
            self.in_cv_feat.copy_(cv_feat, non_blocking=non_blocking)
        if mv_feat.data_ptr() != self.in_mv_feat.data_ptr():
            self.in_mv_feat.copy_(mv_feat, non_blocking=non_blocking)
        if pair_prior.data_ptr() != self.in_pair_prior.data_ptr():
            self.in_pair_prior.copy_(pair_prior, non_blocking=non_blocking)
        if cv_mask.data_ptr() != self.in_cv_mask.data_ptr():
            self.in_cv_mask.copy_(cv_mask, non_blocking=non_blocking)
        if mv_mask.data_ptr() != self.in_mv_mask.data_ptr():
            self.in_mv_mask.copy_(mv_mask, non_blocking=non_blocking)
        if s_sign.data_ptr() != self.in_s_sign.data_ptr():
            self.in_s_sign.copy_(s_sign, non_blocking=non_blocking)
        if dual_mv.data_ptr() != self.in_dual_mv.data_ptr():
            self.in_dual_mv.copy_(dual_mv, non_blocking=non_blocking)

        if self.cuda_graph is not None:
            self.cuda_graph.replay()
        else:
            if self._mark_cudagraph_step and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            w_ih, w_hh, b_ih, b_hh = self._gru_weights()
            self._exec_fn(w_ih, w_hh, b_ih, b_hh)

        self.bridge.advance_shadow_counters()

    def build_output_dict(self, *, clone_outputs: bool, return_state: bool) -> dict[str, Any]:
        fn = (lambda t: t.clone()) if clone_outputs else (lambda t: t)
        out: dict[str, Any] = {
            "mu_phys": fn(self.out_mu_phys),
            "log_std_phys": fn(self.out_log_std_phys),
            "a_can": fn(self.out_a_can),
            "a_pub": fn(self.out_a_pub),
        }
        if self.is_box_v2:
            assert self.out_delta_box_can is not None and self.out_delta_box_pub is not None
            out["delta_box_can"] = fn(self.out_delta_box_can)
            out["delta_box_pub"] = fn(self.out_delta_box_pub)
        if return_state:
            st_view = self.bridge.export_state(clone=False)
            self.last_state_view = st_view
            self.last_state_step = self.bridge._step_count
            out["state"] = st_view
        return out

    def buffer_ptrs(self) -> dict[str, int]:
        ptrs = self.bridge.buffer_ptrs()
        ptrs.update(
            {
                "in_cv_feat": self.in_cv_feat.data_ptr(),
                "in_mv_feat": self.in_mv_feat.data_ptr(),
                "in_pair_prior": self.in_pair_prior.data_ptr(),
                "in_cv_mask": self.in_cv_mask.data_ptr(),
                "in_mv_mask": self.in_mv_mask.data_ptr(),
                "in_s_sign": self.in_s_sign.data_ptr(),
                "in_dual_mv": self.in_dual_mv.data_ptr(),
                "out_mu_phys": self.out_mu_phys.data_ptr(),
                "out_log_std_phys": self.out_log_std_phys.data_ptr(),
                "out_a_can": self.out_a_can.data_ptr(),
                "out_a_pub": self.out_a_pub.data_ptr(),
            }
        )
        if self.out_delta_box_can is not None and self.out_delta_box_pub is not None:
            ptrs["out_delta_box_can"] = self.out_delta_box_can.data_ptr()
            ptrs["out_delta_box_pub"] = self.out_delta_box_pub.data_ptr()
        return ptrs


@dataclass
class StepCacheStats:
    """Introspection telemetry for `CompiledStepCache` / `CUDAGraphM6Stepper`."""

    hits: int
    misses: int
    evictions: int
    captures: int
    fallbacks: int
    size: int
    max_size: int
    keys: tuple[StepBucketKey, ...]
    backends: dict[StepBucketKey, str]


class CompiledStepCache:
    """Bounded LRU cache of static-bucketed `M6Policy` step executors."""

    def __init__(
        self,
        policy: M6Policy,
        *,
        max_size: int = 8,
        backend: StepperBackend = "auto",
        warmup_steps: int = 3,
        fullgraph: bool = False,
        share_graph_pool: bool = True,
        graph_pool: Optional[Any] = None,
        cuda_api: Optional[Any] = None,
    ) -> None:
        if int(max_size) < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self.policy = policy
        self.max_size: int = int(max_size)
        self.backend: StepperBackend = backend
        self.warmup_steps: int = max(1, int(warmup_steps))
        self.fullgraph: bool = bool(fullgraph)
        self.share_graph_pool: bool = bool(share_graph_pool)
        self._cuda_api = cuda_api
        self._graph_pool: Optional[Any] = graph_pool
        self._cache: OrderedDict[StepBucketKey, _M6StepBucket] = OrderedDict()

        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.captures: int = 0
        self.fallbacks: int = 0

    def _resolve_graph_pool(self, device: torch.device) -> Optional[Any]:
        if not self.share_graph_pool:
            return None
        api = torch.cuda if self._cuda_api is None else self._cuda_api
        if self._graph_pool is None and hasattr(api, "graph_pool_handle"):
            if self._cuda_api is not None or (device.type == "cuda" and torch.cuda.is_available()):
                self._graph_pool = api.graph_pool_handle()
        return self._graph_pool

    def get_or_create(self, key: StepBucketKey, device: torch.device) -> _M6StepBucket:
        entry = self._cache.get(key)
        if entry is not None and entry.device == device:
            self.hits += 1
            self._cache.move_to_end(key)
            return entry

        if entry is not None:
            # Same shape key moved to another device: replace cleanly
            _release_bucket_graphs((entry,), entry.device, self._cuda_api)
            del self._cache[key]

        self.misses += 1
        if len(self._cache) >= self.max_size:
            n_evict = len(self._cache) - self.max_size + 1
            to_evict = [v for _, v in list(self._cache.items())[:n_evict]]
            _release_bucket_graphs(to_evict, device, self._cuda_api)
            del to_evict
            for _ in range(n_evict):
                self._cache.popitem(last=False)
                self.evictions += 1

        entry = _M6StepBucket(
            self.policy,
            key,
            device,
            requested_backend=self.backend,
            warmup_steps=self.warmup_steps,
            fullgraph=self.fullgraph,
            graph_pool=self._resolve_graph_pool(device),
            cuda_api=self._cuda_api,
        )
        if entry.effective_backend == "cudagraph":
            self.captures += 1
        if entry.fallback_reason is not None:
            self.fallbacks += 1
        self._cache[key] = entry
        return entry

    def get(self, key: StepBucketKey) -> Optional[_M6StepBucket]:
        return self._cache.get(key)

    def invalidate(self, key: Optional[StepBucketKey] = None) -> None:
        if key is None:
            _release_bucket_graphs(tuple(self._cache.values()), None, self._cuda_api)
            self._cache.clear()
        else:
            entry = self._cache.get(key)
            if entry is not None:
                _release_bucket_graphs((entry,), entry.device, self._cuda_api)
                del self._cache[key]

    def validate_params_or_invalidate(self, key: Optional[StepBucketKey] = None) -> bool:
        """Drop any cached bucket whose policy parameter storage pointers changed."""
        if key is not None:
            entry = self._cache.get(key)
            if entry is not None and not entry.params_valid():
                _release_bucket_graphs((entry,), entry.device, self._cuda_api)
                del self._cache[key]
                return False
            return True
        stale = [k for k, v in self._cache.items() if not v.params_valid()]
        if stale:
            _release_bucket_graphs(tuple(self._cache[k] for k in stale), None, self._cuda_api)
            for k in stale:
                del self._cache[k]
        return len(stale) == 0

    def stats(self) -> StepCacheStats:
        return StepCacheStats(
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            captures=self.captures,
            fallbacks=self.fallbacks,
            size=len(self._cache),
            max_size=self.max_size,
            keys=tuple(self._cache.keys()),
            backends={k: v.effective_backend for k, v in self._cache.items()},
        )


class CUDAGraphM6Stepper:
    """Zero-sync CUDA-Graph / compiled rollout stepper for `M6Policy`.

    Maintains a bounded LRU cache of static `(B, C, M, compact_ms, dtype, use_temporal,
    use_latent_coord_v2, autocast_dtype)` buckets. On CUDA, captures the entire single-tick
    forward pass (pre-GRU + exact GRU cell + gapless edge-pipe + optional M.6.4 cascaded EMA +
    all temporal/spatial coupled graph blocks + readout + in-place state & GPU tensor-cursor
    updates) into a single `torch.cuda.CUDAGraph` (with automatic fallback to
    `torch.compile(mode="reduce-overhead", dynamic=False)` -> static-buffer eager).

    Usage (stateful zero-overhead loop):
        stepper = CUDAGraphM6Stepper(policy)
        stepper.reset()
        for k in range(192):
            out = stepper.step(cv, mv, pp, cm, mm, ss, dual, compact_ms=True, clone_outputs=False)

    Usage (drop-in replacement for `M6Policy.step(..., state, inplace_state=True)`):
        st = None
        for k in range(192):
            out = stepper.step(cv, mv, pp, cm, mm, ss, dual, state=st, compact_ms=True)
            st = out["state"]
    """

    def __init__(
        self,
        policy: M6Policy,
        *,
        max_cache_size: int = 8,
        backend: StepperBackend = "auto",
        warmup_steps: int = 3,
        fullgraph: bool = False,
        autocast_dtype: Optional[torch.dtype] = None,
        share_graph_pool: bool = True,
        graph_pool: Optional[Any] = None,
        cuda_api: Optional[Any] = None,
    ) -> None:
        if not isinstance(policy, M6Policy):
            raise TypeError(f"CUDAGraphM6Stepper requires M6Policy, got {type(policy).__name__}")
        self.policy = policy
        self.autocast_dtype: Optional[torch.dtype] = autocast_dtype
        self.cache = CompiledStepCache(
            policy,
            max_size=max_cache_size,
            backend=backend,
            warmup_steps=warmup_steps,
            fullgraph=fullgraph,
            share_graph_pool=share_graph_pool,
            graph_pool=graph_pool,
            cuda_api=cuda_api,
        )
        self._active_key: Optional[StepBucketKey] = None

    @property
    def active_bucket_key(self) -> Optional[StepBucketKey]:
        return self._active_key

    def make_key(
        self,
        batch_size: int,
        n_cv: int,
        n_mv: int,
        *,
        compact_ms: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> StepBucketKey:
        if self.autocast_dtype is not None:
            ac_dt: Optional[torch.dtype] = self.autocast_dtype
        else:
            ac_en, cur_dt = _current_autocast_state(device)
            ac_dt = cur_dt if ac_en else None
        return StepBucketKey(
            batch_size=int(batch_size),
            n_cv=int(n_cv),
            n_mv=int(n_mv),
            compact_ms=bool(compact_ms),
            dtype=dtype,
            use_temporal=bool(self.policy.cfg.use_temporal and self.policy.cfg.n_temp_layers > 0),
            use_latent_coord_v2=bool(self.policy.cfg.use_latent_coord_v2),
            autocast_dtype=ac_dt,
            edge_prior_mode=str(getattr(self.policy.cfg, "edge_prior_mode", "soft_or")),
        )

    def reset(self, bucket_key: Optional[StepBucketKey] = None) -> None:
        """Reset static recurrent state in-place for `bucket_key` (or all cached buckets)."""
        if bucket_key is not None:
            if not self.cache.validate_params_or_invalidate(bucket_key):
                return
            entry = self.cache.get(bucket_key)
            if entry is not None:
                entry.bridge.reset()
                entry.last_state_view = None
                entry.last_state_step = -1
            return
        self.cache.validate_params_or_invalidate(None)
        for entry in self.cache._cache.values():
            entry.bridge.reset()
            entry.last_state_view = None
            entry.last_state_step = -1

    def reset_rows(self, mask: torch.Tensor, bucket_key: Optional[StepBucketKey] = None) -> None:
        """Reset selected batch rows in-place without reallocating buffers or invalidating CUDA Graphs."""
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            return
        entry = self.cache.get(key)
        if entry is not None:
            entry.bridge.reset_rows(mask)
            entry.last_state_view = None
            entry.last_state_step = -1

    def load_state(self, state: M6State, bucket_key: Optional[StepBucketKey] = None) -> None:
        """Load an external `M6State` into the static buffers of `bucket_key` (or active bucket)."""
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            raise RuntimeError("No active bucket key; call step() or pass bucket_key explicitly.")
        self.cache.validate_params_or_invalidate(key)
        entry = self.cache.get(key)
        if entry is None:
            raise KeyError(f"Bucket key {key} is not currently cached.")
        entry.bridge.load_state(state)
        entry.last_state_view = None
        entry.last_state_step = -1

    def export_state(self, bucket_key: Optional[StepBucketKey] = None, *, clone: bool = True) -> M6State:
        """Export the current recurrent state as a standard `M6State` (ZERO `.item()` syncs)."""
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            raise RuntimeError("No active bucket key; call step() first or pass bucket_key explicitly.")
        entry = self.cache.get(key)
        if entry is None:
            raise KeyError(f"Bucket key {key} is not currently cached.")
        return entry.bridge.export_state(clone=clone)

    def buffer_ptrs(self, bucket_key: Optional[StepBucketKey] = None) -> dict[str, int]:
        """Return static buffer `data_ptr()` map for the active or specified bucket."""
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            return {}
        entry = self.cache.get(key)
        return entry.buffer_ptrs() if entry is not None else {}

    def cache_info(self) -> StepCacheStats:
        return self.cache.stats()

    def invalidate_cache(self, bucket_key: Optional[StepBucketKey] = None) -> None:
        self.cache.invalidate(bucket_key)
        if bucket_key is None or bucket_key == self._active_key:
            self._active_key = None

    @torch.no_grad()
    def step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        state: Any = _UNSET,
        *,
        compact_ms: bool = False,
        inplace_state: bool = True,
        reset_mask: Optional[torch.Tensor] = None,
        return_state: bool = True,
        clone_outputs: bool = True,
    ) -> dict[str, Any]:
        """Execute one zero-sync single-tick step matching `M6Policy.step(..., inplace_state=True)`.

        Args:
            cv_feat..dual_mv: Batched single-tick M.6 step inputs.
            state:
                - Omitted (`_UNSET`): advances the bucket's internal persistent state in-place.
                - `None`: resets the bucket's static state to tick 0 before stepping.
                - Previous `out["state"]` returned by this stepper: continues in-place with ZERO copies.
                - External `M6State`: loads it into the bucket's static buffers before stepping.
            compact_ms: Use compact `Ms = M` slots when True (matching `M6Policy.step`).
            inplace_state: Accepted for drop-in `M6Policy.step` signature compatibility (always in-place).
            reset_mask: Optional `(B,)` bool mask of rows to reset in-place BEFORE this tick.
            return_state: Include `"state"` (`M6State` view, zero `.item()` sync) in output dict.
            clone_outputs: Clone static output buffers before returning (True by default for safety
                when callers store outputs across ticks; set False for zero-allocation hot loops
                that immediately copy outputs into a `PreallocatedRolloutFrameBuffer`).
        """
        _ = inplace_state
        B, C, _ = cv_feat.shape
        M = mv_feat.shape[1]
        dev = cv_feat.device
        dt = cv_feat.dtype
        # Match native BF16 shadow weights directly inside static input buffers (fused cast-on-copy, 0 temp allocs)
        if self.policy.cv_proj.weight.dtype == torch.bfloat16 and dt == torch.float32:
            dt = torch.bfloat16

        ext_state: Optional[M6State] = None
        is_single_slot = bool(getattr(self.policy.cfg, "single_slot_mv", False))
        if is_single_slot:
            eff_compact = True
            if state is not _UNSET and state is not None:
                if not isinstance(state, M6State):
                    raise TypeError(f"Expected M6State or None, got {type(state).__name__}")
                st_ms = int(state.edge_ema.shape[2])
                if st_ms != M:
                    raise ValueError(
                        f"CUDAGraphM6Stepper(single_slot_mv=True) requires state slot count Ms == M ({M}), got {st_ms}"
                    )
                ext_state = state
        elif state is _UNSET or state is None:
            eff_compact = bool(compact_ms)
        else:
            if not isinstance(state, M6State):
                raise TypeError(f"Expected M6State or None, got {type(state).__name__}")
            st_ms = int(state.edge_ema.shape[2])
            if st_ms == 2 * M:
                eff_compact = False
                ext_state = state
            elif st_ms == M:
                if compact_ms:
                    eff_compact = True
                    ext_state = state
                else:
                    ext_state = self.policy._expand_compact_state_to_dual(state, C, M, s_sign)
                    eff_compact = False
            else:
                raise ValueError(
                    f"M6State edge_ema slot count {st_ms} incompatible with M={M} (expected {M} or {2 * M})"
                )

        key = self.make_key(B, C, M, compact_ms=eff_compact, dtype=dt, device=dev)
        entry = self.cache.get_or_create(key, dev)
        self._active_key = key

        if state is None:
            entry.bridge.reset()
            entry.last_state_view = None
            entry.last_state_step = -1
        elif ext_state is not None:
            # Fast O(1) identity check: skip copy when caller passes back our own live state view!
            if not (ext_state is entry.last_state_view and ext_state.step_count == entry.last_state_step):
                entry.bridge.load_state(ext_state)
                entry.last_state_view = None
                entry.last_state_step = -1

        if reset_mask is not None:
            entry.bridge.reset_rows(reset_mask)
            entry.last_state_view = None
            entry.last_state_step = -1

        entry.run_step(cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv)
        return entry.build_output_dict(clone_outputs=clone_outputs, return_state=return_state)

    @torch.no_grad()
    def step_into(
        self,
        frame_buffer: "PreallocatedRolloutFrameBuffer",
        tick_idx: int,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        *,
        compact_ms: bool = False,
        reset_mask: Optional[torch.Tensor] = None,
        record_inputs: bool = True,
        output_keys: Optional[Sequence[str]] = None,
    ) -> dict[str, torch.Tensor]:
        """Run one zero-allocation step (`clone_outputs=False`) and record into `frame_buffer[tick_idx]`."""
        out = self.step(
            cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv,
            compact_ms=compact_ms,
            reset_mask=reset_mask,
            return_state=False,
            clone_outputs=False,
        )
        if record_inputs:
            for nm, val in (
                ("cv_feat", cv_feat),
                ("mv_feat", mv_feat),
                ("pair_prior", pair_prior),
                ("cv_mask", cv_mask),
                ("mv_mask", mv_mask),
                ("s_sign", s_sign),
                ("dual_mv", dual_mv),
            ):
                if frame_buffer.has_field(nm):
                    frame_buffer.write(nm, tick_idx, val)
        keys_to_write = output_keys if output_keys is not None else tuple(out.keys())
        for nm in keys_to_write:
            if nm in out and frame_buffer.has_field(nm):
                frame_buffer.write(nm, tick_idx, out[nm])
        return out


# ==============================================================================
# 2b. Zero-Sync CUDA-Graph / Compiled Rollout Stepper for `M7DeepPolicy`
# ==============================================================================
class M7DeepStepBucketKey(NamedTuple):
    """LRU cache key for static-bucketed `M7DeepPolicy` rollout execution."""

    batch_size: int
    n_cv: int
    n_mv: int
    compact_ms: bool
    dtype: torch.dtype
    use_temporal: bool
    use_cascaded_ms: bool
    autocast_dtype: Optional[torch.dtype] = None
    edge_prior_mode: str = "soft_or"


class TensorCursorRingBridgeM7Deep:
    """Fixed-address GPU state & ring-cursor bridge for static CUDA-Graph `M7DeepPolicy.step`.

    GPU `step_meta` layout (`int64`, shape `(6,)`):
      - `step_meta[0]`: `ptr` in `[0, max_lag]` (forward edge/pipe ring write cursor)
      - `step_meta[1]`: `filled` in `[0, max_lag]` (forward ring valid history count)
      - `step_meta[2]`: `rev_ptr` in `[0, max_rev_lag]` (reverse ring write cursor)
      - `step_meta[3]`: `rev_filled` in `[0, max_rev_lag]` (reverse ring valid history count)
      - `step_meta[4]`: `t_ptr` in `[0, temp_window - 1]` (temporal KV ring write cursor; 0 if disabled)
      - `step_meta[5]`: `step_count` in `[0, inf)` (monotone RoPE step position `t0`)
    """

    def __init__(
        self,
        policy: M7DeepPolicy,
        batch_size: int,
        n_cv: int,
        n_mv: int,
        *,
        compact_ms: bool,
        device: torch.device,
        kv_dtype: torch.dtype,
    ) -> None:
        cfg = policy.cfg
        ep = policy.edge_pipe
        self.batch_size: int = int(batch_size)
        self.n_cv: int = int(n_cv)
        self.n_mv: int = int(n_mv)
        self.compact_ms: bool = bool(compact_ms)
        self.m_slots: int = self.n_mv if self.compact_ms else (2 * self.n_mv)
        self.n_nodes: int = self.n_cv + self.m_slots
        self.device: torch.device = torch.device(device)
        self.kv_dtype: torch.dtype = kv_dtype

        self.d_ch: int = int(cfg.d_ch)
        self.max_lag: int = int(ep.max_lag)
        self.w_fwd: int = self.max_lag + 1
        self.max_rev_lag: int = int(ep.max_rev_lag)
        self.w_rev: int = self.max_rev_lag + 1
        self.n_temp_layers: int = int(cfg.n_temp_layers)
        self.temp_window: int = int(cfg.temp_window)
        self.use_cascaded_ms: bool = policy.ms_ema is not None

        dev = self.device
        B, C, Ms, N = self.batch_size, self.n_cv, self.m_slots, self.n_nodes
        n_fwd, k_p, k_pipe = int(ep.n_fwd_taps), int(ep.k_p), int(ep.k_pipe)
        n_rev, k_rev = int(ep.n_rev_lags), int(ep.k_rev)

        self.gru_h: torch.Tensor = torch.zeros(B, N, self.d_ch, device=dev, dtype=torch.float32)
        self.prev_h: torch.Tensor = torch.zeros(B, N, self.d_ch, device=dev, dtype=torch.float32)
        self.has_prev: torch.Tensor = torch.zeros(B, device=dev, dtype=torch.bool)
        self.step_meta: torch.Tensor = torch.zeros(6, device=dev, dtype=torch.long)

        # BiCausalEdgePipeState fixed-address GPU buffers (all FP32)
        self.fwd_num_f: torch.Tensor = torch.zeros(B, C, Ms, n_fwd, k_p, device=dev, dtype=torch.float32)
        self.fwd_sq_f: torch.Tensor = torch.zeros(B, C, n_fwd, device=dev, dtype=torch.float32)
        self.fwd_sk_f: torch.Tensor = torch.zeros(B, Ms, n_fwd, device=dev, dtype=torch.float32)
        self.fwd_w_f: torch.Tensor = torch.zeros(B, Ms, n_fwd, device=dev, dtype=torch.float32)
        self.fwd_num_s: torch.Tensor = torch.zeros(B, C, Ms, n_fwd, k_p, device=dev, dtype=torch.float32)
        self.fwd_sq_s: torch.Tensor = torch.zeros(B, C, Ms, n_fwd, device=dev, dtype=torch.float32)
        self.fwd_sk_s: torch.Tensor = torch.zeros(B, Ms, n_fwd, device=dev, dtype=torch.float32)
        self.fwd_w_s: torch.Tensor = torch.zeros(B, Ms, n_fwd, device=dev, dtype=torch.float32)
        self.rev_num_f: torch.Tensor = torch.zeros(B, C, Ms, n_rev, k_rev, device=dev, dtype=torch.float32)
        self.rev_sq_f: torch.Tensor = torch.zeros(B, Ms, n_rev, device=dev, dtype=torch.float32)
        self.rev_sk_f: torch.Tensor = torch.zeros(B, C, n_rev, device=dev, dtype=torch.float32)
        self.rev_w_f: torch.Tensor = torch.zeros(B, Ms, n_rev, device=dev, dtype=torch.float32)
        self.rev_num_s: torch.Tensor = torch.zeros(B, C, Ms, n_rev, k_rev, device=dev, dtype=torch.float32)
        self.rev_sq_s: torch.Tensor = torch.zeros(B, Ms, n_rev, device=dev, dtype=torch.float32)
        self.rev_sk_s: torch.Tensor = torch.zeros(B, C, Ms, n_rev, device=dev, dtype=torch.float32)
        self.rev_w_s: torch.Tensor = torch.zeros(B, Ms, n_rev, device=dev, dtype=torch.float32)
        self.k_mv_ring: torch.Tensor = torch.zeros(B, Ms, self.w_fwd, k_p, device=dev, dtype=torch.float32)
        self.pipe_ring: torch.Tensor = torch.zeros(B, Ms, self.w_fwd, k_pipe, device=dev, dtype=torch.float32)
        self.exc_ring: torch.Tensor = torch.zeros(B, Ms, self.w_fwd, 2, device=dev, dtype=torch.float32)
        self.k_cv_ring: torch.Tensor = torch.zeros(B, C, self.w_rev, k_rev, device=dev, dtype=torch.float32)

        self._edge_buf_names: tuple[str, ...] = (
            "fwd_num_f", "fwd_sq_f", "fwd_sk_f", "fwd_w_f",
            "fwd_num_s", "fwd_sq_s", "fwd_sk_s", "fwd_w_s",
            "rev_num_f", "rev_sq_f", "rev_sk_f", "rev_w_f",
            "rev_num_s", "rev_sq_s", "rev_sk_s", "rev_w_s",
            "k_mv_ring", "pipe_ring", "exc_ring", "k_cv_ring",
        )

        if self.n_temp_layers > 0:
            self.t_k_lm: Optional[torch.Tensor] = torch.zeros(
                self.n_temp_layers, B, N, cfg.n_kv_heads, self.temp_window, cfg.head_dim,
                device=dev, dtype=self.kv_dtype,
            )
            self.t_v_lm: Optional[torch.Tensor] = torch.zeros(
                self.n_temp_layers, B, N, cfg.n_kv_heads, self.temp_window, cfg.head_dim,
                device=dev, dtype=self.kv_dtype,
            )
            self.t_filled: Optional[torch.Tensor] = torch.zeros(B, device=dev, dtype=torch.long)
        else:
            self.t_k_lm = None
            self.t_v_lm = None
            self.t_filled = None

        if self.use_cascaded_ms:
            assert policy.ms_ema is not None
            d_ms = int(policy.ms_ema.d_ms)
            self.ms_e1: Optional[torch.Tensor] = torch.zeros(B, N, d_ms, device=dev, dtype=torch.float32)
            self.ms_e2: Optional[torch.Tensor] = torch.zeros(B, N, d_ms, device=dev, dtype=torch.float32)
        else:
            self.ms_e1 = None
            self.ms_e2 = None

        self._ptr: int = 0
        self._filled: int = 0
        self._rev_ptr: int = 0
        self._rev_filled: int = 0
        self._t_ptr: int = 0
        self._step_count: int = 0
        self._t_min_filled: int = 0
        self._t_max_filled: int = 0
        self._t_all_full: bool = False

    def edge_bufs(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, nm) for nm in self._edge_buf_names)

    def reset(self) -> None:
        """Zero all static recurrent buffers and cursors in-place (preserves every `data_ptr()`)."""
        self.gru_h.zero_()
        self.prev_h.zero_()
        self.has_prev.zero_()
        self.step_meta.zero_()
        for nm in self._edge_buf_names:
            getattr(self, nm).zero_()
        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            self.t_k_lm.zero_()
            self.t_v_lm.zero_()
            self.t_filled.zero_()
        if self.ms_e1 is not None:
            assert self.ms_e2 is not None
            self.ms_e1.zero_()
            self.ms_e2.zero_()
        self._ptr = 0
        self._filled = 0
        self._rev_ptr = 0
        self._rev_filled = 0
        self._t_ptr = 0
        self._step_count = 0
        self._t_min_filled = 0
        self._t_max_filled = 0
        self._t_all_full = False

    def reset_rows(self, mask: torch.Tensor) -> None:
        """Zero batch rows where `mask` is True in-place (exact parity with `M7DeepState.reset_rows`, zero sync)."""
        rm = (mask.to(device=self.device) > 0.5) if mask.dtype != torch.bool else mask.to(device=self.device)
        rm = rm.reshape(self.batch_size)
        self.gru_h.masked_fill_(rm[:, None, None], 0.0)
        self.prev_h.masked_fill_(rm[:, None, None], 0.0)
        self.has_prev.masked_fill_(rm, False)
        for nm in self._edge_buf_names:
            t = getattr(self, nm)
            t.masked_fill_(rm.reshape(-1, *([1] * (t.ndim - 1))), 0.0)
        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            self.t_k_lm.masked_fill_(rm[None, :, None, None, None, None], 0.0)
            self.t_v_lm.masked_fill_(rm[None, :, None, None, None, None], 0.0)
            self.t_filled.masked_fill_(rm, 0)
        if self.ms_e1 is not None:
            assert self.ms_e2 is not None
            self.ms_e1.masked_fill_(rm[:, None, None], 0.0)
            self.ms_e2.masked_fill_(rm[:, None, None], 0.0)
        self._t_all_full = False
        self._t_min_filled = 0

    def advance_shadow_counters(self) -> None:
        """Advance host shadow counters by 1 tick in exact lockstep with GPU `step_meta`."""
        self._ptr = (self._ptr + 1) % self.w_fwd
        self._filled = min(self._filled + 1, self.max_lag)
        self._rev_ptr = (self._rev_ptr + 1) % self.w_rev
        self._rev_filled = min(self._rev_filled + 1, self.max_rev_lag)
        self._step_count += 1
        if self.n_temp_layers > 0:
            self._t_ptr = (self._t_ptr + 1) % self.temp_window
            self._t_min_filled = min(
                self.temp_window if self._t_all_full else (self._t_min_filled + 1),
                self.temp_window,
            )
            self._t_max_filled = min(self._t_max_filled + 1, self.temp_window)
            self._t_all_full = self._t_all_full or (self._t_min_filled >= self.temp_window)

    def load_state(self, state: M7DeepState) -> None:
        """Copy an external `M7DeepState` into fixed-address static buffers (preserves every `data_ptr()`)."""
        if tuple(state.gru_h.shape) != tuple(self.gru_h.shape):
            raise ValueError(
                f"Incompatible M7DeepState gru_h shape {tuple(state.gru_h.shape)}; expected {tuple(self.gru_h.shape)}"
            )
        if tuple(state.edge_state.fwd_num_f.shape) != tuple(self.fwd_num_f.shape):
            raise ValueError(
                f"Incompatible M7DeepState fwd_num_f shape {tuple(state.edge_state.fwd_num_f.shape)}; "
                f"expected {tuple(self.fwd_num_f.shape)}"
            )
        self.gru_h.copy_(state.gru_h.to(device=self.device, dtype=torch.float32))
        self.prev_h.copy_(state.prev_h.to(device=self.device, dtype=torch.float32))
        self.has_prev.copy_(state.has_prev.to(device=self.device, dtype=torch.bool))
        es = state.edge_state
        for nm in self._edge_buf_names:
            getattr(self, nm).copy_(getattr(es, nm).to(device=self.device, dtype=torch.float32))

        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            if state.t_k_ring is None or state.t_v_ring is None or state.t_filled is None:
                self.t_k_lm.zero_()
                self.t_v_lm.zero_()
                self.t_filled.zero_()
            else:
                self.t_k_lm.copy_(state.t_k_ring.transpose(0, 1).to(device=self.device, dtype=self.kv_dtype))
                self.t_v_lm.copy_(state.t_v_ring.transpose(0, 1).to(device=self.device, dtype=self.kv_dtype))
                self.t_filled.copy_(state.t_filled.to(device=self.device, dtype=torch.long))

        if self.ms_e1 is not None:
            assert self.ms_e2 is not None
            if state.ms_state is not None:
                self.ms_e1.copy_(state.ms_state.e1.to(device=self.device, dtype=torch.float32))
                self.ms_e2.copy_(state.ms_state.e2.to(device=self.device, dtype=torch.float32))
            else:
                self.ms_e1.zero_()
                self.ms_e2.zero_()

        self._ptr = int(es.ptr)
        self._filled = int(es.filled)
        self._rev_ptr = int(es.rev_ptr)
        self._rev_filled = int(es.rev_filled)
        self._t_ptr = int(state.t_ptr) if self.n_temp_layers > 0 else 0
        self._step_count = int(state.step_count)
        self._t_min_filled = int(state.t_min_filled) if self.n_temp_layers > 0 else 0
        self._t_max_filled = int(state.t_max_filled) if self.n_temp_layers > 0 else 0
        self._t_all_full = bool(state.t_all_full) if self.n_temp_layers > 0 else False

        meta_cpu = torch.tensor(
            [self._ptr, self._filled, self._rev_ptr, self._rev_filled, self._t_ptr, self._step_count],
            dtype=torch.long,
        )
        self.step_meta.copy_(meta_cpu, non_blocking=(self.device.type == "cuda"))

    def export_state(self, *, clone: bool = True) -> M7DeepState:
        """Build a standard `M7DeepState` from static buffers + host shadow cursors (ZERO `.item()` syncs)."""
        fn = (lambda t: t.detach().clone()) if clone else (lambda t: t.detach())
        if self.t_k_lm is not None:
            assert self.t_v_lm is not None and self.t_filled is not None
            t_k_out: Optional[torch.Tensor] = fn(self.t_k_lm).transpose(0, 1)
            t_v_out: Optional[torch.Tensor] = fn(self.t_v_lm).transpose(0, 1)
            t_f_out: Optional[torch.Tensor] = fn(self.t_filled)
        else:
            t_k_out = t_v_out = t_f_out = None
        ms_out: Optional[CascadedMSState] = (
            CascadedMSState(e1=fn(self.ms_e1), e2=fn(self.ms_e2))
            if (self.ms_e1 is not None and self.ms_e2 is not None)
            else None
        )
        edge_out = BiCausalEdgePipeState(
            fwd_num_f=fn(self.fwd_num_f),
            fwd_sq_f=fn(self.fwd_sq_f),
            fwd_sk_f=fn(self.fwd_sk_f),
            fwd_w_f=fn(self.fwd_w_f),
            fwd_num_s=fn(self.fwd_num_s),
            fwd_sq_s=fn(self.fwd_sq_s),
            fwd_sk_s=fn(self.fwd_sk_s),
            fwd_w_s=fn(self.fwd_w_s),
            rev_num_f=fn(self.rev_num_f),
            rev_sq_f=fn(self.rev_sq_f),
            rev_sk_f=fn(self.rev_sk_f),
            rev_w_f=fn(self.rev_w_f),
            rev_num_s=fn(self.rev_num_s),
            rev_sq_s=fn(self.rev_sq_s),
            rev_sk_s=fn(self.rev_sk_s),
            rev_w_s=fn(self.rev_w_s),
            k_mv_ring=fn(self.k_mv_ring),
            pipe_ring=fn(self.pipe_ring),
            exc_ring=fn(self.exc_ring),
            k_cv_ring=fn(self.k_cv_ring),
            ptr=self._ptr,
            filled=self._filled,
            rev_ptr=self._rev_ptr,
            rev_filled=self._rev_filled,
        )
        return M7DeepState(
            gru_h=fn(self.gru_h),
            prev_h=fn(self.prev_h),
            ms_state=ms_out,
            edge_state=edge_out,
            has_prev=fn(self.has_prev),
            step_count=self._step_count,
            t_k_ring=t_k_out,
            t_v_ring=t_v_out,
            t_filled=t_f_out,
            t_ptr=self._t_ptr,
            t_all_full=self._t_all_full,
            t_min_filled=self._t_min_filled,
            t_max_filled=self._t_max_filled,
        )

    def buffer_ptrs(self) -> dict[str, int]:
        ptrs: dict[str, int] = {
            "gru_h": self.gru_h.data_ptr(),
            "prev_h": self.prev_h.data_ptr(),
            "has_prev": self.has_prev.data_ptr(),
            "step_meta": self.step_meta.data_ptr(),
        }
        for nm in self._edge_buf_names:
            ptrs[nm] = getattr(self, nm).data_ptr()
        if self.t_k_lm is not None and self.t_v_lm is not None and self.t_filled is not None:
            ptrs["t_k_lm"] = self.t_k_lm.data_ptr()
            ptrs["t_v_lm"] = self.t_v_lm.data_ptr()
            ptrs["t_filled"] = self.t_filled.data_ptr()
        if self.ms_e1 is not None and self.ms_e2 is not None:
            ptrs["ms_e1"] = self.ms_e1.data_ptr()
            ptrs["ms_e2"] = self.ms_e2.data_ptr()
        return ptrs


class _M7DeepStepBucket:
    """Static buffers + captured CUDA Graph or compiled step callable for one `M7DeepStepBucketKey`."""

    def __init__(
        self,
        policy: M7DeepPolicy,
        key: M7DeepStepBucketKey,
        device: torch.device,
        *,
        requested_backend: StepperBackend,
        warmup_steps: int = 3,
        fullgraph: bool = False,
        graph_pool: Optional[Any] = None,
        cuda_api: Optional[Any] = None,
    ) -> None:
        self.policy = policy
        self.key = key
        self.device = torch.device(device)
        self.is_box_v2: bool = policy.cfg.action_space == "box_v2"
        self.ac_enabled: bool = key.autocast_dtype is not None
        self.ac_dtype: torch.dtype = key.autocast_dtype if key.autocast_dtype is not None else key.dtype
        kv_dt = self.ac_dtype if self.ac_enabled else key.dtype

        B, C, M = key.batch_size, key.n_cv, key.n_mv
        in_dt = key.dtype
        dev = self.device

        self.bridge = TensorCursorRingBridgeM7Deep(
            policy, B, C, M, compact_ms=key.compact_ms, device=dev, kv_dtype=kv_dt
        )

        self.in_cv_feat: torch.Tensor = torch.zeros(B, C, policy.cfg.cf_dim, device=dev, dtype=in_dt)
        self.in_mv_feat: torch.Tensor = torch.zeros(B, M, policy.cfg.mf_dim, device=dev, dtype=in_dt)
        self.in_pair_prior: torch.Tensor = torch.zeros(B, C, M, 3, device=dev, dtype=in_dt)
        self.in_cv_mask: torch.Tensor = torch.ones(B, C, device=dev, dtype=in_dt)
        self.in_mv_mask: torch.Tensor = torch.ones(B, M, device=dev, dtype=in_dt)
        self.in_s_sign: torch.Tensor = torch.ones(B, M, device=dev, dtype=in_dt)
        self.in_dual_mv: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.bool)

        self.out_mu_phys: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_log_std_phys: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_a_can: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_a_pub: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.out_delta_box_can: Optional[torch.Tensor] = (
            torch.zeros(B, M, device=dev, dtype=torch.float32) if self.is_box_v2 else None
        )
        self.out_delta_box_pub: Optional[torch.Tensor] = (
            torch.zeros(B, M, device=dev, dtype=torch.float32) if self.is_box_v2 else None
        )

        self.param_ptrs: tuple[int, ...] = tuple(p.data_ptr() for p in policy.parameters())
        self.last_state_view: Optional[M7DeepState] = None
        self.last_state_step: int = -1

        self.effective_backend: str = "eager"
        self.cuda_graph: Optional[Any] = None
        self.fallback_reason: Optional[str] = None
        self._mark_cudagraph_step: bool = False
        self._raw_step_fn = self._build_step_fn()
        self._exec_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None] = self._raw_step_fn

        self._initialize_backend(
            requested_backend=requested_backend,
            warmup_steps=warmup_steps,
            fullgraph=fullgraph,
            graph_pool=graph_pool,
            cuda_api=cuda_api,
        )

    def _build_step_fn(self) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]:
        policy = self.policy
        bridge = self.bridge
        B = bridge.batch_size
        N = bridge.n_nodes
        d_ch = bridge.d_ch
        w_fwd = bridge.w_fwd
        max_lag = bridge.max_lag
        w_rev = bridge.w_rev
        max_rev_lag = bridge.max_rev_lag
        n_temp = bridge.n_temp_layers
        w_temp = bridge.temp_window
        use_compact = self.key.compact_ms
        use_ms = bridge.use_cascaded_ms
        is_box_v2 = self.is_box_v2
        dev_type = self.device.type
        ac_enabled = self.ac_enabled
        ac_dtype = self.ac_dtype
        in_dt = self.key.dtype

        cv_feat = self.in_cv_feat
        mv_feat = self.in_mv_feat
        pair_prior = self.in_pair_prior
        cv_mask = self.in_cv_mask
        mv_mask = self.in_mv_mask
        s_sign = self.in_s_sign
        dual_mv = self.in_dual_mv

        gru_h = bridge.gru_h
        prev_h = bridge.prev_h
        has_prev = bridge.has_prev
        step_meta = bridge.step_meta
        edge_bufs = bridge.edge_bufs()
        t_k_lm = bridge.t_k_lm
        t_v_lm = bridge.t_v_lm
        t_filled = bridge.t_filled
        ms_e1 = bridge.ms_e1
        ms_e2 = bridge.ms_e2

        out_mu = self.out_mu_phys
        out_ls = self.out_log_std_phys
        out_ac = self.out_a_can
        out_ap = self.out_a_pub
        out_dbc = self.out_delta_box_can
        out_dbp = self.out_delta_box_pub

        def _step_core(
            w_ih: torch.Tensor,
            w_hh: torch.Tensor,
            b_ih: torch.Tensor,
            b_hh: torch.Tensor,
        ) -> None:
            with torch.amp.autocast(device_type=dev_type, dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False):
                if use_compact:
                    mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = policy._step_pre_gru_compact_core(
                        cv_feat, mv_feat, pair_prior, cv_mask, mv_mask
                    )
                else:
                    mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = policy._step_pre_gru_core(
                        cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv
                    )

                h0 = gru_h.reshape(B * N, d_ch)
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    h_new = _gru_step_cell_exact(x_gru[:, 0], h0, w_ih, w_hh, b_ih, b_hh)
                g_out = h_new.unsqueeze(1)

                if n_temp > 0:
                    assert t_filled is not None
                    t_filled.add_(1).clamp_max_(w_temp)

                mu_p, ls_p, a_can, a_pub, h, ms1_n, ms2_n = policy._step_post_gru_inplace_impl(
                    g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot,
                    cv_mask, mv_mask, s_sign, dual_mv,
                    prev_h, has_prev, ms_e1, ms_e2, edge_bufs, step_meta, in_dt,
                    t_k_lm, t_v_lm, t_filled,
                    compact_ms=use_compact,
                )

                gru_h.copy_(h_new.reshape(B, N, d_ch))
                prev_h.copy_(h.float())
                has_prev.fill_(True)
                if use_ms:
                    assert ms_e1 is not None and ms_e2 is not None and ms1_n is not None and ms2_n is not None
                    ms_e1.copy_(ms1_n)
                    ms_e2.copy_(ms2_n)

                next_ptr = torch.remainder(step_meta[0] + 1, w_fwd)
                next_filled = (step_meta[1] + 1).clamp_max(max_lag)
                next_rev_ptr = torch.remainder(step_meta[2] + 1, w_rev)
                next_rev_filled = (step_meta[3] + 1).clamp_max(max_rev_lag)
                next_t_ptr = torch.remainder(step_meta[4] + 1, w_temp) if n_temp > 0 else step_meta[4]
                next_step_count = step_meta[5] + 1
                step_meta.copy_(
                    torch.stack((next_ptr, next_filled, next_rev_ptr, next_rev_filled, next_t_ptr, next_step_count))
                )

                out_mu.copy_(mu_p)
                out_ls.copy_(ls_p)
                out_ac.copy_(a_can)
                out_ap.copy_(a_pub)
                if is_box_v2:
                    assert out_dbc is not None and out_dbp is not None
                    db_can = policy._apply_box_v2(a_can)
                    out_dbc.copy_(db_can)
                    out_dbp.copy_(db_can * s_sign.float())

        return _step_core

    def _gru_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.policy.gru
        return g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0

    def _initialize_backend(
        self,
        *,
        requested_backend: StepperBackend,
        warmup_steps: int,
        fullgraph: bool,
        graph_pool: Optional[Any],
        cuda_api: Optional[Any],
    ) -> None:
        is_cuda = (self.device.type == "cuda" and torch.cuda.is_available()) or (cuda_api is not None)
        target = requested_backend
        if target == "auto":
            target = "cudagraph" if is_cuda else "eager"

        if target == "cudagraph":
            if is_cuda:
                try:
                    w_ih, w_hh, b_ih, b_hh = self._gru_weights()
                    self.cuda_graph = capture_cuda_graph_step(
                        lambda: self._raw_step_fn(w_ih, w_hh, b_ih, b_hh),
                        self.bridge,  # type: ignore[arg-type]
                        self.device,
                        warmup_steps=warmup_steps,
                        pool=graph_pool,
                        cuda_api=cuda_api,
                    )
                    self.effective_backend = "cudagraph"
                    return
                except Exception as exc:
                    self.fallback_reason = f"cudagraph capture failed ({type(exc).__name__}: {exc})"
                    try:
                        self.bridge.reset()
                    except Exception:
                        raise exc from None
                    target = "reduce-overhead"
            else:
                self.fallback_reason = f"device={self.device.type} does not support CUDA Graphs"
                target = "eager"

        if target in ("reduce-overhead", "inductor"):
            if self.device.type == "mps":
                self.fallback_reason = "MPS falls back cleanly to eager static-buffer execution"
                self.effective_backend = "eager"
                return
            if hasattr(torch, "compile"):
                try:
                    _configure_m6_dynamo()
                    compile_mode = "reduce-overhead" if target == "reduce-overhead" else "default"
                    if self.device.type == "cuda":
                        if not _has_inductor_triton():
                            self.fallback_reason = "Inductor CUDA requires Triton (unavailable on this host); falling back to eager"
                            self.effective_backend = "eager"
                            return
                        self._exec_fn = torch.compile(
                            self._raw_step_fn,
                            mode=compile_mode,
                            dynamic=False,
                            fullgraph=bool(fullgraph),
                            backend="inductor",
                        )
                        self._mark_cudagraph_step = compile_mode == "reduce-overhead"
                        self.effective_backend = compile_mode
                    else:
                        self._exec_fn = torch.compile(
                            self._raw_step_fn,
                            dynamic=False,
                            fullgraph=bool(fullgraph),
                            backend="aot_eager",
                        )
                        self.effective_backend = "aot_eager"
                    return
                except Exception as exc:
                    self.fallback_reason = f"torch.compile({target}) failed ({type(exc).__name__}: {exc})"
            self.effective_backend = "eager"
            return

        if target == "aot_eager":
            if self.device.type == "mps":
                self.fallback_reason = "MPS falls back cleanly to eager static-buffer execution"
                self.effective_backend = "eager"
                return
            if hasattr(torch, "compile"):
                _configure_m6_dynamo()
                self._exec_fn = torch.compile(
                    self._raw_step_fn,
                    dynamic=False,
                    fullgraph=bool(fullgraph),
                    backend="aot_eager",
                )
                self.effective_backend = "aot_eager"
                return
            self.effective_backend = "eager"
            return

        self.effective_backend = "eager"

    def params_valid(self) -> bool:
        cur = tuple(p.data_ptr() for p in self.policy.parameters())
        return cur == self.param_ptrs

    def run_step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
    ) -> None:
        non_blocking = self.device.type == "cuda"
        if cv_feat.data_ptr() != self.in_cv_feat.data_ptr():
            self.in_cv_feat.copy_(cv_feat, non_blocking=non_blocking)
        if mv_feat.data_ptr() != self.in_mv_feat.data_ptr():
            self.in_mv_feat.copy_(mv_feat, non_blocking=non_blocking)
        if pair_prior.data_ptr() != self.in_pair_prior.data_ptr():
            self.in_pair_prior.copy_(pair_prior, non_blocking=non_blocking)
        if cv_mask.data_ptr() != self.in_cv_mask.data_ptr():
            self.in_cv_mask.copy_(cv_mask, non_blocking=non_blocking)
        if mv_mask.data_ptr() != self.in_mv_mask.data_ptr():
            self.in_mv_mask.copy_(mv_mask, non_blocking=non_blocking)
        if s_sign.data_ptr() != self.in_s_sign.data_ptr():
            self.in_s_sign.copy_(s_sign, non_blocking=non_blocking)
        if dual_mv.data_ptr() != self.in_dual_mv.data_ptr():
            self.in_dual_mv.copy_(dual_mv, non_blocking=non_blocking)

        if self.cuda_graph is not None:
            self.cuda_graph.replay()
        else:
            if self._mark_cudagraph_step and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            w_ih, w_hh, b_ih, b_hh = self._gru_weights()
            self._exec_fn(w_ih, w_hh, b_ih, b_hh)

        self.bridge.advance_shadow_counters()

    def build_output_dict(self, *, clone_outputs: bool, return_state: bool) -> dict[str, Any]:
        fn = (lambda t: t.clone()) if clone_outputs else (lambda t: t)
        out: dict[str, Any] = {
            "mu_phys": fn(self.out_mu_phys),
            "log_std_phys": fn(self.out_log_std_phys),
            "a_can": fn(self.out_a_can),
            "a_pub": fn(self.out_a_pub),
        }
        if self.is_box_v2:
            assert self.out_delta_box_can is not None and self.out_delta_box_pub is not None
            out["delta_box_can"] = fn(self.out_delta_box_can)
            out["delta_box_pub"] = fn(self.out_delta_box_pub)
        if return_state:
            st_view = self.bridge.export_state(clone=False)
            self.last_state_view = st_view
            self.last_state_step = self.bridge._step_count
            out["state"] = st_view
        return out

    def buffer_ptrs(self) -> dict[str, int]:
        ptrs = self.bridge.buffer_ptrs()
        ptrs.update(
            {
                "in_cv_feat": self.in_cv_feat.data_ptr(),
                "in_mv_feat": self.in_mv_feat.data_ptr(),
                "in_pair_prior": self.in_pair_prior.data_ptr(),
                "in_cv_mask": self.in_cv_mask.data_ptr(),
                "in_mv_mask": self.in_mv_mask.data_ptr(),
                "in_s_sign": self.in_s_sign.data_ptr(),
                "in_dual_mv": self.in_dual_mv.data_ptr(),
                "out_mu_phys": self.out_mu_phys.data_ptr(),
                "out_log_std_phys": self.out_log_std_phys.data_ptr(),
                "out_a_can": self.out_a_can.data_ptr(),
                "out_a_pub": self.out_a_pub.data_ptr(),
            }
        )
        if self.out_delta_box_can is not None and self.out_delta_box_pub is not None:
            ptrs["out_delta_box_can"] = self.out_delta_box_can.data_ptr()
            ptrs["out_delta_box_pub"] = self.out_delta_box_pub.data_ptr()
        return ptrs


class CompiledM7DeepStepCache:
    """Bounded LRU cache of static-bucketed `M7DeepPolicy` step executors."""

    def __init__(
        self,
        policy: M7DeepPolicy,
        *,
        max_size: int = 4,
        backend: StepperBackend = "auto",
        warmup_steps: int = 3,
        fullgraph: bool = False,
        share_graph_pool: bool = True,
        graph_pool: Optional[Any] = None,
        cuda_api: Optional[Any] = None,
    ) -> None:
        if int(max_size) < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self.policy = policy
        self.max_size: int = int(max_size)
        self.backend: StepperBackend = backend
        self.warmup_steps: int = max(1, int(warmup_steps))
        self.fullgraph: bool = bool(fullgraph)
        self.share_graph_pool: bool = bool(share_graph_pool)
        self._cuda_api = cuda_api
        self._graph_pool: Optional[Any] = graph_pool
        self._cache: OrderedDict[M7DeepStepBucketKey, _M7DeepStepBucket] = OrderedDict()

        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.captures: int = 0
        self.fallbacks: int = 0

    def _resolve_graph_pool(self, device: torch.device) -> Optional[Any]:
        if not self.share_graph_pool:
            return None
        api = torch.cuda if self._cuda_api is None else self._cuda_api
        if self._graph_pool is None and hasattr(api, "graph_pool_handle"):
            if self._cuda_api is not None or (device.type == "cuda" and torch.cuda.is_available()):
                self._graph_pool = api.graph_pool_handle()
        return self._graph_pool

    def get_or_create(self, key: M7DeepStepBucketKey, device: torch.device) -> _M7DeepStepBucket:
        entry = self._cache.get(key)
        if entry is not None and entry.device == device:
            self.hits += 1
            self._cache.move_to_end(key)
            return entry

        if entry is not None:
            _release_bucket_graphs((entry,), entry.device, self._cuda_api)
            del self._cache[key]

        self.misses += 1
        if len(self._cache) >= self.max_size:
            n_evict = len(self._cache) - self.max_size + 1
            to_evict = [v for _, v in list(self._cache.items())[:n_evict]]
            _release_bucket_graphs(to_evict, device, self._cuda_api)
            del to_evict
            for _ in range(n_evict):
                self._cache.popitem(last=False)
                self.evictions += 1

        entry = _M7DeepStepBucket(
            self.policy,
            key,
            device,
            requested_backend=self.backend,
            warmup_steps=self.warmup_steps,
            fullgraph=self.fullgraph,
            graph_pool=self._resolve_graph_pool(device),
            cuda_api=self._cuda_api,
        )
        if entry.effective_backend == "cudagraph":
            self.captures += 1
        if entry.fallback_reason is not None:
            self.fallbacks += 1
        self._cache[key] = entry
        return entry

    def get(self, key: M7DeepStepBucketKey) -> Optional[_M7DeepStepBucket]:
        return self._cache.get(key)

    def invalidate(self, key: Optional[M7DeepStepBucketKey] = None) -> None:
        if key is None:
            _release_bucket_graphs(tuple(self._cache.values()), None, self._cuda_api)
            self._cache.clear()
        else:
            entry = self._cache.get(key)
            if entry is not None:
                _release_bucket_graphs((entry,), entry.device, self._cuda_api)
                del self._cache[key]

    def validate_params_or_invalidate(self, key: Optional[M7DeepStepBucketKey] = None) -> bool:
        if key is not None:
            entry = self._cache.get(key)
            if entry is not None and not entry.params_valid():
                _release_bucket_graphs((entry,), entry.device, self._cuda_api)
                del self._cache[key]
                return False
            return True
        stale = [k for k, v in self._cache.items() if not v.params_valid()]
        if stale:
            _release_bucket_graphs(tuple(self._cache[k] for k in stale), None, self._cuda_api)
            for k in stale:
                del self._cache[k]
        return len(stale) == 0

    def stats(self) -> StepCacheStats:
        return StepCacheStats(
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            captures=self.captures,
            fallbacks=self.fallbacks,
            size=len(self._cache),
            max_size=self.max_size,
            keys=tuple(self._cache.keys()),  # type: ignore[arg-type]
            backends={k: v.effective_backend for k, v in self._cache.items()},  # type: ignore[misc]
        )


class CUDAGraphM7DeepStepper:
    """Zero-sync CUDA-Graph / compiled rollout stepper for `M7DeepPolicy`.

    Captures the entire single-tick `M7DeepPolicy.step()` (embed + exact FP32 `gru_cell` +
    `CascadedMSVelocityEMA` + `BiCausalNormEdgePipe` + all `DeepCoupledGraphBlock`s with
    interleaved 1D-RoPE temporal attention + `MidEdgeRefiner` + `TwoIterLatentReadout` +
    in-place state & GPU tensor-cursor updates) into a single `torch.cuda.CUDAGraph` with
    exact `< 1e-5` FP32 / `< 1e-2` BF16 parity and zero `.item()` syncs.
    """

    def __init__(
        self,
        policy: M7DeepPolicy,
        *,
        max_cache_size: int = 4,
        backend: StepperBackend = "auto",
        warmup_steps: int = 3,
        fullgraph: bool = False,
        autocast_dtype: Optional[torch.dtype] = None,
        share_graph_pool: bool = True,
        graph_pool: Optional[Any] = None,
        cuda_api: Optional[Any] = None,
    ) -> None:
        if not isinstance(policy, M7DeepPolicy):
            raise TypeError(f"CUDAGraphM7DeepStepper requires M7DeepPolicy, got {type(policy).__name__}")
        self.policy = policy
        self.autocast_dtype: Optional[torch.dtype] = autocast_dtype
        self.cache = CompiledM7DeepStepCache(
            policy,
            max_size=max_cache_size,
            backend=backend,
            warmup_steps=warmup_steps,
            fullgraph=fullgraph,
            share_graph_pool=share_graph_pool,
            graph_pool=graph_pool,
            cuda_api=cuda_api,
        )
        self._active_key: Optional[M7DeepStepBucketKey] = None

    @property
    def active_bucket_key(self) -> Optional[M7DeepStepBucketKey]:
        return self._active_key

    def make_key(
        self,
        batch_size: int,
        n_cv: int,
        n_mv: int,
        *,
        compact_ms: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> M7DeepStepBucketKey:
        if self.autocast_dtype is not None:
            ac_dt: Optional[torch.dtype] = self.autocast_dtype
        else:
            ac_en, cur_dt = _current_autocast_state(device)
            ac_dt = cur_dt if ac_en else None
        return M7DeepStepBucketKey(
            batch_size=int(batch_size),
            n_cv=int(n_cv),
            n_mv=int(n_mv),
            compact_ms=bool(compact_ms),
            dtype=dtype,
            use_temporal=bool(self.policy.cfg.use_temporal and self.policy.cfg.n_temp_layers > 0),
            use_cascaded_ms=bool(self.policy.ms_ema is not None),
            autocast_dtype=ac_dt,
            edge_prior_mode=str(getattr(self.policy.cfg, "edge_prior_mode", "soft_or")),
        )

    def reset(self, bucket_key: Optional[M7DeepStepBucketKey] = None) -> None:
        if bucket_key is not None:
            if not self.cache.validate_params_or_invalidate(bucket_key):
                return
            entry = self.cache.get(bucket_key)
            if entry is not None:
                entry.bridge.reset()
                entry.last_state_view = None
                entry.last_state_step = -1
            return
        self.cache.validate_params_or_invalidate(None)
        for entry in self.cache._cache.values():
            entry.bridge.reset()
            entry.last_state_view = None
            entry.last_state_step = -1

    def reset_rows(self, mask: torch.Tensor, bucket_key: Optional[M7DeepStepBucketKey] = None) -> None:
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            return
        entry = self.cache.get(key)
        if entry is not None:
            entry.bridge.reset_rows(mask)
            entry.last_state_view = None
            entry.last_state_step = -1

    def load_state(self, state: M7DeepState, bucket_key: Optional[M7DeepStepBucketKey] = None) -> None:
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            raise RuntimeError("No active bucket key; call step() or pass bucket_key explicitly.")
        self.cache.validate_params_or_invalidate(key)
        entry = self.cache.get(key)
        if entry is None:
            raise KeyError(f"Bucket key {key} is not currently cached.")
        entry.bridge.load_state(state)
        entry.last_state_view = None
        entry.last_state_step = -1

    def export_state(self, bucket_key: Optional[M7DeepStepBucketKey] = None, *, clone: bool = True) -> M7DeepState:
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            raise RuntimeError("No active bucket key; call step() first or pass bucket_key explicitly.")
        entry = self.cache.get(key)
        if entry is None:
            raise KeyError(f"Bucket key {key} is not currently cached.")
        return entry.bridge.export_state(clone=clone)

    def buffer_ptrs(self, bucket_key: Optional[M7DeepStepBucketKey] = None) -> dict[str, int]:
        key = bucket_key if bucket_key is not None else self._active_key
        if key is None:
            return {}
        entry = self.cache.get(key)
        return entry.buffer_ptrs() if entry is not None else {}

    def cache_info(self) -> StepCacheStats:
        return self.cache.stats()

    def invalidate_cache(self, bucket_key: Optional[M7DeepStepBucketKey] = None) -> None:
        self.cache.invalidate(bucket_key)
        if bucket_key is None or bucket_key == self._active_key:
            self._active_key = None

    @torch.no_grad()
    def step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        state: Any = _UNSET,
        *,
        compact_ms: bool = False,
        inplace_state: bool = True,
        reset_mask: Optional[torch.Tensor] = None,
        return_state: bool = True,
        clone_outputs: bool = True,
    ) -> dict[str, Any]:
        """Execute one zero-sync single-tick step matching `M7DeepPolicy.step(..., inplace_state=True)`."""
        _ = inplace_state
        B, C, _ = cv_feat.shape
        M = mv_feat.shape[1]
        dev = cv_feat.device
        dt = cv_feat.dtype
        # Match native BF16 shadow weights directly inside static input buffers (fused cast-on-copy, 0 temp allocs)
        if self.policy.cv_proj.weight.dtype == torch.bfloat16 and dt == torch.float32:
            dt = torch.bfloat16

        ext_state: Optional[M7DeepState] = None
        is_single_slot = bool(getattr(self.policy.cfg, "single_slot_mv", False))
        if is_single_slot:
            eff_compact = True
            if state is not _UNSET and state is not None:
                if not isinstance(state, M7DeepState):
                    raise TypeError(f"Expected M7DeepState or None, got {type(state).__name__}")
                st_ms = state.ms_slots
                if st_ms != M:
                    raise ValueError(
                        f"CUDAGraphM7DeepStepper(single_slot_mv=True) requires state slot count Ms == M ({M}), got {st_ms}"
                    )
                ext_state = state
        elif state is _UNSET or state is None:
            eff_compact = bool(compact_ms)
        else:
            if not isinstance(state, M7DeepState):
                raise TypeError(f"Expected M7DeepState or None, got {type(state).__name__}")
            st_ms = state.ms_slots
            if st_ms == 2 * M:
                eff_compact = False
                ext_state = state
            elif st_ms == M:
                if compact_ms:
                    eff_compact = True
                    ext_state = state
                else:
                    ext_state = self.policy._expand_compact_state_to_dual(state, C, M, s_sign)
                    eff_compact = False
            else:
                raise ValueError(
                    f"M7DeepState slot count {st_ms} incompatible with M={M} (expected {M} or {2 * M})"
                )

        key = self.make_key(B, C, M, compact_ms=eff_compact, dtype=dt, device=dev)
        entry = self.cache.get_or_create(key, dev)
        self._active_key = key

        if state is None:
            entry.bridge.reset()
            entry.last_state_view = None
            entry.last_state_step = -1
        elif ext_state is not None:
            if not (ext_state is entry.last_state_view and ext_state.step_count == entry.last_state_step):
                entry.bridge.load_state(ext_state)
                entry.last_state_view = None
                entry.last_state_step = -1

        if reset_mask is not None:
            entry.bridge.reset_rows(reset_mask)
            entry.last_state_view = None
            entry.last_state_step = -1

        entry.run_step(cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv)
        return entry.build_output_dict(clone_outputs=clone_outputs, return_state=return_state)

    @torch.no_grad()
    def step_into(
        self,
        frame_buffer: "PreallocatedRolloutFrameBuffer",
        tick_idx: int,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        *,
        compact_ms: bool = False,
        reset_mask: Optional[torch.Tensor] = None,
        record_inputs: bool = True,
        output_keys: Optional[Sequence[str]] = None,
    ) -> dict[str, torch.Tensor]:
        out = self.step(
            cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv,
            compact_ms=compact_ms,
            reset_mask=reset_mask,
            return_state=False,
            clone_outputs=False,
        )
        if record_inputs:
            for nm, val in (
                ("cv_feat", cv_feat),
                ("mv_feat", mv_feat),
                ("pair_prior", pair_prior),
                ("cv_mask", cv_mask),
                ("mv_mask", mv_mask),
                ("s_sign", s_sign),
                ("dual_mv", dual_mv),
            ):
                if frame_buffer.has_field(nm):
                    frame_buffer.write(nm, tick_idx, val)
        keys_to_write = output_keys if output_keys is not None else tuple(out.keys())
        for nm in keys_to_write:
            if nm in out and frame_buffer.has_field(nm):
                frame_buffer.write(nm, tick_idx, out[nm])
        return out


# ==============================================================================
# 3. Zero-Sync Teacher Stepper for `AIOM2Net` (`ZeroSyncAIOM2Stepper`)
# ==============================================================================
class ZeroSyncAIOM2Stepper:
    """Zero-sync rollout stepper wrapping `AIOM2Net` (OmniPlan teacher).

    Eliminates the 2 per-tick `.item()` GPU-CPU syncs in `AIOM2Net._forward_step_backbone`
    (`bool(dual_mv.any().item())` and canonical sign-flip check) by hoisting `use_dual` once per
    episode and passing explicit `force_dual=True` or `known_no_dual=True` on every tick.
    Optionally compiles `AIOM2Net` step modules with `reduce-overhead` / `aot_eager` / `default`
    while preserving exact `< 1e-5` FP32 parity against eager `AIOM2Net.forward_step`.
    """

    def __init__(
        self,
        net: AIOM2Net,
        *,
        device: Optional[Union[str, torch.device]] = None,
        amp: bool = False,
        autocast_dtype: torch.dtype = torch.bfloat16,
        compile_backend: Optional[Literal["inductor", "aot_eager"]] = None,
        compile_mode: str = "reduce-overhead",
    ) -> None:
        if not isinstance(net, AIOM2Net):
            raise TypeError(f"ZeroSyncAIOM2Stepper requires AIOM2Net, got {type(net).__name__}")
        self.net = net
        self.device: torch.device = (
            torch.device(device) if device is not None else next(net.parameters()).device
        )
        self.amp: bool = bool(amp) and self.device.type in ("cuda", "cpu")
        self.autocast_dtype: torch.dtype = autocast_dtype
        self._state: Optional[PolicyStateM2] = None
        self._use_dual: Optional[bool] = None
        self._step_count: int = 0
        self._compiled_attached: bool = False

        if compile_backend is not None and self.device.type != "mps":
            eff_backend = compile_backend
            if eff_backend == "inductor" and self.device.type != "cuda":
                eff_backend = "aot_eager"
            eff_mode = compile_mode if eff_backend == "inductor" else "default"
            self.net.compile_modules(seq=False, step=True, step_mode=eff_mode, backend=eff_backend)
            self._compiled_attached = True

    def reset(self, *, use_dual: Optional[bool] = None) -> None:
        """Reset recurrent teacher state and optionally fix `use_dual` for the upcoming episode."""
        self._state = None
        self._use_dual = bool(use_dual) if use_dual is not None else None
        self._step_count = 0

    @property
    def state(self) -> Optional[PolicyStateM2]:
        return self._state

    def set_state(self, state: Optional[PolicyStateM2], *, use_dual: Optional[bool] = None) -> None:
        self._state = state
        if use_dual is not None:
            self._use_dual = bool(use_dual)

    @torch.no_grad()
    def step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        dual_mv: Optional[torch.Tensor] = None,
        canonical_sign: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        use_dual: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Run one zero-sync `AIOM2Net` teacher tick and return `mu`, `a_can`, `a_pub`, `state`."""
        if use_dual is not None:
            eff_dual = bool(use_dual)
        elif self._use_dual is not None:
            eff_dual = self._use_dual
        else:
            # Safe zero-sync default when caller did not hoist `use_dual` at episode start:
            # use physical dual slots whenever `dual_mv` is supplied, else single slots.
            eff_dual = dual_mv is not None
            self._use_dual = eff_dual

        force_dual = eff_dual
        known_no_dual = not eff_dual
        dev_type = cv_feat.device.type
        ac_en = self.amp and dev_type in ("cuda", "cpu")

        with torch.amp.autocast(device_type=dev_type, dtype=self.autocast_dtype, enabled=ac_en):
            mu, log_std, h_cv, h_mv, z_pair, next_state = self.net.forward_step(
                cv_feat,
                mv_feat,
                pairing,
                cv_mask,
                mv_mask,
                self._state,
                dual_mv=dual_mv,
                pair_is_signed=pair_is_signed,
                canonical_sign=canonical_sign,
                force_dual=force_dual,
                known_no_dual=known_no_dual,
            )
        self._state = next_state
        self._step_count += 1
        a_can = torch.tanh(mu.float()) * mv_mask.float()
        a_pub = a_can * canonical_sign.float() if canonical_sign is not None else a_can
        return {
            "mu": mu,
            "log_std": log_std,
            "h_cv": h_cv,
            "h_mv": h_mv,
            "z_pair": z_pair,
            "a_can": a_can,
            "a_pub": a_pub,
            "state": next_state,
        }


# ==============================================================================
# 4. Preallocated Rollout Frame Buffer (`PreallocatedRolloutFrameBuffer`)
# ==============================================================================
class PreallocatedRolloutFrameBuffer:
    """Preallocated `(T, B, ...)` rollout trajectory buffer eliminating per-tick list/stack allocations.

    Allocates contiguous `(max_steps, batch_size, *trailing_shape)` tensors ONCE before the rollout
    loop and writes tick `k` via in-place `buf[k].copy_(x)` (single coalesced contiguous write).
    Reading back via `get(name, time_dim=0)` (time-major `(T, B, ...)`) or `get(name, time_dim=1)`
    (batch-major `(B, T, ...)`, matching `torch.stack(frames, dim=1)`) is bit-for-bit identical
    (`0.000e+00`) to stacking Python frame lists while eliminating 2,880+ allocations and the
    `torch.stack` peak-memory spike.
    """

    def __init__(
        self,
        max_steps: int,
        batch_size: int,
        specs: Mapping[str, tuple[Sequence[int], torch.dtype]],
        *,
        device: Union[str, torch.device] = "cpu",
        pin_memory: bool = False,
    ) -> None:
        if int(max_steps) < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.max_steps: int = int(max_steps)
        self.batch_size: int = int(batch_size)
        self.device: torch.device = torch.device(device)
        self._pin_memory: bool = bool(pin_memory) and (self.device.type == "cpu") and torch.cuda.is_available()
        self._non_blocking: bool = self.device.type == "cuda"
        self._buffers: dict[str, torch.Tensor] = {}
        self._cursor: int = 0
        self._written_len: int = 0

        for name, (trail_shape, dt) in specs.items():
            self.register(name, trail_shape, dt)

    @classmethod
    def for_m6_rollout(
        cls,
        max_steps: int,
        batch_size: int,
        n_cv: int,
        n_mv: int,
        *,
        cf_dim: int = CF_M6,
        mf_dim: int = MF_M6_V2,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        include_outputs: bool = False,
        include_training_masks: bool = True,
        include_aux: bool = False,
        extra_specs: Optional[Mapping[str, tuple[Sequence[int], torch.dtype]]] = None,
    ) -> "PreallocatedRolloutFrameBuffer":
        """Create a preallocated buffer covering the standard M.6 Phase 1 / Phase 2 rollout schema."""
        C, M = int(n_cv), int(n_mv)
        specs: dict[str, tuple[Sequence[int], torch.dtype]] = {
            "cv_feat": ((C, int(cf_dim)), dtype),
            "mv_feat": ((M, int(mf_dim)), dtype),
            "pair_prior": ((C, M, 3), dtype),
            "cv_mask": ((C,), dtype),
            "mv_mask": ((M,), dtype),
            "s_sign": ((M,), dtype),
            "dual_mv": ((M,), torch.bool),
        }
        if include_outputs:
            specs.update(
                {
                    "mu_phys": ((M,), torch.float32),
                    "log_std_phys": ((M,), torch.float32),
                    "a_can": ((M,), torch.float32),
                    "a_pub": ((M,), torch.float32),
                }
            )
        if include_training_masks:
            specs.update(
                {
                    "oracle_a_can": ((M,), torch.float32),
                    "auth_mask": ((M,), torch.bool),
                    "alive": ((), torch.bool),
                    "cost": ((), torch.float32),
                }
            )
        if include_aux:
            specs.update(
                {
                    "keff": ((C, M), torch.float32),
                    "dead_norm": ((C, M), torch.float32),
                    "sprof": ((C, M, 4), torch.float32),
                    "is_rhp": ((C, M), torch.float32),
                    "is_frozen": ((C,), torch.float32),
                    "err_true": ((C,), torch.float32),
                    "in_flight_eff": ((C,), torch.float32),
                    "dist_eff": ((C,), torch.float32),
                    "is_stuck": ((M,), torch.float32),
                }
            )
        if extra_specs:
            for k, v in extra_specs.items():
                specs[k] = v
        return cls(max_steps, batch_size, specs, device=device)

    def register(self, name: str, trailing_shape: Sequence[int], dtype: torch.dtype) -> None:
        """Allocate a new `(max_steps, batch_size, *trailing_shape)` buffer."""
        shape = (self.max_steps, self.batch_size, *(int(d) for d in trailing_shape))
        buf = torch.empty(shape, device=self.device, dtype=dtype)
        if self._pin_memory:
            buf = buf.pin_memory()
        self._buffers[str(name)] = buf

    def has_field(self, name: str) -> bool:
        return name in self._buffers

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(self._buffers.keys())

    @property
    def length(self) -> int:
        return self._written_len

    def reset(self) -> None:
        """Reset write cursor to 0 while reusing all preallocated GPU storage (ZERO reallocation)."""
        self._cursor = 0
        self._written_len = 0

    def write(self, name: str, tick_idx: int, value: torch.Tensor) -> None:
        """Write single-tick tensor `(B, *trail)` into `buf[tick_idx]` in-place (zero allocation)."""
        k = int(tick_idx)
        if k < 0 or k >= self.max_steps:
            raise IndexError(f"tick_idx={k} out of bounds for max_steps={self.max_steps}")
        buf = self._buffers[name]
        buf[k].copy_(value, non_blocking=self._non_blocking)
        if k + 1 > self._written_len:
            self._written_len = k + 1

    def write_broadcast(self, name: str, tick_idx: int, value: torch.Tensor) -> None:
        """Write a pre-fork `(B_base, *trail)` tensor broadcast into `(B_base * R, *trail)` without `repeat_interleave`."""
        k = int(tick_idx)
        if k < 0 or k >= self.max_steps:
            raise IndexError(f"tick_idx={k} out of bounds for max_steps={self.max_steps}")
        buf = self._buffers[name]
        b_src = int(value.shape[0])
        if b_src == self.batch_size:
            buf[k].copy_(value, non_blocking=self._non_blocking)
        else:
            if self.batch_size % b_src != 0:
                raise ValueError(
                    f"Cannot broadcast batch {b_src} into preallocated batch_size={self.batch_size} for {name!r}"
                )
            rep = self.batch_size // b_src
            trail = buf.shape[2:]
            buf[k].view(b_src, rep, *trail).copy_(value.unsqueeze(1), non_blocking=self._non_blocking)
        if k + 1 > self._written_len:
            self._written_len = k + 1

    def record(self, tick_idx: int, frames: Mapping[str, torch.Tensor], *, allow_broadcast: bool = False) -> None:
        """Write all key-value frames for `tick_idx` in-place (zero allocation, zero `.item()` sync)."""
        for name, val in frames.items():
            if allow_broadcast:
                self.write_broadcast(name, tick_idx, val)
            else:
                self.write(name, tick_idx, val)

    def append(self, frames: Mapping[str, torch.Tensor], *, allow_broadcast: bool = False) -> int:
        """Write frames at the current internal cursor and advance it by 1."""
        k = self._cursor
        self.record(k, frames, allow_broadcast=allow_broadcast)
        self._cursor = k + 1
        return k

    def get(
        self,
        name: str,
        *,
        time_dim: int = 0,
        length: Optional[int] = None,
        contiguous: bool = False,
    ) -> torch.Tensor:
        """Return recorded frames for `name`: `(T, B, ...)` (`time_dim=0`) or `(B, T, ...)` (`time_dim=1`)."""
        t_eff = self._written_len if length is None else int(length)
        out = self._buffers[name][:t_eff]
        if time_dim == 0:
            return out.contiguous() if contiguous else out
        if time_dim == 1:
            out_bt = out.transpose(0, 1)
            return out_bt.contiguous() if contiguous else out_bt
        raise ValueError(f"Unsupported time_dim={time_dim}; expected 0 or 1")

    def as_dict(
        self,
        *,
        time_dim: int = 0,
        length: Optional[int] = None,
        contiguous: bool = False,
        keys: Optional[Sequence[str]] = None,
    ) -> dict[str, torch.Tensor]:
        use_keys = self._buffers.keys() if keys is None else keys
        return {k: self.get(k, time_dim=time_dim, length=length, contiguous=contiguous) for k in use_keys}

    def gather_rows(
        self,
        row_idx: torch.Tensor,
        *,
        time_dim: int = 1,
        length: Optional[int] = None,
        to_cpu: bool = False,
        pin_cpu: bool = False,
        half_keys: Sequence[str] = (),
        keys: Optional[Sequence[str]] = None,
    ) -> dict[str, torch.Tensor]:
        """Gather selected batch rows (e.g. Best-of-3 winners) directly without intermediate `torch.stack`."""
        half_set = set(half_keys)
        use_keys = self._buffers.keys() if keys is None else keys
        t_eff = self._written_len if length is None else int(length)
        idx = row_idx.to(device=self.device, dtype=torch.long)
        out: dict[str, torch.Tensor] = {}
        for k in use_keys:
            sl = self._buffers[k][:t_eff].index_select(1, idx)
            if time_dim == 1:
                sl = sl.transpose(0, 1).contiguous()
            if k in half_set:
                sl = sl.half()
            if to_cpu:
                sl = sl.detach().cpu()
                if pin_cpu and torch.cuda.is_available():
                    sl = sl.pin_memory()
            out[k] = sl
        return out

    def buffer_ptrs(self) -> dict[str, int]:
        """Return `data_ptr()` for every preallocated tensor (proves zero reallocation across rollouts)."""
        return {k: v.data_ptr() for k, v in self._buffers.items()}


# ==============================================================================
# 5. Zero-Sync Vectorized In-Place Feature Packer (`FusedObsFeaturePacker`)
# ==============================================================================
def _pack_clean_v2_kernel(
    y: torch.Tensor,
    tgt: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    tol: torch.Tensor,
    cv_mask: torch.Tensor,
    is_trk: torch.Tensor,
    is_zon: torch.Tensor,
    is_dv: torch.Tensor,
    known_f: torch.Tensor,
    age_steps: torch.Tensor,
    prio: torch.Tensor,
    prev_y_in: torch.Tensor,
    prev_tgt_in: torch.Tensor,
    u: torch.Tensor,
    u_lo: torch.Tensor,
    u_hi: torch.Tensor,
    prev_u_in: torch.Tensor,
    prev_du_req_box: torch.Tensor,
    mv_mask: torch.Tensor,
    gain_sign: torch.Tensor,
    wp_dir_known_raw: torch.Tensor,
    pairing: torch.Tensor,
    pair_sign: torch.Tensor,
    u_ach: torch.Tensor,
    ak_raw: torch.Tensor,
    same_dim_raw: torch.Tensor,
    sp_rb_known_raw: torch.Tensor,
    mv_sat_raw: torch.Tensor,
    mv_conf_raw: torch.Tensor,
    lim_conf_raw: torch.Tensor,
    write_auth_raw: torch.Tensor,
    issue_elig_raw: torch.Tensor,
    win_open_raw: torch.Tensor,
    slew_pos_raw: torch.Tensor,
    du_cmd: torch.Tensor,
    du_real: torch.Tensor,
    slew_nom_eff: torch.Tensor,
    du_cmd_valid_raw: torch.Tensor,
    du_real_valid_raw: torch.Tensor,
    tr_prev_y: torch.Tensor,
    tr_prev_tgt: torch.Tensor,
    tr_prev_u: torch.Tensor,
    tr_has_prev: torch.Tensor,
    tr_prev_ach: torch.Tensor,
    tr_has_prev_ach: torch.Tensor,
    tr_stale: torch.Tensor,
    out_cv_feat: torch.Tensor,
    out_mv_feat: torch.Tensor,
    out_pair_prior: torch.Tensor,
    out_cv_mask: torch.Tensor,
    out_mv_mask: torch.Tensor,
    out_s_sign: torch.Tensor,
    out_dual_mv: torch.Tensor,
    flags: tuple[bool, ...],
) -> None:
    """Pure-tensor fused `clean_v2` obs -> (24-D CV, 20-D MV, 3-D pair_prior) in-place kernel."""
    (
        has_cv_prev,
        has_cv_prev_tgt,
        has_mv_prev_pos,
        has_wp_dir_known,
        has_pair_sign,
        has_wp,
        has_ach,
        has_ak,
        has_same_dim,
        has_sp_rb_known,
        use_sp_rb_same_dim,
        has_sat,
        has_conf,
        has_lim_conf,
        has_write_auth,
        has_issue_elig,
        has_win_open,
        has_slew_pos,
        has_cmd_real,
        has_du_cmd_valid,
        has_du_real_valid,
    ) = flags

    work_dt = y.dtype
    out_dt = out_cv_feat.dtype
    known_b = known_f > 0.5
    mv_on = mv_mask > 0.5
    hp_col = tr_has_prev[:, None]

    prev_y = prev_y_in if has_cv_prev else torch.where(hp_col, tr_prev_y, y)
    prev_tgt = prev_tgt_in if has_cv_prev_tgt else torch.where(hp_col, tr_prev_tgt, tgt)
    prev_u = prev_u_in if has_mv_prev_pos else torch.where(hp_col, tr_prev_u, u)

    tol_c = tol.clamp_min(1e-12)
    w_cv = torch.maximum((hi - lo).clamp_min(0.0), tol_c)

    width = (u_hi - u_lo).clamp_min(0.0)
    open_box = width > 1e-9
    open_box_f = open_box.to(work_dt)
    w_mv = torch.where(open_box, width, torch.ones_like(width))

    dir_known_b = ((wp_dir_known_raw > 0.5) & (gain_sign.abs() > 0.5)) if has_wp_dir_known else (gain_sign.abs() > 0.5)
    s_sign = torch.where(dir_known_b & (gain_sign < -0.5), -torch.ones_like(gain_sign), torch.ones_like(gain_sign))
    edge_m = cv_mask[:, :, None] * mv_mask[:, None, :]
    if has_pair_sign:
        ps_clean = pair_sign.clamp(-1.0, 1.0) * edge_m
        pair_clean = ps_clean * s_sign[:, None, :]
        pub_deg = ps_clean.abs().sum(dim=-1)
        sign_can = (dir_known_b | (ps_clean.abs().amax(dim=-2) > 0.5)).to(work_dt)
    else:
        pair_raw = pairing * edge_m
        pair_clean = pair_raw * dir_known_b.to(work_dt)[:, None, :] * edge_m
        pub_deg = pair_raw.abs().sum(dim=-1)
        sign_can = dir_known_b.to(work_dt)
    pair_known = (pair_clean.abs() > 0.5).to(work_dt) * edge_m
    has_prior = ((pair_clean.abs() > 0.5) | ((pairing.abs() * edge_m) > 0.5)).to(work_dt) * edge_m
    dual_mv = (~dir_known_b) & mv_on

    # 24-D CV features written directly into preallocated output buffer
    zero_cv = torch.zeros_like(y)
    is_flat = (((y - prev_y).abs() < 1e-7 * tol_c) & known_b & (age_steps < 0.5)).to(work_dt)
    has_pub_pair = (pub_deg > 0.5).to(work_dt)
    log_n_mv_pub = torch.log1p(pub_deg)
    y_in_zone = ((y >= lo) & (y <= hi) & (is_zon > 0.5) & known_b).to(work_dt)
    cv_packed = (
        torch.stack(
            (
                symlog(torch.where(known_b, (y - tgt) / w_cv, zero_cv)),
                symlog(torch.where(known_b, (y - prev_y) / w_cv, zero_cv)),
                symlog(torch.where(known_b, (y - tgt) / tol_c, zero_cv)),
                symlog(torch.where(known_b, (y - prev_y) / tol_c, zero_cv)),
                symlog(torch.where(known_b, F.relu(lo - y) / tol_c, zero_cv)),
                symlog(torch.where(known_b, F.relu(y - hi) / tol_c, zero_cv)),
                symlog(torch.where(known_b, F.relu(y - lo) / tol_c, zero_cv)),
                symlog(torch.where(known_b, F.relu(hi - y) / tol_c, zero_cv)),
                symlog((lo - tgt) / w_cv),
                symlog((hi - tgt) / w_cv),
                symlog((tgt - prev_tgt) / tol_c),
                symlog((tgt - prev_tgt) / w_cv),
                torch.log((w_cv / tol_c).clamp(1.0, 2000.0)),
                is_trk,
                is_zon,
                is_dv,
                symlog(prio),
                known_b.to(work_dt),
                torch.log1p(age_steps.clamp_min(0.0)),
                cv_mask,
                is_flat,
                has_pub_pair,
                log_n_mv_pub,
                y_in_zone,
            ),
            dim=-1,
        )
        * cv_mask[..., None]
    )

    # 20-D MV features
    u_can = (((2.0 * (u - u_lo) / w_mv - 1.0) * open_box_f) * s_sign).clamp(-4.0, 4.0)
    du_box = ((u - prev_u) / w_mv) * open_box_f
    du_box_can = symlog(du_box * 16.0 * s_sign) * open_box_f
    du_req_box_can = symlog(prev_du_req_box * 16.0 * s_sign) * open_box_f
    act_slip_box_can = symlog((prev_du_req_box - du_box) * 16.0 * s_sign) * open_box_f
    head_lo_box = torch.where(s_sign < 0.0, (u_hi - u) / w_mv, (u - u_lo) / w_mv).clamp(0.0, 2.0) * open_box_f
    head_hi_box = torch.where(s_sign < 0.0, (u - u_lo) / w_mv, (u_hi - u) / w_mv).clamp(0.0, 2.0) * open_box_f
    log_head_lo_box = torch.log1p(head_lo_box * 16.0)
    log_head_hi_box = torch.log1p(head_hi_box * 16.0)

    if has_ak:
        ak_b = (ak_raw > 0.5) & mv_on
    else:
        ak_b = mv_on if has_ach else torch.zeros_like(mv_on)
    if has_same_dim:
        same_dim_b = same_dim_raw > 0.5
        if use_sp_rb_same_dim and has_wp and has_sp_rb_known:
            same_dim_b = same_dim_b | (sp_rb_known_raw > 0.5)
        ak_same_b = ak_b & same_dim_b
    else:
        ak_same_b = ak_b
    mv_ach_same_dim_ch = ak_same_b.to(work_dt)

    if has_ach:
        ak_same_f = ak_same_b.to(work_dt)
        u_ach_gap_box = symlog(((u - u_ach) / w_mv) * 16.0 * s_sign) * ak_same_f * open_box_f
        has_prev_ach_b = tr_has_prev_ach & hp_col
        u_ach_du_box = (
            symlog(((u_ach - tr_prev_ach) / w_mv) * 16.0 * s_sign)
            * ak_same_f
            * open_box_f
            * has_prev_ach_b.to(work_dt)
        )
        next_prev_ach = torch.where(ak_same_b, u_ach, torch.zeros_like(u))
        next_has_prev_ach = ak_same_b
    else:
        u_ach_gap_box = torch.zeros_like(u_can)
        u_ach_du_box = torch.zeros_like(u_can)
        next_prev_ach = torch.zeros_like(u)
        next_has_prev_ach = torch.zeros_like(mv_on)

    if has_sat:
        mv_sat_can = mv_sat_raw.clamp(-1.0, 1.0) * s_sign * (ak_b.to(work_dt) if has_ak else mv_mask)
    else:
        mv_sat_can = torch.zeros_like(u_can)

    mv_conf_can = ((mv_conf_raw > 0.5).to(work_dt) * mv_mask) if has_conf else mv_mask
    has_write_point_ch = mv_mask if has_wp else torch.zeros_like(mv_mask)

    auth_b = mv_on & open_box
    if has_lim_conf:
        auth_b = auth_b & (lim_conf_raw <= 0.5)
    if has_write_auth:
        auth_b = auth_b & (write_auth_raw > 0.5)
    if has_issue_elig:
        auth_b = auth_b & (issue_elig_raw > 0.5)
    elif has_win_open:
        auth_b = auth_b & (win_open_raw > 0.5)
    if has_slew_pos:
        auth_b = auth_b & (slew_pos_raw > 0.0)
    mv_write_auth_ch = auth_b.to(work_dt)

    is_stale = torch.zeros_like(mv_on)
    if has_conf:
        is_stale = is_stale | (mv_conf_raw <= 0.5)
    if has_win_open:
        is_stale = is_stale | (win_open_raw <= 0.5)
    if has_wp and has_ak:
        is_stale = is_stale | (ak_raw <= 0.5)
    is_stale = is_stale & mv_on
    prev_stale = torch.where(hp_col, tr_stale, torch.zeros_like(tr_stale))
    next_stale = torch.where(is_stale, prev_stale + 1.0, torch.zeros_like(prev_stale)) * mv_mask
    readback_stale_age = torch.log1p(next_stale)

    if has_cmd_real:
        cmd_valid_b = mv_on & (slew_nom_eff > 0.0)
        if has_du_cmd_valid:
            cmd_valid_b = cmd_valid_b & (du_cmd_valid_raw > 0.5)
        if has_du_real_valid:
            cmd_valid_b = cmd_valid_b & (du_real_valid_raw > 0.5)
        cmd_vs_real_box_can = (
            symlog((du_cmd - du_real) * (slew_nom_eff / w_mv) * 16.0 * s_sign)
            * cmd_valid_b.to(work_dt)
            * open_box_f
        )
    else:
        cmd_vs_real_box_can = torch.zeros_like(u_can)

    mv_packed = (
        torch.stack(
            (
                u_can,
                du_box_can,
                du_req_box_can,
                act_slip_box_can,
                head_lo_box,
                head_hi_box,
                log_head_lo_box,
                log_head_hi_box,
                sign_can,
                mv_mask,
                u_ach_gap_box,
                u_ach_du_box,
                mv_sat_can,
                mv_conf_can,
                has_write_point_ch,
                mv_write_auth_ch,
                mv_ach_same_dim_ch,
                readback_stale_age,
                open_box_f,
                cmd_vs_real_box_can,
            ),
            dim=-1,
        )
        * mv_mask[..., None]
    )

    # Write outputs into preallocated contiguous scratch buffers
    out_cv_feat.copy_(cv_packed.to(out_dt))
    out_mv_feat.copy_(mv_packed.to(out_dt))
    out_pair_prior[..., 0].copy_(pair_clean.to(out_dt))
    out_pair_prior[..., 1].copy_(pair_known.to(out_dt))
    out_pair_prior[..., 2].copy_(has_prior.to(out_dt))
    out_cv_mask.copy_(cv_mask.to(out_dt))
    out_mv_mask.copy_(mv_mask.to(out_dt))
    out_s_sign.copy_(s_sign.to(out_dt))
    out_dual_mv.copy_(dual_mv)

    # Update causal tracker buffers IN-PLACE
    prev_y_carry = torch.where(hp_col, tr_prev_y, y)
    tr_prev_y.copy_(torch.where(known_b, y, prev_y_carry))
    tr_prev_tgt.copy_(tgt)
    tr_prev_u.copy_(u)
    tr_has_prev.fill_(True)
    tr_prev_ach.copy_(next_prev_ach)
    tr_has_prev_ach.copy_(next_has_prev_ach)
    tr_stale.copy_(next_stale)


class FusedObsFeaturePacker:
    """Zero-sync, preallocated scratch-buffer vectorized obs-to-feature packer.

    Replaces repeated per-tick `_to_tensor` / `.to(device)` / `.float()` / `torch.stack` /
    `M6ObsTracker` allocations with preallocated contiguous output, staging, and in-place
    causal tracker scratch buffers.

    Supports:
      - `obs_version="clean_v2"`: 24-D CV + 20-D MV + 3-D `pair_prior` (exact match to
        `extract_m6_clean_v2_step_features`, optional fused `torch.compile` kernel).
      - `obs_version="m2_legacy"`: 24-D CV + 16-D MV + 3-D `pair_prior` (exact match to
        `extract_m6_step_features(..., obs_version="m2_legacy")`).
      - `obs_version="m2_teacher"`: 24-D CV + 12-D MV + `pair_clean` (exact match to
        `encode_public_obs_m2_dual(..., mv_dim=12)` for `AIOM2Net` teacher rollouts).
    """

    def __init__(
        self,
        batch_size: int,
        n_cv: int,
        n_mv: int,
        *,
        obs_version: PackerObsVersion = "clean_v2",
        action_space: Literal["slew_v1", "box_v2"] = "box_v2",
        units: Literal["normalized", "physical"] = "normalized",
        use_nominal_slew: bool = True,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        compile_pack: bool = False,
        compile_backend: Literal["inductor", "aot_eager"] = "inductor",
    ) -> None:
        ov = str(obs_version).strip()
        if ov not in ("clean_v2", "clean_v3", "m2_legacy", "m2_teacher"):
            raise ValueError(f"Unsupported obs_version={obs_version!r}")
        u_mode = str(units).strip().lower()
        if u_mode not in ("normalized", "physical"):
            raise ValueError(f"Unsupported units={units!r}")
        self.batch_size: int = int(batch_size)
        self.n_cv: int = int(n_cv)
        self.n_mv: int = int(n_mv)
        self.obs_version: PackerObsVersion = ov  # type: ignore[assignment]
        self.action_space: str = str(action_space)
        self.units: str = u_mode
        self.use_nominal_slew: bool = bool(use_nominal_slew)
        self.device: torch.device = torch.device(device)
        self.dtype: torch.dtype = dtype
        self.work_dtype: torch.dtype = torch.float64 if u_mode == "physical" else dtype
        self.cf_dim: int = CF_M6 if ov != "m2_teacher" else CF_M2
        self.mf_dim: int = MF_M6_V2 if ov in ("clean_v2", "clean_v3") else (MF_M6 if ov == "m2_legacy" else MF_M2)
        self._non_blocking: bool = self.device.type == "cuda"

        B, C, M = self.batch_size, self.n_cv, self.n_mv
        dev, out_dt, w_dt = self.device, self.dtype, self.work_dtype

        # Preallocated contiguous output scratch buffers
        self.cv_feat: torch.Tensor = torch.zeros(B, C, self.cf_dim, device=dev, dtype=out_dt)
        self.mv_feat: torch.Tensor = torch.zeros(B, M, self.mf_dim, device=dev, dtype=out_dt)
        self.pair_prior: torch.Tensor = torch.zeros(B, C, M, 3, device=dev, dtype=out_dt)
        self.pair_clean: torch.Tensor = torch.zeros(B, C, M, device=dev, dtype=out_dt)
        self.cv_mask: torch.Tensor = torch.zeros(B, C, device=dev, dtype=out_dt)
        self.mv_mask: torch.Tensor = torch.zeros(B, M, device=dev, dtype=out_dt)
        self.s_sign: torch.Tensor = torch.ones(B, M, device=dev, dtype=out_dt)
        self.dual_mv: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.bool)

        # Preallocated in-place causal tracker scratch buffers
        self.tr_prev_y: torch.Tensor = torch.zeros(B, C, device=dev, dtype=w_dt)
        self.tr_prev_tgt: torch.Tensor = torch.zeros(B, C, device=dev, dtype=w_dt)
        self.tr_prev_u: torch.Tensor = torch.zeros(B, M, device=dev, dtype=w_dt)
        self.tr_prev_act: torch.Tensor = torch.zeros(B, M, device=dev, dtype=w_dt)
        self.tr_has_prev: torch.Tensor = torch.zeros(B, device=dev, dtype=torch.bool)
        self.tr_prev_du_req_box: torch.Tensor = torch.zeros(B, M, device=dev, dtype=w_dt)
        self._has_du_req_box: bool = False
        self.tr_prev_ach: torch.Tensor = torch.zeros(B, M, device=dev, dtype=w_dt)
        self.tr_has_prev_ach: torch.Tensor = torch.zeros(B, M, device=dev, dtype=torch.bool)
        self.tr_stale: torch.Tensor = torch.zeros(B, M, device=dev, dtype=w_dt)

        # Preallocated staging scratch buffers & zero sentinels (eliminates per-tick `.to(dev, w_dt)` allocs!)
        self._zeros_bc: torch.Tensor = torch.zeros(B, C, device=dev, dtype=w_dt)
        self._zeros_bm: torch.Tensor = torch.zeros(B, M, device=dev, dtype=w_dt)
        self._zeros_bcm: torch.Tensor = torch.zeros(B, C, M, device=dev, dtype=w_dt)
        self._stage_cv: dict[str, torch.Tensor] = {}
        self._stage_mv: dict[str, torch.Tensor] = {}
        self._stage_cm: dict[str, torch.Tensor] = {}

        # Optional compiled clean_v2 kernel (reuses 1 compiled kernel per obs-key presence signature)
        self._compile_pack: bool = bool(compile_pack) and (self.device.type != "mps") and hasattr(torch, "compile")
        self._compile_backend: str = (
            "aot_eager" if (compile_backend == "inductor" and self.device.type != "cuda") else str(compile_backend)
        )
        self._compiled_clean_v2: Optional[Callable[..., None]] = None
        if self._compile_pack and self.obs_version in ("clean_v2", "clean_v3"):
            _configure_m6_dynamo()
            kw: dict[str, Any] = {"dynamic": False, "backend": self._compile_backend}
            if self._compile_backend == "inductor":
                kw["mode"] = "default"
            self._compiled_clean_v2 = torch.compile(_pack_clean_v2_kernel, **kw)

    def reset(self) -> None:
        """Reset causal tracker buffers in-place (preserves all `data_ptr()` addresses)."""
        self.tr_prev_y.zero_()
        self.tr_prev_tgt.zero_()
        self.tr_prev_u.zero_()
        self.tr_prev_act.zero_()
        self.tr_has_prev.zero_()
        self.tr_prev_du_req_box.zero_()
        self._has_du_req_box = False
        self.tr_prev_ach.zero_()
        self.tr_has_prev_ach.zero_()
        self.tr_stale.zero_()

    def reset_rows(self, mask: torch.Tensor) -> None:
        """Reset causal tracker rows where `mask` is True in-place (ZERO `.item()` sync)."""
        rm = (mask.to(device=self.device) > 0.5) if mask.dtype != torch.bool else mask.to(device=self.device)
        rm = rm.reshape(self.batch_size)
        rm2 = rm[:, None]
        self.tr_prev_y.masked_fill_(rm2, 0.0)
        self.tr_prev_tgt.masked_fill_(rm2, 0.0)
        self.tr_prev_u.masked_fill_(rm2, 0.0)
        self.tr_prev_act.masked_fill_(rm2, 0.0)
        self.tr_has_prev.masked_fill_(rm, False)
        self.tr_prev_du_req_box.masked_fill_(rm2, 0.0)
        self.tr_prev_ach.masked_fill_(rm2, 0.0)
        self.tr_has_prev_ach.masked_fill_(rm2, False)
        self.tr_stale.masked_fill_(rm2, 0.0)

    def update_prev_action(
        self,
        prev_act: torch.Tensor,
        *,
        prev_du_req_box: Optional[torch.Tensor] = None,
    ) -> None:
        """Record the executed previous action into preallocated tracker buffers in-place."""
        pa = prev_act.detach()
        if pa.ndim == 1 and self.batch_size == 1:
            pa = pa.unsqueeze(0)
        self.tr_prev_act.copy_(pa, non_blocking=self._non_blocking)
        if prev_du_req_box is not None:
            dr = prev_du_req_box.detach()
            if dr.ndim == 1 and self.batch_size == 1:
                dr = dr.unsqueeze(0)
            self.tr_prev_du_req_box.copy_(dr, non_blocking=self._non_blocking)
            self._has_du_req_box = True

    def load_tracker(self, tracker: Optional[M6ObsTracker]) -> None:
        """Load an external `M6ObsTracker` into preallocated scratch buffers in-place."""
        if tracker is None:
            self.reset()
            return
        nb = self._non_blocking
        self.tr_prev_y.copy_(tracker.prev_y, non_blocking=nb)
        self.tr_prev_tgt.copy_(tracker.prev_tgt, non_blocking=nb)
        self.tr_prev_u.copy_(tracker.prev_u, non_blocking=nb)
        self.tr_prev_act.copy_(tracker.prev_act, non_blocking=nb)
        self.tr_has_prev.copy_(tracker.has_prev, non_blocking=nb)
        if tracker.prev_du_req_box is not None:
            self.tr_prev_du_req_box.copy_(tracker.prev_du_req_box, non_blocking=nb)
            self._has_du_req_box = True
        else:
            self.tr_prev_du_req_box.zero_()
            self._has_du_req_box = False
        if tracker.prev_ach is not None:
            self.tr_prev_ach.copy_(tracker.prev_ach, non_blocking=nb)
        else:
            self.tr_prev_ach.zero_()
        if tracker.has_prev_ach is not None:
            self.tr_has_prev_ach.copy_(tracker.has_prev_ach, non_blocking=nb)
        else:
            self.tr_has_prev_ach.zero_()
        if tracker.readback_stale_steps is not None:
            self.tr_stale.copy_(tracker.readback_stale_steps, non_blocking=nb)
        else:
            self.tr_stale.zero_()

    def export_tracker(self, *, clone: bool = True) -> M6ObsTracker:
        """Export current causal tracker state as a standard `M6ObsTracker`."""
        fn = (lambda t: t.detach().clone()) if clone else (lambda t: t.detach())
        if self.obs_version in ("clean_v2", "clean_v3"):
            return M6ObsTracker(
                prev_y=fn(self.tr_prev_y),
                prev_tgt=fn(self.tr_prev_tgt),
                prev_u=fn(self.tr_prev_u),
                prev_act=fn(self.tr_prev_act),
                has_prev=fn(self.tr_has_prev),
                prev_du_req_box=fn(self.tr_prev_du_req_box) if self._has_du_req_box else None,
                prev_ach=fn(self.tr_prev_ach),
                has_prev_ach=fn(self.tr_has_prev_ach),
                readback_stale_steps=fn(self.tr_stale),
            )
        return M6ObsTracker(
            prev_y=fn(self.tr_prev_y).to(self.dtype),
            prev_tgt=fn(self.tr_prev_tgt).to(self.dtype),
            prev_u=fn(self.tr_prev_u).to(self.dtype),
            prev_act=fn(self.tr_prev_act).to(self.dtype),
            has_prev=fn(self.tr_has_prev),
        )

    def buffer_ptrs(self) -> dict[str, int]:
        """Return `data_ptr()` map of all preallocated output & tracker scratch buffers."""
        return {
            "cv_feat": self.cv_feat.data_ptr(),
            "mv_feat": self.mv_feat.data_ptr(),
            "pair_prior": self.pair_prior.data_ptr(),
            "pair_clean": self.pair_clean.data_ptr(),
            "cv_mask": self.cv_mask.data_ptr(),
            "mv_mask": self.mv_mask.data_ptr(),
            "s_sign": self.s_sign.data_ptr(),
            "dual_mv": self.dual_mv.data_ptr(),
            "tr_prev_y": self.tr_prev_y.data_ptr(),
            "tr_prev_tgt": self.tr_prev_tgt.data_ptr(),
            "tr_prev_u": self.tr_prev_u.data_ptr(),
            "tr_prev_act": self.tr_prev_act.data_ptr(),
            "tr_has_prev": self.tr_has_prev.data_ptr(),
            "tr_prev_du_req_box": self.tr_prev_du_req_box.data_ptr(),
            "tr_prev_ach": self.tr_prev_ach.data_ptr(),
            "tr_has_prev_ach": self.tr_has_prev_ach.data_ptr(),
            "tr_stale": self.tr_stale.data_ptr(),
        }

    def _stage_tensor(
        self,
        pool: dict[str, torch.Tensor],
        key: str,
        val: Any,
        target_shape: tuple[int, ...],
        unbatched: bool,
    ) -> torch.Tensor:
        """Stage an incoming obs entry to `(device, work_dtype, target_shape)` with zero new allocation on hot path."""
        if isinstance(val, torch.Tensor):
            t = val.unsqueeze(0) if (unbatched and val.ndim == len(target_shape) - 1) else val
            if (
                t.device == self.device
                and t.dtype == self.work_dtype
                and tuple(t.shape) == target_shape
                and ((not self._compile_pack) or t.is_contiguous())
            ):
                return t
            buf = pool.get(key)
            if buf is None:
                buf = torch.empty(target_shape, device=self.device, dtype=self.work_dtype)
                pool[key] = buf
            buf.copy_(t, non_blocking=self._non_blocking)
            return buf
        t_raw = torch.as_tensor(val, dtype=self.work_dtype)
        if unbatched and t_raw.ndim == len(target_shape) - 1:
            t_raw = t_raw.unsqueeze(0)
        buf = pool.get(key)
        if buf is None:
            buf = torch.empty(target_shape, device=self.device, dtype=self.work_dtype)
            pool[key] = buf
        buf.copy_(t_raw, non_blocking=self._non_blocking)
        return buf

    def _stage_cv_opt(self, obs: Mapping[str, Any], key: str, unbatched: bool) -> tuple[torch.Tensor, bool]:
        val = obs.get(key)
        if val is None:
            return self._zeros_bc, False
        return self._stage_tensor(self._stage_cv, key, val, (self.batch_size, self.n_cv), unbatched), True

    def _stage_mv_opt(self, obs: Mapping[str, Any], key: str, unbatched: bool) -> tuple[torch.Tensor, bool]:
        val = obs.get(key)
        if val is None:
            return self._zeros_bm, False
        return self._stage_tensor(self._stage_mv, key, val, (self.batch_size, self.n_mv), unbatched), True

    def _stage_cm_opt(self, obs: Mapping[str, Any], key: str, unbatched: bool) -> tuple[torch.Tensor, bool]:
        val = obs.get(key)
        if val is None:
            return self._zeros_bcm, False
        return self._stage_tensor(
            self._stage_cm, key, val, (self.batch_size, self.n_cv, self.n_mv), unbatched
        ), True

    def _resolve_dt_cv(self, obs: Mapping[str, Any], unbatched: bool) -> torch.Tensor:
        dt_val = obs["dt"]
        if isinstance(dt_val, torch.Tensor):
            dt_t = dt_val.to(device=self.device, dtype=self.work_dtype, non_blocking=self._non_blocking)
        else:
            dt_t = torch.as_tensor(dt_val, device=self.device, dtype=self.work_dtype)
        if unbatched and dt_t.ndim == 0:
            dt_t = dt_t.reshape(1)
        while dt_t.ndim < 2:
            dt_t = dt_t.unsqueeze(-1)
        return dt_t.expand(self.batch_size, self.n_cv).clamp_min(1e-6)

    def _pack_clean_v2(self, obs: Mapping[str, Any], unbatched: bool) -> None:
        bc = (self.batch_size, self.n_cv)
        bm = (self.batch_size, self.n_mv)
        bcm = (self.batch_size, self.n_cv, self.n_mv)

        y = self._stage_tensor(self._stage_cv, "cv_value", obs["cv_value"], bc, unbatched)
        tgt = self._stage_tensor(self._stage_cv, "cv_target", obs["cv_target"], bc, unbatched)
        lo = self._stage_tensor(self._stage_cv, "cv_lo", obs["cv_lo"], bc, unbatched)
        hi = self._stage_tensor(self._stage_cv, "cv_hi", obs["cv_hi"], bc, unbatched)
        if obs.get("cv_tol") is not None:
            tol = self._stage_tensor(self._stage_cv, "cv_tol", obs["cv_tol"], bc, unbatched)
        else:
            tol = (hi - lo).clamp_min(1e-12)
        cv_mask = self._stage_tensor(self._stage_cv, "cv_mask", obs["cv_mask"], bc, unbatched)
        is_trk = self._stage_tensor(self._stage_cv, "cv_is_tracked", obs["cv_is_tracked"], bc, unbatched)
        is_zon = self._stage_tensor(self._stage_cv, "cv_is_zone", obs["cv_is_zone"], bc, unbatched)
        is_dv = self._stage_tensor(self._stage_cv, "cv_is_dv", obs["cv_is_dv"], bc, unbatched)
        known_f = self._stage_tensor(self._stage_cv, "cv_known", obs["cv_known"], bc, unbatched)
        age = self._stage_tensor(self._stage_cv, "cv_age", obs["cv_age"], bc, unbatched)
        prio = self._stage_tensor(self._stage_cv, "cv_priority", obs["cv_priority"], bc, unbatched)
        age_steps = age if self.units == "normalized" else (age / self._resolve_dt_cv(obs, unbatched))

        prev_y_in, has_cv_prev = self._stage_cv_opt(obs, "cv_prev", unbatched)
        prev_tgt_in, has_cv_prev_tgt = self._stage_cv_opt(obs, "cv_prev_target", unbatched)

        has_wp = all(obs.get(k) is not None for k in ("mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi"))
        u = self._stage_tensor(self._stage_mv, "u", obs["mv_write_point_pos" if has_wp else "mv_pos"], bm, unbatched)
        u_lo = self._stage_tensor(self._stage_mv, "u_lo", obs["mv_write_point_lo" if has_wp else "mv_lo"], bm, unbatched)
        u_hi = self._stage_tensor(self._stage_mv, "u_hi", obs["mv_write_point_hi" if has_wp else "mv_hi"], bm, unbatched)

        if has_wp and obs.get("mv_write_point_prev_pos") is not None:
            prev_u_in = self._stage_tensor(self._stage_mv, "prev_u", obs["mv_write_point_prev_pos"], bm, unbatched)
            has_mv_prev_pos = True
        elif (not has_wp) and obs.get("mv_prev_pos") is not None:
            prev_u_in = self._stage_tensor(self._stage_mv, "prev_u", obs["mv_prev_pos"], bm, unbatched)
            has_mv_prev_pos = True
        else:
            prev_u_in = self._zeros_bm
            has_mv_prev_pos = False

        if self._has_du_req_box:
            prev_du_req_box = torch.where(self.tr_has_prev[:, None], self.tr_prev_du_req_box, self._zeros_bm)
        elif self.action_space != "box_v2":
            pa = torch.where(self.tr_has_prev[:, None], self.tr_prev_act, self._zeros_bm)
            prev_du_req_box = slew_action_to_box_v2(
                pa, obs, use_nominal_slew=self.use_nominal_slew, device=self.device, dtype=self.work_dtype
            )
        else:
            prev_du_req_box = self._zeros_bm

        mv_mask = self._stage_tensor(self._stage_mv, "mv_mask", obs["mv_mask"], bm, unbatched)
        gain_sign = self._stage_tensor(self._stage_mv, "gain_sign", obs["gain_sign"], bm, unbatched)
        wp_dir_known_raw, has_wp_dir_known = self._stage_mv_opt(obs, "mv_wp_dir_known", unbatched)
        pairing = self._stage_tensor(self._stage_cm, "pairing", obs["pairing"], bcm, unbatched)
        pair_sign, has_pair_sign = self._stage_cm_opt(obs, "pair_sign", unbatched)

        ach_key = "mv_write_point_achieved" if (has_wp and obs.get("mv_write_point_achieved") is not None) else "mv_achieved"
        u_ach, has_ach = self._stage_mv_opt(obs, ach_key, unbatched)
        ak_raw, has_ak = self._stage_mv_opt(obs, "mv_ach_known", unbatched)
        same_dim_raw, has_same_dim = self._stage_mv_opt(obs, "mv_ach_same_dim", unbatched)
        sp_rb_known_raw, has_sp_rb_known = self._stage_mv_opt(obs, "mv_sp_readback_known", unbatched)
        mv_sat_raw, has_sat = self._stage_mv_opt(obs, "mv_sat", unbatched)
        mv_conf_raw, has_conf = self._stage_mv_opt(obs, "mv_confirmed", unbatched)
        lim_conf_raw, has_lim_conf = self._stage_mv_opt(obs, "mv_lim_conflict", unbatched)
        write_auth_raw, has_write_auth = self._stage_mv_opt(obs, "mv_write_auth", unbatched)
        issue_elig_raw, has_issue_elig = self._stage_mv_opt(obs, "mv_issue_eligible", unbatched)
        win_open_raw, has_win_open = self._stage_mv_opt(obs, "mv_write_window_open", unbatched)

        slew_pos_key = (
            "mv_write_point_slew"
            if (has_wp and obs.get("mv_write_point_slew") is not None)
            else (
                "mv_write_point_slew_nom"
                if (has_wp and obs.get("mv_write_point_slew_nom") is not None)
                else "mv_slew"
            )
        )
        slew_pos_raw, has_slew_pos = self._stage_mv_opt(obs, slew_pos_key, unbatched)

        has_cmd_real = (obs.get("mv_du_cmd") is not None) and (obs.get("mv_du_real") is not None)
        if has_cmd_real:
            du_cmd = self._stage_tensor(self._stage_mv, "mv_du_cmd", obs["mv_du_cmd"], bm, unbatched)
            du_real = self._stage_tensor(self._stage_mv, "mv_du_real", obs["mv_du_real"], bm, unbatched)
            if has_wp and obs.get("mv_write_point_slew_nom") is not None:
                slew_nom_eff = self._stage_tensor(self._stage_mv, "slew_nom_eff", obs["mv_write_point_slew_nom"], bm, unbatched)
            elif obs.get("mv_prev_slew_nom") is not None:
                slew_nom_eff = self._stage_tensor(self._stage_mv, "slew_nom_eff", obs["mv_prev_slew_nom"], bm, unbatched)
            elif obs.get("mv_slew_nom") is not None:
                slew_nom_eff = self._stage_tensor(self._stage_mv, "slew_nom_eff", obs["mv_slew_nom"], bm, unbatched)
            elif obs.get("mv_slew") is not None:
                slew_nom_eff = self._stage_tensor(self._stage_mv, "slew_nom_eff", obs["mv_slew"], bm, unbatched)
            else:
                slew_nom_eff = self._zeros_bm
            du_cmd_valid_raw, has_du_cmd_valid = self._stage_mv_opt(obs, "mv_du_cmd_valid", unbatched)
            du_real_valid_raw, has_du_real_valid = self._stage_mv_opt(obs, "mv_du_real_valid", unbatched)
        else:
            du_cmd = self._zeros_bm
            du_real = self._zeros_bm
            slew_nom_eff = self._zeros_bm
            du_cmd_valid_raw = self._zeros_bm
            du_real_valid_raw = self._zeros_bm
            has_du_cmd_valid = False
            has_du_real_valid = False

        flags = (
            has_cv_prev,
            has_cv_prev_tgt,
            has_mv_prev_pos,
            has_wp_dir_known,
            has_pair_sign,
            has_wp,
            has_ach,
            has_ak,
            has_same_dim,
            has_sp_rb_known,
            self.obs_version == "clean_v3",
            has_sat,
            has_conf,
            has_lim_conf,
            has_write_auth,
            has_issue_elig,
            has_win_open,
            has_slew_pos,
            has_cmd_real,
            has_du_cmd_valid,
            has_du_real_valid,
        )
        kernel = self._compiled_clean_v2 if self._compiled_clean_v2 is not None else _pack_clean_v2_kernel
        kernel(
            y, tgt, lo, hi, tol, cv_mask, is_trk, is_zon, is_dv, known_f, age_steps, prio,
            prev_y_in, prev_tgt_in, u, u_lo, u_hi, prev_u_in, prev_du_req_box,
            mv_mask, gain_sign, wp_dir_known_raw, pairing, pair_sign, u_ach, ak_raw, same_dim_raw, sp_rb_known_raw,
            mv_sat_raw, mv_conf_raw, lim_conf_raw, write_auth_raw, issue_elig_raw,
            win_open_raw, slew_pos_raw, du_cmd, du_real, slew_nom_eff,
            du_cmd_valid_raw, du_real_valid_raw,
            self.tr_prev_y, self.tr_prev_tgt, self.tr_prev_u, self.tr_has_prev,
            self.tr_prev_ach, self.tr_has_prev_ach, self.tr_stale,
            self.cv_feat, self.mv_feat, self.pair_prior,
            self.cv_mask, self.mv_mask, self.s_sign, self.dual_mv,
            flags,
        )
        # Matches extract_m6_clean_v2_step_features: prev_act resets to 0 and prev_du_req_box to None until updated
        self.tr_prev_act.zero_()
        self._has_du_req_box = False

    def _pack_m2_family(
        self,
        obs: Mapping[str, Any],
        unbatched: bool,
        *,
        prev_act_override: Optional[torch.Tensor] = None,
    ) -> bool:
        """Vectorized preallocated scratch packer for `m2_legacy` (16-D MV) and `m2_teacher` (12-D MV)."""
        is_legacy = self.obs_version == "m2_legacy"
        bc = (self.batch_size, self.n_cv)
        bm = (self.batch_size, self.n_mv)
        bcm = (self.batch_size, self.n_cv, self.n_mv)
        w_dt = self.work_dtype
        out_dt = self.dtype

        y = self._stage_tensor(self._stage_cv, "cv_value", obs["cv_value"], bc, unbatched)
        tgt = self._stage_tensor(self._stage_cv, "cv_target", obs["cv_target"], bc, unbatched)
        lo = self._stage_tensor(self._stage_cv, "cv_lo", obs["cv_lo"], bc, unbatched)
        hi = self._stage_tensor(self._stage_cv, "cv_hi", obs["cv_hi"], bc, unbatched)
        band = self._stage_tensor(self._stage_cv, "cv_band", obs["cv_band"], bc, unbatched).clamp_min(1e-12)
        tol = (
            self._stage_tensor(self._stage_cv, "cv_tol", obs["cv_tol"], bc, unbatched).clamp_min(1e-12)
            if ("cv_tol" in obs and obs["cv_tol"] is not None)
            else band
        )
        cv_mask = self._stage_tensor(self._stage_cv, "cv_mask", obs["cv_mask"], bc, unbatched)
        is_trk = self._stage_tensor(self._stage_cv, "cv_is_tracked", obs["cv_is_tracked"], bc, unbatched)
        is_zon = self._stage_tensor(self._stage_cv, "cv_is_zone", obs["cv_is_zone"], bc, unbatched)
        is_dv = self._stage_tensor(self._stage_cv, "cv_is_dv", obs["cv_is_dv"], bc, unbatched)
        known_f = self._stage_tensor(self._stage_cv, "cv_known", obs["cv_known"], bc, unbatched)
        known_b = known_f > 0.5
        age = self._stage_tensor(self._stage_cv, "cv_age", obs["cv_age"], bc, unbatched)
        prio = self._stage_tensor(self._stage_cv, "cv_priority", obs["cv_priority"], bc, unbatched)
        dt_cv = self._resolve_dt_cv(obs, unbatched)
        age_steps = age if self.units == "normalized" else (age / dt_cv)

        hp_col = self.tr_has_prev[:, None]
        if obs.get("cv_prev") is not None:
            prev_y = self._stage_tensor(self._stage_cv, "cv_prev", obs["cv_prev"], bc, unbatched)
        else:
            prev_y = torch.where(hp_col, self.tr_prev_y, y)
        if obs.get("cv_prev_target") is not None:
            prev_tgt = self._stage_tensor(self._stage_cv, "cv_prev_target", obs["cv_prev_target"], bc, unbatched)
        else:
            prev_tgt = torch.where(hp_col, self.tr_prev_tgt, tgt)

        has_wp4 = is_legacy and all(
            obs.get(k) is not None
            for k in ("mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi", "mv_write_point_slew_nom")
        )
        u = self._stage_tensor(self._stage_mv, "u", obs["mv_write_point_pos" if has_wp4 else "mv_pos"], bm, unbatched)
        u_lo = self._stage_tensor(self._stage_mv, "u_lo", obs["mv_write_point_lo" if has_wp4 else "mv_lo"], bm, unbatched)
        u_hi = self._stage_tensor(self._stage_mv, "u_hi", obs["mv_write_point_hi" if has_wp4 else "mv_hi"], bm, unbatched)
        if has_wp4:
            slew_src = obs["mv_write_point_slew"] if obs.get("mv_write_point_slew") is not None else obs["mv_write_point_slew_nom"]
            slew_nom_src: Any = obs["mv_write_point_slew_nom"]
        else:
            slew_src = obs["mv_slew"]
            slew_nom_src = obs.get("mv_slew_nom")
        slew = self._stage_tensor(self._stage_mv, "mv_slew", slew_src, bm, unbatched)

        if has_wp4 and obs.get("mv_write_point_prev_pos") is not None:
            prev_u = self._stage_tensor(self._stage_mv, "mv_prev_pos", obs["mv_write_point_prev_pos"], bm, unbatched)
        elif obs.get("mv_prev_pos") is not None:
            prev_u = self._stage_tensor(self._stage_mv, "mv_prev_pos", obs["mv_prev_pos"], bm, unbatched)
        else:
            prev_u = torch.where(hp_col, self.tr_prev_u, u)

        mv_mask = self._stage_tensor(self._stage_mv, "mv_mask", obs["mv_mask"], bm, unbatched)
        gain_sign = self._stage_tensor(self._stage_mv, "gain_sign", obs["gain_sign"], bm, unbatched)
        wp_dir_known_raw, has_wp_dir_known = self._stage_mv_opt(obs, "mv_wp_dir_known", unbatched)
        pairing = self._stage_tensor(self._stage_cm, "pairing", obs["pairing"], bcm, unbatched)
        pair_sign, pair_is_signed = self._stage_cm_opt(obs, "pair_sign", unbatched)

        dir_known_b = ((wp_dir_known_raw > 0.5) & (gain_sign.abs() > 0.5)) if has_wp_dir_known else (gain_sign.abs() > 0.5)
        s_sign = torch.where(dir_known_b & (gain_sign < -0.5), -torch.ones_like(gain_sign), torch.ones_like(gain_sign))
        edge_m = cv_mask[:, :, None] * mv_mask[:, None, :]
        if pair_is_signed:
            ps_clean = pair_sign.clamp(-1.0, 1.0) * edge_m
            pair_raw = ps_clean * s_sign[:, None, :]
            sign_can = (dir_known_b | (ps_clean.abs().amax(dim=-2) > 0.5)).to(w_dt)
        else:
            pair_raw = pairing * edge_m
            sign_can = dir_known_b.to(w_dt)

        zero_cv = self._zeros_bc
        stiff = (band / tol).clamp(1.0, 200.0)
        is_flat = (((y - prev_y).abs() < 1e-7 * band) & known_b & (age_steps < 0.5)).to(w_dt)
        pub_deg = pair_raw.abs().sum(dim=-1)
        has_pub_pair = (pub_deg > 0.5).to(w_dt)
        log_n_mv_pub = torch.log1p(pub_deg)
        y_in_zone = ((y >= lo) & (y <= hi) & (is_zon > 0.5) & known_b).to(w_dt)

        cv_packed = (
            torch.stack(
                (
                    symlog(torch.where(known_b, (y - tgt) / band, zero_cv)),
                    symlog(torch.where(known_b, (y - prev_y) / band, zero_cv)),
                    symlog(torch.where(known_b, (y - tgt) / tol, zero_cv)),
                    symlog(torch.where(known_b, (y - prev_y) / tol, zero_cv)),
                    symlog(torch.where(known_b, F.relu(lo - y) / tol, zero_cv)),
                    symlog(torch.where(known_b, F.relu(y - hi) / tol, zero_cv)),
                    symlog(torch.where(known_b, F.relu(y - lo) / tol, zero_cv)),
                    symlog(torch.where(known_b, F.relu(hi - y) / tol, zero_cv)),
                    symlog((lo - tgt) / band),
                    symlog((hi - tgt) / band),
                    symlog((tgt - prev_tgt) / band),
                    torch.log(stiff),
                    is_trk,
                    is_zon,
                    is_dv,
                    symlog(prio),
                    known_b.to(w_dt),
                    torch.log1p(age_steps.clamp_min(0.0)),
                    torch.log1p(dt_cv.clamp_min(0.0)) / 10.0,
                    cv_mask,
                    is_flat,
                    has_pub_pair,
                    log_n_mv_pub,
                    y_in_zone,
                ),
                dim=-1,
            )
            * cv_mask[..., None]
        )

        width = (u_hi - u_lo).clamp_min(0.0)
        scale_hint = (
            self._stage_tensor(self._stage_mv, "mv_slew_nom", slew_nom_src, bm, unbatched)
            if slew_nom_src is not None
            else slew
        )
        span = torch.maximum(width, (scale_hint / 64.0).clamp_min(1e-9))
        radius = width / span
        slew_obs = _obs_for_mv_slew(obs) if has_wp4 else obs
        slew_act, slew_act_ok = resolve_mv_unit_slew(
            slew_obs, use_nominal_slew=self.use_nominal_slew, device=self.device, dtype=w_dt
        )
        if unbatched and slew_act.ndim == 1:
            slew_act = slew_act.unsqueeze(0)
            slew_act_ok = slew_act_ok.unsqueeze(0)
        if self.use_nominal_slew and obs.get("mv_prev_slew_nom") is not None:
            slew_req = self._stage_tensor(self._stage_mv, "mv_prev_slew_nom", obs["mv_prev_slew_nom"], bm, unbatched).clamp_min(1e-9)
        else:
            slew_req = slew_act

        u_can = (2.0 * (u - u_lo) / span - radius) * s_sign
        du_can = (2.0 * (u - prev_u) / span) * s_sign
        slew_norm = 2.0 * torch.minimum(slew, width) / span
        if prev_act_override is not None:
            pa = prev_act_override.to(device=self.device, dtype=w_dt, non_blocking=self._non_blocking)
            if unbatched and pa.ndim == 1:
                pa = pa.unsqueeze(0)
            pa_can = pa * s_sign
        else:
            pa_can = torch.where(hp_col, self.tr_prev_act, self._zeros_bm) * s_sign

        head_lo = (radius + u_can).clamp(0.0, 2.0)
        head_hi = (radius - u_can).clamp(0.0, 2.0)
        if self.use_nominal_slew and obs.get("mv_du_cmd") is not None:
            du_cmd_raw = self._stage_tensor(self._stage_mv, "mv_du_cmd", obs["mv_du_cmd"], bm, unbatched)
            if obs.get("mv_du_cmd_valid") is not None:
                cv_cmd = self._stage_tensor(self._stage_mv, "mv_du_cmd_valid", obs["mv_du_cmd_valid"], bm, unbatched)
                cmd_valid = (cv_cmd > 0.5).to(w_dt) * mv_mask
            else:
                cmd_valid = mv_mask
            du_slew_can = (du_cmd_raw * s_sign).clamp(-2.0, 2.0) * cmd_valid
            act_slip = (pa_can - du_slew_can).clamp(-2.0, 2.0) * cmd_valid
        else:
            du_slew_can = (((u - prev_u) / slew_req) * s_sign).clamp(-2.0, 2.0)
            act_slip = (pa_can - du_slew_can).clamp(-2.0, 2.0)

        hl_raw = ((u - u_lo) / slew_act).clamp_min(0.0)
        hh_raw = ((u_hi - u) / slew_act).clamp_min(0.0)
        log_head_lo_slew = torch.log1p(torch.where(s_sign < 0.0, hh_raw, hl_raw))
        log_head_hi_slew = torch.log1p(torch.where(s_sign < 0.0, hl_raw, hh_raw))

        mv_cols: list[torch.Tensor] = [
            u_can.clamp(-4.0, 4.0),
            symlog(du_can * 4.0),
            pa_can,
            slew_norm,
            head_lo,
            head_hi,
            sign_can,
            mv_mask,
            du_slew_can,
            act_slip,
            log_head_lo_slew,
            log_head_hi_slew,
        ]
        if is_legacy:
            ach_src = (
                obs["mv_write_point_achieved"]
                if (has_wp4 and obs.get("mv_write_point_achieved") is not None)
                else obs.get("mv_achieved")
            )
            has_ach = ach_src is not None
            has_ak = obs.get("mv_ach_known") is not None
            if has_ak:
                ak_t = self._stage_tensor(self._stage_mv, "mv_ach_known", obs["mv_ach_known"], bm, unbatched)
                if obs.get("mv_ach_same_dim") is not None:
                    sd_t = self._stage_tensor(self._stage_mv, "mv_ach_same_dim", obs["mv_ach_same_dim"], bm, unbatched)
                    ak_mask = ((ak_t > 0.5) & (sd_t > 0.5)).to(w_dt) * mv_mask
                else:
                    ak_mask = (ak_t > 0.5).to(w_dt) * mv_mask
            else:
                ak_mask = mv_mask if has_ach else self._zeros_bm
            if has_ach:
                u_ach = self._stage_tensor(self._stage_mv, "mv_achieved", ach_src, bm, unbatched)
                u_ach_gap = ((2.0 * (u - u_ach) / span) * s_sign).clamp(-4.0, 4.0) * ak_mask
                u_ach_gap_slew = symlog(((u - u_ach) / slew_act) * s_sign) * ak_mask * slew_act_ok.to(w_dt)
            else:
                u_ach_gap = self._zeros_bm
                u_ach_gap_slew = self._zeros_bm
            if obs.get("mv_sat") is not None:
                ms_raw = self._stage_tensor(self._stage_mv, "mv_sat", obs["mv_sat"], bm, unbatched)
                mv_sat_can = ms_raw.clamp(-1.0, 1.0) * s_sign * (ak_mask if has_ak else mv_mask)
            else:
                mv_sat_can = self._zeros_bm
            if obs.get("mv_confirmed") is not None:
                mc_raw = self._stage_tensor(self._stage_mv, "mv_confirmed", obs["mv_confirmed"], bm, unbatched)
                mv_conf_can = (mc_raw > 0.5).to(w_dt)
            else:
                mv_conf_can = mv_mask
            mv_cols.extend((u_ach_gap, u_ach_gap_slew, mv_sat_can, mv_conf_can))

        mv_packed = torch.stack(mv_cols, dim=-1) * mv_mask[..., None]
        dual_mv = (~dir_known_b) & (mv_mask > 0.5)

        self.cv_feat.copy_(cv_packed.to(out_dt))
        self.mv_feat.copy_(mv_packed.to(out_dt))
        self.cv_mask.copy_(cv_mask.to(out_dt))
        self.mv_mask.copy_(mv_mask.to(out_dt))
        self.s_sign.copy_(s_sign.to(out_dt))
        self.dual_mv.copy_(dual_mv)

        if is_legacy:
            pair_clean = (
                pair_raw if pair_is_signed else (pair_raw * dir_known_b.to(w_dt)[:, None, :])
            ) * edge_m
            pair_known = (pair_clean.abs() > 0.5).to(w_dt) * edge_m
            has_prior = ((pair_clean.abs() > 0.5) | ((pairing.abs() * edge_m) > 0.5)).to(w_dt) * edge_m
            self.pair_prior[..., 0].copy_(pair_clean.to(out_dt))
            self.pair_prior[..., 1].copy_(pair_known.to(out_dt))
            self.pair_prior[..., 2].copy_(has_prior.to(out_dt))
        else:
            self.pair_clean.copy_(pair_raw.to(out_dt))

        # Update causal tracker in-place
        prev_y_carry = torch.where(hp_col, self.tr_prev_y, y)
        self.tr_prev_y.copy_(torch.where(known_b, y, prev_y_carry))
        self.tr_prev_tgt.copy_(tgt)
        self.tr_prev_u.copy_(u)
        self.tr_prev_act.zero_()
        self.tr_has_prev.fill_(True)
        return pair_is_signed

    @torch.no_grad()
    def pack(
        self,
        obs: Mapping[str, Any],
        *,
        prev_act: Optional[torch.Tensor] = None,
        clone_outputs: bool = False,
    ) -> tuple[Any, ...]:
        """Pack one `hflash` `Obs` dict into preallocated contiguous scratch tensors (ZERO `.item()` syncs).

        Returns:
          - For `obs_version in ("clean_v2", "m2_legacy")`:
            `(cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv)`
          - For `obs_version == "m2_teacher"`:
            `(cv_feat, mv_feat, pair_clean, cv_mask, mv_mask, s_sign, dual_mv, pair_is_signed)`
        """
        ref = obs["cv_value"]
        unbatched = (ref.ndim == 1) if isinstance(ref, torch.Tensor) else (torch.as_tensor(ref).ndim == 1)
        if unbatched and self.batch_size != 1:
            raise ValueError(f"Unbatched obs requires batch_size=1, got packer batch_size={self.batch_size}")

        fn = (lambda t: t.clone()) if clone_outputs else (lambda t: t)
        if self.obs_version in ("clean_v2", "clean_v3"):
            self._pack_clean_v2(obs, unbatched)
            return (
                fn(self.cv_feat),
                fn(self.mv_feat),
                fn(self.pair_prior),
                fn(self.cv_mask),
                fn(self.mv_mask),
                fn(self.s_sign),
                fn(self.dual_mv),
            )

        pair_is_signed = self._pack_m2_family(obs, unbatched, prev_act_override=prev_act)
        if self.obs_version == "m2_legacy":
            return (
                fn(self.cv_feat),
                fn(self.mv_feat),
                fn(self.pair_prior),
                fn(self.cv_mask),
                fn(self.mv_mask),
                fn(self.s_sign),
                fn(self.dual_mv),
            )
        return (
            fn(self.cv_feat),
            fn(self.mv_feat),
            fn(self.pair_clean),
            fn(self.cv_mask),
            fn(self.mv_mask),
            fn(self.s_sign),
            fn(self.dual_mv),
            bool(pair_is_signed),
        )

    @torch.no_grad()
    def pack_into(
        self,
        frame_buffer: PreallocatedRolloutFrameBuffer,
        tick_idx: int,
        obs: Mapping[str, Any],
        *,
        allow_broadcast: bool = False,
    ) -> tuple[Any, ...]:
        """Pack `obs` into scratch buffers and copy directly into `frame_buffer[tick_idx]`."""
        packed = self.pack(obs, clone_outputs=False)
        if self.obs_version in ("clean_v2", "clean_v3", "m2_legacy"):
            for name, val in zip(_SEQ_BUFFER_KEYS, packed):
                if frame_buffer.has_field(name):
                    if allow_broadcast:
                        frame_buffer.write_broadcast(name, tick_idx, val)
                    else:
                        frame_buffer.write(name, tick_idx, val)
        return packed


__all__ = [
    "CompiledM7DeepStepCache",
    "CompiledStepCache",
    "CUDAGraphM6Stepper",
    "CUDAGraphM7DeepStepper",
    "FusedObsFeaturePacker",
    "M7DeepStepBucketKey",
    "PackerObsVersion",
    "PreallocatedRolloutFrameBuffer",
    "StepBucketKey",
    "StepCacheStats",
    "StepperBackend",
    "TensorCursorRingBridge",
    "TensorCursorRingBridgeM7Deep",
    "ZeroSyncAIOM2Stepper",
    "capture_cuda_graph_step",
]
