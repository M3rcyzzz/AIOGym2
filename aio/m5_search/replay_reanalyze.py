"""Off-Policy Prioritized Replay Buffer & Periodic Reanalyze for M.5 Fork Search Distillation.

Stores compact CPU-side causal fork records (`SearchReplayItem`) produced by real-Hflash
Sampled-MuZero fork search, supports domain-balanced prioritized sampling grouped by
compatible `(ncv, nmv)` plant shapes (zero padding waste on GPU), exact causal prefix
reconstruction with configurable gradient tail (`prefix_grad_len`), and periodic
vectorized Reanalyze from frozen 1-unit `(ProcessBatch, SimState)` snapshots under the
latest policy & TwoHot value head.

Training/simulation-only module (ZERO deploy imports or deploy-controller dependencies!).
"""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field, fields, is_dataclass, replace as dc_replace
import copy
import inspect
import math
import random
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from aio.m4.core_v5 import M5Policy, M5State
from aio.m4.temporal_v5 import LearnedPairState
from aio.m4.obs_v2 import (
    ObsV2State,
    ObsV2Step,
    init_obs_v2_state,
    slice_obs_v2_step,
    stack_obs_v2_steps,
)
from hflash.core.types import FAULT_DRIFT, ProcessBatch, SimState
from hflash.wiring import concat_sim_states, concat_wired_batches

if TYPE_CHECKING:
    from aio.m5_search.fork_search import ForkSearchResult, SearchConfig
    from aio.m5_search.twohot_critic import SymlogTwoHotValueHead

_NEXT_REPLAY_ITEM_ID: int = 1
_SHOCK_WAKE_Y_STEP_ID: int = 4


def _alloc_item_id() -> int:
    global _NEXT_REPLAY_ITEM_ID
    iid = _NEXT_REPLAY_ITEM_ID
    _NEXT_REPLAY_ITEM_ID += 1
    return iid


# ==============================================================================
# Pure-Tensor ObsV2Step / ObsV2State / M5State Manipulation Helpers
# ==============================================================================
def _tensor_to_cpu_f32(t: torch.Tensor, *, clone: bool = True) -> torch.Tensor:
    """Return a detached float32 CPU tensor without double-copying across devices/dtypes."""
    td = t.detach()
    if td.device.type == "cpu" and td.dtype == torch.float32:
        return td.clone() if clone else td
    return td.to(device="cpu", dtype=torch.float32)


def _tensor_to_dev_f32(t: torch.Tensor, dev: torch.device, *, clone: bool = True) -> torch.Tensor:
    """Return a detached float32 tensor on `dev` without double-copying across devices/dtypes."""
    td = t.detach()
    if td.device == dev and td.dtype == torch.float32:
        return td.clone() if clone else td
    return td.to(device=dev, dtype=torch.float32)


def select_obs_v2_step(
    step: ObsV2Step,
    idx: Union[int, Sequence[int], torch.Tensor],
    *,
    device: Optional[Union[str, torch.device]] = None,
) -> ObsV2Step:
    """Slice batch indices from an `ObsV2Step` into a detached contiguous clone."""
    target_dev = torch.device(device) if device is not None else step.cv_feat.device
    if isinstance(idx, int):
        b_sz = int(step.cv_feat.shape[0])
        i_norm = idx if idx >= 0 else b_sz + idx
        if i_norm < 0 or i_norm >= b_sz:
            raise IndexError(f"select_obs_v2_step index {idx} out of bounds for batch size {b_sz}")
        sl = slice(i_norm, i_norm + 1)

        def _sel(t: torch.Tensor) -> torch.Tensor:
            s = t[sl].detach()
            if s.device == target_dev and s.dtype == torch.float32:
                return s.clone(memory_format=torch.contiguous_format)
            return s.to(device=target_dev, dtype=torch.float32).contiguous()

        return ObsV2Step(
            cv_feat=_sel(step.cv_feat),
            mv_feat=_sel(step.mv_feat),
            dy_innov=_sel(step.dy_innov),
            d2y_innov=_sel(step.d2y_innov),
            du_innov=_sel(step.du_innov),
            cv_mask=_sel(step.cv_mask),
            mv_mask=_sel(step.mv_mask),
            is_dv=_sel(step.is_dv),
            is_flat=_sel(step.is_flat),
            err_eff=_sel(step.err_eff),
            viol_lo=_sel(step.viol_lo),
            viol_hi=_sel(step.viol_hi),
            log_stiff=_sel(step.log_stiff),
            cv_weight=_sel(step.cv_weight),
            mv_auth=_sel(step.mv_auth),
        )

    if isinstance(idx, torch.Tensor):
        idx_t = idx.to(device=step.cv_feat.device, dtype=torch.long)
        if idx_t.ndim == 0:
            idx_t = idx_t.unsqueeze(0)
    else:
        idx_t = torch.tensor([int(i) for i in idx], device=step.cv_feat.device, dtype=torch.long)

    return ObsV2Step(
        cv_feat=step.cv_feat.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        mv_feat=step.mv_feat.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        dy_innov=step.dy_innov.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        d2y_innov=step.d2y_innov.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        du_innov=step.du_innov.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        cv_mask=step.cv_mask.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        mv_mask=step.mv_mask.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        is_dv=step.is_dv.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        is_flat=step.is_flat.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        err_eff=step.err_eff.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        viol_lo=step.viol_lo.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        viol_hi=step.viol_hi.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        log_stiff=step.log_stiff.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        cv_weight=step.cv_weight.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        mv_auth=step.mv_auth.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
    )


def obs_v2_step_to_cpu(step: ObsV2Step) -> ObsV2Step:
    """Return a detached float32 CPU copy of `step` (avoids redundant double-copy from CUDA)."""
    return ObsV2Step(
        cv_feat=_tensor_to_cpu_f32(step.cv_feat, clone=True),
        mv_feat=_tensor_to_cpu_f32(step.mv_feat, clone=True),
        dy_innov=_tensor_to_cpu_f32(step.dy_innov, clone=True),
        d2y_innov=_tensor_to_cpu_f32(step.d2y_innov, clone=True),
        du_innov=_tensor_to_cpu_f32(step.du_innov, clone=True),
        cv_mask=_tensor_to_cpu_f32(step.cv_mask, clone=True),
        mv_mask=_tensor_to_cpu_f32(step.mv_mask, clone=True),
        is_dv=_tensor_to_cpu_f32(step.is_dv, clone=True),
        is_flat=_tensor_to_cpu_f32(step.is_flat, clone=True),
        err_eff=_tensor_to_cpu_f32(step.err_eff, clone=True),
        viol_lo=_tensor_to_cpu_f32(step.viol_lo, clone=True),
        viol_hi=_tensor_to_cpu_f32(step.viol_hi, clone=True),
        log_stiff=_tensor_to_cpu_f32(step.log_stiff, clone=True),
        cv_weight=_tensor_to_cpu_f32(step.cv_weight, clone=True),
        mv_auth=_tensor_to_cpu_f32(step.mv_auth, clone=True),
    )


def _is_cpu_f32_detached_step(step: ObsV2Step) -> bool:
    return (
        step.cv_feat.device.type == "cpu"
        and step.cv_feat.dtype == torch.float32
        and (not step.cv_feat.requires_grad)
        and step.mv_feat.device.type == "cpu"
        and step.mv_feat.dtype == torch.float32
        and (not step.mv_feat.requires_grad)
        and step.dy_innov.device.type == "cpu"
        and step.dy_innov.dtype == torch.float32
        and (not step.dy_innov.requires_grad)
        and step.d2y_innov.device.type == "cpu"
        and step.d2y_innov.dtype == torch.float32
        and (not step.d2y_innov.requires_grad)
        and step.du_innov.device.type == "cpu"
        and step.du_innov.dtype == torch.float32
        and (not step.du_innov.requires_grad)
        and step.cv_mask.device.type == "cpu"
        and step.cv_mask.dtype == torch.float32
        and (not step.cv_mask.requires_grad)
        and step.mv_mask.device.type == "cpu"
        and step.mv_mask.dtype == torch.float32
        and (not step.mv_mask.requires_grad)
        and step.is_dv.device.type == "cpu"
        and step.is_dv.dtype == torch.float32
        and (not step.is_dv.requires_grad)
        and step.is_flat.device.type == "cpu"
        and step.is_flat.dtype == torch.float32
        and (not step.is_flat.requires_grad)
        and step.err_eff.device.type == "cpu"
        and step.err_eff.dtype == torch.float32
        and (not step.err_eff.requires_grad)
        and step.viol_lo.device.type == "cpu"
        and step.viol_lo.dtype == torch.float32
        and (not step.viol_lo.requires_grad)
        and step.viol_hi.device.type == "cpu"
        and step.viol_hi.dtype == torch.float32
        and (not step.viol_hi.requires_grad)
        and step.log_stiff.device.type == "cpu"
        and step.log_stiff.dtype == torch.float32
        and (not step.log_stiff.requires_grad)
        and step.cv_weight.device.type == "cpu"
        and step.cv_weight.dtype == torch.float32
        and (not step.cv_weight.requires_grad)
        and step.mv_auth.device.type == "cpu"
        and step.mv_auth.dtype == torch.float32
        and (not step.mv_auth.requires_grad)
    )


def _ensure_cpu_1b_step(step: ObsV2Step, *, clone: bool = True) -> ObsV2Step:
    """Ensure `step` is a detached float32 CPU `ObsV2Step` with leading batch dim `1`.

    When `clone=False` and tensors are ALREADY detached float32 CPU tensors with leading
    batch dim `1` (e.g. freshly sliced via `select_obs_v2_step(..., device='cpu')`), returns
    `step` directly with ZERO tensor clones!
    """
    need_unsq = step.cv_feat.ndim == 2
    if (not clone) and (not need_unsq) and _is_cpu_f32_detached_step(step):
        return step

    def _norm(t: torch.Tensor) -> torch.Tensor:
        out = _tensor_to_cpu_f32(t, clone=clone)
        return out.unsqueeze(0) if need_unsq else out

    return ObsV2Step(
        cv_feat=_norm(step.cv_feat),
        mv_feat=_norm(step.mv_feat),
        dy_innov=_norm(step.dy_innov),
        d2y_innov=_norm(step.d2y_innov),
        du_innov=_norm(step.du_innov),
        cv_mask=_norm(step.cv_mask),
        mv_mask=_norm(step.mv_mask),
        is_dv=_norm(step.is_dv),
        is_flat=_norm(step.is_flat),
        err_eff=_norm(step.err_eff),
        viol_lo=_norm(step.viol_lo),
        viol_hi=_norm(step.viol_hi),
        log_stiff=_norm(step.log_stiff),
        cv_weight=_norm(step.cv_weight),
        mv_auth=_norm(step.mv_auth),
    )


def _ensure_cpu_1b_seq(seq: ObsV2Step, *, clone: bool = True) -> ObsV2Step:
    """Ensure a `(1, T, ...)` sequence `ObsV2Step` is detached float32 CPU (zero-copy when `clone=False`)."""
    if (not clone) and seq.cv_feat.ndim == 4 and _is_cpu_f32_detached_step(seq):
        return seq
    return ObsV2Step(
        cv_feat=_tensor_to_cpu_f32(seq.cv_feat, clone=clone),
        mv_feat=_tensor_to_cpu_f32(seq.mv_feat, clone=clone),
        dy_innov=_tensor_to_cpu_f32(seq.dy_innov, clone=clone),
        d2y_innov=_tensor_to_cpu_f32(seq.d2y_innov, clone=clone),
        du_innov=_tensor_to_cpu_f32(seq.du_innov, clone=clone),
        cv_mask=_tensor_to_cpu_f32(seq.cv_mask, clone=clone),
        mv_mask=_tensor_to_cpu_f32(seq.mv_mask, clone=clone),
        is_dv=_tensor_to_cpu_f32(seq.is_dv, clone=clone),
        is_flat=_tensor_to_cpu_f32(seq.is_flat, clone=clone),
        err_eff=_tensor_to_cpu_f32(seq.err_eff, clone=clone),
        viol_lo=_tensor_to_cpu_f32(seq.viol_lo, clone=clone),
        viol_hi=_tensor_to_cpu_f32(seq.viol_hi, clone=clone),
        log_stiff=_tensor_to_cpu_f32(seq.log_stiff, clone=clone),
        cv_weight=_tensor_to_cpu_f32(seq.cv_weight, clone=clone),
        mv_auth=_tensor_to_cpu_f32(seq.mv_auth, clone=clone),
    )


def _cat_obs_v2_time(parts: Sequence[ObsV2Step]) -> ObsV2Step:
    """Concatenate `(B, T_k, ...)` `ObsV2Step` tensors along time dim 1."""
    if len(parts) == 1:
        return parts[0]
    return ObsV2Step(
        cv_feat=torch.cat([s.cv_feat for s in parts], dim=1),
        mv_feat=torch.cat([s.mv_feat for s in parts], dim=1),
        dy_innov=torch.cat([s.dy_innov for s in parts], dim=1),
        d2y_innov=torch.cat([s.d2y_innov for s in parts], dim=1),
        du_innov=torch.cat([s.du_innov for s in parts], dim=1),
        cv_mask=torch.cat([s.cv_mask for s in parts], dim=1),
        mv_mask=torch.cat([s.mv_mask for s in parts], dim=1),
        is_dv=torch.cat([s.is_dv for s in parts], dim=1),
        is_flat=torch.cat([s.is_flat for s in parts], dim=1),
        err_eff=torch.cat([s.err_eff for s in parts], dim=1),
        viol_lo=torch.cat([s.viol_lo for s in parts], dim=1),
        viol_hi=torch.cat([s.viol_hi for s in parts], dim=1),
        log_stiff=torch.cat([s.log_stiff for s in parts], dim=1),
        cv_weight=torch.cat([s.cv_weight for s in parts], dim=1),
        mv_auth=torch.cat([s.mv_auth for s in parts], dim=1),
    )


def _pad_obs_v2_time_to(seq: ObsV2Step, target_t: int) -> ObsV2Step:
    """Pad a `(B, T, ...)` `ObsV2Step` up to `target_t` along dim 1 by repeating the last tick (causal no-op)."""
    t_cur = int(seq.cv_feat.shape[1])
    pad = int(target_t) - t_cur
    if pad <= 0:
        return seq

    def _pad(t: torch.Tensor) -> torch.Tensor:
        tail = t[:, -1:].expand(-1, pad, *t.shape[2:])
        return torch.cat((t, tail), dim=1)

    return ObsV2Step(
        cv_feat=_pad(seq.cv_feat),
        mv_feat=_pad(seq.mv_feat),
        dy_innov=_pad(seq.dy_innov),
        d2y_innov=_pad(seq.d2y_innov),
        du_innov=_pad(seq.du_innov),
        cv_mask=_pad(seq.cv_mask),
        mv_mask=_pad(seq.mv_mask),
        is_dv=_pad(seq.is_dv),
        is_flat=_pad(seq.is_flat),
        err_eff=_pad(seq.err_eff),
        viol_lo=_pad(seq.viol_lo),
        viol_hi=_pad(seq.viol_hi),
        log_stiff=_pad(seq.log_stiff),
        cv_weight=_pad(seq.cv_weight),
        mv_auth=_pad(seq.mv_auth),
    )


def _slice_obs_v2_time(
    seq: ObsV2Step,
    start: int,
    end: int,
    *,
    contiguous: bool = False,
) -> ObsV2Step:
    """Slice time range `[start, end)` along dim 1 of a `(B, T, ...)` `ObsV2Step`."""
    sl = slice(start, end)
    if contiguous:
        return ObsV2Step(
            cv_feat=seq.cv_feat[:, sl].contiguous(),
            mv_feat=seq.mv_feat[:, sl].contiguous(),
            dy_innov=seq.dy_innov[:, sl].contiguous(),
            d2y_innov=seq.d2y_innov[:, sl].contiguous(),
            du_innov=seq.du_innov[:, sl].contiguous(),
            cv_mask=seq.cv_mask[:, sl].contiguous(),
            mv_mask=seq.mv_mask[:, sl].contiguous(),
            is_dv=seq.is_dv[:, sl].contiguous(),
            is_flat=seq.is_flat[:, sl].contiguous(),
            err_eff=seq.err_eff[:, sl].contiguous(),
            viol_lo=seq.viol_lo[:, sl].contiguous(),
            viol_hi=seq.viol_hi[:, sl].contiguous(),
            log_stiff=seq.log_stiff[:, sl].contiguous(),
            cv_weight=seq.cv_weight[:, sl].contiguous(),
            mv_auth=seq.mv_auth[:, sl].contiguous(),
        )
    return ObsV2Step(
        cv_feat=seq.cv_feat[:, sl],
        mv_feat=seq.mv_feat[:, sl],
        dy_innov=seq.dy_innov[:, sl],
        d2y_innov=seq.d2y_innov[:, sl],
        du_innov=seq.du_innov[:, sl],
        cv_mask=seq.cv_mask[:, sl],
        mv_mask=seq.mv_mask[:, sl],
        is_dv=seq.is_dv[:, sl],
        is_flat=seq.is_flat[:, sl],
        err_eff=seq.err_eff[:, sl],
        viol_lo=seq.viol_lo[:, sl],
        viol_hi=seq.viol_hi[:, sl],
        log_stiff=seq.log_stiff[:, sl],
        cv_weight=seq.cv_weight[:, sl],
        mv_auth=seq.mv_auth[:, sl],
    )


class _ObsV2SeqPrefixView(Sequence[ObsV2Step]):
    """Zero-copy `Sequence[ObsV2Step]` view over ticks `0 .. prefix_len - 1` of a `(1, T, ...)` `ObsV2Step`."""

    def __init__(self, seq: ObsV2Step, prefix_len: int) -> None:
        self._seq: ObsV2Step = seq
        self._len: int = int(prefix_len)

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._len)
            return [slice_obs_v2_step(self._seq, i) for i in range(start, stop, step)]
        i = int(idx)
        if i < 0:
            i += self._len
        if i < 0 or i >= self._len:
            raise IndexError(f"obs_prefix index {idx} out of range (len={self._len})")
        return slice_obs_v2_step(self._seq, i)


def split_obs_v2_full_seq(seq: ObsV2Step) -> tuple[Sequence[ObsV2Step], ObsV2Step]:
    """Split a contiguous `(1, L + 1, ...)` CPU `ObsV2Step` into `(obs_prefix_view, obs_v2_at_fork)` in O(1)."""
    t_tot = int(seq.cv_feat.shape[1])
    if t_tot < 1:
        raise ValueError(f"split_obs_v2_full_seq requires T >= 1, got shape {tuple(seq.cv_feat.shape)}")
    plen = t_tot - 1
    return _ObsV2SeqPrefixView(seq, plen), slice_obs_v2_step(seq, plen)


def cat_obs_v2_steps(steps: Sequence[ObsV2Step], device: Union[str, torch.device]) -> ObsV2Step:
    """Concatenate a sequence of `ObsV2Step` objects along batch dim 0 on `device`."""
    dev = torch.device(device)
    if len(steps) == 1:
        s0 = steps[0]
        return ObsV2Step(
            cv_feat=s0.cv_feat.to(device=dev, dtype=torch.float32),
            mv_feat=s0.mv_feat.to(device=dev, dtype=torch.float32),
            dy_innov=s0.dy_innov.to(device=dev, dtype=torch.float32),
            d2y_innov=s0.d2y_innov.to(device=dev, dtype=torch.float32),
            du_innov=s0.du_innov.to(device=dev, dtype=torch.float32),
            cv_mask=s0.cv_mask.to(device=dev, dtype=torch.float32),
            mv_mask=s0.mv_mask.to(device=dev, dtype=torch.float32),
            is_dv=s0.is_dv.to(device=dev, dtype=torch.float32),
            is_flat=s0.is_flat.to(device=dev, dtype=torch.float32),
            err_eff=s0.err_eff.to(device=dev, dtype=torch.float32),
            viol_lo=s0.viol_lo.to(device=dev, dtype=torch.float32),
            viol_hi=s0.viol_hi.to(device=dev, dtype=torch.float32),
            log_stiff=s0.log_stiff.to(device=dev, dtype=torch.float32),
            cv_weight=s0.cv_weight.to(device=dev, dtype=torch.float32),
            mv_auth=s0.mv_auth.to(device=dev, dtype=torch.float32),
        )
    return ObsV2Step(
        cv_feat=torch.cat([s.cv_feat for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        mv_feat=torch.cat([s.mv_feat for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        dy_innov=torch.cat([s.dy_innov for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        d2y_innov=torch.cat([s.d2y_innov for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        du_innov=torch.cat([s.du_innov for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        cv_mask=torch.cat([s.cv_mask for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        mv_mask=torch.cat([s.mv_mask for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        is_dv=torch.cat([s.is_dv for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        is_flat=torch.cat([s.is_flat for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        err_eff=torch.cat([s.err_eff for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        viol_lo=torch.cat([s.viol_lo for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        viol_hi=torch.cat([s.viol_hi for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        log_stiff=torch.cat([s.log_stiff for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        cv_weight=torch.cat([s.cv_weight for s in steps], dim=0).to(device=dev, dtype=torch.float32),
        mv_auth=torch.cat([s.mv_auth for s in steps], dim=0).to(device=dev, dtype=torch.float32),
    )


def select_obs_v2_state(
    st: ObsV2State,
    idx: Union[int, Sequence[int], torch.Tensor],
    *,
    device: Optional[Union[str, torch.device]] = None,
) -> ObsV2State:
    """Slice batch indices from an `ObsV2State` into a detached contiguous clone."""
    target_dev = torch.device(device) if device is not None else st.prev_cv.device
    if isinstance(idx, int):
        b_sz = int(st.prev_cv.shape[0])
        i_norm = idx if idx >= 0 else b_sz + idx
        if i_norm < 0 or i_norm >= b_sz:
            raise IndexError(f"select_obs_v2_state index {idx} out of bounds for batch size {b_sz}")
        sl = slice(i_norm, i_norm + 1)

        def _sel(t: torch.Tensor) -> torch.Tensor:
            s = t[sl].detach()
            if s.device == target_dev and s.dtype == torch.float32:
                return s.clone(memory_format=torch.contiguous_format)
            return s.to(device=target_dev, dtype=torch.float32).contiguous()

        return ObsV2State(
            prev_cv=_sel(st.prev_cv),
            prev_cv_valid=_sel(st.prev_cv_valid),
            prev_ref=_sel(st.prev_ref),
            prev_dy_tol=_sel(st.prev_dy_tol),
            prev_dy_valid=_sel(st.prev_dy_valid),
            flat_run=_sel(st.flat_run),
            prev_mv_acc=_sel(st.prev_mv_acc),
            prev_mv_valid=_sel(st.prev_mv_valid),
            act_slip_ema=_sel(st.act_slip_ema),
        )

    if isinstance(idx, torch.Tensor):
        idx_t = idx.to(device=st.prev_cv.device, dtype=torch.long)
        if idx_t.ndim == 0:
            idx_t = idx_t.unsqueeze(0)
    else:
        idx_t = torch.tensor([int(i) for i in idx], device=st.prev_cv.device, dtype=torch.long)

    return ObsV2State(
        prev_cv=st.prev_cv.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        prev_cv_valid=st.prev_cv_valid.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        prev_ref=st.prev_ref.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        prev_dy_tol=st.prev_dy_tol.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        prev_dy_valid=st.prev_dy_valid.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        flat_run=st.flat_run.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        prev_mv_acc=st.prev_mv_acc.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        prev_mv_valid=st.prev_mv_valid.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
        act_slip_ema=st.act_slip_ema.index_select(0, idx_t).detach().to(device=target_dev, dtype=torch.float32),
    )


def obs_v2_state_to(st: ObsV2State, device: Union[str, torch.device], *, clone: bool = True) -> ObsV2State:
    dev = torch.device(device)
    return ObsV2State(
        prev_cv=_tensor_to_dev_f32(st.prev_cv, dev, clone=clone),
        prev_cv_valid=_tensor_to_dev_f32(st.prev_cv_valid, dev, clone=clone),
        prev_ref=_tensor_to_dev_f32(st.prev_ref, dev, clone=clone),
        prev_dy_tol=_tensor_to_dev_f32(st.prev_dy_tol, dev, clone=clone),
        prev_dy_valid=_tensor_to_dev_f32(st.prev_dy_valid, dev, clone=clone),
        flat_run=_tensor_to_dev_f32(st.flat_run, dev, clone=clone),
        prev_mv_acc=_tensor_to_dev_f32(st.prev_mv_acc, dev, clone=clone),
        prev_mv_valid=_tensor_to_dev_f32(st.prev_mv_valid, dev, clone=clone),
        act_slip_ema=_tensor_to_dev_f32(st.act_slip_ema, dev, clone=clone),
    )


def cat_obs_v2_states(states: Sequence[ObsV2State], device: Union[str, torch.device]) -> ObsV2State:
    dev = torch.device(device)
    return ObsV2State(
        prev_cv=torch.cat([s.prev_cv for s in states], dim=0).to(device=dev, dtype=torch.float32),
        prev_cv_valid=torch.cat([s.prev_cv_valid for s in states], dim=0).to(device=dev, dtype=torch.float32),
        prev_ref=torch.cat([s.prev_ref for s in states], dim=0).to(device=dev, dtype=torch.float32),
        prev_dy_tol=torch.cat([s.prev_dy_tol for s in states], dim=0).to(device=dev, dtype=torch.float32),
        prev_dy_valid=torch.cat([s.prev_dy_valid for s in states], dim=0).to(device=dev, dtype=torch.float32),
        flat_run=torch.cat([s.flat_run for s in states], dim=0).to(device=dev, dtype=torch.float32),
        prev_mv_acc=torch.cat([s.prev_mv_acc for s in states], dim=0).to(device=dev, dtype=torch.float32),
        prev_mv_valid=torch.cat([s.prev_mv_valid for s in states], dim=0).to(device=dev, dtype=torch.float32),
        act_slip_ema=torch.cat([s.act_slip_ema for s in states], dim=0).to(device=dev, dtype=torch.float32),
    )


def _select_m5_state_unit(st: M5State, unit_idx: int) -> M5State:
    out = st.detach().slice_batch(slice(unit_idx, unit_idx + 1)).clone()
    out.cached_edge_proj = None
    return out


def _is_cpu_f32_detached_m5_state(st: M5State) -> bool:
    if st.cached_edge_proj is not None:
        return False
    for f in fields(M5State):
        val = getattr(st, f.name)
        if isinstance(val, torch.Tensor):
            if val.device.type != "cpu" or val.dtype != torch.float32 or val.requires_grad:
                return False
        elif isinstance(val, LearnedPairState):
            for t_lp in val.to_tuple():
                if t_lp.device.type != "cpu" or t_lp.dtype != torch.float32 or t_lp.requires_grad:
                    return False
    return True


def m5_state_to_cpu(st: M5State, *, clone: bool = True) -> M5State:
    """Return a detached float32 CPU copy of `st` with `cached_edge_proj=None` and flushed `hist_ring`."""
    st_use = st.flush_hist_ring() if int(getattr(st, "_hist_stage_len", 0)) > 0 else st
    if (not clone) and _is_cpu_f32_detached_m5_state(st_use):
        return st_use
    return st_use._transform_fields(
        lambda t: _tensor_to_cpu_f32(t, clone=clone),
        edge_proj_fn=lambda _ep: None,
        learned_pair_fn=lambda lp: LearnedPairState.from_tuple(
            tuple(_tensor_to_cpu_f32(t, clone=clone) for t in lp.to_tuple())
        ),
    )


def select_m5_state_unit_cpu(st: M5State, unit_idx: int) -> M5State:
    """Slice 1 batch unit from `st` into a detached contiguous float32 CPU `M5State` (`cached_edge_proj=None`)."""
    b_sz = int(st.du_ring.shape[0])
    i_norm = unit_idx if unit_idx >= 0 else b_sz + unit_idx
    if i_norm < 0 or i_norm >= b_sz:
        raise IndexError(f"select_m5_state_unit_cpu index {unit_idx} out of bounds for batch size {b_sz}")
    sl = slice(i_norm, i_norm + 1)

    def _sel(t: torch.Tensor) -> torch.Tensor:
        s = t[sl].detach()
        if s.device.type == "cpu" and s.dtype == torch.float32:
            return s.clone(memory_format=torch.contiguous_format)
        return s.to(device="cpu", dtype=torch.float32).contiguous()

    return st._transform_fields(
        _sel,
        edge_proj_fn=lambda _ep: None,
        learned_pair_fn=lambda lp: LearnedPairState.from_tuple(tuple(_sel(t) for t in lp.to_tuple())),
    )


# ==============================================================================
# Replay Record (`SearchReplayItem`)
# ==============================================================================
@dataclass
class SearchReplayItem:
    """Compact per-unit CPU replay record from a real-Hflash fork search decision.

    Stores:
      - Causal pure-public observation tail `obs_prefix` (`0 .. t_f - 1`, capped to compact window)
        and exact fork observation `obs_v2_at_fork` so ANY future policy version can reconstruct
        its exact gauge-consistent `M5State` with zero state staleness.
      - Causal prefix execution & observation traces (`prefix_exec_actions`, `prefix_true_obs_y`,
        `prefix_valid_cv`) for exact belief-set Reanalyze.
      - Fork search outputs (`cand_actions_t0`, `cand_weights`, `sample_confidence`, `target_value`,
        `elite_macro`, `orig_q`, `best_q`, `improvement_over_orig`).
      - Optional frozen 1-unit CPU `(plant_batch_unit, sim_state_unit, obs_state_unit)` snapshot
        enabling vectorized Reanalyze under improved future policies & value heads.
    """

    obs_prefix: Sequence[ObsV2Step]
    obs_v2_at_fork: ObsV2Step
    prefix_exec_actions: torch.Tensor
    prefix_true_obs_y: torch.Tensor
    prefix_valid_cv: torch.Tensor
    prior: torch.Tensor
    dt: float
    auth_mask: torch.Tensor
    cand_actions_t0: torch.Tensor
    cand_weights: torch.Tensor
    sample_confidence: float
    target_value: float
    elite_macro: torch.Tensor
    orig_q: float
    best_q: float
    improvement_over_orig: float
    plant_batch_unit: Optional[ProcessBatch] = None
    sim_state_unit: Optional[SimState] = None
    obs_state_unit: Optional[ObsV2State] = None
    prev_req_unit: Optional[torch.Tensor] = None
    init_m5_state: Optional[M5State] = None
    fork_tick: int = 0
    unpaired_obs: bool = False
    domain: str = "hflash_linear"
    family: str = "standard_v2"
    family_tag: str = ""
    shape: str = "12x5"
    prior_mode: str = "full"
    created_iter: int = 0
    reanalyzed_iter: int = 0
    wired: bool = False
    quiet: bool = False
    guard_mode: str = "adaptive_fast"
    reanalyze_count: int = 0
    chunk_obs_v2: Optional[ObsV2Step] = None
    chunk_actions: Optional[torch.Tensor] = None
    chunk_auth_mask: Optional[torch.Tensor] = None
    chunk_value_targets: Optional[torch.Tensor] = None
    chunk_valid_mask: Optional[torch.Tensor] = None
    chunk_len: int = 1
    rev_obs_v2: Optional[ObsV2Step] = None
    rev_actions: Optional[torch.Tensor] = None
    rev_auth_mask: Optional[torch.Tensor] = None
    rev_shock_tau: int = 0
    rev_shock_kind: int = 0
    rev_confidence: float = 0.0
    is_pre_frozen: bool = False
    top2_margin_rel: float = 1.0
    unchanged_streak: int = 0
    last_policy_drift: float = 0.0
    best_survived: bool = True
    root_source: str = "fixed"
    disagree_score: float = 0.0
    item_id: int = field(default_factory=_alloc_item_id)
    copy_obs: InitVar[bool] = True
    _obs_seq_cpu: Optional[ObsV2Step] = field(default=None, init=False, repr=False, compare=False)
    _obs_seq_sig: Optional[tuple[int, int, int]] = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self, copy_obs: bool = True) -> None:
        do_copy = bool(copy_obs)
        fast_seq_bound = False
        if isinstance(self.obs_prefix, _ObsV2SeqPrefixView):
            seq_in = self.obs_prefix._seq
            plen_in = self.obs_prefix._len
            if (
                seq_in.cv_feat.ndim == 4
                and int(seq_in.cv_feat.shape[0]) == 1
                and int(seq_in.cv_feat.shape[1]) == plen_in + 1
                and self.obs_v2_at_fork.cv_feat.data_ptr() == seq_in.cv_feat[:, plen_in].data_ptr()
            ):
                seq_cpu = _ensure_cpu_1b_seq(seq_in, clone=do_copy)
                self._obs_seq_cpu = seq_cpu
                if do_copy or (seq_cpu is not seq_in):
                    self.obs_prefix = _ObsV2SeqPrefixView(seq_cpu, plen_in)
                    self.obs_v2_at_fork = slice_obs_v2_step(seq_cpu, plen_in)
                self._obs_seq_sig = (id(self.obs_prefix), plen_in, id(self.obs_v2_at_fork))
                fast_seq_bound = True

        if not fast_seq_bound:
            self.obs_v2_at_fork = _ensure_cpu_1b_step(self.obs_v2_at_fork, clone=do_copy)
            self.obs_prefix = [_ensure_cpu_1b_step(s, clone=do_copy) for s in self.obs_prefix]
            self._obs_seq_cpu = None
            self._obs_seq_sig = None

        ncv = self.ncv
        nmv = self.nmv

        pr = self.prior.detach().to(device="cpu", dtype=torch.float32)
        if pr.ndim == 4 and pr.shape[0] == 1:
            pr = pr.squeeze(0)
        self.prior = pr.contiguous()

        am = self.auth_mask.detach().to(device="cpu", dtype=torch.bool)
        if am.ndim == 2 and am.shape[0] == 1:
            am = am.squeeze(0)
        self.auth_mask = am.reshape(nmv).contiguous()

        self.prefix_exec_actions = self.prefix_exec_actions.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if self.prefix_exec_actions.ndim == 3 and self.prefix_exec_actions.shape[0] == 1:
            self.prefix_exec_actions = self.prefix_exec_actions.squeeze(0)
        self.prefix_true_obs_y = self.prefix_true_obs_y.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if self.prefix_true_obs_y.ndim == 3 and self.prefix_true_obs_y.shape[0] == 1:
            self.prefix_true_obs_y = self.prefix_true_obs_y.squeeze(0)
        self.prefix_valid_cv = self.prefix_valid_cv.detach().to(device="cpu", dtype=torch.bool).contiguous()
        if self.prefix_valid_cv.ndim == 3 and self.prefix_valid_cv.shape[0] == 1:
            self.prefix_valid_cv = self.prefix_valid_cv.squeeze(0)

        self.cand_actions_t0 = self.cand_actions_t0.detach().to(device="cpu", dtype=torch.float32).contiguous()
        self.cand_weights = self.cand_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()
        self.elite_macro = self.elite_macro.detach().to(device="cpu", dtype=torch.float32).contiguous()

        if self.prev_req_unit is None:
            self.prev_req_unit = torch.zeros((nmv,), dtype=torch.float32)
        else:
            prq = self.prev_req_unit.detach().to(device="cpu", dtype=torch.float32)
            if prq.ndim == 2 and prq.shape[0] == 1:
                prq = prq.squeeze(0)
            self.prev_req_unit = prq.reshape(nmv).contiguous()

        if self.obs_state_unit is not None:
            self.obs_state_unit = obs_v2_state_to(self.obs_state_unit, "cpu", clone=do_copy)

        if self.init_m5_state is not None:
            if int(self.init_m5_state.du_ring.shape[0]) != 1:
                raise ValueError(
                    f"SearchReplayItem.init_m5_state must have batch size 1, got "
                    f"{int(self.init_m5_state.du_ring.shape[0])}"
                )
            self.init_m5_state = m5_state_to_cpu(self.init_m5_state, clone=do_copy)

        self.dt = float(self.dt)
        self.sample_confidence = float(self.sample_confidence) if math.isfinite(float(self.sample_confidence)) else 0.0
        self.target_value = float(self.target_value) if math.isfinite(float(self.target_value)) else 0.0
        self.orig_q = float(self.orig_q) if math.isfinite(float(self.orig_q)) else 0.0
        self.best_q = float(self.best_q) if math.isfinite(float(self.best_q)) else 0.0
        self.improvement_over_orig = (
            float(self.improvement_over_orig) if math.isfinite(float(self.improvement_over_orig)) else 0.0
        )
        self.fork_tick = int(self.fork_tick)
        self.unpaired_obs = bool(self.unpaired_obs)
        self.family = str(self.family or "")
        self.family_tag = str(self.family_tag).strip() if self.family_tag else self.family.strip()
        self.created_iter = int(self.created_iter)
        self.reanalyzed_iter = int(self.reanalyzed_iter)
        self.wired = bool(self.wired)
        self.quiet = bool(self.quiet)
        self.reanalyze_count = int(self.reanalyze_count)
        self.is_pre_frozen = bool(self.is_pre_frozen)
        tm_raw = float(self.top2_margin_rel)
        self.top2_margin_rel = max(0.0, tm_raw) if math.isfinite(tm_raw) else 1.0
        self.unchanged_streak = max(0, int(self.unchanged_streak))
        lpd_raw = float(self.last_policy_drift)
        self.last_policy_drift = max(0.0, lpd_raw) if math.isfinite(lpd_raw) else 0.0
        self.best_survived = bool(self.best_survived)
        rs_norm = str(self.root_source or "fixed")
        if rs_norm not in ("fixed", "disagreement", "random_floor", "fallback"):
            raise ValueError(
                f"Unsupported SearchReplayItem.root_source={self.root_source!r}; "
                "expected one of ('fixed', 'disagreement', 'random_floor', 'fallback')"
            )
        self.root_source = rs_norm
        ds_raw = float(self.disagree_score)
        self.disagree_score = max(0.0, ds_raw) if math.isfinite(ds_raw) else 0.0
        if self.plant_batch_unit is not None and self.plant_batch_unit.wiring_spec is not None:
            self.wired = True

        # Optional chunk-ready closed-loop trajectory targets (100% no-op when None / chunk_len == 1)
        self.chunk_len = max(1, int(self.chunk_len))
        if self.chunk_obs_v2 is not None:
            if isinstance(self.chunk_obs_v2, ObsV2Step):
                if int(self.chunk_obs_v2.cv_feat.shape[1]) == 0:
                    self.chunk_obs_v2 = None
                else:
                    self.chunk_obs_v2 = _ensure_cpu_1b_seq(self.chunk_obs_v2, clone=do_copy)
            else:
                steps_c = [_ensure_cpu_1b_step(s, clone=do_copy) for s in self.chunk_obs_v2]
                self.chunk_obs_v2 = stack_obs_v2_steps(steps_c, dim=1) if steps_c else None
        if self.chunk_actions is not None:
            ca = self.chunk_actions.detach().to(device="cpu", dtype=torch.float32)
            if ca.ndim == 3 and ca.shape[0] == 1:
                ca = ca.squeeze(0)
            self.chunk_actions = ca.contiguous()
            if self.chunk_len == 1 and self.chunk_actions.ndim >= 2 and int(self.chunk_actions.shape[0]) > 1:
                self.chunk_len = int(self.chunk_actions.shape[0])
        if self.chunk_auth_mask is not None:
            cam = self.chunk_auth_mask.detach().to(device="cpu")
            cam = (cam > 0.5) if cam.is_floating_point() else cam.to(dtype=torch.bool)
            if cam.ndim == 3 and cam.shape[0] == 1:
                cam = cam.squeeze(0)
            self.chunk_auth_mask = cam.contiguous()
        if self.chunk_value_targets is not None:
            cvt = self.chunk_value_targets.detach().to(device="cpu", dtype=torch.float32)
            if cvt.ndim == 2 and cvt.shape[0] == 1:
                cvt = cvt.squeeze(0)
            self.chunk_value_targets = cvt.contiguous()
        if self.chunk_valid_mask is not None:
            cvm = self.chunk_valid_mask.detach().to(device="cpu")
            cvm = (cvm > 0.5) if cvm.is_floating_point() else cvm.to(dtype=torch.bool)
            if cvm.ndim == 2 and cvm.shape[0] == 1:
                cvm = cvm.squeeze(0)
            self.chunk_valid_mask = cvm.contiguous()

        # Optional V4.3 same-prefix contradictory readback counterfactual (`Branch R`)
        self.rev_shock_tau = max(0, int(self.rev_shock_tau))
        self.rev_shock_kind = int(self.rev_shock_kind)
        rc_raw = float(self.rev_confidence)
        self.rev_confidence = max(0.0, rc_raw) if math.isfinite(rc_raw) else 0.0
        if self.rev_obs_v2 is not None:
            if isinstance(self.rev_obs_v2, ObsV2Step):
                if self.rev_obs_v2.cv_feat.ndim == 3:
                    # Single-step (1, C, F) -> promote to (1, 1, C, F)
                    self.rev_obs_v2 = stack_obs_v2_steps([_ensure_cpu_1b_step(self.rev_obs_v2, clone=do_copy)], dim=1)
                elif int(self.rev_obs_v2.cv_feat.shape[1]) == 0:
                    self.rev_obs_v2 = None
                else:
                    self.rev_obs_v2 = _ensure_cpu_1b_seq(self.rev_obs_v2, clone=do_copy)
            else:
                steps_r = [_ensure_cpu_1b_step(s, clone=do_copy) for s in self.rev_obs_v2]
                self.rev_obs_v2 = stack_obs_v2_steps(steps_r, dim=1) if steps_r else None
        if self.rev_actions is not None:
            ra = self.rev_actions.detach().to(device="cpu", dtype=torch.float32)
            if ra.ndim == 3 and ra.shape[0] == 1:
                ra = ra.squeeze(0)
            elif ra.ndim == 1:
                ra = ra.unsqueeze(0)
            self.rev_actions = ra.contiguous() if int(ra.shape[0]) > 0 else None
        if self.rev_auth_mask is not None:
            ram = self.rev_auth_mask.detach().to(device="cpu")
            ram = (ram > 0.5) if ram.is_floating_point() else ram.to(dtype=torch.bool)
            if ram.ndim == 3 and ram.shape[0] == 1:
                ram = ram.squeeze(0)
            elif ram.ndim == 1:
                ram = ram.unsqueeze(0)
            self.rev_auth_mask = ram.contiguous() if int(ram.shape[0]) > 0 else None

    @property
    def has_revise_branch(self) -> bool:
        return (
            self.rev_obs_v2 is not None
            and self.rev_actions is not None
            and int(self.rev_obs_v2.cv_feat.shape[1]) > 0
            and int(self.rev_actions.shape[0]) > 0
            and int(self.rev_shock_tau) >= 1
            and float(self.rev_confidence) > 0.0
        )

    @property
    def is_wakeup_branch(self) -> bool:
        return self.has_revise_branch and int(self.rev_shock_kind) >= _SHOCK_WAKE_Y_STEP_ID

    @property
    def ncv(self) -> int:
        return int(self.obs_v2_at_fork.cv_feat.shape[-2])

    @property
    def nmv(self) -> int:
        return int(self.obs_v2_at_fork.mv_feat.shape[-2])

    @property
    def shape_key(self) -> tuple[int, int]:
        return (self.ncv, self.nmv)

    @property
    def prefix_len(self) -> int:
        return len(self.obs_prefix)

    def get_obs_full_seq_cpu(self) -> ObsV2Step:
        """Return cached contiguous `(1, len(obs_prefix) + 1, ...)` CPU `ObsV2Step` (`obs_prefix + [obs_v2_at_fork]`)."""
        sig = (id(self.obs_prefix), len(self.obs_prefix), id(self.obs_v2_at_fork))
        if self._obs_seq_cpu is not None and self._obs_seq_sig == sig:
            return self._obs_seq_cpu
        seq = stack_obs_v2_steps(list(self.obs_prefix) + [self.obs_v2_at_fork], dim=1)
        self._obs_seq_cpu = seq
        self._obs_seq_sig = sig
        return seq

    def get_obs_full_chunk_seq_cpu(self) -> tuple[ObsV2Step, int]:
        """Return `(obs_seq_cpu, chunk_len_eff)` of shape `(1, len(obs_prefix) + chunk_len_eff, ...)`."""
        base = self.get_obs_full_seq_cpu()
        if self.chunk_obs_v2 is None or int(self.chunk_obs_v2.cv_feat.shape[1]) == 0:
            return base, 1
        m_eff = 1 + int(self.chunk_obs_v2.cv_feat.shape[1])
        return _cat_obs_v2_time((base, self.chunk_obs_v2)), m_eff

    @property
    def has_reanalyze_snapshot(self) -> bool:
        return (self.plant_batch_unit is not None) and (self.sim_state_unit is not None)

    @property
    def domain_bucket(self) -> tuple[str, str, bool, str, bool]:
        """Granular domain bucket `(domain, shape, is_blind, family_tag, wired)` for balanced sampling & eviction."""
        ftag = str(getattr(self, "family_tag", "") or getattr(self, "family", "") or "")
        return (self.domain, self.shape, self.prior_mode == "none", ftag, bool(self.wired))

    @property
    def rel_improvement(self) -> float:
        """Scale-invariant relative improvement `max(0, improvement_over_orig) / max(|orig_q|, 0.05)`."""
        imp = max(0.0, float(self.improvement_over_orig))
        if imp <= 0.0 or not math.isfinite(imp):
            return 0.0
        oq = float(self.orig_q)
        denom = max(abs(oq) if math.isfinite(oq) else 0.0, 0.05)
        val = imp / denom
        return val if math.isfinite(val) else 0.0

    def reanalyze_compat_key(self) -> tuple[Any, ...]:
        """Exact structural key guaranteeing safe vectorized `ProcessBatch` + `SimState` concat.

        Drops `len(self.obs_prefix)` (handled natively by `reconstruct_m5_states_for_items` and
        pre-screened `M5State` reuse), unifies `init_m5_state` into terminal `end_has_ctx`,
        excludes `c` keys synthesized safely by `concat_batches` (`trip_lo`, `trip_hi`, `mvf`),
        and normalizes `(nseg=1, fork_tick=0, prefix_exec_len=0)` for pre-frozen `W=1` snapshots
        so fragmented `B=1` GPU calls collapse into dense vectorized batches.
        """
        if not self.has_reanalyze_snapshot:
            return ("no_snapshot", self.ncv, self.nmv)
        b = self.plant_batch_unit
        s = self.sim_state_unit
        assert b is not None and s is not None
        is_pf = bool(self.is_pre_frozen)
        opt_sig = tuple(getattr(s, f.name) is not None for f in fields(SimState))
        mx_w = int(s.mx.shape[1]) if s.mx.ndim >= 2 else 0
        c_keys = tuple(
            sorted(
                (k, tuple(v.shape[1:]))
                for k, v in b.c.items()
                if k not in ("trip_lo", "trip_hi", "mvf")
            )
        )
        has_mech = len(b.mech_groups) > 0
        end_has_ctx = (len(self.obs_prefix) > 0) or (
            self.init_m5_state is not None and bool(self.init_m5_state.has_ctx)
        )
        return (
            int(b.ncv),
            int(b.nmv),
            int(b.nd),
            int(b.nq),
            1 if is_pf else int(b.nseg),
            int(b.dmax),
            tuple(b.P.shape[1:]),
            tuple(b.T.shape[1:]),
            bool(b.wiring_spec is not None),
            bool(b.blind),
            bool(self.unpaired_obs),
            bool(self.quiet),
            bool(is_pf),
            0 if is_pf else int(self.fork_tick),
            str(self.guard_mode),
            mx_w,
            opt_sig,
            c_keys,
            has_mech,
            self.obs_state_unit is not None,
            bool(end_has_ctx),
            0 if is_pf else int(self.prefix_exec_actions.shape[0]),
            int(self.elite_macro.shape[0]),
        )


# ==============================================================================
# Pre-Frozen Snapshot Helpers & Decision-Flip Scoring Utilities
# ==============================================================================
def _symlog_scalar(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        return 0.0
    return math.copysign(math.log1p(abs(xf)), xf)


def _is_all_mechanistic_unit(b: ProcessBatch) -> bool:
    if "K" not in b.lay:
        return True
    if getattr(b, "_has_all_mech", False) is True:
        return True
    if len(b.mech_groups) == 0:
        return False
    if "mrow" in b.c and "prc" in b.c:
        return bool(((b.c["prc"] <= 0) | (b.c["mrow"] > 0)).all().item())
    return False


def can_pre_freeze_snapshot(
    plant_batch_unit: ProcessBatch,
    fork_tick: int,
    *,
    wired: bool,
    prior_mode: str,
    unpaired_obs: bool = False,
    prior: Optional[torch.Tensor] = None,
) -> bool:
    """Return True iff a 1-unit snapshot can be pre-frozen at `fork_tick` with exact bit-parity.

    Restricts pre-freezing strictly to `unwired & prior_mode == "full"` (`W = 1`, no sister-world
    prefix replay needed) while guarding exact tick-dependent physics edge cases:
      - No `wiring_spec` and not `unpaired_obs`.
      - Zero unknown-prior active MVs when `prior` is supplied (unless all-mechanistic).
      - No independent `rb_mode` readback in `c` (depends on exact integer tick `k`).
      - No `cap.expose_obs` with `fork_tick > 0` (`observe()` masks `mv_prev_ach_known` at `k == 0`).
      - No active `FAULT_DRIFT` at `fork_tick` (`FaultSpec.freeze_at` is non-idempotent on active drift).
    """
    if wired or plant_batch_unit.wiring_spec is not None:
        return False
    if unpaired_obs or str(prior_mode) != "full":
        return False
    k_sim = int(fork_tick)
    if k_sim < 0:
        return False
    if "rb_mode" in plant_batch_unit.c:
        return False
    if (
        plant_batch_unit.cap is not None
        and k_sim > 0
        and bool(plant_batch_unit.cap.expose_obs.any().item())
    ):
        return False
    if plant_batch_unit.faults is not None:
        f = plant_batch_unit.faults
        on = f.active & (k_sim >= f.k0) & (k_sim < f.k0 + f.dur)
        if bool((on & (f.kind == FAULT_DRIFT)).any().item()):
            return False
    if prior is not None and not _is_all_mechanistic_unit(plant_batch_unit):
        pr = prior.detach()
        if pr.ndim == 4 and pr.shape[0] == 1:
            pr = pr.squeeze(0)
        if pr.ndim == 3 and int(pr.shape[-1]) >= 3:
            possible = pr[..., 0] > 0.5
            signed = pr[..., 1].abs() > 0.5
            known = pr[..., 2] > 0.5
            active_mv = possible.any(dim=0)
            mv_known = (possible & known & signed).any(dim=0)
            if bool((active_mv & (~mv_known)).any().item()):
                return False
    return True


def pre_freeze_snapshot_batch(
    plant_batch_unit: ProcessBatch,
    fork_tick: int,
) -> ProcessBatch:
    """Freeze a 1-unit `ProcessBatch` at `fork_tick` and shift tick-phase constants so `k = 0` is exact.

    Strips all future segments (`nseg = 1`) and inactive faults, and shifts analyzer sampling phase
    (`an_ph`) and active periodic disturbance phases (`sin_ph`, `per_ph`, `pulse_ph`) by `+fork_tick`
    out-of-place so counterfactual stepping from normalized `fork_tick = 0` reproduces exact causal
    dynamics from `k = fork_tick` bit-for-bit.
    """
    k_sim = int(fork_tick)
    pf = plant_batch_unit.freeze_at(k_sim)
    if pf.faults is not None and not bool(pf.faults.active.any().item()):
        pf.faults = None
    if k_sim != 0:
        c_mut: Optional[dict[str, torch.Tensor]] = None
        if "an_T" in pf.c and "an_ph" in pf.c:
            an_t = pf.c["an_T"]
            if bool((an_t > 0).any().item()):
                c_mut = dict(pf.c) if c_mut is None else c_mut
                c_mut["an_ph"] = torch.where(
                    an_t > 0,
                    torch.remainder(c_mut["an_ph"] + float(k_sim), an_t.clamp_min(1.0)),
                    c_mut["an_ph"],
                )
        if "sin_amp" in pf.c and bool((pf.c["sin_amp"].abs() > 0).any().item()):
            c_mut = dict(pf.c) if c_mut is None else c_mut
            c_mut["sin_ph"] = c_mut["sin_ph"] + c_mut["sin_w"] * float(k_sim)
        if "per_amp" in pf.c and bool((pf.c["per_amp"].abs() > 0).any().item()):
            c_mut = dict(pf.c) if c_mut is None else c_mut
            pw_k = "per_w" if "per_w" in c_mut else "per_freq"
            pp_k = "per_ph" if "per_ph" in c_mut else "per_phase"
            c_mut[pp_k] = c_mut[pp_k] + c_mut[pw_k] * float(k_sim)
        if "pulse_amp" in pf.c and bool((pf.c["pulse_amp"].abs() > 0).any().item()):
            c_mut = dict(pf.c) if c_mut is None else c_mut
            c_mut["pulse_ph"] = c_mut["pulse_ph"] + c_mut["pulse_w"] * float(k_sim)
        if c_mut is not None:
            pf.c = c_mut
    return pf


def compute_top2_margin_rel(
    res: Any,
    *,
    orig_scale_floor: float = 0.05,
) -> list[float]:
    """Compute per-unit relative Q margin between #1 and #2 candidates directly from `ForkSearchResult`.

    Works strictly on existing `ForkSearchResult` outputs (`cand_q`, `cand_survived`, `orig_q`,
    or fallback `cand_scores`) without requiring any edits to `fork_search.py`.
    Returns `1.0` when fewer than 2 candidates exist or when only 1 candidate survived (clear separation).
    """
    cand_q = getattr(res, "cand_q", None)
    is_higher_better = False
    if cand_q is None:
        cand_q = getattr(res, "cand_scores", None)
        is_higher_better = cand_q is not None
    if cand_q is None:
        orig_q = getattr(res, "orig_q", None)
        b_fb = int(orig_q.shape[0]) if isinstance(orig_q, torch.Tensor) and orig_q.ndim >= 1 else 0
        return [1.0] * b_fb

    q_cpu = cand_q.detach().to(device="cpu", dtype=torch.float64)
    if q_cpu.ndim == 1:
        q_cpu = q_cpu.unsqueeze(0)
    b, k = int(q_cpu.shape[0]), int(q_cpu.shape[1])
    if k < 2:
        return [1.0] * b

    cand_surv = getattr(res, "cand_survived", None)
    surv_cpu = (
        cand_surv.detach().to(device="cpu", dtype=torch.bool)
        if isinstance(cand_surv, torch.Tensor) and tuple(cand_surv.shape[:2]) == (b, k)
        else None
    )
    orig_q_t = getattr(res, "orig_q", None)
    orig_vals = (
        orig_q_t.detach().to(device="cpu", dtype=torch.float64).reshape(b).tolist()
        if isinstance(orig_q_t, torch.Tensor) and int(orig_q_t.numel()) == b
        else [0.0] * b
    )

    floor = max(1e-6, float(orig_scale_floor))
    q_lists = q_cpu.tolist()
    surv_lists = surv_cpu.tolist() if surv_cpu is not None else None
    margins: list[float] = []
    for i in range(b):
        row = q_lists[i]
        if surv_lists is not None:
            srow = surv_lists[i]
            surv_vals = [float(v) for v, s in zip(row, srow) if bool(s) and math.isfinite(float(v))]
            if len(surv_vals) == 1:
                margins.append(1.0)
                continue
            pool_vals = surv_vals if len(surv_vals) >= 2 else [float(v) for v in row if math.isfinite(float(v))]
        else:
            pool_vals = [float(v) for v in row if math.isfinite(float(v))]
        if len(pool_vals) < 2:
            margins.append(1.0)
            continue
        pool_vals.sort(reverse=is_higher_better)
        v1, v2 = pool_vals[0], pool_vals[1]
        gap = abs(v2 - v1)
        oq = float(orig_vals[i])
        denom = max(abs(v1), abs(oq) if math.isfinite(oq) else 0.0, floor)
        m_rel = gap / denom
        margins.append(max(0.0, float(m_rel)) if math.isfinite(m_rel) else 1.0)
    return margins


def _extract_item_orig_action(item: SearchReplayItem) -> torch.Tensor:
    if item.cand_actions_t0.ndim == 2 and int(item.cand_actions_t0.shape[0]) >= 1:
        return item.cand_actions_t0[0].detach().to(device="cpu", dtype=torch.float32)
    return torch.zeros((item.nmv,), dtype=torch.float32)


def _extract_item_best_action(item: SearchReplayItem) -> torch.Tensor:
    if item.elite_macro.ndim == 2 and int(item.elite_macro.shape[0]) >= 1:
        return item.elite_macro[0].detach().to(device="cpu", dtype=torch.float32)
    if item.cand_actions_t0.ndim == 2 and int(item.cand_actions_t0.shape[0]) >= 1:
        if (
            item.cand_weights.ndim == 1
            and int(item.cand_weights.shape[0]) == int(item.cand_actions_t0.shape[0])
            and float(item.cand_weights.sum().item()) > 0.0
        ):
            best_k = int(torch.argmax(item.cand_weights).item())
            return item.cand_actions_t0[best_k].detach().to(device="cpu", dtype=torch.float32)
        return item.cand_actions_t0[0].detach().to(device="cpu", dtype=torch.float32)
    return torch.zeros((item.nmv,), dtype=torch.float32)


def compute_decision_flip_score(
    item: SearchReplayItem,
    *,
    mu_new: torch.Tensor,
    v_new: Optional[float],
    age: int,
    rarity: float,
    orig_scale_floor: float = 0.05,
) -> tuple[float, float]:
    """Compute Pillar 2.3 Decision-Flip Likelihood priority score & `drift_orig` for one item.

    Formula:
        score = (
            0.20
            + min(2.0, 2.5 * drift_orig + 1.5 * gap_best)
            + min(1.5, 0.5 * val_err)
            + 0.75 * exp(-top2_margin_rel / 0.05)
            + 0.50 * log1p(min(20.0, 4.0 * rel_imp))
        ) * (1.0 + 0.15 * min(age, 60)) * (0.5 ** unchanged_streak) * rarity
    """
    auth_f = item.auth_mask.detach().to(device="cpu", dtype=torch.float32)
    n_auth = max(1.0, float(auth_f.sum().item()))
    mu_cpu = mu_new.detach().to(device="cpu", dtype=torch.float32).reshape(item.nmv)
    a_orig_old = _extract_item_orig_action(item)
    a_best_old = _extract_item_best_action(item)

    drift_orig = float(((mu_cpu - a_orig_old).abs() * auth_f).sum().item()) / n_auth
    gap_best = float(((mu_cpu - a_best_old).abs() * auth_f).sum().item()) / n_auth
    if not math.isfinite(drift_orig):
        drift_orig = 0.0
    if not math.isfinite(gap_best):
        gap_best = 0.0

    val_err = 0.0
    if v_new is not None and math.isfinite(float(v_new)) and math.isfinite(float(item.target_value)):
        val_err = abs(_symlog_scalar(float(v_new)) - _symlog_scalar(float(item.target_value)))

    margin = float(item.top2_margin_rel)
    if (not math.isfinite(margin)) or margin < 0.0:
        margin = 1.0
    borderline = math.exp(-margin / 0.05)

    imp = max(0.0, float(item.improvement_over_orig))
    if imp <= 0.0 or not math.isfinite(imp):
        rel_imp = 0.0
    else:
        oq = float(item.orig_q)
        denom = max(abs(oq) if math.isfinite(oq) else 0.0, max(1e-6, float(orig_scale_floor)))
        rel_imp = imp / denom
        if not math.isfinite(rel_imp):
            rel_imp = 0.0

    age_clamped = float(min(max(0, int(age)), 60))
    streak = max(0, int(item.unchanged_streak))
    cooldown = 0.5 ** min(streak, 30)
    rar = max(1e-6, float(rarity)) if math.isfinite(float(rarity)) else 1.0

    base_likelihood = (
        0.20
        + min(2.0, 2.5 * drift_orig + 1.5 * gap_best)
        + min(1.5, 0.5 * val_err)
        + 0.75 * borderline
        + 0.50 * math.log1p(min(20.0, 4.0 * rel_imp))
    )
    score = base_likelihood * (1.0 + 0.15 * age_clamped) * cooldown * rar
    if not math.isfinite(score):
        score = 0.0
    return float(score), float(drift_orig)


class ReanalyzeResult(dict):
    """Dict-compatible telemetry container returned by `reanalyze_items` and `maybe_reanalyze`."""

    def __init__(
        self,
        *,
        reanalyze_n: int = 0,
        reanalyze_mean_improv: float = 0.0,
        reanalyze_improved_frac: float = 0.0,
        reanalyze_mean_q_delta: float = 0.0,
        reanalyze_tgt_n: int = 0,
        reanalyze_audit_n: int = 0,
        reanalyze_tgt_change_rate: float = 0.0,
        reanalyze_audit_change_rate: float = 0.0,
        reanalyze_targeting_lift: float = 0.0,
        reanalyze_tgt_improv: float = 0.0,
        reanalyze_audit_improv: float = 0.0,
        reanalyze_subgroups_count: int = 0,
        reanalyze_change_rate: float = 0.0,
        reanalyze_effective_every: int = 0,
    ) -> None:
        super().__init__(
            reanalyze_n=int(reanalyze_n),
            reanalyze_mean_improv=float(reanalyze_mean_improv),
            reanalyze_improved_frac=float(reanalyze_improved_frac),
            reanalyze_mean_q_delta=float(reanalyze_mean_q_delta),
            reanalyze_tgt_n=int(reanalyze_tgt_n),
            reanalyze_audit_n=int(reanalyze_audit_n),
            reanalyze_tgt_change_rate=float(reanalyze_tgt_change_rate),
            reanalyze_audit_change_rate=float(reanalyze_audit_change_rate),
            reanalyze_targeting_lift=float(reanalyze_targeting_lift),
            reanalyze_tgt_improv=float(reanalyze_tgt_improv),
            reanalyze_audit_improv=float(reanalyze_audit_improv),
            reanalyze_subgroups_count=int(reanalyze_subgroups_count),
            reanalyze_change_rate=float(reanalyze_change_rate),
            reanalyze_effective_every=int(reanalyze_effective_every),
        )

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


@dataclass
class PrescreenResult:
    """Zero-simulator batched pre-screen outputs keyed by `id(item)`."""

    mu_new: dict[int, torch.Tensor]
    v_new: dict[int, Optional[float]]
    m5_state_pre_fork: dict[int, M5State]


@dataclass
class TargetedReanalyzeSelection:
    """Disjoint Targeted + Random Audit selection with cached pre-screened `M5State`s."""

    targeted_items: list[SearchReplayItem]
    audit_items: list[SearchReplayItem]
    selected_items: list[SearchReplayItem]
    item_roles: dict[int, str]
    cached_m5_states: dict[int, M5State]
    scores: dict[int, float]
    pool_size: int
    n_eligible: int


# ==============================================================================
# Exact Causal Prefix Reconstruction (Detached & Differentiable Tail)
# ==============================================================================
@dataclass
class PreparedPrefixGroup:
    """Pre-stacked & device-uploaded causal sequence bundle `(B_g, prefix_len + chunk_len, ...)`."""

    prefix_len: int
    idxs: list[int]
    obs_full: ObsV2Step
    prior: torch.Tensor
    dt: torch.Tensor
    init_m5_state: Optional[M5State] = None
    chunk_len: int = 1


@dataclass
class ChunkForwardGroup:
    """Differentiable suffix + dense chunk forward output for one aligned subgroup."""

    idxs: list[int]
    mu_chunk: torch.Tensor                        # (B_g, M_max_g, M) FP32 (with grad!)
    val_logits_chunk: Optional[torch.Tensor]      # (B_g, M_max_g, num_bins) FP32 or None
    st_after_fork: M5State                        # M5State after final chunk tick (or fork when M_max_g == 1)
    obs_tail: ObsV2Step                           # (B_g, g_len + M_max_g, ...) on device
    prior: torch.Tensor                           # (B_g, C, M, 3) on device
    dt: torch.Tensor                              # (B_g,) on device
    st_after_warmup: M5State                      # detached M5State right BEFORE grad tail (5x faster EMA!)
    g_len: int                                    # prefix grad tail length before tau = 0
    chunk_len: int                                # M_max_g >= 1


@dataclass
class PairedPersistReviseGroup:
    """Shared-prefix paired forward outputs for Branch P (verified persist) & Branch R (readback revise)."""

    idxs: list[int]
    mu_root: torch.Tensor                         # (B_g, M) FP32 (with grad!)
    mu_p_tail: Optional[torch.Tensor]             # (B_g, max_t_p, M) FP32 (tau = 1..max_t_p) or None
    mu_r_tail: Optional[torch.Tensor]             # (N_rev, max_t_r, M) FP32 (tau = 1..max_t_r) or None
    has_rev_idx: list[int]                        # row indices in 0..B_g-1 having Branch R
    val_logits_p: Optional[torch.Tensor]          # (B_g, 1 + max_t_p, num_bins) FP32 or None
    st_after_t0: M5State                          # M5State right after tau = 0 (with autograd into intent_h!)
    st_after_warmup: M5State                      # detached M5State right BEFORE grad tail
    obs_pre_root: ObsV2Step                       # (B_g, g_len + 1, ...) on device
    obs_p_tail: Optional[ObsV2Step]               # (B_g, max_t_p, ...) on device or None
    prior: torch.Tensor                           # (B_g, C, M, 3) on device
    dt: torch.Tensor                              # (B_g,) on device
    g_len: int
    max_t_p: int
    max_t_r: int
    st_before_t0: Optional[M5State] = None


def _prefix_group_key(
    item: SearchReplayItem,
    refresh_cadence: Optional[int],
) -> tuple[int, bool, bool, int]:
    """Group key guaranteeing identical `(prefix_len, has_init, has_ctx, refresh_phase)` for exact batching."""
    plen = len(item.obs_prefix)
    st = item.init_m5_state
    if st is None:
        return (plen, False, False, 0)
    tick_val = int(st.tick)
    tick_key = (tick_val % max(1, int(refresh_cadence))) if refresh_cadence is not None else tick_val
    return (plen, True, bool(st.has_ctx), tick_key)


def prepare_obs_prefix_groups(
    items: Sequence[SearchReplayItem],
    *,
    device: Union[str, torch.device],
    refresh_cadence: Optional[int] = None,
    include_chunks: bool = False,
) -> dict[tuple[int, bool, bool, int], PreparedPrefixGroup]:
    """Group shape-homogeneous `items` by `(len(obs_prefix), init_m5_state phase)` and upload ONCE to `device`."""
    if not items:
        return {}
    dev = torch.device(device)
    raw_groups: dict[tuple[int, bool, bool, int], list[int]] = {}
    for idx, it in enumerate(items):
        raw_groups.setdefault(_prefix_group_key(it, refresh_cadence), []).append(idx)

    prepared: dict[tuple[int, bool, bool, int], PreparedPrefixGroup] = {}
    for g_key, idxs in raw_groups.items():
        plen, has_init, _has_ctx, _tick_key = g_key
        if include_chunks:
            seq_pairs = [items[i].get_obs_full_chunk_seq_cpu() for i in idxs]
            m_max_g = max(m_i for _s, m_i in seq_pairs)
            if m_max_g > 1:
                target_t = plen + m_max_g
                obs_full = cat_obs_v2_steps(
                    [_pad_obs_v2_time_to(s, target_t) for s, _m_i in seq_pairs], device=dev
                )
            else:
                obs_full = cat_obs_v2_steps([s for s, _m_i in seq_pairs], device=dev)
        else:
            m_max_g = 1
            obs_full = cat_obs_v2_steps([items[i].get_obs_full_seq_cpu() for i in idxs], device=dev)
        prior_b = torch.stack([items[i].prior for i in idxs], dim=0).to(device=dev, dtype=torch.float32)
        dt_b = torch.tensor([items[i].dt for i in idxs], device=dev, dtype=torch.float32)
        init_st_dev: Optional[M5State] = None
        if has_init:
            init_units = [items[i].init_m5_state for i in idxs]
            assert all(st is not None for st in init_units)
            init_st_cpu = M5State.cat_batch(init_units, dim=0, strict_tick=False)  # type: ignore[arg-type]
            init_st_dev = init_st_cpu.to(device=dev)
            init_st_dev.cached_edge_proj = None
        prepared[g_key] = PreparedPrefixGroup(
            prefix_len=plen,
            idxs=idxs,
            obs_full=obs_full,
            prior=prior_b,
            dt=dt_b,
            init_m5_state=init_st_dev,
            chunk_len=m_max_g,
        )
    return prepared


@torch.no_grad()
def reconstruct_m5_states_for_items(
    policy: M5Policy,
    items: Sequence[SearchReplayItem],
    *,
    device: Union[str, torch.device],
    use_bf16: bool = False,
) -> list[M5State]:
    """Reconstruct exact zero-staleness `M5State` at fork tick `t_f` (BEFORE stepping `t_f`).

    Starts each item from `item.init_m5_state` when present (preserving long-horizon recurrent
    memory across ticks `> max_prefix_len`) or zero-init `policy.init_state(...)` otherwise,
    grouping items by `(ncv, nmv, len(obs_prefix), has_init, has_ctx, tick % refresh)` so prefix
    replays run fully vectorized through `policy.forward_sequence` under `torch.no_grad()`.
    """
    if not items:
        return []
    dev = torch.device(device)
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")
    refresh_cadence = max(1, int(policy.cfg.refresh))

    out_states: list[Optional[M5State]] = [None] * len(items)
    groups: dict[tuple[int, int, int, bool, bool, int], list[int]] = {}
    for idx, it in enumerate(items):
        plen = len(it.obs_prefix)
        if plen <= 0:
            if it.init_m5_state is not None:
                u_st = it.init_m5_state.detach().to(device=dev).clone()
                u_st.cached_edge_proj = None
                out_states[idx] = u_st
            else:
                out_states[idx] = policy.init_state(1, it.ncv, it.nmv, device=dev)
        else:
            _plen, has_init, has_ctx, tick_mod = _prefix_group_key(it, refresh_cadence)
            groups.setdefault((it.ncv, it.nmv, plen, has_init, has_ctx, tick_mod), []).append(idx)

    if groups:
        was_training = policy.training
        policy.eval()
        try:
            for (ncv, nmv, plen, has_init, _has_ctx, _tick_mod), idxs in groups.items():
                seqs = [_slice_obs_v2_time(items[i].get_obs_full_seq_cpu(), 0, plen) for i in idxs]
                obs_seq_b = cat_obs_v2_steps(seqs, device=dev)
                prior_b = torch.stack([items[i].prior for i in idxs], dim=0).to(device=dev, dtype=torch.float32)
                dt_b = torch.tensor([items[i].dt for i in idxs], device=dev, dtype=torch.float32)
                if has_init:
                    init_units = [items[i].init_m5_state for i in idxs]
                    assert all(st is not None for st in init_units)
                    init_st = M5State.cat_batch(init_units, dim=0, strict_tick=False).to(device=dev)  # type: ignore[arg-type]
                    init_st.cached_edge_proj = None
                else:
                    init_st = policy.init_state(len(idxs), ncv, nmv, device=dev)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _mu_pre, _ls_pre, end_st = policy.forward_sequence(
                        obs_seq_b,
                        prior_b,
                        dt_b,
                        init_state=init_st,
                    )
                for loc_j, orig_i in enumerate(idxs):
                    u_st = _select_m5_state_unit(end_st, loc_j)
                    st_init_i = items[orig_i].init_m5_state
                    u_st.tick = (int(st_init_i.tick) if st_init_i is not None else 0) + plen
                    out_states[orig_i] = u_st
        finally:
            policy.train(was_training)

    final_states = [st for st in out_states if st is not None]
    assert len(final_states) == len(items)
    return final_states


@torch.no_grad()
def prescreen_reanalyze_pool(
    policy: M5Policy,
    value_head: Optional[Any],
    items: Sequence[SearchReplayItem],
    *,
    device: Union[str, torch.device],
    use_bf16: bool = False,
) -> PrescreenResult:
    """Zero-simulator batched pre-screen producing `(mu_new, V_new, m5_state_pre_fork)` in one pass.

    Reuses `prepare_obs_prefix_groups` per `(ncv, nmv)` shape so `obs_prefix + [obs_v2_at_fork]`
    is uploaded ONCE to `device`. Runs `forward_sequence` under `torch.no_grad()` + BF16 over
    `obs_prefix` (`0 .. plen - 1`) to capture exact bit-parity `m5_state_pre_fork` (matching
    `reconstruct_m5_states_for_items` identically!), then advances the single fork tick
    `obs_v2_at_fork` to obtain `mu_new` and `V_new`.
    """
    if not items:
        return PrescreenResult(mu_new={}, v_new={}, m5_state_pre_fork={})

    dev = torch.device(device)
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")
    refresh_cadence = max(1, int(policy.cfg.refresh))

    by_shape: dict[tuple[int, int], list[SearchReplayItem]] = {}
    for it in items:
        by_shape.setdefault(it.shape_key, []).append(it)

    mu_out: dict[int, torch.Tensor] = {}
    v_out: dict[int, Optional[float]] = {}
    m5_pre_out: dict[int, M5State] = {}

    was_training = policy.training
    vh_was_training = value_head.training if (value_head is not None and hasattr(value_head, "training")) else None
    policy.eval()
    if value_head is not None and hasattr(value_head, "eval"):
        value_head.eval()
    try:
        for (ncv, nmv), shape_items in by_shape.items():
            prepared = prepare_obs_prefix_groups(
                shape_items,
                device=dev,
                refresh_cadence=refresh_cadence,
                include_chunks=False,
            )
            for g_key, grp in prepared.items():
                plen, has_init, _has_ctx, _tick_key = g_key
                b_g = len(grp.idxs)
                if plen <= 0:
                    if has_init and grp.init_m5_state is not None:
                        st_pre_grp = grp.init_m5_state.detach().clone()
                        st_pre_grp.cached_edge_proj = None
                    else:
                        st_pre_grp = policy.init_state(b_g, ncv, nmv, device=dev)
                else:
                    obs_pre = _slice_obs_v2_time(grp.obs_full, 0, plen)
                    if has_init and grp.init_m5_state is not None:
                        init_st = grp.init_m5_state
                    else:
                        init_st = policy.init_state(b_g, ncv, nmv, device=dev)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        _mu_pre, _ls_pre, st_pre_grp = policy.forward_sequence(
                            obs_pre,
                            grp.prior,
                            grp.dt,
                            init_state=init_st,
                        )

                for loc_j, orig_i in enumerate(grp.idxs):
                    it_i = shape_items[orig_i]
                    u_st = _select_m5_state_unit(st_pre_grp, loc_j)
                    st_init_i = it_i.init_m5_state
                    u_st.tick = (int(st_init_i.tick) if st_init_i is not None else 0) + plen
                    m5_pre_out[id(it_i)] = u_st

                # Single fork tick from exact `st_pre_grp` -> `mu_new` and `V_new`
                obs_fork_seq = _slice_obs_v2_time(grp.obs_full, plen, plen + 1, contiguous=True)
                st_fork_in = st_pre_grp.detach().clone()
                st_fork_in.cached_edge_proj = None
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_f_seq, _ls_f, st_after_fork = policy.forward_sequence(
                        obs_fork_seq,
                        grp.prior,
                        grp.dt,
                        init_state=st_fork_in,
                    )
                mu_new_cpu = (
                    torch.nan_to_num(mu_f_seq[:, 0].float(), nan=0.0, posinf=1.0, neginf=-1.0)
                    .clamp(-1.0, 1.0)
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                )

                v_vals_cpu: Optional[list[float]] = None
                if value_head is not None:
                    obs_fork_step = slice_obs_v2_step(grp.obs_full, plen)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        v_logits = value_head.forward_from_state(policy, st_after_fork.detach(), obs_fork_step)
                        v_pred = value_head.predict_value(v_logits.float())
                    v_vals_cpu = v_pred.detach().reshape(b_g).to(device="cpu", dtype=torch.float32).tolist()

                for loc_j, orig_i in enumerate(grp.idxs):
                    it_i = shape_items[orig_i]
                    mu_out[id(it_i)] = mu_new_cpu[loc_j].clone().contiguous()
                    v_out[id(it_i)] = float(v_vals_cpu[loc_j]) if v_vals_cpu is not None else None
    finally:
        policy.train(was_training)
        if value_head is not None and vh_was_training is not None and hasattr(value_head, "train"):
            value_head.train(vh_was_training)

    return PrescreenResult(mu_new=mu_out, v_new=v_out, m5_state_pre_fork=m5_pre_out)


def forward_items_with_prefix_grad(
    policy: M5Policy,
    items: Sequence[SearchReplayItem],
    *,
    device: Union[str, torch.device],
    use_bf16: bool = False,
    prefix_grad_len: int = 16,
    prepared_groups: Optional[Mapping[Any, PreparedPrefixGroup]] = None,
) -> list[tuple[list[int], torch.Tensor, M5State, ObsV2Step]]:
    """Replay causal prefixes with detached warmup + differentiable tail through `obs_v2_at_fork`.

    All `items` MUST share the same `(ncv, nmv)` shape.
    For each item with prefix length `L`:
      - Starts from `item.init_m5_state` when present (preserving exact long-horizon recurrent
        memory across ticks `> max_prefix_len`), or zero-init `policy.init_state(...)` otherwise.
      - Early prefix `0 .. L - g - 1` (`g = min(L, prefix_grad_len)`) runs under `torch.no_grad()`
        to produce an exact, gauge-consistent detached `M5State` at `t_f - g`.
      - Differentiable tail `obs_prefix[L - g :] + [obs_v2_at_fork]` (length `g + 1`) runs
        WITH gradients enabled through `policy.forward_sequence`, so temporal, channel,
        pair-memory, Transformer, AxialPairMix, and readout parameters ALL receive gradient
        from the fork-tick prediction!

    When `prepared_groups` (from `prepare_obs_prefix_groups`) is provided, reuses the
    already-stacked & device-uploaded `(obs_full, prior, dt, init_m5_state)` tensors directly
    with ZERO duplicate CPU stacking or H2D transfers.

    Returns:
        List of subgroup tuples `(item_indices, mu_fork, st_after_fork, obs_fork_batched)`
        where every subgroup shares exact `(g_len, has_ctx, tick % refresh)` alignment.
    """
    if not items:
        return []
    ncv = items[0].ncv
    nmv = items[0].nmv
    for it in items[1:]:
        if (it.ncv, it.nmv) != (ncv, nmv):
            raise ValueError(
                f"forward_items_with_prefix_grad requires homogeneous (ncv, nmv); "
                f"expected {(ncv, nmv)}, got {(it.ncv, it.nmv)}"
            )

    dev = torch.device(device)
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")
    p_grad = max(0, int(prefix_grad_len))
    refresh_cadence = max(1, int(policy.cfg.refresh))

    groups = (
        prepared_groups
        if prepared_groups is not None
        else prepare_obs_prefix_groups(items, device=dev, refresh_cadence=refresh_cadence)
    )

    # 1. Detached early-prefix warmup per group (reusing already-uploaded GPU tensors!)
    st_by_key: dict[Any, M5State] = {}
    tail_groups: dict[tuple[int, bool, int], list[tuple[Any, PreparedPrefixGroup]]] = {}

    for g_key, grp in groups.items():
        plen = int(grp.prefix_len)
        g_len = min(plen, p_grad)
        e_len = plen - g_len
        init_st_e = (
            grp.init_m5_state.detach()
            if grp.init_m5_state is not None
            else policy.init_state(len(grp.idxs), ncv, nmv, device=dev)
        )
        if e_len <= 0:
            st_e = init_st_e.clone() if grp.init_m5_state is not None else init_st_e
            st_e.cached_edge_proj = None
        else:
            with torch.no_grad():
                obs_seq_e = _slice_obs_v2_time(grp.obs_full, 0, e_len)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _mu_e, _ls_e, end_st_e = policy.forward_sequence(
                        obs_seq_e,
                        grp.prior,
                        grp.dt,
                        init_state=init_st_e,
                        state_only=True,
                        intent_warmup_window=16,
                    )
            st_e = end_st_e.detach()
            st_e.cached_edge_proj = None
        st_by_key[g_key] = st_e
        tail_key = (g_len, bool(st_e.has_ctx), int(st_e.tick) % refresh_cadence)
        tail_groups.setdefault(tail_key, []).append((g_key, grp))

    # 2. Differentiable suffix + fork tick grouped by (g_len, has_ctx, tick % refresh)
    results: list[tuple[list[int], torch.Tensor, M5State, ObsV2Step]] = []
    for (g_len, _has_ctx, _tick_mod), entry_list in tail_groups.items():
        if len(entry_list) == 1:
            gk0, g0 = entry_list[0]
            idxs = list(g0.idxs)
            e0 = g0.prefix_len - g_len
            obs_tail_b = _slice_obs_v2_time(g0.obs_full, e0, g0.prefix_len + 1, contiguous=(e0 > 0))
            prior_g = g0.prior
            dt_g = g0.dt
            st_in_g = st_by_key[gk0]
        else:
            idxs = [orig_i for _gk, g in entry_list for orig_i in g.idxs]
            obs_tail_b = cat_obs_v2_steps(
                [_slice_obs_v2_time(g.obs_full, g.prefix_len - g_len, g.prefix_len + 1) for _gk, g in entry_list],
                device=dev,
            )
            prior_g = torch.cat([g.prior for _gk, g in entry_list], dim=0)
            dt_g = torch.cat([g.dt for _gk, g in entry_list], dim=0)
            st_in_g = M5State.cat_batch(
                [st_by_key[gk] for gk, _g in entry_list],
                dim=0,
                strict_tick=False,
            )

        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            mu_seq, _ls_seq, st_after_fork = policy.forward_sequence(
                obs_tail_b,
                prior_g,
                dt_g,
                init_state=st_in_g,
            )

        mu_fork_g = mu_seq[:, -1].float()
        obs_fork_g = slice_obs_v2_step(obs_tail_b, -1)
        results.append((idxs, mu_fork_g, st_after_fork, obs_fork_g))

    return results


def forward_items_chunk_with_prefix_grad(
    policy: M5Policy,
    items: Sequence[SearchReplayItem],
    *,
    device: Union[str, torch.device],
    use_bf16: bool = False,
    prefix_grad_len: int = 16,
    value_head: Optional[Any] = None,
    compute_value: bool = False,
    prepared_groups: Optional[Mapping[Any, PreparedPrefixGroup]] = None,
) -> list[ChunkForwardGroup]:
    """Replay causal prefixes + dense winner chunks (`M_max >= 1`) with detached warmup & differentiable tail.

    For each item with prefix length `L` and chunk length `M_i >= 1`:
      - Detached early warmup runs on `0 .. L - g - 1` (`g = min(L, prefix_grad_len)`) starting
        from `init_m5_state` (preserving exact long-horizon memory) to produce detached `st_after_warmup`.
      - Differentiable tail runs `policy.forward_sequence` WITH gradients over `g + M_max` ticks
        (`obs_prefix[L - g:] + [obs_v2_at_fork] + chunk_obs_v2`), so `pipe_edge_w`, `glr`/`gru`,
        `pair_mem`, `axial_blocks`, `refine_steps`, and `mu_head` ALL receive dense gradients across
        every valid chunk tick `tau = 0 .. M_i - 1`.
      - When `value_head is not None and compute_value`, computes detached-state DreamerV3 TwoHot
        `val_logits_chunk: (B_g, M_max, num_bins)` across ALL `M_max` chunk ticks without distorting
        policy trunk gradients.
      - Exposes `st_after_warmup` and `obs_tail` on every returned `ChunkForwardGroup` so `engine.py`
        can compute the EMA trust-region anchor over ONLY the `16..24` tail ticks (`5x` faster!).
    """
    if not items:
        return []
    ncv = items[0].ncv
    nmv = items[0].nmv
    for it in items[1:]:
        if (it.ncv, it.nmv) != (ncv, nmv):
            raise ValueError(
                f"forward_items_chunk_with_prefix_grad requires homogeneous (ncv, nmv); "
                f"expected {(ncv, nmv)}, got {(it.ncv, it.nmv)}"
            )

    dev = torch.device(device)
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")
    p_grad = max(0, int(prefix_grad_len))
    refresh_cadence = max(1, int(policy.cfg.refresh))
    want_val = (value_head is not None) and bool(compute_value)

    groups = (
        prepared_groups
        if prepared_groups is not None
        else prepare_obs_prefix_groups(
            items, device=dev, refresh_cadence=refresh_cadence, include_chunks=True
        )
    )

    # 1. Detached early-prefix warmup per group (`0 .. e_len - 1`)
    st_by_key: dict[Any, M5State] = {}
    tail_groups: dict[tuple[int, bool, int], list[tuple[Any, PreparedPrefixGroup]]] = {}

    for g_key, grp in groups.items():
        plen = int(grp.prefix_len)
        g_len = min(plen, p_grad)
        e_len = plen - g_len
        init_st_e = (
            grp.init_m5_state.detach()
            if grp.init_m5_state is not None
            else policy.init_state(len(grp.idxs), ncv, nmv, device=dev)
        )
        if e_len <= 0:
            st_e = init_st_e.clone() if grp.init_m5_state is not None else init_st_e
            st_e.cached_edge_proj = None
        else:
            with torch.no_grad():
                obs_seq_e = _slice_obs_v2_time(grp.obs_full, 0, e_len)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _mu_e, _ls_e, end_st_e = policy.forward_sequence(
                        obs_seq_e,
                        grp.prior,
                        grp.dt,
                        init_state=init_st_e,
                        state_only=True,
                        intent_warmup_window=16,
                    )
            st_e = end_st_e.detach()
            st_e.cached_edge_proj = None
        st_by_key[g_key] = st_e
        tail_key = (g_len, bool(st_e.has_ctx), int(st_e.tick) % refresh_cadence)
        tail_groups.setdefault(tail_key, []).append((g_key, grp))

    # 2. Differentiable suffix + dense chunk forward grouped by `(g_len, has_ctx, tick % refresh)`
    results: list[ChunkForwardGroup] = []
    for (g_len, _has_ctx, _tick_mod), entry_list in tail_groups.items():
        m_max_t = max(max(1, int(g.chunk_len)) for _gk, g in entry_list)
        if len(entry_list) == 1:
            gk0, g0 = entry_list[0]
            idxs = list(g0.idxs)
            e0 = g0.prefix_len - g_len
            obs_tail_b = _slice_obs_v2_time(
                g0.obs_full, e0, g0.prefix_len + m_max_t, contiguous=(e0 > 0)
            )
            prior_g = g0.prior
            dt_g = g0.dt
            st_in_g = st_by_key[gk0]
        else:
            idxs = [orig_i for _gk, g in entry_list for orig_i in g.idxs]
            tail_slices: list[ObsV2Step] = []
            target_tail_len = g_len + m_max_t
            for _gk, g in entry_list:
                e_i = g.prefix_len - g_len
                sl_i = _slice_obs_v2_time(g.obs_full, e_i, g.prefix_len + max(1, int(g.chunk_len)))
                if int(sl_i.cv_feat.shape[1]) < target_tail_len:
                    sl_i = _pad_obs_v2_time_to(sl_i, target_tail_len)
                tail_slices.append(sl_i)
            obs_tail_b = cat_obs_v2_steps(tail_slices, device=dev)
            prior_g = torch.cat([g.prior for _gk, g in entry_list], dim=0)
            dt_g = torch.cat([g.dt for _gk, g in entry_list], dim=0)
            st_in_g = M5State.cat_batch(
                [st_by_key[gk] for gk, _g in entry_list],
                dim=0,
                strict_tick=False,
            )

        v_logits_chunk: Optional[torch.Tensor] = None
        if m_max_t == 1:
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_seq, _ls_seq, st_end = policy.forward_sequence(
                    obs_tail_b,
                    prior_g,
                    dt_g,
                    init_state=st_in_g,
                )
            mu_chunk = mu_seq[:, -1:].float()
            if want_val:
                assert value_head is not None
                st_val_in = st_end.detach() if hasattr(st_end, "detach") else st_end
                obs_fork_g = slice_obs_v2_step(obs_tail_b, -1)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    v_log_0 = value_head.forward_from_state(policy, st_val_in, obs_fork_g)
                v_logits_chunk = v_log_0.float().unsqueeze(1)
        elif want_val and hasattr(value_head, "extract_features_sequence"):
            assert value_head is not None
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_seq, _ls_seq, st_end, aux_c = policy.forward_sequence(
                    obs_tail_b,
                    prior_g,
                    dt_g,
                    init_state=st_in_g,
                    return_paired_aux=True,
                    val_start_tick=g_len,
                )
            mu_chunk = mu_seq[:, -m_max_t:].float()
            obs_chunk_b = _slice_obs_v2_time(obs_tail_b, g_len, g_len + m_max_t)
            feats_bm = value_head.extract_features_sequence(
                aux_c["val_h_all"],
                aux_c["val_ctx_cv"],
                aux_c["val_ctx_mv"],
                aux_c["val_pair_corr_abs"],
                obs_v2_seq=obs_chunk_b,
            )
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                v_logits_chunk = value_head(feats_bm).float()
        elif want_val:
            assert value_head is not None
            # Split cleanly at tau=0 (exact forward & backward parity!) to obtain detached
            # `st_before_fork` with ZERO extra prefix compute, then extract per-tick value features!
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                if g_len > 0:
                    obs_pre_tail = _slice_obs_v2_time(obs_tail_b, 0, g_len)
                    _mu_pre, _ls_pre, st_before_fork = policy.forward_sequence(
                        obs_pre_tail,
                        prior_g,
                        dt_g,
                        init_state=st_in_g,
                    )
                else:
                    st_before_fork = st_in_g
                obs_chunk_b = _slice_obs_v2_time(obs_tail_b, g_len, g_len + m_max_t, contiguous=True)
                mu_chunk_raw, _ls_chunk, st_end = policy.forward_sequence(
                    obs_chunk_b,
                    prior_g,
                    dt_g,
                    init_state=st_before_fork,
                )
            mu_chunk = mu_chunk_raw.float()

            feats_list: list[torch.Tensor] = []
            with torch.no_grad():
                st_v = st_before_fork.detach()
                st_v.cached_edge_proj = None
                for tau in range(m_max_t):
                    obs_tau = slice_obs_v2_step(obs_chunk_b, tau)
                    if tau < m_max_t - 1:
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            _mv, _lsv, st_v = policy.step_act(
                                obs_tau,
                                prior_g,
                                dt_g,
                                st_v,
                                lazy_hist_ring=True,
                            )
                        st_v_feat = st_v
                    else:
                        st_v_feat = st_end.detach()
                    feats_list.append(value_head.extract_features(policy, st_v_feat, obs_tau).detach())
                feats_bm = torch.stack(feats_list, dim=1)  # (B_g, M_max_t, feat_dim)
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                v_logits_chunk = value_head(feats_bm).float()  # (B_g, M_max_t, num_bins)
        else:
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_seq, _ls_seq, st_end = policy.forward_sequence(
                    obs_tail_b,
                    prior_g,
                    dt_g,
                    init_state=st_in_g,
                )
            mu_chunk = mu_seq[:, -m_max_t:].float()

        results.append(
            ChunkForwardGroup(
                idxs=idxs,
                mu_chunk=mu_chunk,
                val_logits_chunk=v_logits_chunk,
                st_after_fork=st_end,
                obs_tail=obs_tail_b,
                prior=prior_g,
                dt=dt_g,
                st_after_warmup=st_in_g,
                g_len=g_len,
                chunk_len=m_max_t,
            )
        )

    return results


def forward_items_paired_persist_revise(
    policy: M5Policy,
    items: Sequence[SearchReplayItem],
    *,
    device: Union[str, torch.device],
    use_bf16: bool = False,
    prefix_grad_len: int = 16,
    value_head: Optional[Any] = None,
    compute_value: bool = False,
    prepared_groups: Optional[Mapping[Any, PreparedPrefixGroup]] = None,
) -> list[PairedPersistReviseGroup]:
    """Shared-prefix paired forward pass for V4.3 Persist-vs-Revise counterfactual distillation.

    Exact 3-step zero-duplication execution per aligned subgroup:
      1. Detached early warmup (`0 .. L - g - 1`) **ONCE** -> `st_after_warmup`.
      2. Differentiable prefix + root tick (`L - g .. L`, ending at `tau = 0`) **ONCE**
         -> `mu_root` AND `st_after_t0` (with autograd cleanly connected into `st_after_t0.intent_h`!).
      3. **ONE** batched tail `forward_sequence` call for BOTH `Branch P` (`tau = 1 .. M_P - 1`)
         AND `Branch R` (`tau = 1 .. tau_s + M_R_tail - 1` for items with `has_revise_branch`)
         starting from `M5State.cat_batch([st_after_t0, st_after_t0[has_rev_idx]])`!
    """
    if not items:
        return []
    ncv = items[0].ncv
    nmv = items[0].nmv
    for it in items[1:]:
        if (it.ncv, it.nmv) != (ncv, nmv):
            raise ValueError(
                f"forward_items_paired_persist_revise requires homogeneous (ncv, nmv); "
                f"expected {(ncv, nmv)}, got {(it.ncv, it.nmv)}"
            )

    dev = torch.device(device)
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")
    p_grad = max(0, int(prefix_grad_len))
    refresh_cadence = max(1, int(policy.cfg.refresh))
    want_val = (value_head is not None) and bool(compute_value)

    groups = (
        prepared_groups
        if prepared_groups is not None
        else prepare_obs_prefix_groups(
            items, device=dev, refresh_cadence=refresh_cadence, include_chunks=False
        )
    )

    # Step 1: Detached early warmup (0 .. L - g - 1) ONCE per group
    st_by_key: dict[Any, M5State] = {}
    tail_groups: dict[tuple[int, bool, int], list[tuple[Any, PreparedPrefixGroup]]] = {}

    for g_key, grp in groups.items():
        plen = int(grp.prefix_len)
        g_len = min(plen, p_grad)
        e_len = plen - g_len
        init_st_e = (
            grp.init_m5_state.detach()
            if grp.init_m5_state is not None
            else policy.init_state(len(grp.idxs), ncv, nmv, device=dev)
        )
        if e_len <= 0:
            st_e = init_st_e.clone() if grp.init_m5_state is not None else init_st_e
            st_e.cached_edge_proj = None
        else:
            with torch.no_grad():
                obs_seq_e = _slice_obs_v2_time(grp.obs_full, 0, e_len)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _mu_e, _ls_e, end_st_e = policy.forward_sequence(
                        obs_seq_e,
                        grp.prior,
                        grp.dt,
                        init_state=init_st_e,
                        state_only=True,
                        intent_warmup_window=16,
                    )
            st_e = end_st_e.detach()
            st_e.cached_edge_proj = None
        st_by_key[g_key] = st_e
        tail_key = (g_len, bool(st_e.has_ctx), int(st_e.tick) % refresh_cadence)
        tail_groups.setdefault(tail_key, []).append((g_key, grp))

    results: list[PairedPersistReviseGroup] = []
    for (g_len, _has_ctx, _tick_mod), entry_list in tail_groups.items():
        if len(entry_list) == 1:
            gk0, g0 = entry_list[0]
            idxs_all = list(g0.idxs)
            e0 = g0.prefix_len - g_len
            obs_pre_root_all = _slice_obs_v2_time(g0.obs_full, e0, g0.prefix_len + 1, contiguous=(e0 > 0))
            prior_all = g0.prior
            dt_all = g0.dt
            st_warmup_all = st_by_key[gk0]
        else:
            idxs_all = [orig_i for _gk, g in entry_list for orig_i in g.idxs]
            obs_pre_root_all = cat_obs_v2_steps(
                [_slice_obs_v2_time(g.obs_full, g.prefix_len - g_len, g.prefix_len + 1) for _gk, g in entry_list],
                device=dev,
            )
            prior_all = torch.cat([g.prior for _gk, g in entry_list], dim=0)
            dt_all = torch.cat([g.dt for _gk, g in entry_list], dim=0)
            st_warmup_all = M5State.cat_batch(
                [st_by_key[gk] for gk, _g in entry_list],
                dim=0,
                strict_tick=False,
            )

        # Only split nominal (M_P <= 6) vs long-delay (M_P > 6) when BOTH sides have >= 2 items
        # (prevents micro-fragmentation while keeping nominal items from paying an extra slow refresh!)
        p_lens_all = [
            (
                int(items[i].chunk_obs_v2.cv_feat.shape[1])  # type: ignore[union-attr]
                if (
                    items[i].chunk_obs_v2 is not None
                    and int(items[i].chunk_len) > 1
                    and int(items[i].chunk_obs_v2.cv_feat.shape[1]) > 0  # type: ignore[union-attr]
                )
                else 0
            )
            for i in idxs_all
        ]
        nom_pos = [pos_i for pos_i, pl_i in enumerate(p_lens_all) if pl_i <= 5]
        ld_pos = [pos_i for pos_i, pl_i in enumerate(p_lens_all) if pl_i > 5]
        if len(nom_pos) >= 2 and len(ld_pos) >= 2:
            sub_pos_lists = [nom_pos, ld_pos]
        else:
            sub_pos_lists = [list(range(len(idxs_all)))]

        can_fuse_snap = (getattr(policy.cfg, "temporal_mode", "gated_linear") == "gated_linear")
        use_vec_val = want_val and hasattr(value_head, "extract_features_sequence")

        for sub_pos in sub_pos_lists:
            if len(sub_pos) == len(idxs_all):
                idxs = idxs_all
                obs_pre_root = obs_pre_root_all
                prior_g = prior_all
                dt_g = dt_all
                st_warmup = st_warmup_all
            else:
                sub_t = torch.tensor(sub_pos, device=dev, dtype=torch.long)
                idxs = [idxs_all[p] for p in sub_pos]
                obs_pre_root = select_obs_v2_step(obs_pre_root_all, sub_t, device=dev)
                prior_g = prior_all.index_select(0, sub_t)
                dt_g = dt_all.index_select(0, sub_t)
                st_warmup = st_warmup_all.index_select(sub_t, dim=0)

            ord_items = [items[i] for i in idxs]
            b_g = len(ord_items)
            has_rev_idx = [row_i for row_i, it in enumerate(ord_items) if it.has_revise_branch]
            max_t_p = max(
                (
                    int(it.chunk_obs_v2.cv_feat.shape[1])  # type: ignore[union-attr]
                    if (
                        it.chunk_obs_v2 is not None
                        and int(it.chunk_len) > 1
                        and int(it.chunk_obs_v2.cv_feat.shape[1]) > 0  # type: ignore[union-attr]
                    )
                    else 0
                )
                for it in ord_items
            )
            max_t_r = max(
                (int(ord_items[r_i].rev_obs_v2.cv_feat.shape[1]) for r_i in has_rev_idx),  # type: ignore[union-attr]
                default=0,
            )

            obs_p_tail_dev: Optional[ObsV2Step] = None
            if max_t_p > 0:
                p_obs_cpu: list[ObsV2Step] = []
                for it in ord_items:
                    if it.chunk_obs_v2 is not None and int(it.chunk_len) > 1 and int(it.chunk_obs_v2.cv_feat.shape[1]) > 0:
                        seq_p = it.chunk_obs_v2
                    else:
                        seq_p = stack_obs_v2_steps([it.obs_v2_at_fork], dim=1)
                    p_obs_cpu.append(_pad_obs_v2_time_to(seq_p, max_t_p))
                obs_p_tail_dev = cat_obs_v2_steps(p_obs_cpu, device=dev)

            obs_r_tail_dev: Optional[ObsV2Step] = None
            if max_t_r > 0 and has_rev_idx:
                r_obs_cpu: list[ObsV2Step] = []
                for r_i in has_rev_idx:
                    seq_r = ord_items[r_i].rev_obs_v2
                    assert seq_r is not None
                    r_obs_cpu.append(_pad_obs_v2_time_to(seq_r, max_t_r))
                obs_r_tail_dev = cat_obs_v2_steps(r_obs_cpu, device=dev)

            mu_p_tail: Optional[torch.Tensor] = None
            mu_r_tail: Optional[torch.Tensor] = None
            v_logits_p: Optional[torch.Tensor] = None
            st_before_t0: Optional[M5State] = None

            if can_fuse_snap or (not has_rev_idx) or (max_t_p == 0):
                # FUSED SINGLE-PASS BRANCH P (obs_pre_root + obs_p_tail in ONE forward_sequence call!)
                # Extracts exact autograd-connected `st_after_t0` at tick `g_len` AND vectorized value features
                # with ZERO `policy.step_act` loop, followed by tiny unpadded Branch R ONLY on `has_rev_idx`!
                obs_p_full = (
                    _cat_obs_v2_time((obs_pre_root, obs_p_tail_dev))
                    if (max_t_p > 0 and obs_p_tail_dev is not None)
                    else obs_pre_root
                )
                ema_snap_tk = (g_len - 1) if g_len >= 1 else None
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_p_all, _ls_p_all, _st_p_end, aux_p = policy.forward_sequence(
                        obs_p_full,
                        prior_g,
                        dt_g,
                        init_state=st_warmup,
                        return_paired_aux=True,
                        snapshot_tick=g_len,
                        val_start_tick=(g_len if use_vec_val else None),
                        ema_snapshot_tick=ema_snap_tk,
                    )
                mu_root = mu_p_all[:, g_len].float()
                if max_t_p > 0:
                    mu_p_tail = mu_p_all[:, g_len + 1 :].float()
                st_after_t0 = aux_p["snapshot_state"]
                st_before_t0 = (
                    st_warmup.detach() if g_len == 0 else aux_p.get("ema_snapshot_state")
                )

                if obs_r_tail_dev is not None and has_rev_idx:
                    rev_idx_t = torch.tensor(has_rev_idx, device=dev, dtype=torch.long)
                    st_r_in = st_after_t0.index_select(rev_idx_t, dim=0)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        mu_r_all, _ls_r_all, _st_r_end = policy.forward_sequence(
                            obs_r_tail_dev,
                            prior_g.index_select(0, rev_idx_t),
                            dt_g.index_select(0, rev_idx_t),
                            init_state=st_r_in,
                        )
                    mu_r_tail = mu_r_all.float()

                if want_val:
                    assert value_head is not None
                    if use_vec_val and "val_h_all" in aux_p:
                        obs_val_seq = _slice_obs_v2_time(obs_p_full, g_len, g_len + 1 + max_t_p)
                        feats_bm = value_head.extract_features_sequence(
                            aux_p["val_h_all"],
                            aux_p["val_ctx_cv"],
                            aux_p["val_ctx_mv"],
                            aux_p["val_pair_corr_abs"],
                            obs_v2_seq=obs_val_seq,
                        )
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            v_logits_p = value_head(feats_bm).float()
                    else:
                        obs_root_step = slice_obs_v2_step(obs_pre_root, -1)
                        with torch.no_grad():
                            st_v = st_after_t0.detach()
                            st_v.cached_edge_proj = None
                            feats_list: list[torch.Tensor] = [
                                value_head.extract_features(policy, st_v, obs_root_step).detach()
                            ]
                            if max_t_p > 0 and obs_p_tail_dev is not None:
                                for tau_idx in range(max_t_p):
                                    obs_tau = slice_obs_v2_step(obs_p_tail_dev, tau_idx)
                                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                                        _mv, _lsv, st_v = policy.step_act(
                                            obs_tau, prior_g, dt_g, st_v, lazy_hist_ring=True
                                        )
                                    feats_list.append(value_head.extract_features(policy, st_v, obs_tau).detach())
                            feats_bm = torch.stack(feats_list, dim=1)
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            v_logits_p = value_head(feats_bm).float()
            else:
                # Legacy gru_ms fallback when both Branch P tail and Branch R tail are active
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_pre_root, _ls_pre_root, st_after_t0 = policy.forward_sequence(
                        obs_pre_root,
                        prior_g,
                        dt_g,
                        init_state=st_warmup,
                    )
                mu_root = mu_pre_root[:, -1].float()
                aux_tail_p: Optional[dict[str, Any]] = None
                if max_t_p > 0 and obs_p_tail_dev is not None:
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        if use_vec_val:
                            mu_p_raw, _ls_p, _st_p, aux_tail_p = policy.forward_sequence(
                                obs_p_tail_dev,
                                prior_g,
                                dt_g,
                                init_state=st_after_t0,
                                return_paired_aux=True,
                                val_start_tick=0,
                            )
                        else:
                            mu_p_raw, _ls_p, _st_p = policy.forward_sequence(
                                obs_p_tail_dev,
                                prior_g,
                                dt_g,
                                init_state=st_after_t0,
                            )
                    mu_p_tail = mu_p_raw.float()
                if obs_r_tail_dev is not None and has_rev_idx:
                    rev_idx_t = torch.tensor(has_rev_idx, device=dev, dtype=torch.long)
                    st_r_in = st_after_t0.index_select(rev_idx_t, dim=0)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        mu_r_raw, _ls_r, _st_r = policy.forward_sequence(
                            obs_r_tail_dev,
                            prior_g.index_select(0, rev_idx_t),
                            dt_g.index_select(0, rev_idx_t),
                            init_state=st_r_in,
                        )
                    mu_r_tail = mu_r_raw.float()
                if want_val:
                    assert value_head is not None
                    obs_root_step = slice_obs_v2_step(obs_pre_root, -1)
                    with torch.no_grad():
                        f_root = value_head.extract_features(policy, st_after_t0.detach(), obs_root_step).detach()
                        if max_t_p > 0 and obs_p_tail_dev is not None and aux_tail_p is not None and use_vec_val:
                            f_tail = value_head.extract_features_sequence(
                                aux_tail_p["val_h_all"],
                                aux_tail_p["val_ctx_cv"],
                                aux_tail_p["val_ctx_mv"],
                                aux_tail_p["val_pair_corr_abs"],
                                obs_v2_seq=obs_p_tail_dev,
                            )
                            feats_bm = torch.cat((f_root.unsqueeze(1), f_tail), dim=1)
                        else:
                            st_v = st_after_t0.detach()
                            st_v.cached_edge_proj = None
                            feats_list = [f_root]
                            if max_t_p > 0 and obs_p_tail_dev is not None:
                                for tau_idx in range(max_t_p):
                                    obs_tau = slice_obs_v2_step(obs_p_tail_dev, tau_idx)
                                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                                        _mv, _lsv, st_v = policy.step_act(
                                            obs_tau, prior_g, dt_g, st_v, lazy_hist_ring=True
                                        )
                                    feats_list.append(value_head.extract_features(policy, st_v, obs_tau).detach())
                            feats_bm = torch.stack(feats_list, dim=1)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        v_logits_p = value_head(feats_bm).float()

            results.append(
                PairedPersistReviseGroup(
                    idxs=idxs,
                    mu_root=mu_root,
                    mu_p_tail=mu_p_tail,
                    mu_r_tail=mu_r_tail,
                    has_rev_idx=has_rev_idx,
                    val_logits_p=v_logits_p,
                    st_after_t0=st_after_t0,
                    st_after_warmup=st_warmup,
                    obs_pre_root=obs_pre_root,
                    obs_p_tail=obs_p_tail_dev,
                    prior=prior_g,
                    dt=dt_g,
                    g_len=g_len,
                    max_t_p=max_t_p,
                    max_t_r=max_t_r,
                    st_before_t0=st_before_t0,
                )
            )

    return results


# ==============================================================================
# Signature-Safe Invocation Adapter for `search_at_fork`
# ==============================================================================
def invoke_search_at_fork(
    search_fn: Callable[..., Any],
    *,
    policy: M5Policy,
    value_head: Optional[Any],
    batch: ProcessBatch,
    sim_state: SimState,
    obs_state: ObsV2State,
    m5_state: M5State,
    prev_req: torch.Tensor,
    prior: torch.Tensor,
    dt: torch.Tensor,
    fork_tick: int,
    search_cfg: Any,
    unpaired_obs: bool,
    prefix_exec_actions: Optional[torch.Tensor] = None,
    prefix_true_obs_y: Optional[torch.Tensor] = None,
    prefix_valid_cv: Optional[torch.Tensor] = None,
    bootstrap_weight: float = 0.0,
    elite_macro_prev: Optional[torch.Tensor] = None,
    device: Union[str, torch.device] = "cpu",
    use_bf16: bool = False,
    seed: int = 0,
    guard_mode: str = "adaptive_fast",
    calm: bool = False,
    force_full_eval: bool = False,
) -> "ForkSearchResult":
    """Invoke `search_at_fork` cleanly with exact signature-filtered keyword mapping.

    Propagates `bootstrap_weight`, `use_bf16`, and `guard_mode` into a shallow copy of
    `search_cfg` when those fields live on `SearchConfig` (matching `aio.m5_search.fork_search`),
    while also forwarding them directly if a custom `search_fn` accepts them as keyword arguments.
    """
    sig = inspect.signature(search_fn)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    eff_cfg = search_cfg
    if search_cfg is not None:
        updates: dict[str, Any] = {}
        if hasattr(search_cfg, "bootstrap_weight"):
            updates["bootstrap_weight"] = float(bootstrap_weight)
        if hasattr(search_cfg, "use_bf16"):
            updates["use_bf16"] = bool(use_bf16)
        if hasattr(search_cfg, "guard_mode"):
            updates["guard_mode"] = str(guard_mode)
        if bool(force_full_eval) and hasattr(search_cfg, "adaptive_compute_alloc"):
            updates["adaptive_compute_alloc"] = False
        if updates:
            if is_dataclass(search_cfg) and not isinstance(search_cfg, type):
                eff_cfg = dc_replace(search_cfg, **updates)
            else:
                eff_cfg = copy.copy(search_cfg)
                for k_u, v_u in updates.items():
                    setattr(eff_cfg, k_u, v_u)

    canonical: dict[str, Any] = {
        "policy": policy,
        "value_head": value_head,
        "batch": batch,
        "sim_state": sim_state,
        "obs_state": obs_state,
        "m5_state": m5_state,
        "prev_req": prev_req,
        "prior": prior,
        "dt": dt,
        "fork_tick": int(fork_tick),
        "cfg": eff_cfg,
        "unpaired_obs": bool(unpaired_obs),
        "prefix_exec_actions": prefix_exec_actions,
        "prefix_true_obs_y": prefix_true_obs_y,
        "prefix_valid_cv": prefix_valid_cv,
        "bootstrap_weight": float(bootstrap_weight),
        "elite_macro_prev": elite_macro_prev,
        "device": torch.device(device),
        "use_bf16": bool(use_bf16),
        "search_seed": int(seed),
        "guard_mode": str(guard_mode),
        "calm": bool(calm),
        "force_full_eval": bool(force_full_eval),
    }

    if has_varkw:
        # Also honor explicit named parameter aliases if present alongside **kwargs
        aliases: dict[str, str] = {
            "search_cfg": "cfg",
            "config": "cfg",
            "plant_batch": "batch",
            "process_batch": "batch",
            "state": "sim_state",
            "sim_state_fork": "sim_state",
            "obs_v2_state": "obs_state",
            "obs_state_fork": "obs_state",
            "policy_state": "m5_state",
            "m5_state_fork": "m5_state",
            "prev_req_fork": "prev_req",
            "k_fork": "fork_tick",
            "k_sim": "fork_tick",
            "tick": "fork_tick",
            "k": "fork_tick",
            "unpaired": "unpaired_obs",
            "critic": "value_head",
            "bf16": "use_bf16",
            "seed": "search_seed",
            "prev_elite_macro": "elite_macro_prev",
            "warm_macro": "elite_macro_prev",
            "exec_actions_prefix": "prefix_exec_actions",
            "hist_exec_actions": "prefix_exec_actions",
            "true_obs_y_prefix": "prefix_true_obs_y",
            "hist_obs_y": "prefix_true_obs_y",
            "valid_cv_prefix": "prefix_valid_cv",
            "hist_valid_cv": "prefix_valid_cv",
        }
        call_kw = dict(canonical)
        for alias_k, canon_k in aliases.items():
            if alias_k in params and canon_k not in params:
                call_kw[alias_k] = call_kw.pop(canon_k)
        return search_fn(**call_kw)

    # Strict parameter matching with alias resolution
    alias_lookup: dict[str, tuple[str, ...]] = {
        "policy": ("policy",),
        "value_head": ("value_head", "critic"),
        "batch": ("batch", "plant_batch", "process_batch"),
        "sim_state": ("sim_state", "state", "sim_state_fork"),
        "obs_state": ("obs_state", "obs_v2_state", "obs_state_fork"),
        "m5_state": ("m5_state", "policy_state", "m5_state_fork"),
        "prev_req": ("prev_req", "prev_req_fork"),
        "prior": ("prior",),
        "dt": ("dt",),
        "fork_tick": ("fork_tick", "k_fork", "k_sim", "tick", "k"),
        "cfg": ("cfg", "search_cfg", "config"),
        "unpaired_obs": ("unpaired_obs", "unpaired"),
        "prefix_exec_actions": ("prefix_exec_actions", "exec_actions_prefix", "hist_exec_actions", "prefix_actions"),
        "prefix_true_obs_y": ("prefix_true_obs_y", "true_obs_y_prefix", "hist_obs_y", "prefix_obs_y"),
        "prefix_valid_cv": ("prefix_valid_cv", "valid_cv_prefix", "hist_valid_cv"),
        "bootstrap_weight": ("bootstrap_weight", "tail_bootstrap_weight"),
        "elite_macro_prev": ("elite_macro_prev", "prev_elite_macro", "warm_macro"),
        "device": ("device",),
        "use_bf16": ("use_bf16", "bf16"),
        "search_seed": ("search_seed", "seed"),
        "guard_mode": ("guard_mode",),
        "calm": ("calm",),
        "force_full_eval": ("force_full_eval",),
    }

    filtered_kw: dict[str, Any] = {}
    for canon_k, names in alias_lookup.items():
        for nm in names:
            if nm in params:
                filtered_kw[nm] = canonical[canon_k]
                break
    return search_fn(**filtered_kw)


# ==============================================================================
# Vectorized Reanalyze Runner
# ==============================================================================
def _run_reanalyze_subgroup(
    items_sub: Sequence[SearchReplayItem],
    *,
    policy: M5Policy,
    value_head: Optional[Any],
    search_fn: Callable[..., Any],
    search_cfg: Any,
    device: torch.device,
    seed: int,
    current_iter: Optional[int],
    bootstrap_weight: float,
    use_bf16: bool,
    cached_m5_states: Optional[Mapping[int, M5State]] = None,
    item_roles: Optional[Mapping[int, str]] = None,
    orig_scale_floor: float = 0.05,
) -> dict[str, Any]:
    """Execute one structurally-compatible vectorized Reanalyze subgroup on `device`."""
    n = len(items_sub)
    if n == 0:
        return {
            "n": 0,
            "improv_sum": 0.0,
            "improved_cnt": 0,
            "q_delta_sum": 0.0,
            "changed_cnt": 0,
            "tgt_n": 0,
            "tgt_changed": 0,
            "tgt_improv_sum": 0.0,
            "audit_n": 0,
            "audit_changed": 0,
            "audit_improv_sum": 0.0,
        }

    sim_dev = device if device.type == "cuda" else torch.device("cpu")

    # Reuse cached pre-screened `M5State` when provided (skipping redundant prefix replay!),
    # reconstructing ONLY missing items (e.g., random audit draws outside the pre-screen pool).
    if cached_m5_states is not None:
        m5_units_opt: list[Optional[M5State]] = [None] * n
        missing_pos: list[int] = []
        missing_items: list[SearchReplayItem] = []
        for idx_s, it_s in enumerate(items_sub):
            st_c = cached_m5_states.get(id(it_s))
            if st_c is None:
                st_c = cached_m5_states.get(it_s.item_id)
            if st_c is not None:
                u_c = st_c.detach().to(device=device).clone()
                u_c.cached_edge_proj = None
                m5_units_opt[idx_s] = u_c
            else:
                missing_pos.append(idx_s)
                missing_items.append(it_s)
        if missing_items:
            rebuilt = reconstruct_m5_states_for_items(
                policy, missing_items, device=device, use_bf16=use_bf16
            )
            for pos_i, st_r in zip(missing_pos, rebuilt):
                m5_units_opt[pos_i] = st_r
        m5_units = [st for st in m5_units_opt if st is not None]
        assert len(m5_units) == n
    else:
        m5_units = reconstruct_m5_states_for_items(policy, items_sub, device=device, use_bf16=use_bf16)
    m5_state_b = M5State.cat_batch(m5_units, dim=0, strict_tick=False)

    # Concatenate ProcessBatch and SimState snapshots cleanly
    if n == 1:
        assert items_sub[0].plant_batch_unit is not None and items_sub[0].sim_state_unit is not None
        batch_b = items_sub[0].plant_batch_unit.to(sim_dev)
        sim_state_b = items_sub[0].sim_state_unit.to(sim_dev)
    else:
        batch_units = [it.plant_batch_unit for it in items_sub]
        sim_units = [it.sim_state_unit for it in items_sub]
        assert all(b is not None for b in batch_units) and all(s is not None for s in sim_units)
        batch_b = concat_wired_batches(batch_units).to(sim_dev)  # type: ignore[arg-type]
        sim_state_b = concat_sim_states(sim_units).to(sim_dev)  # type: ignore[arg-type]

    if all(it.obs_state_unit is not None for it in items_sub):
        obs_state_b = cat_obs_v2_states([it.obs_state_unit for it in items_sub], device=device)  # type: ignore[arg-type]
    else:
        obs_state_b = init_obs_v2_state(n, items_sub[0].ncv, items_sub[0].nmv, device=device, dtype=torch.float32)

    prev_req_b = torch.stack([it.prev_req_unit for it in items_sub], dim=0).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
    prior_b = torch.stack([it.prior for it in items_sub], dim=0).to(device=device, dtype=torch.float32)
    dt_b = torch.tensor([it.dt for it in items_sub], device=device, dtype=torch.float32)

    is_pf = bool(items_sub[0].is_pre_frozen)
    eff_fork_tick = 0 if is_pf else int(items_sub[0].fork_tick)

    # Belief-set prefix history tensors `(B, T_pre, ...)` (omitted for pre-frozen W=1 snapshots)
    if is_pf:
        prefix_act_b: Optional[torch.Tensor] = None
        prefix_y_b: Optional[torch.Tensor] = None
        prefix_v_b: Optional[torch.Tensor] = None
    else:
        prefix_act_b = torch.stack([it.prefix_exec_actions for it in items_sub], dim=0).to(device=device, dtype=torch.float32)
        prefix_y_b = torch.stack([it.prefix_true_obs_y for it in items_sub], dim=0).to(device=device, dtype=torch.float32)
        prefix_v_b = torch.stack([it.prefix_valid_cv for it in items_sub], dim=0).to(device=device, dtype=torch.bool)

    elite_prev_b: Optional[torch.Tensor] = None
    if items_sub[0].elite_macro.numel() > 0:
        elite_prev_b = torch.stack([it.elite_macro for it in items_sub], dim=0).to(device=device, dtype=torch.float32)

    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            res = invoke_search_at_fork(
                search_fn,
                policy=policy,
                value_head=value_head,
                batch=batch_b,
                sim_state=sim_state_b,
                obs_state=obs_state_b,
                m5_state=m5_state_b,
                prev_req=prev_req_b,
                prior=prior_b,
                dt=dt_b,
                fork_tick=eff_fork_tick,
                search_cfg=search_cfg,
                unpaired_obs=bool(items_sub[0].unpaired_obs),
                prefix_exec_actions=prefix_act_b,
                prefix_true_obs_y=prefix_y_b,
                prefix_valid_cv=prefix_v_b,
                bootstrap_weight=float(bootstrap_weight),
                elite_macro_prev=elite_prev_b,
                device=device,
                use_bf16=use_bf16,
                seed=int(seed),
                guard_mode=str(items_sub[0].guard_mode),
                calm=bool(items_sub[0].quiet),
            )
    finally:
        policy.train(was_training)

    # Batch-transfer all subgroup outputs to CPU once (eliminates O(N) per-item CUDA syncs)
    orig_q_vals = res.orig_q.detach().to(device="cpu", dtype=torch.float32).tolist()
    best_q_vals = res.best_q.detach().to(device="cpu", dtype=torch.float32).tolist()
    improv_vals = res.improvement_over_orig.detach().to(device="cpu", dtype=torch.float32).tolist()
    conf_vals = res.sample_confidence.detach().to(device="cpu", dtype=torch.float32).tolist()
    tval_vals = res.target_value.detach().to(device="cpu", dtype=torch.float32).tolist()
    cand_t0_cpu = res.cand_actions_t0.detach().to(device="cpu", dtype=torch.float32)
    cand_w_cpu = res.cand_weights.detach().to(device="cpu", dtype=torch.float32)
    elite_cpu = res.elite_macro.detach().to(device="cpu", dtype=torch.float32)
    top2_margin_vals = compute_top2_margin_rel(res, orig_scale_floor=orig_scale_floor)

    res_best_act = getattr(res, "best_action", None)
    best_act_cpu = (
        res_best_act.detach().to(device="cpu", dtype=torch.float32)
        if isinstance(res_best_act, torch.Tensor) and res_best_act.ndim == 2 and int(res_best_act.shape[0]) == n
        else None
    )

    res_cand_surv = getattr(res, "cand_survived", None)
    res_best_idx = getattr(res, "best_idx", None)
    new_best_surv_list: Optional[list[bool]] = None
    if (
        isinstance(res_cand_surv, torch.Tensor)
        and isinstance(res_best_idx, torch.Tensor)
        and res_cand_surv.ndim == 2
        and int(res_cand_surv.shape[0]) == n
        and int(res_best_idx.numel()) == n
    ):
        cs_cpu = res_cand_surv.detach().to(device="cpu", dtype=torch.bool)
        bi_cpu = res_best_idx.detach().to(device="cpu", dtype=torch.long).reshape(n)
        k_cs = int(cs_cpu.shape[1])
        bi_safe = bi_cpu.clamp(0, max(0, k_cs - 1))
        new_best_surv_list = [bool(cs_cpu[i, int(bi_safe[i].item())].item()) for i in range(n)]

    res_ca = getattr(res, "chunk_actions", None)
    res_cam = getattr(res, "chunk_auth_mask", None)
    res_cvt = getattr(res, "chunk_value_targets", None)
    res_cvm = getattr(res, "chunk_valid_mask", None)
    res_cobs = getattr(res, "chunk_obs_v2", None)
    has_res_chunks = res_ca is not None and res_cvm is not None
    ca_cpu = res_ca.detach().to(device="cpu", dtype=torch.float32) if has_res_chunks else None
    cam_cpu = res_cam.detach().to(device="cpu", dtype=torch.bool) if (has_res_chunks and res_cam is not None) else None
    cvt_cpu = res_cvt.detach().to(device="cpu", dtype=torch.float32) if (has_res_chunks and res_cvt is not None) else None
    cvm_cpu = res_cvm.detach().to(device="cpu", dtype=torch.bool) if has_res_chunks else None
    cobs_seq_cpu = (
        obs_v2_step_to_cpu(stack_obs_v2_steps(res_cobs, dim=1))
        if (has_res_chunks and res_cobs is not None and len(res_cobs) > 0)
        else None
    )

    res_ra = getattr(res, "rev_actions", None)
    res_ram = getattr(res, "rev_auth_mask", None)
    res_rvm = getattr(res, "rev_valid_mask", None)
    res_robs = getattr(res, "rev_obs_v2", None)
    res_rtau = getattr(res, "rev_shock_tau", None)
    res_rkind = getattr(res, "rev_shock_kind", None)
    res_rconf = getattr(res, "rev_confidence", None)
    has_res_rev = (
        res_ra is not None
        and res_rvm is not None
        and res_robs is not None
        and len(res_robs) > 0
        and res_rtau is not None
        and res_rconf is not None
    )
    ra_cpu = res_ra.detach().to(device="cpu", dtype=torch.float32) if has_res_rev else None
    ram_cpu = res_ram.detach().to(device="cpu", dtype=torch.bool) if (has_res_rev and res_ram is not None) else None
    rvm_cpu = res_rvm.detach().to(device="cpu", dtype=torch.bool) if has_res_rev else None
    rtau_list = res_rtau.detach().to(device="cpu", dtype=torch.long).tolist() if has_res_rev else None
    rkind_list = res_rkind.detach().to(device="cpu", dtype=torch.long).tolist() if (has_res_rev and res_rkind is not None) else None
    rconf_list = res_rconf.detach().to(device="cpu", dtype=torch.float32).tolist() if has_res_rev else None
    robs_seq_cpu = obs_v2_step_to_cpu(stack_obs_v2_steps(res_robs, dim=1)) if has_res_rev else None

    improv_sum = 0.0
    improved_cnt = 0
    q_delta_sum = 0.0
    changed_cnt = 0
    tgt_n = 0
    tgt_changed = 0
    tgt_improv_sum = 0.0
    audit_n = 0
    audit_changed = 0
    audit_improv_sum = 0.0
    floor_q = max(1e-6, float(orig_scale_floor))

    for loc_i, item in enumerate(items_sub):
        old_best_q = float(item.best_q)
        a_best_old = _extract_item_best_action(item)
        old_best_surv = bool(item.best_survived)

        new_orig_q = float(orig_q_vals[loc_i])
        new_best_q = float(best_q_vals[loc_i])
        new_improv = float(improv_vals[loc_i])
        new_conf = float(conf_vals[loc_i])
        new_val = float(tval_vals[loc_i])
        new_margin = float(top2_margin_vals[loc_i]) if loc_i < len(top2_margin_vals) else 1.0
        new_best_surv = new_best_surv_list[loc_i] if new_best_surv_list is not None else None

        if best_act_cpu is not None:
            a_best_new = best_act_cpu[loc_i]
        elif elite_cpu.ndim >= 3 and int(elite_cpu.shape[1]) >= 1:
            a_best_new = elite_cpu[loc_i, 0]
        elif cand_t0_cpu.ndim >= 3 and int(cand_t0_cpu.shape[1]) >= 1:
            bw_idx = int(torch.argmax(cand_w_cpu[loc_i]).item()) if float(cand_w_cpu[loc_i].sum().item()) > 0.0 else 0
            a_best_new = cand_t0_cpu[loc_i, bw_idx]
        else:
            a_best_new = torch.zeros((item.nmv,), dtype=torch.float32)

        auth_f = item.auth_mask.detach().to(device="cpu", dtype=torch.float32)
        n_auth = max(1.0, float(auth_f.sum().item()))
        act_l1 = float(((a_best_new - a_best_old).abs() * auth_f).sum().item()) / n_auth
        surv_flipped = (new_best_surv is not None) and (bool(new_best_surv) != old_best_surv)
        denom_q = max(abs(new_orig_q) if math.isfinite(new_orig_q) else 0.0, floor_q)
        rel_improv_new = (max(0.0, new_improv) / denom_q) if math.isfinite(new_improv) else 0.0
        decision_changed = (act_l1 > 0.04) or surv_flipped or (rel_improv_new >= 0.03)

        item.cand_actions_t0 = cand_t0_cpu[loc_i].clone().contiguous()
        item.cand_weights = cand_w_cpu[loc_i].clone().contiguous()
        item.sample_confidence = new_conf if math.isfinite(new_conf) else 0.0
        item.target_value = new_val if math.isfinite(new_val) else item.target_value
        item.elite_macro = elite_cpu[loc_i].clone().contiguous()
        item.orig_q = new_orig_q if math.isfinite(new_orig_q) else item.orig_q
        item.best_q = new_best_q if math.isfinite(new_best_q) else item.best_q
        item.improvement_over_orig = new_improv if math.isfinite(new_improv) else 0.0
        item.top2_margin_rel = max(0.0, new_margin) if math.isfinite(new_margin) else 1.0
        item.unchanged_streak = 0 if decision_changed else (int(item.unchanged_streak) + 1)
        if new_best_surv is not None:
            item.best_survived = bool(new_best_surv)
        item.reanalyzed_iter = int(current_iter) if current_iter is not None else (int(item.reanalyzed_iter) + 1)
        item.reanalyze_count += 1

        if has_res_chunks and ca_cpu is not None and cvm_cpu is not None:
            m_i = max(1, int(cvm_cpu[loc_i].sum().item()))
            if m_i > 1 and cobs_seq_cpu is not None and int(cobs_seq_cpu.cv_feat.shape[1]) >= (m_i - 1):
                item.chunk_len = m_i
                item.chunk_obs_v2 = _slice_obs_v2_time(
                    select_obs_v2_step(cobs_seq_cpu, loc_i, device="cpu"), 0, m_i - 1, contiguous=True
                )
                item.chunk_actions = ca_cpu[loc_i, :m_i].clone().contiguous()
                item.chunk_auth_mask = cam_cpu[loc_i, :m_i].clone().contiguous() if cam_cpu is not None else None
                item.chunk_value_targets = cvt_cpu[loc_i, :m_i].clone().contiguous() if cvt_cpu is not None else None
                item.chunk_valid_mask = cvm_cpu[loc_i, :m_i].clone().contiguous()
            else:
                item.chunk_len = 1
                item.chunk_obs_v2 = None
                item.chunk_actions = None
                item.chunk_auth_mask = None
                item.chunk_value_targets = None
                item.chunk_valid_mask = None
        else:
            item.chunk_len = 1
            item.chunk_obs_v2 = None
            item.chunk_actions = None
            item.chunk_auth_mask = None
            item.chunk_value_targets = None
            item.chunk_valid_mask = None

        if (
            has_res_rev
            and ra_cpu is not None
            and rvm_cpu is not None
            and rtau_list is not None
            and rconf_list is not None
            and robs_seq_cpu is not None
        ):
            r_tau_i = int(rtau_list[loc_i])
            r_conf_i = float(rconf_list[loc_i])
            m_r_i = int(rvm_cpu[loc_i].sum().item())
            obs_r_len_i = r_tau_i + m_r_i - 1
            if r_tau_i >= 1 and r_conf_i > 0.0 and m_r_i >= 1 and int(robs_seq_cpu.cv_feat.shape[1]) >= obs_r_len_i:
                item.rev_obs_v2 = _slice_obs_v2_time(
                    select_obs_v2_step(robs_seq_cpu, loc_i, device="cpu"), 0, obs_r_len_i, contiguous=True
                )
                item.rev_actions = ra_cpu[loc_i, :m_r_i].clone().contiguous()
                item.rev_auth_mask = ram_cpu[loc_i, :m_r_i].clone().contiguous() if ram_cpu is not None else None
                item.rev_shock_tau = r_tau_i
                item.rev_shock_kind = int(rkind_list[loc_i]) if rkind_list is not None else 0
                item.rev_confidence = r_conf_i
            else:
                item.rev_obs_v2 = None
                item.rev_actions = None
                item.rev_auth_mask = None
                item.rev_shock_tau = 0
                item.rev_shock_kind = 0
                item.rev_confidence = 0.0
        else:
            item.rev_obs_v2 = None
            item.rev_actions = None
            item.rev_auth_mask = None
            item.rev_shock_tau = 0
            item.rev_shock_kind = 0
            item.rev_confidence = 0.0

        improv_sum += item.improvement_over_orig
        if item.improvement_over_orig > 0.0:
            improved_cnt += 1
        q_delta_sum += (item.best_q - old_best_q)
        if decision_changed:
            changed_cnt += 1

        if item_roles is not None:
            role = item_roles.get(id(item))
            if role is None:
                role = item_roles.get(item.item_id)
            if role == "targeted":
                tgt_n += 1
                if decision_changed:
                    tgt_changed += 1
                tgt_improv_sum += item.improvement_over_orig
            elif role == "audit":
                audit_n += 1
                if decision_changed:
                    audit_changed += 1
                audit_improv_sum += item.improvement_over_orig

    return {
        "n": n,
        "improv_sum": improv_sum,
        "improved_cnt": improved_cnt,
        "q_delta_sum": q_delta_sum,
        "changed_cnt": changed_cnt,
        "tgt_n": tgt_n,
        "tgt_changed": tgt_changed,
        "tgt_improv_sum": tgt_improv_sum,
        "audit_n": audit_n,
        "audit_changed": audit_changed,
        "audit_improv_sum": audit_improv_sum,
    }


def reanalyze_items(
    items: Union[Sequence[SearchReplayItem], Mapping[Any, Sequence[SearchReplayItem]]],
    policy: M5Policy,
    value_head: Optional[Any],
    search_fn: Callable[..., Any],
    search_cfg: Any,
    device: Union[str, torch.device],
    seed: int,
    *,
    current_iter: Optional[int] = None,
    bootstrap_weight: float = 0.0,
    use_bf16: bool = False,
    cached_m5_states: Optional[Mapping[int, M5State]] = None,
    item_roles: Optional[Mapping[int, str]] = None,
    orig_scale_floor: float = 0.05,
) -> ReanalyzeResult:
    """Re-run vectorized fork search on stale replay items under the NEW `policy` & `value_head`.

    - Reuses cached pre-screened `M5State`s when provided (`cached_m5_states`), falling back to
      exact zero-staleness `reconstruct_m5_states_for_items` only for uncached items!
    - Concatenates structurally compatible 1-unit `(ProcessBatch, SimState)` snapshots into
      dense vectorized batches, warm-starting CEM/search with `elite_macro_prev=old_elite_macro`.
    - Updates each item's search targets, `top2_margin_rel`, `best_survived`, and cooldown
      `unchanged_streak` in-place, returning a `ReanalyzeResult` telemetry dict.
    """
    if isinstance(items, Mapping):
        flat_items: list[SearchReplayItem] = [it for grp in items.values() for it in grp]
    else:
        flat_items = list(items)

    eligible = [it for it in flat_items if it.has_reanalyze_snapshot]
    if not eligible:
        return ReanalyzeResult()

    dev = torch.device(device)
    subgroups: dict[tuple[Any, ...], list[SearchReplayItem]] = {}
    for it in eligible:
        subgroups.setdefault(it.reanalyze_compat_key(), []).append(it)

    tot_n = 0
    tot_improv = 0.0
    tot_improved_cnt = 0
    tot_q_delta = 0.0
    tot_changed = 0
    tot_tgt_n = 0
    tot_tgt_changed = 0
    tot_tgt_improv = 0.0
    tot_audit_n = 0
    tot_audit_changed = 0
    tot_audit_improv = 0.0
    subgroups_executed = 0

    def _accum(st: dict[str, Any]) -> None:
        nonlocal tot_n, tot_improv, tot_improved_cnt, tot_q_delta, tot_changed
        nonlocal tot_tgt_n, tot_tgt_changed, tot_tgt_improv
        nonlocal tot_audit_n, tot_audit_changed, tot_audit_improv
        tot_n += int(st["n"])
        tot_improv += float(st["improv_sum"])
        tot_improved_cnt += int(st["improved_cnt"])
        tot_q_delta += float(st["q_delta_sum"])
        tot_changed += int(st["changed_cnt"])
        tot_tgt_n += int(st["tgt_n"])
        tot_tgt_changed += int(st["tgt_changed"])
        tot_tgt_improv += float(st["tgt_improv_sum"])
        tot_audit_n += int(st["audit_n"])
        tot_audit_changed += int(st["audit_changed"])
        tot_audit_improv += float(st["audit_improv_sum"])

    for sub_idx, (_key, sub_items) in enumerate(subgroups.items()):
        sub_seed = int(seed) + sub_idx * 9973
        try:
            st_sub = _run_reanalyze_subgroup(
                sub_items,
                policy=policy,
                value_head=value_head,
                search_fn=search_fn,
                search_cfg=search_cfg,
                device=dev,
                seed=sub_seed,
                current_iter=current_iter,
                bootstrap_weight=bootstrap_weight,
                use_bf16=use_bf16,
                cached_m5_states=cached_m5_states,
                item_roles=item_roles,
                orig_scale_floor=orig_scale_floor,
            )
            _accum(st_sub)
            subgroups_executed += 1
        except (ValueError, RuntimeError):
            # Safe fallback for exotic heterogeneous mechanistic batches: run unit-by-unit cleanly.
            for u_idx, single_item in enumerate(sub_items):
                st_u = _run_reanalyze_subgroup(
                    [single_item],
                    policy=policy,
                    value_head=value_head,
                    search_fn=search_fn,
                    search_cfg=search_cfg,
                    device=dev,
                    seed=sub_seed + u_idx * 131,
                    current_iter=current_iter,
                    bootstrap_weight=bootstrap_weight,
                    use_bf16=use_bf16,
                    cached_m5_states=cached_m5_states,
                    item_roles=item_roles,
                    orig_scale_floor=orig_scale_floor,
                )
                _accum(st_u)
                subgroups_executed += 1

    denom = float(max(1, tot_n))
    tgt_change_rate = float(tot_tgt_changed) / float(tot_tgt_n) if tot_tgt_n > 0 else 0.0
    audit_change_rate = float(tot_audit_changed) / float(tot_audit_n) if tot_audit_n > 0 else 0.0
    targeting_lift = float(tgt_change_rate / max(audit_change_rate, 0.01)) if tot_tgt_n > 0 else 0.0
    tgt_improv = float(tot_tgt_improv) / float(tot_tgt_n) if tot_tgt_n > 0 else 0.0
    audit_improv = float(tot_audit_improv) / float(tot_audit_n) if tot_audit_n > 0 else 0.0
    change_rate = float(tot_changed) / denom

    return ReanalyzeResult(
        reanalyze_n=int(tot_n),
        reanalyze_mean_improv=float(tot_improv / denom),
        reanalyze_improved_frac=float(tot_improved_cnt / denom),
        reanalyze_mean_q_delta=float(tot_q_delta / denom),
        reanalyze_tgt_n=int(tot_tgt_n),
        reanalyze_audit_n=int(tot_audit_n),
        reanalyze_tgt_change_rate=tgt_change_rate,
        reanalyze_audit_change_rate=audit_change_rate,
        reanalyze_targeting_lift=targeting_lift,
        reanalyze_tgt_improv=tgt_improv,
        reanalyze_audit_improv=audit_improv,
        reanalyze_subgroups_count=int(subgroups_executed),
        reanalyze_change_rate=change_rate,
    )


# ==============================================================================
# Bounded Domain-Balanced Prioritized Replay Buffer (`SearchReplayBuffer`)
# ==============================================================================
class SearchReplayBuffer:
    """Bounded off-policy prioritized replay buffer with shape-grouped sampling & Reanalyze.

    Design guarantees:
      - Strictly bounded capacity (`max_items`) with domain-balanced eviction so rare domains
        (e.g. `hflash_mech`, `48x20`, `blind`) are never silently crowded out.
      - Priority score favors high `improvement_over_orig`, high `sample_confidence`, and
        freshness, with a strictly positive `priority_floor` so calm/normal states stay
        represented (preventing catastrophic forgetting of steady-state skills!).
      - `sample_grouped_by_shape(batch_size, rng)` returns items grouped by `(ncv, nmv)` so
        GPU distillation runs 100% vectorized without padding waste.
      - `select_for_reanalyze` + `reanalyze_items` refresh high-value stale items cleanly.
    """

    def __init__(
        self,
        max_items: int = 4096,
        *,
        priority_floor: float = 0.25,
        orig_scale_floor: float = 0.05,
        improv_weight: float = 1.0,
        conf_weight: float = 0.5,
        freshness_weight: float = 0.25,
        freshness_half_life: float = 15.0,
        max_policy_age_iters: int = 35,
        policy_age_half_life: float = 15.0,
        domain_balance: bool = True,
        apply_age_decay_in_priority: bool = True,
    ) -> None:
        if int(max_items) < 1:
            raise ValueError(f"max_items must be >= 1, got {max_items!r}")
        self.max_items = int(max_items)
        self.priority_floor = max(1e-4, float(priority_floor))
        self.orig_scale_floor = max(1e-6, float(orig_scale_floor))
        self.improv_weight = max(0.0, float(improv_weight))
        self.conf_weight = max(0.0, float(conf_weight))
        self.freshness_weight = max(0.0, float(freshness_weight))
        self.freshness_half_life = max(1.0, float(freshness_half_life))
        self.max_policy_age_iters = int(max_policy_age_iters)
        self.policy_age_half_life = max(1.0, float(policy_age_half_life))
        self.domain_balance = bool(domain_balance)
        self.apply_age_decay_in_priority = bool(apply_age_decay_in_priority)
        self._items: list[SearchReplayItem] = []
        self._bucket_items: dict[tuple[str, str, bool, str, bool], list[SearchReplayItem]] = {}
        self._bucket_index_total: int = 0
        self._latest_iter: int = 0
        self._total_added: int = 0
        self._total_evicted: int = 0
        self._same_iter_evictions: int = 0

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> list[SearchReplayItem]:
        return self._items

    def _ensure_bucket_index(self) -> None:
        if self._bucket_index_total == len(self._items):
            return
        self._bucket_items.clear()
        for it in self._items:
            self._bucket_items.setdefault(it.domain_bucket, []).append(it)
        self._bucket_index_total = len(self._items)

    def clear(self) -> None:
        self._items.clear()
        self._bucket_items.clear()
        self._bucket_index_total = 0

    def _remove_item_ref(self, victim: SearchReplayItem, *, incoming_iter: Optional[int] = None) -> None:
        bk = victim.domain_bucket
        b_list = self._bucket_items.get(bk)
        if b_list is not None:
            for j, cand in enumerate(b_list):
                if cand is victim:
                    b_list.pop(j)
                    break
            if not b_list:
                self._bucket_items.pop(bk, None)
        for i, cand in enumerate(self._items):
            if cand is victim:
                self._items.pop(i)
                break
        self._bucket_index_total = len(self._items)
        self._total_evicted += 1
        if incoming_iter is not None and int(victim.created_iter) == int(incoming_iter):
            self._same_iter_evictions += 1

    def _evict_one(self, *, incoming_iter: Optional[int] = None) -> None:
        if not self._items:
            return
        self._ensure_bucket_index()
        cur_iter = (
            self._latest_iter
            if incoming_iter is None
            else max(self._latest_iter, int(incoming_iter))
        )

        if (not self.domain_balance) or len(self._items) == 1:
            # Protect current-iteration insertions unless buffer holds ONLY current-iter items.
            victim = None
            for it in self._items:
                if int(it.created_iter) < cur_iter:
                    victim = it
                    break
            if victim is None:
                victim = self._items[0]
            self._remove_item_ref(victim, incoming_iter=incoming_iter)
            return

        # Phase 1 (Zero Same-Iter Self-Eviction + Fork-Tick-Balanced Trimming):
        # Strictly prefer evicting from prior iterations (`created_iter < cur_iter`) in the
        # most over-represented granular `domain_bucket`. Within the chosen bucket, evict the
        # stalest episode (`last_touch`) first and trim from the most over-represented `fork_tick`
        # (`-tick_counts[fork_tick]`), breaking ties by `-fork_tick` so early handover forks
        # (`fork 0 & 1`) AND mid/late episode forks are all preserved evenly!
        best_bucket_cnt = -1
        best_victim: Optional[SearchReplayItem] = None
        best_key: Optional[tuple[int, int, int, int]] = None

        for _bk, b_list in self._bucket_items.items():
            cnt = len(b_list)
            if cnt < best_bucket_cnt:
                continue
            has_prior = False
            for it in b_list:
                if int(it.created_iter) < cur_iter:
                    has_prior = True
                    break
            if not has_prior:
                continue
            tick_counts: dict[int, int] = {}
            for it in b_list:
                ft = int(it.fork_tick)
                tick_counts[ft] = tick_counts.get(ft, 0) + 1
            cand_v: Optional[SearchReplayItem] = None
            cand_k: Optional[tuple[int, int, int, int]] = None
            for it in b_list:
                c_it = int(it.created_iter)
                if c_it >= cur_iter:
                    continue
                lt = max(c_it, int(it.reanalyzed_iter))
                ft = int(it.fork_tick)
                k = (lt, -tick_counts[ft], c_it, -ft)
                if cand_k is None or k < cand_k:
                    cand_k = k
                    cand_v = it
            if cand_v is None or cand_k is None:
                continue
            if cnt > best_bucket_cnt or best_key is None or cand_k < best_key:
                best_bucket_cnt = cnt
                best_victim = cand_v
                best_key = cand_k

        # Phase 2 (Fallback ONLY when EVERY item in the buffer is from `cur_iter`):
        # still balance across granular buckets and across `fork_tick`s.
        if best_victim is None:
            for _bk, b_list in self._bucket_items.items():
                cnt = len(b_list)
                if cnt < best_bucket_cnt:
                    continue
                tick_counts = {}
                for it in b_list:
                    ft = int(it.fork_tick)
                    tick_counts[ft] = tick_counts.get(ft, 0) + 1
                cand_v = None
                cand_k = None
                for it in b_list:
                    c_it = int(it.created_iter)
                    lt = max(c_it, int(it.reanalyzed_iter))
                    ft = int(it.fork_tick)
                    k = (lt, -tick_counts[ft], c_it, -ft)
                    if cand_k is None or k < cand_k:
                        cand_k = k
                        cand_v = it
                if cand_v is not None and cand_k is not None:
                    if cnt > best_bucket_cnt or best_key is None or cand_k < best_key:
                        best_bucket_cnt = cnt
                        best_victim = cand_v
                        best_key = cand_k

        if best_victim is None:
            best_victim = self._items[0]
        self._remove_item_ref(best_victim, incoming_iter=incoming_iter)

    def add(self, item: SearchReplayItem) -> None:
        self._ensure_bucket_index()
        in_iter = int(item.created_iter)
        self._latest_iter = max(self._latest_iter, in_iter, int(item.reanalyzed_iter))
        if len(self._items) >= self.max_items:
            self._evict_one(incoming_iter=in_iter)
        self._items.append(item)
        self._bucket_items.setdefault(item.domain_bucket, []).append(item)
        self._bucket_index_total = len(self._items)
        self._total_added += 1

    def add_many(self, items: Sequence[SearchReplayItem]) -> None:
        for it in items:
            self.add(it)

    def eviction_stats(self) -> dict[str, Any]:
        """Return cumulative insertion, eviction, and same-iteration self-eviction telemetry."""
        self._ensure_bucket_index()
        denom = float(max(1, self._total_added))
        return {
            "size": len(self._items),
            "max_items": self.max_items,
            "n_buckets": len(self._bucket_items),
            "total_added": int(self._total_added),
            "total_evicted": int(self._total_evicted),
            "same_iter_evictions": int(self._same_iter_evictions),
            "same_iter_eviction_rate": float(self._same_iter_evictions / denom),
        }

    def bucket_counts(self) -> dict[tuple[str, str, bool, str, bool], int]:
        self._ensure_bucket_index()
        return {bk: len(v) for bk, v in self._bucket_items.items()}

    def domain_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for it in self._items:
            counts[it.domain] = counts.get(it.domain, 0) + 1
        return counts

    def shape_counts(self) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = {}
        for it in self._items:
            sk = it.shape_key
            counts[sk] = counts.get(sk, 0) + 1
        return counts

    def reanalyzable_count(self) -> int:
        return sum(1 for it in self._items if it.has_reanalyze_snapshot)

    def _rel_improvement(self, item: SearchReplayItem) -> float:
        imp = max(0.0, float(item.improvement_over_orig))
        if imp <= 0.0 or not math.isfinite(imp):
            return 0.0
        oq = float(item.orig_q)
        denom = max(abs(oq) if math.isfinite(oq) else 0.0, self.orig_scale_floor)
        val = imp / denom
        return val if math.isfinite(val) else 0.0

    def item_policy_age(self, item: SearchReplayItem, current_iter: Optional[int] = None) -> int:
        """Iterations elapsed since `item`'s search targets were last computed or reanalyzed."""
        cur_it = self._latest_iter if current_iter is None else int(current_iter)
        last_touch = max(int(item.created_iter), int(item.reanalyzed_iter))
        return max(0, cur_it - last_touch)

    def policy_age_decay(self, age: int) -> float:
        """Smooth staleness decay factor for un-reanalyzed items (attenuates items past `max_policy_age_iters`)."""
        age_f = float(max(0, int(age)))
        decay = 0.5 ** (age_f / self.policy_age_half_life)
        if self.max_policy_age_iters > 0 and age_f > float(self.max_policy_age_iters):
            decay *= 0.1
        return max(1e-3, float(decay))

    def item_priority(self, item: SearchReplayItem, current_iter: Optional[int] = None) -> float:
        age = self.item_policy_age(item, current_iter=current_iter)
        rel_imp = self._rel_improvement(item)
        improv_term = math.log1p(min(20.0, 4.0 * rel_imp))
        conf_term = max(0.0, min(1.0, float(item.sample_confidence)))
        fresh_term = 0.5 ** (float(age) / self.freshness_half_life)
        raw_score = (
            self.priority_floor
            + self.improv_weight * improv_term
            + self.conf_weight * conf_term
            + self.freshness_weight * fresh_term
        )
        if self.apply_age_decay_in_priority:
            age_mult = self.policy_age_decay(age)
            score = raw_score * age_mult
            is_stale = self.max_policy_age_iters > 0 and age > self.max_policy_age_iters
            min_floor = self.priority_floor * (0.05 if is_stale else 0.25)
            return max(min_floor, float(score)) if math.isfinite(score) else self.priority_floor
        return max(self.priority_floor, float(raw_score)) if math.isfinite(raw_score) else self.priority_floor

    def _sampling_weights(self, current_iter: Optional[int] = None) -> list[float]:
        if not self._items:
            return []
        self._ensure_bucket_index()
        cur_it = self._latest_iter if current_iter is None else int(current_iter)
        if self.domain_balance:
            n_buckets = max(1, len(self._bucket_items))
            n_total = float(len(self._items))
            weights: list[float] = []
            for it in self._items:
                base_p = self.item_priority(it, cur_it)
                # Smooth inverse-frequency granular bucket balance (capped so 1-item buckets don't explode)
                cnt = float(len(self._bucket_items.get(it.domain_bucket, ())))
                bal = min(4.0, math.sqrt((n_total / float(n_buckets)) / max(1.0, cnt)))
                weights.append(max(1e-6, base_p * bal))
            return weights
        return [max(1e-6, self.item_priority(it, cur_it)) for it in self._items]

    @staticmethod
    def _rand_uniform(rng: Optional[Union[random.Random, np.random.Generator, int]]) -> Callable[[], float]:
        if rng is None:
            return random.random
        if isinstance(rng, int):
            r = random.Random(rng)
            return r.random
        if isinstance(rng, random.Random):
            return rng.random
        if isinstance(rng, np.random.Generator):
            return lambda: float(rng.random())
        if hasattr(rng, "random") and callable(rng.random):
            return lambda: float(rng.random())
        raise TypeError(f"Unsupported rng type: {type(rng).__name__}")

    def sample_grouped_by_shape(
        self,
        batch_size: int,
        rng: Optional[Union[random.Random, np.random.Generator, int]] = None,
        *,
        current_iter: Optional[int] = None,
        exclude_ids: Optional[set[int]] = None,
    ) -> dict[tuple[int, int], list[SearchReplayItem]]:
        """Sample up to `batch_size` items via domain-balanced prioritized sampling, grouped by `(ncv, nmv)`.

        Uses Efraimidis-Spirakis weighted sampling without replacement (`u^(1/w)`) so high-priority
        items are drawn proportionally while preserving diversity within each distillation batch.
        """
        n_avail = len(self._items)
        req_k = max(0, int(batch_size))
        if req_k <= 0 or n_avail == 0:
            return {}

        weights = self._sampling_weights(current_iter=current_iter)
        rand_u = self._rand_uniform(rng)

        if exclude_ids:
            elig_indices = [idx for idx, it in enumerate(self._items) if it.item_id not in exclude_ids]
        else:
            elig_indices = list(range(n_avail))

        k = min(req_k, len(elig_indices))
        if k <= 0:
            return {}

        if k == len(elig_indices):
            chosen_indices = elig_indices
        else:
            # Efraimidis-Spirakis A-Res key: log(u) / w (largest keys win)
            scored: list[tuple[float, int]] = []
            for idx in elig_indices:
                w = weights[idx]
                u = max(1e-12, min(1.0 - 1e-12, rand_u()))
                key = math.log(u) / max(1e-9, w)
                scored.append((key, idx))
            scored.sort(key=lambda x: x[0], reverse=True)
            chosen_indices = [idx for _, idx in scored[:k]]

        grouped: dict[tuple[int, int], list[SearchReplayItem]] = {}
        for idx in chosen_indices:
            it = self._items[idx]
            grouped.setdefault(it.shape_key, []).append(it)
        return grouped

    def select_for_reanalyze(
        self,
        n_items: int,
        current_iter: int,
        min_age: int = 3,
    ) -> dict[tuple[int, int], list[SearchReplayItem]]:
        """Select up to `n_items` highest-value high-age rare-bucket snapshots, grouped by `(ncv, nmv)`."""
        lim = max(0, int(n_items))
        if lim <= 0 or not self._items:
            return {}
        self._ensure_bucket_index()
        cur_it = int(current_iter)
        age_floor = max(0, int(min_age))
        n_buckets = max(1, len(self._bucket_items))
        n_total = float(len(self._items))

        scored: list[tuple[float, SearchReplayItem]] = []
        for it in self._items:
            if not it.has_reanalyze_snapshot:
                continue
            age = self.item_policy_age(it, current_iter=cur_it)
            if age < age_floor:
                continue
            rel_imp = self._rel_improvement(it)
            base_val = (
                1.0
                + math.log1p(min(20.0, 4.0 * rel_imp))
                + max(0.0, min(1.0, float(it.sample_confidence)))
            )
            cnt = float(len(self._bucket_items.get(it.domain_bucket, ())))
            rarity = min(4.0, math.sqrt((n_total / float(n_buckets)) / max(1.0, cnt)))
            age_urgency = 1.0 + 0.25 * float(age)
            if self.max_policy_age_iters > 0 and age >= self.max_policy_age_iters:
                age_urgency *= 2.0
            val_score = base_val * age_urgency * rarity
            scored.append((val_score, it))

        if not scored:
            return {}

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [it for _, it in scored[:lim]]
        grouped: dict[tuple[int, int], list[SearchReplayItem]] = {}
        for it in selected:
            grouped.setdefault(it.shape_key, []).append(it)
        return grouped

    def select_targeted_for_reanalyze(
        self,
        n_items: int,
        current_iter: int,
        *,
        policy: M5Policy,
        value_head: Optional[Any],
        device: Union[str, torch.device],
        min_age: int = 3,
        audit_frac: float = 0.20,
        pool_mult: int = 4,
        use_bf16: bool = False,
        rng: Optional[Union[random.Random, np.random.Generator, int]] = None,
    ) -> TargetedReanalyzeSelection:
        """Select disjoint Targeted (top decision-flip likelihood) + Random Audit items with cached `M5State`.

        1. Collects all snapshot-bearing eligible items (`age >= min_age`).
        2. Draws a bucket-stratified eligible pool `P = min(n_elig, pool_mult * n_items)`.
        3. Runs ONE zero-simulator batched `no_grad` BF16 forward pass (`prescreen_reanalyze_pool`)
           to compute `(mu_new, V_new, m5_state_pre_fork)` and scores every pool item via the
           Pillar 2.3 Decision-Flip Likelihood formula + `(0.5 ** unchanged_streak)` cooldown.
        4. Splits `N_re = min(n_items, n_elig)` strictly into disjoint:
             - Targeted (`1 - audit_frac`, default 80%): top-`N_tgt` items by score.
             - Random Audit (`audit_frac`, default 20%, at least 1 when `N_re >= 2` and eligible
               items remain): uniform random draw WITHOUT replacement from ALL remaining eligible
               items (`age >= min_age`) NOT in Targeted (giving an unbiased missed-correction rate).
        """
        lim = max(0, int(n_items))
        if lim <= 0 or not self._items:
            return TargetedReanalyzeSelection(
                targeted_items=[],
                audit_items=[],
                selected_items=[],
                item_roles={},
                cached_m5_states={},
                scores={},
                pool_size=0,
                n_eligible=0,
            )

        self._ensure_bucket_index()
        cur_it = int(current_iter)
        age_floor = max(0, int(min_age))
        af = float(audit_frac)
        if not (0.0 <= af <= 1.0):
            raise ValueError(f"audit_frac must be in [0, 1], got {audit_frac!r}")

        all_elig: list[SearchReplayItem] = [
            it
            for it in self._items
            if it.has_reanalyze_snapshot and self.item_policy_age(it, current_iter=cur_it) >= age_floor
        ]
        n_elig = len(all_elig)
        if n_elig == 0:
            return TargetedReanalyzeSelection(
                targeted_items=[],
                audit_items=[],
                selected_items=[],
                item_roles={},
                cached_m5_states={},
                scores={},
                pool_size=0,
                n_eligible=0,
            )

        if isinstance(rng, random.Random):
            py_rng = rng
        elif isinstance(rng, int):
            py_rng = random.Random(rng)
        elif rng is None:
            py_rng = random.Random(cur_it * 1000003 + n_elig)
        else:
            rand_u = self._rand_uniform(rng)
            py_rng = random.Random(int(rand_u() * (1 << 31)))

        n_req = min(lim, n_elig)
        if af <= 0.0:
            n_audit = 0
            n_tgt = n_req
        elif af >= 1.0:
            n_audit = n_req
            n_tgt = 0
        elif n_req >= 2:
            raw_audit = int(round(float(n_req) * af))
            n_audit = max(1, min(n_req - 1, raw_audit))
            n_tgt = n_req - n_audit
        else:
            n_audit = 0
            n_tgt = 1

        # Stratified eligible pool `P = min(n_elig, pool_mult * n_items)` across domain_buckets
        p_cap = min(n_elig, max(n_tgt, max(1, int(pool_mult)) * lim))
        if n_elig <= p_cap:
            pool = list(all_elig)
        else:
            elig_by_bucket: dict[tuple[str, str, bool, str, bool], list[SearchReplayItem]] = {}
            for it in all_elig:
                elig_by_bucket.setdefault(it.domain_bucket, []).append(it)
            bkeys = sorted(elig_by_bucket.keys())
            for bk in bkeys:
                py_rng.shuffle(elig_by_bucket[bk])
            pool = []
            cursors = {bk: 0 for bk in bkeys}
            active_bks = list(bkeys)
            while len(pool) < p_cap and active_bks:
                next_active: list[tuple[str, str, bool, str, bool]] = []
                for bk in active_bks:
                    if len(pool) >= p_cap:
                        break
                    pos = cursors[bk]
                    blist = elig_by_bucket[bk]
                    if pos < len(blist):
                        pool.append(blist[pos])
                        cursors[bk] = pos + 1
                        if pos + 1 < len(blist):
                            next_active.append(bk)
                active_bks = next_active

        # One batched zero-simulator pre-screen pass -> `(mu_new, V_new, m5_state_pre_fork)`
        prescreen = prescreen_reanalyze_pool(
            policy,
            value_head,
            pool,
            device=device,
            use_bf16=use_bf16,
        )

        n_buckets = max(1, len(self._bucket_items))
        n_total = float(len(self._items))
        scored_pool: list[tuple[float, int, SearchReplayItem]] = []
        scores_by_obj: dict[int, float] = {}
        for it in pool:
            oid = id(it)
            age = self.item_policy_age(it, current_iter=cur_it)
            cnt = float(len(self._bucket_items.get(it.domain_bucket, ())))
            rarity = min(4.0, math.sqrt((n_total / float(n_buckets)) / max(1.0, cnt)))
            sc, drift_orig = compute_decision_flip_score(
                it,
                mu_new=prescreen.mu_new[oid],
                v_new=prescreen.v_new.get(oid),
                age=age,
                rarity=rarity,
                orig_scale_floor=self.orig_scale_floor,
            )
            it.last_policy_drift = float(drift_orig)
            scores_by_obj[oid] = sc
            scored_pool.append((sc, -int(it.item_id), it))

        scored_pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
        targeted_items = [it for _, _, it in scored_pool[:n_tgt]]
        targeted_ids = {id(it) for it in targeted_items}

        # Disjoint uniform Random Audit drawn from ALL remaining `age >= min_age` items NOT in Targeted
        remaining_elig = [it for it in all_elig if id(it) not in targeted_ids]
        n_audit_eff = min(n_audit, len(remaining_elig))
        if n_audit_eff > 0:
            audit_items = py_rng.sample(remaining_elig, n_audit_eff)
        else:
            audit_items = []

        selected_items = targeted_items + audit_items
        item_roles: dict[int, str] = {}
        for it in targeted_items:
            item_roles[id(it)] = "targeted"
        for it in audit_items:
            item_roles[id(it)] = "audit"

        # Retain cached `M5State` strictly for selected items (frees unselected pool tensors immediately!)
        selected_ids = {id(it) for it in selected_items}
        cached_m5_states: dict[int, M5State] = {
            oid: st for oid, st in prescreen.m5_state_pre_fork.items() if oid in selected_ids
        }

        return TargetedReanalyzeSelection(
            targeted_items=targeted_items,
            audit_items=audit_items,
            selected_items=selected_items,
            item_roles=item_roles,
            cached_m5_states=cached_m5_states,
            scores=scores_by_obj,
            pool_size=len(pool),
            n_eligible=n_elig,
        )

    def reanalyze_items(
        self,
        items: Union[Sequence[SearchReplayItem], Mapping[Any, Sequence[SearchReplayItem]]],
        policy: M5Policy,
        value_head: Optional[Any],
        search_fn: Callable[..., Any],
        search_cfg: Any,
        device: Union[str, torch.device],
        seed: int,
        *,
        current_iter: Optional[int] = None,
        bootstrap_weight: float = 0.0,
        use_bf16: bool = False,
        cached_m5_states: Optional[Mapping[int, M5State]] = None,
        item_roles: Optional[Mapping[int, str]] = None,
    ) -> ReanalyzeResult:
        """Reanalyze selected items under new `policy` & `value_head` and refresh buffer clock."""
        eff_iter = self._latest_iter if current_iter is None else int(current_iter)
        stats = reanalyze_items(
            items,
            policy=policy,
            value_head=value_head,
            search_fn=search_fn,
            search_cfg=search_cfg,
            device=device,
            seed=seed,
            current_iter=eff_iter,
            bootstrap_weight=bootstrap_weight,
            use_bf16=use_bf16,
            cached_m5_states=cached_m5_states,
            item_roles=item_roles,
            orig_scale_floor=self.orig_scale_floor,
        )
        self._latest_iter = max(self._latest_iter, eff_iter)
        return stats


__all__ = [
    "SearchReplayItem",
    "SearchReplayBuffer",
    "PreparedPrefixGroup",
    "ChunkForwardGroup",
    "PairedPersistReviseGroup",
    "ReanalyzeResult",
    "PrescreenResult",
    "TargetedReanalyzeSelection",
    "can_pre_freeze_snapshot",
    "pre_freeze_snapshot_batch",
    "compute_top2_margin_rel",
    "compute_decision_flip_score",
    "prescreen_reanalyze_pool",
    "prepare_obs_prefix_groups",
    "split_obs_v2_full_seq",
    "select_obs_v2_step",
    "obs_v2_step_to_cpu",
    "cat_obs_v2_steps",
    "select_obs_v2_state",
    "obs_v2_state_to",
    "cat_obs_v2_states",
    "m5_state_to_cpu",
    "select_m5_state_unit_cpu",
    "reconstruct_m5_states_for_items",
    "forward_items_with_prefix_grad",
    "forward_items_chunk_with_prefix_grad",
    "forward_items_paired_persist_revise",
    "invoke_search_at_fork",
    "reanalyze_items",
]
