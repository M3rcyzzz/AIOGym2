#!/usr/bin/env python3
"""Millisecond-Level AIO M.6.3 (`s6209`) Rollout/Update Profiler & Hidden-Sync Hunter.

Profiles the REAL unmodified `M6Trainer` (`_phase1_collect_best_of_3` + `phase1_update`) using
non-invasive, reversible instrumentation across two clean passes on identical deterministic seeds:
  1. **Timing Pass** (ZERO `TorchDispatchMode` overhead):
     - Wall-clock (`time.perf_counter`) ms AND, on CUDA, deferred-sync `torch.cuda.Event`
       pairs (synchronized once at step end so instrumentation injects ZERO artificial syncs).
  2. **Sync-Audit Pass** (`_OpCounter(TorchDispatchMode)`):
     - Exact counts of `aten._local_scalar_dense` (`.item()` / `bool(t)` / `int(t)` / `float(t)`),
       `aten.nonzero` (dynamic-shape host-device sync), and CUDA->CPU D2H copies, attributed by
       both sub-stage AND exact `file:line (func)` callsite.

Outputs exact ms breakdown across all 9 canonical diagnostic dimensions:
  (a) env_batch_build_ms          — `_load_phase1_episode` (batch build + reset + H2D)
  (b) prehistory_replay_ms        — `k_p = 0..pre-1` shared causal prehistory loop
  (c) student_step_ms             — `M6Policy.step()` during control rollout
  (d) omniplan_step_ms            — `AIOM2Controller.act()` + DAgger encode/`forward_seq`
  (e) wcl_oracle_ms               — `damped_ora` (`reset` + `query` QP/solve + Volterra)
  (f) hflash_step_ms              — `hflash.step` / `step_wired` during control rollout
  (g) obs_feature_pack_ms         — `hflash_observe` + prior/gauge + features + aux + packing
  (h) phase1_update_ms            — `forward_seq` + loss + `backward` + `MuonAdamW.step`/clip/EMA
  (i) sync_counts                 — total `.item()` scalar reads, `.nonzero()`, D2H, & top callsites

Examples:
  # CPU baseline (`small` config across 12x5, 24x10, wired, cont_n37x30):
  python scripts/profile_m63_step_breakdown.py --device cpu --size small \\
      --scenarios 12x5,24x10,wired,cont_n37x30 --episode-steps 48 --prehistory 16

  # Blackwell G4 flagship live breakdown (matching s6209):
  python scripts/profile_m63_step_breakdown.py --device cuda --size flagship --bf16 \\
      --teacher-ckpt runs/omniplan_v52m/best.pt --episode-steps 192 --prehistory 64 \\
      --batch-size 64 --updates-per-iter 6 --scenarios 12x5,24x10,wired,cont_n37x30
"""
from __future__ import annotations

import argparse
import collections
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import functools
import gc
import json
import os
from pathlib import Path
import platform
import random
import sys
import tempfile
import time
from typing import Any, Callable, Iterator, Literal, Mapping, Optional, Sequence

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import aio.m6.trainer as m6_tr
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import AIOM2Controller, AIOM2Net
from aio.m6.curriculum_defs import (
    _SEARCH_LINEAR_SHAPE_DIMS,
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m6.handover_curriculum import (
    ContinuousMixedScaleSpec,
    SubBlockSpec,
    build_continuous_mixed_scale_batch,
    sample_continuous_mixed_scale_spec,
)
from aio.m6.model import M6_SIZES
from aio.m6.trainer import M6TrainConfig, M6Trainer, _mix_hash


_LOCAL_SCALAR_DENSE = torch.ops.aten._local_scalar_dense.default
_NONZERO_OP = torch.ops.aten.nonzero.default
_TO_COPY_OP = torch.ops.aten._to_copy.default
_COPY_INPLACE_OP = torch.ops.aten.copy_.default
_ALL_OP = torch.ops.aten.all.default
_ANY_OP = torch.ops.aten.any.default


def _first_user_frame_label(repo_root_str: str) -> str:
    """Fast O(depth) stack walk finding the first repo callsite triggering a sync op."""
    try:
        frame = sys._getframe(2)
    except ValueError:
        return "<unknown>"
    fallback = "<unknown>"
    steps = 0
    while frame is not None and steps < 24:
        code = frame.f_code
        fname = code.co_filename
        if (
            "torch/" not in fname
            and "torch\\" not in fname
            and os.path.basename(fname) != "profile_m63_step_breakdown.py"
        ):
            rel = fname
            if rel.startswith(repo_root_str):
                rel = rel[len(repo_root_str) :].lstrip("/\\")
            return f"{rel}:{frame.f_lineno} ({code.co_name})"
        if fallback == "<unknown>" and os.path.basename(fname) != "profile_m63_step_breakdown.py":
            fallback = f"{Path(fname).name}:{frame.f_lineno} ({code.co_name})"
        frame = frame.f_back
        steps += 1
    return fallback


class _OpCounter(TorchDispatchMode):
    """Exact ATen sync/dispatch counter with per-stage and per-callsite attribution."""

    def __init__(
        self,
        *,
        stage_getter: Optional[Callable[[], str]] = None,
        trace_callsites: bool = True,
        repo_root: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self._stage_getter = stage_getter
        self._trace_callsites = bool(trace_callsites)
        self._repo_root_str = str((repo_root or _REPO_ROOT).resolve())
        self.counts: collections.Counter[str] = collections.Counter()
        self.by_stage: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        self.scalar_callsites: collections.Counter[str] = collections.Counter()
        self.rollout_scalar_callsites: collections.Counter[str] = collections.Counter()
        self.nonzero_callsites: collections.Counter[str] = collections.Counter()
        self.d2h_callsites: collections.Counter[str] = collections.Counter()

    def _record(
        self,
        kind: str,
        callsite_bag: Optional[collections.Counter[str]] = None,
        *,
        is_cuda: bool = False,
        rollout_bag: Optional[collections.Counter[str]] = None,
    ) -> None:
        self.counts[kind] += 1
        if is_cuda:
            self.counts[f"cuda_{kind}"] += 1
        stage = self._stage_getter() if self._stage_getter is not None else "root"
        self.by_stage[stage][kind] += 1
        if is_cuda:
            self.by_stage[stage][f"cuda_{kind}"] += 1
        if self._trace_callsites and callsite_bag is not None:
            loc = _first_user_frame_label(self._repo_root_str)
            callsite_bag[loc] += 1
            if rollout_bag is not None and not (stage == "env_batch_build" or stage.startswith("env_")):
                rollout_bag[loc] += 1

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Optional[dict[str, Any]] = None) -> Any:
        kw = kwargs or {}
        if func is _LOCAL_SCALAR_DENSE:
            src0 = args[0] if args else None
            is_cuda = isinstance(src0, torch.Tensor) and src0.device.type == "cuda"
            self._record("scalar_read", self.scalar_callsites, is_cuda=is_cuda, rollout_bag=self.rollout_scalar_callsites)
        elif func is _NONZERO_OP:
            src0 = args[0] if args else None
            is_cuda = isinstance(src0, torch.Tensor) and src0.device.type == "cuda"
            self._record("nonzero", self.nonzero_callsites, is_cuda=is_cuda)
        elif func is _TO_COPY_OP:
            src = args[0] if args else None
            dst_dev = kw.get("device")
            if (
                isinstance(src, torch.Tensor)
                and src.device.type == "cuda"
                and dst_dev is not None
                and torch.device(dst_dev).type == "cpu"
            ):
                self._record("d2h_copy", self.d2h_callsites)
        elif func is _COPY_INPLACE_OP and len(args) >= 2:
            dst, src = args[0], args[1]
            if (
                isinstance(dst, torch.Tensor)
                and isinstance(src, torch.Tensor)
                and src.device.type == "cuda"
                and dst.device.type == "cpu"
            ):
                self._record("d2h_copy", self.d2h_callsites)
        elif func is _ALL_OP:
            self.counts["all_reduce"] += 1
        elif func is _ANY_OP:
            self.counts["any_reduce"] += 1
        return func(*args, **kw)


@dataclass
class _SpanAccum:
    calls: int = 0
    wall_incl_ms: float = 0.0
    wall_excl_ms: float = 0.0
    cuda_events: list[tuple[Any, Any]] = field(default_factory=list)


class StepBreakdownProfiler:
    """Non-invasive nested CPU + deferred-CUDA-Event profiler for `M6Trainer` Phase 1 steps.

    Records exact inclusive/exclusive wall ms (and CUDA Event GPU ms without injecting mid-step
    synchronization) across all sub-stages of `_phase1_collect_best_of_3` / `phase1_collect` and
    `phase1_update`, while exposing the live active stage name to `_OpCounter`.
    """

    def __init__(
        self,
        trainer: M6Trainer,
        *,
        use_cuda_events: Optional[bool] = None,
    ) -> None:
        self.trainer = trainer
        self.device = trainer.device
        self.use_cuda_events = (
            (self.device.type == "cuda" and torch.cuda.is_available())
            if use_cuda_events is None
            else bool(use_cuda_events and self.device.type == "cuda" and torch.cuda.is_available())
        )
        self._stack: list[tuple[str, float, float]] = []
        self._spans: dict[str, _SpanAccum] = collections.defaultdict(_SpanAccum)
        self._patches: list[tuple[Any, str, Any, bool]] = []
        self._in_env_build: bool = False
        self._in_prehistory: bool = False
        self._expected_pre: int = 0
        self._in_update: bool = False
        self._in_collect: bool = False
        self._step_wall_start: float = 0.0
        self._step_wall_ms: float = 0.0
        self._step_cuda_ev: Optional[tuple[Any, Any]] = None
        self._collect_wall_ms: float = 0.0
        self._update_wall_ms: float = 0.0
        self._prehistory_wall_ms: float = 0.0
        self._prehistory_start: Optional[float] = None
        self._prehistory_cuda_ev: Optional[tuple[Any, Any]] = None
        self._prehistory_cuda_events: list[tuple[Any, Any]] = []

    def current_stage(self) -> str:
        if self._stack:
            return self._stack[-1][0]
        if self._in_prehistory:
            return "prehistory_other"
        if self._in_update:
            return "update_other"
        if self._in_collect:
            return "collect_other"
        return "root"

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        ev0 = ev1 = None
        if self.use_cuda_events:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        self._stack.append((name, t0, 0.0))
        try:
            yield
        finally:
            t1 = time.perf_counter()
            if self.use_cuda_events and ev1 is not None:
                ev1.record()
            _nm, _t0, child_ms = self._stack.pop()
            incl_ms = (t1 - t0) * 1000.0
            excl_ms = max(0.0, incl_ms - child_ms)
            acc = self._spans[name]
            acc.calls += 1
            acc.wall_incl_ms += incl_ms
            acc.wall_excl_ms += excl_ms
            if self.use_cuda_events and ev0 is not None and ev1 is not None:
                acc.cuda_events.append((ev0, ev1))
            if self._stack:
                p_name, p_t0, p_child = self._stack[-1]
                self._stack[-1] = (p_name, p_t0, p_child + incl_ms)

    def _patch(self, owner: Any, attr: str, wrapper_fn: Any) -> None:
        had_in_dict = hasattr(owner, "__dict__") and (attr in owner.__dict__)
        orig = owner.__dict__[attr] if had_in_dict else getattr(owner, attr)
        self._patches.append((owner, attr, orig, had_in_dict))
        setattr(owner, attr, wrapper_fn(orig))

    def _prefix_stage(self, base: str) -> str:
        if self._in_env_build:
            return f"env_{base}"
        if self._in_prehistory:
            return f"pre_{base}"
        return base

    def _install_patches(self) -> None:
        tr = self.trainer

        # (a) env batch build + detect exact `pre` for prehistory boundary tracking
        def _wrap_load_ep(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                self._in_env_build = True
                try:
                    with self.span("env_batch_build"):
                        res = orig(*args, **kwargs)
                finally:
                    self._in_env_build = False
                # Tuple element [7] is `pre` (int)
                if isinstance(res, tuple) and len(res) >= 8:
                    self._expected_pre = int(res[7])
                return res

            return wrapped

        self._patch(tr, "_load_phase1_episode", _wrap_load_ep)

        # (b) + (f) hflash_observe & hflash_step (also marks exact prehistory enter/exit!)
        # In `_phase1_collect_best_of_3` (lines 1654, 1739-1770), outside `_load_phase1_episode`:
        #   - Call #1 with k==0 is `obs0` (line 1654).
        #   - Call #2 with k==0 is `k_p == 0` of `for k_p in range(pre):` (line 1740).
        #   - `hflash_step(..., k_p == pre - 1)` (line 1769) closes the prehistory loop.
        pre_obs0_seen = {"count": 0, "done": False}

        def _wrap_observe_with_pre(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(batch: Any, state: Any, k: int, *args: Any, **kwargs: Any) -> Any:
                k_i = int(k)
                if (
                    self._in_collect
                    and (not self._in_env_build)
                    and self._expected_pre > 0
                    and (not pre_obs0_seen["done"])
                    and k_i == 0
                ):
                    pre_obs0_seen["count"] += 1
                    if pre_obs0_seen["count"] == 2:
                        self._in_prehistory = True
                        self._prehistory_start = time.perf_counter()
                        if self.use_cuda_events:
                            ev_p0 = torch.cuda.Event(enable_timing=True)
                            ev_p0.record()
                            self._prehistory_cuda_ev = (ev_p0, None)
                stage = self._prefix_stage("hflash_observe")
                with self.span(stage):
                    return orig(batch, state, k, *args, **kwargs)

            return wrapped

        def _wrap_step(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(batch: Any, state: Any, action: Any, k: int, *args: Any, **kwargs: Any) -> Any:
                k_i = int(k)
                is_wired = getattr(batch, "wiring_spec", None) is not None
                base_name = "hflash_step_wired" if is_wired else "hflash_step_linear"
                stage = self._prefix_stage(base_name)
                with self.span(stage):
                    out = orig(batch, state, action, k, *args, **kwargs)
                if self._in_prehistory and k_i == (self._expected_pre - 1):
                    self._in_prehistory = False
                    pre_obs0_seen["done"] = True
                    if self._prehistory_start is not None:
                        self._prehistory_wall_ms += (time.perf_counter() - self._prehistory_start) * 1000.0
                        self._prehistory_start = None
                    if self.use_cuda_events and self._prehistory_cuda_ev is not None:
                        ev_p0 = self._prehistory_cuda_ev[0]
                        ev_p1 = torch.cuda.Event(enable_timing=True)
                        ev_p1.record()
                        self._prehistory_cuda_events.append((ev_p0, ev_p1))
                        self._prehistory_cuda_ev = None
                return out

            return wrapped

        self._patch(m6_tr, "hflash_observe", _wrap_observe_with_pre)
        self._patch(m6_tr, "hflash_step", _wrap_step)

        # (c) Student policy step & update forward_seq
        def _wrap_policy_step(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                with self.span(self._prefix_stage("student_step")):
                    return orig(*args, **kwargs)

            return wrapped

        def _wrap_ema_step(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                with self.span(self._prefix_stage("ema_step")):
                    return orig(*args, **kwargs)

            return wrapped

        def _wrap_forward_seq(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                stage = "update_forward_seq" if self._in_update else "student_forward_seq"
                with self.span(stage):
                    return orig(*args, **kwargs)

            return wrapped

        self._patch(tr.policy, "step", _wrap_policy_step)
        self._patch(tr.ema_policy, "step", _wrap_ema_step)
        self._patch(tr, "_forward_seq_fn", _wrap_forward_seq)

        # (d) OmniPlan teacher act + DAgger encode + DAgger forward_seq
        def _wrap_omni_act(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(ctl_self: Any, *args: Any, **kwargs: Any) -> Any:
                with self.span(self._prefix_stage("omniplan_act")):
                    return orig(ctl_self, *args, **kwargs)

            return wrapped

        def _wrap_omni_encode(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                with self.span(self._prefix_stage("omniplan_dagger_encode")):
                    return orig(*args, **kwargs)

            return wrapped

        self._patch(AIOM2Controller, "act", _wrap_omni_act)
        self._patch(m6_tr, "encode_public_obs_m2_dual", _wrap_omni_encode)
        if tr.phase1_teacher_net is not None and hasattr(tr.phase1_teacher_net, "forward_seq"):
            def _wrap_omni_fwd_seq(orig: Callable[..., Any]) -> Callable[..., Any]:
                @functools.wraps(orig)
                def wrapped(*args: Any, **kwargs: Any) -> Any:
                    with self.span("omniplan_dagger_forward_seq"):
                        return orig(*args, **kwargs)

                return wrapped

            self._patch(tr.phase1_teacher_net, "forward_seq", _wrap_omni_fwd_seq)

        # (e) WCL-Oracle (`damped_ora`) vs Aux-Oracle (`aux_oracle`, replan_every >= 999999)
        def _is_aux_ora(ora_self: AdaptiveCausalOracleM2) -> bool:
            return int(getattr(ora_self, "replan_every", 1)) >= 999999

        def _wrap_ora_reset(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(ora_self: AdaptiveCausalOracleM2, *args: Any, **kwargs: Any) -> Any:
                nm = "aux_oracle_reset" if _is_aux_ora(ora_self) else "wcl_oracle_reset"
                with self.span(nm):
                    return orig(ora_self, *args, **kwargs)

            return wrapped

        def _wrap_ora_query(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(ora_self: AdaptiveCausalOracleM2, *args: Any, **kwargs: Any) -> Any:
                with self.span("wcl_oracle_query"):
                    return orig(ora_self, *args, **kwargs)

            return wrapped

        def _wrap_ora_ensure_lin(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(ora_self: AdaptiveCausalOracleM2, *args: Any, **kwargs: Any) -> Any:
                nm = "aux_oracle_linearize" if _is_aux_ora(ora_self) else "wcl_oracle_linearize"
                with self.span(nm):
                    return orig(ora_self, *args, **kwargs)

            return wrapped

        def _wrap_ora_sr(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(ora_self: AdaptiveCausalOracleM2, *args: Any, **kwargs: Any) -> Any:
                nm = "aux_oracle_sr_targets" if _is_aux_ora(ora_self) else "wcl_oracle_sr_targets"
                with self.span(nm):
                    return orig(ora_self, *args, **kwargs)

            return wrapped

        self._patch(AdaptiveCausalOracleM2, "reset", _wrap_ora_reset)
        self._patch(AdaptiveCausalOracleM2, "query", _wrap_ora_query)
        self._patch(AdaptiveCausalOracleM2, "ensure_linearized", _wrap_ora_ensure_lin)
        self._patch(AdaptiveCausalOracleM2, "extract_step_response_targets", _wrap_ora_sr)

        # (g) Obs/feature packing, prior/gauge masking, slicing, box_v2 geom, aux snap, frame stacking
        def _make_simple_wrap(stage_base: str, *, prefix_pre: bool = True) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _decorator(orig: Callable[..., Any]) -> Callable[..., Any]:
                @functools.wraps(orig)
                def wrapped(*args: Any, **kwargs: Any) -> Any:
                    nm = self._prefix_stage(stage_base) if prefix_pre else stage_base
                    with self.span(nm):
                        return orig(*args, **kwargs)

                return wrapped

            return _decorator

        for attr, stg, ppre in (
            ("apply_generalized_prior_mask", "prior_mask", True),
            ("_mask_obs_by_prior", "prior_mask", True),
            ("apply_gauge_to_obs", "gauge_aug", True),
            ("extract_m6_step_features", "extract_m6_features", True),
            ("_slice_obs_rows", "slice_obs_rows", True),
            ("_resolve_tick_box_geom", "box_v2_geom", True),
            ("compute_public_write_auth_and_clip", "write_auth_clip", True),
            ("_incumbent_prehistory_action", "incumbent_action", True),
            ("extract_privileged_snapshot", "priv_snapshot", False),
            ("extract_fault_targets_m2", "fault_targets", False),
            ("compute_obs_clean_mask", "obs_clean_mask", False),
            ("compute_best_of_3_outcomes_and_weights", "b3_selection", False),
            ("stack_tri_frames", "frame_stacking", False),
            ("pack_tri_trajectory", "traj_pack_d2h", False),
            ("stack_dual_frames", "frame_stacking", False),
            ("pack_dual_trajectory", "traj_pack_d2h", False),
        ):
            if hasattr(m6_tr, attr):
                self._patch(m6_tr, attr, _make_simple_wrap(stg, prefix_pre=ppre))

        # (h) phase1_update sub-stages: aux_heads, aux/sel losses, backward, grad_clip, MuonAdamW.step, EMA
        if tr.aux_heads is not None:
            self._patch(tr.aux_heads, "forward", _make_simple_wrap("update_aux_heads", prefix_pre=False))
        self._patch(m6_tr, "compute_aux_physics_loss", _make_simple_wrap("update_aux_loss", prefix_pre=False))
        self._patch(m6_tr, "compute_selective_edge_bce_loss", _make_simple_wrap("update_sel_bce_loss", prefix_pre=False))
        self._patch(m6_tr, "_clip_m6_grads", _make_simple_wrap("update_grad_clip", prefix_pre=False))
        self._patch(tr.optimizer, "step", _make_simple_wrap("update_optim_step", prefix_pre=False))
        self._patch(m6_tr, "_update_ema", _make_simple_wrap("update_ema", prefix_pre=False))

        def _wrap_tensor_backward(orig: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig)
            def wrapped(t_self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                if self._in_update:
                    with self.span("update_backward"):
                        return orig(t_self, *args, **kwargs)
                return orig(t_self, *args, **kwargs)

            return wrapped

        self._patch(torch.Tensor, "backward", _wrap_tensor_backward)

    def _uninstall_patches(self) -> None:
        while self._patches:
            owner, attr, orig, had_in_dict = self._patches.pop()
            if had_in_dict or isinstance(owner, type):
                setattr(owner, attr, orig)
            else:
                try:
                    delattr(owner, attr)
                except AttributeError:
                    pass

    def __enter__(self) -> "StepBreakdownProfiler":
        self._install_patches()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._uninstall_patches()

    def run_step(self, step_idx: int, *, lr: float = 1e-4, p_student: float = 0.0) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Execute ONE full Phase 1 step (`phase1_collect` + `phase1_update`) under profiler instrumentation."""
        if self.use_cuda_events:
            torch.cuda.synchronize(self.device)
            ev_s0 = torch.cuda.Event(enable_timing=True)
            ev_s1 = torch.cuda.Event(enable_timing=True)
            ev_s0.record()
            self._step_cuda_ev = (ev_s0, ev_s1)
        self._step_wall_start = time.perf_counter()

        self._in_collect = True
        tc0 = time.perf_counter()
        try:
            traj, collect_stats = self.trainer.phase1_collect(step_idx, p_student=p_student, prefetcher=None)
        finally:
            self._collect_wall_ms = (time.perf_counter() - tc0) * 1000.0
            self._in_collect = False
            self._in_prehistory = False

        self.trainer.recent_ring.append(traj)

        self._in_update = True
        tu0 = time.perf_counter()
        try:
            update_stats = self.trainer.phase1_update(lr_now=float(lr))
        finally:
            self._update_wall_ms = (time.perf_counter() - tu0) * 1000.0
            self._in_update = False

        if self.use_cuda_events and self._step_cuda_ev is not None:
            self._step_cuda_ev[1].record()
            torch.cuda.synchronize(self.device)
        self._step_wall_ms = (time.perf_counter() - self._step_wall_start) * 1000.0
        return traj, collect_stats, update_stats

    def summarize(self) -> dict[str, Any]:
        """Return exact reconciled ms breakdown across headline (a)-(h) buckets + fine sub-stages."""
        sub_stages: dict[str, dict[str, Any]] = {}
        for name, acc in sorted(self._spans.items()):
            cuda_ms: Optional[float] = None
            if self.use_cuda_events:
                cuda_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in acc.cuda_events)
            sub_stages[name] = {
                "calls": int(acc.calls),
                "wall_incl_ms": round(acc.wall_incl_ms, 4),
                "wall_excl_ms": round(acc.wall_excl_ms, 4),
                "cuda_ms": (round(cuda_ms, 4) if cuda_ms is not None else None),
            }

        def _w_excl(*keys: str) -> float:
            return sum(self._spans[k].wall_excl_ms for k in keys if k in self._spans)

        def _w_incl(*keys: str) -> float:
            return sum(self._spans[k].wall_incl_ms for k in keys if k in self._spans)

        def _c_ms(*keys: str) -> Optional[float]:
            if not self.use_cuda_events:
                return None
            return sum(
                sum(float(e0.elapsed_time(e1)) for e0, e1 in self._spans[k].cuda_events)
                for k in keys
                if k in self._spans
            )

        # Exact 8 headline buckets (a)-(h), mutually exclusive so they sum cleanly to total step time!
        a_env_ms = _w_incl("env_batch_build")
        b_pre_ms = self._prehistory_wall_ms
        c_stu_ms = _w_excl("student_step", "ema_step")
        d_omni_keys = ("omniplan_act", "omniplan_dagger_encode", "omniplan_dagger_forward_seq")
        d_omni_ms = _w_excl(*d_omni_keys)
        e_ora_keys = ("wcl_oracle_reset", "wcl_oracle_query", "wcl_oracle_linearize", "wcl_oracle_sr_targets")
        e_ora_ms = _w_excl(*e_ora_keys)
        f_sim_keys = ("hflash_step_linear", "hflash_step_wired")
        f_sim_ms = _w_excl(*f_sim_keys)
        g_obs_keys = (
            "hflash_observe",
            "prior_mask",
            "gauge_aug",
            "extract_m6_features",
            "slice_obs_rows",
            "box_v2_geom",
            "write_auth_clip",
            "incumbent_action",
            "priv_snapshot",
            "fault_targets",
            "obs_clean_mask",
            "aux_oracle_reset",
            "aux_oracle_linearize",
            "aux_oracle_sr_targets",
            "b3_selection",
            "frame_stacking",
            "traj_pack_d2h",
        )
        g_obs_ms = _w_excl(*g_obs_keys)
        h_upd_ms = self._update_wall_ms

        upd_fwd_ms = _w_excl("update_forward_seq", "update_aux_heads")
        upd_loss_ms = _w_excl("update_aux_loss", "update_sel_bce_loss")
        upd_bwd_ms = _w_excl("update_backward")
        upd_opt_ms = _w_excl("update_grad_clip", "update_optim_step", "update_ema")
        upd_other_ms = max(0.0, h_upd_ms - (upd_fwd_ms + upd_loss_ms + upd_bwd_ms + upd_opt_ms))

        rollout_accounted_ms = a_env_ms + b_pre_ms + c_stu_ms + d_omni_ms + e_ora_ms + f_sim_ms + g_obs_ms
        rollout_other_ms = max(0.0, self._collect_wall_ms - rollout_accounted_ms)

        total_cuda_ms: Optional[float] = None
        pre_cuda_ms: Optional[float] = None
        if self.use_cuda_events and self._step_cuda_ev is not None:
            total_cuda_ms = float(self._step_cuda_ev[0].elapsed_time(self._step_cuda_ev[1]))
            pre_cuda_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in self._prehistory_cuda_events)

        total_ms = max(1e-9, self._step_wall_ms)
        headline_wall_ms = {
            "a_env_batch_build_ms": round(a_env_ms, 3),
            "b_prehistory_replay_ms": round(b_pre_ms, 3),
            "c_student_step_ms": round(c_stu_ms, 3),
            "d_omniplan_step_ms": round(d_omni_ms, 3),
            "e_wcl_oracle_ms": round(e_ora_ms, 3),
            "f_hflash_step_ms": round(f_sim_ms, 3),
            "g_obs_feature_pack_ms": round(g_obs_ms, 3),
            "g_sub_aux_oracle_ms": round(_w_excl("aux_oracle_reset", "aux_oracle_linearize", "aux_oracle_sr_targets"), 3),
            "g_sub_hflash_observe_ms": round(_w_excl("hflash_observe"), 3),
            "g_sub_extract_features_ms": round(_w_excl("extract_m6_features"), 3),
            "g_sub_priv_and_fault_ms": round(_w_excl("priv_snapshot", "fault_targets"), 3),
            "g_sub_slice_and_clip_ms": round(_w_excl("slice_obs_rows", "box_v2_geom", "write_auth_clip", "prior_mask", "gauge_aug"), 3),
            "g_sub_stack_and_pack_ms": round(_w_excl("b3_selection", "frame_stacking", "traj_pack_d2h"), 3),
            "rollout_other_ms": round(rollout_other_ms, 3),
            "h_phase1_update_ms": round(h_upd_ms, 3),
            "h_sub_forward_seq_ms": round(upd_fwd_ms, 3),
            "h_sub_aux_sel_loss_ms": round(upd_loss_ms, 3),
            "h_sub_backward_ms": round(upd_bwd_ms, 3),
            "h_sub_optim_clip_ema_ms": round(upd_opt_ms, 3),
            "h_sub_other_ms": round(upd_other_ms, 3),
            "collect_total_ms": round(self._collect_wall_ms, 3),
            "step_total_ms": round(self._step_wall_ms, 3),
        }
        headline_pct = {
            k: round(100.0 * float(v) / total_ms, 2)
            for k, v in headline_wall_ms.items()
            if k
            in (
                "a_env_batch_build_ms",
                "b_prehistory_replay_ms",
                "c_student_step_ms",
                "d_omniplan_step_ms",
                "e_wcl_oracle_ms",
                "f_hflash_step_ms",
                "g_obs_feature_pack_ms",
                "rollout_other_ms",
                "h_phase1_update_ms",
            )
        }
        headline_cuda_ms: Optional[dict[str, Optional[float]]] = None
        if self.use_cuda_events:
            headline_cuda_ms = {
                "a_env_batch_build_ms": (round(_c_ms("env_batch_build") or 0.0, 3)),
                "b_prehistory_replay_ms": (round(pre_cuda_ms or 0.0, 3)),
                "c_student_step_ms": (round(_c_ms("student_step", "ema_step") or 0.0, 3)),
                "d_omniplan_step_ms": (round(_c_ms(*d_omni_keys) or 0.0, 3)),
                "e_wcl_oracle_ms": (round(_c_ms(*e_ora_keys) or 0.0, 3)),
                "f_hflash_step_ms": (round(_c_ms(*f_sim_keys) or 0.0, 3)),
                "g_obs_feature_pack_ms": (round(_c_ms(*g_obs_keys) or 0.0, 3)),
                "h_sub_forward_seq_ms": (round(_c_ms("update_forward_seq", "update_aux_heads") or 0.0, 3)),
                "h_sub_backward_ms": (round(_c_ms("update_backward") or 0.0, 3)),
                "h_sub_optim_clip_ema_ms": (round(_c_ms("update_grad_clip", "update_optim_step", "update_ema") or 0.0, 3)),
                "step_total_ms": (round(total_cuda_ms or 0.0, 3)),
            }

        return {
            "headline_wall_ms": headline_wall_ms,
            "headline_pct": headline_pct,
            "headline_cuda_ms": headline_cuda_ms,
            "sub_stages": sub_stages,
        }


# ==============================================================================
# Canonical s6209 Profiling Scenarios & Continuous-Scale Shape Audit
# ==============================================================================
SCENARIO_PRESETS: tuple[str, ...] = (
    "12x5",
    "24x10",
    "wired",
    "cont_n37x30",
    "quiet_12x5",
    "blind_12x5",
    "partial_both_12x5",
    "48x20",
    "mech",
)


def make_cont_n37x30_spec(*, prior_mode: Literal["full", "sign_only", "pair_only", "partial_both", "none"] = "full") -> ContinuousMixedScaleSpec:
    """Construct the exact `s6209` step-23 `cont_n37x30` mixed coupled + decoupled spec (`C=37, M=30`).

    Matches `sample_continuous_mixed_scale_spec` at `s6209` step 23:
    `(12x5) + (3x3) + (4x4) + 18 x (1x1) = 37 CVs, 30 MVs`!
    """
    blocks = (
        SubBlockSpec("coupled_mimo", 12, 5, "long_delay_rhp"),
        SubBlockSpec("coupled_mimo", 3, 3, "periodic_disturbance"),
        SubBlockSpec("coupled_mimo", 4, 4, "grade_transition"),
        *(SubBlockSpec("independent_1x1", 1, 1, "standard_v2") for _ in range(18)),
    )
    sp = 1.0 if prior_mode in ("full", "sign_only") else (0.5 if prior_mode == "partial_both" else 0.0)
    pp = 1.0 if prior_mode in ("full", "pair_only") else (0.5 if prior_mode == "partial_both" else 0.0)
    return ContinuousMixedScaleSpec(
        n_loops=37,
        total_cv=37,
        total_mv=30,
        pack_kind="mixed_coupled_and_independent",
        blocks=blocks,
        coupled_shapes=((12, 5), (3, 3), (4, 4)),
        n_independent=18,
        prior_mode=prior_mode,
        sign_prob=sp,
        pair_prob=pp,
        zone_cv_fraction=0.0,
        permute_slots=True,
    )


def _make_scenario_ticket_and_builder(
    scenario: str,
    *,
    batch_size: int,
    prehistory: int,
    seed: int,
) -> tuple[
    Callable[[int, SearchDistillConfig], SearchTicket],
    Callable[..., Any],
    bool,
    Optional[dict[str, float]],
]:
    """Return `(ticket_sampler, batch_builder, handover_curriculum, prior_mix_override)` for `scenario`."""
    sc = str(scenario).strip().lower()
    if sc not in SCENARIO_PRESETS:
        raise ValueError(f"Unsupported scenario={scenario!r}; expected one of {SCENARIO_PRESETS}")

    b_raw = max(3, int(batch_size))
    pre = max(0, int(prehistory))

    def _lin_ticket(
        shape: str,
        *,
        wired: bool = False,
        quiet: bool = False,
        prior_mode: Literal["full", "primary_only", "mixed", "none"] = "full",
        family: str = "standard_v2",
        pre_steps: int = pre,
    ) -> Callable[[int, SearchDistillConfig], SearchTicket]:
        dims = _SEARCH_LINEAR_SHAPE_DIMS[shape]

        def _sample(iter_idx: int, _cfg: SearchDistillConfig) -> SearchTicket:
            return SearchTicket(
                iter_idx=int(iter_idx),
                domain="hflash_linear",
                domain_draw_idx=int(iter_idx),
                family=family,
                shape=shape,
                dims=dims,
                comp_z=None,
                comp_topology=None,
                mother_topology=None,
                prior_mode=prior_mode,
                prehistory_steps=int(pre_steps),
                prehistory_mode=("prbs" if prior_mode == "none" else "pi"),
                quiet=bool(quiet),
                use_work_order=bool(wired),
                batch_size=b_raw,
                env_seed=int(seed) + 101 + int(iter_idx),
                wo_seed=int(seed) + 202 + int(iter_idx),
                search_seed=int(seed) + 303 + int(iter_idx),
            )

        return _sample

    if sc == "12x5":
        return _lin_ticket("12x5", wired=False, prior_mode="full"), build_batch_for_search_ticket, False, None
    if sc == "24x10":
        return _lin_ticket("24x10", wired=False, prior_mode="full"), build_batch_for_search_ticket, False, None
    if sc == "48x20":
        return _lin_ticket("48x20", wired=False, prior_mode="full"), build_batch_for_search_ticket, False, None
    if sc == "wired":
        return _lin_ticket("12x5", wired=True, prior_mode="full"), build_batch_for_search_ticket, False, None
    if sc == "quiet_12x5":
        return _lin_ticket("12x5", wired=False, quiet=True, prior_mode="full"), build_batch_for_search_ticket, False, None
    if sc == "blind_12x5":
        return _lin_ticket("12x5", wired=False, quiet=False, prior_mode="none", pre_steps=0), build_batch_for_search_ticket, False, None
    if sc == "partial_both_12x5":
        return (
            _lin_ticket("12x5", wired=False, quiet=False, prior_mode="full"),
            build_batch_for_search_ticket,
            True,
            {"partial_both": 1.0},
        )
    if sc == "mech":
        def _mech_ticket(iter_idx: int, _cfg: SearchDistillConfig) -> SearchTicket:
            return SearchTicket(
                iter_idx=int(iter_idx),
                domain="hflash_mech",
                domain_draw_idx=int(iter_idx),
                family="excstr",
                shape="mech",
                dims=None,
                comp_z=None,
                comp_topology=None,
                mother_topology=None,
                prior_mode="full",
                prehistory_steps=pre,
                prehistory_mode="pi",
                quiet=False,
                use_work_order=False,
                batch_size=b_raw,
                env_seed=int(seed) + 101 + int(iter_idx),
                wo_seed=int(seed) + 202 + int(iter_idx),
                search_seed=int(seed) + 303 + int(iter_idx),
            )

        return _mech_ticket, build_batch_for_search_ticket, False, None

    # cont_n37x30: exact s6209 step-23 continuous mixed-scale 37x30 plant!
    spec = make_cont_n37x30_spec(prior_mode="full")

    def _cont_builder(ticket: SearchTicket, *, steps: int, device: Any = "cpu") -> tuple[Any, Any, dict[str, Any]]:
        return build_continuous_mixed_scale_batch(
            spec,
            batch_size=int(ticket.batch_size),
            steps=int(steps),
            prehistory_steps=int(ticket.prehistory_steps),
            quiet=bool(ticket.quiet),
            seed=int(ticket.env_seed),
            device=device,
        )

    return _lin_ticket("12x5", wired=False, prior_mode="full"), _cont_builder, False, None


def _build_synthetic_omniplan(size: str, *, seed: int) -> AIOM2Net:
    """Build a deterministic `AIOM2Net` teacher matching the requested model scale when no checkpoint is supplied."""
    torch.manual_seed(int(seed) ^ 0x2852)
    if size == "flagship":
        # Matches production `AIO M.2.52M.OmniPlan`
        return AIOM2Net(d=448, n_layers=12, n_heads=8, d_pair=64, n_plan_iters=3, window=256)
    if size in ("large", "xl"):
        # Matches `AIO M.2.28M.OmniPlan`
        return AIOM2Net(d=384, n_layers=10, n_heads=8, d_pair=48, n_plan_iters=3, window=256)
    # Compact CPU-friendly OmniPlan for `small`/`base` profiling
    return AIOM2Net(d=128, n_layers=4, n_heads=4, d_pair=24, n_plan_iters=2, window=128, max_lag=64)


def audit_handover_shape_cardinality(
    *,
    steps: int = 50,
    seed: int = 6209,
    handover_continuous_scale_prob: float = 0.35,
    handover_max_loops: int = 48,
    phase1_batch_size: int = 64,
) -> dict[str, Any]:
    """Deterministically count unique `(C, M)` and `(B_tri, shape, pre)` shapes generated by `s6209`."""
    cfg = M6TrainConfig(
        size="flagship",
        seed=int(seed),
        phase1_best_of_3=True,
        handover_curriculum=True,
        handover_continuous_scale_prob=float(handover_continuous_scale_prob),
        handover_max_loops=int(handover_max_loops),
        phase1_batch_size=int(phase1_batch_size),
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<audit>",
        obs_version="clean_v2",
        action_space="box_v2",
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        compact_ms=True,
    )
    tcfg = cfg.to_phase1_ticket_config()
    unique_cm: set[tuple[Any, Any]] = set()
    unique_cont_cm: set[tuple[int, int]] = set()
    unique_b_shape_pre: set[tuple[int, Any, int]] = set()
    domain_counts: collections.Counter[str] = collections.Counter()
    pre_counts: collections.Counter[int] = collections.Counter()
    prior_mode_counts: collections.Counter[str] = collections.Counter()

    for step_idx in range(1, int(steps) + 1):
        tkt = sample_search_ticket(step_idx - 1, tcfg)
        b_tri = max(1, int(tkt.batch_size) // 3)
        hc_rng = random.Random(_mix_hash(int(cfg.seed), step_idx, "m63_handover_curr_v1") & 0x7FFFFFFF)
        use_cont = hc_rng.random() < float(cfg.handover_continuous_scale_prob)
        if use_cont:
            spec = sample_continuous_mixed_scale_spec(hc_rng, max_loops=int(cfg.handover_max_loops))
            b_cap = int(cfg.phase1_batch_size)
            if spec.total_cv >= 40:
                b_cap = min(b_cap, int(cfg.max_batch_48))
            elif spec.total_cv >= 20:
                b_cap = min(b_cap, int(cfg.max_batch_24))
            b_eff = max(1, b_cap // 3)
            cm_key: tuple[Any, Any] = (int(spec.total_cv), int(spec.total_mv))
            unique_cont_cm.add((int(spec.total_cv), int(spec.total_mv)))
            dom = "hflash_handover_cont"
            pmode = str(spec.prior_mode)
        else:
            b_eff = b_tri
            cm_key = (int(tkt.dims[0]), int(tkt.dims[1])) if tkt.dims is not None else (str(tkt.shape), str(tkt.family))
            dom = str(tkt.domain)
            pmode = str(tkt.prior_mode)
        unique_cm.add(cm_key)
        unique_b_shape_pre.add((b_eff, cm_key, int(tkt.prehistory_steps)))
        domain_counts[dom] += 1
        pre_counts[int(tkt.prehistory_steps)] += 1
        prior_mode_counts[pmode] += 1

    return {
        "steps": int(steps),
        "seed": int(seed),
        "cont_steps": int(domain_counts.get("hflash_handover_cont", 0)),
        "unique_cont_cm_count": len(unique_cont_cm),
        "unique_total_shape_count": len(unique_cm),
        "unique_b_shape_pre_count": len(unique_b_shape_pre),
        "unique_cont_cm": [list(pair) for pair in sorted(unique_cont_cm)],
        "domain_counts": dict(domain_counts),
        "prehistory_counts": {str(k): int(v) for k, v in sorted(pre_counts.items())},
        "prior_mode_counts": dict(prior_mode_counts),
    }


def profile_scenario(
    scenario: str,
    *,
    size: str = "small",
    device: str = "cpu",
    episode_steps: int = 32,
    prehistory: int = 16,
    batch_size: int = 6,
    updates_per_iter: int = 2,
    oracle_horizon: int = 40,
    teacher: Literal["omniplan", "oracle"] = "omniplan",
    teacher_ckpt: Optional[str] = None,
    bf16: bool = False,
    compile_model: bool = False,
    grad_ckpt: Optional[bool] = False,
    compact_ms: bool = True,
    aux_coef: float = 0.20,
    sel_bce_coef: float = 0.25,
    gauge_aug: bool = False,
    trace_callsites: bool = True,
    top_callsites: int = 15,
    seed: int = 6209,
    run_sync_audit: bool = True,
) -> dict[str, Any]:
    """Profile one `s6209`-style M.6.3 Best-of-3 step cleanly (Timing Pass + Sync-Audit Pass)."""
    dev = torch.device(device)
    ticket_sampler, batch_builder, use_hc, prior_mix_ovr = _make_scenario_ticket_and_builder(
        scenario, batch_size=batch_size, prehistory=prehistory, seed=seed
    )

    def _build_trainer(tmp_dir: Path) -> M6Trainer:
        t_net: Optional[AIOM2Net] = None
        t_ckpt: Optional[str] = teacher_ckpt
        if teacher == "omniplan" and not teacher_ckpt:
            t_net = _build_synthetic_omniplan(size, seed=seed)
            t_ckpt = "<synthetic_omniplan>"
        cfg = M6TrainConfig(
            size=size,
            obs_version="clean_v2",
            action_space="box_v2",
            selective_graph=True,
            edge_gate_mode="softmax_sink",
            edge_log_n_margin=True,
            edge_log_n_margin_coef=1.0,
            edge_phys_log_n=True,
            compact_ms=bool(compact_ms),
            gauge_invariance_aug=bool(gauge_aug),
            gauge_aug_prob=(0.35 if gauge_aug else 0.0),
            out_dir=str(tmp_dir),
            seed=int(seed),
            device=str(dev),
            bf16=bool(bf16 and dev.type == "cuda"),
            compile_model=bool(compile_model),
            grad_ckpt=grad_ckpt,
            stage="phase1",
            phase1_teacher=teacher,
            phase1_teacher_ckpt=t_ckpt,
            phase1_best_of_3=True,
            phase1_best_of_3_ora_margin=0.02,
            phase1_best_of_3_damping=0.85,
            handover_curriculum=bool(use_hc),
            handover_prior_mix=prior_mix_ovr,
            handover_continuous_scale_prob=0.0,
            phase1_iters=2,
            phase1_batch_size=max(3, int(batch_size)),
            max_batch_24=max(3, int(batch_size)),
            max_batch_48=max(3, int(batch_size)),
            episode_steps=int(episode_steps),
            max_prehistory=max(int(prehistory), 1),
            updates_per_iter=max(1, int(updates_per_iter)),
            update_micro_batch=max(1, int(batch_size)),
            update_micro_batch_24=max(1, int(batch_size)),
            update_micro_batch_48=max(1, int(batch_size)),
            aux_coef=float(aux_coef),
            sel_bce_coef=float(sel_bce_coef),
            oracle_horizon=int(oracle_horizon),
            env_workers=0,
            resume=None,
        )
        return M6Trainer(
            cfg,
            ticket_sampler=ticket_sampler,
            batch_builder=batch_builder,
            phase1_teacher_policy=t_net,
        )

    # Pass 1: Pure Timing Pass (ZERO TorchDispatchMode overhead!)
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    with tempfile.TemporaryDirectory(prefix=f"m63_prof_t_{scenario}_") as td1:
        tr1 = _build_trainer(Path(td1))
        with StepBreakdownProfiler(tr1) as prof_t:
            traj, cs, us = prof_t.run_step(1, lr=1.5e-4, p_student=0.0)
        timing_summary = prof_t.summarize()
        shape_info = {
            "B_tri": max(1, int(batch_size) // 3),
            "B_out": int(traj["cv_feat"].shape[0]),
            "T_total": int(traj["cv_feat"].shape[1]),
            "pre_steps": int(traj["pre_steps"]),
            "C": int(traj["cv_feat"].shape[2]),
            "M": int(traj["mv_feat"].shape[2]),
            "compact_ms_used": bool(traj.get("compact_ms", False)),
            "domain": str(cs.get("domain", "")),
            "family": str(cs.get("family", "")),
            "prior_mode": str(cs.get("prior_mode", "")),
            "ora_eligible_frac": float(cs.get("b3_ora_eligible_frac", 0.0)),
            "quiet_ora_blocked": int(cs.get("b3_quiet_ora_blocked", 0)),
            "blind_ora_blocked": int(cs.get("b3_blind_ora_blocked", 0)),
            "b3_stu_win": float(cs.get("b3_stu_win", 0.0)),
            "b3_omni_win": float(cs.get("b3_omni_win", 0.0)),
            "b3_ora_win": float(cs.get("b3_ora_win", 0.0)),
            "sim_ticks": int(cs.get("sim_ticks", 0)),
            "loss_total": round(float(us["loss_total"]), 6),
        }
        del tr1, traj

    peak_vram_gb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 4)
        if dev.type == "cuda"
        else 0.0
    )

    # Pass 2: Exact Sync-Audit Pass (`_OpCounter(TorchDispatchMode)`) on identical deterministic seed
    sync_summary: dict[str, Any] = {
        "audited": False,
        "total_scalar_reads": 0,
        "total_nonzero": 0,
        "total_d2h_copies": 0,
        "total_host_device_syncs": 0,
        "rollout_update_scalar_reads": 0,
        "rollout_update_nonzero": 0,
        "cuda_scalar_reads": 0,
        "cuda_nonzero": 0,
        "by_stage": {},
        "top_scalar_callsites": [],
        "top_rollout_scalar_callsites": [],
        "top_nonzero_callsites": [],
        "top_d2h_callsites": [],
    }
    if run_sync_audit:
        gc.collect()
        with tempfile.TemporaryDirectory(prefix=f"m63_prof_s_{scenario}_") as td2:
            tr2 = _build_trainer(Path(td2))
            with StepBreakdownProfiler(tr2, use_cuda_events=False) as prof_s:
                with _OpCounter(
                    stage_getter=prof_s.current_stage,
                    trace_callsites=trace_callsites,
                ) as ctr:
                    prof_s.run_step(1, lr=1.5e-4, p_student=0.0)
            by_stage_clean = {
                st: {
                    "scalar_read": int(c.get("scalar_read", 0)),
                    "nonzero": int(c.get("nonzero", 0)),
                    "d2h_copy": int(c.get("d2h_copy", 0)),
                    "cuda_scalar_read": int(c.get("cuda_scalar_read", 0)),
                    "cuda_nonzero": int(c.get("cuda_nonzero", 0)),
                }
                for st, c in sorted(
                    ctr.by_stage.items(),
                    key=lambda kv: -(kv[1].get("scalar_read", 0) + kv[1].get("nonzero", 0) + kv[1].get("d2h_copy", 0)),
                )
            }
            sc_tot = int(ctr.counts.get("scalar_read", 0))
            nz_tot = int(ctr.counts.get("nonzero", 0))
            d2h_tot = int(ctr.counts.get("d2h_copy", 0))
            env_sc = sum(
                int(c.get("scalar_read", 0))
                for st, c in ctr.by_stage.items()
                if st == "env_batch_build" or st.startswith("env_")
            )
            env_nz = sum(
                int(c.get("nonzero", 0))
                for st, c in ctr.by_stage.items()
                if st == "env_batch_build" or st.startswith("env_")
            )
            sync_summary = {
                "audited": True,
                "total_scalar_reads": sc_tot,
                "total_nonzero": nz_tot,
                "total_d2h_copies": d2h_tot,
                "total_host_device_syncs": sc_tot + nz_tot + d2h_tot,
                "rollout_update_scalar_reads": sc_tot - env_sc,
                "rollout_update_nonzero": nz_tot - env_nz,
                "cuda_scalar_reads": int(ctr.counts.get("cuda_scalar_read", 0)),
                "cuda_nonzero": int(ctr.counts.get("cuda_nonzero", 0)),
                "by_stage": by_stage_clean,
                "top_scalar_callsites": [
                    {"callsite": loc, "count": int(cnt)}
                    for loc, cnt in ctr.scalar_callsites.most_common(int(top_callsites))
                ],
                "top_rollout_scalar_callsites": [
                    {"callsite": loc, "count": int(cnt)}
                    for loc, cnt in ctr.rollout_scalar_callsites.most_common(int(top_callsites))
                ],
                "top_nonzero_callsites": [
                    {"callsite": loc, "count": int(cnt)}
                    for loc, cnt in ctr.nonzero_callsites.most_common(int(top_callsites))
                ],
                "top_d2h_callsites": [
                    {"callsite": loc, "count": int(cnt)}
                    for loc, cnt in ctr.d2h_callsites.most_common(int(top_callsites))
                ],
            }
            del tr2

    return {
        "scenario": str(scenario),
        "config": {
            "size": size,
            "device": str(dev),
            "teacher": teacher,
            "bf16": bool(bf16 and dev.type == "cuda"),
            "compile_model": bool(compile_model),
            "grad_ckpt": grad_ckpt,
            "compact_ms": bool(compact_ms),
            "episode_steps": int(episode_steps),
            "prehistory": int(prehistory),
            "batch_size_raw": int(batch_size),
            "updates_per_iter": int(updates_per_iter),
            "oracle_horizon": int(oracle_horizon),
        },
        "shape_info": shape_info,
        "peak_vram_gb": peak_vram_gb,
        "timing": timing_summary,
        "sync_audit": sync_summary,
    }


def format_breakdown_table(report: Mapping[str, Any]) -> str:
    """Format a crisp human-readable ms & sync summary table for terminal display."""
    lines: list[str] = []
    env = report.get("environment", {})
    lines.append(
        f"=== M.6.3 (s6209) Step Breakdown Profiler | device={env.get('device')} "
        f"torch={env.get('torch_version')} bf16={env.get('bf16')} compile={env.get('compile')} ==="
    )
    hdr = (
        f"{'Scenario':<17} {'Shape':<6} {'StepMs':>8} "
        f"{'(a)Env':>7} {'(b)Pre':>7} {'(c)Stu':>7} {'(d)Omni':>8} {'(e)Ora':>8} "
        f"{'(f)Sim':>7} {'(g)Obs':>8} {'(h)Upd':>8} {'(i)Roll':>7} {'Tot.it':>7} {'nz':>4}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for rec in report.get("scenarios", []):
        si = rec["shape_info"]
        hw = rec["timing"]["headline_wall_ms"]
        sa = rec["sync_audit"]
        sh = f"{si['C']}x{si['M']}"
        lines.append(
            f"{rec['scenario']:<17} {sh:<6} {hw['step_total_ms']:8.1f} "
            f"{hw['a_env_batch_build_ms']:7.1f} {hw['b_prehistory_replay_ms']:7.1f} "
            f"{hw['c_student_step_ms']:7.1f} {hw['d_omniplan_step_ms']:8.1f} "
            f"{hw['e_wcl_oracle_ms']:8.1f} {hw['f_hflash_step_ms']:7.1f} "
            f"{hw['g_obs_feature_pack_ms']:8.1f} {hw['h_phase1_update_ms']:8.1f} "
            f"{sa['rollout_update_scalar_reads']:7d} {sa['total_scalar_reads']:7d} {sa['total_nonzero']:4d}"
        )
    if "shape_cardinality" in report and report["shape_cardinality"] is not None:
        sc = report["shape_cardinality"]
        lines.append(
            f"\n[s6209 Shape Audit ({sc['steps']} steps, seed={sc['seed']})]: "
            f"cont_steps={sc['cont_steps']}, unique_cont_(C,M)={sc['unique_cont_cm_count']}, "
            f"total_unique_shapes={sc['unique_total_shape_count']}, "
            f"unique_(B,shape,pre)={sc['unique_b_shape_pre_count']}"
        )
    return "\n".join(lines)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Millisecond-level AIO M.6.3 (s6209) Best-of-3 rollout/update profiler & hidden-sync hunter."
    )
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--size", type=str, default="small", choices=tuple(M6_SIZES.keys()))
    ap.add_argument(
        "--scenarios",
        type=str,
        default="12x5,24x10,wired,cont_n37x30",
        help=f"Comma-separated scenarios from {SCENARIO_PRESETS}",
    )
    ap.add_argument("--episode-steps", type=int, default=32, help="Control rollout horizon t_ctrl (192 for full G4)")
    ap.add_argument("--prehistory", type=int, default=16, help="Causal prehistory length (0..96)")
    ap.add_argument("--batch-size", type=int, default=6, help="Pre-divide Phase 1 batch size (B_tri = batch_size // 3)")
    ap.add_argument("--updates-per-iter", type=int, default=2, help="MuonAdamW updates in phase1_update (6 for G4)")
    ap.add_argument("--oracle-horizon", type=int, default=40, help="WCL-Oracle DMC planning horizon (80 for G4)")
    ap.add_argument("--teacher", type=str, default="omniplan", choices=("omniplan", "oracle"))
    ap.add_argument("--teacher-ckpt", type=str, default=None, help="Optional real OmniPlan checkpoint path")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--compile", dest="compile_model", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--compact-ms", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--aux-coef", type=float, default=0.20)
    ap.add_argument("--sel-bce-coef", type=float, default=0.25)
    ap.add_argument("--gauge-aug", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--sync-audit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--trace-callsites", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--top-callsites", type=int, default=15)
    ap.add_argument("--shape-audit-steps", type=int, default=50, help="Steps to simulate for s6209 shape-cardinality audit (0=skip)")
    ap.add_argument("--seed", type=int, default=6209)
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("ERROR: --device cuda requested but CUDA is not available.")
    use_bf16 = (dev.type == "cuda") if args.bf16 is None else bool(args.bf16)
    scenarios = [s.strip() for s in str(args.scenarios).split(",") if s.strip()]
    for sc in scenarios:
        if sc not in SCENARIO_PRESETS:
            raise SystemExit(f"Unsupported scenario={sc!r}; expected subset of {SCENARIO_PRESETS}")

    recs: list[dict[str, Any]] = []
    for sc in scenarios:
        rec = profile_scenario(
            sc,
            size=str(args.size),
            device=str(dev),
            episode_steps=int(args.episode_steps),
            prehistory=int(args.prehistory),
            batch_size=int(args.batch_size),
            updates_per_iter=int(args.updates_per_iter),
            oracle_horizon=int(args.oracle_horizon),
            teacher=str(args.teacher),  # type: ignore[arg-type]
            teacher_ckpt=args.teacher_ckpt,
            bf16=use_bf16,
            compile_model=bool(args.compile_model),
            grad_ckpt=bool(args.grad_ckpt),
            compact_ms=bool(args.compact_ms),
            aux_coef=float(args.aux_coef),
            sel_bce_coef=float(args.sel_bce_coef),
            gauge_aug=bool(args.gauge_aug),
            trace_callsites=bool(args.trace_callsites),
            top_callsites=int(args.top_callsites),
            seed=int(args.seed),
            run_sync_audit=bool(args.sync_audit),
        )
        recs.append(rec)

    shape_audit = (
        audit_handover_shape_cardinality(steps=int(args.shape_audit_steps), seed=int(args.seed))
        if int(args.shape_audit_steps) > 0
        else None
    )

    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else None
    report: dict[str, Any] = {
        "schema": "aio.m63.step_breakdown_profile/v1",
        "environment": {
            "device": str(dev),
            "gpu_name": gpu_name,
            "bf16": use_bf16,
            "compile": bool(args.compile_model),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "scenarios": recs,
        "shape_cardinality": shape_audit,
    }
    print(format_breakdown_table(report), flush=True)
    if args.out:
        out_p = Path(args.out).expanduser()
        _write_json_atomic(out_p, report)
        print(f"[m63-profiler] wrote JSON report -> {out_p}", flush=True)
    return report


if __name__ == "__main__":
    main()
