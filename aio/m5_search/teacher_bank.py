"""Stage 1 & Stage 2 Causal Teacher Bank, Frozen OmniPlan Loader, and Compute Ledger (`aio/m5_search/`).

Constitutional & Art. 3 guarantees:
  1. `FrozenOmniPlanTeacher`:
       - Loads released `M3rcyzzz/AIO1 @ 4eee8807456bc75cdd08a19050b1fedbe7ca795e` (`model.safetensors`)
         strictly into repo `aio.m2_net.AIOM2Net(**policy_cfg, slew_coord_version=SLEW_COORD_CAPPED_V1)`
         (`strict=True`, `eval()`, `requires_grad_(False)`), or wraps an injected `AIOM2Net` for unit tests.
       - NEVER uses `AIOM2Controller` or `encode_public_obs_m2_dual`!
       - ALWAYS uses `encode_public_obs_m2(..., use_nominal_slew=False)` +
         `forward_step(..., dual_mv=None, known_no_dual=True)` (Stage 1a online rollout) and
         `warmup_prefix_state(..., dual_mv=None)` + one-shot parallel `forward_seq(..., dual_mv=None)`
         (Stage 1b student-rollout DAgger relabeling).
       - ALWAYS advances via real executed `prev_act = exec_act[t-1]` (zeros at `t=0`) and filters every
         output through `compute_public_write_auth_and_clip(obs, a_raw)`.
       - Masks public `pairing` / `gain_sign` / `pair_sign` strictly to the student's `prior` when
         `prior_mode != "full"`, guaranteeing zero prior leakage.
  2. `CausalTeacherBank`:
       - Strict a priori structural routing BEFORE running an episode (ZERO post-hoc winner picking!):
           * Blind (`prior_mode == "none"`): 100% Frozen `OmniPlan` (`0%` privileged teacher).
           * Wired (`use_work_order=True` with any `outer_pi_sp` / `unknown`, `period > 1`,
             `delay > 0`, or active `auth_schedule` / non-remote-auth): 100% Frozen `OmniPlan`.
           * Partial prior (`prior_mode in {"mixed", "primary_only"}`): 100% Frozen `OmniPlan` by
             default (`allow_partial_oracle=False`), or optional `allow_partial_oracle=True` masking
             `OracleM2` strictly to `mv_has_known`.
           * Fault-heavy (`family == "multi_fault_stress"`): 100% Frozen `OmniPlan` when wired, or
             deterministic 80% `OmniPlan` / 20% public `StaticMPC` (`PRIVILEGED=False`) when unwired.
           * Known-prior unwired / pure `direct_actuator` / pure `built_in_sp` (`period=1, delay=0`,
             no `auth_schedule`) across `linear (12/24/48)`, `long_delay_rhp`, `mech`, `comp`, `mother`:
             deterministic 50% Frozen `OmniPlan` / 50% `AdaptiveCausalOracleM2(replan_every=2)` via
             deterministic `splitmix64` episode hash.
       - Silent sensor fault observability mask (`compute_obs_clean_mask`): whenever `OracleM2` is
         queried, zeroes `obs_clean_mask` on units with active silent sensor freeze/drift/dropout
         (`FAULT_FREEZE` / `FAULT_DRIFT` / unflagged `FAULT_DROPOUT` with `cv_known == 1`) so the
         student NEVER imitates privileged `state.yt` invisible in public `obs`.
  3. `ComputeLedger`:
       - JSON- & checkpoint-serializable synchronized compute accounting tracking teacher, student,
         search, env-build, update, and eval wall times and ticks, with `gpu_hours_train` ALWAYS
         including teacher compute.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Literal, Mapping, Optional, Sequence, Union

from safetensors.torch import load_file as load_safetensors
import torch
from torch import nn

_LOG = logging.getLogger(__name__)

from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import (
    AIOM2Net,
    PolicyStateM2,
    SLEW_COORD_CAPPED_V1,
    encode_public_obs_m2,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from hflash.control.baselines import StaticMPC
from hflash.control.dmc import DMCSolver
from hflash.protocol.obs import permute_action
from hflash.core.types import (
    FAULT_DRIFT,
    FAULT_DROPOUT,
    FAULT_FREEZE,
    ProcessBatch,
    SimState,
)
from hflash.wiring import (
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_NAMES,
    ROLE_OUTER_PI_SP,
    ROLE_UNKNOWN,
)

OMNIPLAN_HF_REPO_ID: str = "M3rcyzzz/AIO1"
OMNIPLAN_HF_REVISION: str = "4eee8807456bc75cdd08a19050b1fedbe7ca795e"

TeacherKind = Literal["omniplan", "oracle_m2", "static_mpc"]

_VALID_LEDGER_TIMER_FIELDS: frozenset[str] = frozenset(
    (
        "t_env_build_s",
        "t_teacher_omniplan_s",
        "t_teacher_hflash_s",
        "t_student_rollout_s",
        "t_fork_search_s",
        "t_student_update_s",
        "t_eval_s",
    )
)


# ==============================================================================
# 1. Deterministic SplitMix64 Hashing (Zero RNG State Mutation)
# ==============================================================================
def splitmix64(x: int) -> int:
    """Stateless 64-bit SplitMix64 mixer returning an unsigned 64-bit integer."""
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def splitmix64_key(*parts: Any) -> int:
    """Combine arbitrary ints/strings deterministically via chained `splitmix64`."""
    h = 0x243F6A8885A308D3
    for part in parts:
        if isinstance(part, int):
            v = int(part) & 0xFFFFFFFFFFFFFFFF
        else:
            b = str(part).encode("utf-8")
            v = 0xCBF29CE484222325
            for byte in b:
                v = ((v ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        h = splitmix64(h ^ v)
    return h


def splitmix64_float(*parts: Any) -> float:
    """Deterministic uniform float in `[0.0, 1.0)` from `splitmix64_key(*parts)`."""
    h = splitmix64_key(*parts)
    # Use top 53 bits for exact IEEE-754 float64 mantissa uniformity.
    return float(h >> 11) / float(1 << 53)


# ==============================================================================
# 2. Synchronized Compute Ledger (JSON & Checkpoint Serializable)
# ==============================================================================
def _sync_device(device: Optional[Union[str, torch.device]]) -> None:
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def _cuda_triton_compile_available() -> tuple[bool, str]:
    """Check whether CUDA + Linux + Triton/Inductor compilation is available without raising."""
    if not sys.platform.startswith("linux"):
        return False, f"platform={sys.platform!r} (Inductor/Triton step compile requires Linux CUDA)"
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False"
    try:
        import triton  # noqa: F401
    except Exception as exc:
        return False, f"triton unavailable ({type(exc).__name__}: {exc})"
    return True, "ok"


class BatchedSectionTimer:
    """Zero-per-tick-sync section timer flushing elapsed seconds into `ComputeLedger` once on `flush()`.

    - On CUDA (`device.type == "cuda"` and `torch.cuda.is_available()`): records non-blocking
      `(start_event, end_event)` CUDA events per section alongside host `time.perf_counter()`,
      then issues ONE `torch.cuda.synchronize(device)` on `flush()` / `__exit__` and commits
      `max(gpu_elapsed_s, cpu_elapsed_s)` per section into `ComputeLedger` (and optional `step_accum`).
      This eliminates 500-1,100+ per-tick pipeline stalls per episode while accurately capturing both
      GPU-bound kernels and CPU-bound teacher solvers (e.g. `OracleM2` / `StaticMPC`).
    - On CPU (or non-CUDA devices): accumulates `time.perf_counter()` directly with zero CUDA calls.
    """

    def __init__(
        self,
        ledger: "ComputeLedger",
        *,
        device: Optional[Union[str, torch.device]] = None,
        step_accum: Optional[dict[str, float]] = None,
        sync_on_enter: bool = False,
    ) -> None:
        self.ledger: ComputeLedger = ledger
        self.device: Optional[torch.device] = torch.device(device) if device is not None else None
        self.step_accum: Optional[dict[str, float]] = step_accum
        self._sync_on_enter: bool = bool(sync_on_enter)
        self._use_cuda_events: bool = bool(
            self.device is not None and self.device.type == "cuda" and torch.cuda.is_available()
        )
        self._cuda_records: list[tuple[str, Any, Any, float]] = []
        self._cpu_accum: dict[str, float] = {}
        self._flushed_totals: dict[str, float] = {}

    def __enter__(self) -> "BatchedSectionTimer":
        if self._sync_on_enter and self._use_cuda_events:
            _sync_device(self.device)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.flush()

    @contextmanager
    def section(self, field_name: str) -> Iterator[None]:
        """Time one code section without synchronizing CUDA inside the tick loop."""
        if field_name not in _VALID_LEDGER_TIMER_FIELDS:
            raise ValueError(
                f"Unknown ComputeLedger timer field {field_name!r}; "
                f"expected one of {sorted(_VALID_LEDGER_TIMER_FIELDS)}"
            )
        if self._use_cuda_events:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            start_ev.record(stream)
            t0 = time.perf_counter()
            try:
                yield
            finally:
                dt_cpu = max(0.0, time.perf_counter() - t0)
                end_ev.record(stream)
                self._cuda_records.append((field_name, start_ev, end_ev, dt_cpu))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                dt = max(0.0, time.perf_counter() - t0)
                self._cpu_accum[field_name] = float(self._cpu_accum.get(field_name, 0.0)) + dt

    def flush(self, *, sync_if_empty: bool = False) -> dict[str, float]:
        """Synchronize CUDA ONCE (if any CUDA events are pending or `sync_if_empty=True`) and commit."""
        flushed: dict[str, float] = {}
        if self._cuda_records:
            _sync_device(self.device)
            for field_name, start_ev, end_ev, dt_cpu in self._cuda_records:
                dt_gpu = max(0.0, float(start_ev.elapsed_time(end_ev)) / 1000.0)
                dt = max(dt_gpu, dt_cpu)
                flushed[field_name] = float(flushed.get(field_name, 0.0)) + dt
            self._cuda_records.clear()
        elif sync_if_empty and self._use_cuda_events:
            _sync_device(self.device)

        if self._cpu_accum:
            for field_name, dt in self._cpu_accum.items():
                flushed[field_name] = float(flushed.get(field_name, 0.0)) + float(dt)
            self._cpu_accum.clear()

        for field_name, dt in flushed.items():
            self.ledger.add_time(field_name, dt)
            if self.step_accum is not None:
                self.step_accum[field_name] = float(self.step_accum.get(field_name, 0.0)) + dt
            self._flushed_totals[field_name] = float(self._flushed_totals.get(field_name, 0.0)) + dt
        return flushed

    @property
    def flushed_totals(self) -> dict[str, float]:
        return dict(self._flushed_totals)


@dataclass
class ComputeLedger:
    """Synchronized wall-clock and tick accounting for Stage 1 / Stage 2 M.5 training.

    Constitutional accounting rule: `gpu_hours_train` ALWAYS includes teacher compute
    (`t_teacher_omniplan_s + t_teacher_hflash_s`) alongside env build, student rollout,
    fork search, and student update times.
    """

    t_env_build_s: float = 0.0
    t_teacher_omniplan_s: float = 0.0
    t_teacher_hflash_s: float = 0.0
    t_student_rollout_s: float = 0.0
    t_fork_search_s: float = 0.0
    t_student_update_s: float = 0.0
    t_eval_s: float = 0.0

    cum_teacher_ticks_omniplan: int = 0
    cum_teacher_ticks_hflash: int = 0
    cum_student_env_ticks: int = 0

    @property
    def t_teacher_s(self) -> float:
        return float(self.t_teacher_omniplan_s + self.t_teacher_hflash_s)

    @property
    def t_student_s(self) -> float:
        return float(self.t_student_rollout_s + self.t_fork_search_s + self.t_student_update_s)

    @property
    def t_train_s(self) -> float:
        return float(
            self.t_env_build_s
            + self.t_teacher_omniplan_s
            + self.t_teacher_hflash_s
            + self.t_student_rollout_s
            + self.t_fork_search_s
            + self.t_student_update_s
        )

    @property
    def t_total_s(self) -> float:
        return float(self.t_train_s + self.t_eval_s)

    @property
    def gpu_hours_teacher(self) -> float:
        return self.t_teacher_s / 3600.0

    @property
    def gpu_hours_student(self) -> float:
        return self.t_student_s / 3600.0

    @property
    def gpu_hours_train(self) -> float:
        return self.t_train_s / 3600.0

    @property
    def gpu_hours_total(self) -> float:
        return self.t_total_s / 3600.0

    @property
    def teacher_compute_frac(self) -> float:
        denom = self.t_train_s
        if denom <= 1e-12:
            return 0.0
        return float(self.t_teacher_s / denom)

    def add_time(self, field_name: str, elapsed_s: float) -> None:
        if field_name not in _VALID_LEDGER_TIMER_FIELDS:
            raise ValueError(
                f"Unknown ComputeLedger timer field {field_name!r}; "
                f"expected one of {sorted(_VALID_LEDGER_TIMER_FIELDS)}"
            )
        val = max(0.0, float(elapsed_s))
        setattr(self, field_name, float(getattr(self, field_name)) + val)

    def add_teacher_ticks(self, kind: TeacherKind, ticks: int) -> None:
        n = max(0, int(ticks))
        if kind == "omniplan":
            self.cum_teacher_ticks_omniplan += n
        else:
            self.cum_teacher_ticks_hflash += n

    def add_student_env_ticks(self, ticks: int) -> None:
        self.cum_student_env_ticks += max(0, int(ticks))

    @contextmanager
    def time_section(
        self,
        field_name: str,
        *,
        device: Optional[Union[str, torch.device]] = None,
        step_accum: Optional[dict[str, float]] = None,
        sync: bool = True,
    ) -> Iterator[None]:
        """Synchronized wall-clock context manager accumulating into `self` and optional `step_accum`.

        Pass `sync=False` to skip device synchronization for host-only sections, or use
        `batched_timer(device=..., step_accum=...)` for zero-per-tick-sync GPU loops.
        """
        if field_name not in _VALID_LEDGER_TIMER_FIELDS:
            raise ValueError(
                f"Unknown ComputeLedger timer field {field_name!r}; "
                f"expected one of {sorted(_VALID_LEDGER_TIMER_FIELDS)}"
            )
        if sync:
            _sync_device(device)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if sync:
                _sync_device(device)
            dt = max(0.0, time.perf_counter() - t0)
            self.add_time(field_name, dt)
            if step_accum is not None:
                step_accum[field_name] = float(step_accum.get(field_name, 0.0)) + dt

    def batched_timer(
        self,
        *,
        device: Optional[Union[str, torch.device]] = None,
        step_accum: Optional[dict[str, float]] = None,
        sync_on_enter: bool = False,
    ) -> BatchedSectionTimer:
        """Create a `BatchedSectionTimer` recording CUDA events per tick with one flush sync."""
        return BatchedSectionTimer(
            self,
            device=device,
            step_accum=step_accum,
            sync_on_enter=sync_on_enter,
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw.update(
            {
                "gpu_hours_teacher": float(self.gpu_hours_teacher),
                "gpu_hours_student": float(self.gpu_hours_student),
                "gpu_hours_train": float(self.gpu_hours_train),
                "gpu_hours_total": float(self.gpu_hours_total),
                "teacher_compute_frac": float(self.teacher_compute_frac),
            }
        )
        return raw

    def state_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComputeLedger":
        return cls(
            t_env_build_s=float(data.get("t_env_build_s", 0.0)),
            t_teacher_omniplan_s=float(data.get("t_teacher_omniplan_s", 0.0)),
            t_teacher_hflash_s=float(data.get("t_teacher_hflash_s", 0.0)),
            t_student_rollout_s=float(data.get("t_student_rollout_s", 0.0)),
            t_fork_search_s=float(data.get("t_fork_search_s", 0.0)),
            t_student_update_s=float(data.get("t_student_update_s", 0.0)),
            t_eval_s=float(data.get("t_eval_s", 0.0)),
            cum_teacher_ticks_omniplan=int(data.get("cum_teacher_ticks_omniplan", 0)),
            cum_teacher_ticks_hflash=int(data.get("cum_teacher_ticks_hflash", 0)),
            cum_student_env_ticks=int(data.get("cum_student_env_ticks", 0)),
        )

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        loaded = self.from_dict(data)
        self.t_env_build_s = loaded.t_env_build_s
        self.t_teacher_omniplan_s = loaded.t_teacher_omniplan_s
        self.t_teacher_hflash_s = loaded.t_teacher_hflash_s
        self.t_student_rollout_s = loaded.t_student_rollout_s
        self.t_fork_search_s = loaded.t_fork_search_s
        self.t_student_update_s = loaded.t_student_update_s
        self.t_eval_s = loaded.t_eval_s
        self.cum_teacher_ticks_omniplan = loaded.cum_teacher_ticks_omniplan
        self.cum_teacher_ticks_hflash = loaded.cum_teacher_ticks_hflash
        self.cum_student_env_ticks = loaded.cum_student_env_ticks


# ==============================================================================
# 3. Frozen OmniPlan Teacher (`M3rcyzzz/AIO1 @ 4eee8807...`, strict nodual)
# ==============================================================================
def _hf_cache_snapshot_candidates(
    repo_id: str = OMNIPLAN_HF_REPO_ID,
    revision: str = OMNIPLAN_HF_REVISION,
) -> list[Path]:
    slug = f"models--{repo_id.replace('/', '--')}"
    roots: list[Path] = []
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        roots.append(Path(env_hub).expanduser())
    env_home = os.environ.get("HF_HOME")
    if env_home:
        roots.append(Path(env_home).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    out: list[Path] = []
    seen: set[Path] = set()
    for r in roots:
        cand = r / slug / "snapshots" / revision
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def _is_valid_omniplan_dir(path: Path) -> bool:
    return path.is_dir() and (path / "model.safetensors").is_file() and (path / "config.json").is_file()


def resolve_omniplan_snapshot_dir(
    omniplan_dir: Optional[Union[str, Path]] = None,
    *,
    repo_id: str = OMNIPLAN_HF_REPO_ID,
    revision: str = OMNIPLAN_HF_REVISION,
    allow_download: bool = True,
) -> Path:
    """Resolve `M3rcyzzz/AIO1 @ 4eee8807...` directory from explicit path, local HF cache, or Hub."""
    if omniplan_dir is not None and str(omniplan_dir).strip() != "":
        explicit = Path(omniplan_dir).expanduser()
        if not _is_valid_omniplan_dir(explicit):
            raise FileNotFoundError(
                f"--omniplan-dir {explicit} does not contain both 'config.json' and 'model.safetensors'"
            )
        return explicit

    for cand in _hf_cache_snapshot_candidates(repo_id=repo_id, revision=revision):
        if _is_valid_omniplan_dir(cand):
            return cand

    if not allow_download:
        raise FileNotFoundError(
            f"Local OmniPlan snapshot {repo_id}@{revision} not found in HF cache and allow_download=False"
        )

    from huggingface_hub import snapshot_download

    dl_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=["config.json", "model.safetensors"],
    )
    resolved = Path(dl_dir)
    if not _is_valid_omniplan_dir(resolved):
        raise FileNotFoundError(
            f"Downloaded snapshot {resolved} missing 'config.json' or 'model.safetensors'"
        )
    return resolved


@dataclass
class _PrecomputedOmniPlanPriorMask:
    """Cached per-episode static prior mask avoiding redundant per-tick boolean reductions."""

    prior_ref: torch.Tensor
    prior_version: int
    prior_mode: str
    device: torch.device
    dtype: torch.dtype
    known_edge: Optional[torch.Tensor] = None
    mv_has_known: Optional[torch.Tensor] = None
    zero_pairing: Optional[torch.Tensor] = None
    zero_gain_sign: Optional[torch.Tensor] = None


def _mask_obs_for_omniplan_prior(
    obs: Mapping[str, Any],
    prior: Optional[torch.Tensor],
    prior_mode: str = "full",
    *,
    precomputed: Optional[_PrecomputedOmniPlanPriorMask] = None,
) -> Mapping[str, Any]:
    """Ensure FrozenOmniPlan NEVER observes any prior edge masked out of student's `prior`.

    - `prior is None` or `prior_mode == "full"`: returns `obs` directly (exact 0.00e+00 parity!).
    - `prior_mode == "none"`: zeroes `pairing` & `gain_sign` and drops `pair_sign`.
    - `prior_mode == "primary_only"`: drops `pair_sign` (matching `_build_training_prior`), masks
      `pairing` & `gain_sign` to edges known in `prior`.
    - `prior_mode == "mixed"`: masks `pairing` (and `pair_sign` if present) strictly to edges known
      in `prior`, and zeroes `gain_sign` on MVs with no remaining known edge.
    """
    if prior is None or prior_mode == "full":
        return obs

    out = dict(obs)
    ref_p = obs["pairing"]
    is_t = isinstance(ref_p, torch.Tensor)
    dev_p = ref_p.device if is_t else torch.device("cpu")
    dt_p = ref_p.dtype if is_t else torch.float32

    if prior_mode == "none":
        if (
            precomputed is not None
            and precomputed.zero_pairing is not None
            and precomputed.zero_gain_sign is not None
            and is_t
            and precomputed.zero_pairing.shape == ref_p.shape
            and precomputed.zero_pairing.device == dev_p
            and precomputed.zero_pairing.dtype == dt_p
            and isinstance(obs["gain_sign"], torch.Tensor)
            and precomputed.zero_gain_sign.shape == obs["gain_sign"].shape
            and precomputed.zero_gain_sign.device == obs["gain_sign"].device
            and precomputed.zero_gain_sign.dtype == obs["gain_sign"].dtype
        ):
            out["pairing"] = precomputed.zero_pairing
            out["gain_sign"] = precomputed.zero_gain_sign
        else:
            out["pairing"] = (
                torch.zeros_like(ref_p) if is_t else torch.zeros_like(torch.as_tensor(ref_p, dtype=dt_p))
            )
            gs = obs["gain_sign"]
            out["gain_sign"] = (
                torch.zeros_like(gs)
                if isinstance(gs, torch.Tensor)
                else torch.zeros_like(torch.as_tensor(gs, dtype=dt_p))
            )
        out.pop("pair_sign", None)
        return out

    if (
        precomputed is not None
        and precomputed.known_edge is not None
        and precomputed.mv_has_known is not None
        and precomputed.device == dev_p
    ):
        known_edge = precomputed.known_edge
        mv_has_known = precomputed.mv_has_known
    else:
        pr_t = prior.detach().to(device=dev_p, dtype=torch.float32)
        known_edge = (pr_t[..., 0] > 0.5) & (pr_t[..., 2] > 0.5) & (pr_t[..., 1].abs() > 0.5)
        mv_has_known = known_edge.any(dim=-2)

    p_cur = ref_p if is_t else torch.as_tensor(ref_p, device=dev_p, dtype=dt_p)
    if p_cur.ndim == 2 and known_edge.ndim == 3:
        ke_use = known_edge[0]
        mv_use = mv_has_known[0]
    else:
        ke_use = known_edge
        mv_use = mv_has_known

    out["pairing"] = p_cur * ke_use.to(dtype=p_cur.dtype)
    gs_cur = obs["gain_sign"]
    gs_t = gs_cur if isinstance(gs_cur, torch.Tensor) else torch.as_tensor(gs_cur, device=dev_p, dtype=dt_p)
    out["gain_sign"] = gs_t * mv_use.to(device=gs_t.device, dtype=gs_t.dtype)

    if prior_mode == "primary_only":
        out.pop("pair_sign", None)
    elif "pair_sign" in out and out["pair_sign"] is not None:
        ps_cur = out["pair_sign"]
        ps_t = ps_cur if isinstance(ps_cur, torch.Tensor) else torch.as_tensor(ps_cur, device=dev_p, dtype=dt_p)
        out["pair_sign"] = ps_t * ke_use.to(device=ps_t.device, dtype=ps_t.dtype)
    return out


class FrozenOmniPlanTeacher:
    """Strictly public (`PRIVILEGED = False`), frozen `AIO M.2 OmniPlan` teacher (strict nodual path).

    NEVER instantiates `AIOM2Controller` and NEVER calls `encode_public_obs_m2_dual`.
    Uses:
      - `encode_public_obs_m2(..., use_nominal_slew=False)`
      - `net.forward_step(..., dual_mv=None, known_no_dual=True)` for online Stage 1a rollouts
      - `net.warmup_prefix_state(..., dual_mv=None)` + `net.forward_seq(..., dual_mv=None)` for
        one-shot parallel Stage 1b student-rollout DAgger relabeling
      - `compute_public_write_auth_and_clip(obs, a_raw)` on every output, always advancing with
        real executed `prev_act = exec_act[t - 1]` (zeros at `t = 0`).
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        net: AIOM2Net,
        *,
        device: Optional[Union[str, torch.device]] = None,
        use_bf16: bool = False,
        compile_step: bool = False,
        use_fp64_clip: bool = True,
        snapshot_dir: Optional[Path] = None,
        config_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(net, AIOM2Net):
            raise TypeError(f"FrozenOmniPlanTeacher expects repo aio.m2_net.AIOM2Net, got {type(net).__name__}")
        dev = torch.device(device) if device is not None else next(net.parameters()).device
        self.device: torch.device = dev
        self.net: AIOM2Net = net.to(dev)
        self.net.slew_coord_version = SLEW_COORD_CAPPED_V1
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.use_bf16: bool = bool(use_bf16 and dev.type == "cuda")
        self.use_fp64_clip: bool = bool(use_fp64_clip)
        self.compile_step_requested: bool = bool(compile_step)
        self.compile_step_active: bool = False
        self.compile_step_fallback_reason: Optional[str] = None
        self._compile_fallback_logged: bool = False
        self.snapshot_dir: Optional[Path] = snapshot_dir
        self.config_meta: dict[str, Any] = dict(config_meta) if config_meta is not None else {}
        self._state: Optional[PolicyStateM2] = None
        self._prior_mask_cache: Optional[_PrecomputedOmniPlanPriorMask] = None
        if self.compile_step_requested:
            self.enable_compile_step()

    def _log_compile_fallback_once(self, reason: str) -> None:
        self.compile_step_fallback_reason = str(reason)
        if not self._compile_fallback_logged:
            self._compile_fallback_logged = True
            _LOG.warning(
                "FrozenOmniPlanTeacher(compile_step=True): falling back to eager forward_step (%s)",
                reason,
            )

    def enable_compile_step(self) -> bool:
        """Attempt `AIOM2Net.compile_modules(seq=False, step=True, step_mode='default')` on Linux CUDA.

        Gracefully logs once and falls back to eager mode with zero crash whenever CUDA/Linux/Triton
        or Inductor compilation is unavailable.
        """
        self.compile_step_requested = True
        if self.device.type != "cuda":
            self.compile_step_active = False
            self._log_compile_fallback_once(f"device={self.device} is not CUDA")
            return False
        ok, reason = _cuda_triton_compile_available()
        if not ok:
            self.compile_step_active = False
            self._log_compile_fallback_once(reason)
            return False
        try:
            self.net.compile_modules(seq=False, step=True, step_mode="default")
            self.compile_step_active = True
            self.compile_step_fallback_reason = None
            return True
        except Exception as exc:
            try:
                self.net.clear_compiled_modules()
            except Exception:
                pass
            self.compile_step_active = False
            self._log_compile_fallback_once(f"compile_modules failed: {type(exc).__name__}: {exc}")
            return False

    def disable_compile_step(self) -> None:
        if self.compile_step_active:
            try:
                self.net.clear_compiled_modules()
            except Exception:
                pass
        self.compile_step_active = False

    def _get_prior_mask_cache(
        self,
        obs: Mapping[str, Any],
        prior: Optional[torch.Tensor],
        prior_mode: str,
    ) -> Optional[_PrecomputedOmniPlanPriorMask]:
        if prior is None or prior_mode == "full":
            return None
        ref_p = obs["pairing"]
        is_t = isinstance(ref_p, torch.Tensor)
        dev_p = ref_p.device if is_t else torch.device("cpu")
        dt_p = ref_p.dtype if is_t else torch.float32
        ver = int(getattr(prior, "_version", -1))
        c = self._prior_mask_cache
        if (
            c is not None
            and c.prior_ref is prior
            and c.prior_version == ver
            and c.prior_mode == prior_mode
            and c.device == dev_p
            and c.dtype == dt_p
        ):
            if prior_mode != "none":
                return c
            if (
                is_t
                and c.zero_pairing is not None
                and c.zero_pairing.shape == ref_p.shape
                and isinstance(obs["gain_sign"], torch.Tensor)
                and c.zero_gain_sign is not None
                and c.zero_gain_sign.shape == obs["gain_sign"].shape
            ):
                return c

        if prior_mode == "none":
            zp = torch.zeros_like(ref_p) if is_t else torch.zeros_like(torch.as_tensor(ref_p, dtype=dt_p))
            gs = obs["gain_sign"]
            zg = (
                torch.zeros_like(gs)
                if isinstance(gs, torch.Tensor)
                else torch.zeros_like(torch.as_tensor(gs, dtype=dt_p))
            )
            c = _PrecomputedOmniPlanPriorMask(
                prior_ref=prior,
                prior_version=ver,
                prior_mode=prior_mode,
                device=dev_p,
                dtype=dt_p,
                zero_pairing=zp,
                zero_gain_sign=zg,
            )
        else:
            pr_t = prior.detach().to(device=dev_p, dtype=torch.float32)
            known_edge = (pr_t[..., 0] > 0.5) & (pr_t[..., 2] > 0.5) & (pr_t[..., 1].abs() > 0.5)
            mv_has_known = known_edge.any(dim=-2)
            c = _PrecomputedOmniPlanPriorMask(
                prior_ref=prior,
                prior_version=ver,
                prior_mode=prior_mode,
                device=dev_p,
                dtype=dt_p,
                known_edge=known_edge,
                mv_has_known=mv_has_known,
            )
        self._prior_mask_cache = c
        return c

    @classmethod
    def from_net(
        cls,
        net: AIOM2Net,
        *,
        device: Optional[Union[str, torch.device]] = None,
        use_bf16: bool = False,
        compile_step: bool = False,
        use_fp64_clip: bool = True,
    ) -> "FrozenOmniPlanTeacher":
        """Wrap an injected `AIOM2Net` (e.g. tiny mock net for fast CPU unit tests)."""
        return cls(
            net,
            device=device,
            use_bf16=use_bf16,
            compile_step=compile_step,
            use_fp64_clip=use_fp64_clip,
        )

    @classmethod
    def from_pretrained(
        cls,
        omniplan_dir: Optional[Union[str, Path]] = None,
        *,
        device: Union[str, torch.device] = "cpu",
        use_bf16: bool = False,
        compile_step: bool = False,
        use_fp64_clip: bool = True,
        repo_id: str = OMNIPLAN_HF_REPO_ID,
        revision: str = OMNIPLAN_HF_REVISION,
        allow_download: bool = True,
    ) -> "FrozenOmniPlanTeacher":
        """Load `model.safetensors` strictly into repo `AIOM2Net(..., slew_coord_version=SLEW_COORD_CAPPED_V1)`."""
        snap_dir = resolve_omniplan_snapshot_dir(
            omniplan_dir,
            repo_id=repo_id,
            revision=revision,
            allow_download=allow_download,
        )
        cfg_file = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
        pcfg = dict(cfg_file["policy_cfg"])
        if pcfg.get("lag_bins") is not None:
            pcfg["lag_bins"] = tuple((int(a), int(b)) for a, b in pcfg["lag_bins"])
        if pcfg.get("lags") is not None:
            pcfg["lags"] = tuple(int(x) for x in pcfg["lags"])
        pcfg["slew_coord_version"] = SLEW_COORD_CAPPED_V1

        dev = torch.device(device)
        net = AIOM2Net(**pcfg)
        sd = load_safetensors(str(snap_dir / "model.safetensors"), device="cpu")
        net.load_state_dict(sd, strict=True)
        return cls(
            net,
            device=dev,
            use_bf16=use_bf16,
            compile_step=compile_step,
            use_fp64_clip=use_fp64_clip,
            snapshot_dir=snap_dir,
            config_meta=cfg_file,
        )

    def reset(self) -> None:
        """Reset stateful single-step cache for a fresh episode."""
        self._state = None
        self._prior_mask_cache = None

    @torch.no_grad()
    def step(
        self,
        obs: Mapping[str, Any],
        *,
        prev_act: Optional[torch.Tensor] = None,
        state: Optional[PolicyStateM2] = None,
        prior: Optional[torch.Tensor] = None,
        prior_mode: str = "full",
        units: str = "normalized",
        use_fp64_clip: Optional[bool] = None,
        return_raw: bool = False,
    ) -> Any:
        """Exact single-step nodual forward advancing strictly via real executed `prev_act`.

        Returns `(a_exec, auth_mask, next_state)` (or `(a_exec, auth_mask, next_state, a_raw)`
        when `return_raw=True`).
        """
        eff_fp64 = self.use_fp64_clip if use_fp64_clip is None else bool(use_fp64_clip)
        if prior is None or prior_mode == "full":
            obs_eff = obs
        else:
            p_cache = self._get_prior_mask_cache(obs, prior, prior_mode)
            obs_eff = _mask_obs_for_omniplan_prior(obs, prior, prior_mode=prior_mode, precomputed=p_cache)
        ref_u = obs["mv_pos"]
        unbatched = (isinstance(ref_u, torch.Tensor) and ref_u.ndim == 1) or (
            not isinstance(ref_u, torch.Tensor) and torch.as_tensor(ref_u).ndim == 1
        )
        if prev_act is None:
            if unbatched:
                nmv = int(ref_u.shape[0]) if isinstance(ref_u, torch.Tensor) else int(torch.as_tensor(ref_u).shape[0])
                pa = torch.zeros((nmv,), device=self.device, dtype=torch.float32)
            else:
                sh = ref_u.shape if isinstance(ref_u, torch.Tensor) else torch.as_tensor(ref_u).shape
                pa = torch.zeros((int(sh[0]), int(sh[1])), device=self.device, dtype=torch.float32)
        else:
            pa = prev_act.detach()
            if pa.device != self.device or pa.dtype != torch.float32:
                pa = pa.to(device=self.device, dtype=torch.float32)

        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs_m2(
            obs_eff,
            pa,
            device=self.device,
            dtype=torch.float32,
            units=units,
            use_nominal_slew=False,
        )
        if unbatched:
            cv_f, mv_f, pair, cm, mm, s_sign = (
                cv_f[None],
                mv_f[None],
                pair[None],
                cm[None],
                mm[None],
                s_sign[None],
            )

        ac_type = self.device.type if self.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
            if self.compile_step_active:
                try:
                    mu, _ls, _hcv, _hmv, _zp, next_state = self.net.forward_step(
                        cv_f,
                        mv_f,
                        pair,
                        cm,
                        mm,
                        state,
                        dual_mv=None,
                        known_no_dual=True,
                    )
                except Exception as exc:
                    self.disable_compile_step()
                    self._log_compile_fallback_once(
                        f"runtime compiled forward_step failed: {type(exc).__name__}: {exc}"
                    )
                    mu, _ls, _hcv, _hmv, _zp, next_state = self.net.forward_step(
                        cv_f,
                        mv_f,
                        pair,
                        cm,
                        mm,
                        state,
                        dual_mv=None,
                        known_no_dual=True,
                    )
            else:
                mu, _ls, _hcv, _hmv, _zp, next_state = self.net.forward_step(
                    cv_f,
                    mv_f,
                    pair,
                    cm,
                    mm,
                    state,
                    dual_mv=None,
                    known_no_dual=True,
                )

        a_can = torch.tanh(mu.float()) * mm
        a_raw_b = (a_can * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        a_raw = a_raw_b[0] if unbatched else a_raw_b
        auth_mask, a_exec = compute_public_write_auth_and_clip(
            obs,
            a_raw,
            device=self.device,
            unbatched=unbatched,
            use_fp64=eff_fp64,
        )
        if return_raw:
            return a_exec, auth_mask, next_state, a_raw
        return a_exec, auth_mask, next_state

    @torch.no_grad()
    def act_step(
        self,
        obs: Mapping[str, Any],
        *,
        prev_exec_act: Optional[torch.Tensor] = None,
        prior: Optional[torch.Tensor] = None,
        prior_mode: str = "full",
        units: str = "normalized",
        use_fp64_clip: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateful convenience wrapper around `step()` advancing internal `PolicyStateM2`."""
        a_exec, auth_mask, next_state = self.step(
            obs,
            prev_act=prev_exec_act,
            state=self._state,
            prior=prior,
            prior_mode=prior_mode,
            units=units,
            use_fp64_clip=use_fp64_clip,
        )
        self._state = next_state
        return a_exec, auth_mask

    @torch.no_grad()
    def relabel_sequence(
        self,
        obs_list: Sequence[Mapping[str, Any]],
        prev_exec_acts: Sequence[Optional[torch.Tensor]],
        *,
        prior: Optional[torch.Tensor] = None,
        prior_mode: str = "full",
        units: str = "normalized",
        warmup_len: int = 0,
        warmup_chunk_len: int = 128,
        use_fp64_clip: Optional[bool] = None,
        return_raw: bool = False,
    ) -> Any:
        """One-shot parallel nodual sequence relabeling via `warmup_prefix_state` + `forward_seq`.

        Args:
            obs_list: Length `T_total` sequence of public `Obs` dicts (batched `(B, ...)`).
            prev_exec_acts: Length `T_total` sequence of real executed `prev_act = exec_act[t - 1]`
                (zeros / `None` at `t = 0`).
            warmup_len: Number of leading ticks `[0, warmup_len)` warmed up through Layer-0
                `warmup_prefix_state(..., dual_mv=None)` before running parallel
                `forward_seq(..., dual_mv=None)` over `[warmup_len, T_total)`.
                Pass `0` for exact `< 1e-6` FP32 parity against `forward_step` across all ticks.

        Returns:
            `(a_exec_seq, auth_mask_seq)` of shape `(B, T_out, M)` (or 3-tuple adding `a_raw_seq`
            when `return_raw=True`), where `T_out = T_total - warmup_len`.
        """
        t_tot = len(obs_list)
        if t_tot <= 0:
            raise ValueError("obs_list must be non-empty")
        if len(prev_exec_acts) != t_tot:
            raise ValueError(
                f"prev_exec_acts length ({len(prev_exec_acts)}) != obs_list length ({t_tot})"
            )
        eff_fp64 = self.use_fp64_clip if use_fp64_clip is None else bool(use_fp64_clip)
        s_warm = max(0, min(int(warmup_len), t_tot - 1))

        cv_l: list[torch.Tensor] = []
        mv_l: list[torch.Tensor] = []
        pr_l: list[torch.Tensor] = []
        cm_l: list[torch.Tensor] = []
        mm_l: list[torch.Tensor] = []
        ss_l: list[torch.Tensor] = []

        p_cache = (
            self._get_prior_mask_cache(obs_list[0], prior, prior_mode)
            if (prior is not None and prior_mode != "full")
            else None
        )
        for t_i in range(t_tot):
            obs_t = obs_list[t_i]
            obs_eff = (
                obs_t
                if (prior is None or prior_mode == "full")
                else _mask_obs_for_omniplan_prior(obs_t, prior, prior_mode=prior_mode, precomputed=p_cache)
            )
            pa_raw = prev_exec_acts[t_i]
            if pa_raw is None:
                ref_u = obs_t["mv_pos"]
                sh = ref_u.shape if isinstance(ref_u, torch.Tensor) else torch.as_tensor(ref_u).shape
                pa_t = torch.zeros(tuple(int(x) for x in sh), device=self.device, dtype=torch.float32)
            else:
                pa_t = pa_raw.detach()
                if pa_t.device != self.device or pa_t.dtype != torch.float32:
                    pa_t = pa_t.to(device=self.device, dtype=torch.float32)
            cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs_m2(
                obs_eff,
                pa_t,
                device=self.device,
                dtype=torch.float32,
                units=units,
                use_nominal_slew=False,
            )
            if cv_f.ndim == 2:
                cv_f, mv_f, pair, cm, mm, s_sign = (
                    cv_f[None],
                    mv_f[None],
                    pair[None],
                    cm[None],
                    mm[None],
                    s_sign[None],
                )
            cv_l.append(cv_f)
            mv_l.append(mv_f)
            pr_l.append(pair)
            cm_l.append(cm)
            mm_l.append(mm)
            ss_l.append(s_sign)

        cv_seq = torch.stack(cv_l, dim=1)   # (B, T_tot, C, 24)
        mv_seq = torch.stack(mv_l, dim=1)   # (B, T_tot, M, 12)
        pr_seq = torch.stack(pr_l, dim=1)   # (B, T_tot, C, M)
        cm_seq = torch.stack(cm_l, dim=1)   # (B, T_tot, C)
        mm_seq = torch.stack(mm_l, dim=1)   # (B, T_tot, M)
        ss_seq = torch.stack(ss_l, dim=1)   # (B, T_tot, M)

        ac_type = self.device.type if self.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
            if s_warm > 0:
                gh0, ms0, p0, pp0, gr0 = self.net.warmup_prefix_state(
                    cv_seq[:, :s_warm],
                    mv_seq[:, :s_warm],
                    pr_seq[:, :s_warm],
                    cm_seq[:, :s_warm],
                    mm_seq[:, :s_warm],
                    chunk_len=max(1, int(warmup_chunk_len)),
                    dual_mv=None,
                )
            else:
                gh0 = ms0 = p0 = pp0 = gr0 = None

            mu_seq, _ls_seq, _hcv, _hmv, _zp, _mus = self.net.forward_seq(
                cv_seq[:, s_warm:],
                mv_seq[:, s_warm:],
                pr_seq[:, s_warm:],
                cm_seq[:, s_warm:],
                mm_seq[:, s_warm:],
                gru_h0=gh0,
                ms_ema0=ms0,
                pair0_state0=p0,
                pipe_state0=pp0,
                gram_ema0=gr0,
                t_offset=s_warm,
                dual_mv=None,
            )

        a_can_seq = torch.tanh(mu_seq.float()) * mm_seq[:, s_warm:]
        a_raw_seq = (a_can_seq * ss_seq[:, s_warm:]).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)

        t_out = t_tot - s_warm
        exec_l: list[torch.Tensor] = []
        auth_l: list[torch.Tensor] = []
        for idx_o in range(t_out):
            obs_o = obs_list[s_warm + idx_o]
            auth_o, exec_o = compute_public_write_auth_and_clip(
                obs_o,
                a_raw_seq[:, idx_o],
                device=self.device,
                unbatched=False,
                use_fp64=eff_fp64,
            )
            exec_l.append(exec_o)
            auth_l.append(auth_o)

        a_exec_seq = torch.stack(exec_l, dim=1)
        auth_seq = torch.stack(auth_l, dim=1)
        if return_raw:
            return a_exec_seq, auth_seq, a_raw_seq
        return a_exec_seq, auth_seq


# ==============================================================================
# 4. Silent Sensor Fault Observability Mask & Art. 3 Identifiability Mask
# ==============================================================================
def _apply_row_perm_local(x: torch.Tensor, row_perm: Optional[torch.Tensor]) -> torch.Tensor:
    if row_perm is None:
        return x
    rp = row_perm.to(device=x.device, dtype=torch.long)
    if rp.ndim == 1:
        return x.index_select(1, rp)
    return torch.gather(x, 1, rp)


@torch.no_grad()
def compute_obs_clean_mask(
    batch: ProcessBatch,
    state: SimState,
    obs: Optional[Mapping[str, Any]],
    k: int,
    *,
    teacher_kind: TeacherKind,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Return `(B,)` bool observability mask blocking silent sensor faults for privileged `OracleM2`.

    - Public teachers (`omniplan`, `static_mpc`, `PRIVILEGED=False`): ALWAYS all `True` (they never
      read privileged `state.yt`).
    - `oracle_m2`: detects active silent sensor freeze/drift/unflagged-dropout (`FAULT_FREEZE`,
      `FAULT_DRIFT`, or `FAULT_DROPOUT & ~flagged`) on rows where public `cv_known == 1` (so the
      corrupted sensor is NOT flagged bad in `obs`, meaning `OracleM2`'s use of `state.yt` would
      leak unobservable truth). Zeroes `obs_clean_mask` (`False`) on all affected units!
    """
    dev = torch.device(device) if device is not None else batch.device
    b = int(batch.n)
    if teacher_kind != "oracle_m2":
        return torch.ones((b,), device=dev, dtype=torch.bool)

    fspec = batch.faults
    if fspec is None or fspec.n_slots <= 0:
        return torch.ones((b,), device=dev, dtype=torch.bool)

    sim_dev = batch.device
    k_i = int(k)
    on_k = fspec.active & (k_i >= fspec.k0) & (k_i < fspec.k0 + fspec.dur)
    if k_i > 0:
        on_prev = fspec.active & ((k_i - 1) >= fspec.k0) & ((k_i - 1) < fspec.k0 + fspec.dur)
        on = on_k | on_prev
    else:
        on = on_k

    is_silent_kind = (
        (fspec.kind == FAULT_FREEZE)
        | (fspec.kind == FAULT_DRIFT)
        | ((fspec.kind == FAULT_DROPOUT) & (~fspec.flagged))
    )
    silent_slot = on & is_silent_kind  # (B, F)
    # Zero `.item()` syncs on CUDA: pure tensor boolean ops preserve exact bit-identical mask.
    silent_row_c = (silent_slot[:, :, None] & fspec.row_mask).any(dim=1)  # (B, ncv) canonical order
    silent_row_pub = _apply_row_perm_local(silent_row_c.to(dtype=torch.float32), batch.row_perm) > 0.5

    if obs is not None and "cv_known" in obs:
        cv_kn = torch.as_tensor(obs["cv_known"], device=sim_dev, dtype=torch.float32) > 0.5
        cv_m = (
            (torch.as_tensor(obs["cv_mask"], device=sim_dev, dtype=torch.float32) > 0.5)
            if "cv_mask" in obs
            else torch.ones_like(cv_kn)
        )
        if cv_kn.ndim == 1:
            cv_kn = cv_kn[None]
            cv_m = cv_m[None]
        silent_unflagged_row = silent_row_pub & cv_kn & cv_m
    else:
        rowm = batch.c["rowm"].to(device=sim_dev) > 0.5
        known_c = rowm & (~state.bad.to(device=sim_dev)) & (~state.dropped.to(device=sim_dev))
        silent_unflagged_row = silent_row_c & known_c

    affected_u = silent_unflagged_row.any(dim=-1)  # (B,) bool
    return (~affected_u).to(device=dev, dtype=torch.bool)


@torch.no_grad()
def compute_outer_pi_sp_mask(
    batch: ProcessBatch,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Return `(B, M)` bool mask in public MV slot order marking untrusted `ROLE_OUTER_PI_SP` ports.

    Returns all `False` when `batch.wiring_spec is None`. Strictly marks ONLY `ROLE_OUTER_PI_SP`
    (NEVER `ROLE_BUILT_IN_SP` or `ROLE_DIRECT_ACTUATOR`).
    """
    dev = torch.device(device) if device is not None else batch.device
    b, m = int(batch.n), int(batch.nmv)
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is None:
        return torch.zeros((b, m), device=dev, dtype=torch.bool)
    mask_c = (wspec.role_id.to(device=dev) == ROLE_OUTER_PI_SP)  # (B, M) canonical order
    if batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=dev, dtype=torch.long)
        if mp.ndim == 1:
            mask_pub = mask_c.index_select(1, mp)
        else:
            mask_pub = torch.gather(mask_c, 1, mp)
    else:
        mask_pub = mask_c
    return mask_pub.to(device=dev, dtype=torch.bool)


@torch.no_grad()
def compute_art3_identifiable_mask(
    prior: torch.Tensor,
    *,
    teacher_kind: TeacherKind,
    prior_mode: str,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Return `(B, M)` bool Art. 3 identifiability mask for teacher imitation loss.

    - Public teachers (`omniplan`, `static_mpc`, `PRIVILEGED=False`): all `True` (strictly public
      inputs identical to the student).
    - `oracle_m2` (`PRIVILEGED=True`): strictly masked to `mv_has_known` where at least one active
      edge has a publicly known signed prior (`prior[..., 0] > 0.5 & prior[..., 2] > 0.5 & |prior[..., 1]| > 0.5`),
      and ALWAYS all `False` on `prior_mode == "none"`.
    """
    dev = torch.device(device) if device is not None else prior.device
    b, _c, m, _ = prior.shape
    if teacher_kind != "oracle_m2":
        return torch.ones((b, m), device=dev, dtype=torch.bool)
    if prior_mode == "none":
        return torch.zeros((b, m), device=dev, dtype=torch.bool)
    pr = prior.detach().to(device=dev, dtype=torch.float32)
    known_edge = (pr[..., 0] > 0.5) & (pr[..., 2] > 0.5) & (pr[..., 1].abs() > 0.5)
    return known_edge.any(dim=-2)  # (B, M) bool


# ==============================================================================
# 5. Teacher Adapters for `AdaptiveCausalOracleM2` and public `StaticMPC`
# ==============================================================================
class OracleM2TeacherAdapter:
    """Wrapper around `AdaptiveCausalOracleM2(replan_every=2)` outputting public clipped actions + plans."""

    PRIVILEGED: bool = True

    def __init__(
        self,
        *,
        replan_every: int = 2,
        horizon: int = 80,
        fast_linear_kernels: bool = True,
        use_fp64_clip: bool = True,
    ) -> None:
        self._oracle = AdaptiveCausalOracleM2(
            horizon=int(horizon),
            replan_every=max(1, int(replan_every)),
            fast_linear_kernels=bool(fast_linear_kernels),
        )
        self.use_fp64_clip: bool = bool(use_fp64_clip)
        self._reset_done = False

    def reset(self, batch: ProcessBatch) -> None:
        self._oracle.reset(batch)
        self._reset_done = True

    @torch.no_grad()
    def step(
        self,
        batch: ProcessBatch,
        state: SimState,
        obs: Mapping[str, Any],
        k: int,
        *,
        device: Optional[Union[str, torch.device]] = None,
        use_fp64_clip: Optional[bool] = None,
        plan_len: int = 0,
    ) -> Any:
        """Query `AdaptiveCausalOracleM2` at `(batch, state, k)` in public MV frame.

        Returns `(a_exec, auth_mask)` (or `(a_exec, auth_mask, plan_pub)` when `plan_len > 0`).
        """
        if not self._reset_done:
            self.reset(batch)
        eff_fp64 = self.use_fp64_clip if use_fp64_clip is None else bool(use_fp64_clip)
        sim_dev = batch.device
        out_dev = torch.device(device) if device is not None else sim_dev
        b, nmv = int(batch.n), int(batch.nmv)

        ones_s = torch.ones((b, nmv), device=sim_dev, dtype=torch.float32)
        mm_pub = torch.as_tensor(obs["mv_mask"], device=sim_dev, dtype=torch.float32)
        if mm_pub.ndim == 1:
            mm_pub = mm_pub[None]

        a_pub_raw, _a_plan5 = self._oracle.query(batch, state, int(k), ones_s, mm_pub)
        a_pub_raw = a_pub_raw.to(device=out_dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        auth_mask, a_exec = compute_public_write_auth_and_clip(
            obs,
            a_pub_raw,
            device=out_dev,
            unbatched=False,
            use_fp64=eff_fp64,
        )
        if plan_len <= 0:
            return a_exec, auth_mask

        # Extract multi-step per-tick move increments `(B, plan_len, M)` from oracle._plan_u!
        plan_l = max(1, int(plan_len))
        plan_out = torch.zeros((b, plan_l, nmv), device=out_dev, dtype=torch.float32)
        plan_out[:, 0, :] = a_exec
        plan_u = getattr(self._oracle, "_plan_u", None)
        last_plan_k = getattr(self._oracle, "_last_plan_k_vec", None)
        if plan_u is not None and last_plan_k is not None and plan_l > 1:
            ar_b = torch.arange(b, device=sim_dev, dtype=torch.long)
            max_off = int(plan_u.shape[0]) - 1
            off_0 = (int(k) - last_plan_k).clamp(0, max_off)
            slew = batch.c["slew"].clamp_min(1e-12)
            mvm = batch.c["mvm"]
            u_prev = plan_u[off_0, ar_b]
            for tau in range(1, plan_l):
                off_t = (off_0 + tau).clamp_max(max_off)
                u_t = plan_u[off_t, ar_b]
                a_t_plant = ((u_t - u_prev) / slew).clamp(-1.0, 1.0) * mvm
                a_t_pub = permute_action(a_t_plant, batch.mv_perm) if batch.mv_perm is not None else a_t_plant
                plan_out[:, tau, :] = (
                    (a_t_pub.float() * mm_pub).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).to(device=out_dev)
                )
                u_prev = u_t
        return a_exec, auth_mask, plan_out


class StaticMPCTeacherAdapter:
    """Strictly public (`PRIVILEGED = False`) `StaticMPC` teacher adapter with CUDA FP32 fast solver."""

    PRIVILEGED: bool = False

    def __init__(self, mpc: StaticMPC, *, use_fp64_clip: bool = True) -> None:
        self._mpc = mpc
        self.use_fp64_clip: bool = bool(use_fp64_clip)

    @classmethod
    def from_batch(
        cls,
        batch: ProcessBatch,
        *,
        robust: bool = True,
        fast_cuda_f32: bool = True,
        use_fp64_clip: bool = True,
    ) -> "StaticMPCTeacherAdapter":
        # Check if StaticMPC accepts fast_cuda_f32 natively; otherwise configure its DMCSolver cleanly
        # without mutating hflash/ source files!
        sig = inspect.signature(StaticMPC.__init__)
        kw: dict[str, Any] = {"robust": bool(robust)}
        if "fast_cuda_f32" in sig.parameters:
            kw["fast_cuda_f32"] = bool(fast_cuda_f32)
        mpc = StaticMPC.from_batch(batch, **kw)
        if bool(fast_cuda_f32) and batch.device.type == "cuda":
            mpc._S_pub = mpc._S_pub.to(device=batch.device, dtype=batch.dtype)
            mpc._Sd_pub = mpc._Sd_pub.to(device=batch.device, dtype=batch.dtype)
            mpc._integ = mpc._integ.to(device=batch.device)
            mpc._zwr = mpc._zwr.to(device=batch.device, dtype=batch.dtype)
            mpc._solver = DMCSolver(
                mpc._S_pub,
                horizon=mpc.horizon,
                move_suppression=mpc.move_suppression,
                zone_backoff=mpc.zone_backoff,
                use_steady_layer=mpc.use_steady_layer,
                steady_iters=mpc.steady_iters,
                qp_iters=mpc.qp_iters,
                steady_retry_iters=mpc.steady_retry_iters,
                qp_retry_iters=mpc.qp_retry_iters,
                on_unconverged=mpc.on_unconverged,
                rate_constraint_mode=mpc.rate_constraint_mode,
                block_execution=mpc.block_execution,
                integ=mpc._integ,
                zone_weight_ratio=mpc._zwr,
                fast_cuda_f32=True,
            )
            mpc._rebuild_shift_caches()
        return cls(mpc, use_fp64_clip=use_fp64_clip)

    @torch.no_grad()
    def step(
        self,
        obs: Mapping[str, Any],
        *,
        device: Optional[Union[str, torch.device]] = None,
        use_fp64_clip: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff_fp64 = self.use_fp64_clip if use_fp64_clip is None else bool(use_fp64_clip)
        out_dev = torch.device(device) if device is not None else self._mpc._S_pub.device
        a_raw = self._mpc.act(obs).to(device=out_dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        auth_mask, a_exec = compute_public_write_auth_and_clip(
            obs,
            a_raw,
            device=out_dev,
            unbatched=False,
            use_fp64=eff_fp64,
        )
        return a_exec, auth_mask


# ==============================================================================
# 6. CausalTeacherBank (Strict A Priori Structural Routing — ZERO Post-Hoc!)
# ==============================================================================
@dataclass(frozen=True)
class TeacherAssignment:
    """Immutable a priori teacher routing decision made BEFORE rolling out an episode."""

    teacher_kind: TeacherKind
    privileged: bool
    reason: str
    hash_u01: float
    is_complex_wired: bool
    partial_oracle_masked: bool


def inspect_batch_wiring_complexity(
    batch: Optional[ProcessBatch] = None,
    *,
    use_work_order: bool = False,
    wo_meta: Optional[Mapping[str, Any]] = None,
    wiring_roles: Optional[Sequence[str]] = None,
    has_period_gt1: Optional[bool] = None,
    has_delay_gt0: Optional[bool] = None,
    has_auth_schedule: Optional[bool] = None,
) -> tuple[bool, tuple[str, ...]]:
    """Inspect a priori whether an episode has complex wiring (`outer_pi_sp`/`unknown`, `period>1`,
    `delay>0`, or `auth_schedule`).

    Returns `(is_complex_wired, unique_roles_tuple)`.
    Pure `direct_actuator` / pure `built_in_sp` with `period == 1, delay == 0, no auth_schedule`
    returns `is_complex_wired == False`.
    """
    if batch is not None:
        wspec = getattr(batch, "wiring_spec", None)
        if wspec is None:
            return False, ()
        r_ids = wspec.role_id
        unique_ids = sorted(set(int(x) for x in r_ids.detach().cpu().reshape(-1).tolist()))
        roles_tup = tuple(ROLE_NAMES[i] for i in unique_ids if 0 <= i < len(ROLE_NAMES))
        bad_role = bool(((r_ids == ROLE_OUTER_PI_SP) | (r_ids == ROLE_UNKNOWN)).any().item())
        bad_period = bool((wspec.period_ticks > 1).any().item())
        bad_delay = bool((wspec.delay_ticks > 0).any().item())
        sched = getattr(wspec, "auth_schedule", None)
        bad_sched = False
        if sched is not None:
            n_ev = int(getattr(sched, "n_events", 0))
            if n_ev > 0:
                act_s = getattr(sched, "active", None)
                bad_sched = True if act_s is None else bool(act_s.any().item())
        bad_init_auth = bool((~wspec.initial_remote_auth).any().item()) or bool(wspec.initial_local_manual.any().item())
        is_complex = bad_role or bad_period or bad_delay or bad_sched or bad_init_auth
        return is_complex, roles_tup

    roles_set: set[str] = set()
    if wiring_roles is not None:
        roles_set.update(str(r) for r in wiring_roles)
    elif wo_meta is not None:
        raw_roles = wo_meta.get("roles") or wo_meta.get("wiring_role_counts")
        if isinstance(raw_roles, Mapping):
            roles_set.update(str(k) for k, v in raw_roles.items() if float(v) > 0)
        elif isinstance(raw_roles, (list, tuple, set)):
            roles_set.update(str(r) for r in raw_roles)

    roles_tup = tuple(sorted(roles_set))
    if not use_work_order and not roles_set and not has_period_gt1 and not has_delay_gt0 and not has_auth_schedule:
        return False, ()

    bad_role = any(r not in ("direct_actuator", "built_in_sp") for r in roles_set)
    if use_work_order and not roles_set and (has_period_gt1 is None) and (has_delay_gt0 is None):
        # Conservative safe default when wired metadata is not explicitly certified simple
        return True, ()
    is_complex = bool(bad_role or bool(has_period_gt1) or bool(has_delay_gt0) or bool(has_auth_schedule))
    return is_complex, roles_tup


class CausalTeacherBank:
    """A Priori Structural Teacher Router + Lazy Instantiator (ZERO Post-Hoc Winner Picking!)."""

    def __init__(
        self,
        *,
        omniplan: Optional[FrozenOmniPlanTeacher] = None,
        omniplan_dir: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cpu",
        use_bf16: bool = False,
        compile_omniplan_step: bool = False,
        fast_fp32_clip: bool = False,
        seed: int = 5001,
        oracle_prob: float = 0.50,
        allow_partial_oracle: bool = False,
        fault_static_mpc_prob: float = 0.20,
        oracle_replan_every: int = 2,
        allow_download: bool = True,
    ) -> None:
        self.device: torch.device = torch.device(device)
        self.use_bf16: bool = bool(use_bf16 and self.device.type == "cuda")
        self.compile_omniplan_step: bool = bool(compile_omniplan_step)
        self.fast_fp32_clip: bool = bool(fast_fp32_clip)
        self.seed: int = int(seed)
        self.oracle_prob: float = max(0.0, min(1.0, float(oracle_prob)))
        self.allow_partial_oracle: bool = bool(allow_partial_oracle)
        self.fault_static_mpc_prob: float = max(0.0, min(1.0, float(fault_static_mpc_prob)))
        self.oracle_replan_every: int = max(1, int(oracle_replan_every))
        self._omniplan: Optional[FrozenOmniPlanTeacher] = omniplan
        self._omniplan_dir = omniplan_dir
        self._allow_download = bool(allow_download)
        if self._omniplan is not None and self.compile_omniplan_step and not self._omniplan.compile_step_active:
            self._omniplan.enable_compile_step()

    @property
    def omniplan(self) -> FrozenOmniPlanTeacher:
        if self._omniplan is None:
            self._omniplan = FrozenOmniPlanTeacher.from_pretrained(
                self._omniplan_dir,
                device=self.device,
                use_bf16=self.use_bf16,
                compile_step=self.compile_omniplan_step,
                use_fp64_clip=(not self.fast_fp32_clip),
                allow_download=self._allow_download,
            )
        return self._omniplan

    def release_gpu(self) -> None:
        """Release cached OmniPlan weights & compiled hooks from GPU memory (Stage 3b transition)."""
        if self._omniplan is not None:
            self._omniplan.disable_compile_step()
            self._omniplan.reset()
            net = getattr(self._omniplan, "net", None)
            if isinstance(net, nn.Module):
                net.to("cpu")
            self._omniplan = None

    def route_apriori(
        self,
        *,
        domain: str,
        family: str,
        prior_mode: str,
        use_work_order: bool = False,
        batch: Optional[ProcessBatch] = None,
        wo_meta: Optional[Mapping[str, Any]] = None,
        wiring_roles: Optional[Sequence[str]] = None,
        has_period_gt1: Optional[bool] = None,
        has_delay_gt0: Optional[bool] = None,
        has_auth_schedule: Optional[bool] = None,
        episode_key: Any = 0,
    ) -> TeacherAssignment:
        """Assign teacher strictly a priori from structural episode properties + SplitMix64 hash."""
        is_complex_wired, roles_tup = inspect_batch_wiring_complexity(
            batch=batch,
            use_work_order=use_work_order,
            wo_meta=wo_meta,
            wiring_roles=wiring_roles,
            has_period_gt1=has_period_gt1,
            has_delay_gt0=has_delay_gt0,
            has_auth_schedule=has_auth_schedule,
        )
        u01 = splitmix64_float(
            self.seed,
            "m5_v5_teacher_bank_v1",
            str(domain),
            str(family),
            str(prior_mode),
            ",".join(roles_tup),
            int(is_complex_wired),
            episode_key,
        )

        # Rule 1: Blind (`prior_mode == "none"`) -> 100% Frozen OmniPlan (Art. 3 airtight!)
        if prior_mode == "none":
            return TeacherAssignment(
                teacher_kind="omniplan",
                privileged=False,
                reason="blind_100pct_omniplan",
                hash_u01=u01,
                is_complex_wired=is_complex_wired,
                partial_oracle_masked=False,
            )

        # Rule 2: Complex wired (`outer_pi_sp`/`unknown` or `period>1` or `delay>0` or `auth_schedule`) -> 100% OmniPlan
        if is_complex_wired:
            return TeacherAssignment(
                teacher_kind="omniplan",
                privileged=False,
                reason="complex_wired_100pct_omniplan",
                hash_u01=u01,
                is_complex_wired=True,
                partial_oracle_masked=False,
            )

        # Rule 3: Fault-heavy (`multi_fault_stress`) -> 100% public teachers (80% OmniPlan / 20% StaticMPC when unwired)
        if family == "multi_fault_stress":
            is_unwired = (not use_work_order) and (batch is None or batch.wiring_spec is None)
            if is_unwired and self.fault_static_mpc_prob > 0.0 and u01 < self.fault_static_mpc_prob:
                return TeacherAssignment(
                    teacher_kind="static_mpc",
                    privileged=False,
                    reason="fault_unwired_static_mpc_public",
                    hash_u01=u01,
                    is_complex_wired=False,
                    partial_oracle_masked=False,
                )
            return TeacherAssignment(
                teacher_kind="omniplan",
                privileged=False,
                reason="fault_omniplan_public",
                hash_u01=u01,
                is_complex_wired=False,
                partial_oracle_masked=False,
            )

        # Rule 4: Partial prior (`mixed` / `primary_only`) -> 100% OmniPlan (default) or masked OracleM2
        if prior_mode in ("mixed", "primary_only"):
            if self.allow_partial_oracle and u01 < self.oracle_prob:
                return TeacherAssignment(
                    teacher_kind="oracle_m2",
                    privileged=True,
                    reason="partial_prior_masked_oracle_m2",
                    hash_u01=u01,
                    is_complex_wired=False,
                    partial_oracle_masked=True,
                )
            return TeacherAssignment(
                teacher_kind="omniplan",
                privileged=False,
                reason="partial_prior_100pct_omniplan",
                hash_u01=u01,
                is_complex_wired=False,
                partial_oracle_masked=False,
            )

        # Rule 5: Known-prior (`full`) unwired / pure direct / pure built_in_sp (period=1, delay=0, no auth_schedule)
        # across linear (12/24/48), long_delay_rhp, mech, comp, mother -> 50% OmniPlan / 50% OracleM2 via hash!
        if u01 < self.oracle_prob:
            return TeacherAssignment(
                teacher_kind="oracle_m2",
                privileged=True,
                reason="known_prior_50pct_oracle_m2",
                hash_u01=u01,
                is_complex_wired=False,
                partial_oracle_masked=False,
            )
        return TeacherAssignment(
            teacher_kind="omniplan",
            privileged=False,
            reason="known_prior_50pct_omniplan",
            hash_u01=u01,
            is_complex_wired=False,
            partial_oracle_masked=False,
        )

    def assign_for_ticket(
        self,
        ticket: Any,
        *,
        batch: Optional[ProcessBatch] = None,
        wo_meta: Optional[Mapping[str, Any]] = None,
    ) -> TeacherAssignment:
        """Route a `SearchTicket` / `M5Ticket` strictly a priori."""
        ep_key = (
            getattr(ticket, "iter_idx", getattr(ticket, "step_idx", 0)),
            getattr(ticket, "env_seed", 0),
        )
        return self.route_apriori(
            domain=str(getattr(ticket, "domain", "hflash_linear")),
            family=str(getattr(ticket, "family", "standard_v2")),
            prior_mode=str(getattr(ticket, "prior_mode", "full")),
            use_work_order=bool(getattr(ticket, "use_work_order", False)),
            batch=batch,
            wo_meta=wo_meta,
            episode_key=ep_key,
        )

    def make_oracle_adapter(self, batch: ProcessBatch) -> OracleM2TeacherAdapter:
        adapter = OracleM2TeacherAdapter(
            replan_every=self.oracle_replan_every,
            use_fp64_clip=(not self.fast_fp32_clip),
        )
        adapter.reset(batch)
        return adapter

    def make_static_mpc_adapter(self, batch: ProcessBatch) -> StaticMPCTeacherAdapter:
        return StaticMPCTeacherAdapter.from_batch(
            batch,
            robust=True,
            fast_cuda_f32=True,
            use_fp64_clip=(not self.fast_fp32_clip),
        )


__all__ = [
    "OMNIPLAN_HF_REPO_ID",
    "OMNIPLAN_HF_REVISION",
    "TeacherKind",
    "BatchedSectionTimer",
    "ComputeLedger",
    "FrozenOmniPlanTeacher",
    "OracleM2TeacherAdapter",
    "StaticMPCTeacherAdapter",
    "TeacherAssignment",
    "CausalTeacherBank",
    "compute_obs_clean_mask",
    "compute_outer_pi_sp_mask",
    "compute_art3_identifiable_mask",
    "inspect_batch_wiring_complexity",
    "resolve_omniplan_snapshot_dir",
    "splitmix64",
    "splitmix64_key",
    "splitmix64_float",
]
