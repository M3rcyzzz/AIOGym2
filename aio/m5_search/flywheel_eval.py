"""Automated Phase-1 "Three-Metric Flywheel" Gate for AIO M.5 Search + Iterative Self-Distillation.

Evaluates a sequence of checkpoints `[ckpt_r0, ckpt_r1, ckpt_r2, ...]` strictly on Pure-DEV
720-step suites (ZERO frozen-bench peeking; enforces `verify_dev_diag_disjointness()`) on the
EXACT same `ProcessBatch` instances in two strictly comparable closed-loop modes:

  1. **Pure-Neural Deploy Student (`eval_student_pure_neural`)**:
     - Executes `AIOM5PublicController(policy, units="physical")` — ZERO search, ZERO critic,
       ZERO analytical formulas, `PRIVILEGED = False`.
     - Measures `mean_loss`, `in_band_pct`, `safe_rate_pct`, `cmd_tv`, `#584`
       `boundary_push_out_rate_pct` (alive writable channel-ticks where
       `(z < 1e-5 & a < -1e-5) | (z > 1 - 1e-5 & a > 1e-5)` over both `384..720` and `full`),
       `pre_clip_mean_abs`, `post_clip_mean_abs`, and `clip_eat_frac_pct`.

  2. **Causal Real-Hflash Search-Augmented Policy (`eval_search_augmented`)**:
     - Runs closed-loop control calling `search_at_fork(...)` every `search_stride` ticks
       (executing the `L`-step elite macro / best action at search ticks and frozen student
       between search ticks) under strict causal zero-future-leakage
       (`batch.freeze_at(k)` + `resample_future_disturbances=True`) and POMDP belief-set worlds
       (`n_belief_worlds >= 2` on blind/unpaired suites).
     - Measures the exact same operational & boundary metrics plus `mean_search_gain_per_fork`
       and `mean_belief_entropy`.

  3. **Three-Metric Flywheel Gate (`compute_flywheel_verdict`)**:
     - Metric 1 (`search_gain`): Search strictly reduces loss without reducing `safe_rate_pct`.
     - Metric 2 (`distill_retention`): Pure-neural `pi_{k+1}` retains a clear positive fraction
       (`>= 20%`) of search gains WITHOUT running search at deploy.
     - Metric 3 (`compounding_progress`): BOTH student AND search strictly improve from round `0`
       to round `last` with an improving student trend AND controlled `boundary_push_out_rate_pct`
       (`< 15%`).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass
import importlib
import inspect
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Iterator, Literal, Mapping, Optional, Sequence, Union

import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State, m5_model_name, m5_model_size
from aio.m4.dev_diag_720 import (
    DEFAULT_STEPS,
    DEFAULT_SUITE_ORDER,
    DEV_DIAG_SUITES,
    build_dev_diag_batch,
    dumps_strict_json,
    resolve_time_windows,
    verify_dev_diag_disjointness,
)
from aio.m4.m5_controller import (
    AIOM5PublicController,
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import OBS_CONTRACT_V2_VERSION, ObsV2State, build_obs_v2_from_public_obs
from hflash.bench.runner import _normalize_action
from hflash.core.step import observe, reset, step
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.protocol.obs import DEFAULT_OBS_VERSION, Obs, PublicSpec
from hflash.wiring import ROLE_BUILT_IN_SP, ROLE_DIRECT_ACTUATOR, ROLE_OUTER_PI_SP

# Locked imports from Line A (fork_search) & Line B (twohot_critic).
# Guarded at import time so pure-student eval / verdict logic / unit tests can run cleanly
# before parallel branches are merged; resolved live when search/critic is invoked.
try:
    from aio.m5_search.fork_search import ForkSearchResult, SearchConfig, search_at_fork
except ImportError:  # pragma: no cover - resolved once Line A is merged or stubbed in tests
    ForkSearchResult = Any  # type: ignore[misc, assignment]
    SearchConfig = None  # type: ignore[misc, assignment]
    search_at_fork = None  # type: ignore[misc, assignment]

try:
    from aio.m5_search.twohot_critic import SymlogTwoHotValueHead
except ImportError:  # pragma: no cover - resolved once Line B is merged or stubbed in tests
    SymlogTwoHotValueHead = None  # type: ignore[misc, assignment]


# ==============================================================================
# Constants & Canonical Baselines
# ==============================================================================
SCHEMA_VERSION: str = "aio-m5-flywheel-eval/1.0"

DEFAULT_FAST_FLYWHEEL_SUITES: tuple[str, ...] = (
    "dev-linear-12x5",
    "dev-wired-normal-12x5",
    "dev-fault-12x5",
    "dev-blind-12x5",
)
FULL_DEV_FLYWHEEL_SUITES: tuple[str, ...] = DEFAULT_SUITE_ORDER

DEFAULT_HOLD_REF_LINEAR_12X5: float = 63.45
DEFAULT_OMNIPLAN_REF_LINEAR_12X5: float = 44.77
PRIMARY_REF_SUITE: str = "dev-linear-12x5"

DEFAULT_MIN_RETENTION_RATIO: float = 0.20
DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT: float = 15.0

BOUNDARY_Z_EPS: float = 1e-5
BOUNDARY_A_EPS: float = 1e-5

_ITER_RE = re.compile(r"(?:iter|round|step|r)[_-]?(\d+)", re.IGNORECASE)


# ==============================================================================
# Numeric & JSON Safety Helpers
# ==============================================================================
def _clean_float(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _mean_finite(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return sum(clean) / float(len(clean))


def _quantile_finite(vals: Sequence[Optional[float]], q: float) -> Optional[float]:
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    pos = max(0.0, min(1.0, float(q))) * float(len(clean) - 1)
    lo = int(math.floor(pos))
    hi = min(len(clean) - 1, lo + 1)
    frac = pos - float(lo)
    return clean[lo] * (1.0 - frac) + clean[hi] * frac


def _obs_to_2d_f64(val: Any, device: torch.device) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.float64)
    else:
        t = torch.as_tensor(val, device=device, dtype=torch.float64)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    return t


def _extract_dt_1d(obs: Mapping[str, Any], batch_size: int, device: torch.device) -> torch.Tensor:
    dt_raw = obs["dt"]
    dt_t = (
        dt_raw.to(device=device, dtype=torch.float32)
        if isinstance(dt_raw, torch.Tensor)
        else torch.as_tensor(dt_raw, device=device, dtype=torch.float32)
    )
    if dt_t.ndim == 0:
        return dt_t.reshape(1).expand(batch_size)
    if dt_t.numel() == 1 and batch_size > 1:
        return dt_t.reshape(1).expand(batch_size)
    return dt_t.reshape(batch_size)


# ==============================================================================
# Configuration & Checkpoint Dataclasses
# ==============================================================================
@dataclass(frozen=True)
class FlywheelSearchEvalConfig:
    """Configuration for causal real-Hflash search-augmented evaluation."""

    search_candidates: int = 16
    search_horizon: int = 48
    search_stride: int = 4
    macro_len: Optional[int] = None
    n_belief_worlds_paired: int = 1
    n_belief_worlds_blind: int = 2
    resample_future_disturbances: bool = True
    use_elite_macro: bool = True
    seed: int = 202605
    extra_search_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.search_candidates) < 1:
            raise ValueError(f"search_candidates must be >= 1, got {self.search_candidates}")
        if int(self.search_horizon) < 1:
            raise ValueError(f"search_horizon must be >= 1, got {self.search_horizon}")
        if int(self.search_stride) < 1:
            raise ValueError(f"search_stride must be >= 1, got {self.search_stride}")
        if self.macro_len is not None and int(self.macro_len) < 1:
            raise ValueError(f"macro_len must be None or >= 1, got {self.macro_len}")
        if int(self.n_belief_worlds_paired) < 1:
            raise ValueError(f"n_belief_worlds_paired must be >= 1, got {self.n_belief_worlds_paired}")
        if int(self.n_belief_worlds_blind) < 2:
            raise ValueError(
                f"n_belief_worlds_blind must be >= 2 for POMDP blind evaluation, got {self.n_belief_worlds_blind}"
            )
        if not bool(self.resample_future_disturbances):
            raise ValueError(
                "resample_future_disturbances MUST be True for strict causal zero-future-leakage evaluation"
            )


@dataclass
class LoadedFlywheelCheckpoint:
    """Loaded checkpoint bundle pairing deploy-pure `M5Policy` with optional search critic."""

    label: str
    policy: M5Policy
    critic: Optional[Any] = None
    meta: dict[str, Any] = field(default_factory=dict)


# ==============================================================================
# Line A / Line B Locked-Signature Bridge Helpers
# ==============================================================================
def _resolve_search_primitives() -> tuple[Any, Any]:
    """Return `(SearchConfig_cls, search_at_fork_fn)` from module globals or live import."""
    cfg_cls = SearchConfig
    fn = search_at_fork
    if cfg_cls is None or fn is None:
        mod = importlib.import_module("aio.m5_search.fork_search")
        if cfg_cls is None:
            cfg_cls = getattr(mod, "SearchConfig")
        if fn is None:
            fn = getattr(mod, "search_at_fork")
    if cfg_cls is None or fn is None:
        raise ImportError(
            "aio.m5_search.fork_search (SearchConfig, search_at_fork) is required for eval_search_augmented"
        )
    return cfg_cls, fn


def _resolve_value_head_cls() -> Optional[Any]:
    """Return `SymlogTwoHotValueHead` class if available."""
    cls = SymlogTwoHotValueHead
    if cls is not None:
        return cls
    try:
        mod = importlib.import_module("aio.m5_search.twohot_critic")
        return getattr(mod, "SymlogTwoHotValueHead", None)
    except ImportError:
        return None


def _accepted_param_names(callable_obj: Any) -> tuple[set[str], bool]:
    """Return `(parameter_names, accepts_var_kwargs)` for a dataclass or callable."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        if is_dataclass(callable_obj):
            return {f.name for f in dataclass_fields(callable_obj)}, False
        return set(), True
    names: set[str] = set()
    has_varkw = False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
        elif p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            names.add(p.name)
    return names, has_varkw


def _bind_aliased_kwargs(
    callable_obj: Any,
    alias_groups: Sequence[tuple[tuple[str, ...], Any]],
    extra_kwargs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Bind canonical arguments cleanly against a locked callable's exact parameter names."""
    accepted, has_varkw = _accepted_param_names(callable_obj)
    bound: dict[str, Any] = {}
    for aliases, val in alias_groups:
        matched: Optional[str] = None
        for name in aliases:
            if name in accepted:
                matched = name
                break
        if matched is not None:
            bound[matched] = val
        elif has_varkw and aliases:
            bound[aliases[0]] = val
    if extra_kwargs:
        for k, v in extra_kwargs.items():
            if has_varkw or k in accepted:
                bound[k] = v
    return bound


def _build_line_a_search_config(
    search_cfg_cls: Any,
    *,
    search_candidates: int,
    search_horizon: int,
    macro_len: int,
    n_belief_worlds: int,
    resample_future_disturbances: bool,
    bootstrap_weight: float,
    units: Literal["physical", "normalized"],
    unpaired: bool,
    calm: bool,
    seed: int,
    extra_kwargs: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Instantiate Line A's `SearchConfig` with strict causal zero-future-leakage settings."""
    alias_groups: list[tuple[tuple[str, ...], Any]] = [
        (("n_candidates", "num_candidates", "k_candidates", "candidates", "K"), int(search_candidates)),
        (("horizon_ticks", "horizon", "rollout_horizon", "search_horizon", "H"), int(search_horizon)),
        (("macro_len", "macro_steps", "macro_horizon", "L"), int(macro_len)),
        (("n_belief_worlds", "num_belief_worlds", "belief_worlds"), int(n_belief_worlds)),
        (
            ("resample_future_disturbances", "resample_disturbances", "causal_resample"),
            bool(resample_future_disturbances),
        ),
        (("bootstrap_weight",), float(bootstrap_weight)),
        (("units",), str(units)),
        (("unpaired_obs", "unpaired"), bool(unpaired)),
        (("is_paired",), not bool(unpaired)),
        (("calm",), bool(calm)),
        (("search_seed", "seed"), int(seed)),
    ]
    kwargs = _bind_aliased_kwargs(search_cfg_cls, alias_groups, extra_kwargs=extra_kwargs)
    return search_cfg_cls(**kwargs)


def _invoke_search_at_fork(
    search_fn: Any,
    *,
    policy: M5Policy,
    frozen_batch: ProcessBatch,
    sim_state: SimState,
    obs: Obs,
    obs_state: Optional[ObsV2State],
    m5_state: Optional[M5State],
    prev_req: Optional[torch.Tensor],
    prior: Optional[torch.Tensor],
    dt: Optional[torch.Tensor],
    tick: int,
    search_cfg: Any,
    critic: Optional[Any],
    elite_macro_prev: Optional[torch.Tensor],
    units: Literal["physical", "normalized"],
    unpaired: bool,
    calm: bool,
    device: torch.device,
    seed: int,
) -> Any:
    """Invoke Line A's `search_at_fork` on strictly frozen causal state clones."""
    alias_groups: list[tuple[tuple[str, ...], Any]] = [
        (("policy", "actor", "student"), policy),
        (("batch", "frozen_batch", "process_batch"), frozen_batch),
        (("sim_state", "state", "st"), sim_state),
        (("obs_state", "obs_v2_state"), obs_state),
        (("m5_state", "policy_state"), m5_state),
        (("prev_req", "mv_req"), prev_req),
        (("prior",), prior),
        (("dt",), dt),
        (("obs", "public_obs"), obs),
        (("fork_tick", "k", "tick", "step_idx"), int(tick)),
        (("cfg", "config", "search_cfg", "search_config"), search_cfg),
        (("unpaired_obs", "unpaired"), bool(unpaired)),
        (("is_paired",), not bool(unpaired)),
        (("search_seed", "seed"), int(seed)),
        (("calm",), bool(calm)),
        (("value_head", "critic", "twohot_critic", "value_fn"), critic),
        (("elite_macro_prev",), elite_macro_prev),
        (("units",), str(units)),
        (("device",), device),
    ]
    kwargs = _bind_aliased_kwargs(search_fn, alias_groups)
    return search_fn(**kwargs)


# ==============================================================================
# Checkpoint Discovery & Loading (Deploy-Only & Full Search Checkpoints)
# ==============================================================================
def _extract_step_from_name(path: Path) -> Optional[int]:
    m = _ITER_RE.search(path.stem)
    if m is not None:
        return int(m.group(1))
    digits = re.findall(r"\d+", path.stem)
    if digits:
        return int(digits[-1])
    return None


def discover_run_checkpoints(
    run_dir: Union[str, Path],
    *,
    prefer_full_ckpt: bool = True,
) -> list[Path]:
    """Auto-discover round checkpoints (`ckpt_iter*.pt` / `actor_iter*.pt`) sorted numerically."""
    root = Path(run_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory not found: {root}")

    ckpt_matches = sorted(root.glob("ckpt_iter*.pt"))
    actor_matches = sorted(root.glob("actor_iter*.pt"))
    if not ckpt_matches and not actor_matches:
        # Fallback patterns for round-indexed checkpoints
        ckpt_matches = sorted(root.glob("ckpt_round*.pt")) + sorted(root.glob("ckpt_r*.pt"))
        actor_matches = sorted(root.glob("actor_round*.pt")) + sorted(root.glob("actor_r*.pt"))

    by_step: dict[int, Path] = {}
    fallback_unnumbered: list[Path] = []

    primary_list = ckpt_matches if prefer_full_ckpt else actor_matches
    secondary_list = actor_matches if prefer_full_ckpt else ckpt_matches

    for p in primary_list:
        step_i = _extract_step_from_name(p)
        if step_i is not None:
            by_step.setdefault(step_i, p)
        else:
            fallback_unnumbered.append(p)
    for p in secondary_list:
        step_i = _extract_step_from_name(p)
        if step_i is not None:
            by_step.setdefault(step_i, p)
        else:
            fallback_unnumbered.append(p)

    ordered = [by_step[k] for k in sorted(by_step.keys())]
    ordered.extend(sorted(set(fallback_unnumbered)))
    if not ordered:
        raise FileNotFoundError(
            f"No round checkpoints (ckpt_iter*.pt / actor_iter*.pt) found in {root}"
        )
    return ordered


def _try_load_twohot_critic(
    raw: Mapping[str, Any],
    policy: M5Policy,
    device: torch.device,
) -> Optional[Any]:
    """Attempt to instantiate & load optional `SymlogTwoHotValueHead` from a full checkpoint."""
    critic_sd: Optional[Mapping[str, Any]] = None
    for key in (
        "twohot_critic_state_dict",
        "value_head_state_dict",
        "critic_state_dict",
        "twohot_critic",
        "value_head",
        "critic",
    ):
        cand = raw.get(key)
        if isinstance(cand, Mapping) and cand and all(isinstance(v, torch.Tensor) for v in cand.values()):
            critic_sd = cand
            break
    if critic_sd is None:
        return None

    value_head_cls = _resolve_value_head_cls()
    if value_head_cls is None:
        return None

    critic_cfg_raw = (
        raw.get("twohot_critic_cfg")
        or raw.get("value_head_cfg")
        or raw.get("critic_cfg")
        or {}
    )
    extra = dict(critic_cfg_raw) if isinstance(critic_cfg_raw, Mapping) else {}
    # Infer exact `SymlogTwoHotValueHead` architecture params from state_dict when omitted in cfg
    if "num_bins" not in extra:
        bins_t = critic_sd.get("bins")
        logits_w = critic_sd.get("logits_head.weight")
        if isinstance(bins_t, torch.Tensor) and bins_t.ndim == 1 and bins_t.numel() >= 2:
            extra["num_bins"] = int(bins_t.numel())
            extra.setdefault("min_symlog", float(bins_t[0].item()))
            extra.setdefault("max_symlog", float(bins_t[-1].item()))
        elif isinstance(logits_w, torch.Tensor) and logits_w.ndim == 2:
            extra["num_bins"] = int(logits_w.shape[0])
    if "hidden_dim" not in extra:
        trunk0_w = critic_sd.get("trunk.0.weight")
        if isinstance(trunk0_w, torch.Tensor) and trunk0_w.ndim == 2:
            extra["hidden_dim"] = int(trunk0_w.shape[0])

    alias_groups: list[tuple[tuple[str, ...], Any]] = [
        (("d_ch", "d_in", "in_dim", "input_dim", "d_model"), int(policy.cfg.d_ch)),
    ]
    ctor_kwargs = _bind_aliased_kwargs(value_head_cls, alias_groups, extra_kwargs=extra)
    try:
        critic = value_head_cls(**ctor_kwargs)
        critic.load_state_dict(critic_sd, strict=True)
        critic.to(device)
        critic.eval()
        return critic
    except Exception:
        return None


def load_flywheel_checkpoint(
    ckpt: Union[str, Path, LoadedFlywheelCheckpoint, M5Policy],
    *,
    device: Union[str, torch.device] = "cpu",
    label: Optional[str] = None,
) -> LoadedFlywheelCheckpoint:
    """Load either a deploy-only (`actor_iter*.pt`/`best.pt`) or full (`ckpt_iter*.pt`) checkpoint.

    Always produces a clean deploy-pure `M5Policy` (ZERO training aux/critic keys attached to the
    student) plus an optional separate `SymlogTwoHotValueHead` critic for search evaluation only.
    """
    dev = torch.device(device)
    if isinstance(ckpt, LoadedFlywheelCheckpoint):
        ckpt.policy.to(dev).eval()
        if ckpt.critic is not None and hasattr(ckpt.critic, "to"):
            ckpt.critic.to(dev)
            if hasattr(ckpt.critic, "eval"):
                ckpt.critic.eval()
        lbl = label or ckpt.label
        return LoadedFlywheelCheckpoint(label=lbl, policy=ckpt.policy, critic=ckpt.critic, meta=dict(ckpt.meta))

    if isinstance(ckpt, M5Policy):
        pol = ckpt.to(dev).eval()
        meta = {
            "model_name": m5_model_name(pol.cfg),
            "params": m5_model_size(pol.cfg),
            "obs_contract": OBS_CONTRACT_V2_VERSION,
            "checkpoint_step": None,
            "checkpoint_path": None,
            "has_critic": False,
        }
        return LoadedFlywheelCheckpoint(label=label or "policy", policy=pol, critic=None, meta=meta)

    ckpt_path = Path(ckpt).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    inferred_step = _extract_step_from_name(ckpt_path)
    default_label = label or ckpt_path.stem

    # Fast path: strict deploy-only checkpoint (`actor.pt` / `actor_iter*.pt` / `best.pt`)
    try:
        policy, deploy_meta = load_m5_deploy_checkpoint(ckpt_path, device=dev)
        step_val = deploy_meta.get("checkpoint_step")
        if step_val is None:
            step_val = inferred_step
        meta_out = dict(deploy_meta)
        meta_out["checkpoint_step"] = step_val
        meta_out["checkpoint_path"] = str(ckpt_path)
        meta_out["has_critic"] = False
        return LoadedFlywheelCheckpoint(label=default_label, policy=policy, critic=None, meta=meta_out)
    except ValueError:
        pass

    # Full training/search checkpoint (`ckpt_iter*.pt` / `last.pt`): extract clean `M5Policy` + optional critic
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint payload in {ckpt_path}, got {type(raw).__name__}")

    cfg_raw = raw.get("config") or raw.get("cfg") or raw.get("m5_cfg") or raw.get("policy_cfg")
    if cfg_raw is None:
        raise ValueError(f"Checkpoint {ckpt_path} is missing required M5Config field ('config'/'cfg')")
    cfg = M5Config.from_dict(cfg_raw)

    sd_raw: Optional[Mapping[str, Any]] = None
    for key in (
        "ema_state_dict",
        "policy_state_dict",
        "actor_state_dict",
        "state_dict",
        "actor",
        "policy",
        "model",
        "wrapper_state_dict",
    ):
        cand = raw.get(key)
        if isinstance(cand, Mapping) and cand:
            sd_raw = cand
            break
    if sd_raw is None:
        raise ValueError(f"Checkpoint {ckpt_path} has no recognizable M5Policy state_dict")

    # Strip any wrapper prefix (`policy.`) and drop non-deploy keys strictly
    clean_sd: dict[str, torch.Tensor] = {}
    has_policy_prefix = any(str(k).startswith("policy.") for k in sd_raw.keys())
    for k, v in sd_raw.items():
        ks = str(k)
        if has_policy_prefix:
            if not ks.startswith("policy."):
                continue
            ks = ks[len("policy.") :]
        low = ks.lower()
        if any(frag in low for frag in ("aux_heads", "critic", "privileged", "sysid")):
            continue
        if isinstance(v, torch.Tensor):
            clean_sd[ks] = v

    policy = M5Policy(cfg)
    policy.load_state_dict(clean_sd, strict=True)
    policy.to(dev).eval()

    critic = _try_load_twohot_critic(raw, policy, dev)
    step_val = (
        raw.get("checkpoint_step")
        if raw.get("checkpoint_step") is not None
        else (
            raw.get("iter")
            if raw.get("iter") is not None
            else (
                raw.get("iteration")
                if raw.get("iteration") is not None
                else (raw.get("round") if raw.get("round") is not None else raw.get("step"))
            )
        )
    )
    if step_val is None:
        step_val = inferred_step

    meta_out = {
        "model_name": str(raw.get("model_name") or m5_model_name(cfg)),
        "params": int(raw.get("params") or m5_model_size(cfg)),
        "obs_contract": str(raw.get("obs_contract") or OBS_CONTRACT_V2_VERSION),
        "checkpoint_step": int(step_val) if step_val is not None else None,
        "checkpoint_path": str(ckpt_path),
        "config": cfg.to_dict(),
        "has_critic": critic is not None,
    }
    return LoadedFlywheelCheckpoint(label=default_label, policy=policy, critic=critic, meta=meta_out)


# ==============================================================================
# Exact #584 Boundary Push-Out & Clipping Telemetry
# ==============================================================================
def compute_obs_mv_normalized_pos(obs: Mapping[str, Any], device: torch.device) -> torch.Tensor:
    """Compute unit-invariant normalized MV position `z in [0, 1]` `(B, M)` from public `obs`."""
    use_wp = (
        obs.get("mv_write_point_pos") is not None
        and obs.get("mv_write_point_lo") is not None
        and obs.get("mv_write_point_hi") is not None
        and obs.get("mv_write_point_slew_nom") is not None
    )
    if use_wp:
        pos = _obs_to_2d_f64(obs["mv_write_point_pos"], device)
        lo = _obs_to_2d_f64(obs["mv_write_point_lo"], device)
        hi = _obs_to_2d_f64(obs["mv_write_point_hi"], device)
    else:
        pos = _obs_to_2d_f64(obs["mv_pos"], device)
        lo = _obs_to_2d_f64(obs["mv_lo"], device)
        hi = _obs_to_2d_f64(obs["mv_hi"], device)
    span = (hi - lo).clamp_min(1e-12)
    z = ((pos - lo) / span).clamp(0.0, 1.0)
    return torch.nan_to_num(z, nan=0.5, posinf=1.0, neginf=0.0)


def compute_boundary_and_clip_metrics(
    *,
    z_pos: torch.Tensor,
    a_pre: torch.Tensor,
    a_post: torch.Tensor,
    alive_writable: torch.Tensor,
    start_tick: int = 0,
    end_tick: Optional[int] = None,
) -> dict[str, Any]:
    """Compute exact `#584` boundary push-out & clipping metrics over `[start_tick, end_tick)`.

    Exact `#584` boundary push-out formula on alive writable channel-ticks:
      `(z < 1e-5 & a_pre < -1e-5) | (z > 1 - 1e-5 & a_pre > 1e-5)`
    """
    t_total = int(z_pos.shape[0])
    s = max(0, int(start_tick))
    e = t_total if end_tick is None else min(t_total, max(s, int(end_tick)))

    z_s = z_pos[s:e].to(dtype=torch.float64)
    pre_s = a_pre[s:e].to(dtype=torch.float64)
    post_s = a_post[s:e].to(dtype=torch.float64)
    mask_s = alive_writable[s:e].to(dtype=torch.bool)

    n_aw = int(mask_s.sum().item())
    if n_aw <= 0:
        return {
            "n_alive_writable": 0,
            "n_boundary_push_out": 0,
            "boundary_push_out_rate_pct": 0.0,
            "pre_clip_mean_abs": 0.0,
            "post_clip_mean_abs": 0.0,
            "clip_eat_frac_pct": 0.0,
        }

    push_lo = (z_s < BOUNDARY_Z_EPS) & (pre_s < -BOUNDARY_A_EPS)
    push_hi = (z_s > (1.0 - BOUNDARY_Z_EPS)) & (pre_s > BOUNDARY_A_EPS)
    push_out = mask_s & (push_lo | push_hi)
    n_push = int(push_out.sum().item())

    mask_f = mask_s.to(dtype=torch.float64)
    pre_abs_sum = float((pre_s.abs() * mask_f).sum().item())
    post_abs_sum = float((post_s.abs() * mask_f).sum().item())
    eaten_abs_sum = float(((pre_s - post_s).abs() * mask_f).sum().item())

    push_rate_pct = 100.0 * float(n_push) / float(n_aw)
    pre_mean_abs = pre_abs_sum / float(n_aw)
    post_mean_abs = post_abs_sum / float(n_aw)
    clip_eat_pct = (
        min(100.0, max(0.0, 100.0 * eaten_abs_sum / pre_abs_sum))
        if pre_abs_sum > 1e-12
        else 0.0
    )
    return {
        "n_alive_writable": n_aw,
        "n_boundary_push_out": n_push,
        "boundary_push_out_rate_pct": _clean_float(push_rate_pct),
        "pre_clip_mean_abs": _clean_float(pre_mean_abs),
        "post_clip_mean_abs": _clean_float(post_mean_abs),
        "clip_eat_frac_pct": _clean_float(clip_eat_pct),
    }


@contextmanager
def _capture_policy_pre_clip_mu(policy: M5Policy) -> Iterator[list[Optional[torch.Tensor]]]:
    """Non-mutating telemetry capture for raw `mu` emitted by `policy.step_act` inside `AIOM5PublicController`."""
    holder: list[Optional[torch.Tensor]] = [None]
    orig_step_act = policy.step_act

    def _wrapped_step_act(*args: Any, **kwargs: Any) -> Any:
        res = orig_step_act(*args, **kwargs)
        if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], torch.Tensor):
            holder[0] = res[0].detach()
        return res

    policy.step_act = _wrapped_step_act  # type: ignore[method-assign]
    try:
        yield holder
    finally:
        policy.step_act = orig_step_act  # type: ignore[method-assign]


# ==============================================================================
# Shared Rollout Trace Aggregator (Exact `dev_diag_720` Semantics)
# ==============================================================================
def _compute_step_cmd_tv(
    *,
    batch: ProcessBatch,
    st_after: SimState,
    u_before: torch.Tensor,
    sp_before: Optional[torch.Tensor],
    drv_before: Optional[torch.Tensor],
    alive_f: torch.Tensor,
    mvm_b: torch.Tensor,
    active_mvs_per_unit: torch.Tensor,
    slew_b: torch.Tensor,
    sp_modeled: Optional[torch.Tensor],
    drv_modeled: Optional[torch.Tensor],
    is_outer_b: Optional[torch.Tensor],
    is_builtin_b: Optional[torch.Tensor],
    is_direct_b: Optional[torch.Tensor],
) -> torch.Tensor:
    """Exact `dev_diag_720` command total variation `|Δu| / slew` (wired & unwired)."""
    dev = batch.device
    if batch.wiring_spec is not None and st_after.wiring_state is not None:
        assert sp_before is not None and drv_before is not None
        assert sp_modeled is not None and drv_modeled is not None
        assert is_outer_b is not None and is_builtin_b is not None and is_direct_b is not None
        sp_after = st_after.wiring_state.effective_sp.to(device=dev, dtype=torch.float64)
        drv_after = st_after.wiring_state.drive_cmd.to(device=dev, dtype=torch.float64)
        u_after = st_after.u.to(device=dev, dtype=torch.float64)

        dsp_norm = ((sp_after - sp_before).abs() / slew_b) * sp_modeled.to(torch.float64) * alive_f[:, None]
        ddrv_norm = ((drv_after - drv_before).abs() / slew_b) * drv_modeled.to(torch.float64) * alive_f[:, None]
        du_fallback = ((u_after - u_before).abs() / slew_b) * mvm_b.to(torch.float64) * alive_f[:, None]
        dcmd_norm = torch.where(
            is_outer_b | is_builtin_b,
            dsp_norm,
            torch.where(is_direct_b, ddrv_norm, du_fallback),
        )
        return dcmd_norm.sum(dim=-1) / active_mvs_per_unit

    du_norm = ((st_after.u.to(device=dev, dtype=torch.float64) - u_before).abs() / slew_b) * mvm_b.to(torch.float64)
    return (du_norm.sum(dim=-1) / active_mvs_per_unit) * alive_f


def _summarize_rollout_traces(
    *,
    mode: Literal["student_pure_neural", "search_augmented"],
    batch: ProcessBatch,
    steps: int,
    units: Literal["physical", "normalized"],
    unpaired: bool,
    eff_loss_t: torch.Tensor,
    eff_out_t: torch.Tensor,
    stopped_t: torch.Tensor,
    tripped_t: torch.Tensor,
    cmd_tv_t: torch.Tensor,
    active_rows: torch.Tensor,
    z_pos_t: torch.Tensor,
    a_pre_t: torch.Tensor,
    a_post_t: torch.Tensor,
    alive_writable_t: torch.Tensor,
    elapsed_s: float,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Summarize rollout traces matching `dev_diag_720` + exact `#584` boundary/clip metrics."""
    n = int(batch.n)
    four_windows, full_window = resolve_time_windows(steps)
    all_windows = list(four_windows) + [full_window]

    eff_loss_c = eff_loss_t.detach().cpu()
    eff_out_c = eff_out_t.detach().cpu()
    stopped_c = stopped_t.detach().cpu()
    tripped_c = tripped_t.detach().cpu()
    cmd_tv_c = cmd_tv_t.detach().cpu()
    active_rows_c = active_rows.detach().cpu()
    z_c = z_pos_t.detach().cpu()
    pre_c = a_pre_t.detach().cpu()
    post_c = a_post_t.detach().cpu()
    aw_c = alive_writable_t.detach().cpu()

    windows_out: dict[str, dict[str, Any]] = {}
    for slot, label, a, b in all_windows:
        n_ticks = max(0, b - a)
        u_losses: list[Optional[float]] = []
        u_ibs: list[Optional[float]] = []
        u_tvs: list[Optional[float]] = []
        term_cnt = 0
        trip_cnt = 0
        for u in range(n):
            if n_ticks > 0:
                u_losses.append(float(eff_loss_c[a:b, u].mean().item()))
                tot_act = float(n_ticks) * float(active_rows_c[u].item())
                u_ibs.append(
                    100.0 * (1.0 - float(eff_out_c[a:b, u].sum().item()) / tot_act)
                    if tot_act > 0.0
                    else None
                )
                u_tvs.append(float(cmd_tv_c[a:b, u].mean().item()))
                if bool(stopped_c[a:b, u].any().item()):
                    term_cnt += 1
                if bool(tripped_c[a:b, u].any().item()):
                    trip_cnt += 1
        bc_w = compute_boundary_and_clip_metrics(
            z_pos=z_c,
            a_pre=pre_c,
            a_post=post_c,
            alive_writable=aw_c,
            start_tick=a,
            end_tick=b,
        )
        windows_out[label] = {
            "slot": slot,
            "label": label,
            "start_tick": a,
            "end_tick": b,
            "n_ticks": n_ticks,
            "mean_loss": _clean_float(_mean_finite(u_losses)),
            "median_loss": _clean_float(_quantile_finite(u_losses, 0.5)),
            "p90_loss": _clean_float(_quantile_finite(u_losses, 0.9)),
            "in_band_pct": _clean_float(_mean_finite(u_ibs)),
            "safe_rate_pct": _clean_float(100.0 * (1.0 - float(term_cnt) / float(max(n, 1)))),
            "terminated_units": int(term_cnt),
            "tripped_units": int(trip_cnt),
            "cmd_tv": _clean_float(_mean_finite(u_tvs)),
            "boundary_push_out_rate_pct": bc_w["boundary_push_out_rate_pct"],
            "pre_clip_mean_abs": bc_w["pre_clip_mean_abs"],
            "post_clip_mean_abs": bc_w["post_clip_mean_abs"],
            "clip_eat_frac_pct": bc_w["clip_eat_frac_pct"],
            "n_alive_writable": bc_w["n_alive_writable"],
            "n_boundary_push_out": bc_w["n_boundary_push_out"],
        }

    w4_slot, w4_label, w4_start, w4_end = four_windows[-1]
    _ = w4_slot
    full_label = full_window[1]
    fw = windows_out[full_label]
    lw = windows_out[w4_label]

    out: dict[str, Any] = {
        "mode": mode,
        "suite": str(batch.meta.get("dev_diag_suite", "custom")),
        "n_units": n,
        "dims": list(batch.dims[:4]),
        "steps": int(steps),
        "units_mode": units,
        "unpaired": bool(unpaired),
        "wired": bool(batch.wiring_spec is not None),
        "mean_loss": fw["mean_loss"],
        "median_loss": fw["median_loss"],
        "p90_loss": fw["p90_loss"],
        "in_band_pct": fw["in_band_pct"],
        "safe_rate_pct": fw["safe_rate_pct"],
        "terminated_units": fw["terminated_units"],
        "tripped_units": fw["tripped_units"],
        "cmd_tv": fw["cmd_tv"],
        "boundary_push_out_rate_pct": fw["boundary_push_out_rate_pct"],
        "boundary_push_out_rate_full_pct": fw["boundary_push_out_rate_pct"],
        "boundary_push_out_rate_384_720_pct": lw["boundary_push_out_rate_pct"],
        "late_window_label": w4_label,
        "late_window_range": [int(w4_start), int(w4_end)],
        "pre_clip_mean_abs": fw["pre_clip_mean_abs"],
        "post_clip_mean_abs": fw["post_clip_mean_abs"],
        "clip_eat_frac_pct": fw["clip_eat_frac_pct"],
        "pre_clip_mean_abs_384_720": lw["pre_clip_mean_abs"],
        "post_clip_mean_abs_384_720": lw["post_clip_mean_abs"],
        "clip_eat_frac_384_720_pct": lw["clip_eat_frac_pct"],
        "n_alive_writable_ticks": fw["n_alive_writable"],
        "n_boundary_push_out_ticks": fw["n_boundary_push_out"],
        "full_window_label": full_label,
        "windows": windows_out,
        "elapsed_s": _clean_float(elapsed_s),
    }
    if extra:
        out.update(extra)
    return out


# ==============================================================================
# Mode 1: Pure-Neural Deploy Student (`eval_student_pure_neural`)
# ==============================================================================
@torch.no_grad()
def eval_student_pure_neural(
    policy: M5Policy,
    batch: ProcessBatch,
    *,
    steps: int = DEFAULT_STEPS,
    units: Literal["physical", "normalized"] = "physical",
    unpaired: Optional[bool] = None,
    obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
    device: Optional[Union[str, torch.device]] = None,
    calm: bool = False,
) -> dict[str, Any]:
    """Evaluate deploy-pure `AIOM5PublicController(policy, units=units)` with ZERO search/critic/formulas."""
    t0 = time.perf_counter()
    n_steps = int(steps)
    if n_steps < 4:
        raise ValueError(f"steps must be >= 4, got {n_steps}")

    eff_unpaired = bool(batch.meta.get("unpaired", False)) if unpaired is None else bool(unpaired)
    ctl_dev = torch.device(device) if device is not None else next(policy.parameters()).device
    sim_dev = batch.device
    n, nmv = int(batch.n), int(batch.nmv)

    ctl = AIOM5PublicController(policy.eval(), device=ctl_dev, units=units, paired=not eff_unpaired)
    if getattr(ctl, "PRIVILEGED", False):
        raise PermissionError("eval_student_pure_neural forbids PRIVILEGED controllers")

    spec: PublicSpec = batch.public_spec(units=units, unpaired=eff_unpaired)
    st: SimState = reset(batch, calm=calm)
    ctl.reset(spec)

    mvm_b = (batch.c["mvm"] > 0).to(sim_dev)
    active_mvs_per_unit = mvm_b.to(torch.float64).sum(dim=-1).clamp_min(1.0)
    slew_b = batch.c["slew"].to(device=sim_dev, dtype=torch.float64).clamp_min(1e-12)
    active_rows = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).to(device=sim_dev, dtype=torch.float64)

    is_wired = batch.wiring_spec is not None
    if is_wired:
        assert batch.wiring_spec is not None
        role_id = batch.wiring_spec.role_id.to(sim_dev)
        sp_modeled: Optional[torch.Tensor] = mvm_b & ((role_id == ROLE_OUTER_PI_SP) | (role_id == ROLE_BUILT_IN_SP))
        drv_modeled: Optional[torch.Tensor] = mvm_b & ((role_id == ROLE_DIRECT_ACTUATOR) | (role_id == ROLE_OUTER_PI_SP))
        is_outer_b: Optional[torch.Tensor] = mvm_b & (role_id == ROLE_OUTER_PI_SP)
        is_builtin_b: Optional[torch.Tensor] = mvm_b & (role_id == ROLE_BUILT_IN_SP)
        is_direct_b: Optional[torch.Tensor] = mvm_b & (role_id == ROLE_DIRECT_ACTUATOR)
    else:
        sp_modeled = drv_modeled = is_outer_b = is_builtin_b = is_direct_b = None

    eff_loss_t = torch.zeros((n_steps, n), dtype=torch.float64, device=sim_dev)
    eff_out_t = torch.zeros((n_steps, n), dtype=torch.float64, device=sim_dev)
    stopped_t = torch.zeros((n_steps, n), dtype=torch.bool, device=sim_dev)
    tripped_t = torch.zeros((n_steps, n), dtype=torch.bool, device=sim_dev)
    cmd_tv_t = torch.zeros((n_steps, n), dtype=torch.float64, device=sim_dev)

    z_pos_t = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=sim_dev)
    a_pre_t = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=sim_dev)
    a_post_t = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=sim_dev)
    alive_writable_t = torch.zeros((n_steps, n, nmv), dtype=torch.bool, device=sim_dev)

    stopped_run = (st.fail | st.tripped).to(device=sim_dev, dtype=torch.bool).clone()
    tripped_run = st.tripped.to(device=sim_dev, dtype=torch.bool).clone()

    with _capture_policy_pre_clip_mu(ctl.policy) as mu_holder:
        for k in range(n_steps):
            obs = observe(batch, st, k, units=units, unpaired=eff_unpaired, obs_version=obs_version)
            alive_pre = ~stopped_run

            mu_holder[0] = None
            raw_a = ctl.act(obs)
            a = _normalize_action(raw_a, n, nmv, sim_dev, batch.dtype)

            # Capture exact pre-clip intent (raw neural mu masked by write authority) & post-clip move
            mu_raw = mu_holder[0]
            if mu_raw is not None:
                a_pre_raw = torch.nan_to_num(
                    mu_raw.to(device=sim_dev, dtype=torch.float64),
                    nan=0.0,
                    posinf=1.0,
                    neginf=-1.0,
                ).clamp(-1.0, 1.0)
                if a_pre_raw.ndim == 1:
                    a_pre_raw = a_pre_raw.unsqueeze(0)
            else:
                a_pre_raw = torch.nan_to_num(
                    a.to(device=sim_dev, dtype=torch.float64),
                    nan=0.0,
                    posinf=1.0,
                    neginf=-1.0,
                ).clamp(-1.0, 1.0)

            write_auth_mask, a_post_k = compute_public_write_auth_and_clip(
                obs,
                a_pre_raw,
                device=sim_dev,
                unbatched=False,
            )
            a_pre_auth = a_pre_raw * write_auth_mask.to(torch.float64)

            z_pos_t[k] = compute_obs_mv_normalized_pos(obs, sim_dev)
            a_pre_t[k] = a_pre_auth
            a_post_t[k] = a_post_k.to(torch.float64)
            alive_writable_t[k] = alive_pre[:, None] & write_auth_mask

            u_before = st.u.to(device=sim_dev, dtype=torch.float64)
            if is_wired and st.wiring_state is not None:
                sp_before: Optional[torch.Tensor] = st.wiring_state.effective_sp.to(device=sim_dev, dtype=torch.float64)
                drv_before: Optional[torch.Tensor] = st.wiring_state.drive_cmd.to(device=sim_dev, dtype=torch.float64)
            else:
                sp_before = drv_before = None

            bad_action = ~torch.isfinite(a).all(dim=-1)
            st, out = step(batch, st, a, k, guard_mode="adaptive", calm=calm, unpermute=True)

            fail_k = bad_action | out.fail | (~torch.isfinite(out.loss))
            trip_k = out.trip
            stopped_run = stopped_run | fail_k | trip_k
            tripped_run = tripped_run | trip_k
            stopped_t[k] = stopped_run
            tripped_t[k] = tripped_run

            loss64 = out.loss.to(device=sim_dev, dtype=torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
            eff_loss_t[k] = torch.where(stopped_run, torch.full_like(loss64, L_FAIL), loss64)
            out_cnt_k = out.outside.to(device=sim_dev, dtype=torch.float64).sum(dim=-1)
            eff_out_t[k] = torch.where(stopped_run, active_rows, out_cnt_k)

            alive_f = (~stopped_run).to(torch.float64)
            cmd_tv_t[k] = _compute_step_cmd_tv(
                batch=batch,
                st_after=st,
                u_before=u_before,
                sp_before=sp_before,
                drv_before=drv_before,
                alive_f=alive_f,
                mvm_b=mvm_b,
                active_mvs_per_unit=active_mvs_per_unit,
                slew_b=slew_b,
                sp_modeled=sp_modeled,
                drv_modeled=drv_modeled,
                is_outer_b=is_outer_b,
                is_builtin_b=is_builtin_b,
                is_direct_b=is_direct_b,
            )

    return _summarize_rollout_traces(
        mode="student_pure_neural",
        batch=batch,
        steps=n_steps,
        units=units,
        unpaired=eff_unpaired,
        eff_loss_t=eff_loss_t,
        eff_out_t=eff_out_t,
        stopped_t=stopped_t,
        tripped_t=tripped_t,
        cmd_tv_t=cmd_tv_t,
        active_rows=active_rows,
        z_pos_t=z_pos_t,
        a_pre_t=a_pre_t,
        a_post_t=a_post_t,
        alive_writable_t=alive_writable_t,
        elapsed_s=time.perf_counter() - t0,
        extra={
            "privileged": False,
            "controller_class": type(ctl).__name__,
            "search_used": False,
            "critic_used": False,
        },
    )


# ==============================================================================
# Mode 2: Causal Real-Hflash Search-Augmented Policy (`eval_search_augmented`)
# ==============================================================================
@torch.no_grad()
def eval_search_augmented(
    policy: M5Policy,
    batch: ProcessBatch,
    *,
    critic: Optional[Any] = None,
    steps: int = DEFAULT_STEPS,
    search_cfg: Optional[FlywheelSearchEvalConfig] = None,
    search_candidates: int = 16,
    search_horizon: int = 48,
    search_stride: int = 4,
    macro_len: Optional[int] = None,
    n_belief_worlds: Optional[int] = None,
    use_elite_macro: bool = True,
    units: Literal["physical", "normalized"] = "physical",
    unpaired: Optional[bool] = None,
    obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
    device: Optional[Union[str, torch.device]] = None,
    calm: bool = False,
    seed: int = 202605,
) -> dict[str, Any]:
    """Evaluate closed-loop causal real-Hflash search-augmented policy on the exact same `ProcessBatch`.

    Strict causal zero-future-leakage guarantees:
      - Every fork call receives `batch.freeze_at(k)` (ALL future setpoints, ramps, faults, caps,
        and auth events stripped) and cloned `SimState` / `ObsV2State` / `M5State`.
      - `resample_future_disturbances=True` is ALWAYS enforced in `SearchConfig`.
      - Blind/unpaired suites (`unpaired=True`) ALWAYS run POMDP belief-set worlds (`n_belief_worlds >= 2`).
    """
    t0 = time.perf_counter()
    n_steps = int(steps)
    if n_steps < 4:
        raise ValueError(f"steps must be >= 4, got {n_steps}")

    search_cfg_cls, search_fn = _resolve_search_primitives()

    if search_cfg is not None:
        eff_cand = int(search_cfg.search_candidates)
        eff_horizon = int(search_cfg.search_horizon)
        eff_stride = int(search_cfg.search_stride)
        eff_macro_len = int(search_cfg.macro_len) if search_cfg.macro_len is not None else eff_stride
        eff_use_macro = bool(search_cfg.use_elite_macro)
        eff_seed = int(search_cfg.seed)
        eff_extra = dict(search_cfg.extra_search_kwargs)
        bw_paired = int(search_cfg.n_belief_worlds_paired)
        bw_blind = int(search_cfg.n_belief_worlds_blind)
    else:
        eff_cand = int(search_candidates)
        eff_horizon = int(search_horizon)
        eff_stride = int(search_stride)
        eff_macro_len = int(macro_len) if macro_len is not None else eff_stride
        eff_use_macro = bool(use_elite_macro)
        eff_seed = int(seed)
        eff_extra = {}
        bw_paired = 1
        bw_blind = 2

    if eff_cand < 1 or eff_horizon < 1 or eff_stride < 1 or eff_macro_len < 1:
        raise ValueError(
            f"Invalid search parameters: candidates={eff_cand}, horizon={eff_horizon}, "
            f"stride={eff_stride}, macro_len={eff_macro_len}"
        )

    eff_unpaired = bool(batch.meta.get("unpaired", False)) if unpaired is None else bool(unpaired)
    if n_belief_worlds is not None:
        eff_belief_worlds = max(2, int(n_belief_worlds)) if eff_unpaired else max(1, int(n_belief_worlds))
    else:
        eff_belief_worlds = max(2, bw_blind) if eff_unpaired else max(1, bw_paired)

    ctl_dev = torch.device(device) if device is not None else next(policy.parameters()).device
    policy_eval = policy.to(ctl_dev).eval()
    if critic is not None and hasattr(critic, "to"):
        critic = critic.to(ctl_dev)
        if hasattr(critic, "eval"):
            critic.eval()

    sim_dev = batch.device
    n, nmv = int(batch.n), int(batch.nmv)

    st: SimState = reset(batch, calm=calm)
    obs_state: Optional[ObsV2State] = None
    # Line A's `search_at_fork` internally observes in `units="normalized"`; keep a lockstep
    # normalized `ObsV2State` when `units == "physical"` so fork ticks never suffer unit-frame spikes!
    obs_state_norm: Optional[ObsV2State] = None
    m5_state: Optional[M5State] = None
    prev_req: Optional[torch.Tensor] = None

    mvm_b = (batch.c["mvm"] > 0).to(sim_dev)
    active_mvs_per_unit = mvm_b.to(torch.float64).sum(dim=-1).clamp_min(1.0)
    slew_b = batch.c["slew"].to(device=sim_dev, dtype=torch.float64).clamp_min(1e-12)
    active_rows = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).to(device=sim_dev, dtype=torch.float64)

    is_wired = batch.wiring_spec is not None
    if is_wired:
        assert batch.wiring_spec is not None
        role_id = batch.wiring_spec.role_id.to(sim_dev)
        sp_modeled: Optional[torch.Tensor] = mvm_b & ((role_id == ROLE_OUTER_PI_SP) | (role_id == ROLE_BUILT_IN_SP))
        drv_modeled: Optional[torch.Tensor] = mvm_b & ((role_id == ROLE_DIRECT_ACTUATOR) | (role_id == ROLE_OUTER_PI_SP))
        is_outer_b: Optional[torch.Tensor] = mvm_b & (role_id == ROLE_OUTER_PI_SP)
        is_builtin_b: Optional[torch.Tensor] = mvm_b & (role_id == ROLE_BUILT_IN_SP)
        is_direct_b: Optional[torch.Tensor] = mvm_b & (role_id == ROLE_DIRECT_ACTUATOR)
    else:
        sp_modeled = drv_modeled = is_outer_b = is_builtin_b = is_direct_b = None

    eff_loss_t = torch.zeros((n_steps, n), dtype=torch.float64, device=sim_dev)
    eff_out_t = torch.zeros((n_steps, n), dtype=torch.float64, device=sim_dev)
    stopped_t = torch.zeros((n_steps, n), dtype=torch.bool, device=sim_dev)
    tripped_t = torch.zeros((n_steps, n), dtype=torch.bool, device=sim_dev)
    cmd_tv_t = torch.zeros((n_steps, n), dtype=torch.float64, device=sim_dev)

    z_pos_t = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=sim_dev)
    a_pre_t = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=sim_dev)
    a_post_t = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=sim_dev)
    alive_writable_t = torch.zeros((n_steps, n, nmv), dtype=torch.bool, device=sim_dev)

    stopped_run = (st.fail | st.tripped).to(device=sim_dev, dtype=torch.bool).clone()
    tripped_run = st.tripped.to(device=sim_dev, dtype=torch.bool).clone()

    active_macro: Optional[torch.Tensor] = None  # (B, L, M) on sim_dev float64
    macro_start_tick: int = -1

    # Search fork telemetry accumulators (alive units only)
    n_fork_calls = 0
    gain_vals: list[float] = []
    entropy_vals: list[float] = []
    orig_q_vals: list[float] = []
    best_q_vals: list[float] = []
    cand_surv_vals: list[float] = []

    for k in range(n_steps):
        obs = observe(batch, st, k, units=units, unpaired=eff_unpaired, obs_version=obs_version)
        alive_pre = ~stopped_run
        any_alive = bool(alive_pre.any().item())

        # Encode causal student observation & step recurrent state so M5State stays synchronized
        obs_step, next_obs_state = build_obs_v2_from_public_obs(
            obs,
            mv_req=prev_req,
            state=obs_state,
            units=units,
            device=ctl_dev,
        )
        if units == "physical":
            obs_norm = observe(batch, st, k, units="normalized", unpaired=eff_unpaired, obs_version=obs_version)
            _, next_obs_state_norm = build_obs_v2_from_public_obs(
                obs_norm,
                mv_req=prev_req,
                state=obs_state_norm,
                units="normalized",
                device=ctl_dev,
            )
            obs_state_for_fork = obs_state_norm.clone() if obs_state_norm is not None else None
        else:
            next_obs_state_norm = next_obs_state
            obs_state_for_fork = obs_state.clone() if obs_state is not None else None

        prior_t = build_prior_v2_from_public_obs(
            obs,
            is_paired=not eff_unpaired,
            device=ctl_dev,
            unbatched=False,
        )
        dt_t = _extract_dt_1d(obs, n, ctl_dev)
        mu_student, _log_std, next_m5_state = policy_eval.step_act(obs_step, prior_t, dt_t, m5_state)
        mu_student_f64 = torch.nan_to_num(
            mu_student.to(device=sim_dev, dtype=torch.float64),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp(-1.0, 1.0)

        a_pre_raw: torch.Tensor
        if not any_alive:
            a_pre_raw = torch.zeros((n, nmv), device=sim_dev, dtype=torch.float64)
            active_macro = None
        elif k % eff_stride == 0:
            # Strict causal zero-future-leakage fork search: freeze_at(k) + resample_future_disturbances=True
            frozen_batch = batch.freeze_at(k)
            st_fork = st.clone()
            m5_state_fork = m5_state.clone() if m5_state is not None else None
            prev_req_fork = prev_req.clone() if prev_req is not None else None

            elite_prev_arg: Optional[torch.Tensor] = None
            if active_macro is not None and active_macro.ndim == 3 and int(active_macro.shape[1]) == eff_macro_len:
                shift = min(eff_stride, eff_macro_len)
                if shift < eff_macro_len:
                    rem = active_macro[:, shift:, :]
                    pad = torch.zeros((n, shift, nmv), device=active_macro.device, dtype=active_macro.dtype)
                    elite_prev_arg = torch.cat((rem, pad), dim=1).to(device=ctl_dev, dtype=torch.float32)

            fork_seed = int(eff_seed + 1009 * k)
            eff_bootstrap_w = 1.0 if critic is not None else 0.0
            line_a_cfg = _build_line_a_search_config(
                search_cfg_cls,
                search_candidates=eff_cand,
                search_horizon=eff_horizon,
                macro_len=eff_macro_len,
                n_belief_worlds=eff_belief_worlds,
                resample_future_disturbances=True,
                bootstrap_weight=eff_bootstrap_w,
                units=units,
                unpaired=eff_unpaired,
                calm=calm,
                seed=fork_seed,
                extra_kwargs=eff_extra,
            )
            res = _invoke_search_at_fork(
                search_fn,
                policy=policy_eval,
                frozen_batch=frozen_batch,
                sim_state=st_fork,
                obs=obs,
                obs_state=obs_state_for_fork,
                m5_state=m5_state_fork,
                prev_req=prev_req_fork,
                prior=prior_t,
                dt=dt_t,
                tick=k,
                search_cfg=line_a_cfg,
                critic=critic,
                elite_macro_prev=elite_prev_arg,
                units=units,
                unpaired=eff_unpaired,
                calm=calm,
                device=ctl_dev,
                seed=fork_seed,
            )
            n_fork_calls += 1

            best_a = res.best_action
            a_pre_raw = torch.nan_to_num(
                best_a.to(device=sim_dev, dtype=torch.float64),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            ).clamp(-1.0, 1.0)
            if a_pre_raw.ndim == 1:
                a_pre_raw = a_pre_raw.unsqueeze(0)

            macro_raw = getattr(res, "elite_macro", None)
            if eff_use_macro and isinstance(macro_raw, torch.Tensor) and macro_raw.ndim == 3 and macro_raw.shape[1] > 1:
                active_macro = torch.nan_to_num(
                    macro_raw.to(device=sim_dev, dtype=torch.float64),
                    nan=0.0,
                    posinf=1.0,
                    neginf=-1.0,
                ).clamp(-1.0, 1.0)
                macro_start_tick = k
            else:
                active_macro = None
                macro_start_tick = k

            # Accumulate fork telemetry strictly over alive units
            alive_idx = alive_pre.detach().cpu()

            def _collect_1d(tensor_val: Any, dst: list[float]) -> None:
                if not isinstance(tensor_val, torch.Tensor):
                    return
                t_c = tensor_val.detach().cpu().to(dtype=torch.float64).reshape(-1)
                if t_c.numel() == n:
                    for u_i in range(n):
                        if bool(alive_idx[u_i].item()):
                            fv = float(t_c[u_i].item())
                            if math.isfinite(fv):
                                dst.append(fv)
                elif t_c.numel() > 0:
                    fv = float(t_c.mean().item())
                    if math.isfinite(fv):
                        dst.append(fv)

            _collect_1d(getattr(res, "improvement_over_orig", None), gain_vals)
            _collect_1d(getattr(res, "belief_entropy", None), entropy_vals)
            _collect_1d(getattr(res, "orig_q", None), orig_q_vals)
            _collect_1d(getattr(res, "best_q", None), best_q_vals)

            cs = getattr(res, "cand_survived", None)
            if isinstance(cs, torch.Tensor) and cs.ndim >= 2 and cs.shape[0] == n:
                cs_u = cs.detach().cpu().to(dtype=torch.float64).mean(dim=-1)
                for u_i in range(n):
                    if bool(alive_idx[u_i].item()):
                        fv = float(cs_u[u_i].item())
                        if math.isfinite(fv):
                            cand_surv_vals.append(100.0 * fv)
        else:
            macro_off = k - macro_start_tick
            if eff_use_macro and active_macro is not None and 0 < macro_off < int(active_macro.shape[1]):
                a_pre_raw = active_macro[:, macro_off, :]
            else:
                a_pre_raw = mu_student_f64

        write_auth_mask, a_post_k = compute_public_write_auth_and_clip(
            obs,
            a_pre_raw,
            device=sim_dev,
            unbatched=False,
        )
        a_pre_auth = a_pre_raw * write_auth_mask.to(torch.float64)
        a_exec_f64 = a_post_k.to(torch.float64) if (obs.get("mv_write_auth") is not None) else a_pre_auth
        a = _normalize_action(a_exec_f64, n, nmv, sim_dev, batch.dtype)

        # Record exact #584 boundary push-out & clip metrics
        z_pos_t[k] = compute_obs_mv_normalized_pos(obs, sim_dev)
        a_pre_t[k] = a_pre_auth
        a_post_t[k] = a_post_k.to(torch.float64)
        alive_writable_t[k] = alive_pre[:, None] & write_auth_mask

        # Advance policy causal states using the ACTUAL issued clipped action
        obs_state = next_obs_state.detach()
        obs_state_norm = next_obs_state_norm.detach()
        m5_state = next_m5_state.detach()
        prev_req = a_post_k.to(device=ctl_dev, dtype=torch.float32).detach().clone()

        u_before = st.u.to(device=sim_dev, dtype=torch.float64)
        if is_wired and st.wiring_state is not None:
            sp_before = st.wiring_state.effective_sp.to(device=sim_dev, dtype=torch.float64)
            drv_before = st.wiring_state.drive_cmd.to(device=sim_dev, dtype=torch.float64)
        else:
            sp_before = drv_before = None

        bad_action = ~torch.isfinite(a).all(dim=-1)
        st, out = step(batch, st, a, k, guard_mode="adaptive", calm=calm, unpermute=True)

        fail_k = bad_action | out.fail | (~torch.isfinite(out.loss))
        trip_k = out.trip
        stopped_run = stopped_run | fail_k | trip_k
        tripped_run = tripped_run | trip_k
        stopped_t[k] = stopped_run
        tripped_t[k] = tripped_run

        loss64 = out.loss.to(device=sim_dev, dtype=torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        eff_loss_t[k] = torch.where(stopped_run, torch.full_like(loss64, L_FAIL), loss64)
        out_cnt_k = out.outside.to(device=sim_dev, dtype=torch.float64).sum(dim=-1)
        eff_out_t[k] = torch.where(stopped_run, active_rows, out_cnt_k)

        alive_f = (~stopped_run).to(torch.float64)
        cmd_tv_t[k] = _compute_step_cmd_tv(
            batch=batch,
            st_after=st,
            u_before=u_before,
            sp_before=sp_before,
            drv_before=drv_before,
            alive_f=alive_f,
            mvm_b=mvm_b,
            active_mvs_per_unit=active_mvs_per_unit,
            slew_b=slew_b,
            sp_modeled=sp_modeled,
            drv_modeled=drv_modeled,
            is_outer_b=is_outer_b,
            is_builtin_b=is_builtin_b,
            is_direct_b=is_direct_b,
        )

    return _summarize_rollout_traces(
        mode="search_augmented",
        batch=batch,
        steps=n_steps,
        units=units,
        unpaired=eff_unpaired,
        eff_loss_t=eff_loss_t,
        eff_out_t=eff_out_t,
        stopped_t=stopped_t,
        tripped_t=tripped_t,
        cmd_tv_t=cmd_tv_t,
        active_rows=active_rows,
        z_pos_t=z_pos_t,
        a_pre_t=a_pre_t,
        a_post_t=a_post_t,
        alive_writable_t=alive_writable_t,
        elapsed_s=time.perf_counter() - t0,
        extra={
            "search_used": True,
            "critic_used": critic is not None,
            "causal_frozen_verified": True,
            "resample_future_disturbances": True,
            "search_candidates": int(eff_cand),
            "search_horizon": int(eff_horizon),
            "search_stride": int(eff_stride),
            "macro_len": int(eff_macro_len),
            "n_belief_worlds": int(eff_belief_worlds),
            "n_fork_calls": int(n_fork_calls),
            "n_alive_fork_unit_ticks": int(len(gain_vals)),
            "mean_search_gain_per_fork": _clean_float(_mean_finite(gain_vals)),
            "mean_belief_entropy": _clean_float(_mean_finite(entropy_vals)),
            "mean_orig_q": _clean_float(_mean_finite(orig_q_vals)),
            "mean_best_q": _clean_float(_mean_finite(best_q_vals)),
            "mean_cand_survival_rate_pct": _clean_float(_mean_finite(cand_surv_vals)),
        },
    )


# ==============================================================================
# Exact Three-Metric Flywheel Verdict Calculator
# ==============================================================================
def _aggregate_suite_mode_metrics(suite_mode_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Equal-weight aggregate across DEV suites for one mode (`student` or `search`)."""
    keys = (
        "mean_loss",
        "in_band_pct",
        "safe_rate_pct",
        "cmd_tv",
        "boundary_push_out_rate_pct",
        "boundary_push_out_rate_full_pct",
        "boundary_push_out_rate_384_720_pct",
        "pre_clip_mean_abs",
        "post_clip_mean_abs",
        "clip_eat_frac_pct",
        "mean_search_gain_per_fork",
        "mean_belief_entropy",
        "mean_orig_q",
        "mean_best_q",
        "mean_cand_survival_rate_pct",
    )
    out: dict[str, Any] = {"n_suites": len(suite_mode_dicts)}
    for k in keys:
        vals = [d.get(k) for d in suite_mode_dicts if k in d and d.get(k) is not None]
        if vals:
            out[k] = _clean_float(_mean_finite(vals))
    return out


def _extract_round_summary(round_report: Mapping[str, Any], idx: int) -> dict[str, Any]:
    """Normalize either a full multi-suite round report or a concise synthetic round dict."""
    label = str(round_report.get("label") or round_report.get("name") or f"r{idx}")
    ckpt_step = round_report.get("checkpoint_step")
    suites_map = round_report.get("suites")

    agg = round_report.get("aggregate")
    if isinstance(agg, Mapping) and "student" in agg and "search" in agg:
        st_m = dict(agg["student"])
        se_m = dict(agg["search"])
    elif "student" in round_report and "search" in round_report:
        st_m = dict(round_report["student"])
        se_m = dict(round_report["search"])
    elif isinstance(suites_map, Mapping) and suites_map:
        st_m = _aggregate_suite_mode_metrics([v["student"] for v in suites_map.values() if "student" in v])
        se_m = _aggregate_suite_mode_metrics([v["search"] for v in suites_map.values() if "search" in v])
    else:
        raise ValueError(
            f"Round report {idx} ({label!r}) must contain 'aggregate.student'/'aggregate.search', "
            "'student'/'search', or 'suites'"
        )

    if st_m.get("mean_loss") is None or se_m.get("mean_loss") is None:
        raise ValueError(f"Round report {idx} ({label!r}) is missing finite student/search 'mean_loss'")

    ref_suite_used = "aggregate"
    ref_student_loss = float(st_m["mean_loss"])
    ref_search_loss = float(se_m["mean_loss"])
    if isinstance(suites_map, Mapping) and PRIMARY_REF_SUITE in suites_map:
        prim = suites_map[PRIMARY_REF_SUITE]
        if (
            isinstance(prim, Mapping)
            and isinstance(prim.get("student"), Mapping)
            and isinstance(prim.get("search"), Mapping)
            and prim["student"].get("mean_loss") is not None
            and prim["search"].get("mean_loss") is not None
        ):
            ref_suite_used = PRIMARY_REF_SUITE
            ref_student_loss = float(prim["student"]["mean_loss"])
            ref_search_loss = float(prim["search"]["mean_loss"])

    return {
        "round_idx": idx,
        "label": label,
        "checkpoint_step": ckpt_step,
        "student": st_m,
        "search": se_m,
        "ref_suite": ref_suite_used,
        "ref_student_loss": ref_student_loss,
        "ref_search_loss": ref_search_loss,
    }


def _resolve_ref_value(
    ref: Optional[Union[float, Mapping[str, float]]],
    *,
    default_linear_12x5: float,
    suite_name: str,
) -> float:
    if ref is None:
        return float(default_linear_12x5)
    if isinstance(ref, Mapping):
        if suite_name in ref and ref[suite_name] is not None:
            return float(ref[suite_name])
        if PRIMARY_REF_SUITE in ref and ref[PRIMARY_REF_SUITE] is not None:
            return float(ref[PRIMARY_REF_SUITE])
        vals = [float(v) for v in ref.values() if v is not None and math.isfinite(float(v))]
        return (sum(vals) / float(len(vals))) if vals else float(default_linear_12x5)
    return float(ref)


def compute_flywheel_verdict(
    round_reports: Sequence[Mapping[str, Any]],
    hold_ref: Optional[Union[float, Mapping[str, float]]] = None,
    omniplan_ref: Optional[Union[float, Mapping[str, float]]] = None,
    *,
    min_retention_ratio: float = DEFAULT_MIN_RETENTION_RATIO,
    max_boundary_push_out_pct: float = DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT,
) -> dict[str, Any]:
    """Compute the exact Phase-1 Three-Metric Flywheel Gate verdict across rounds `r0 .. r_last`.

    Args:
        round_reports: Ordered sequence of per-round evaluation dicts (`r0, r1, ..., r_last`).
        hold_ref: Optional Hold baseline loss (scalar or `{suite: loss}`; default `63.45` on `dev-linear-12x5`).
        omniplan_ref: Optional `AIO M.2.30M.OmniPlan` baseline loss (default `44.77` on `dev-linear-12x5`).
        min_retention_ratio: Minimum distillation retention ratio (default `0.20`, i.e., `20%`).
        max_boundary_push_out_pct: Maximum permitted final-student boundary push-out rate % (default `15.0%`).
    """
    if not round_reports:
        raise ValueError("round_reports must contain at least one round")

    rounds = [_extract_round_summary(r, i) for i, r in enumerate(round_reports)]
    n_rounds = len(rounds)

    # ------------------------------------------------------------------
    # Metric 1: search_gain (per round k)
    # ------------------------------------------------------------------
    per_round_metrics: list[dict[str, Any]] = []
    m1_fail_reasons: list[str] = []

    for rd in rounds:
        st_m = rd["student"]
        se_m = rd["search"]
        s_loss = float(st_m["mean_loss"])
        q_loss = float(se_m["mean_loss"])
        search_delta = q_loss - s_loss
        search_gain_abs = s_loss - q_loss
        search_gain_pct = 100.0 * search_gain_abs / max(s_loss, 1e-6)

        st_safe = _clean_float(st_m.get("safe_rate_pct"))
        se_safe = _clean_float(se_m.get("safe_rate_pct"))
        if st_safe is not None and se_safe is not None:
            safe_delta: Optional[float] = se_safe - st_safe
            safe_preserved = safe_delta >= -1e-6
        else:
            safe_delta = None
            safe_preserved = True

        loss_reduced = search_delta < -1e-9
        round_m1_pass = bool(loss_reduced and safe_preserved)
        if not loss_reduced:
            m1_fail_reasons.append(
                f"round {rd['label']}: search did not strictly reduce loss "
                f"(search={q_loss:.4f} vs student={s_loss:.4f})"
            )
        if not safe_preserved:
            m1_fail_reasons.append(
                f"round {rd['label']}: search reduced safe_rate_pct "
                f"(search={se_safe:.2f}% vs student={st_safe:.2f}%)"
            )

        ref_suite = rd["ref_suite"]
        h_ref_val = _resolve_ref_value(hold_ref, default_linear_12x5=DEFAULT_HOLD_REF_LINEAR_12X5, suite_name=ref_suite)
        o_ref_val = _resolve_ref_value(
            omniplan_ref, default_linear_12x5=DEFAULT_OMNIPLAN_REF_LINEAR_12X5, suite_name=ref_suite
        )
        ref_st_loss = float(rd["ref_student_loss"])
        ref_se_loss = float(rd["ref_search_loss"])

        st_po_full = _clean_float(st_m.get("boundary_push_out_rate_pct"))
        st_po_late = _clean_float(st_m.get("boundary_push_out_rate_384_720_pct"))
        se_po_full = _clean_float(se_m.get("boundary_push_out_rate_pct"))
        se_po_late = _clean_float(se_m.get("boundary_push_out_rate_384_720_pct"))

        per_round_metrics.append(
            {
                "round_idx": rd["round_idx"],
                "label": rd["label"],
                "checkpoint_step": rd["checkpoint_step"],
                "student_loss": _clean_float(s_loss),
                "search_loss": _clean_float(q_loss),
                "search_delta": _clean_float(search_delta),
                "search_gain_abs": _clean_float(search_gain_abs),
                "search_gain_pct": _clean_float(search_gain_pct),
                "student_in_band_pct": _clean_float(st_m.get("in_band_pct")),
                "search_in_band_pct": _clean_float(se_m.get("in_band_pct")),
                "student_safe_rate_pct": st_safe,
                "search_safe_rate_pct": se_safe,
                "safe_delta_pct": _clean_float(safe_delta),
                "student_cmd_tv": _clean_float(st_m.get("cmd_tv")),
                "search_cmd_tv": _clean_float(se_m.get("cmd_tv")),
                "student_boundary_push_out_rate_pct": st_po_full,
                "student_boundary_push_out_rate_384_720_pct": st_po_late,
                "search_boundary_push_out_rate_pct": se_po_full,
                "search_boundary_push_out_rate_384_720_pct": se_po_late,
                "student_pre_clip_mean_abs": _clean_float(st_m.get("pre_clip_mean_abs")),
                "student_post_clip_mean_abs": _clean_float(st_m.get("post_clip_mean_abs")),
                "student_clip_eat_frac_pct": _clean_float(st_m.get("clip_eat_frac_pct")),
                "mean_search_gain_per_fork": _clean_float(se_m.get("mean_search_gain_per_fork")),
                "mean_belief_entropy": _clean_float(se_m.get("mean_belief_entropy")),
                "metric1_round_pass": round_m1_pass,
                "vs_references": {
                    "ref_suite": ref_suite,
                    "hold_ref": _clean_float(h_ref_val),
                    "omniplan_ref": _clean_float(o_ref_val),
                    "student_loss_ref_suite": _clean_float(ref_st_loss),
                    "search_loss_ref_suite": _clean_float(ref_se_loss),
                    "student_vs_hold_delta": _clean_float(ref_st_loss - h_ref_val),
                    "student_vs_hold_gain_pct": _clean_float(100.0 * (h_ref_val - ref_st_loss) / max(h_ref_val, 1e-6)),
                    "search_vs_hold_delta": _clean_float(ref_se_loss - h_ref_val),
                    "student_vs_omniplan_delta": _clean_float(ref_st_loss - o_ref_val),
                    "student_vs_omniplan_gain_pct": _clean_float(
                        100.0 * (o_ref_val - ref_st_loss) / max(o_ref_val, 1e-6)
                    ),
                    "search_vs_omniplan_delta": _clean_float(ref_se_loss - o_ref_val),
                    "student_beats_hold": bool(ref_st_loss < h_ref_val),
                    "search_beats_hold": bool(ref_se_loss < h_ref_val),
                    "student_beats_omniplan": bool(ref_st_loss < o_ref_val),
                    "search_beats_omniplan": bool(ref_se_loss < o_ref_val),
                },
            }
        )

    m1_rounds_passed = sum(1 for r in per_round_metrics if r["metric1_round_pass"])
    metric1_pass = bool(n_rounds >= 1 and m1_rounds_passed == n_rounds)

    # ------------------------------------------------------------------
    # Metric 2: distill_retention (per transition k -> k+1)
    # ------------------------------------------------------------------
    transitions: list[dict[str, Any]] = []
    valid_retentions: list[float] = []
    m2_fail_reasons: list[str] = []

    if n_rounds < 2:
        m2_fail_reasons.append("requires at least 2 checkpoints/rounds to measure distillation retention")
        metric2_pass = False
        overall_student_delta: Optional[float] = None
        mean_retention_ratio: Optional[float] = None
        min_retention_observed: Optional[float] = None
    else:
        for k in range(n_rounds - 1):
            rk = per_round_metrics[k]
            rn = per_round_metrics[k + 1]
            st_k = float(rk["student_loss"])
            se_k = float(rk["search_loss"])
            st_n = float(rn["student_loss"])
            se_n = float(rn["search_loss"])

            student_delta = st_k - st_n
            search_delta_transition = se_k - se_n
            search_gap_k = st_k - se_k
            search_gap_positive = search_gap_k > 1e-9
            retention_ratio = student_delta / max(search_gap_k, 1e-6)
            if search_gap_positive:
                valid_retentions.append(retention_ratio)

            trans_pass = bool(
                search_gap_positive
                and student_delta > 0.0
                and retention_ratio >= float(min_retention_ratio)
            )
            transitions.append(
                {
                    "from_idx": k,
                    "to_idx": k + 1,
                    "from_label": rk["label"],
                    "to_label": rn["label"],
                    "student_loss_from": _clean_float(st_k),
                    "student_loss_to": _clean_float(st_n),
                    "student_delta": _clean_float(student_delta),
                    "search_loss_from": _clean_float(se_k),
                    "search_loss_to": _clean_float(se_n),
                    "search_delta_across_rounds": _clean_float(search_delta_transition),
                    "search_gap_from": _clean_float(search_gap_k),
                    "retention_ratio": _clean_float(retention_ratio),
                    "retention_pct": _clean_float(100.0 * retention_ratio),
                    "search_gap_positive": search_gap_positive,
                    "transition_retention_pass": trans_pass,
                }
            )

        overall_student_delta = float(per_round_metrics[0]["student_loss"]) - float(per_round_metrics[-1]["student_loss"])
        mean_retention_ratio = _mean_finite(valid_retentions)
        min_retention_observed = min(valid_retentions) if valid_retentions else None
        min_student_delta = min(float(t["student_delta"]) for t in transitions)
        n_pos_student = sum(1 for t in transitions if float(t["student_delta"]) > 0.0)

        if not valid_retentions:
            m2_fail_reasons.append("no transition had positive search gap loss(pi_k) - loss(Search(pi_k)) > 0")
        if overall_student_delta <= 0.0:
            m2_fail_reasons.append(
                f"pure-neural student did not reduce loss from r0 to r_last (student_delta={overall_student_delta:.4f})"
            )
        if mean_retention_ratio is None or mean_retention_ratio < float(min_retention_ratio):
            m2_fail_reasons.append(
                f"mean retention ratio {0.0 if mean_retention_ratio is None else 100.0 * mean_retention_ratio:.1f}% "
                f"< required {100.0 * float(min_retention_ratio):.1f}%"
            )
        if min_student_delta < -1e-6:
            m2_fail_reasons.append(
                f"pure-neural student regressed on a transition (min student_delta={min_student_delta:.4f})"
            )
        if n_pos_student == 0:
            m2_fail_reasons.append("no transition achieved positive pure-neural student improvement (student_delta > 0)")

        metric2_pass = bool(
            len(valid_retentions) > 0
            and overall_student_delta > 0.0
            and mean_retention_ratio is not None
            and mean_retention_ratio >= float(min_retention_ratio)
            and min_student_delta >= -1e-6
            and n_pos_student >= 1
        )

    # ------------------------------------------------------------------
    # Metric 3: compounding_progress (overall r0 -> r_last + trend + boundary)
    # ------------------------------------------------------------------
    m3_fail_reasons: list[str] = []
    if n_rounds < 2:
        student_compounding = False
        search_compounding = False
        student_monotonic = False
        search_monotonic = False
        student_not_stalled = False
        boundary_controlled = False
        last_po_full: Optional[float] = per_round_metrics[-1]["student_boundary_push_out_rate_pct"]
        last_po_late: Optional[float] = per_round_metrics[-1]["student_boundary_push_out_rate_384_720_pct"]
        m3_fail_reasons.append("requires at least 2 checkpoints/rounds to verify compounding progress")
        metric3_pass = False
    else:
        st_losses = [float(r["student_loss"]) for r in per_round_metrics]
        se_losses = [float(r["search_loss"]) for r in per_round_metrics]

        student_overall_improved = st_losses[-1] < st_losses[0] - 1e-9
        search_overall_improved = se_losses[-1] < se_losses[0] - 1e-9
        student_monotonic = all(st_losses[k + 1] < st_losses[k] - 1e-9 for k in range(n_rounds - 1))
        search_monotonic = all(se_losses[k + 1] < se_losses[k] - 1e-9 for k in range(n_rounds - 1))
        # Ensure student did not improve once and then stall on the final transition
        student_not_stalled = st_losses[-1] < st_losses[-2] - 1e-9
        student_compounding = bool(student_overall_improved and student_not_stalled)
        search_compounding = bool(search_overall_improved)

        last_po_full = per_round_metrics[-1]["student_boundary_push_out_rate_pct"]
        last_po_late = per_round_metrics[-1]["student_boundary_push_out_rate_384_720_pct"]
        po_full_ok = (last_po_full is None) or (float(last_po_full) < float(max_boundary_push_out_pct))
        po_late_ok = (last_po_late is None) or (float(last_po_late) < float(max_boundary_push_out_pct))
        boundary_controlled = bool(po_full_ok and po_late_ok)

        if not student_overall_improved:
            m3_fail_reasons.append(
                f"student did not improve overall from r0 ({st_losses[0]:.4f}) to r_last ({st_losses[-1]:.4f})"
            )
        elif not student_not_stalled:
            m3_fail_reasons.append(
                f"student stalled on final transition ({st_losses[-2]:.4f} -> {st_losses[-1]:.4f})"
            )
        if not search_overall_improved:
            m3_fail_reasons.append(
                f"search did not improve overall from r0 ({se_losses[0]:.4f}) to r_last ({se_losses[-1]:.4f})"
            )
        if not po_full_ok:
            m3_fail_reasons.append(
                f"final student full boundary_push_out_rate_pct={last_po_full:.2f}% >= {max_boundary_push_out_pct:.1f}%"
            )
        if not po_late_ok:
            m3_fail_reasons.append(
                f"final student 384-720 boundary_push_out_rate_pct={last_po_late:.2f}% >= {max_boundary_push_out_pct:.1f}%"
            )

        metric3_pass = bool(student_compounding and search_compounding and boundary_controlled)

    flywheel_pass = bool(metric1_pass and metric2_pass and metric3_pass)

    ref_suite_primary = per_round_metrics[0]["vs_references"]["ref_suite"]
    hold_ref_resolved = _resolve_ref_value(
        hold_ref, default_linear_12x5=DEFAULT_HOLD_REF_LINEAR_12X5, suite_name=ref_suite_primary
    )
    omni_ref_resolved = _resolve_ref_value(
        omniplan_ref, default_linear_12x5=DEFAULT_OMNIPLAN_REF_LINEAR_12X5, suite_name=ref_suite_primary
    )

    verdict: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "flywheel_pass": flywheel_pass,
        "status": "PASS" if flywheel_pass else "FAIL",
        "n_rounds": n_rounds,
        "thresholds": {
            "min_retention_ratio": float(min_retention_ratio),
            "max_boundary_push_out_pct": float(max_boundary_push_out_pct),
        },
        "references": {
            "ref_suite": ref_suite_primary,
            "hold_ref": _clean_float(hold_ref_resolved),
            "omniplan_ref": _clean_float(omni_ref_resolved),
            "hold_label": "Hold",
            "omniplan_label": "AIO M.2.30M.OmniPlan",
        },
        "metric1_search_gain": {
            "pass": metric1_pass,
            "rounds_passed": int(m1_rounds_passed),
            "n_rounds": n_rounds,
            "mean_search_gain_pct": _clean_float(_mean_finite([r["search_gain_pct"] for r in per_round_metrics])),
            "min_search_gain_pct": _clean_float(min(float(r["search_gain_pct"]) for r in per_round_metrics)),
            "mean_search_delta": _clean_float(_mean_finite([r["search_delta"] for r in per_round_metrics])),
            "failure_reasons": m1_fail_reasons,
        },
        "metric2_distill_retention": {
            "pass": metric2_pass,
            "min_retention_ratio_required": float(min_retention_ratio),
            "overall_student_delta": _clean_float(overall_student_delta),
            "mean_retention_ratio": _clean_float(mean_retention_ratio),
            "mean_retention_pct": _clean_float(
                100.0 * mean_retention_ratio if mean_retention_ratio is not None else None
            ),
            "min_retention_ratio": _clean_float(min_retention_observed),
            "transitions_passed": sum(1 for t in transitions if t["transition_retention_pass"]),
            "n_transitions": len(transitions),
            "failure_reasons": m2_fail_reasons,
        },
        "metric3_compounding_progress": {
            "pass": metric3_pass,
            "student_compounding": student_compounding,
            "search_compounding": search_compounding,
            "student_monotonic_improving": student_monotonic,
            "search_monotonic_improving": search_monotonic,
            "student_not_stalled": student_not_stalled,
            "student_overall_delta": _clean_float(
                float(per_round_metrics[0]["student_loss"]) - float(per_round_metrics[-1]["student_loss"])
            ),
            "search_overall_delta": _clean_float(
                float(per_round_metrics[0]["search_loss"]) - float(per_round_metrics[-1]["search_loss"])
            ),
            "boundary_controlled": boundary_controlled,
            "final_student_boundary_push_out_full_pct": last_po_full,
            "final_student_boundary_push_out_384_720_pct": last_po_late,
            "max_boundary_push_out_pct": float(max_boundary_push_out_pct),
            "failure_reasons": m3_fail_reasons,
        },
        "metric1_pass": metric1_pass,
        "metric2_pass": metric2_pass,
        "metric3_pass": metric3_pass,
        "rounds": per_round_metrics,
        "transitions": transitions,
    }
    _ = dumps_strict_json(verdict, indent=0)
    return verdict


# ==============================================================================
# Multi-Round Pure-DEV Flywheel Evaluation Driver
# ==============================================================================
@torch.no_grad()
def evaluate_flywheel_checkpoints(
    checkpoints: Sequence[Union[str, Path, LoadedFlywheelCheckpoint, M5Policy]],
    *,
    suites: Sequence[str] = DEFAULT_FAST_FLYWHEEL_SUITES,
    steps: int = DEFAULT_STEPS,
    n_scale: float = 1.0,
    search_cfg: Optional[FlywheelSearchEvalConfig] = None,
    search_candidates: int = 16,
    search_horizon: int = 48,
    search_stride: int = 4,
    macro_len: Optional[int] = None,
    n_belief_worlds: Optional[int] = None,
    units: Literal["physical", "normalized"] = "physical",
    device: Union[str, torch.device] = "cpu",
    calm: bool = False,
    hold_ref: Optional[Union[float, Mapping[str, float]]] = None,
    omniplan_ref: Optional[Union[float, Mapping[str, float]]] = None,
    min_retention_ratio: float = DEFAULT_MIN_RETENTION_RATIO,
    max_boundary_push_out_pct: float = DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT,
) -> dict[str, Any]:
    """Evaluate a sequence of checkpoints across Pure-DEV suites on IDENTICAL `ProcessBatch`es."""
    if not checkpoints:
        raise ValueError("checkpoints must contain at least one checkpoint")

    # Enforce strict zero frozen-bench peeking at entry
    audit = verify_dev_diag_disjointness()

    suite_list = [str(s).strip() for s in suites if str(s).strip()]
    if not suite_list:
        raise ValueError("suites must contain at least one Pure-DEV suite")
    for sname in suite_list:
        if sname not in DEV_DIAG_SUITES:
            raise KeyError(f"Unknown DEV suite {sname!r}; available: {', '.join(DEV_DIAG_SUITES)}")

    dev_obj = torch.device(device)
    dev_str = dev_obj.type
    if dev_str not in ("cpu", "cuda", "mps"):
        dev_str = "cpu"

    t_all0 = time.perf_counter()

    # Build deterministic Pure-DEV ProcessBatch instances ONCE for exact comparability across
    # both modes (pure-neural student vs causal search-augmented) AND all checkpoints.
    batches: dict[str, ProcessBatch] = {}
    batch_specs: dict[str, dict[str, Any]] = {}
    for sname in suite_list:
        spec = DEV_DIAG_SUITES[sname]
        sim_dev = "cpu" if spec.kind == "mech_train6" else dev_str
        b = build_dev_diag_batch(
            sname,
            n_scale=float(n_scale),
            steps=int(steps),
            device=sim_dev,
        )
        batches[sname] = b
        batch_specs[sname] = {
            "kind": spec.kind,
            "n_units": int(b.n),
            "dims": list(b.dims[:4]),
            "seed": int(spec.seed),
            "unpaired": bool(spec.unpaired),
            "wired": bool(b.wiring_spec is not None),
            "sim_device": sim_dev,
        }

    eff_search_cfg = search_cfg or FlywheelSearchEvalConfig(
        search_candidates=int(search_candidates),
        search_horizon=int(search_horizon),
        search_stride=int(search_stride),
        macro_len=macro_len,
    )

    round_reports: list[dict[str, Any]] = []
    for r_idx, ckpt_in in enumerate(checkpoints):
        loaded = load_flywheel_checkpoint(ckpt_in, device=dev_obj)
        r_t0 = time.perf_counter()
        per_suite: dict[str, dict[str, Any]] = {}
        st_suite_list: list[dict[str, Any]] = []
        se_suite_list: list[dict[str, Any]] = []

        for sname in suite_list:
            spec = DEV_DIAG_SUITES[sname]
            b = batches[sname]
            st_res = eval_student_pure_neural(
                loaded.policy,
                b,
                steps=int(steps),
                units=units,
                unpaired=spec.unpaired,
                device=dev_obj,
                calm=calm,
            )
            se_res = eval_search_augmented(
                loaded.policy,
                b,
                critic=loaded.critic,
                steps=int(steps),
                search_cfg=eff_search_cfg,
                n_belief_worlds=n_belief_worlds,
                units=units,
                unpaired=spec.unpaired,
                device=dev_obj,
                calm=calm,
            )
            per_suite[sname] = {"student": st_res, "search": se_res}
            st_suite_list.append(st_res)
            se_suite_list.append(se_res)

        round_reports.append(
            {
                "round_idx": r_idx,
                "label": loaded.label,
                "checkpoint_step": loaded.meta.get("checkpoint_step"),
                "checkpoint_path": loaded.meta.get("checkpoint_path"),
                "model_name": loaded.meta.get("model_name"),
                "params": loaded.meta.get("params"),
                "has_critic": bool(loaded.meta.get("has_critic", False)),
                "aggregate": {
                    "student": _aggregate_suite_mode_metrics(st_suite_list),
                    "search": _aggregate_suite_mode_metrics(se_suite_list),
                },
                "suites": per_suite,
                "elapsed_s": _clean_float(time.perf_counter() - r_t0),
            }
        )

    verdict = compute_flywheel_verdict(
        round_reports,
        hold_ref=hold_ref,
        omniplan_ref=omniplan_ref,
        min_retention_ratio=min_retention_ratio,
        max_boundary_push_out_pct=max_boundary_push_out_pct,
    )

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "anti_overfit_audit": audit,
        "config": {
            "suites": suite_list,
            "suite_specs": batch_specs,
            "steps": int(steps),
            "n_scale": float(n_scale),
            "units": units,
            "device": str(dev_obj),
            "calm": bool(calm),
            "search_candidates": int(eff_search_cfg.search_candidates),
            "search_horizon": int(eff_search_cfg.search_horizon),
            "search_stride": int(eff_search_cfg.search_stride),
            "macro_len": eff_search_cfg.macro_len,
            "n_belief_worlds_override": n_belief_worlds,
            "resample_future_disturbances": True,
            "min_retention_ratio": float(min_retention_ratio),
            "max_boundary_push_out_pct": float(max_boundary_push_out_pct),
        },
        "rounds": round_reports,
        "verdict": verdict,
        "elapsed_total_s": _clean_float(time.perf_counter() - t_all0),
    }
    report["markdown_table"] = format_flywheel_markdown(report)
    # Enforce strict RFC-8259 JSON compliance (ZERO NaN / Inf)
    _ = dumps_strict_json(report, indent=0)
    return report


# ==============================================================================
# Crisp Markdown & Terminal Verdict Formatters
# ==============================================================================
def _fmt_opt(val: Optional[float], prec: int = 2, suffix: str = "", signed: bool = False) -> str:
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    fmt = f"{{:{'+' if signed else ''}.{prec}f}}"
    return fmt.format(float(val)) + suffix


def format_flywheel_markdown(report_or_verdict: Mapping[str, Any]) -> str:
    """Emit a crisp Markdown verdict report comparing every round vs Hold & AIO M.2.30M.OmniPlan."""
    is_full = "verdict" in report_or_verdict and isinstance(report_or_verdict["verdict"], Mapping)
    verdict: Mapping[str, Any] = report_or_verdict["verdict"] if is_full else report_or_verdict
    rounds_full: Optional[Sequence[Mapping[str, Any]]] = (
        report_or_verdict.get("rounds") if is_full else None
    )

    refs = verdict["references"]
    h_ref = float(refs["hold_ref"])
    o_ref = float(refs["omniplan_ref"])
    ref_suite = str(refs["ref_suite"])

    m1 = verdict["metric1_search_gain"]
    m2 = verdict["metric2_distill_retention"]
    m3 = verdict["metric3_compounding_progress"]

    lines: list[str] = []
    lines.append(f"## AIO M.5 Three-Metric Flywheel Gate — **{verdict['status']}**")
    lines.append("")
    if is_full:
        cfg = report_or_verdict.get("config", {})
        lines.append(
            f"- **Pure-DEV Only**: `pure_dev_only=True`, `frozen_eval_touched=False` | "
            f"**Suites**: `{', '.join(cfg.get('suites', []))}` | "
            f"**Steps**: `{cfg.get('steps')}` | **n_scale**: `{cfg.get('n_scale')}` | "
            f"**Search**: `K={cfg.get('search_candidates')}, H={cfg.get('search_horizon')}, stride={cfg.get('search_stride')}`"
        )
    lines.append(
        f"- **Baselines (`{ref_suite}`)**: `Hold = {h_ref:.2f}` | `AIO M.2.30M.OmniPlan = {o_ref:.2f}`"
    )
    lines.append("")

    # Gate summary table
    lines.append("### Three-Metric Gate Summary")
    lines.append("")
    lines.append("| Gate | Status | Key Telemetry | Details |")
    lines.append("| :--- | :---: | :--- | :--- |")
    lines.append(
        f"| **Metric 1: `search_gain`** | **{'PASS' if m1['pass'] else 'FAIL'}** | "
        f"mean gain `{_fmt_opt(m1['mean_search_gain_pct'], 2, '%', signed=True)}` "
        f"(min `{_fmt_opt(m1['min_search_gain_pct'], 2, '%', signed=True)}`) | "
        f"`{m1['rounds_passed']}/{m1['n_rounds']}` rounds beat student without safe regression |"
    )
    lines.append(
        f"| **Metric 2: `distill_retention`** | **{'PASS' if m2['pass'] else 'FAIL'}** | "
        f"mean retention `{_fmt_opt(m2['mean_retention_pct'], 1, '%')}` "
        f"(student Δ `{_fmt_opt(m2['overall_student_delta'], 3, '', signed=True)}`) | "
        f"threshold `>= {100.0 * float(m2['min_retention_ratio_required']):.0f}%` pure-neural deploy retention |"
    )
    lines.append(
        f"| **Metric 3: `compounding_progress`** | **{'PASS' if m3['pass'] else 'FAIL'}** | "
        f"student Δ `{_fmt_opt(m3['student_overall_delta'], 3, '', signed=True)}`, "
        f"search Δ `{_fmt_opt(m3['search_overall_delta'], 3, '', signed=True)}` | "
        f"student_comp=`{m3['student_compounding']}`, search_comp=`{m3['search_compounding']}`, "
        f"push_out=`{_fmt_opt(m3['final_student_boundary_push_out_full_pct'], 2, '%')}` / "
        f"`{_fmt_opt(m3['final_student_boundary_push_out_384_720_pct'], 2, '%')}` (`< {m3['max_boundary_push_out_pct']:.0f}%`) |"
    )
    lines.append("")

    # Round-by-round table
    lines.append("### Round-by-Round Comparison vs `Hold` & `AIO M.2.30M.OmniPlan`")
    lines.append("")
    lines.append(
        f"| Round | Student Loss | Search Loss | Search Gain | Safe% (St / Se) | InBand% (St / Se) | "
        f"PushOut% (Full / 384-720) | ClipEat% | vs Hold ({h_ref:.2f}) | vs OmniPlan ({o_ref:.2f}) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |")
    for r in verdict["rounds"]:
        vr = r["vs_references"]
        safe_pair = f"{_fmt_opt(r['student_safe_rate_pct'], 1)} / {_fmt_opt(r['search_safe_rate_pct'], 1)}"
        ib_pair = f"{_fmt_opt(r['student_in_band_pct'], 1)} / {_fmt_opt(r['search_in_band_pct'], 1)}"
        po_pair = (
            f"{_fmt_opt(r['student_boundary_push_out_rate_pct'], 2)} / "
            f"{_fmt_opt(r['student_boundary_push_out_rate_384_720_pct'], 2)}"
        )
        lines.append(
            f"| `{r['label']}` | {_fmt_opt(r['student_loss'], 3)} | {_fmt_opt(r['search_loss'], 3)} | "
            f"{_fmt_opt(r['search_gain_pct'], 2, '%', signed=True)} | {safe_pair} | {ib_pair} | "
            f"{po_pair} | {_fmt_opt(r['student_clip_eat_frac_pct'], 1, '%')} | "
            f"{_fmt_opt(vr['student_vs_hold_delta'], 2, '', signed=True)} | "
            f"{_fmt_opt(vr['student_vs_omniplan_delta'], 2, '', signed=True)} |"
        )
    lines.append("")

    # Transition table
    transitions = verdict.get("transitions") or []
    if transitions:
        lines.append("### Distillation Transitions (`r_k -> r_{k+1}`)")
        lines.append("")
        lines.append("| Transition | Student ΔLoss | Search Gap @ `r_k` | Retention % | Search ΔLoss | Status |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :---: |")
        for tr in transitions:
            lines.append(
                f"| `{tr['from_label']}` -> `{tr['to_label']}` | "
                f"{_fmt_opt(tr['student_delta'], 3, '', signed=True)} | "
                f"{_fmt_opt(tr['search_gap_from'], 3)} | "
                f"{_fmt_opt(tr['retention_pct'], 1, '%')} | "
                f"{_fmt_opt(tr['search_delta_across_rounds'], 3, '', signed=True)} | "
                f"{'PASS' if tr['transition_retention_pass'] else 'WARN'} |"
            )
        lines.append("")

    # Optional per-suite breakdown when full report is available
    if rounds_full:
        suite_names = list(rounds_full[0].get("suites", {}).keys())
        if len(suite_names) > 1:
            lines.append("### Per-Suite Breakdown (Student / Search Mean Loss)")
            lines.append("")
            hdr = "| Round | " + " | ".join(f"`{s}`" for s in suite_names) + " |"
            sep = "| :--- | " + " | ".join("---:" for _ in suite_names) + " |"
            lines.append(hdr)
            lines.append(sep)
            for rr in rounds_full:
                cells = []
                for s in suite_names:
                    sm = rr["suites"][s]
                    cells.append(
                        f"{_fmt_opt(sm['student']['mean_loss'], 2)} / {_fmt_opt(sm['search']['mean_loss'], 2)}"
                    )
                lines.append(f"| `{rr['label']}` | " + " | ".join(cells) + " |")
            lines.append("")

    # List any failure reasons explicitly
    all_fails = (
        list(m1.get("failure_reasons") or [])
        + list(m2.get("failure_reasons") or [])
        + list(m3.get("failure_reasons") or [])
    )
    if all_fails:
        lines.append("### Failure Reasons")
        lines.append("")
        for reason in all_fails:
            lines.append(f"- {reason}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_flywheel_terminal_table(report_or_verdict: Mapping[str, Any]) -> str:
    """Format a compact monospace terminal summary table for `scripts/eval_m5_flywheel.py`."""
    is_full = "verdict" in report_or_verdict and isinstance(report_or_verdict["verdict"], Mapping)
    verdict: Mapping[str, Any] = report_or_verdict["verdict"] if is_full else report_or_verdict
    refs = verdict["references"]
    h_ref = float(refs["hold_ref"])
    o_ref = float(refs["omniplan_ref"])

    lines: list[str] = []
    header_info = (
        f"=== AIO M.5 Three-Metric Flywheel Gate ({verdict.get('schema', SCHEMA_VERSION)}) | "
        f"VERDICT: {verdict['status']} ==="
    )
    lines.append(header_info)
    if is_full:
        cfg = report_or_verdict.get("config", {})
        lines.append(
            f"Pure-DEV Only (frozen_eval_touched=False) | suites={','.join(cfg.get('suites', []))} | "
            f"steps={cfg.get('steps')} | n_scale={cfg.get('n_scale')} | "
            f"K={cfg.get('search_candidates')} H={cfg.get('search_horizon')} stride={cfg.get('search_stride')}"
        )
    lines.append(
        f"Gates: M1(search_gain)={'PASS' if verdict['metric1_pass'] else 'FAIL'} | "
        f"M2(distill_retention)={'PASS' if verdict['metric2_pass'] else 'FAIL'} | "
        f"M3(compounding)={'PASS' if verdict['metric3_pass'] else 'FAIL'} | "
        f"Refs({refs['ref_suite']}): Hold={h_ref:.2f}, OmniPlan={o_ref:.2f}"
    )
    lines.append("")

    tbl_hdr = (
        f"{'Round':<16} {'StLoss':>8} {'SeLoss':>8} {'Gain%':>7} "
        f"{'StSafe':>6} {'SeSafe':>6} {'InBnd%':>6} {'PO_Full':>7} {'PO_Late':>7} "
        f"{'ClipEat':>7} {'vsHold':>8} {'vsOmni':>8}"
    )
    lines.append(tbl_hdr)
    lines.append("-" * len(tbl_hdr))
    for r in verdict["rounds"]:
        vr = r["vs_references"]
        lines.append(
            f"{str(r['label']):<16} "
            f"{_fmt_opt(r['student_loss'], 3):>8} "
            f"{_fmt_opt(r['search_loss'], 3):>8} "
            f"{_fmt_opt(r['search_gain_pct'], 2, '%', signed=True):>7} "
            f"{_fmt_opt(r['student_safe_rate_pct'], 1):>6} "
            f"{_fmt_opt(r['search_safe_rate_pct'], 1):>6} "
            f"{_fmt_opt(r['student_in_band_pct'], 1):>6} "
            f"{_fmt_opt(r['student_boundary_push_out_rate_pct'], 2, '%'):>7} "
            f"{_fmt_opt(r['student_boundary_push_out_rate_384_720_pct'], 2, '%'):>7} "
            f"{_fmt_opt(r['student_clip_eat_frac_pct'], 1, '%'):>7} "
            f"{_fmt_opt(vr['student_vs_hold_delta'], 2, '', signed=True):>8} "
            f"{_fmt_opt(vr['student_vs_omniplan_delta'], 2, '', signed=True):>8}"
        )

    transitions = verdict.get("transitions") or []
    if transitions:
        lines.append("")
        lines.append("Distillation Retention Transitions:")
        for tr in transitions:
            lines.append(
                f"  {tr['from_label']} -> {tr['to_label']}: "
                f"student_delta={_fmt_opt(tr['student_delta'], 3, '', signed=True)} | "
                f"search_gap={_fmt_opt(tr['search_gap_from'], 3)} | "
                f"retention={_fmt_opt(tr['retention_pct'], 1, '%')} | "
                f"search_delta={_fmt_opt(tr['search_delta_across_rounds'], 3, '', signed=True)}"
            )

    all_fails = (
        list(verdict["metric1_search_gain"].get("failure_reasons") or [])
        + list(verdict["metric2_distill_retention"].get("failure_reasons") or [])
        + list(verdict["metric3_compounding_progress"].get("failure_reasons") or [])
    )
    if all_fails:
        lines.append("")
        lines.append("Failure Reasons:")
        for reason in all_fails:
            lines.append(f"  - {reason}")

    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_FAST_FLYWHEEL_SUITES",
    "FULL_DEV_FLYWHEEL_SUITES",
    "DEFAULT_HOLD_REF_LINEAR_12X5",
    "DEFAULT_OMNIPLAN_REF_LINEAR_12X5",
    "DEFAULT_MIN_RETENTION_RATIO",
    "DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT",
    "BOUNDARY_Z_EPS",
    "BOUNDARY_A_EPS",
    "FlywheelSearchEvalConfig",
    "LoadedFlywheelCheckpoint",
    "discover_run_checkpoints",
    "load_flywheel_checkpoint",
    "compute_obs_mv_normalized_pos",
    "compute_boundary_and_clip_metrics",
    "eval_student_pure_neural",
    "eval_search_augmented",
    "compute_flywheel_verdict",
    "evaluate_flywheel_checkpoints",
    "format_flywheel_markdown",
    "format_flywheel_terminal_table",
    "dumps_strict_json",
]
