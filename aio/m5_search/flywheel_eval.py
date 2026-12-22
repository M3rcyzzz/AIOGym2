"""Automated Phase-1 Flywheel Evaluation Gate for AIO M.5 Search + Iterative Self-Distillation.

Evaluates a sequence of checkpoints `[ckpt_r0, ckpt_r1, ckpt_r2, ...]` strictly on Pure-DEV
720-step suites (ZERO frozen-bench peeking; enforces `verify_dev_diag_disjointness()`) on the
EXACT same `ProcessBatch` instances in two strictly comparable closed-loop modes:

  1. **Pure-Neural Deploy Student (`eval_student_pure_neural`)**:
     - Executes `AIOM5PublicController(policy, units="physical")` — ZERO search, ZERO critic,
       ZERO analytical formulas, `PRIVILEGED = False`.
     - Measures `mean_loss`, `worst10_loss`, `p90_loss`, `in_band_pct`, `safe_rate_pct`,
       `trip_rate_pct`, `cmd_tv`, `#584` `boundary_push_out_rate_pct` (alive writable
       channel-ticks where `(z < 1e-5 & a < -1e-5) | (z > 1 - 1e-5 & a > 1e-5)` over both
       `384..720` and `full`), `pre_clip_mean_abs`, `post_clip_mean_abs`, and `clip_eat_frac_pct`.

  2. **Causal Real-Hflash Search-Augmented Policy (`eval_search_augmented`)**:
     - Runs closed-loop control calling `search_at_fork(...)` every `search_stride` ticks
       (executing the `L`-step elite macro / best action at search ticks and frozen student
       between search ticks) under strict causal zero-future-leakage
       (`batch.freeze_at(k)` + `resample_future_disturbances=True`) and POMDP belief-set worlds
       (`n_belief_worlds >= 2` on blind/unpaired suites).
     - Measures the exact same operational & boundary metrics plus `mean_search_gain_per_fork`
       and `mean_belief_entropy`.

  3. **Three Cleanly Separated Verdicts (`compute_flywheel_verdict`)**:
     - **(A) `search_improves_control`**: Whether causal fork search strictly reduces loss over
       the current policy without degrading `safe_rate_pct`, under unseen future disturbances
       (`batch.freeze_at(k)` + `resample_future_disturbances=True`).
     - **(B) `student_independent_progress`**: Search-OFF student progression across rounds
       (`mean_loss`, `worst10_loss`, `trip_rate_pct`, `boundary_push_out_rate_pct < 15%`), plus
       the descriptive trend ratio
       `retention_trend_ratio = (loss(pi_k) - loss(pi_{k+1})) / (loss(pi_k) - loss(Search(pi_k)))`.
       IMPORTANT: `retention_trend_ratio` is a descriptive trend statistic, NOT standalone causal
       proof that the student improvement came solely from search self-distillation (conclusive
       causal attribution requires a matched-compute no-search / pure-RL / replay ablation).
     - **(C) `vs_public_omniplan`**: Strictly protocol-gated apples-to-apples comparison against
       live public `AIO M.2.30M.OmniPlan` (`M3rcyzzz/AIO1 @ 4eee8807456bc75cdd08a19050b1fedbe7ca795e`,
       iter 1080 policy EMA, `AIOM2Controller`, CPU FP32 `amp=False`; `26.4990` on exact 720-step
       `n_scale=1.0` `dev-linear-12x5`) or a protocol-matched `dev_diag_720` baseline JSON.
       Shrunk (`n_scale != 1.0`), shortened (`steps != 720`), non-physical, calm, different-seed,
       or multi-suite-averaged evaluations are NEVER compared against a single-suite constant.

  4. **Blind-Control Attribution Boundaries (`dev-blind-12x5`)**:
     - Flywheel evaluation on `dev-blind-12x5` executes cold-start unpaired control (no external
       prehistory and no external probe schedule) and explicitly distinguishes three mechanisms:
       (1) utilizing passive/existing history,
       (2) utilizing externally provided excitation/probing, and
       (3) self-initiated active probing verified via masked/swapped-response ablation.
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

# Verified canonical `dev-linear-12x5` single-suite reference constants:
#   Protocol: suite="dev-linear-12x5", seed=920720101, steps=720, n_scale=1.0 (n_units=16),
#             units="physical", calm=False.
#   - Hold (`hflash.control.baselines.Hold`): 63.4517
#   - Live public `AIO M.2.30M.OmniPlan`:
#       M3rcyzzz/AIO1 @ 4eee8807456bc75cdd08a19050b1fedbe7ca795e
#       iter 1080 policy EMA (`AIOM2Controller`, CPU FP32 `amp=False`) -> 26.4990
# STRICT GUARD: These single-suite constants are ONLY comparable when `ref_suite == "dev-linear-12x5"`,
# `steps == 720`, `abs(n_scale - 1.0) < 1e-9`, `units == "physical"`, `calm == False`, and `seed == 920720101`.
DEFAULT_HOLD_REF_LINEAR_12X5: float = 63.4517
DEFAULT_OMNIPLAN_REF_LINEAR_12X5: float = 26.4990
PRIMARY_REF_SUITE: str = "dev-linear-12x5"
DEFAULT_REF_PROTOCOL_SEED_LINEAR_12X5: int = int(DEV_DIAG_SUITES[PRIMARY_REF_SUITE].seed)  # 920720101
DEFAULT_REF_PROTOCOL_N_UNITS_LINEAR_12X5: int = int(DEV_DIAG_SUITES[PRIMARY_REF_SUITE].n_units)  # 16

DEFAULT_HOLD_PROVENANCE: str = (
    "Hold (hflash.control.baselines.Hold; dev-linear-12x5, seed=920720101, "
    "steps=720, n_scale=1.0, units='physical', calm=False)"
)
DEFAULT_OMNIPLAN_PROVENANCE: str = (
    "M3rcyzzz/AIO1 @ 4eee8807456bc75cdd08a19050b1fedbe7ca795e "
    "(iter 1080 policy EMA, AIOM2Controller, CPU FP32 amp=False; "
    "dev-linear-12x5, seed=920720101, steps=720, n_scale=1.0, units='physical', calm=False)"
)

DISTILLATION_ATTRIBUTION_CAVEAT: str = (
    "retention_trend_ratio = (loss(pi_k) - loss(pi_{k+1})) / (loss(pi_k) - loss(Search(pi_k))) "
    "is a descriptive trend ratio summarizing search-OFF student progress relative to the current "
    "search gap; it is NOT standalone causal proof that the improvement came solely from "
    "self-distillation (causal attribution requires a matched-compute no-search / pure-RL / replay ablation)."
)
BLIND_CONTROL_ATTRIBUTION_NOTE: str = (
    "dev-blind-12x5 flywheel runs evaluate cold-start unpaired control without external prehistory "
    "or external probe injection and must strictly distinguish three blind-control mechanisms: "
    "(1) utilizing passive/existing history (e.g. real_history vs permuted_history handover), "
    "(2) utilizing externally provided excitation/probing (allow_probe vs equal_budget_uninformative), "
    "and (3) self-initiated active probing verified via masked/swapped-response ablation."
)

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


def _worst_tail_mean_finite(vals: Sequence[Optional[float]], tail_frac: float = 0.10) -> Optional[float]:
    """Mean of the worst (highest-loss) `tail_frac` fraction of finite values (at least 1)."""
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    k = max(1, int(math.ceil(max(1e-6, min(1.0, float(tail_frac))) * float(len(clean)))))
    tail = clean[-k:]
    return sum(tail) / float(len(tail))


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
    calm: Optional[bool] = None,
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
            "worst10_loss": _clean_float(_worst_tail_mean_finite(u_losses, 0.10)),
            "in_band_pct": _clean_float(_mean_finite(u_ibs)),
            "safe_rate_pct": _clean_float(100.0 * (1.0 - float(term_cnt) / float(max(n, 1)))),
            "trip_rate_pct": _clean_float(100.0 * float(trip_cnt) / float(max(n, 1))),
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

    suite_name = str(batch.meta.get("dev_diag_suite", "custom"))
    raw_seed = batch.meta.get("dev_diag_seed")
    out: dict[str, Any] = {
        "mode": mode,
        "suite": suite_name,
        "n_units": n,
        "dims": list(batch.dims[:4]),
        "steps": int(steps),
        "units_mode": units,
        "calm": bool(calm) if calm is not None else None,
        "seed": int(raw_seed) if raw_seed is not None else None,
        "unpaired": bool(unpaired),
        "wired": bool(batch.wiring_spec is not None),
        "mean_loss": fw["mean_loss"],
        "median_loss": fw["median_loss"],
        "p90_loss": fw["p90_loss"],
        "worst10_loss": fw["worst10_loss"],
        "in_band_pct": fw["in_band_pct"],
        "safe_rate_pct": fw["safe_rate_pct"],
        "trip_rate_pct": fw["trip_rate_pct"],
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
    if bool(unpaired) or suite_name == "dev-blind-12x5":
        out["blind_attribution_note"] = BLIND_CONTROL_ATTRIBUTION_NOTE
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
        calm=calm,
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
        calm=calm,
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
# Verified Baseline JSON Loader & Strict Protocol-Matching Guard
# ==============================================================================
def _extract_dev_diag_suite_loss(sdata: Mapping[str, Any]) -> Optional[float]:
    """Extract comparable full-horizon mean loss from one `dev_diag_720` suite entry.

    For `dev-blind-12x5` (`kind == "blind_counterfactual"` / `"arms"`), uses the cold-start
    `no_probe` arm because flywheel evaluation executes cold-start unpaired rollouts without
    external prehistory or externally injected probes.
    """
    if not isinstance(sdata, Mapping):
        return None
    if sdata.get("kind") == "blind_counterfactual" or "arms" in sdata or "equal_budget_check" in sdata:
        arms_top = sdata.get("arms")
        if isinstance(arms_top, Mapping) and isinstance(arms_top.get("no_probe"), Mapping):
            arm_np = arms_top["no_probe"]
            val = arm_np.get("full_horizon_mean_loss")
            if val is None:
                wins = arm_np.get("windows")
                full_lbl = str(arm_np.get("full_window_label") or "full")
                if isinstance(wins, Mapping) and isinstance(wins.get(full_lbl), Mapping):
                    val = wins[full_lbl].get("mean_loss")
            return _clean_float(val)
        ebc = sdata.get("equal_budget_check")
        if isinstance(ebc, Mapping) and isinstance(ebc.get("arms"), Mapping):
            arm_np = ebc["arms"].get("no_probe")
            if isinstance(arm_np, Mapping):
                return _clean_float(arm_np.get("full_horizon_mean_loss"))
        return None

    val = sdata.get("full_horizon_mean_loss")
    if val is None:
        val = sdata.get("mean_loss")
    if val is None:
        wins = sdata.get("windows")
        full_lbl = str(sdata.get("full_window_label") or "full")
        if isinstance(wins, Mapping) and isinstance(wins.get(full_lbl), Mapping):
            val = wins[full_lbl].get("mean_loss")
    return _clean_float(val)


def _parse_single_dev_diag_baseline(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Parse one `aio-dev-720-diag/1.0` JSON payload into suite refs + exact protocol."""
    cfg = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    suites_raw = payload.get("suites")
    if not isinstance(suites_raw, Mapping) or not suites_raw:
        raise ValueError("dev_diag_720 baseline JSON must contain a non-empty 'suites' mapping")

    suite_refs: dict[str, float] = {}
    seeds: dict[str, int] = {}
    n_units_map: dict[str, int] = {}
    steps_seen: Optional[int] = int(cfg["steps"]) if cfg.get("steps") is not None else None
    units_seen: Optional[str] = str(cfg["units"]) if cfg.get("units") is not None else None
    n_scale_seen: Optional[float] = float(cfg["n_scale"]) if cfg.get("n_scale") is not None else None
    calm_seen: Optional[bool] = bool(cfg["calm"]) if cfg.get("calm") is not None else None

    for sname, sdata in suites_raw.items():
        if not isinstance(sdata, Mapping):
            continue
        loss_val = _extract_dev_diag_suite_loss(sdata)
        if loss_val is not None:
            suite_refs[str(sname)] = float(loss_val)
        if sdata.get("seed") is not None:
            seeds[str(sname)] = int(sdata["seed"])
        if sdata.get("n_units") is not None:
            n_units_map[str(sname)] = int(sdata["n_units"])
        if steps_seen is None and sdata.get("steps") is not None:
            steps_seen = int(sdata["steps"])
        if units_seen is None and sdata.get("units_mode") is not None:
            units_seen = str(sdata["units_mode"])

    if not suite_refs:
        raise ValueError("No finite per-suite mean losses found in dev_diag_720 baseline JSON")

    ctl = payload.get("controller") if isinstance(payload.get("controller"), Mapping) else {}
    ctl_name = str(ctl.get("name") or ctl.get("class") or "AIO M.2.30M.OmniPlan")
    ctl_cls = str(ctl.get("class") or "")
    ctl_src = ctl.get("source")
    is_hold = ctl_cls.strip().lower() == "hold" or ctl_name.strip().lower() == "hold"
    provenance = f"{ctl_name} ({ctl_src})" if ctl_src else ctl_name

    protocol: dict[str, Any] = {
        "suites": list(suite_refs.keys()),
        "steps": steps_seen,
        "n_scale": n_scale_seen,
        "units": units_seen,
        "calm": calm_seen,
        "seeds": seeds,
        "n_units": n_units_map,
    }
    return {
        "suite_refs": suite_refs,
        "protocol": protocol,
        "label": ctl_name,
        "provenance": provenance,
        "is_hold": is_hold,
    }


def _extract_numeric_suite_map(mapping: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in mapping.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[str(k)] = float(v)
    return out


def load_baseline_references_from_json(
    source: Union[str, Path, Mapping[str, Any]],
) -> dict[str, Any]:
    """Load verified per-suite baseline references + protocol metadata from a `dev_diag_720` JSON.

    Supports:
      1. A single `aio-dev-720-diag/1.0` report (auto-routes `Hold` vs OmniPlan/reference controller).
      2. A combined bundle JSON with keys `"omniplan"` / `"hold"` (each either a `dev_diag_720`
         report or a `{suite: loss}` dict) or `"omniplan_suite_refs"` / `"hold_suite_refs"` plus
         optional `"protocol"`.
      3. A flat `{suite_name: loss}` mapping (loaded as `omniplan_suite_refs`).
    """
    source_path: Optional[str] = None
    if isinstance(source, (str, Path)):
        p = Path(source).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Baseline JSON file not found: {p}")
        source_path = str(p)
        payload = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(source, Mapping):
        payload = source
    else:
        raise TypeError(f"Expected path or Mapping for baseline JSON, got {type(source).__name__}")

    if not isinstance(payload, Mapping):
        raise ValueError(f"Baseline JSON root must be an object/mapping, got {type(payload).__name__}")

    out: dict[str, Any] = {
        "omniplan_suite_refs": None,
        "hold_suite_refs": None,
        "omniplan_protocol": None,
        "hold_protocol": None,
        "omniplan_label": "AIO M.2.30M.OmniPlan",
        "omniplan_provenance": None,
        "hold_label": "Hold",
        "hold_provenance": None,
        "source_path": source_path,
    }

    # Case 1: Direct `dev_diag_720` report
    if "suites" in payload and isinstance(payload.get("suites"), Mapping):
        parsed = _parse_single_dev_diag_baseline(payload)
        prov = parsed["provenance"]
        if source_path:
            prov = f"{prov} [baseline_json={source_path}]"
        if parsed["is_hold"]:
            out["hold_suite_refs"] = parsed["suite_refs"]
            out["hold_protocol"] = parsed["protocol"]
            out["hold_label"] = parsed["label"]
            out["hold_provenance"] = prov
        else:
            out["omniplan_suite_refs"] = parsed["suite_refs"]
            out["omniplan_protocol"] = parsed["protocol"]
            out["omniplan_label"] = parsed["label"]
            out["omniplan_provenance"] = prov
        return out

    # Case 2: Combined bundle JSON
    shared_proto = dict(payload["protocol"]) if isinstance(payload.get("protocol"), Mapping) else None
    handled_bundle = False
    for side_key, refs_key in (("omniplan", "omniplan_suite_refs"), ("hold", "hold_suite_refs")):
        entry = payload.get(side_key)
        explicit_map = payload.get(refs_key)
        if isinstance(entry, Mapping):
            handled_bundle = True
            if "suites" in entry and isinstance(entry.get("suites"), Mapping):
                parsed = _parse_single_dev_diag_baseline(entry)
                out[f"{side_key}_suite_refs"] = parsed["suite_refs"]
                out[f"{side_key}_protocol"] = parsed["protocol"]
                out[f"{side_key}_label"] = parsed["label"]
                out[f"{side_key}_provenance"] = (
                    f"{parsed['provenance']} [baseline_json={source_path}]"
                    if source_path
                    else parsed["provenance"]
                )
            else:
                smap = _extract_numeric_suite_map(entry)
                if smap:
                    out[f"{side_key}_suite_refs"] = smap
                    out[f"{side_key}_protocol"] = shared_proto
                    if source_path:
                        out[f"{side_key}_provenance"] = f"baseline_json={source_path}"
        elif isinstance(explicit_map, Mapping):
            handled_bundle = True
            smap = _extract_numeric_suite_map(explicit_map)
            if smap:
                out[f"{side_key}_suite_refs"] = smap
                out[f"{side_key}_protocol"] = shared_proto
                if source_path:
                    out[f"{side_key}_provenance"] = f"baseline_json={source_path}"

    if handled_bundle:
        if payload.get("omniplan_provenance"):
            out["omniplan_provenance"] = str(payload["omniplan_provenance"])
        if payload.get("omniplan_label"):
            out["omniplan_label"] = str(payload["omniplan_label"])
        if payload.get("hold_label"):
            out["hold_label"] = str(payload["hold_label"])
        return out

    # Case 3: Flat `{suite_name: loss}` mapping
    flat = _extract_numeric_suite_map(payload)
    if flat:
        out["omniplan_suite_refs"] = flat
        out["omniplan_protocol"] = shared_proto
        if source_path:
            out["omniplan_provenance"] = f"baseline_json={source_path}"
        return out

    raise ValueError(
        "Unrecognized baseline JSON format; expected an aio-dev-720-diag/1.0 report, "
        "a {'omniplan': ..., 'hold': ...} bundle, or a {suite_name: loss} mapping"
    )


# ==============================================================================
# Exact Three-Metric Flywheel Verdict & Separated Three-Verdict Calculator
# ==============================================================================
def _aggregate_suite_mode_metrics(suite_mode_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Equal-weight aggregate across DEV suites for one mode (`student` or `search`)."""
    keys = (
        "mean_loss",
        "median_loss",
        "p90_loss",
        "worst10_loss",
        "in_band_pct",
        "safe_rate_pct",
        "trip_rate_pct",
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

    suite_losses: dict[str, dict[str, float]] = {}
    suite_raw: dict[str, Mapping[str, Any]] = {}
    if isinstance(suites_map, Mapping):
        for sname, sdict in suites_map.items():
            if (
                isinstance(sdict, Mapping)
                and isinstance(sdict.get("student"), Mapping)
                and isinstance(sdict.get("search"), Mapping)
                and sdict["student"].get("mean_loss") is not None
                and sdict["search"].get("mean_loss") is not None
            ):
                suite_losses[str(sname)] = {
                    "student": float(sdict["student"]["mean_loss"]),
                    "search": float(sdict["search"]["mean_loss"]),
                }
                suite_raw[str(sname)] = sdict

    if PRIMARY_REF_SUITE in suite_losses:
        ref_suite_used = PRIMARY_REF_SUITE
        ref_student_loss = suite_losses[PRIMARY_REF_SUITE]["student"]
        ref_search_loss = suite_losses[PRIMARY_REF_SUITE]["search"]
    elif len(suite_losses) == 1:
        sole = next(iter(suite_losses.keys()))
        ref_suite_used = sole
        ref_student_loss = suite_losses[sole]["student"]
        ref_search_loss = suite_losses[sole]["search"]
    else:
        ref_suite_used = "aggregate"
        ref_student_loss = float(st_m["mean_loss"])
        ref_search_loss = float(se_m["mean_loss"])

    return {
        "round_idx": idx,
        "label": label,
        "checkpoint_step": ckpt_step,
        "student": st_m,
        "search": se_m,
        "suite_losses": suite_losses,
        "suite_raw": suite_raw,
        "protocol": round_report.get("protocol") if isinstance(round_report.get("protocol"), Mapping) else None,
        "ref_suite": ref_suite_used,
        "ref_student_loss": ref_student_loss,
        "ref_search_loss": ref_search_loss,
    }


def _extract_suite_eval_protocol(
    rd: Mapping[str, Any],
    suite_name: Optional[str],
    eval_protocol: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble effective protocol fields (`steps, n_scale, n_units, units, calm, seed`) for one suite."""
    sources: list[Mapping[str, Any]] = []
    if isinstance(eval_protocol, Mapping):
        sources.append(eval_protocol)
    if isinstance(rd.get("protocol"), Mapping):
        sources.append(rd["protocol"])
    suite_raw = rd.get("suite_raw")
    if suite_name is not None and isinstance(suite_raw, Mapping) and suite_name in suite_raw:
        sdict = suite_raw[suite_name]
        if isinstance(sdict.get("student"), Mapping):
            sources.append(sdict["student"])
        if isinstance(sdict.get("search"), Mapping):
            sources.append(sdict["search"])
    if isinstance(rd.get("student"), Mapping):
        sources.append(rd["student"])

    def _first(keys: Sequence[str]) -> Any:
        for src in sources:
            for k in keys:
                if k in src and src[k] is not None:
                    return src[k]
        return None

    steps_raw = _first(("steps",))
    steps_val = int(steps_raw) if steps_raw is not None else None

    units_raw = _first(("units", "units_mode"))
    units_val = str(units_raw) if units_raw is not None else None

    calm_raw = _first(("calm",))
    calm_val = bool(calm_raw) if calm_raw is not None else None

    n_units_val: Optional[int] = None
    for src in sources:
        nu_map = src.get("n_units")
        if isinstance(nu_map, Mapping) and suite_name is not None and nu_map.get(suite_name) is not None:
            n_units_val = int(nu_map[suite_name])
            break
        if isinstance(nu_map, (int, float)) and not isinstance(nu_map, bool):
            n_units_val = int(nu_map)
            break

    n_scale_raw = _first(("n_scale",))
    n_scale_val: Optional[float] = float(n_scale_raw) if n_scale_raw is not None else None
    if n_scale_val is None and n_units_val is not None and suite_name in DEV_DIAG_SUITES:
        base_n = int(DEV_DIAG_SUITES[suite_name].n_units)
        if base_n > 0:
            n_scale_val = float(n_units_val) / float(base_n)

    seed_val: Optional[int] = None
    for src in sources:
        sd_map = src.get("seeds")
        if isinstance(sd_map, Mapping) and suite_name is not None and sd_map.get(suite_name) is not None:
            seed_val = int(sd_map[suite_name])
            break
        sd_scalar = src.get("seed")
        if isinstance(sd_scalar, (int, float)) and not isinstance(sd_scalar, bool):
            seed_val = int(sd_scalar)
            break

    return {
        "suite": suite_name,
        "steps": steps_val,
        "n_scale": _clean_float(n_scale_val),
        "n_units": n_units_val,
        "units": units_val,
        "calm": calm_val,
        "seed": seed_val,
    }


def _check_canonical_linear_12x5_protocol(
    suite_name: str,
    proto: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Strict guard for comparing against canonical single-suite `dev-linear-12x5` constants."""
    mismatches: list[str] = []
    if suite_name != PRIMARY_REF_SUITE:
        mismatches.append(
            f"ref_suite={suite_name!r} != {PRIMARY_REF_SUITE!r} "
            "(cannot compare non-linear suite or multi-suite average against a single-suite constant)"
        )
    steps_v = proto.get("steps")
    if steps_v is None:
        mismatches.append(f"steps unknown (required {DEFAULT_STEPS})")
    elif int(steps_v) != DEFAULT_STEPS:
        mismatches.append(f"steps={int(steps_v)} != {DEFAULT_STEPS}")

    n_scale_v = proto.get("n_scale")
    if n_scale_v is None:
        mismatches.append("n_scale unknown (required 1.0)")
    elif abs(float(n_scale_v) - 1.0) >= 1e-9:
        mismatches.append(f"n_scale={float(n_scale_v):g} != 1.0")

    n_units_v = proto.get("n_units")
    if suite_name == PRIMARY_REF_SUITE and n_units_v is not None and int(n_units_v) != DEFAULT_REF_PROTOCOL_N_UNITS_LINEAR_12X5:
        mismatches.append(f"n_units={int(n_units_v)} != {DEFAULT_REF_PROTOCOL_N_UNITS_LINEAR_12X5}")

    units_v = proto.get("units")
    if units_v is None:
        mismatches.append("units unknown (required 'physical')")
    elif str(units_v) != "physical":
        mismatches.append(f"units={units_v!r} != 'physical'")

    calm_v = proto.get("calm")
    if calm_v is None:
        mismatches.append("calm unknown (required False)")
    elif bool(calm_v) is not False:
        mismatches.append("calm=True != False")

    seed_v = proto.get("seed")
    if seed_v is not None and int(seed_v) != DEFAULT_REF_PROTOCOL_SEED_LINEAR_12X5:
        mismatches.append(f"seed={int(seed_v)} != {DEFAULT_REF_PROTOCOL_SEED_LINEAR_12X5}")

    return len(mismatches) == 0, mismatches


def _extract_baseline_suite_protocol(
    suite_name: str,
    base_proto: Mapping[str, Any],
) -> dict[str, Any]:
    steps_v = int(base_proto["steps"]) if base_proto.get("steps") is not None else None
    units_v = (
        str(base_proto["units"])
        if base_proto.get("units") is not None
        else (str(base_proto["units_mode"]) if base_proto.get("units_mode") is not None else None)
    )
    calm_v = bool(base_proto["calm"]) if base_proto.get("calm") is not None else None

    nu_raw = base_proto.get("n_units")
    if isinstance(nu_raw, Mapping):
        n_units_v = int(nu_raw[suite_name]) if nu_raw.get(suite_name) is not None else None
    elif isinstance(nu_raw, (int, float)) and not isinstance(nu_raw, bool):
        n_units_v = int(nu_raw)
    else:
        n_units_v = None

    n_scale_v = float(base_proto["n_scale"]) if base_proto.get("n_scale") is not None else None
    if n_scale_v is None and n_units_v is not None and suite_name in DEV_DIAG_SUITES:
        base_n = int(DEV_DIAG_SUITES[suite_name].n_units)
        if base_n > 0:
            n_scale_v = float(n_units_v) / float(base_n)

    sd_raw = base_proto.get("seeds")
    if isinstance(sd_raw, Mapping) and sd_raw.get(suite_name) is not None:
        seed_v: Optional[int] = int(sd_raw[suite_name])
    elif isinstance(base_proto.get("seed"), (int, float)) and not isinstance(base_proto.get("seed"), bool):
        seed_v = int(base_proto["seed"])
    else:
        seed_v = None

    return {
        "steps": steps_v,
        "n_scale": _clean_float(n_scale_v),
        "n_units": n_units_v,
        "units": units_v,
        "calm": calm_v,
        "seed": seed_v,
    }


def _check_protocol_match_vs_baseline(
    suite_name: str,
    eval_p: Mapping[str, Any],
    base_proto: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Verify exact apples-to-apples protocol match between flywheel eval and a baseline JSON."""
    bp = _extract_baseline_suite_protocol(suite_name, base_proto)
    mismatches: list[str] = []

    if bp["steps"] is not None:
        if eval_p.get("steps") is None:
            mismatches.append(f"eval steps unknown vs baseline steps={bp['steps']}")
        elif int(eval_p["steps"]) != int(bp["steps"]):
            mismatches.append(f"steps={int(eval_p['steps'])} != baseline steps={int(bp['steps'])}")

    if bp["n_scale"] is not None:
        if eval_p.get("n_scale") is None:
            mismatches.append(f"eval n_scale unknown vs baseline n_scale={bp['n_scale']:g}")
        elif abs(float(eval_p["n_scale"]) - float(bp["n_scale"])) >= 1e-9:
            mismatches.append(
                f"n_scale={float(eval_p['n_scale']):g} != baseline n_scale={float(bp['n_scale']):g}"
            )

    if bp["n_units"] is not None and eval_p.get("n_units") is not None:
        if int(eval_p["n_units"]) != int(bp["n_units"]):
            mismatches.append(f"n_units={int(eval_p['n_units'])} != baseline n_units={int(bp['n_units'])}")

    if bp["units"] is not None:
        if eval_p.get("units") is None:
            mismatches.append(f"eval units unknown vs baseline units={bp['units']!r}")
        elif str(eval_p["units"]) != str(bp["units"]):
            mismatches.append(f"units={eval_p['units']!r} != baseline units={bp['units']!r}")

    if bp["calm"] is not None:
        if eval_p.get("calm") is None:
            mismatches.append(f"eval calm unknown vs baseline calm={bp['calm']}")
        elif bool(eval_p["calm"]) != bool(bp["calm"]):
            mismatches.append(f"calm={bool(eval_p['calm'])} != baseline calm={bool(bp['calm'])}")

    if bp["seed"] is not None and eval_p.get("seed") is not None:
        if int(eval_p["seed"]) != int(bp["seed"]):
            mismatches.append(f"seed={int(eval_p['seed'])} != baseline seed={int(bp['seed'])}")

    return len(mismatches) == 0, mismatches


def _evaluate_baseline_side_for_round(
    *,
    side_name: Literal["omniplan", "hold"],
    default_linear_12x5: float,
    default_provenance: str,
    scalar_or_map_ref: Optional[Union[float, Mapping[str, float]]],
    suite_refs: Optional[Mapping[str, float]],
    base_protocol: Optional[Mapping[str, Any]],
    provenance_override: Optional[str],
    rd: Mapping[str, Any],
    eval_protocol: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate one baseline side (`omniplan` or `hold`) with strict protocol-matching guards."""
    suite_losses: Mapping[str, Mapping[str, float]] = rd["suite_losses"]
    agg_st = float(rd["student"]["mean_loss"])
    agg_se = float(rd["search"]["mean_loss"])

    merged_suite_refs: Optional[dict[str, float]] = None
    if isinstance(scalar_or_map_ref, Mapping) or suite_refs is not None:
        merged_suite_refs = {}
        if isinstance(scalar_or_map_ref, Mapping):
            for k, v in scalar_or_map_ref.items():
                if v is not None and math.isfinite(float(v)):
                    merged_suite_refs[str(k)] = float(v)
        if suite_refs is not None:
            for k, v in suite_refs.items():
                if v is not None and math.isfinite(float(v)):
                    merged_suite_refs[str(k)] = float(v)

    scalar_override: Optional[float] = (
        float(scalar_or_map_ref)
        if (scalar_or_map_ref is not None and not isinstance(scalar_or_map_ref, Mapping))
        else None
    )

    per_suite: dict[str, dict[str, Any]] = {}
    matched_suites: list[str] = []
    unmatched_suites: list[str] = []

    # Check canonical 720-step dev-linear-12x5 status regardless of ref source for full transparency
    canon_suite_target = PRIMARY_REF_SUITE if PRIMARY_REF_SUITE in suite_losses else str(rd["ref_suite"])
    canon_eval_p = _extract_suite_eval_protocol(rd, canon_suite_target, eval_protocol)
    canonical_720_ok, canonical_mismatches = _check_canonical_linear_12x5_protocol(
        canon_suite_target, canon_eval_p
    )

    # ------------------------------------------------------------------
    # Mode 1: Per-suite baseline refs (`--baseline-json` or `*_suite_refs`)
    # ------------------------------------------------------------------
    if merged_suite_refs is not None:
        ref_source = "baseline_json" if base_protocol is not None else "explicit_suite_refs"
        provenance = provenance_override or (
            f"verified {ref_source}" if base_protocol is not None else f"user-supplied {side_name}_suite_refs"
        )
        all_reasons: list[str] = []
        if not suite_losses:
            return {
                "ref_source": ref_source,
                "provenance": provenance,
                "ref_suite": str(rd["ref_suite"]),
                "matched_suites": [],
                "unmatched_suites": [],
                "protocol_exact_match": False,
                "canonical_720_protocol_match": canonical_720_ok,
                "explicit_override_used": False,
                "comparable": False,
                "incomparable_reason": (
                    f"{ref_source} requires per-suite losses in round report to match apples-to-apples"
                ),
                "ref_val": None,
                "student_loss_ref_suite": None,
                "search_loss_ref_suite": None,
                "student_delta": None,
                "student_gain_pct": None,
                "search_delta": None,
                "student_beats": None,
                "search_beats": None,
                "per_suite": {},
            }

        for sname, sl in suite_losses.items():
            st_s = float(sl["student"])
            se_s = float(sl["search"])
            ref_s = merged_suite_refs.get(sname)
            if ref_s is None:
                reason_s = f"suite {sname!r} not present in {side_name} {ref_source}"
                unmatched_suites.append(sname)
                all_reasons.append(reason_s)
                per_suite[sname] = {
                    "ref": None,
                    "student_loss": _clean_float(st_s),
                    "search_loss": _clean_float(se_s),
                    "protocol_exact_match": False,
                    "comparable": False,
                    "incomparable_reason": reason_s,
                    "student_delta": None,
                    "student_gain_pct": None,
                    "search_delta": None,
                    "student_beats": None,
                    "search_beats": None,
                }
                continue

            if base_protocol is not None:
                eval_p_s = _extract_suite_eval_protocol(rd, sname, eval_protocol)
                ok_s, mism_s = _check_protocol_match_vs_baseline(sname, eval_p_s, base_protocol)
            else:
                ok_s, mism_s = True, []

            if ok_s:
                matched_suites.append(sname)
                per_suite[sname] = {
                    "ref": _clean_float(ref_s),
                    "student_loss": _clean_float(st_s),
                    "search_loss": _clean_float(se_s),
                    "protocol_exact_match": True,
                    "comparable": True,
                    "incomparable_reason": None,
                    "student_delta": _clean_float(st_s - ref_s),
                    "student_gain_pct": _clean_float(100.0 * (ref_s - st_s) / max(ref_s, 1e-6)),
                    "search_delta": _clean_float(se_s - ref_s),
                    "student_beats": bool(st_s < ref_s),
                    "search_beats": bool(se_s < ref_s),
                }
            else:
                reason_s = f"suite {sname!r} protocol mismatch vs {side_name} baseline JSON: " + "; ".join(mism_s)
                unmatched_suites.append(sname)
                all_reasons.append(reason_s)
                per_suite[sname] = {
                    "ref": _clean_float(ref_s),
                    "student_loss": _clean_float(st_s),
                    "search_loss": _clean_float(se_s),
                    "protocol_exact_match": False,
                    "comparable": False,
                    "incomparable_reason": reason_s,
                    "student_delta": None,
                    "student_gain_pct": None,
                    "search_delta": None,
                    "student_beats": None,
                    "search_beats": None,
                }

        if matched_suites:
            ref_suite_lbl = (
                matched_suites[0]
                if len(matched_suites) == 1
                else f"matched_suites_mean({len(matched_suites)})"
            )
            ref_mean = sum(float(merged_suite_refs[s]) for s in matched_suites) / float(len(matched_suites))
            st_mean = sum(float(suite_losses[s]["student"]) for s in matched_suites) / float(len(matched_suites))
            se_mean = sum(float(suite_losses[s]["search"]) for s in matched_suites) / float(len(matched_suites))
            return {
                "ref_source": ref_source,
                "provenance": provenance,
                "ref_suite": ref_suite_lbl,
                "matched_suites": matched_suites,
                "unmatched_suites": unmatched_suites,
                "protocol_exact_match": True,
                "canonical_720_protocol_match": canonical_720_ok,
                "explicit_override_used": False,
                "comparable": True,
                "incomparable_reason": None,
                "ref_val": _clean_float(ref_mean),
                "student_loss_ref_suite": _clean_float(st_mean),
                "search_loss_ref_suite": _clean_float(se_mean),
                "student_delta": _clean_float(st_mean - ref_mean),
                "student_gain_pct": _clean_float(100.0 * (ref_mean - st_mean) / max(ref_mean, 1e-6)),
                "search_delta": _clean_float(se_mean - ref_mean),
                "student_beats": bool(st_mean < ref_mean),
                "search_beats": bool(se_mean < ref_mean),
                "per_suite": per_suite,
            }

        return {
            "ref_source": ref_source,
            "provenance": provenance,
            "ref_suite": str(rd["ref_suite"]),
            "matched_suites": [],
            "unmatched_suites": unmatched_suites,
            "protocol_exact_match": False,
            "canonical_720_protocol_match": canonical_720_ok,
            "explicit_override_used": False,
            "comparable": False,
            "incomparable_reason": "; ".join(all_reasons) if all_reasons else f"no suites matched {ref_source}",
            "ref_val": None,
            "student_loss_ref_suite": _clean_float(rd["ref_student_loss"]),
            "search_loss_ref_suite": _clean_float(rd["ref_search_loss"]),
            "student_delta": None,
            "student_gain_pct": None,
            "search_delta": None,
            "student_beats": None,
            "search_beats": None,
            "per_suite": per_suite,
        }

    # ------------------------------------------------------------------
    # Mode 2: Explicit user-calibrated scalar override (`--omniplan-ref` / `--hold-ref`)
    # ------------------------------------------------------------------
    if scalar_override is not None:
        ref_source = "explicit_scalar_override"
        provenance = provenance_override or f"user-calibrated scalar override ({side_name}_ref={scalar_override:.4f})"
        target_suite: Optional[str]
        if PRIMARY_REF_SUITE in suite_losses:
            target_suite = PRIMARY_REF_SUITE
        elif len(suite_losses) == 1:
            target_suite = next(iter(suite_losses.keys()))
        elif len(suite_losses) == 0 and int(rd["student"].get("n_suites") or 1) <= 1:
            target_suite = "aggregate"
        else:
            target_suite = None

        if target_suite is None:
            reason = (
                f"scalar {side_name}_ref ({scalar_override:.4f}) cannot be compared against multi-suite "
                f"aggregate ({list(suite_losses.keys())}); pass {side_name}_suite_refs or --baseline-json"
            )
            for sname, sl in suite_losses.items():
                unmatched_suites.append(sname)
                per_suite[sname] = {
                    "ref": None,
                    "student_loss": _clean_float(sl["student"]),
                    "search_loss": _clean_float(sl["search"]),
                    "protocol_exact_match": False,
                    "comparable": False,
                    "incomparable_reason": reason,
                    "student_delta": None,
                    "student_gain_pct": None,
                    "search_delta": None,
                    "student_beats": None,
                    "search_beats": None,
                }
            return {
                "ref_source": ref_source,
                "provenance": provenance,
                "ref_suite": "aggregate",
                "matched_suites": [],
                "unmatched_suites": unmatched_suites,
                "protocol_exact_match": False,
                "canonical_720_protocol_match": False,
                "explicit_override_used": True,
                "comparable": False,
                "incomparable_reason": reason,
                "ref_val": _clean_float(scalar_override),
                "student_loss_ref_suite": _clean_float(agg_st),
                "search_loss_ref_suite": _clean_float(agg_se),
                "student_delta": None,
                "student_gain_pct": None,
                "search_delta": None,
                "student_beats": None,
                "search_beats": None,
                "per_suite": per_suite,
            }

        st_t = float(suite_losses[target_suite]["student"]) if target_suite in suite_losses else agg_st
        se_t = float(suite_losses[target_suite]["search"]) if target_suite in suite_losses else agg_se
        for sname, sl in suite_losses.items():
            if sname == target_suite:
                matched_suites.append(sname)
                per_suite[sname] = {
                    "ref": _clean_float(scalar_override),
                    "student_loss": _clean_float(sl["student"]),
                    "search_loss": _clean_float(sl["search"]),
                    "protocol_exact_match": canonical_720_ok if sname == PRIMARY_REF_SUITE else False,
                    "comparable": True,
                    "incomparable_reason": None,
                    "student_delta": _clean_float(sl["student"] - scalar_override),
                    "student_gain_pct": _clean_float(
                        100.0 * (scalar_override - sl["student"]) / max(scalar_override, 1e-6)
                    ),
                    "search_delta": _clean_float(sl["search"] - scalar_override),
                    "student_beats": bool(sl["student"] < scalar_override),
                    "search_beats": bool(sl["search"] < scalar_override),
                }
            else:
                unmatched_suites.append(sname)
                per_suite[sname] = {
                    "ref": None,
                    "student_loss": _clean_float(sl["student"]),
                    "search_loss": _clean_float(sl["search"]),
                    "protocol_exact_match": False,
                    "comparable": False,
                    "incomparable_reason": (
                        f"scalar {side_name}_ref applies only to {target_suite!r}; "
                        f"pass {side_name}_suite_refs or --baseline-json for {sname!r}"
                    ),
                    "student_delta": None,
                    "student_gain_pct": None,
                    "search_delta": None,
                    "student_beats": None,
                    "search_beats": None,
                }
        return {
            "ref_source": ref_source,
            "provenance": provenance,
            "ref_suite": target_suite,
            "matched_suites": matched_suites if matched_suites else ([target_suite] if target_suite != "aggregate" else []),
            "unmatched_suites": unmatched_suites,
            "protocol_exact_match": canonical_720_ok if target_suite == PRIMARY_REF_SUITE else False,
            "canonical_720_protocol_match": canonical_720_ok,
            "explicit_override_used": True,
            "comparable": True,
            "incomparable_reason": None,
            "ref_val": _clean_float(scalar_override),
            "student_loss_ref_suite": _clean_float(st_t),
            "search_loss_ref_suite": _clean_float(se_t),
            "student_delta": _clean_float(st_t - scalar_override),
            "student_gain_pct": _clean_float(100.0 * (scalar_override - st_t) / max(scalar_override, 1e-6)),
            "search_delta": _clean_float(se_t - scalar_override),
            "student_beats": bool(st_t < scalar_override),
            "search_beats": bool(se_t < scalar_override),
            "per_suite": per_suite,
        }

    # ------------------------------------------------------------------
    # Mode 3: Default single-suite canonical constant (`dev-linear-12x5`, 720, n_scale=1.0)
    # ------------------------------------------------------------------
    ref_source = "default_linear_12x5_constant"
    provenance = provenance_override or default_provenance
    ref_const = float(default_linear_12x5)

    for sname, sl in suite_losses.items():
        st_s = float(sl["student"])
        se_s = float(sl["search"])
        eval_p_s = _extract_suite_eval_protocol(rd, sname, eval_protocol)
        ok_s, mism_s = _check_canonical_linear_12x5_protocol(sname, eval_p_s)
        if ok_s:
            matched_suites.append(sname)
            per_suite[sname] = {
                "ref": _clean_float(ref_const),
                "student_loss": _clean_float(st_s),
                "search_loss": _clean_float(se_s),
                "protocol_exact_match": True,
                "comparable": True,
                "incomparable_reason": None,
                "student_delta": _clean_float(st_s - ref_const),
                "student_gain_pct": _clean_float(100.0 * (ref_const - st_s) / max(ref_const, 1e-6)),
                "search_delta": _clean_float(se_s - ref_const),
                "student_beats": bool(st_s < ref_const),
                "search_beats": bool(se_s < ref_const),
            }
        else:
            unmatched_suites.append(sname)
            reason_s = (
                f"default {side_name} constant ({ref_const:.4f} on {PRIMARY_REF_SUITE}) incomparable: "
                + "; ".join(mism_s)
            )
            per_suite[sname] = {
                "ref": _clean_float(ref_const) if sname == PRIMARY_REF_SUITE else None,
                "student_loss": _clean_float(st_s),
                "search_loss": _clean_float(se_s),
                "protocol_exact_match": False,
                "comparable": False,
                "incomparable_reason": reason_s,
                "student_delta": None,
                "student_gain_pct": None,
                "search_delta": None,
                "student_beats": None,
                "search_beats": None,
            }

    if canonical_720_ok and PRIMARY_REF_SUITE in suite_losses:
        st_p = float(suite_losses[PRIMARY_REF_SUITE]["student"])
        se_p = float(suite_losses[PRIMARY_REF_SUITE]["search"])
        return {
            "ref_source": ref_source,
            "provenance": provenance,
            "ref_suite": PRIMARY_REF_SUITE,
            "matched_suites": matched_suites,
            "unmatched_suites": unmatched_suites,
            "protocol_exact_match": True,
            "canonical_720_protocol_match": True,
            "explicit_override_used": False,
            "comparable": True,
            "incomparable_reason": None,
            "ref_val": _clean_float(ref_const),
            "student_loss_ref_suite": _clean_float(st_p),
            "search_loss_ref_suite": _clean_float(se_p),
            "student_delta": _clean_float(st_p - ref_const),
            "student_gain_pct": _clean_float(100.0 * (ref_const - st_p) / max(ref_const, 1e-6)),
            "search_delta": _clean_float(se_p - ref_const),
            "student_beats": bool(st_p < ref_const),
            "search_beats": bool(se_p < ref_const),
            "per_suite": per_suite,
        }

    incomp_reason = (
        f"default {side_name} constant ({ref_const:.4f} on {PRIMARY_REF_SUITE} @ "
        f"steps=720, n_scale=1.0, units='physical', calm=False, seed={DEFAULT_REF_PROTOCOL_SEED_LINEAR_12X5}) "
        f"is incomparable: {'; '.join(canonical_mismatches)}"
    )
    return {
        "ref_source": ref_source,
        "provenance": provenance,
        "ref_suite": canon_suite_target,
        "matched_suites": [],
        "unmatched_suites": unmatched_suites,
        "protocol_exact_match": False,
        "canonical_720_protocol_match": False,
        "explicit_override_used": False,
        "comparable": False,
        "incomparable_reason": incomp_reason,
        "ref_val": _clean_float(ref_const),
        "student_loss_ref_suite": _clean_float(rd["ref_student_loss"]),
        "search_loss_ref_suite": _clean_float(rd["ref_search_loss"]),
        "student_delta": None,
        "student_gain_pct": None,
        "search_delta": None,
        "student_beats": None,
        "search_beats": None,
        "per_suite": per_suite,
    }


def _merge_per_suite_references(
    omni_side: Mapping[str, Any],
    hold_side: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Combine OmniPlan and Hold per-suite reference entries into one clean per-suite map."""
    o_ps: Mapping[str, Mapping[str, Any]] = omni_side.get("per_suite") or {}
    h_ps: Mapping[str, Mapping[str, Any]] = hold_side.get("per_suite") or {}
    suites_ordered: list[str] = list(o_ps.keys())
    for s in h_ps.keys():
        if s not in suites_ordered:
            suites_ordered.append(s)

    merged: dict[str, dict[str, Any]] = {}
    for s in suites_ordered:
        oe = o_ps.get(s) or {}
        he = h_ps.get(s) or {}
        merged[s] = {
            "suite": s,
            "student_loss": oe.get("student_loss", he.get("student_loss")),
            "search_loss": oe.get("search_loss", he.get("search_loss")),
            "protocol_exact_match": bool(oe.get("protocol_exact_match", False)),
            "incomparable_reason": oe.get("incomparable_reason"),
            "omniplan_ref": oe.get("ref"),
            "omniplan_comparable": bool(oe.get("comparable", False)),
            "student_vs_omniplan_delta": oe.get("student_delta"),
            "student_vs_omniplan_gain_pct": oe.get("student_gain_pct"),
            "search_vs_omniplan_delta": oe.get("search_delta"),
            "student_beats_omniplan": oe.get("student_beats"),
            "search_beats_omniplan": oe.get("search_beats"),
            "hold_ref": he.get("ref"),
            "hold_comparable": bool(he.get("comparable", False)),
            "hold_incomparable_reason": he.get("incomparable_reason"),
            "student_vs_hold_delta": he.get("student_delta"),
            "student_vs_hold_gain_pct": he.get("student_gain_pct"),
            "search_vs_hold_delta": he.get("search_delta"),
            "student_beats_hold": he.get("student_beats"),
            "search_beats_hold": he.get("search_beats"),
        }
    return merged


def compute_flywheel_verdict(
    round_reports: Sequence[Mapping[str, Any]],
    hold_ref: Optional[Union[float, Mapping[str, float]]] = None,
    omniplan_ref: Optional[Union[float, Mapping[str, float]]] = None,
    *,
    hold_suite_refs: Optional[Mapping[str, float]] = None,
    omniplan_suite_refs: Optional[Mapping[str, float]] = None,
    baseline_protocol: Optional[Mapping[str, Any]] = None,
    hold_baseline_protocol: Optional[Mapping[str, Any]] = None,
    eval_protocol: Optional[Mapping[str, Any]] = None,
    omniplan_label: str = "AIO M.2.30M.OmniPlan",
    omniplan_provenance: Optional[str] = None,
    hold_label: str = "Hold",
    hold_provenance: Optional[str] = None,
    min_retention_ratio: float = DEFAULT_MIN_RETENTION_RATIO,
    max_boundary_push_out_pct: float = DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT,
) -> dict[str, Any]:
    """Compute the Phase-1 Flywheel Verdict with THREE cleanly separated verdicts across `r0 .. r_last`.

    Separates:
      (A) `verdicts.search_improves_control`:
          Whether causal fork search strictly improves over the current policy without safe-rate
          regression under unseen future disturbances (`freeze_at(k)` + `resample_future_disturbances=True`).
      (B) `verdicts.student_independent_progress`:
          Search-OFF student progression across rounds (loss, worst-10% tail, trip rate, boundary
          push-out) plus descriptive `retention_trend_ratio = (loss(pi_k) - loss(pi_{k+1})) /
          (loss(pi_k) - loss(Search(pi_k)))`. NOTE: `retention_trend_ratio` is a descriptive trend
          ratio and is NOT standalone causal proof that the improvement came solely from
          self-distillation (see `attribution_caveat`).
      (C) `verdicts.vs_public_omniplan`:
          Strictly protocol-gated apples-to-apples comparison against live public
          `AIO M.2.30M.OmniPlan` (`M3rcyzzz/AIO1 @ 4eee8807456bc75cdd08a19050b1fedbe7ca795e`,
          `26.4990` on exact 720-step `n_scale=1.0` `dev-linear-12x5`) or a protocol-matched
          `dev_diag_720` baseline JSON. Never emits `student_beats_omniplan=True` on shrunk,
          shortened, non-physical, calm, different-seed, or mismatched multi-suite evaluations.

    Args:
        round_reports: Ordered sequence of per-round evaluation dicts (`r0, r1, ..., r_last`).
        hold_ref: Optional Hold baseline loss (calibrated scalar or `{suite: loss}`; omit for canonical
            `63.4517` on exact 720-step `dev-linear-12x5` with strict protocol guard).
        omniplan_ref: Optional `AIO M.2.30M.OmniPlan` baseline loss (calibrated scalar or `{suite: loss}`;
            omit for canonical `26.4990` on exact 720-step `dev-linear-12x5` with strict protocol guard).
        hold_suite_refs: Optional per-suite Hold reference dict `{suite_name: mean_loss}`.
        omniplan_suite_refs: Optional per-suite OmniPlan reference dict `{suite_name: mean_loss}`.
        baseline_protocol: Optional protocol metadata dict from a verified OmniPlan `dev_diag_720` JSON.
        hold_baseline_protocol: Optional protocol metadata dict from a verified Hold `dev_diag_720` JSON.
        eval_protocol: Optional evaluation protocol dict (`steps, n_scale, units, calm, seeds, n_units`).
        min_retention_ratio: Threshold for descriptive `retention_trend_ratio` (default `0.20`).
        max_boundary_push_out_pct: Maximum permitted final-student boundary push-out rate % (default `15.0%`).
    """
    if not round_reports:
        raise ValueError("round_reports must contain at least one round")

    rounds = [_extract_round_summary(r, i) for i, r in enumerate(round_reports)]
    n_rounds = len(rounds)

    # Detect blind/unpaired suites & causal unseen-future-disturbance flags across rounds
    blind_suite_evaluated = False
    causal_frozen_flags: list[bool] = []
    resample_flags: list[bool] = []
    blind_bw_flags: list[bool] = []
    for rd in rounds:
        for sname, sdict in rd["suite_raw"].items():
            se_s = sdict.get("search") if isinstance(sdict, Mapping) else None
            st_s = sdict.get("student") if isinstance(sdict, Mapping) else None
            is_blind_s = (
                sname == "dev-blind-12x5"
                or bool((st_s or {}).get("unpaired", False))
                or bool((se_s or {}).get("unpaired", False))
            )
            if is_blind_s:
                blind_suite_evaluated = True
                if isinstance(se_s, Mapping) and se_s.get("n_belief_worlds") is not None:
                    blind_bw_flags.append(int(se_s["n_belief_worlds"]) >= 2)
            if isinstance(se_s, Mapping):
                if se_s.get("causal_frozen_verified") is not None:
                    causal_frozen_flags.append(bool(se_s["causal_frozen_verified"]))
                if se_s.get("resample_future_disturbances") is not None:
                    resample_flags.append(bool(se_s["resample_future_disturbances"]))
        if rd["search"].get("causal_frozen_verified") is not None:
            causal_frozen_flags.append(bool(rd["search"]["causal_frozen_verified"]))
        if rd["search"].get("resample_future_disturbances") is not None:
            resample_flags.append(bool(rd["search"]["resample_future_disturbances"]))

    # ------------------------------------------------------------------
    # Metric 1: search_gain (per round k)
    # ------------------------------------------------------------------
    per_round_metrics: list[dict[str, Any]] = []
    m1_fail_reasons: list[str] = []
    safe_preserved_all = True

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

        if not safe_preserved:
            safe_preserved_all = False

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

        omni_eval = _evaluate_baseline_side_for_round(
            side_name="omniplan",
            default_linear_12x5=DEFAULT_OMNIPLAN_REF_LINEAR_12X5,
            default_provenance=DEFAULT_OMNIPLAN_PROVENANCE,
            scalar_or_map_ref=omniplan_ref,
            suite_refs=omniplan_suite_refs,
            base_protocol=baseline_protocol,
            provenance_override=omniplan_provenance,
            rd=rd,
            eval_protocol=eval_protocol,
        )
        hold_eval = _evaluate_baseline_side_for_round(
            side_name="hold",
            default_linear_12x5=DEFAULT_HOLD_REF_LINEAR_12X5,
            default_provenance=DEFAULT_HOLD_PROVENANCE,
            scalar_or_map_ref=hold_ref,
            suite_refs=hold_suite_refs,
            base_protocol=hold_baseline_protocol,
            provenance_override=hold_provenance,
            rd=rd,
            eval_protocol=eval_protocol,
        )
        per_suite_refs = _merge_per_suite_references(omni_eval, hold_eval)

        st_po_full = _clean_float(st_m.get("boundary_push_out_rate_pct"))
        st_po_late = _clean_float(st_m.get("boundary_push_out_rate_384_720_pct"))
        se_po_full = _clean_float(se_m.get("boundary_push_out_rate_pct"))
        se_po_late = _clean_float(se_m.get("boundary_push_out_rate_384_720_pct"))

        vs_ref_dict: dict[str, Any] = {
            "ref_suite": omni_eval["ref_suite"],
            "hold_ref_suite": hold_eval["ref_suite"],
            "matched_suites": list(omni_eval["matched_suites"]),
            "unmatched_suites": list(omni_eval["unmatched_suites"]),
            "protocol_exact_match": bool(omni_eval["protocol_exact_match"]),
            "canonical_720_protocol_match": bool(omni_eval["canonical_720_protocol_match"]),
            "incomparable_reason": omni_eval["incomparable_reason"],
            "omniplan_protocol_exact_match": bool(omni_eval["protocol_exact_match"]),
            "omniplan_comparable": bool(omni_eval["comparable"]),
            "omniplan_incomparable_reason": omni_eval["incomparable_reason"],
            "omniplan_ref_source": omni_eval["ref_source"],
            "omniplan_provenance": omni_eval["provenance"],
            "omniplan_explicit_override": bool(omni_eval["explicit_override_used"]),
            "hold_protocol_exact_match": bool(hold_eval["protocol_exact_match"]),
            "hold_comparable": bool(hold_eval["comparable"]),
            "hold_incomparable_reason": hold_eval["incomparable_reason"],
            "hold_ref_source": hold_eval["ref_source"],
            "hold_explicit_override": bool(hold_eval["explicit_override_used"]),
            "hold_ref": hold_eval["ref_val"],
            "omniplan_ref": omni_eval["ref_val"],
            "student_loss_ref_suite": omni_eval["student_loss_ref_suite"],
            "search_loss_ref_suite": omni_eval["search_loss_ref_suite"],
            "student_loss_hold_ref_suite": hold_eval["student_loss_ref_suite"],
            "search_loss_hold_ref_suite": hold_eval["search_loss_ref_suite"],
            "student_vs_hold_delta": hold_eval["student_delta"],
            "student_vs_hold_gain_pct": hold_eval["student_gain_pct"],
            "search_vs_hold_delta": hold_eval["search_delta"],
            "student_vs_omniplan_delta": omni_eval["student_delta"],
            "student_vs_omniplan_gain_pct": omni_eval["student_gain_pct"],
            "search_vs_omniplan_delta": omni_eval["search_delta"],
            "student_beats_hold": hold_eval["student_beats"],
            "search_beats_hold": hold_eval["search_beats"],
            "student_beats_omniplan": omni_eval["student_beats"],
            "search_beats_omniplan": omni_eval["search_beats"],
            "per_suite": per_suite_refs,
        }

        per_round_metrics.append(
            {
                "round_idx": rd["round_idx"],
                "label": rd["label"],
                "checkpoint_step": rd["checkpoint_step"],
                "student_loss": _clean_float(s_loss),
                "search_loss": _clean_float(q_loss),
                "student_worst10_loss": _clean_float(st_m.get("worst10_loss")),
                "search_worst10_loss": _clean_float(se_m.get("worst10_loss")),
                "student_p90_loss": _clean_float(st_m.get("p90_loss")),
                "search_p90_loss": _clean_float(se_m.get("p90_loss")),
                "search_delta": _clean_float(search_delta),
                "search_gain_abs": _clean_float(search_gain_abs),
                "search_gain_pct": _clean_float(search_gain_pct),
                "student_in_band_pct": _clean_float(st_m.get("in_band_pct")),
                "search_in_band_pct": _clean_float(se_m.get("in_band_pct")),
                "student_safe_rate_pct": st_safe,
                "search_safe_rate_pct": se_safe,
                "safe_delta_pct": _clean_float(safe_delta),
                "student_trip_rate_pct": _clean_float(st_m.get("trip_rate_pct")),
                "search_trip_rate_pct": _clean_float(se_m.get("trip_rate_pct")),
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
                "vs_references": vs_ref_dict,
            }
        )

    m1_rounds_passed = sum(1 for r in per_round_metrics if r["metric1_round_pass"])
    metric1_pass = bool(n_rounds >= 1 and m1_rounds_passed == n_rounds)

    # ------------------------------------------------------------------
    # Metric 2: descriptive retention_trend_ratio (per transition k -> k+1)
    # ------------------------------------------------------------------
    transitions: list[dict[str, Any]] = []
    valid_retentions: list[float] = []
    m2_fail_reasons: list[str] = []

    if n_rounds < 2:
        m2_fail_reasons.append(
            "requires at least 2 checkpoints/rounds to measure search-OFF student progression and retention_trend_ratio"
        )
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
                    "retention_trend_ratio": _clean_float(retention_ratio),
                    "retention_trend_pct": _clean_float(100.0 * retention_ratio),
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
                f"mean retention_trend_ratio {0.0 if mean_retention_ratio is None else 100.0 * mean_retention_ratio:.1f}% "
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
    student_prog_fail_reasons: list[str] = list(m2_fail_reasons)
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
        student_not_stalled = st_losses[-1] < st_losses[-2] - 1e-9
        student_compounding = bool(student_overall_improved and student_not_stalled)
        search_compounding = bool(search_overall_improved)

        last_po_full = per_round_metrics[-1]["student_boundary_push_out_rate_pct"]
        last_po_late = per_round_metrics[-1]["student_boundary_push_out_rate_384_720_pct"]
        po_full_ok = (last_po_full is None) or (float(last_po_full) < float(max_boundary_push_out_pct))
        po_late_ok = (last_po_late is None) or (float(last_po_late) < float(max_boundary_push_out_pct))
        boundary_controlled = bool(po_full_ok and po_late_ok)

        if not student_overall_improved:
            msg = f"student did not improve overall from r0 ({st_losses[0]:.4f}) to r_last ({st_losses[-1]:.4f})"
            m3_fail_reasons.append(msg)
            if msg not in student_prog_fail_reasons:
                student_prog_fail_reasons.append(msg)
        elif not student_not_stalled:
            msg = f"student stalled on final transition ({st_losses[-2]:.4f} -> {st_losses[-1]:.4f})"
            m3_fail_reasons.append(msg)
            student_prog_fail_reasons.append(msg)
        if not search_overall_improved:
            m3_fail_reasons.append(
                f"search did not improve overall from r0 ({se_losses[0]:.4f}) to r_last ({se_losses[-1]:.4f})"
            )
        if not po_full_ok:
            msg = f"final student full boundary_push_out_rate_pct={last_po_full:.2f}% >= {max_boundary_push_out_pct:.1f}%"
            m3_fail_reasons.append(msg)
            student_prog_fail_reasons.append(msg)
        if not po_late_ok:
            msg = (
                f"final student 384-720 boundary_push_out_rate_pct={last_po_late:.2f}% "
                f">= {max_boundary_push_out_pct:.1f}%"
            )
            m3_fail_reasons.append(msg)
            student_prog_fail_reasons.append(msg)

        metric3_pass = bool(student_compounding and search_compounding and boundary_controlled)

    flywheel_pass = bool(metric1_pass and metric2_pass and metric3_pass)

    # ------------------------------------------------------------------
    # Separated Verdict A, Verdict B, Verdict C
    # ------------------------------------------------------------------
    r0_m = per_round_metrics[0]
    r_last_m = per_round_metrics[-1]
    vr_last = r_last_m["vs_references"]

    def _opt_diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return _clean_float(float(a) - float(b))

    # (A) search_improves_control
    causal_verified: Optional[bool] = (
        all(causal_frozen_flags) if causal_frozen_flags else None
    )
    resample_verified: Optional[bool] = (
        all(resample_flags) if resample_flags else None
    )
    blind_bw_verified: Optional[bool] = (
        all(blind_bw_flags) if blind_bw_flags else None
    )
    verdict_a_search: dict[str, Any] = {
        "pass": metric1_pass,
        "status": "PASS" if metric1_pass else "FAIL",
        "rounds_passed": int(m1_rounds_passed),
        "n_rounds": n_rounds,
        "mean_search_gain_pct": _clean_float(_mean_finite([r["search_gain_pct"] for r in per_round_metrics])),
        "min_search_gain_pct": _clean_float(min(float(r["search_gain_pct"]) for r in per_round_metrics)),
        "mean_search_delta": _clean_float(_mean_finite([r["search_delta"] for r in per_round_metrics])),
        "safe_rate_preserved_all_rounds": bool(safe_preserved_all),
        "causal_zero_future_leakage_verified": causal_verified,
        "unseen_future_disturbance_robustness": {
            "resample_future_disturbances_enforced": resample_verified,
            "blind_pomdp_belief_worlds_enforced": blind_bw_verified,
            "note": (
                "Fork search evaluates candidate actions on batch.freeze_at(k) with "
                "resample_future_disturbances=True so gains must survive unseen future disturbances."
            ),
        },
        "failure_reasons": list(m1_fail_reasons),
    }

    # (B) student_independent_progress (search-OFF progression + descriptive retention_trend_ratio)
    st_loss_r0 = float(r0_m["student_loss"])
    st_loss_last = float(r_last_m["student_loss"])
    st_loss_delta = st_loss_r0 - st_loss_last
    st_loss_gain_pct = 100.0 * st_loss_delta / max(st_loss_r0, 1e-6)
    student_prog_pass = bool(n_rounds >= 2 and student_compounding and boundary_controlled and metric2_pass)
    student_prog_status = (
        "PASS"
        if student_prog_pass
        else ("INSUFFICIENT_ROUNDS" if n_rounds < 2 else "FAIL")
    )
    verdict_b_student: dict[str, Any] = {
        "pass": student_prog_pass,
        "status": student_prog_status,
        "search_off_deploy_only": True,
        "n_rounds": n_rounds,
        "student_loss_r0": _clean_float(st_loss_r0),
        "student_loss_last": _clean_float(st_loss_last),
        "student_loss_delta": _clean_float(st_loss_delta),
        "student_loss_gain_pct": _clean_float(st_loss_gain_pct),
        "student_monotonic_improving": student_monotonic,
        "student_not_stalled": student_not_stalled,
        "student_compounding": student_compounding,
        "search_compounding": search_compounding,
        "student_worst10_loss_r0": r0_m["student_worst10_loss"],
        "student_worst10_loss_last": r_last_m["student_worst10_loss"],
        "student_worst10_loss_delta": _opt_diff(r0_m["student_worst10_loss"], r_last_m["student_worst10_loss"]),
        "student_p90_loss_r0": r0_m["student_p90_loss"],
        "student_p90_loss_last": r_last_m["student_p90_loss"],
        "student_p90_loss_delta": _opt_diff(r0_m["student_p90_loss"], r_last_m["student_p90_loss"]),
        "student_trip_rate_r0_pct": r0_m["student_trip_rate_pct"],
        "student_trip_rate_last_pct": r_last_m["student_trip_rate_pct"],
        "student_trip_rate_delta_pct": _opt_diff(r_last_m["student_trip_rate_pct"], r0_m["student_trip_rate_pct"]),
        "student_safe_rate_r0_pct": r0_m["student_safe_rate_pct"],
        "student_safe_rate_last_pct": r_last_m["student_safe_rate_pct"],
        "student_safe_rate_delta_pct": _opt_diff(r_last_m["student_safe_rate_pct"], r0_m["student_safe_rate_pct"]),
        "student_boundary_push_out_full_r0_pct": r0_m["student_boundary_push_out_rate_pct"],
        "student_boundary_push_out_full_last_pct": last_po_full,
        "student_boundary_push_out_late_r0_pct": r0_m["student_boundary_push_out_rate_384_720_pct"],
        "student_boundary_push_out_late_last_pct": last_po_late,
        "boundary_controlled": boundary_controlled,
        "max_boundary_push_out_pct": float(max_boundary_push_out_pct),
        "retention_trend_ratio_mean": _clean_float(mean_retention_ratio),
        "retention_trend_ratio_min": _clean_float(min_retention_observed),
        "retention_trend_pct_mean": _clean_float(
            100.0 * mean_retention_ratio if mean_retention_ratio is not None else None
        ),
        "retention_trend_threshold": float(min_retention_ratio),
        "retention_trend_meets_threshold": bool(metric2_pass),
        "attribution_caveat": DISTILLATION_ATTRIBUTION_CAVEAT,
        "failure_reasons": student_prog_fail_reasons,
    }

    # (C) vs_public_omniplan (strictly gated apples-to-apples comparison)
    omni_comp = bool(vr_last["omniplan_comparable"])
    final_st_beats_omni = vr_last["student_beats_omniplan"]
    final_se_beats_omni = vr_last["search_beats_omniplan"]
    if not omni_comp:
        vs_omni_status = "INCOMPARABLE"
    elif final_st_beats_omni is True:
        vs_omni_status = "STUDENT_BEATS_OMNIPLAN"
    elif final_se_beats_omni is True:
        vs_omni_status = "SEARCH_ONLY_BEATS_OMNIPLAN"
    else:
        vs_omni_status = "BELOW_OMNIPLAN"

    per_suite_final = vr_last["per_suite"]
    comparable_suite_entries = [e for e in per_suite_final.values() if e.get("omniplan_comparable")]
    suites_st_beats = [e["suite"] for e in comparable_suite_entries if e.get("student_beats_omniplan") is True]
    suites_se_beats = [e["suite"] for e in comparable_suite_entries if e.get("search_beats_omniplan") is True]

    verdict_c_omniplan: dict[str, Any] = {
        "comparable": omni_comp,
        "protocol_exact_match": bool(vr_last["protocol_exact_match"]),
        "canonical_720_protocol_match": bool(vr_last["canonical_720_protocol_match"]),
        "incomparable_reason": vr_last["incomparable_reason"],
        "status": vs_omni_status,
        "baseline_label": omniplan_label,
        "baseline_provenance": vr_last["omniplan_provenance"],
        "ref_source": vr_last["omniplan_ref_source"],
        "ref_suite": vr_last["ref_suite"],
        "matched_suites": list(vr_last["matched_suites"]),
        "unmatched_suites": list(vr_last["unmatched_suites"]),
        "n_comparable_suites": len(comparable_suite_entries),
        "suites_student_beats_omniplan": suites_st_beats,
        "suites_search_beats_omniplan": suites_se_beats,
        "all_comparable_suites_student_beats_omniplan": (
            bool(len(suites_st_beats) == len(comparable_suite_entries))
            if comparable_suite_entries
            else None
        ),
        "omniplan_ref": vr_last["omniplan_ref"],
        "hold_ref": vr_last["hold_ref"],
        "hold_comparable": bool(vr_last["hold_comparable"]),
        "hold_incomparable_reason": vr_last["hold_incomparable_reason"],
        "final_round_label": r_last_m["label"],
        "final_student_loss": vr_last["student_loss_ref_suite"],
        "final_search_loss": vr_last["search_loss_ref_suite"],
        "final_student_vs_omniplan_delta": vr_last["student_vs_omniplan_delta"],
        "final_student_vs_omniplan_gain_pct": vr_last["student_vs_omniplan_gain_pct"],
        "final_search_vs_omniplan_delta": vr_last["search_vs_omniplan_delta"],
        "final_student_beats_omniplan": final_st_beats_omni,
        "final_search_beats_omniplan": final_se_beats_omni,
        "final_student_beats_hold": vr_last["student_beats_hold"],
        "final_search_beats_hold": vr_last["search_beats_hold"],
        "per_suite_final": per_suite_final,
    }

    eval_proto_summary = _extract_suite_eval_protocol(rounds[0], vr_last["ref_suite"], eval_protocol)

    verdict: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "flywheel_pass": flywheel_pass,
        "status": "PASS" if flywheel_pass else "FAIL",
        "n_rounds": n_rounds,
        "eval_protocol": eval_proto_summary,
        "thresholds": {
            "min_retention_ratio": float(min_retention_ratio),
            "max_boundary_push_out_pct": float(max_boundary_push_out_pct),
        },
        "references": {
            "ref_suite": vr_last["ref_suite"],
            "hold_ref_suite": vr_last["hold_ref_suite"],
            "matched_suites": list(vr_last["matched_suites"]),
            "unmatched_suites": list(vr_last["unmatched_suites"]),
            "protocol_exact_match": bool(vr_last["protocol_exact_match"]),
            "canonical_720_protocol_match": bool(vr_last["canonical_720_protocol_match"]),
            "incomparable_reason": vr_last["incomparable_reason"],
            "omniplan_comparable": bool(vr_last["omniplan_comparable"]),
            "omniplan_ref_source": vr_last["omniplan_ref_source"],
            "omniplan_provenance": vr_last["omniplan_provenance"],
            "hold_comparable": bool(vr_last["hold_comparable"]),
            "hold_incomparable_reason": vr_last["hold_incomparable_reason"],
            "hold_ref_source": vr_last["hold_ref_source"],
            "hold_ref": vr_last["hold_ref"],
            "omniplan_ref": vr_last["omniplan_ref"],
            "hold_label": hold_label,
            "omniplan_label": omniplan_label,
        },
        "verdicts": {
            "search_improves_control": verdict_a_search,
            "student_independent_progress": verdict_b_student,
            "vs_public_omniplan": verdict_c_omniplan,
        },
        "attribution_caveat": DISTILLATION_ATTRIBUTION_CAVEAT,
        "blind_suite_evaluated": bool(blind_suite_evaluated),
        "blind_attribution_note": BLIND_CONTROL_ATTRIBUTION_NOTE,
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
            "mean_retention_trend_ratio": _clean_float(mean_retention_ratio),
            "mean_retention_trend_pct": _clean_float(
                100.0 * mean_retention_ratio if mean_retention_ratio is not None else None
            ),
            "min_retention_trend_ratio": _clean_float(min_retention_observed),
            "attribution_caveat": DISTILLATION_ATTRIBUTION_CAVEAT,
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
            "student_overall_delta": _clean_float(st_loss_delta),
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
    hold_suite_refs: Optional[Mapping[str, float]] = None,
    omniplan_suite_refs: Optional[Mapping[str, float]] = None,
    baseline_json: Optional[Union[str, Path, Mapping[str, Any]]] = None,
    hold_baseline_json: Optional[Union[str, Path, Mapping[str, Any]]] = None,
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

    # Optional verified dev_diag_720 baseline JSON loading
    eff_omni_suite_refs: Optional[dict[str, float]] = (
        dict(omniplan_suite_refs) if omniplan_suite_refs is not None else None
    )
    eff_hold_suite_refs: Optional[dict[str, float]] = (
        dict(hold_suite_refs) if hold_suite_refs is not None else None
    )
    eff_omni_proto: Optional[Mapping[str, Any]] = None
    eff_hold_proto: Optional[Mapping[str, Any]] = None
    eff_omni_label = "AIO M.2.30M.OmniPlan"
    eff_omni_prov: Optional[str] = None
    eff_hold_label = "Hold"
    eff_hold_prov: Optional[str] = None

    if baseline_json is not None:
        loaded_base = load_baseline_references_from_json(baseline_json)
        if loaded_base["omniplan_suite_refs"] is not None:
            merged_o = dict(loaded_base["omniplan_suite_refs"])
            if eff_omni_suite_refs is not None:
                merged_o.update(eff_omni_suite_refs)
            eff_omni_suite_refs = merged_o
            eff_omni_proto = loaded_base["omniplan_protocol"]
            eff_omni_label = str(loaded_base["omniplan_label"])
            eff_omni_prov = loaded_base["omniplan_provenance"]
        if loaded_base["hold_suite_refs"] is not None:
            merged_h = dict(loaded_base["hold_suite_refs"])
            if eff_hold_suite_refs is not None:
                merged_h.update(eff_hold_suite_refs)
            eff_hold_suite_refs = merged_h
            eff_hold_proto = loaded_base["hold_protocol"]
            eff_hold_label = str(loaded_base["hold_label"])
            eff_hold_prov = loaded_base["hold_provenance"]

    if hold_baseline_json is not None:
        loaded_hold = load_baseline_references_from_json(hold_baseline_json)
        h_refs_loaded = loaded_hold["hold_suite_refs"] or loaded_hold["omniplan_suite_refs"]
        h_proto_loaded = loaded_hold["hold_protocol"] or loaded_hold["omniplan_protocol"]
        if h_refs_loaded is not None:
            merged_h2 = dict(h_refs_loaded)
            if eff_hold_suite_refs is not None:
                merged_h2.update(eff_hold_suite_refs)
            eff_hold_suite_refs = merged_h2
            eff_hold_proto = h_proto_loaded
            eff_hold_label = str(loaded_hold["hold_label"])
            eff_hold_prov = loaded_hold["hold_provenance"] or loaded_hold["omniplan_provenance"]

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

    eval_protocol: dict[str, Any] = {
        "suites": list(suite_list),
        "steps": int(steps),
        "n_scale": float(n_scale),
        "units": str(units),
        "calm": bool(calm),
        "seeds": {sname: int(DEV_DIAG_SUITES[sname].seed) for sname in suite_list},
        "n_units": {sname: int(batches[sname].n) for sname in suite_list},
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
            st_res["n_scale"] = float(n_scale)
            se_res["n_scale"] = float(n_scale)
            suite_entry: dict[str, Any] = {"student": st_res, "search": se_res}
            if spec.unpaired or sname == "dev-blind-12x5":
                suite_entry["blind_attribution_note"] = BLIND_CONTROL_ATTRIBUTION_NOTE
            per_suite[sname] = suite_entry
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
                "protocol": dict(eval_protocol),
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
        hold_suite_refs=eff_hold_suite_refs,
        omniplan_suite_refs=eff_omni_suite_refs,
        baseline_protocol=eff_omni_proto,
        hold_baseline_protocol=eff_hold_proto,
        eval_protocol=eval_protocol,
        omniplan_label=eff_omni_label,
        omniplan_provenance=eff_omni_prov,
        hold_label=eff_hold_label,
        hold_provenance=eff_hold_prov,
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
            "baseline_json": str(baseline_json) if isinstance(baseline_json, (str, Path)) else None,
            "hold_baseline_json": str(hold_baseline_json) if isinstance(hold_baseline_json, (str, Path)) else None,
            "min_retention_ratio": float(min_retention_ratio),
            "max_boundary_push_out_pct": float(max_boundary_push_out_pct),
        },
        "rounds": round_reports,
        "verdict": verdict,
        "verdicts": verdict["verdicts"],
        "attribution_caveat": DISTILLATION_ATTRIBUTION_CAVEAT,
        "blind_attribution_note": BLIND_CONTROL_ATTRIBUTION_NOTE,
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


def _fmt_ref_delta(val: Optional[float], comparable: bool, prec: int = 2) -> str:
    if not comparable:
        return "incomp."
    return _fmt_opt(val, prec, "", signed=True)


def format_flywheel_markdown(report_or_verdict: Mapping[str, Any]) -> str:
    """Emit a crisp Markdown report separating Verdicts A/B/C with strict baseline protocol guards."""
    is_full = "verdict" in report_or_verdict and isinstance(report_or_verdict["verdict"], Mapping)
    verdict: Mapping[str, Any] = report_or_verdict["verdict"] if is_full else report_or_verdict
    rounds_full: Optional[Sequence[Mapping[str, Any]]] = (
        report_or_verdict.get("rounds") if is_full else None
    )

    refs = verdict["references"]
    h_ref_str = _fmt_opt(refs.get("hold_ref"), 4)
    o_ref_str = _fmt_opt(refs.get("omniplan_ref"), 4)
    ref_suite = str(refs["ref_suite"])
    omni_label = str(refs.get("omniplan_label") or "AIO M.2.30M.OmniPlan")
    hold_label = str(refs.get("hold_label") or "Hold")

    verdicts_sep = verdict["verdicts"]
    va = verdicts_sep["search_improves_control"]
    vb = verdicts_sep["student_independent_progress"]
    vc = verdicts_sep["vs_public_omniplan"]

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
            f"**Units**: `{cfg.get('units')}` | **calm**: `{cfg.get('calm')}` | "
            f"**Search**: `K={cfg.get('search_candidates')}, H={cfg.get('search_horizon')}, stride={cfg.get('search_stride')}`"
        )
    lines.append(
        f"- **Baselines (`{ref_suite}`)**: `{hold_label} = {h_ref_str}` | "
        f"`{omni_label} = {o_ref_str}` | "
        f"`protocol_exact_match={refs.get('protocol_exact_match')}`"
    )
    if refs.get("omniplan_provenance"):
        lines.append(f"- **OmniPlan Provenance**: {refs['omniplan_provenance']}")
    if not refs.get("omniplan_comparable") and refs.get("incomparable_reason"):
        lines.append(f"- **Baseline Guard (`INCOMPARABLE`)**: {refs['incomparable_reason']}")
    lines.append("")

    # Three cleanly separated verdicts
    lines.append("### Separated Scientific Verdicts")
    lines.append("")
    lines.append("| Verdict | Status | Key Evidence | Scope / Caveat |")
    lines.append("| :--- | :---: | :--- | :--- |")
    unseen_res = va["unseen_future_disturbance_robustness"].get("resample_future_disturbances_enforced")
    lines.append(
        f"| **(A) `search_improves_control`** | **{va['status']}** | "
        f"mean gain `{_fmt_opt(va['mean_search_gain_pct'], 2, '%', signed=True)}` "
        f"(min `{_fmt_opt(va['min_search_gain_pct'], 2, '%', signed=True)}`), "
        f"`{va['rounds_passed']}/{va['n_rounds']}` rounds | "
        f"safe_preserved=`{va['safe_rate_preserved_all_rounds']}`, "
        f"resample_future_disturbances=`{unseen_res}` |"
    )
    lines.append(
        f"| **(B) `student_independent_progress` (Search-OFF)** | **{vb['status']}** | "
        f"loss `{_fmt_opt(vb['student_loss_r0'], 3)}` -> `{_fmt_opt(vb['student_loss_last'], 3)}` "
        f"(Δ `{_fmt_opt(vb['student_loss_delta'], 3, '', signed=True)}`), "
        f"worst10 `{_fmt_opt(vb['student_worst10_loss_r0'], 2)}` -> `{_fmt_opt(vb['student_worst10_loss_last'], 2)}`, "
        f"trip `{_fmt_opt(vb['student_trip_rate_last_pct'], 1, '%')}`, "
        f"push_out `{_fmt_opt(vb['student_boundary_push_out_full_last_pct'], 2, '%')}` / "
        f"`{_fmt_opt(vb['student_boundary_push_out_late_last_pct'], 2, '%')}` | "
        f"descriptive `retention_trend_ratio` mean `{_fmt_opt(vb['retention_trend_pct_mean'], 1, '%')}` "
        f"(threshold `>= {100.0 * float(vb['retention_trend_threshold']):.0f}%`; NOT standalone causal proof) |"
    )
    if vc["comparable"]:
        vc_evidence = (
            f"`{vc['ref_suite']}` student `{_fmt_opt(vc['final_student_loss'], 3)}` vs "
            f"`{o_ref_str}` (Δ `{_fmt_opt(vc['final_student_vs_omniplan_delta'], 3, '', signed=True)}`), "
            f"search Δ `{_fmt_opt(vc['final_search_vs_omniplan_delta'], 3, '', signed=True)}`"
        )
        vc_scope = (
            f"matched suites: `{', '.join(vc['matched_suites']) or vc['ref_suite']}` | "
            f"student_beats=`{vc['final_student_beats_omniplan']}`, search_beats=`{vc['final_search_beats_omniplan']}`"
        )
    else:
        vc_evidence = f"student_beats=`None`, search_beats=`None` (strict protocol guard)"
        vc_scope = str(vc.get("incomparable_reason") or "eval protocol does not match baseline")
    lines.append(
        f"| **(C) `vs_public_omniplan`** | **{vc['status']}** | {vc_evidence} | {vc_scope} |"
    )
    lines.append("")
    lines.append(f"> **Attribution Caveat**: {vb['attribution_caveat']}")
    lines.append("")

    # Round-by-round table
    lines.append(f"### Round-by-Round Progression & Reference Check (`{ref_suite}`)")
    lines.append("")
    lines.append(
        f"| Round | Student Loss | Search Loss | Search Gain | Worst10 (St) | Safe% (St / Se) | Trip% (St) | "
        f"InBand% (St / Se) | PushOut% (Full / 384-720) | ClipEat% | vs {hold_label} ({h_ref_str}) | "
        f"vs {omni_label} ({o_ref_str}) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |")
    for r in verdict["rounds"]:
        vr = r["vs_references"]
        safe_pair = f"{_fmt_opt(r['student_safe_rate_pct'], 1)} / {_fmt_opt(r['search_safe_rate_pct'], 1)}"
        ib_pair = f"{_fmt_opt(r['student_in_band_pct'], 1)} / {_fmt_opt(r['search_in_band_pct'], 1)}"
        po_pair = (
            f"{_fmt_opt(r['student_boundary_push_out_rate_pct'], 2)} / "
            f"{_fmt_opt(r['student_boundary_push_out_rate_384_720_pct'], 2)}"
        )
        vs_h = _fmt_ref_delta(vr["student_vs_hold_delta"], bool(vr["hold_comparable"]), 2)
        vs_o = _fmt_ref_delta(vr["student_vs_omniplan_delta"], bool(vr["omniplan_comparable"]), 2)
        lines.append(
            f"| `{r['label']}` | {_fmt_opt(r['student_loss'], 3)} | {_fmt_opt(r['search_loss'], 3)} | "
            f"{_fmt_opt(r['search_gain_pct'], 2, '%', signed=True)} | "
            f"{_fmt_opt(r.get('student_worst10_loss'), 3)} | {safe_pair} | "
            f"{_fmt_opt(r.get('student_trip_rate_pct'), 1, '%')} | {ib_pair} | "
            f"{po_pair} | {_fmt_opt(r['student_clip_eat_frac_pct'], 1, '%')} | "
            f"{vs_h} | {vs_o} |"
        )
    lines.append("")

    # Transition table
    transitions = verdict.get("transitions") or []
    if transitions:
        lines.append("### Round-to-Round Descriptive Retention Trend (`r_k -> r_{k+1}`)")
        lines.append("")
        lines.append(
            "| Transition | Student ΔLoss | Search Gap @ `r_k` | Retention Trend % (descriptive) | Search ΔLoss | Status |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | :---: |")
        for tr in transitions:
            lines.append(
                f"| `{tr['from_label']}` -> `{tr['to_label']}` | "
                f"{_fmt_opt(tr['student_delta'], 3, '', signed=True)} | "
                f"{_fmt_opt(tr['search_gap_from'], 3)} | "
                f"{_fmt_opt(tr.get('retention_trend_pct', tr['retention_pct']), 1, '%')} | "
                f"{_fmt_opt(tr['search_delta_across_rounds'], 3, '', signed=True)} | "
                f"{'PASS' if tr['transition_retention_pass'] else 'WARN'} |"
            )
        lines.append("")

    # Optional per-suite breakdown when full report is available
    if rounds_full:
        suite_names = list(rounds_full[0].get("suites", {}).keys())
        if len(suite_names) > 1 or (vc.get("per_suite_final") and len(vc["per_suite_final"]) >= 1):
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

    # Per-suite final apples-to-apples OmniPlan comparison if >1 suites have per-suite entries
    per_suite_final = vc.get("per_suite_final") or {}
    if len(per_suite_final) > 1:
        lines.append(f"### Final-Round Per-Suite Comparison vs `{omni_label}`")
        lines.append("")
        lines.append("| Suite | Student Loss | Search Loss | OmniPlan Ref | vs OmniPlan (St) | Beats OmniPlan? | Protocol Match |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | :---: |")
        for sname, entry in per_suite_final.items():
            comp_s = bool(entry.get("omniplan_comparable"))
            beats_str = str(entry["student_beats_omniplan"]) if comp_s else "None (incomp.)"
            lines.append(
                f"| `{sname}` | {_fmt_opt(entry.get('student_loss'), 3)} | "
                f"{_fmt_opt(entry.get('search_loss'), 3)} | {_fmt_opt(entry.get('omniplan_ref'), 4)} | "
                f"{_fmt_ref_delta(entry.get('student_vs_omniplan_delta'), comp_s, 2)} | "
                f"{beats_str} | `{entry.get('protocol_exact_match')}` |"
            )
        lines.append("")

    # Blind-control attribution boundaries (`dev-blind-12x5`)
    if verdict.get("blind_suite_evaluated") or verdict.get("blind_attribution_note"):
        lines.append("### Blind-Control Attribution Boundary (`dev-blind-12x5`)")
        lines.append("")
        lines.append(f"> {verdict.get('blind_attribution_note', BLIND_CONTROL_ATTRIBUTION_NOTE)}")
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
    """Format a compact monospace terminal summary separating Verdicts A/B/C cleanly."""
    is_full = "verdict" in report_or_verdict and isinstance(report_or_verdict["verdict"], Mapping)
    verdict: Mapping[str, Any] = report_or_verdict["verdict"] if is_full else report_or_verdict
    refs = verdict["references"]
    h_ref_str = _fmt_opt(refs.get("hold_ref"), 4)
    o_ref_str = _fmt_opt(refs.get("omniplan_ref"), 4)
    verdicts_sep = verdict["verdicts"]
    va = verdicts_sep["search_improves_control"]
    vb = verdicts_sep["student_independent_progress"]
    vc = verdicts_sep["vs_public_omniplan"]

    lines: list[str] = []
    lines.append(
        f"=== AIO M.5 Three-Metric Flywheel Gate ({verdict.get('schema', SCHEMA_VERSION)}) | "
        f"FLYWHEEL GATE: {verdict['status']} ==="
    )
    if is_full:
        cfg = report_or_verdict.get("config", {})
        lines.append(
            f"Pure-DEV Only (frozen_eval_touched=False) | suites={','.join(cfg.get('suites', []))} | "
            f"steps={cfg.get('steps')} | n_scale={cfg.get('n_scale')} | units={cfg.get('units')} | "
            f"calm={cfg.get('calm')} | K={cfg.get('search_candidates')} H={cfg.get('search_horizon')} "
            f"stride={cfg.get('search_stride')}"
        )
    lines.append(
        f"Verdict A (search_improves_control):       {va['status']} "
        f"(mean_gain={_fmt_opt(va['mean_search_gain_pct'], 2, '%', signed=True)}, "
        f"rounds={va['rounds_passed']}/{va['n_rounds']})"
    )
    lines.append(
        f"Verdict B (student_independent_progress):  {vb['status']} "
        f"(search-OFF loss {_fmt_opt(vb['student_loss_r0'], 3)}->{_fmt_opt(vb['student_loss_last'], 3)}, "
        f"worst10={_fmt_opt(vb['student_worst10_loss_last'], 2)}, "
        f"trip={_fmt_opt(vb['student_trip_rate_last_pct'], 1, '%')}, "
        f"retention_trend={_fmt_opt(vb['retention_trend_pct_mean'], 1, '%')})"
    )
    if vc["comparable"]:
        lines.append(
            f"Verdict C (vs_public_omniplan):            {vc['status']} "
            f"(ref={vc['ref_suite']} OmniPlan={o_ref_str}, "
            f"st_delta={_fmt_opt(vc['final_student_vs_omniplan_delta'], 3, '', signed=True)}, "
            f"student_beats={vc['final_student_beats_omniplan']})"
        )
    else:
        lines.append(
            f"Verdict C (vs_public_omniplan):            INCOMPARABLE "
            f"(student_beats=None | {vc.get('incomparable_reason')})"
        )
    lines.append(
        f"Refs({refs['ref_suite']}): Hold={h_ref_str}, OmniPlan={o_ref_str} | "
        f"protocol_exact_match={refs.get('protocol_exact_match')}"
    )
    lines.append("")

    tbl_hdr = (
        f"{'Round':<16} {'StLoss':>8} {'SeLoss':>8} {'Gain%':>7} {'W10St':>7} "
        f"{'StSafe':>6} {'SeSafe':>6} {'Trip%':>6} {'InBnd%':>6} {'PO_Full':>7} {'PO_Late':>7} "
        f"{'ClipEat':>7} {'vsHold':>8} {'vsOmni':>8}"
    )
    lines.append(tbl_hdr)
    lines.append("-" * len(tbl_hdr))
    for r in verdict["rounds"]:
        vr = r["vs_references"]
        vs_h = _fmt_ref_delta(vr["student_vs_hold_delta"], bool(vr["hold_comparable"]), 2)
        vs_o = _fmt_ref_delta(vr["student_vs_omniplan_delta"], bool(vr["omniplan_comparable"]), 2)
        lines.append(
            f"{str(r['label']):<16} "
            f"{_fmt_opt(r['student_loss'], 3):>8} "
            f"{_fmt_opt(r['search_loss'], 3):>8} "
            f"{_fmt_opt(r['search_gain_pct'], 2, '%', signed=True):>7} "
            f"{_fmt_opt(r.get('student_worst10_loss'), 2):>7} "
            f"{_fmt_opt(r['student_safe_rate_pct'], 1):>6} "
            f"{_fmt_opt(r['search_safe_rate_pct'], 1):>6} "
            f"{_fmt_opt(r.get('student_trip_rate_pct'), 1):>6} "
            f"{_fmt_opt(r['student_in_band_pct'], 1):>6} "
            f"{_fmt_opt(r['student_boundary_push_out_rate_pct'], 2, '%'):>7} "
            f"{_fmt_opt(r['student_boundary_push_out_rate_384_720_pct'], 2, '%'):>7} "
            f"{_fmt_opt(r['student_clip_eat_frac_pct'], 1, '%'):>7} "
            f"{vs_h:>8} "
            f"{vs_o:>8}"
        )

    transitions = verdict.get("transitions") or []
    if transitions:
        lines.append("")
        lines.append("Round-to-Round Descriptive Retention Trend (NOT standalone causal distillation proof):")
        for tr in transitions:
            lines.append(
                f"  {tr['from_label']} -> {tr['to_label']}: "
                f"student_delta={_fmt_opt(tr['student_delta'], 3, '', signed=True)} | "
                f"search_gap={_fmt_opt(tr['search_gap_from'], 3)} | "
                f"retention_trend={_fmt_opt(tr.get('retention_trend_pct', tr['retention_pct']), 1, '%')} | "
                f"search_delta={_fmt_opt(tr['search_delta_across_rounds'], 3, '', signed=True)}"
            )

    lines.append("")
    lines.append(f"Attribution Caveat: {vb['attribution_caveat']}")
    if verdict.get("blind_suite_evaluated"):
        lines.append(f"Blind-Control Boundary: {verdict.get('blind_attribution_note', BLIND_CONTROL_ATTRIBUTION_NOTE)}")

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
    "DEFAULT_REF_PROTOCOL_SEED_LINEAR_12X5",
    "DEFAULT_REF_PROTOCOL_N_UNITS_LINEAR_12X5",
    "DEFAULT_HOLD_PROVENANCE",
    "DEFAULT_OMNIPLAN_PROVENANCE",
    "DISTILLATION_ATTRIBUTION_CAVEAT",
    "BLIND_CONTROL_ATTRIBUTION_NOTE",
    "DEFAULT_MIN_RETENTION_RATIO",
    "DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT",
    "BOUNDARY_Z_EPS",
    "BOUNDARY_A_EPS",
    "FlywheelSearchEvalConfig",
    "LoadedFlywheelCheckpoint",
    "load_baseline_references_from_json",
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
