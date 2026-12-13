"""Shared external-simulator benchmark harness for AIO1 and hflash reference controllers.

Strictly zero-leakage paired evaluation on any external black-box dynamic plant:
  - Hold       : zero MV move (0-point anchor)
  - StaticMPC  : hflash official DMC (frozen t=0 step-response model + offset-free observer + QP)
  - AIO1       : supplied checkpoint (`aio.interface.encode` + `aio.net`)
  - AIO1-blind : same AIO1 weights with pairing and gain sign masked out

Scoring matches AIOGym-Bench H5 (`hflash.bench.loss.step_huber_loss`, delta=3 bands, 10x zone,
1e-3 move, L_FAIL=500 latched on trip/crash) plus H4 out-of-band / in-spec metrics and true
physical engineering-unit errors.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from aio import interface as IF
from aio import net as N
from aio.frame import canonical
from hflash.bench.audit import audit_suite_anchors
from hflash.bench.loss import HUBER_DELTA, MOVE_WEIGHT, ZONE_WEIGHT, step_huber_loss
from hflash.bench.scale import FrozenScale, per_unit_recovery
from hflash.control.baselines import AdaptiveMPC, Hold, StaticMPC
from hflash.control.dmc import DMCSolver, NominalModel
from hflash.core.types import L_FAIL
from hflash.protocol.obs import PublicSpec, make_spec


REFERENCE_LABELS = ("hold", "static_mpc", "oracle")
DEFAULT_ANCHORS = Path(__file__).resolve().with_name("anchors.json")
MANIFEST_SCHEMA_VERSION = 4
DISTURBANCE_MODES = ("time_schedule", "state_dependent")


def evaluation_labels(labels: list[str], *, include_blind: bool) -> list[str]:
    """Reserve controller names before a worker can overwrite references or another model."""
    if any(not label.strip() or label in REFERENCE_LABELS or label.endswith("_blind") for label in labels):
        raise ValueError("Checkpoint labels must be nonempty and cannot use hold, static_mpc, oracle or the _blind suffix")
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate checkpoint labels")
    return labels + ([f"{label}_blind" for label in labels] if include_blind else [])


@dataclass
class PlantConfig:
    """Public commissioning specification of an external dynamic plant."""

    name: str
    simulator: str
    dt: float
    cv_names: tuple[str, ...]
    cv_units: tuple[str, ...]
    mv_names: tuple[str, ...]
    mv_units: tuple[str, ...]
    y0: np.ndarray            # (ncv,) nominal steady-state values
    u0: np.ndarray            # (nmv,) nominal steady-state MV values
    cv_band: np.ndarray       # (ncv,) tracking tolerance band / scale (physical units)
    cv_lo: np.ndarray         # (ncv,) lower safety/zone limit
    cv_hi: np.ndarray         # (ncv,) upper safety/zone limit
    cv_tracked: np.ndarray    # (ncv,) 1.0 if tracked, 0.0 if zone-only
    cv_zone: np.ndarray       # (ncv,) 1.0 if zone-constrained (can also be tracked with safety limits)
    cv_integ: np.ndarray      # (ncv,) bool: integrating CV (e.g. vessel level)
    cv_priority: np.ndarray   # (ncv,) priority weights (mean ~ 1)
    cv_noise_std: np.ndarray  # (ncv,) measurement noise std (physical units)
    cv_trip_lo: np.ndarray    # (ncv,) hard trip lower limit (interlock)
    cv_trip_hi: np.ndarray    # (ncv,) hard trip upper limit (interlock)
    mv_lo: np.ndarray         # (nmv,) lower MV limit
    mv_hi: np.ndarray         # (nmv,) upper MV limit
    mv_slew: np.ndarray       # (nmv,) max MV change per decision step
    pairing: tuple[int, ...]  # length nmv: paired CV index for each MV
    gain_sign: np.ndarray     # (nmv,) +1 or -1 commissioning steady gain sign


@dataclass
class EpisodeSpec:
    """Deterministic paired scenario (events + noise seed) shared across all controllers."""

    name: str
    steps: int
    k_first: int
    seed: int
    target_fn: Callable[[int, np.ndarray], np.ndarray]        # (k, y0) -> (ncv,) setpoint
    disturbance_fn: Callable[[int, Any], None]                # (k, env) -> mutate external disturbance
    description: str = ""
    disturbance_mode: str = "time_schedule"                   # 'time_schedule' or 'state_dependent'
    disturbance_rule_version: Optional[str] = None            # required when disturbance_mode == 'state_dependent'
    disturbance_exogenous_sha256: Optional[str] = None        # optional exogenous sample digest for state_dependent

    def __post_init__(self) -> None:
        if self.disturbance_mode not in DISTURBANCE_MODES:
            raise ValueError(
                f"Unsupported disturbance_mode={self.disturbance_mode!r}; expected one of {DISTURBANCE_MODES}"
            )
        if self.disturbance_mode == "state_dependent" and (
            not isinstance(self.disturbance_rule_version, str) or not self.disturbance_rule_version.strip()
        ):
            raise ValueError("state_dependent EpisodeSpec must declare a non-empty disturbance_rule_version")


@dataclass(frozen=True)
class DisturbanceEvent:
    """Single materialized `(k, setter, args, kwargs)` disturbance/drift event."""

    k: int
    setter: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    canonical: dict[str, Any]


@dataclass(frozen=True)
class MaterializedDisturbanceSchedule:
    """Ordered time-indexed disturbance/drift schedule materialized from `EpisodeSpec.disturbance_fn`."""

    events: tuple[DisturbanceEvent, ...]
    sha256: str
    setters: tuple[str, ...]


def _clone_event_arg(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return np.array(val, copy=True)
    if isinstance(val, tuple):
        return tuple(_clone_event_arg(x) for x in val)
    if isinstance(val, list):
        return [_clone_event_arg(x) for x in val]
    if isinstance(val, dict):
        return {k: _clone_event_arg(v) for k, v in val.items()}
    return val


def _canonicalize_event_value(val: Any) -> Any:
    """Serialize any disturbance setter argument while preserving exact type, dtype, shape, and numeric bits."""
    if val is None:
        return {"__type__": "null"}
    if isinstance(val, bool):
        return {"__type__": "bool", "value": bool(val)}
    if isinstance(val, (np.bool_,)):
        return {"__type__": "np_scalar", "dtype": str(val.dtype), "value": bool(val)}
    if isinstance(val, int):
        return {"__type__": "int", "value": int(val)}
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float {val!r} in disturbance event")
        v = 0.0 if val == 0.0 else float(val)
        return {"__type__": "float", "value": v, "hex": v.hex()}
    if isinstance(val, str):
        return {"__type__": "str", "value": val}
    if isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite ndarray value in disturbance event (dtype={arr.dtype})")
        le_dtype = arr.dtype.newbyteorder("<") if arr.dtype.byteorder not in ("|", "<") else arr.dtype
        arr_le = arr.astype(le_dtype, copy=False)
        return {
            "__type__": "ndarray",
            "dtype": str(arr.dtype),
            "shape": [int(s) for s in arr.shape],
            "hex": arr_le.tobytes().hex(),
        }
    if isinstance(val, np.generic):
        arr = np.asarray(val)
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr):
            raise ValueError(f"Non-finite numpy scalar {val!r} in disturbance event")
        le_dtype = arr.dtype.newbyteorder("<") if arr.dtype.byteorder not in ("|", "<") else arr.dtype
        return {
            "__type__": "np_scalar",
            "dtype": str(arr.dtype),
            "hex": arr.astype(le_dtype, copy=False).tobytes().hex(),
        }
    if isinstance(val, tuple):
        return {"__type__": "tuple", "items": [_canonicalize_event_value(x) for x in val]}
    if isinstance(val, list):
        return {"__type__": "list", "items": [_canonicalize_event_value(x) for x in val]}
    if isinstance(val, dict):
        return {
            "__type__": "dict",
            "items": [[str(k), _canonicalize_event_value(v)] for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))],
        }
    raise TypeError(f"Unsupported argument type {type(val).__name__!r} in disturbance event")


def _canonical_event_dict(k: int, setter: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "k": int(k),
        "setter": str(setter),
        "args": [_canonicalize_event_value(a) for a in args],
        "kwargs": [[str(key), _canonicalize_event_value(val)] for key, val in sorted(kwargs.items(), key=lambda kv: str(kv[0]))],
    }


def _events_sha256(canon_events: Sequence[dict[str, Any]]) -> str:
    payload = json.dumps(list(canon_events), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class _DisturbanceRecorderProxy:
    """Records pure time-indexed `(k, setter, args, kwargs)` calls without needing a live simulator."""

    def __init__(self) -> None:
        object.__setattr__(self, "_k", 0)
        object.__setattr__(self, "_events", [])

    def _set_step(self, k: int) -> None:
        object.__setattr__(self, "_k", int(k))

    def __setattr__(self, name: str, value: Any) -> None:
        raise RuntimeError(
            f"Direct attribute mutation env.{name} = ... inside disturbance_fn is not a pure time-schedule setter; "
            "use explicit setter methods or declare disturbance_mode='state_dependent'."
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def _record(*args: Any, **kwargs: Any) -> None:
            k_now = object.__getattribute__(self, "_k")
            ev_list = object.__getattribute__(self, "_events")
            c_args = tuple(_clone_event_arg(a) for a in args)
            c_kwargs = {str(key): _clone_event_arg(val) for key, val in kwargs.items()}
            canon = _canonical_event_dict(k_now, name, c_args, c_kwargs)
            ev_list.append(DisturbanceEvent(k=k_now, setter=name, args=c_args, kwargs=c_kwargs, canonical=canon))

        return _record


class _LiveDisturbanceAuditProxy:
    """Transparently proxies setter calls to `env` while recording exact runtime disturbance events."""

    def __init__(self, env: "ExternalEnv", log: list[dict[str, Any]]) -> None:
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_log", log)
        object.__setattr__(self, "_k", 0)

    def _set_step(self, k: int) -> None:
        object.__setattr__(self, "_k", int(k))

    def __getattr__(self, name: str) -> Any:
        env = object.__getattribute__(self, "_env")
        attr = getattr(env, name)
        if not callable(attr) or name.startswith("_"):
            return attr

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            k_now = object.__getattribute__(self, "_k")
            log = object.__getattribute__(self, "_log")
            c_args = tuple(_clone_event_arg(a) for a in args)
            c_kwargs = {str(key): _clone_event_arg(val) for key, val in kwargs.items()}
            log.append(_canonical_event_dict(k_now, name, c_args, c_kwargs))
            return attr(*args, **kwargs)

        return _wrapped

    def __setattr__(self, name: str, value: Any) -> None:
        env = object.__getattribute__(self, "_env")
        setattr(env, name, value)


def materialize_disturbance_schedule(ep: EpisodeSpec) -> MaterializedDisturbanceSchedule:
    """Materialize a pure time-indexed `EpisodeSpec.disturbance_fn` into ordered `(k, setter, args, kwargs)` events.

    Executes two independent passes over `k = 0 .. ep.steps - 1` to reject hidden RNG / mutable-counter
    closures masquerading as time-only schedules.
    """
    if ep.disturbance_mode != "time_schedule":
        raise ValueError(
            f"Episode {ep.name!r} uses disturbance_mode={ep.disturbance_mode!r}; "
            "cannot materialize as a static time_schedule."
        )

    def _pass() -> tuple[tuple[DisturbanceEvent, ...], str]:
        rec = _DisturbanceRecorderProxy()
        for k in range(int(ep.steps)):
            rec._set_step(k)
            ep.disturbance_fn(k, rec)
        evs = tuple(object.__getattribute__(rec, "_events"))
        return evs, _events_sha256([e.canonical for e in evs])

    evs1, sha1 = _pass()
    _, sha2 = _pass()
    if sha1 != sha2:
        raise ValueError(
            f"Episode {ep.name!r} disturbance_fn is non-deterministic across passes ({sha1[:12]} != {sha2[:12]}); "
            "declare disturbance_mode='state_dependent' with an explicit disturbance_rule_version."
        )
    setters = tuple(sorted({e.setter for e in evs1}))
    return MaterializedDisturbanceSchedule(events=evs1, sha256=sha1, setters=setters)


class ExternalEnv:
    """Minimal interface an external simulator plant must implement."""

    config: PlantConfig
    disturbance_dim: int = 0

    def reset(self) -> np.ndarray:
        """Reset plant cleanly to nominal steady state and return true y0 (ncv,)."""
        raise NotImplementedError

    def step(self, u: np.ndarray) -> tuple[np.ndarray, bool, str]:
        """Apply MV vector u (nmv,), advance by dt, return (y_true, failed, err_msg)."""
        raise NotImplementedError

    def apply_disturbance(self, k: int, ep: EpisodeSpec) -> None:
        ep.disturbance_fn(k, self)

    def current_disturbance(self) -> np.ndarray:
        """Causal current disturbance vector (privileged oracle feed-forward only)."""
        return np.zeros(int(self.disturbance_dim), dtype=np.float64)

    def apply_disturbance_step(self, idx: int, step_val: float = 1.0) -> None:
        """Apply a unit step on external disturbance channel `idx` (privileged oracle step-response ID only)."""
        raise NotImplementedError

    def current_mv_gain_scale(self, u: np.ndarray) -> np.ndarray:
        """Causal instantaneous local MV gain multiplier d(u_eff)/du at step k (privileged oracle only)."""
        return np.ones(len(self.config.mv_names), dtype=np.float64)

    def current_slew_mult(self) -> np.ndarray:
        """Current physical actuator slew multiplier in (0, 1] (degraded/sluggish valves)."""
        return np.ones(len(self.config.mv_names), dtype=np.float64)

    def current_mv_delay(self) -> np.ndarray:
        """Current extra physical transport/analyzer dead time in integer steps >= 0 per MV."""
        return np.zeros(len(self.config.mv_names), dtype=np.int64)


def build_hflash_obs(
    cfg: PlantConfig,
    y_meas: np.ndarray,
    y_prev: np.ndarray,
    sp: np.ndarray,
    sp_prev: np.ndarray,
    u: np.ndarray,
    u_prev: np.ndarray,
    *,
    paired: bool = True,
    dv_vals: Optional[np.ndarray] = None,
    dv_prev: Optional[np.ndarray] = None,
    slew_mult: Optional[np.ndarray] = None,
) -> dict[str, torch.Tensor]:
    """Construct an exact `hflash` public `Obs` dict in normalized coordinates.

    `dv_vals`/`dv_prev` are appended as `cv_is_dv=1` rows ONLY when called by the privileged causal
    external Oracle MPC; public controllers (`StaticMPC`, `AIO1Wrapper`) never pass them.
    """
    ncv, nmv = len(cfg.cv_names), len(cfg.mv_names)
    nd = int(len(dv_vals)) if dv_vals is not None else 0
    scale = cfg.cv_band
    span = cfg.mv_hi - cfg.mv_lo
    pair = np.zeros((ncv + nd, nmv), dtype=np.float32)
    sign = np.zeros(nmv, dtype=np.float32)
    if paired:
        for j, i in enumerate(cfg.pairing):
            pair[i, j] = 1.0
        sign = np.sign(cfg.gain_sign).astype(np.float32)

    cv_val = (y_meas - sp) / scale
    cv_prv = (y_prev - sp) / scale
    cv_tgt = np.zeros(ncv, dtype=np.float64)
    cv_ptg = (sp_prev - sp) / scale
    cv_lo = (cfg.cv_lo - sp) / scale
    cv_hi = (cfg.cv_hi - sp) / scale
    cv_band = np.ones(ncv, dtype=np.float64)
    cv_mask = np.ones(ncv, dtype=np.float64)
    cv_trk = cfg.cv_tracked
    cv_zon = cfg.cv_zone
    cv_dv = np.zeros(ncv, dtype=np.float64)
    cv_kn = np.ones(ncv, dtype=np.float64)
    cv_age = np.zeros(ncv, dtype=np.float64)
    cv_pri = cfg.cv_priority

    if nd > 0 and dv_vals is not None:
        dv_c = np.asarray(dv_vals, dtype=np.float64)
        dv_p = np.asarray(dv_prev, dtype=np.float64) if dv_prev is not None else dv_c
        z_d = np.zeros(nd, dtype=np.float64)
        o_d = np.ones(nd, dtype=np.float64)
        cv_val = np.concatenate([cv_val, dv_c])
        cv_prv = np.concatenate([cv_prv, dv_p])
        cv_tgt = np.concatenate([cv_tgt, z_d])
        cv_ptg = np.concatenate([cv_ptg, z_d])
        cv_lo = np.concatenate([cv_lo, np.full(nd, -1e6)])
        cv_hi = np.concatenate([cv_hi, np.full(nd, +1e6)])
        cv_band = np.concatenate([cv_band, o_d])
        cv_mask = np.concatenate([cv_mask, o_d])
        cv_trk = np.concatenate([cv_trk, z_d])
        cv_zon = np.concatenate([cv_zon, z_d])
        cv_dv = np.concatenate([cv_dv, o_d])
        cv_kn = np.concatenate([cv_kn, o_d])
        cv_age = np.concatenate([cv_age, z_d])
        cv_pri = np.concatenate([cv_pri, z_d])

    eff_slew = cfg.mv_slew if slew_mult is None else (cfg.mv_slew * np.clip(np.asarray(slew_mult, dtype=np.float64), 1e-3, 1.0))
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
    return {
        "cv_value": t(cv_val),
        "cv_prev": t(cv_prv),
        "cv_target": t(cv_tgt),
        "cv_prev_target": t(cv_ptg),
        "cv_lo": t(cv_lo),
        "cv_hi": t(cv_hi),
        "cv_band": t(cv_band),
        "cv_tol": t(cv_band),
        "cv_mask": t(cv_mask),
        "cv_is_tracked": t(cv_trk),
        "cv_is_zone": t(cv_zon),
        "cv_is_dv": t(cv_dv),
        "cv_known": t(cv_kn),
        "cv_age": t(cv_age),
        "cv_priority": t(cv_pri),
        "mv_pos": t(2.0 * (u - cfg.mv_lo) / span - 1.0),
        "mv_prev_pos": t(2.0 * (u_prev - cfg.mv_lo) / span - 1.0),
        "mv_lo": t(-np.ones(nmv)),
        "mv_hi": t(np.ones(nmv)),
        "mv_slew": t(2.0 * np.minimum(eff_slew, span) / span),
        "mv_mask": t(np.ones(nmv)),
        "pairing": t(pair),
        "gain_sign": t(sign),
        "dt": torch.tensor(float(cfg.dt), dtype=torch.float32),
    }


def make_public_spec(cfg: PlantConfig, *, paired: bool = True, n_dv: int = 0) -> PublicSpec:
    r_names = tuple(cfg.cv_names) + tuple(f"DV{i}" for i in range(int(n_dv)))
    c_units = tuple(cfg.cv_units) + ("norm",) * int(n_dv)
    return make_spec(
        len(cfg.cv_names) + int(n_dv),
        len(cfg.mv_names),
        dt=cfg.dt,
        row_names=r_names,
        mv_names=cfg.mv_names,
        units="normalized",
        paired=paired,
        cv_units=c_units,
        mv_units=cfg.mv_units,
    )


def identify_nominal_model_from_step_tests(
    make_env: Callable[[], ExternalEnv],
    horizon: int = 60,
    step_slew_mult: float = 1.0,
) -> tuple[NominalModel, dict[str, Any]]:
    """Run black-box commissioning step tests on the external simulator to build `NominalModel`.

    Runs:
      1) Baseline zero-move rollout for `horizon` steps (verifies steady-state hold drift too)
      2) For each MV j, steps MV j by `step_slew_mult * mv_slew[j]` at k=0 and holds for `horizon` steps.
    Returns `(NominalModel, diagnostics)`.
    """
    env0 = make_env()
    cfg = env0.config
    ncv, nmv = len(cfg.cv_names), len(cfg.mv_names)

    # 1. Zero-move baseline
    y_base = np.zeros((horizon + 1, ncv), dtype=np.float64)
    y_base[0] = env0.reset()
    for k in range(horizon):
        yk, failed, msg = env0.step(cfg.u0.copy())
        if failed:
            raise RuntimeError(f"Hold step test failed at k={k}: {msg}")
        y_base[k + 1] = yk

    hold_drift_bands = np.max(np.abs(y_base - y_base[0:1]) / cfg.cv_band[None, :], axis=0)

    # 2. Per-MV step responses
    S_pub = np.zeros((1, horizon + 1, ncv, nmv), dtype=np.float64)
    for j in range(nmv):
        env_j = make_env()
        y_init = env_j.reset()
        du_phys = float(step_slew_mult * cfg.mv_slew[j])
        if cfg.u0[j] + du_phys > cfg.mv_hi[j]:
            du_phys = -du_phys
        u_step = cfg.u0.copy()
        u_step[j] = cfg.u0[j] + du_phys
        du_slew = du_phys / float(cfg.mv_slew[j])

        y_traj = np.zeros((horizon + 1, ncv), dtype=np.float64)
        y_traj[0] = y_init
        for k in range(horizon):
            yk, failed, msg = env_j.step(u_step)
            if failed:
                raise RuntimeError(f"MV {cfg.mv_names[j]} step test failed at k={k}: {msg}")
            y_traj[k + 1] = yk

        # Public normalized step response: (y_step - y_base) / cv_band per 1 slew unit
        S_pub[0, :, :, j] = ((y_traj - y_base) / cfg.cv_band[None, :]) / du_slew

    pair = np.zeros((1, ncv, nmv), dtype=np.float32)
    for j, i in enumerate(cfg.pairing):
        pair[0, i, j] = 1.0

    # Check empirical signs vs configured signs
    emp_signs = [float(np.sign(S_pub[0, -1, cfg.pairing[j], j])) for j in range(nmv)]
    diag = dict(
        horizon=horizon,
        hold_max_drift_bands={cfg.cv_names[i]: round(float(hold_drift_bands[i]), 4) for i in range(ncv)},
        terminal_gain_pub=np.round(S_pub[0, -1], 4).tolist(),
        paired_empirical_signs=emp_signs,
        paired_configured_signs=[float(x) for x in np.sign(cfg.gain_sign)],
    )

    nom = NominalModel(
        S_pub=torch.tensor(S_pub, dtype=torch.float32),
        Sd_pub=torch.zeros(1, horizon + 1, ncv, ncv, dtype=torch.float32),
        gain_pub=torch.tensor(S_pub[:, -1], dtype=torch.float32),
        integ=torch.tensor(cfg.cv_integ[None, :], dtype=torch.bool),
        zone_weight_ratio=torch.ones(1, ncv, dtype=torch.float32),
        pairing=torch.tensor(pair, dtype=torch.float32),
        mv_mask=torch.ones(1, nmv, dtype=torch.float32),
        cv_mask=torch.ones(1, ncv, dtype=torch.float32),
    )
    return nom, diag


def identify_privileged_oracle_model(
    make_env: Callable[[], ExternalEnv],
    nom: NominalModel,
    *,
    horizon: int = 60,
) -> tuple[NominalModel, int]:
    """Build a privileged `NominalModel` augmented with exact external disturbance step responses `Sd_pub`.

    Used ONLY by the causal 100-point `ExternalOracleMPC` anchor (never by `StaticMPC` or `AIO1Wrapper`).
    """
    env0 = make_env()
    cfg = env0.config
    ncv, nmv = len(cfg.cv_names), len(cfg.mv_names)
    nd = int(getattr(env0, "disturbance_dim", 0) or 0)
    if nd <= 0:
        return nom, 0

    H = min(int(horizon), int(nom.S_pub.shape[1]) - 1)
    # 1. Baseline zero-disturbance zero-move trajectory
    y_base = np.zeros((H + 1, ncv), dtype=np.float64)
    y_base[0] = env0.reset()
    for k in range(H):
        yk, failed, msg = env0.step(cfg.u0.copy())
        if failed:
            raise RuntimeError(f"Oracle baseline step test failed at k={k}: {msg}")
        y_base[k + 1] = yk

    # 2. Unit step response for each external disturbance channel (nd channels appended after ncv process CVs)
    n_tot = ncv + nd
    S_aug = np.zeros((1, H + 1, n_tot, nmv), dtype=np.float64)
    S_aug[0, :, :ncv, :] = nom.S_pub[0, : H + 1, :ncv, :].detach().cpu().numpy()
    Sd_aug = np.zeros((1, H + 1, n_tot, n_tot), dtype=np.float64)
    for d_idx in range(nd):
        env_d = make_env()
        y_init = env_d.reset()
        env_d.apply_disturbance_step(d_idx, 1.0)
        y_traj = np.zeros((H + 1, ncv), dtype=np.float64)
        y_traj[0] = y_init
        for k in range(H):
            yk, failed, msg = env_d.step(cfg.u0.copy())
            if failed:
                raise RuntimeError(f"Oracle disturbance {d_idx} step test failed at k={k}: {msg}")
            y_traj[k + 1] = yk
        Sd_aug[0, :, :ncv, ncv + d_idx] = (y_traj - y_base) / cfg.cv_band[None, :]

    pair_aug = np.zeros((1, n_tot, nmv), dtype=np.float32)
    pair_aug[0, :ncv, :] = nom.pairing[0, :ncv, :].detach().cpu().numpy()
    integ_aug = np.zeros((1, n_tot), dtype=bool)
    integ_aug[0, :ncv] = cfg.cv_integ

    nom_priv = NominalModel(
        S_pub=torch.tensor(S_aug, dtype=torch.float32),
        Sd_pub=torch.tensor(Sd_aug, dtype=torch.float32),
        gain_pub=torch.tensor(S_aug[:, -1], dtype=torch.float32),
        integ=torch.tensor(integ_aug, dtype=torch.bool),
        zone_weight_ratio=torch.ones(1, n_tot, dtype=torch.float32),
        pairing=torch.tensor(pair_aug, dtype=torch.float32),
        mv_mask=torch.ones(1, nmv, dtype=torch.float32),
        cv_mask=torch.ones(1, n_tot, dtype=torch.float32),
    )
    return nom_priv, nd


class AIO1Wrapper:
    """Zero-shot AIO pretrained neural controller (matches `aio.net.Controller` exactly)."""

    def __init__(self, ckpt_path: str | Path, *, device: str = "cpu", blind: bool = False):
        if device == "cuda" and torch.cuda.is_available():
            dev = "cuda"
        elif device == "mps" and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
        self.device = torch.device(dev)
        self.net, self.ck = N.load(str(ckpt_path), device=str(self.device))
        self.blind = bool(blind)
        self.h = None
        self.prev = None
        self.last_obs = None
        self.cfg: Optional[PlantConfig] = None

    def reset(self, cfg: PlantConfig) -> None:
        self.cfg = cfg
        self.h = None
        self.prev = None
        self.last_obs = None
        if hasattr(self.net, "forget"):
            self.net.forget()

    @torch.no_grad()
    def act(
        self,
        y_meas: np.ndarray,
        y_prev: np.ndarray,
        sp: np.ndarray,
        sp_prev: np.ndarray,
        u: np.ndarray,
        u_prev: np.ndarray,
    ) -> np.ndarray:
        cfg = self.cfg
        assert cfg is not None
        nmv = len(cfg.mv_names)
        pkt = IF.encode(
            values=y_meas,
            previous=y_prev,
            target=sp,
            last_target=sp_prev,
            scale=cfg.cv_band,
            lower=cfg.cv_lo,
            upper=cfg.cv_hi,
            tracking=cfg.cv_tracked,
            command=u,
            last_command=u_prev,
            u_low=cfg.mv_lo,
            u_high=cfg.mv_hi,
            slew=cfg.mv_slew,
            pairing=cfg.pairing,
            dt=cfg.dt,
            sign=cfg.gain_sign,
            weight=cfg.cv_priority,
        )
        o_t = torch.as_tensor(pkt, dtype=torch.float32, device=self.device)[None]
        unp = torch.ones(1, dtype=torch.bool, device=self.device) if self.blind else None
        o, s = canonical(o_t, unp)
        if self.prev is None:
            self.prev = torch.zeros(1, IF.shape(o.shape[-1])[1], dtype=torch.float32, device=self.device)
        mean, _second, mask, _, self.h = self.net.steps(o[:, None], self.prev[:, None], self.h, need_read=False)
        self.prev = torch.tanh(mean[:, 0]) * mask[:, 0]
        moves = (self.prev * s)[0, :nmv].detach().cpu().numpy().astype(np.float64)
        return np.clip(moves, -1.0, 1.0)


class HflashBaselineWrapper:
    """Adapter running official `hflash.control.baselines` (`Hold`, `StaticMPC`)."""

    def __init__(self, ctl: Any, *, paired: bool = True):
        self.ctl = ctl
        self.paired = paired
        self.cfg: Optional[PlantConfig] = None

    def reset(self, cfg: PlantConfig) -> None:
        self.cfg = cfg
        self.ctl.reset(make_public_spec(cfg, paired=self.paired))

    @torch.no_grad()
    def act(
        self,
        y_meas: np.ndarray,
        y_prev: np.ndarray,
        sp: np.ndarray,
        sp_prev: np.ndarray,
        u: np.ndarray,
        u_prev: np.ndarray,
    ) -> np.ndarray:
        assert self.cfg is not None
        obs = build_hflash_obs(self.cfg, y_meas, y_prev, sp, sp_prev, u, u_prev, paired=self.paired)
        mv = self.ctl.act(obs)
        return np.clip(mv.detach().cpu().numpy().astype(np.float64), -1.0, 1.0)


class ExternalOracleWrapper:
    """Privileged strictly-causal external Oracle MPC wrapper (100-point AIOGym Bench anchor).

    Sees noise-free `y_true`, causal current disturbance `d(k)`, and causal local equipment gain
    factor `d(u_eff)/du` at the current step `k` (NEVER future steps `k+1..T`) with exact
    simulator-identified disturbance feed-forward `Sd_pub`.
    """

    PRIVILEGED: bool = True

    def __init__(self, ctl: Any, *, n_dv: int = 0):
        self.ctl = ctl
        self.n_dv = int(n_dv)
        self.cfg: Optional[PlantConfig] = None
        self._S_pub_base: Optional[torch.Tensor] = (
            ctl._S_pub.detach().clone() if hasattr(ctl, "_S_pub") else None
        )
        self._last_gain: Optional[np.ndarray] = None
        self._last_delay: Optional[np.ndarray] = None

    def reset(self, cfg: PlantConfig) -> None:
        self.cfg = cfg
        self._last_gain = None
        self._last_delay = None
        if self._S_pub_base is not None and isinstance(self.ctl, StaticMPC):
            self.ctl._S_pub = self._S_pub_base.clone()
            self.ctl._solver = DMCSolver(
                self.ctl._S_pub,
                horizon=self.ctl.horizon,
                move_suppression=self.ctl.move_suppression,
                zone_backoff=self.ctl.zone_backoff,
                use_steady_layer=self.ctl.use_steady_layer,
                integ=self.ctl._integ,
                zone_weight_ratio=self.ctl._zwr,
            )
        self.ctl.reset(make_public_spec(cfg, paired=True, n_dv=self.n_dv))

    def _sync_causal_gain(
        self,
        mv_gain_scale: Optional[np.ndarray],
        slew_mult: Optional[np.ndarray],
        mv_delay: Optional[np.ndarray] = None,
    ) -> None:
        if self._S_pub_base is None or not isinstance(self.ctl, StaticMPC):
            return
        nmv = int(self._S_pub_base.shape[-1])
        L_tot = int(self._S_pub_base.shape[1])
        g = np.ones(nmv, dtype=np.float64) if mv_gain_scale is None else np.clip(np.asarray(mv_gain_scale, dtype=np.float64), 0.15, 6.0)
        sm = np.ones(nmv, dtype=np.float64) if slew_mult is None else np.clip(np.asarray(slew_mult, dtype=np.float64), 1e-3, 1.0)
        dly = np.zeros(nmv, dtype=np.int64) if mv_delay is None else np.clip(np.asarray(mv_delay, dtype=np.int64), 0, max(0, L_tot - 4))
        eff_scale = g * sm
        same_gain = (
            self._last_gain is not None
            and float(np.max(np.abs(eff_scale - self._last_gain) / np.maximum(self._last_gain, 1e-6))) < 0.025
        )
        same_delay = self._last_delay is not None and bool(np.array_equal(dly, self._last_delay))
        if same_gain and same_delay:
            return
        S_new = torch.zeros_like(self._S_pub_base)
        for j in range(nmv):
            dj = int(dly[j])
            sc_j = float(eff_scale[j])
            if dj == 0:
                S_new[:, :, :, j] = self._S_pub_base[:, :, :, j] * sc_j
            elif dj < L_tot:
                S_new[:, dj:, :, j] = self._S_pub_base[:, : L_tot - dj, :, j] * sc_j
        self.ctl._S_pub = S_new
        self.ctl._solver = DMCSolver(
            self.ctl._S_pub,
            horizon=self.ctl.horizon,
            move_suppression=self.ctl.move_suppression,
            zone_backoff=self.ctl.zone_backoff,
            use_steady_layer=self.ctl.use_steady_layer,
            integ=self.ctl._integ,
            zone_weight_ratio=self.ctl._zwr,
        )
        self._last_gain = eff_scale.copy()
        self._last_delay = dly.copy()

    @torch.no_grad()
    def act_privileged(
        self,
        y_true: np.ndarray,
        y_true_prev: np.ndarray,
        sp: np.ndarray,
        sp_prev: np.ndarray,
        u: np.ndarray,
        u_prev: np.ndarray,
        dv_vals: Optional[np.ndarray] = None,
        dv_prev: Optional[np.ndarray] = None,
        mv_gain_scale: Optional[np.ndarray] = None,
        slew_mult: Optional[np.ndarray] = None,
        mv_delay: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.cfg is not None
        self._sync_causal_gain(mv_gain_scale, slew_mult, mv_delay)
        dv_c = dv_vals if (self.n_dv > 0 and dv_vals is not None and len(dv_vals) == self.n_dv) else None
        dv_p = dv_prev if (dv_c is not None and dv_prev is not None and len(dv_prev) == self.n_dv) else dv_c
        obs = build_hflash_obs(
            self.cfg,
            y_true,
            y_true_prev,
            sp,
            sp_prev,
            u,
            u_prev,
            paired=True,
            dv_vals=dv_c,
            dv_prev=dv_p,
            slew_mult=slew_mult,
        )
        mv = self.ctl.act(obs).detach().cpu().numpy().astype(np.float64)
        return np.clip(mv, -1.0, 1.0)


def compute_external_oracle_anchor(
    make_env: Callable[[], ExternalEnv],
    nom: NominalModel,
    episodes: Sequence[EpisodeSpec],
    *,
    static_mpc_eps: Sequence[dict[str, Any]],
    hold_eps: Sequence[dict[str, Any]],
    horizon: int = 60,
    save_traces: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute the per-episode Oracle MPC reference (100-point AIOGym-Bench H5 anchor).

    Matches `hflash.control.oracle.compute_frozen_oracle_anchor` methodology:
      1. Identifies exact disturbance feed-forward `Sd_pub` on the simulator.
      2. Runs a compact family of causal privileged MPC candidates (noise-free state + exact causal
         disturbance feed-forward across tight/balanced/smooth move suppressions + online RLS
         adaptive MPC).
      3. After each episode, selects the lowest realized loss among those candidates,
         `StaticMPC` and `Hold`. This retrospective selection uses the full episode.
    """
    nom_priv, n_dv = identify_privileged_oracle_model(make_env, nom, horizon=horizon)
    H = min(int(horizon), int(nom_priv.S_pub.shape[1]) - 1)
    use_ff = n_dv > 0

    candidates: list[tuple[str, Any]] = [
        (
            "oracle_ff_tight",
            ExternalOracleWrapper(
                StaticMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=0.04,
                    bias_gain=0.95,
                    integ_l1=0.85,
                    integ_l2=0.15,
                    spike_gate=0.0,
                    zone_backoff=0.05,
                    use_dv_ff=use_ff,
                ),
                n_dv=n_dv,
            ),
        ),
        (
            "oracle_ff_med",
            ExternalOracleWrapper(
                StaticMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=0.20,
                    bias_gain=0.90,
                    integ_l1=0.80,
                    integ_l2=0.12,
                    spike_gate=0.0,
                    zone_backoff=0.10,
                    use_dv_ff=use_ff,
                ),
                n_dv=n_dv,
            ),
        ),
        (
            "oracle_ff_adapt",
            ExternalOracleWrapper(
                AdaptiveMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=0.12,
                    bias_gain=0.90,
                    integ_l1=0.80,
                    integ_l2=0.12,
                    zone_backoff=0.08,
                ),
                n_dv=n_dv,
            ),
        ),
        (
            "oracle_ff_smooth",
            ExternalOracleWrapper(
                StaticMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=1.0,
                    bias_gain=0.85,
                    integ_l1=0.70,
                    integ_l2=0.10,
                    spike_gate=0.0,
                    zone_backoff=0.15,
                    use_dv_ff=use_ff,
                ),
                n_dv=n_dv,
            ),
        ),
        (
            "oracle_noff_med",
            ExternalOracleWrapper(
                StaticMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=0.25,
                    bias_gain=0.85,
                    integ_l1=0.75,
                    integ_l2=0.12,
                    spike_gate=0.0,
                    zone_backoff=0.10,
                    use_dv_ff=False,
                ),
                n_dv=n_dv,
            ),
        ),
        (
            "oracle_noff_damped",
            ExternalOracleWrapper(
                StaticMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=2.5,
                    bias_gain=0.75,
                    integ_l1=0.65,
                    integ_l2=0.08,
                    spike_gate=0.0,
                    zone_backoff=0.15,
                    use_dv_ff=False,
                ),
                n_dv=n_dv,
            ),
        ),
        (
            "oracle_ff_heavy",
            ExternalOracleWrapper(
                StaticMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=4.5,
                    bias_gain=0.45,
                    integ_l1=0.35,
                    integ_l2=0.03,
                    spike_gate=0.0,
                    zone_backoff=0.12,
                    use_dv_ff=use_ff,
                ),
                n_dv=n_dv,
            ),
        ),
        (
            "oracle_noff_heavy",
            ExternalOracleWrapper(
                StaticMPC(
                    nom_priv,
                    horizon=H,
                    move_suppression=6.0,
                    bias_gain=0.45,
                    integ_l1=0.35,
                    integ_l2=0.03,
                    spike_gate=0.0,
                    zone_backoff=0.15,
                    use_dv_ff=False,
                ),
                n_dv=n_dv,
            ),
        ),
    ]

    cand_results: dict[str, list[dict[str, Any]]] = {}
    for cname, ctl in candidates:
        ep_res = []
        for ep in episodes:
            r = run_episode(make_env, ctl, ep)
            if not save_traces:
                r.pop("trace", None)
            ep_res.append(r)
        cand_results[cname] = ep_res

    oracle_eps: list[dict[str, Any]] = []
    winners: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        pool: list[tuple[str, dict[str, Any]]] = [(cn, cand_results[cn][idx]) for cn, _ in candidates]
        pool.append(("static_mpc", dict(static_mpc_eps[idx])))
        pool.append(("hold", dict(hold_eps[idx])))
        best_name, best_res = min(pool, key=lambda kv: float(kv[1]["mean_loss"]))
        chosen = dict(best_res)
        chosen["oracle_winner"] = best_name
        oracle_eps.append(chosen)
        winners.append(
            {
                "episode": ep.name,
                "winner": best_name,
                "oracle_loss": round(float(best_res["mean_loss"]), 4),
                "static_mpc_loss": round(float(static_mpc_eps[idx]["mean_loss"]), 4),
                "hold_loss": round(float(hold_eps[idx]["mean_loss"]), 4),
            }
        )

    meta = {
        "anchor_sources": [cn for cn, _ in candidates] + ["static_mpc", "hold"],
        "disturbance_channels": n_dv,
        "winners": winners,
        "anchor_audit": audit_reference_episodes(hold_eps, static_mpc_eps, oracle_eps),
    }
    return oracle_eps, meta


def audit_reference_episodes(
    hold_eps: Sequence[dict[str, Any]],
    static_mpc_eps: Sequence[dict[str, Any]],
    oracle_eps: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Apply the same numerical audit to fresh and frozen reference trajectories."""
    gate = audit_suite_anchors(
        [float(r["mean_loss"]) for r in hold_eps],
        [float(r["mean_loss"]) for r in oracle_eps],
        hold_failed=[r["failed"] for r in hold_eps],
        hold_tripped=[r["tripped"] for r in hold_eps],
        baseline_losses={"static_mpc": [float(r["mean_loss"]) for r in static_mpc_eps]},
    )
    return {"passed": bool(gate.passed), "detail": gate.detail}


def run_episode(
    make_env: Callable[[], ExternalEnv],
    controller: Any,
    ep: EpisodeSpec,
) -> dict[str, Any]:
    """Run one paired closed-loop episode and return H5/H4/physical metrics + trace."""
    env = make_env()
    cfg = env.config
    ncv, nmv = len(cfg.cv_names), len(cfg.mv_names)
    rng = np.random.default_rng(ep.seed)
    noise = rng.normal(0.0, 1.0, size=(ep.steps + 1, ncv)) * cfg.cv_noise_std[None, :]

    y_true = env.reset().astype(np.float64)
    y_true_prev = y_true.copy()
    dv_prev = env.current_disturbance().astype(np.float64)
    u = cfg.u0.copy().astype(np.float64)
    u_prev = u.copy()
    sp = ep.target_fn(0, cfg.y0).astype(np.float64)
    sp_prev = sp.copy()

    y_meas = y_true + noise[0]
    y_prev = y_meas.copy()
    is_priv = bool(getattr(controller, "PRIVILEGED", False))
    controller.reset(cfg)

    T = ep.steps
    Y_true = np.zeros((T + 1, ncv), dtype=np.float64)
    SP = np.zeros((T + 1, ncv), dtype=np.float64)
    U = np.zeros((T + 1, nmv), dtype=np.float64)
    MOVES = np.zeros((T, nmv), dtype=np.float64)
    Y_true[0] = y_true
    SP[0] = sp
    U[0] = u

    step_losses = np.zeros(T, dtype=np.float64)
    in_spec_arr = np.zeros((T, ncv), dtype=np.float64)
    viol_arr = np.zeros((T, ncv), dtype=np.float64)
    failed = False
    tripped = False
    trip_k = None
    fail_msg = ""

    trk_t = torch.tensor(cfg.cv_tracked, dtype=torch.float64)
    zon_t = torch.tensor(cfg.cv_zone, dtype=torch.float64)
    pri_t = torch.tensor(cfg.cv_priority, dtype=torch.float64)
    zeros_t = torch.zeros(ncv, dtype=torch.float64)
    n_row = float(np.maximum(1.0, np.sum(np.maximum(cfg.cv_tracked, cfg.cv_zone))))

    t0 = time.time()
    sched: Optional[MaterializedDisturbanceSchedule] = None
    events_by_k: dict[int, list[DisturbanceEvent]] = {}
    runtime_events_log: list[dict[str, Any]] = []
    executed_event_count = 0
    if ep.disturbance_mode == "time_schedule":
        sched = materialize_disturbance_schedule(ep)
        for ev in sched.events:
            events_by_k.setdefault(ev.k, []).append(ev)
        audit_proxy = None
    else:
        audit_proxy = _LiveDisturbanceAuditProxy(env, runtime_events_log)

    for k in range(T):
        sp = ep.target_fn(k, cfg.y0).astype(np.float64)
        SP[k] = sp
        if sched is not None:
            for ev in events_by_k.get(k, ()):
                setter_fn = getattr(env, ev.setter)
                c_args = tuple(_clone_event_arg(a) for a in ev.args)
                c_kwargs = {key: _clone_event_arg(val) for key, val in ev.kwargs.items()}
                setter_fn(*c_args, **c_kwargs)
                executed_event_count += 1
        else:
            assert audit_proxy is not None
            audit_proxy._set_step(k)
            ep.disturbance_fn(k, audit_proxy)
            executed_event_count = len(runtime_events_log)

        if failed or tripped:
            step_losses[k] = L_FAIL
            Y_true[k + 1] = y_true
            U[k + 1] = u
            SP[k + 1] = ep.target_fn(k + 1, cfg.y0).astype(np.float64)
            continue

        slew_mult = np.clip(env.current_slew_mult().astype(np.float64), 1e-3, 1.0)
        if is_priv and hasattr(controller, "act_privileged"):
            dv_cur = env.current_disturbance().astype(np.float64)
            mv_gain = env.current_mv_gain_scale(u).astype(np.float64)
            mv_delay = env.current_mv_delay().astype(np.int64)
            move = controller.act_privileged(
                y_true,
                y_true_prev,
                sp,
                sp_prev,
                u,
                u_prev,
                dv_cur,
                dv_prev,
                mv_gain_scale=mv_gain,
                slew_mult=slew_mult,
                mv_delay=mv_delay,
            )
            dv_prev = dv_cur
        else:
            move = controller.act(y_meas, y_prev, sp, sp_prev, u, u_prev)
        if not np.all(np.isfinite(move)):
            failed = True
            fail_msg = f"non-finite action at k={k}"
            step_losses[k] = L_FAIL
            trip_k = k
            continue

        move = np.clip(move, -1.0, 1.0)
        u_next = np.clip(u + move * (cfg.mv_slew * slew_mult), cfg.mv_lo, cfg.mv_hi)
        realized_move = (u_next - u) / np.maximum(cfg.mv_slew, 1e-12)
        MOVES[k] = realized_move

        y_next, sim_fail, err_msg = env.step(u_next)
        if sim_fail or not np.all(np.isfinite(y_next)):
            failed = True
            fail_msg = f"simulator failure at k={k}: {err_msg}"
            step_losses[k] = L_FAIL
            trip_k = k
            Y_true[k + 1] = y_true
            U[k + 1] = u_next
            continue

        # Check hard safety interlocks
        if np.any(y_next < cfg.cv_trip_lo) or np.any(y_next > cfg.cv_trip_hi):
            tripped = True
            bad_idx = np.where((y_next < cfg.cv_trip_lo) | (y_next > cfg.cv_trip_hi))[0]
            fail_msg = "trip " + ", ".join(
                f"{cfg.cv_names[i]}={y_next[i]:.3f} outside [{cfg.cv_trip_lo[i]:.3f},{cfg.cv_trip_hi[i]:.3f}]"
                for i in bad_idx
            )
            trip_k = k + 1

        # Compute exact H5 step Huber loss on TRUE values
        sp_eval = ep.target_fn(k + 1, cfg.y0).astype(np.float64)
        err_bands = np.abs(y_next - sp_eval) / cfg.cv_band
        erc = np.where(cfg.cv_tracked > 0.5, err_bands, 0.0)
        v_lo = np.maximum(0.0, (cfg.cv_lo - y_next) / cfg.cv_band)
        v_hi = np.maximum(0.0, (y_next - cfg.cv_hi) / cfg.cv_band)
        viol = np.where(cfg.cv_zone > 0.5, v_lo + v_hi, 0.0)

        if tripped:
            step_losses[k] = L_FAIL
        else:
            sl = step_huber_loss(
                torch.tensor(erc, dtype=torch.float64),
                torch.tensor(viol, dtype=torch.float64),
                torch.tensor(realized_move, dtype=torch.float64),
                pri_t * trk_t,
                zeros_t,
                zeros_t,
                zeros_t,
                n_row=n_row,
            )
            step_losses[k] = float(sl.item())

        # In-spec and violation masks
        trk_ok = (err_bands <= 1.0) | (cfg.cv_tracked < 0.5)
        zon_ok = (viol <= 0.0) | (cfg.cv_zone < 0.5)
        in_spec_arr[k] = (trk_ok & zon_ok).astype(np.float64)
        viol_arr[k] = (viol > 0.0).astype(np.float64)

        y_prev = y_meas
        y_true_prev = y_true
        y_true = y_next.astype(np.float64)
        y_meas = y_true + noise[k + 1]
        sp_prev = sp
        u_prev = u
        u = u_next
        Y_true[k + 1] = y_true
        U[k + 1] = u
        SP[k + 1] = sp_eval

    wall_s = time.time() - t0
    sl_scored = step_losses[ep.k_first :]
    in_spec_scored = in_spec_arr[ep.k_first :]
    viol_scored = viol_arr[ep.k_first :]
    moves_scored = MOVES[ep.k_first :]

    # Valve reversal fraction
    if len(moves_scored) > 1:
        prod = moves_scored[1:] * moves_scored[:-1]
        reversals = float(np.mean(prod < -1e-4))
    else:
        reversals = 0.0

    # Per-CV physical MAE / RMSE over scored steps (if safe)
    err_phys = np.abs(Y_true[ep.k_first + 1 :] - SP[ep.k_first + 1 :])
    per_cv_mae = {cfg.cv_names[i]: round(float(np.mean(err_phys[:, i])), 4) for i in range(ncv)}
    per_cv_rmse = {cfg.cv_names[i]: round(float(np.sqrt(np.mean(err_phys[:, i] ** 2))), 4) for i in range(ncv)}
    per_cv_in_spec = {cfg.cv_names[i]: round(100.0 * float(np.mean(in_spec_scored[:, i])), 1) for i in range(ncv)}

    if sched is not None:
        disturbance_audit: dict[str, Any] = {
            "mode": "time_schedule",
            "event_count": len(sched.events),
            "executed_event_count": int(executed_event_count),
            "schedule_sha256": sched.sha256,
            "setters": list(sched.setters),
        }
    else:
        disturbance_audit = {
            "mode": "state_dependent",
            "rule_version": ep.disturbance_rule_version,
            "exogenous_sha256": ep.disturbance_exogenous_sha256,
            "executed_event_count": int(len(runtime_events_log)),
            "runtime_schedule_sha256": _events_sha256(runtime_events_log),
            "setters": sorted({str(ev["setter"]) for ev in runtime_events_log}),
        }

    return dict(
        episode=ep.name,
        mean_loss=float(np.mean(sl_scored)),
        in_spec_pct=100.0 * float(np.mean(in_spec_scored)),
        zone_viol_pct=100.0 * float(np.mean(viol_scored)),
        safe=not (failed or tripped),
        failed=failed,
        tripped=tripped,
        trip_k=trip_k,
        fail_msg=fail_msg,
        mean_move=float(np.mean(np.abs(moves_scored))),
        reversal_pct=100.0 * reversals,
        wall_s=round(wall_s, 2),
        per_cv_mae=per_cv_mae,
        per_cv_rmse=per_cv_rmse,
        per_cv_in_spec=per_cv_in_spec,
        disturbance_audit=disturbance_audit,
        trace=dict(
            y=np.round(Y_true, 5).tolist(),
            sp=np.round(SP, 5).tolist(),
            u=np.round(U, 5).tolist(),
        ),
    )


def summarize_benchmark(results_by_ctl: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate paired multi-episode results using exact AIOGym-Bench H5 0-100 scale (`Hold=0`, `Oracle=100`)."""
    summary: dict[str, Any] = {}
    hold_losses = np.array([float(r["mean_loss"]) for r in results_by_ctl["hold"]], dtype=np.float64)
    hold_loss = float(np.mean(hold_losses))

    scale: Optional[FrozenScale] = None
    oracle_losses: Optional[np.ndarray] = None
    if "oracle" in results_by_ctl and len(results_by_ctl["oracle"]) == len(hold_losses):
        oracle_losses = np.array([float(r["mean_loss"]) for r in results_by_ctl["oracle"]], dtype=np.float64)
        scale = FrozenScale.from_anchors(hold_losses, oracle_losses, strict_anchors=True)

    for name, eps in results_by_ctl.items():
        unit_l = np.array([float(r["mean_loss"]) for r in eps], dtype=np.float64)
        mean_loss = float(np.mean(unit_l))
        loss_red = 100.0 * (hold_loss - mean_loss) / max(hold_loss, 1e-9)
        safe_pct = 100.0 * float(np.mean([1.0 if r["safe"] else 0.0 for r in eps]))
        in_spec_pct = float(np.mean([r["in_spec_pct"] for r in eps]))

        aiogym_score: Optional[float] = None
        worst10: Optional[float] = None
        iqm: Optional[float] = None
        ep_scores: Optional[np.ndarray] = None
        if scale is not None and oracle_losses is not None:
            card = scale.scorecard(
                unit_l,
                safe_pct=safe_pct,
                in_spec_pct=in_spec_pct,
                controller=name,
                privileged=(name == "oracle"),
            )
            _, ep_scores, _ = per_unit_recovery(unit_l, hold_losses, oracle_losses, tau_floor=scale.tau_floor)
            aiogym_score = round(float(card["aiogym_score"]), 2)
            worst10 = round(float(card["worst10"]), 2)
            iqm = round(float(card["iqm"]), 2)

        summary[name] = dict(
            aiogym_score=aiogym_score,
            worst10=worst10,
            iqm=iqm,
            # Gates use these values directly. Round only in human-readable reports.
            mean_loss=mean_loss,
            loss_reduction_vs_hold_pct=loss_red,
            in_spec_pct=round(in_spec_pct, 1),
            zone_viol_pct=round(float(np.mean([r["zone_viol_pct"] for r in eps])), 1),
            safe_pct=safe_pct,
            mean_move=round(float(np.mean([r["mean_move"] for r in eps])), 4),
            reversal_pct=round(float(np.mean([r["reversal_pct"] for r in eps])), 1),
            total_wall_s=round(float(np.sum([r["wall_s"] for r in eps])), 1),
            per_episode=[
                dict(
                    episode=r["episode"],
                    h5_score=round(float(ep_scores[i]), 2) if ep_scores is not None else None,
                    mean_loss=round(r["mean_loss"], 3),
                    in_spec_pct=round(r["in_spec_pct"], 1),
                    zone_viol_pct=round(r["zone_viol_pct"], 1),
                    safe=r["safe"],
                    fail_msg=r["fail_msg"],
                    per_cv_mae=r["per_cv_mae"],
                )
                for i, r in enumerate(eps)
            ],
        )
    return summary


# ---------------------------------------------------------------------------
# Authoritative provenance, tamper-evident manifests & referee physics audit
# ---------------------------------------------------------------------------

def strict_json_dumps(obj: Any, *, indent: int = 2) -> str:
    """Serialize JSON rejecting NaN and Infinity."""
    return json.dumps(obj, indent=indent, allow_nan=False, sort_keys=False)


def sha256_file(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def checkpoint_provenance(ckpt_path: str | Path, ck: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    p = Path(ckpt_path).expanduser().resolve()
    cfg = (ck or {}).get("config") or {}
    return {
        "filename": p.name,
        "sha256": sha256_file(p),
        "size_bytes": int(p.stat().st_size),
        "iter": int((ck or {}).get("iter", -1)) if (ck or {}).get("iter") is not None else -1,
        "samples": int((ck or {}).get("samples", -1)) if (ck or {}).get("samples") is not None else -1,
        "sim": str(cfg.get("sim", "aio.sim")),
        "seq": str(cfg.get("seq", "")),
        "unpaired": float(cfg.get("unpaired", 0.0) or 0.0),
    }


def plant_manifest(cfg: PlantConfig, episodes: Sequence[EpisodeSpec]) -> dict[str, Any]:
    """Hashable plant configuration, episode metadata, setpoint schedules, and exact disturbance schedules (v4)."""
    ep_entries = []
    for ep in episodes:
        # Hash the exact setpoint trajectory SP[0..T] so any schedule tweak invalidates anchors
        sp_mat = np.stack([ep.target_fn(k, cfg.y0).astype(np.float64) for k in range(ep.steps + 1)], axis=0)
        sp_sha = hashlib.sha256(np.round(sp_mat, 8).tobytes()).hexdigest()
        entry: dict[str, Any] = {
            "name": ep.name,
            "steps": int(ep.steps),
            "k_first": int(ep.k_first),
            "seed": int(ep.seed),
            "description": ep.description,
            "sp_trajectory_sha256": sp_sha,
            "disturbance_mode": ep.disturbance_mode,
        }
        if ep.disturbance_mode == "time_schedule":
            sched = materialize_disturbance_schedule(ep)
            entry["disturbance_event_count"] = len(sched.events)
            entry["disturbance_setters"] = list(sched.setters)
            entry["disturbance_schedule_sha256"] = sched.sha256
        else:
            entry["disturbance_rule_version"] = ep.disturbance_rule_version
            entry["disturbance_exogenous_sha256"] = ep.disturbance_exogenous_sha256
            entry["disturbance_schedule_sha256"] = None
        ep_entries.append(entry)
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "protocol_versions": {
            "manifest": "external_manifest_v4",
            "mismatch": "industrial_drift_v3",
            "step_and_obs": "hflash_obs_v1",
            "scoring": "h5_huber_v1",
        },
        "mismatch_protocol": "industrial_drift_v3",
        "name": cfg.name,
        "simulator": cfg.simulator,
        "dt": float(cfg.dt),
        "cv_names": list(cfg.cv_names),
        "cv_units": list(cfg.cv_units),
        "mv_names": list(cfg.mv_names),
        "mv_units": list(cfg.mv_units),
        "y0": [round(float(x), 8) for x in cfg.y0],
        "u0": [round(float(x), 8) for x in cfg.u0],
        "cv_band": [round(float(x), 8) for x in cfg.cv_band],
        "cv_lo": [round(float(x), 8) for x in cfg.cv_lo],
        "cv_hi": [round(float(x), 8) for x in cfg.cv_hi],
        "cv_tracked": [float(x) for x in cfg.cv_tracked],
        "cv_zone": [float(x) for x in cfg.cv_zone],
        "cv_integ": [bool(x) for x in cfg.cv_integ],
        "cv_priority": [round(float(x), 8) for x in cfg.cv_priority],
        "cv_noise_std": [round(float(x), 8) for x in cfg.cv_noise_std],
        "cv_trip_lo": [round(float(x), 8) for x in cfg.cv_trip_lo],
        "cv_trip_hi": [round(float(x), 8) for x in cfg.cv_trip_hi],
        "mv_lo": [round(float(x), 8) for x in cfg.mv_lo],
        "mv_hi": [round(float(x), 8) for x in cfg.mv_hi],
        "mv_slew": [round(float(x), 8) for x in cfg.mv_slew],
        "pairing": [int(i) for i in cfg.pairing],
        "gain_sign": [float(np.sign(x)) for x in cfg.gain_sign],
        "loss_spec": {
            "huber_delta": float(HUBER_DELTA),
            "zone_weight": float(ZONE_WEIGHT),
            "move_weight": float(MOVE_WEIGHT),
            "l_fail": float(L_FAIL),
        },
        "episodes": ep_entries,
    }


def manifest_sha256(manifest: dict[str, Any]) -> str:
    canonical_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


def audit_external_env(
    make_env: Callable[[], ExternalEnv],
    diag: dict[str, Any],
    *,
    max_hold_drift_bands: float = 0.05,
    min_paired_gain: float = 0.05,
    determinism_steps: int = 5,
) -> dict[str, Any]:
    """Run hard referee physics & determinism integrity gates on an external simulator plant."""
    env = make_env()
    cfg = env.config
    checks: list[dict[str, Any]] = []

    # 1. Steady-state hold drift gate
    drifts = diag.get("hold_max_drift_bands", {})
    max_drift = max((float(v) for v in drifts.values()), default=float("inf"))
    checks.append(
        {
            "name": "steady_state_hold_drift",
            "passed": bool(math.isfinite(max_drift) and max_drift <= max_hold_drift_bands),
            "detail": f"max_drift={max_drift:.4f} bands (limit <= {max_hold_drift_bands})",
        }
    )

    # 2. Black-box empirical vs configured sign consistency gate
    emp = [float(x) for x in diag.get("paired_empirical_signs", [])]
    conf = [float(x) for x in diag.get("paired_configured_signs", [])]
    signs_ok = len(emp) == len(conf) and len(emp) > 0 and all(e == c and e != 0.0 for e, c in zip(emp, conf))
    checks.append(
        {
            "name": "paired_sign_consistency",
            "passed": bool(signs_ok),
            "detail": f"empirical={emp} vs configured={conf}",
        }
    )

    # 3. Non-zero paired controllability gate
    gains = np.asarray(diag.get("terminal_gain_pub", []), dtype=np.float64)
    paired_gains = [abs(float(gains[cfg.pairing[j], j])) for j in range(len(cfg.pairing))] if gains.ndim == 2 else []
    min_g = min(paired_gains) if paired_gains else 0.0
    checks.append(
        {
            "name": "nonzero_paired_controllability",
            "passed": bool(len(paired_gains) == len(cfg.mv_names) and min_g >= min_paired_gain),
            "detail": f"min_abs_paired_gain={min_g:.4f} (limit >= {min_paired_gain})",
        }
    )

    # 4. Operating-point feasibility & safety margin gate
    y0_in_zone = bool(np.all((cfg.y0 > cfg.cv_lo) & (cfg.y0 < cfg.cv_hi)))
    y0_in_trip = bool(np.all((cfg.y0 > cfg.cv_trip_lo) & (cfg.y0 < cfg.cv_trip_hi)))
    u0_in_mv = bool(np.all((cfg.u0 > cfg.mv_lo) & (cfg.u0 < cfg.mv_hi)))
    checks.append(
        {
            "name": "operating_point_margin",
            "passed": bool(y0_in_zone and y0_in_trip and u0_in_mv),
            "detail": f"y0_in_zone={y0_in_zone}, y0_in_trip={y0_in_trip}, u0_in_mv={u0_in_mv}",
        }
    )

    # 5. Bit-exact reset() determinism gate (zero cross-episode state leakage)
    u_probe = np.clip(cfg.u0 + 0.5 * cfg.mv_slew, cfg.mv_lo, cfg.mv_hi)
    trajs = []
    det_err = ""
    for _ in range(2):
        y_init = env.reset().astype(np.float64)
        rows = [y_init]
        for k in range(determinism_steps):
            yk, failed, msg = env.step(u_probe)
            if failed or not np.all(np.isfinite(yk)):
                det_err = f"probe failed at k={k}: {msg}"
                break
            rows.append(yk.astype(np.float64))
        trajs.append(np.stack(rows, axis=0))
    if det_err or trajs[0].shape != trajs[1].shape:
        det_ok = False
        max_diff = float("inf")
    else:
        max_diff = float(np.max(np.abs(trajs[0] - trajs[1])))
        det_ok = bool(math.isfinite(max_diff) and max_diff <= 1e-9)
    checks.append(
        {
            "name": "reset_determinism",
            "passed": det_ok,
            "detail": det_err or f"max_abs_diff={max_diff:.3e} over {determinism_steps} probe steps",
        }
    )

    all_passed = all(c["passed"] for c in checks)
    return {
        "passed": bool(all_passed),
        "checks": checks,
    }
