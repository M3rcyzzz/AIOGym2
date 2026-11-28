"""Generic `--ctl MODULE:FACTORY --arg ARG` controller plugin loader for AIOGym-Bench H5.

Zero `aio` coupling. Supports both built-in benchmark reference aliases (`hold`, `simc_pi`,
`static_mpc`, `step_test_mpc`, `adaptive_mpc`, `exact_linear_now`, `oracle_nmpc`) and arbitrary
external Python factories specified as `package.module:factory_fn`.
"""
from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable, Optional

from hflash.control.baselines import AdaptiveMPC, Hold, SIMCPI, StaticMPC, StepTestMPC
from hflash.control.oracle import ExactLinearNow, OracleNMPC
from hflash.core.types import ProcessBatch

BUILTIN_CONTROLLERS: tuple[str, ...] = (
    "hold",
    "simc_pi",
    "static_mpc",
    "step_test_mpc",
    "adaptive_mpc",
    "exact_linear_now",
    "oracle_nmpc",
)


def load_factory(spec: str) -> Callable[..., Any]:
    """Import and return the callable named by `'package.module:factory'`."""
    mod_name, sep, fn_name = spec.partition(":")
    if not sep or not mod_name or not fn_name:
        raise ValueError(
            f"--ctl expects 'MODULE:FACTORY' or a built-in alias ({', '.join(BUILTIN_CONTROLLERS)}), got {spec!r}"
        )
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, fn_name):
        raise AttributeError(f"Module {mod_name!r} has no attribute {fn_name!r}")
    fn = getattr(mod, fn_name)
    if not callable(fn):
        raise TypeError(f"{spec!r} resolved to non-callable object {type(fn).__name__}")
    return fn


def _build_builtin(
    alias: str,
    *,
    batch: Optional[ProcessBatch] = None,
    arg: Optional[str] = None,
    horizon: int = 60,
) -> tuple[Any, dict[str, Any]]:
    name = alias.strip().lower()
    if name == "hold":
        return Hold(), {"name": "hold", "builtin": True, "privileged": False}
    if name == "step_test_mpc":
        kw = {}
        if arg:
            kw["test_steps"] = int(arg)
        return StepTestMPC(**kw), {"name": "step_test_mpc", "builtin": True, "privileged": False}
    if name == "exact_linear_now":
        return ExactLinearNow(horizon=horizon), {"name": "exact_linear_now", "builtin": True, "privileged": True}
    if name == "oracle_nmpc":
        return OracleNMPC(horizon=min(horizon, 24), linear_horizon=horizon), {"name": "oracle_nmpc", "builtin": True, "privileged": True}

    if name in ("simc_pi", "static_mpc", "adaptive_mpc"):
        if batch is None:
            raise ValueError(f"Built-in commissioned baseline {name!r} requires `batch` at t=0 for commissioning")
        if name == "simc_pi":
            return SIMCPI.from_batch(batch, horizon=horizon), {"name": "simc_pi", "builtin": True, "privileged": False}
        if name == "static_mpc":
            return StaticMPC.from_batch(batch, horizon=horizon), {"name": "static_mpc", "builtin": True, "privileged": False}
        return AdaptiveMPC.from_batch(batch, horizon=horizon), {"name": "adaptive_mpc", "builtin": True, "privileged": False}

    raise KeyError(f"Unknown built-in controller alias: {alias!r}")


def build_controller(
    spec: str,
    arg: Optional[str] = None,
    *,
    device: str = "cpu",
    batch: Optional[ProcessBatch] = None,
    horizon: int = 60,
    **extra_kw: Any,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate a controller from a built-in alias or `'MODULE:FACTORY'` specification.

    Returns `(controller, meta)`. External factories may return `controller` alone or `(controller, meta)`.
    """
    if ":" not in spec and spec.strip().lower() in BUILTIN_CONTROLLERS:
        return _build_builtin(spec, batch=batch, arg=arg, horizon=horizon)

    fn = load_factory(spec)
    sig = inspect.signature(fn)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    call_kw: dict[str, Any] = {}
    if has_varkw or "device" in params:
        call_kw["device"] = device
    for k, v in extra_kw.items():
        if has_varkw or k in params:
            call_kw[k] = v

    pos_params = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varpos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())

    if has_varpos or (len(pos_params) >= 1 and pos_params[0].name not in call_kw):
        out = fn(arg, **call_kw)
    elif has_varkw or "arg" in params:
        out = fn(arg=arg, **call_kw)
    else:
        out = fn(**call_kw)

    if isinstance(out, tuple) and len(out) == 2:
        ctl, meta = out
        meta_dict = dict(meta) if isinstance(meta, dict) else {"meta": meta}
    else:
        ctl, meta_dict = out, {}

    meta_dict.setdefault("spec", spec)
    meta_dict.setdefault("name", spec.split(":")[-1])
    meta_dict.setdefault("privileged", bool(getattr(ctl, "PRIVILEGED", False)))
    return ctl, meta_dict
