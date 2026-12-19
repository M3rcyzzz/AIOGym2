"""AIO M.4 (`DirectRL`): pure-neural history-conditioned direct multi-variable controller."""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "F_REC": ("aio.m4.core", "F_REC"),
    "F_SPEC": ("aio.m4.core", "F_SPEC"),
    "SIZES": ("aio.m4.core", "SIZES"),
    "M4Config": ("aio.m4.core", "M4Config"),
    "Block": ("aio.m4.core", "Block"),
    "DirectPolicy": ("aio.m4.core", "DirectPolicy"),
    "decode": ("aio.m4.core", "decode"),
    "fast_inputs": ("aio.m4.core", "fast_inputs"),
    "model_size": ("aio.m4.core", "model_size"),
    "model_name": ("aio.m4.core", "model_name"),
    "load_m4_actor": ("aio.m4.core", "load_m4_actor"),
    "Channel": ("aio.m4.handoff", "Channel"),
    "Event": ("aio.m4.handoff", "Event"),
    "SignalRecord": ("aio.m4.handoff", "SignalRecord"),
    "SignalState": ("aio.m4.handoff", "SignalState"),
    "AIO": ("aio.m4.handoff", "AIO"),
    "AIOM4PublicController": ("aio.m4.hflash_controller", "AIOM4PublicController"),
}

__all__ = [
    "M4Config",
    "DirectPolicy",
    "SIZES",
    "F_REC",
    "F_SPEC",
    "decode",
    "fast_inputs",
    "model_size",
    "model_name",
    "load_m4_actor",
    "Channel",
    "Event",
    "SignalRecord",
    "SignalState",
    "AIO",
    "AIOM4PublicController",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
