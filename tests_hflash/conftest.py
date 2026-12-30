"""Pytest configuration for `tests_hflash/`: deterministic sharding and CPU thread pinning.

1. Pins PyTorch intra-op and inter-op CPU thread pools to 1 thread whenever
   `OMP_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, or `pytest-xdist` is active,
   preventing ATen/MKL/OpenMP thread oversubscription across parallel workers.
2. Supports deterministic, disjoint, exhaustive test-level sharding via
   `HFLASH_TEST_SHARD=<index>/<total>` (1-indexed, e.g. `1/3`, `2/3`, `3/3`).
   Runs at `trylast=True` so mark/keyword filtering (`-m "not slow"`, `-k`)
   is applied first and every remaining test is assigned to exactly one shard
   based on a platform-independent SHA-256 hash of its canonical node ID.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Sequence, TypeVar

import pytest

_SHARD_RX = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
_T = TypeVar("_T")


def _configure_single_thread_torch() -> tuple[int, int] | None:
    """Pin PyTorch intra-op and inter-op thread pools to 1 when single-thread or xdist mode is active."""
    want_single = (
        os.environ.get("OMP_NUM_THREADS") == "1"
        or os.environ.get("TORCH_NUM_THREADS") == "1"
        or "PYTEST_XDIST_WORKER" in os.environ
    )
    if not want_single:
        return None
    try:
        import torch
    except Exception:
        return None
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    try:
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op thread pool was already started before conftest loaded; intra-op is pinned to 1.
        pass
    return (int(torch.get_num_threads()), int(torch.get_num_interop_threads()))


def _parse_shard_spec(raw: str) -> tuple[int, int]:
    """Parse and validate `<index>/<total>` (1-indexed) shard specification."""
    m = _SHARD_RX.match(raw)
    if m is None:
        raise pytest.UsageError(
            f"Invalid HFLASH_TEST_SHARD={raw!r}; expected '<index>/<total>' (e.g. '1/3')."
        )
    shard_index = int(m.group(1))
    shard_total = int(m.group(2))
    if shard_total < 1 or shard_index < 1 or shard_index > shard_total:
        raise pytest.UsageError(
            f"Invalid HFLASH_TEST_SHARD={raw!r}; require 1 <= index <= total and total >= 1."
        )
    return shard_index, shard_total


def _shard_for_nodeid(nodeid: str, shard_total: int) -> int:
    """Map a pytest node ID deterministically to a 1-indexed shard in `[1, shard_total]`."""
    canonical = nodeid.replace("\\", "/")
    digest = hashlib.sha256(canonical.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % shard_total) + 1


def _partition_items_for_shard(
    items: Sequence[_T],
    shard_index: int,
    shard_total: int,
) -> tuple[list[_T], list[_T]]:
    """Split collected items into `(selected, deselected)` for `(shard_index, shard_total)`."""
    selected: list[_T] = []
    deselected: list[_T] = []
    for item in items:
        nodeid = getattr(item, "nodeid", str(item))
        if _shard_for_nodeid(nodeid, shard_total) == shard_index:
            selected.append(item)
        else:
            deselected.append(item)
    return selected, deselected


def pytest_configure(config: pytest.Config) -> None:
    _configure_single_thread_torch()
    raw_shard = os.environ.get("HFLASH_TEST_SHARD", "").strip()
    if raw_shard:
        # Validate eagerly at startup so malformed shard specs fail fast before collection.
        _parse_shard_spec(raw_shard)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    raw_shard = os.environ.get("HFLASH_TEST_SHARD", "").strip()
    if not raw_shard:
        return
    shard_index, shard_total = _parse_shard_spec(raw_shard)
    if shard_total == 1:
        return
    selected, deselected = _partition_items_for_shard(items, shard_index, shard_total)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
