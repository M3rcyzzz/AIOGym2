"""Core data structures for hflash: FaultSpec, SimState, ProcessBatch, StepOut.

Zero teacher overhead by default (`Fr` and DMC matrices are never stored on `ProcessBatch`).
All tensors support native `.to(device, dtype)`, `.pin_memory()`, `.clone()`, `.freeze_at(k)`,
and declarative `.with_faults(FaultSpec)`.
"""
from __future__ import annotations

import copy
import math
from dataclasses import InitVar, dataclass, fields, replace
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.engine.solver import Mech
from hflash.protocol.obs import PublicSpec, make_spec

DMAX: int = 128          # maximum transport delay buffer depth (supports dd in [28, 64] at phi=0.5)
HORIZON: int = 720
NSEG: int = 16
BIG: int = 10**9
L_FAIL: float = 500.0    # capped failure penalty for NaN/Inf actions or numerical blowup
F_MAX: int = 3           # default concurrent fault slot count

FAULT_KINDS: tuple[str, ...] = ("bad", "freeze", "drift", "stick", "slew_degrade", "dropout")
FAULT_BAD, FAULT_FREEZE, FAULT_DRIFT, FAULT_STICK, FAULT_SLEW_DEGRADE, FAULT_DROPOUT = range(6)


def _move_tensor(v: Any, device: Optional[torch.device], dtype: Optional[torch.dtype]) -> Any:
    if not isinstance(v, torch.Tensor):
        return v
    if dtype is not None and v.is_floating_point():
        return v.to(device=device if device is not None else v.device, dtype=dtype)
    if device is not None:
        return v.to(device=device)
    return v


def _has_pin_accelerator() -> bool:
    if torch.cuda.is_available():
        return True
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "is_available"):
        return bool(torch.accelerator.is_available())
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return True
    return False


def _pin_tensor(v: Any) -> Any:
    if isinstance(v, torch.Tensor) and v.device.type == "cpu" and _has_pin_accelerator():
        return v.pin_memory()
    return v


@dataclass
class FaultSpec:
    """Declarative pure-tensor fault specification supporting single or concurrent compound faults.

    All tensors have leading shape `(B, F)` where `F >= 1` (default `F_MAX = 3` concurrent slots).
    Fault kinds (indices in `FAULT_KINDS`):
      0: bad          — instrument bad quality (holds last un-drifted good reading before drift, sets cv_known=0)
      1: freeze       — transmitter frozen at pre-freeze published reading (no quality flag; keeps un-drifted `last` intact)
      2: drift        — linear measurement drift by `param` over `dur` steps (no quality flag; added atop un-drifted reading)
      3: stick        — valve stem stuck at previous position regardless of command
      4: slew_degrade — actual actuator slew rate scaled by `param` in (0, 1] (public mv_slew stays nominal)
      5: dropout      — intermittent instrument packet dropout with probability `param` in [0, 1];
                        if `flagged=True`, sets cv_known=0 on dropped ticks, else silently holds last un-drifted reading (before active drift)
    """

    active: torch.Tensor       # (B, F) bool
    kind: torch.Tensor         # (B, F) int64
    row_mask: torch.Tensor     # (B, F, ncv) bool
    mv_mask: torch.Tensor      # (B, F, nmv) bool
    k0: torch.Tensor           # (B, F) int64
    dur: torch.Tensor          # (B, F) int64
    param: torch.Tensor        # (B, F) float (drift end offset | slew multiplier | dropout prob)
    flagged: torch.Tensor      # (B, F) bool (for dropout: whether cv_known=0 on dropped ticks)

    @property
    def batch_size(self) -> int:
        return int(self.active.shape[0])

    @property
    def n_slots(self) -> int:
        return int(self.active.shape[1])

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "FaultSpec":
        dev = torch.device(device) if device is not None else None
        return FaultSpec(
            active=_move_tensor(self.active, dev, None),
            kind=_move_tensor(self.kind, dev, None),
            row_mask=_move_tensor(self.row_mask, dev, None),
            mv_mask=_move_tensor(self.mv_mask, dev, None),
            k0=_move_tensor(self.k0, dev, None),
            dur=_move_tensor(self.dur, dev, None),
            param=_move_tensor(self.param, dev, dtype),
            flagged=_move_tensor(self.flagged, dev, None),
        )

    def pin_memory(self) -> "FaultSpec":
        return FaultSpec(**{f.name: _pin_tensor(getattr(self, f.name)) for f in fields(self)})

    def clone(self) -> "FaultSpec":
        return FaultSpec(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    @classmethod
    def empty(
        cls,
        batch_size: int,
        ncv: int,
        nmv: int,
        slots: int = F_MAX,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "FaultSpec":
        dev = torch.device(device)
        return cls(
            active=torch.zeros(batch_size, slots, dtype=torch.bool, device=dev),
            kind=torch.zeros(batch_size, slots, dtype=torch.long, device=dev),
            row_mask=torch.zeros(batch_size, slots, ncv, dtype=torch.bool, device=dev),
            mv_mask=torch.zeros(batch_size, slots, nmv, dtype=torch.bool, device=dev),
            k0=torch.zeros(batch_size, slots, dtype=torch.long, device=dev),
            dur=torch.ones(batch_size, slots, dtype=torch.long, device=dev),
            param=torch.zeros(batch_size, slots, dtype=dtype, device=dev),
            flagged=torch.ones(batch_size, slots, dtype=torch.bool, device=dev),
        )

    @classmethod
    def from_single(
        cls,
        *,
        batch_size: int,
        ncv: int,
        nmv: int,
        kind: Union[str, int],
        k0: Union[int, Sequence[int], torch.Tensor],
        dur: Union[int, Sequence[int], torch.Tensor],
        row_idx: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
        mv_idx: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
        param: Union[float, Sequence[float], torch.Tensor] = 0.0,
        flagged: Union[bool, Sequence[bool], torch.Tensor] = True,
        active: Optional[Union[bool, Sequence[bool], torch.Tensor]] = None,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "FaultSpec":
        """Convenience builder for a 1-slot FaultSpec."""
        dev = torch.device(device)
        kind_id = FAULT_KINDS.index(kind) if isinstance(kind, str) else int(kind)
        if not 0 <= kind_id < len(FAULT_KINDS):
            raise ValueError(f"invalid fault kind {kind!r}")

        def _vec(val: Any, dt: torch.dtype) -> torch.Tensor:
            t = torch.as_tensor(val, dtype=dt, device=dev)
            if t.ndim == 0:
                t = t.expand(batch_size).clone()
            return t.reshape(batch_size, 1)

        act_t = torch.ones(batch_size, 1, dtype=torch.bool, device=dev) if active is None else _vec(active, torch.bool)
        kind_t = torch.full((batch_size, 1), kind_id, dtype=torch.long, device=dev)
        row_m = torch.zeros(batch_size, 1, ncv, dtype=torch.bool, device=dev)
        mv_m = torch.zeros(batch_size, 1, nmv, dtype=torch.bool, device=dev)
        ar = torch.arange(batch_size, device=dev)
        if row_idx is not None:
            ri = _vec(row_idx, torch.long)[:, 0]
            valid = ri >= 0
            row_m[ar[valid], 0, ri[valid]] = True
        if mv_idx is not None:
            mi = _vec(mv_idx, torch.long)[:, 0]
            valid = mi >= 0
            mv_m[ar[valid], 0, mi[valid]] = True
        return cls(
            active=act_t,
            kind=kind_t,
            row_mask=row_m,
            mv_mask=mv_m,
            k0=_vec(k0, torch.long),
            dur=_vec(dur, torch.long),
            param=_vec(param, dtype),
            flagged=_vec(flagged, torch.bool),
        )

    @classmethod
    def combine(cls, specs: Sequence["FaultSpec"]) -> "FaultSpec":
        """Concatenate multiple FaultSpec objects along the fault slot axis F."""
        if not specs:
            raise ValueError("FaultSpec.combine requires at least one FaultSpec")
        return cls(
            active=torch.cat([s.active for s in specs], dim=1),
            kind=torch.cat([s.kind for s in specs], dim=1),
            row_mask=torch.cat([s.row_mask for s in specs], dim=1),
            mv_mask=torch.cat([s.mv_mask for s in specs], dim=1),
            k0=torch.cat([s.k0 for s in specs], dim=1),
            dur=torch.cat([s.dur for s in specs], dim=1),
            param=torch.cat([s.param for s in specs], dim=1),
            flagged=torch.cat([s.flagged for s in specs], dim=1),
        )

    def freeze_at(self, k: int) -> "FaultSpec":
        """Freeze declarative faults causally at decision `k`.

        Drops all future (`k0 > k`) and expired (`k >= k0 + dur`) faults, and locks currently active
        fault slots indefinitely (`dur = BIG`) so counterfactual lookahead never peeks at future fault
        start or end times. Active `FAULT_DRIFT` slots freeze at their exact causal bias at step `k`.
        """
        on = self.active & (k >= self.k0) & (k < self.k0 + self.dur)
        is_drift = on & (self.kind == FAULT_DRIFT)
        frac_k = ((k + 1 - self.k0).to(self.param.dtype) / self.dur.clamp_min(1).to(self.param.dtype)).clamp(0.0, 1.0)
        param_f = torch.where(is_drift, self.param * frac_k, self.param).clone()
        k0_f = torch.where(is_drift, torch.full_like(self.k0, -1), torch.zeros_like(self.k0))
        return FaultSpec(
            active=on,
            kind=self.kind.clone(),
            row_mask=self.row_mask.clone(),
            mv_mask=self.mv_mask.clone(),
            k0=k0_f,
            dur=torch.full_like(self.dur, BIG),
            param=param_f,
            flagged=self.flagged.clone(),
        )

    def select_units(self, idx: torch.Tensor) -> "FaultSpec":
        """Slice a subset of batch episodes along axis 0."""
        return FaultSpec(**{f.name: getattr(self, f.name)[idx].clone() for f in fields(self)})


@dataclass
class CapSpec:
    """Declarative inner-loop saturation / upstream supply-curtailment schedule for MVs.

    During `[k0, k0 + dur)` on active channels:
      - Actual inner-loop achieved output `xv` is clamped to `[cap_lo, cap_hi]`.
      - When `narrow_lim` is False, commanded `u` remains constrained only by `[ulo, uhi]`,
        allowing setpoint windup if the controller ignores saturation and causing a surge
        when supply recovers at `k0 + dur`.
      - When `narrow_lim` is True, public and stepped MV command limits `[ulo, uhi]` intersect
        with `[cap_lo, cap_hi]` via `command_bounds()`. When disjoint, upper-level task authority
        takes precedence for commanded `u` (collapsing symmetrically to the nearest task-permitted
        endpoint) while realized `xv` still independently obeys `[cap_lo, cap_hi]`.
      - When `expose_obs` is True, `observe()` emits optional `mv_achieved` and `mv_sat`.
    """

    active: torch.Tensor       # (B, nmv) bool
    k0: torch.Tensor           # (B, nmv) int64
    dur: torch.Tensor          # (B, nmv) int64
    cap_lo: torch.Tensor       # (B, nmv) float
    cap_hi: torch.Tensor       # (B, nmv) float
    expose_obs: torch.Tensor   # (B,) bool
    narrow_lim: torch.Tensor   # (B,) bool

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "CapSpec":
        dev = torch.device(device) if device is not None else None
        return CapSpec(
            active=_move_tensor(self.active, dev, None),
            k0=_move_tensor(self.k0, dev, None),
            dur=_move_tensor(self.dur, dev, None),
            cap_lo=_move_tensor(self.cap_lo, dev, dtype),
            cap_hi=_move_tensor(self.cap_hi, dev, dtype),
            expose_obs=_move_tensor(self.expose_obs, dev, None),
            narrow_lim=_move_tensor(self.narrow_lim, dev, None),
        )

    def pin_memory(self) -> "CapSpec":
        return CapSpec(**{f.name: _pin_tensor(getattr(self, f.name)) for f in fields(self)})

    def clone(self) -> "CapSpec":
        return CapSpec(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    def active_at(self, k: int) -> torch.Tensor:
        return self.active & (k >= self.k0) & (k < self.k0 + self.dur)

    def freeze_at(self, k: int) -> "CapSpec":
        """Freeze curtailment causally at decision `k` (drop future/expired, hold active indefinitely)."""
        on = self.active_at(k)
        return CapSpec(
            active=on.clone(),
            k0=torch.zeros_like(self.k0),
            dur=torch.full_like(self.dur, BIG),
            cap_lo=self.cap_lo.clone(),
            cap_hi=self.cap_hi.clone(),
            expose_obs=self.expose_obs.clone(),
            narrow_lim=self.narrow_lim.clone(),
        )

    def select_units(self, idx: torch.Tensor) -> "CapSpec":
        return CapSpec(**{f.name: getattr(self, f.name)[idx].clone() for f in fields(self)})


@dataclass
class SimState:
    """Complete simulation state for a batch of B episodes."""

    u: torch.Tensor
    prev_u: torch.Tensor
    ua: torch.Tensor
    xv: torch.Tensor
    buf: torch.Tensor
    sr: torch.Tensor
    si: torch.Tensor
    l1: torch.Tensor
    l2: torch.Tensor
    v: torch.Tensor
    fl: torch.Tensor
    mx: torch.Tensor
    ou: torch.Tensor
    d: torch.Tensor
    odr: torch.Tensor
    od: torch.Tensor
    ys: torch.Tensor
    cn: torch.Tensor
    held: torch.Tensor
    pend: torch.Tensor
    age: torch.Tensor
    bad: torch.Tensor
    dropped: torch.Tensor
    last: torch.Tensor
    y: torch.Tensor
    prev_y: torch.Tensor
    yt: torch.Tensor
    target: torch.Tensor
    last_target: torch.Tensor
    thist: torch.Tensor
    rhist: torch.Tensor
    alo: torch.Tensor
    ahi: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    fail: torch.Tensor
    tripped: torch.Tensor
    phi: torch.Tensor
    dead_steps: torch.Tensor
    phi_hist: Optional[torch.Tensor] = None
    mv_sat: Optional[torch.Tensor] = None
    prev_xv: Optional[torch.Tensor] = None
    xv_hist: InitVar[Optional[torch.Tensor]] = None
    wiring_state: InitVar[Optional[Any]] = None

    def __post_init__(
        self,
        xv_hist: Optional[torch.Tensor] = None,
        wiring_state: Optional[Any] = None,
    ) -> None:
        self.xv_hist: Optional[torch.Tensor] = xv_hist
        self.wiring_state: Optional[Any] = wiring_state

    def clone(self) -> "SimState":
        return SimState(
            **{
                f.name: (getattr(self, f.name).clone() if getattr(self, f.name) is not None else None)
                for f in fields(self)
            },
            xv_hist=(self.xv_hist.clone() if self.xv_hist is not None else None),
            wiring_state=(self.wiring_state.clone() if self.wiring_state is not None else None),
        )

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "SimState":
        dev = torch.device(device) if device is not None else None
        return SimState(
            **{
                f.name: (_move_tensor(getattr(self, f.name), dev, dtype) if getattr(self, f.name) is not None else None)
                for f in fields(self)
            },
            xv_hist=(_move_tensor(self.xv_hist, dev, dtype) if self.xv_hist is not None else None),
            wiring_state=(self.wiring_state.to(dev, dtype) if self.wiring_state is not None else None),
        )

    def replace(self, **kwargs: Any) -> "SimState":
        xh = kwargs.pop("xv_hist", self.xv_hist)
        ws = kwargs.pop("wiring_state", self.wiring_state)
        return replace(self, xv_hist=xh, wiring_state=ws, **kwargs)

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "SimState":
        idx = (
            indices.to(device=self.u.device, dtype=torch.long)
            if isinstance(indices, torch.Tensor)
            else torch.tensor([int(i) for i in indices], dtype=torch.long, device=self.u.device)
        )
        return SimState(
            **{
                f.name: (getattr(self, f.name)[idx].clone() if getattr(self, f.name) is not None else None)
                for f in fields(self)
            },
            xv_hist=(self.xv_hist[idx].clone() if self.xv_hist is not None else None),
            wiring_state=(self.wiring_state.select_units(idx) if self.wiring_state is not None else None),
        )

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            f.name: (getattr(self, f.name).clone() if getattr(self, f.name) is not None else None)
            for f in fields(self)
        }
        out["xv_hist"] = self.xv_hist.clone() if self.xv_hist is not None else None
        out["wiring_state"] = self.wiring_state.state_dict() if self.wiring_state is not None else None
        return out

    @classmethod
    def load_state_dict(cls, state_dict: Mapping[str, Any]) -> "SimState":
        kw: dict[str, Any] = {}
        for f in fields(cls):
            val = state_dict.get(f.name)
            kw[f.name] = val.clone() if isinstance(val, torch.Tensor) else val
        xh_raw = state_dict.get("xv_hist")
        xh = xh_raw.clone() if isinstance(xh_raw, torch.Tensor) else xh_raw
        ws_raw = state_dict.get("wiring_state")
        ws = None
        if ws_raw is not None:
            from hflash.wiring import WiringSimState

            ws = WiringSimState.load_state_dict(ws_raw)
        return cls(**kw, xv_hist=xh, wiring_state=ws)


@dataclass
class MechGroupRuntime:
    """Runtime mapping for a bucket of mechanistic episodes sharing one `hflash.engine.solver.Mech`."""

    idx: torch.Tensor       # (m,) long episode indices in ProcessBatch
    ar: torch.Tensor        # (m,) long 0..m-1
    m: Mech                 # batched mechanistic engine
    din: torch.Tensor       # (m, nw) long input transport delays
    chan: torch.Tensor      # (m, nw) long shell channel indices
    wbase: torch.Tensor     # (m, nw) float
    wscale: torch.Tensor    # (m, nw) float
    rlo: torch.Tensor       # (m, ny) float
    rspan: torch.Tensor     # (m, ny) float
    orow: torch.Tensor      # (m, ny) long output row indices (NCV for unused)
    P: torch.Tensor         # (m, nseg, np) float mechanistic parameters per segment
    x0: torch.Tensor        # (m, nx) float initial states

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "MechGroupRuntime":
        dev = torch.device(device) if device is not None else None
        return MechGroupRuntime(
            idx=_move_tensor(self.idx, dev, None),
            ar=_move_tensor(self.ar, dev, None),
            m=self.m.to(device=dev, dtype=dtype),
            din=_move_tensor(self.din, dev, None),
            chan=_move_tensor(self.chan, dev, None),
            wbase=_move_tensor(self.wbase, dev, dtype),
            wscale=_move_tensor(self.wscale, dev, dtype),
            rlo=_move_tensor(self.rlo, dev, dtype),
            rspan=_move_tensor(self.rspan, dev, dtype),
            orow=_move_tensor(self.orow, dev, None),
            P=_move_tensor(self.P, dev, dtype),
            x0=_move_tensor(self.x0, dev, dtype),
        )

    def pin_memory(self) -> "MechGroupRuntime":
        return MechGroupRuntime(
            idx=_pin_tensor(self.idx),
            ar=_pin_tensor(self.ar),
            m=self.m,
            din=_pin_tensor(self.din),
            chan=_pin_tensor(self.chan),
            wbase=_pin_tensor(self.wbase),
            wscale=_pin_tensor(self.wscale),
            rlo=_pin_tensor(self.rlo),
            rspan=_pin_tensor(self.rspan),
            orow=_pin_tensor(self.orow),
            P=_pin_tensor(self.P),
            x0=_pin_tensor(self.x0),
        )


def pack_layout(d: dict[str, torch.Tensor], field_names: Sequence[str]) -> tuple[dict[str, tuple[int, int, tuple[int, ...]]], int]:
    """Compute flat slice layout `(start, end, shape)` for a dictionary of `(B, ...)` tensors."""
    lay: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    offset = 0
    for q in field_names:
        s = tuple(d[q].shape[1:])
        n = math.prod(s)
        lay[q] = (offset, offset + n, s)
        offset += n
    return lay, offset


def flatten_fields(d: dict[str, torch.Tensor], field_names: Sequence[str]) -> torch.Tensor:
    return torch.cat([d[q].flatten(1) for q in field_names], dim=1)


def view_fields(
    flat: torch.Tensor,
    lay: dict[str, tuple[int, int, tuple[int, ...]]],
    subset: Optional[Sequence[str]] = None,
) -> dict[str, torch.Tensor]:
    b_sz = flat.shape[0]
    if subset is None:
        return {
            q: (flat[:, a:b] if len(s) == 1 else flat[:, a:b].reshape(b_sz, *s))
            for q, (a, b, s) in lay.items()
        }
    out: dict[str, torch.Tensor] = {}
    for q in subset:
        entry = lay.get(q)
        if entry is not None:
            a, b, s = entry
            out[q] = flat[:, a:b] if len(s) == 1 else flat[:, a:b].reshape(b_sz, *s)
    return out


class ProcessBatch:
    """Slim, teacher-free batch of B process control episodes (linear and/or mechanistic).

    Supports:
      - Arbitrary `(ncv, nmv, nd, nq)` dimensions and configurable `dmax` (default 128)
      - Native `.to(device, dtype)`, `.pin_memory()`, `.freeze_at(k)`, `.with_faults(FaultSpec)`
      - Declarative `FaultSpec` (zero monkey-patching)
      - Optional `tgt_ramp` for reachable grade-transition target ramps
      - Optional per-segment `bias` (in `P`) or static `c['bias']`
      - Optional CV/MV slot permutations (`row_perm`, `mv_perm`) and `blind` DV masking
      - Stateless PRNG `seed` (int or `(B,)` int64 tensor) — zero mutable `torch.Generator`
    """

    def __init__(
        self,
        *,
        n: int,
        dims: tuple[int, int, int, int],
        P: torch.Tensor,
        lay: dict[str, tuple[int, int, tuple[int, ...]]],
        T: torch.Tensor,
        tlay: dict[str, tuple[int, int, tuple[int, ...]]],
        c: dict[str, torch.Tensor],
        start: dict[str, torch.Tensor],
        seg_k: torch.Tensor,
        kinds: torch.Tensor,
        ramp: torch.Tensor,
        hold_k: torch.Tensor,
        k_first: Optional[torch.Tensor] = None,
        settled_k: Optional[torch.Tensor] = None,
        tgt_ramp: Optional[torch.Tensor] = None,
        s0: int = 0,
        dmax: int = DMAX,
        seed: Union[int, torch.Tensor] = 0,
        mech_groups: Optional[list[MechGroupRuntime]] = None,
        faults: Optional[FaultSpec] = None,
        cap: Optional[CapSpec] = None,
        row_perm: Optional[torch.Tensor] = None,
        mv_perm: Optional[torch.Tensor] = None,
        blind: bool = False,
        row_names: Optional[Sequence[str]] = None,
        mv_names: Optional[Sequence[str]] = None,
        family_id: Optional[torch.Tensor] = None,
        meta: Optional[dict[str, Any]] = None,
        wiring_spec: Optional[Any] = None,
    ) -> None:
        self.n = int(n)
        self.ncv, self.nmv, self.nd, self.nq = (int(x) for x in dims)
        self.ndq = self.nd + self.nq
        self.nu = self.nmv + self.ndq
        self.dims = (self.ncv, self.nmv, self.nd, self.nq, self.ndq, self.nu)
        self.nnorm = self.ndq + 3 * self.ncv
        # Extra uniform channel (5th * ncv) serves stateless intermittent dropout in FaultSpec
        self.nuni = 5 * self.ncv
        self.P = P
        self.lay = lay
        self.T = T
        self.tlay = tlay
        self.c = c
        self.start = start
        self.seg_k = seg_k
        self.kinds = kinds
        self.ramp = ramp
        self.hold_k = hold_k
        self.nseg = int(seg_k.shape[1])
        self.device = P.device
        self.dtype = P.dtype
        self.ar = torch.arange(self.n, device=self.device, dtype=torch.long)
        self.k_first = (
            k_first
            if k_first is not None
            else (seg_k[:, 1].clamp(0, HORIZON) if self.nseg > 1 else torch.zeros(self.n, dtype=torch.long, device=self.device))
        )
        self.settled_k = settled_k if settled_k is not None else seg_k.clone()
        self.tgt_ramp = tgt_ramp
        self.s0 = int(s0)
        self.dmax = int(dmax)
        self.seed = seed.to(self.device, torch.int64) if isinstance(seed, torch.Tensor) else int(seed)
        self.mech_groups: list[MechGroupRuntime] = list(mech_groups) if mech_groups is not None else []
        self.faults = faults
        self.cap = cap
        self.row_perm = row_perm.to(self.device, torch.long) if row_perm is not None else None
        self.mv_perm = mv_perm.to(self.device, torch.long) if mv_perm is not None else None
        self.blind = bool(blind)
        self.row_names = tuple(row_names) if row_names is not None else tuple(f"cv_{i}" for i in range(self.ncv))
        self.mv_names = tuple(mv_names) if mv_names is not None else tuple(f"mv_{j}" for j in range(self.nmv))
        self.family_id = family_id.to(self.device, torch.long) if family_id is not None else None
        self.meta: dict[str, Any] = dict(meta) if meta is not None else {}
        self.wiring_spec: Optional[Any] = wiring_spec
        # Precomputed lightweight runtime caches (zero host sync on subsequent steps)
        from hflash.core.rng import compute_row_key, get_j_mix

        self._rng_row_key: torch.Tensor = compute_row_key(self.seed, self.n, self.device)
        self._rng_j_mix: torch.Tensor = get_j_mix(max(self.nnorm, self.nuni, 1), self.device)
        self._zero_seg: torch.Tensor = torch.zeros(self.n, dtype=torch.long, device=self.device)
        if self.mv_perm is not None:
            if self.mv_perm.ndim == 1:
                inv = torch.empty_like(self.mv_perm)
                inv[self.mv_perm] = torch.arange(self.mv_perm.numel(), device=self.device, dtype=torch.long)
                self._mv_perm_inv: Optional[torch.Tensor] = inv
            else:
                inv = torch.empty_like(self.mv_perm)
                inv.scatter_(1, self.mv_perm, torch.arange(self.nmv, device=self.device, dtype=torch.long)[None, :].expand_as(self.mv_perm))
                self._mv_perm_inv = inv
        else:
            self._mv_perm_inv = None
        if "curve_kind" in self.c and self.device.type == "cpu":
            self._has_non_monotone: Optional[bool] = bool((self.c["curve_kind"] > 0).any().item())
        elif "curve_kind" not in self.c:
            self._has_non_monotone = False
        else:
            self._has_non_monotone = None
        if self.device.type == "cpu":
            self._has_all_mech: Optional[bool] = bool(
                len(self.mech_groups) > 0
                and "mrow" in self.c
                and "prc" in self.c
                and bool(((self.c["prc"] <= 0) | (self.c["mrow"] > 0)).all().item())
            )
        else:
            self._has_all_mech = False if len(self.mech_groups) == 0 else None

    @property
    def continuable(self) -> bool:
        """Whether this ProcessBatch can generate subsequent windows via `next_window` / `next_mech_window`.

        Explicitly distinguishes live continuable generator batches (`continuable=True`) from
        frozen or thawed replay-only batches (`continuable=False`, `meta['frozen_replay_only']=True`).
        """
        if bool(self.meta.get("frozen_replay_only", False)):
            return False
        if self.meta.get("continuable") is False:
            return False
        if "_continuation_root" in self.meta:
            root = self.meta["_continuation_root"]
            return isinstance(root, ProcessBatch) and root.continuable
        if "_concat_sources" in self.meta:
            srcs = self.meta["_concat_sources"]
            return isinstance(srcs, (list, tuple)) and len(srcs) > 0 and all(
                isinstance(s, ProcessBatch) and s.continuable for s in srcs
            )
        return (
            self.meta.get("tail") is not None
            or self.meta.get("sub_tails") is not None
            or self.meta.get("mech_tail") is not None
        )

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "ProcessBatch":
        """Move all batch tensors and mechanistic runtimes to `device` and optional float `dtype`."""
        dev = torch.device(device) if device is not None else self.device
        dt = dtype if dtype is not None else self.dtype
        meta_out = dict(self.meta)
        pm = meta_out.get("phys_map")
        if isinstance(pm, dict):
            meta_out["phys_map"] = {
                k: (_move_tensor(v, dev, dt) if isinstance(v, torch.Tensor) else v) for k, v in pm.items()
            }
        for dk in ("declared_cv_lo", "declared_cv_hi", "unit_task_weights", "unit_action_seeds", "unit_noise_keys"):
            if isinstance(meta_out.get(dk), torch.Tensor):
                meta_out[dk] = _move_tensor(meta_out[dk], dev, dt)
        out = ProcessBatch(
            n=self.n,
            dims=(self.ncv, self.nmv, self.nd, self.nq),
            P=_move_tensor(self.P, dev, dt),
            lay=self.lay,
            T=_move_tensor(self.T, dev, dt),
            tlay=self.tlay,
            c={k: _move_tensor(v, dev, dt) for k, v in self.c.items()},
            start={k: _move_tensor(v, dev, dt) for k, v in self.start.items()},
            seg_k=_move_tensor(self.seg_k, dev, None),
            kinds=_move_tensor(self.kinds, dev, None),
            ramp=_move_tensor(self.ramp, dev, dt),
            hold_k=_move_tensor(self.hold_k, dev, None),
            k_first=_move_tensor(self.k_first, dev, None),
            settled_k=_move_tensor(self.settled_k, dev, None),
            tgt_ramp=_move_tensor(self.tgt_ramp, dev, None) if self.tgt_ramp is not None else None,
            s0=self.s0,
            dmax=self.dmax,
            seed=_move_tensor(self.seed, dev, None) if isinstance(self.seed, torch.Tensor) else self.seed,
            mech_groups=[g.to(dev, dt) for g in self.mech_groups],
            faults=self.faults.to(dev, dt) if self.faults is not None else None,
            cap=self.cap.to(dev, dt) if self.cap is not None else None,
            row_perm=_move_tensor(self.row_perm, dev, None) if self.row_perm is not None else None,
            mv_perm=_move_tensor(self.mv_perm, dev, None) if self.mv_perm is not None else None,
            blind=self.blind,
            row_names=self.row_names,
            mv_names=self.mv_names,
            family_id=_move_tensor(self.family_id, dev, None) if self.family_id is not None else None,
            meta=meta_out,
            wiring_spec=self.wiring_spec.to(dev, dt) if self.wiring_spec is not None else None,
        )
        if self._has_non_monotone is not None:
            out._has_non_monotone = self._has_non_monotone
        if self._has_all_mech is not None:
            out._has_all_mech = self._has_all_mech
        return out

    def pin_memory(self) -> "ProcessBatch":
        """Pin all CPU tensors in this batch for asynchronous host-to-device transfers."""
        meta_out = dict(self.meta)
        pm = meta_out.get("phys_map")
        if isinstance(pm, dict):
            meta_out["phys_map"] = {
                k: (_pin_tensor(v) if isinstance(v, torch.Tensor) else v) for k, v in pm.items()
            }
        for dk in ("declared_cv_lo", "declared_cv_hi", "unit_task_weights", "unit_action_seeds", "unit_noise_keys"):
            if isinstance(meta_out.get(dk), torch.Tensor):
                meta_out[dk] = _pin_tensor(meta_out[dk])
        out = ProcessBatch(
            n=self.n,
            dims=(self.ncv, self.nmv, self.nd, self.nq),
            P=_pin_tensor(self.P),
            lay=self.lay,
            T=_pin_tensor(self.T),
            tlay=self.tlay,
            c={k: _pin_tensor(v) for k, v in self.c.items()},
            start={k: _pin_tensor(v) for k, v in self.start.items()},
            seg_k=_pin_tensor(self.seg_k),
            kinds=_pin_tensor(self.kinds),
            ramp=_pin_tensor(self.ramp),
            hold_k=_pin_tensor(self.hold_k),
            k_first=_pin_tensor(self.k_first),
            settled_k=_pin_tensor(self.settled_k),
            tgt_ramp=_pin_tensor(self.tgt_ramp) if self.tgt_ramp is not None else None,
            s0=self.s0,
            dmax=self.dmax,
            seed=_pin_tensor(self.seed) if isinstance(self.seed, torch.Tensor) else self.seed,
            mech_groups=[g.pin_memory() for g in self.mech_groups],
            faults=self.faults.pin_memory() if self.faults is not None else None,
            cap=self.cap.pin_memory() if self.cap is not None else None,
            row_perm=_pin_tensor(self.row_perm) if self.row_perm is not None else None,
            mv_perm=_pin_tensor(self.mv_perm) if self.mv_perm is not None else None,
            blind=self.blind,
            row_names=self.row_names,
            mv_names=self.mv_names,
            family_id=_pin_tensor(self.family_id) if self.family_id is not None else None,
            meta=meta_out,
            wiring_spec=self.wiring_spec.pin_memory() if self.wiring_spec is not None else None,
        )
        out._has_non_monotone = self._has_non_monotone
        out._has_all_mech = self._has_all_mech
        return out

    def with_faults(self, faults: Optional[FaultSpec]) -> "ProcessBatch":
        """Return a shallow copy of this batch with declarative `faults` attached (zero monkey-patch)."""
        out = copy.copy(self)
        out.meta = dict(self.meta)
        out.faults = faults.to(self.device, self.dtype) if faults is not None else None
        return out

    def with_cap(self, cap: Optional[CapSpec]) -> "ProcessBatch":
        """Return a shallow copy of this batch with declarative inner-loop `cap` attached."""
        out = copy.copy(self)
        out.meta = dict(self.meta)
        out.cap = cap.to(self.device, self.dtype) if cap is not None else None
        return out

    def with_wiring(self, wiring_spec: Optional[Any]) -> "ProcessBatch":
        """Return a shallow copy of this batch with compiled `wiring_spec` attached."""
        out = copy.copy(self)
        out.meta = dict(self.meta)
        out.wiring_spec = wiring_spec.to(self.device, self.dtype) if wiring_spec is not None else None
        return out

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "ProcessBatch":
        """Slice a subset of units with bit-exact preservation of stateless PRNG seeds and mechanistic groups."""
        from hflash.core.rng import expand_unit_seeds

        raw_list = [int(i) for i in (indices.tolist() if isinstance(indices, torch.Tensor) else indices)]
        if not raw_list:
            raise ValueError("select_units requires at least one unit index")
        idx_list: list[int] = []
        for i in raw_list:
            i_norm = i + self.n if i < 0 else i
            if i_norm < 0 or i_norm >= self.n:
                raise IndexError(f"select_units index {i} out of range for batch size {self.n}")
            idx_list.append(i_norm)
        idx = torch.tensor(idx_list, dtype=torch.long, device=self.device)
        m = len(idx_list)

        sub_seed: Union[int, torch.Tensor] = expand_unit_seeds(self.seed, self.n, self.device)[idx].clone()

        def _slice_dict(d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {k: (v[idx].clone() if v.ndim > 0 and v.shape[0] == self.n else v.clone()) for k, v in d.items()}

        mg_sub: list[MechGroupRuntime] = []
        if self.mech_groups:
            old_to_new: dict[int, list[int]] = {}
            for new_i, old_i in enumerate(idx_list):
                old_to_new.setdefault(old_i, []).append(new_i)
            for g in self.mech_groups:
                g_old = g.idx.tolist()
                sel_local: list[int] = []
                sel_new: list[int] = []
                for loc_i, orig_u in enumerate(g_old):
                    for ni in old_to_new.get(orig_u, ()):
                        sel_local.append(loc_i)
                        sel_new.append(ni)
                if not sel_local:
                    continue
                loc_t = torch.tensor(sel_local, dtype=torch.long, device=self.device)
                new_t = torch.tensor(sel_new, dtype=torch.long, device=self.device)
                mg_sub.append(
                    MechGroupRuntime(
                        idx=new_t,
                        ar=torch.arange(len(sel_local), dtype=torch.long, device=self.device),
                        m=g.m.sub(loc_t),
                        din=g.din[loc_t].clone(),
                        chan=g.chan[loc_t].clone(),
                        wbase=g.wbase[loc_t].clone(),
                        wscale=g.wscale[loc_t].clone(),
                        rlo=g.rlo[loc_t].clone(),
                        rspan=g.rspan[loc_t].clone(),
                        orow=g.orow[loc_t].clone(),
                        P=g.P[loc_t].clone(),
                        x0=g.x0[loc_t].clone(),
                    )
                )

        meta_sub = dict(self.meta)
        # Preserve source parent size for provenance while invalidating stale cached parent summaries (#530).
        meta_sub.setdefault("source_generated_units", int(self.n))
        meta_sub.pop("mechanism_summary", None)
        was_continuable = self.continuable
        prev_root = meta_sub.get("_continuation_root")
        prev_idx = meta_sub.get("_continuation_idx")
        # Never expose unsliced parent generator tails/sub_tails/mech_tail on a permuted or sliced view (#523).
        for k_drop in (
            "tail",
            "sub_tails",
            "sub_counts",
            "order",
            "mech_tail",
            "_continuation_root",
            "_continuation_idx",
            "_concat_sources",
            "_concat_order",
        ):
            meta_sub.pop(k_drop, None)
        if was_continuable:
            idx_cpu = torch.tensor(idx_list, dtype=torch.long)
            root_b = prev_root if isinstance(prev_root, ProcessBatch) else self
            comp_idx = idx_cpu if prev_idx is None else prev_idx[idx_cpu]
            meta_sub["_continuation_root"] = root_b
            meta_sub["_continuation_idx"] = comp_idx
            meta_sub["continuable"] = True
        else:
            meta_sub["continuable"] = False
        pnames = meta_sub.get("plant_names")
        if isinstance(pnames, (list, tuple)) and len(pnames) == self.n:
            meta_sub["plant_names"] = [pnames[i] for i in idx_list]
        upnames = meta_sub.get("unit_plant_names")
        if isinstance(upnames, (list, tuple)) and len(upnames) == self.n:
            meta_sub["unit_plant_names"] = tuple(str(upnames[i]) for i in idx_list)
        for ukey in ("unit_row_names", "unit_mv_names", "unit_row_units", "unit_mv_units"):
            uvals = meta_sub.get(ukey)
            if isinstance(uvals, (list, tuple)) and len(uvals) == self.n:
                meta_sub[ukey] = tuple(tuple(str(x) for x in uvals[i]) for i in idx_list)
        for dk in ("declared_cv_lo", "declared_cv_hi"):
            dv = meta_sub.get(dk)
            if isinstance(dv, torch.Tensor) and dv.ndim > 0 and dv.shape[0] == self.n:
                meta_sub[dk] = dv[idx.to(dv.device)].clone()
            elif isinstance(dv, (list, tuple)) and len(dv) == self.n:
                meta_sub[dk] = [dv[i] for i in idx_list]
        for wkey in (
            "unit_ids",
            "unit_mother_families",
            "unit_topologies",
            "unit_wiring_ids",
            "unit_wiring_roles",
            "unit_execution_endpoints",
            "unit_device_capabilities",
            "unit_upper_write_points",
            "unit_inner_loop_impls",
            "unit_inner_pi_mistuned",
            "unit_task_weights",
            "unit_action_seeds",
            "unit_noise_keys",
        ):
            wv = meta_sub.get(wkey)
            if isinstance(wv, torch.Tensor) and wv.ndim > 0 and wv.shape[0] == self.n:
                meta_sub[wkey] = wv[idx.to(wv.device)].clone()
            elif isinstance(wv, tuple) and len(wv) == self.n:
                meta_sub[wkey] = tuple(wv[i] for i in idx_list)
            elif isinstance(wv, list) and len(wv) == self.n:
                meta_sub[wkey] = [wv[i] for i in idx_list]
        pm = meta_sub.get("phys_map")
        if isinstance(pm, dict):
            meta_sub["phys_map"] = {
                k: (v[idx.to(v.device)].clone() if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == self.n else v)
                for k, v in pm.items()
            }

        row_names_sub = self.row_names
        mv_names_sub = self.mv_names
        sub_urn = meta_sub.get("unit_row_names")
        sub_umn = meta_sub.get("unit_mv_names")
        sub_pnames = meta_sub.get("unit_plant_names") or meta_sub.get("plant_names")
        same_plant_sub = (
            m == 1
            or (isinstance(sub_pnames, (list, tuple)) and len(sub_pnames) == m and len(set(sub_pnames)) == 1)
        )
        if same_plant_sub:
            if isinstance(sub_urn, (list, tuple)) and len(sub_urn) == m and len(sub_urn[0]) == self.ncv:
                row_names_sub = tuple(sub_urn[0])
            if isinstance(sub_umn, (list, tuple)) and len(sub_umn) == m and len(sub_umn[0]) == self.nmv:
                mv_names_sub = tuple(sub_umn[0])

        rp_sub = (
            self.row_perm.clone()
            if (self.row_perm is not None and self.row_perm.ndim == 1)
            else (self.row_perm[idx].clone() if self.row_perm is not None else None)
        )
        mp_sub = (
            self.mv_perm.clone()
            if (self.mv_perm is not None and self.mv_perm.ndim == 1)
            else (self.mv_perm[idx].clone() if self.mv_perm is not None else None)
        )

        out = ProcessBatch(
            n=m,
            dims=(self.ncv, self.nmv, self.nd, self.nq),
            P=self.P[idx].clone(),
            lay=self.lay,
            T=self.T[idx].clone(),
            tlay=self.tlay,
            c=_slice_dict(self.c),
            start=_slice_dict(self.start),
            seg_k=self.seg_k[idx].clone(),
            kinds=self.kinds[idx].clone(),
            ramp=self.ramp[idx].clone(),
            hold_k=self.hold_k[idx].clone(),
            k_first=self.k_first[idx].clone(),
            settled_k=self.settled_k[idx].clone(),
            tgt_ramp=self.tgt_ramp[idx].clone() if self.tgt_ramp is not None else None,
            s0=self.s0,
            dmax=self.dmax,
            seed=sub_seed,
            mech_groups=mg_sub,
            faults=self.faults.select_units(idx) if self.faults is not None else None,
            cap=self.cap.select_units(idx) if self.cap is not None else None,
            row_perm=rp_sub,
            mv_perm=mp_sub,
            blind=self.blind,
            row_names=row_names_sub,
            mv_names=mv_names_sub,
            family_id=self.family_id[idx].clone() if self.family_id is not None else None,
            meta=meta_sub,
            wiring_spec=self.wiring_spec.select_units(idx) if self.wiring_spec is not None else None,
        )
        out._has_non_monotone = self._has_non_monotone
        out._has_all_mech = self._has_all_mech if len(mg_sub) > 0 else False
        return out

    def freeze_at(self, k: int) -> "ProcessBatch":
        """Return a new ProcessBatch frozen at decision `k` (all future events removed, current ramps locked).

        Useful for counterfactual lookahead, model-predictive rollouts, or snapshot persistence.
        """
        seg = self.seg_at(k)
        # Compute exact interpolated P and T at step k
        P_now = self._params_flat(seg, k)
        T_now = self._task_flat(seg, k)
        P_frozen = P_now[:, None, :].contiguous()
        T_frozen = T_now[:, None, :].contiguous()
        seg_k_f = torch.zeros(self.n, 1, dtype=torch.long, device=self.device)
        kinds_f = torch.full((self.n, 1), -1, dtype=torch.long, device=self.device)
        ramp_f = torch.zeros(self.n, 1, dtype=self.dtype, device=self.device)
        held = k < self.hold_k[self.ar, seg]
        hold_k_f = torch.where(held, torch.full((self.n,), BIG, dtype=torch.long, device=self.device), torch.zeros(self.n, dtype=torch.long, device=self.device))[:, None]

        mg_frozen: list[MechGroupRuntime] = []
        for g in self.mech_groups:
            sg = seg[g.idx]
            w = ((k + 1 - self.seg_k[g.idx, sg]).to(self.dtype) / self.ramp[g.idx, sg].clamp_min(1.0)).clamp(0.0, 1.0)[:, None]
            p0 = g.P[g.ar, (sg - 1).clamp_min(0)]
            p1 = g.P[g.ar, sg]
            pb = (p0 + w * (p1 - p0))[:, None, :].contiguous()
            mg_frozen.append(replace(g, P=pb))

        meta_f = dict(self.meta)
        for k_drop in (
            "tail",
            "sub_tails",
            "sub_counts",
            "order",
            "mech_tail",
            "_continuation_root",
            "_continuation_idx",
            "_concat_sources",
            "_concat_order",
        ):
            meta_f.pop(k_drop, None)
        meta_f["frozen_at"] = int(k)
        meta_f["frozen_replay_only"] = True
        meta_f["continuable"] = False

        out = ProcessBatch(
            n=self.n,
            dims=(self.ncv, self.nmv, self.nd, self.nq),
            P=P_frozen,
            lay=self.lay,
            T=T_frozen,
            tlay=self.tlay,
            c=dict(self.c),
            start=dict(self.start),
            seg_k=seg_k_f,
            kinds=kinds_f,
            ramp=ramp_f,
            hold_k=hold_k_f,
            k_first=torch.zeros(self.n, dtype=torch.long, device=self.device),
            settled_k=torch.zeros(self.n, 1, dtype=torch.long, device=self.device),
            tgt_ramp=None,
            s0=0,
            dmax=self.dmax,
            seed=self.seed,
            mech_groups=mg_frozen,
            faults=self.faults.freeze_at(k) if self.faults is not None else None,
            cap=self.cap.freeze_at(k) if self.cap is not None else None,
            row_perm=self.row_perm,
            mv_perm=self.mv_perm,
            blind=self.blind,
            row_names=self.row_names,
            mv_names=self.mv_names,
            family_id=self.family_id,
            meta=meta_f,
            wiring_spec=(
                self.wiring_spec.freeze_at(k)
                if (self.wiring_spec is not None and hasattr(self.wiring_spec, "freeze_at"))
                else (self.wiring_spec.clone() if self.wiring_spec is not None else None)
            ),
        )
        out._has_non_monotone = self._has_non_monotone
        out._has_all_mech = self._has_all_mech
        return out

    def public_spec(
        self,
        *,
        units: Literal["normalized", "physical"] = "normalized",
        unpaired: bool = False,
        episode: Optional[int] = 0,
        include_wiring_role: bool = False,
    ) -> PublicSpec:
        """Build a strongly-typed `PublicSpec` for episode `episode` (defaults to unit 0).

        Args:
            units: Coordinate system (`"normalized"` or `"physical"`).
            unpaired: Whether CV-MV pairing prior is withheld (`paired=not unpaired`).
            episode: Episode index for scalar/tuple metadata (`row_names`, `mv_names`, perms).
            include_wiring_role: Explicit opt-in (#735). When `False` (default, 100% backward
                compatible), `PublicSpec.mv_wiring_role_id` remains `None`. When `True`,
                attaches the `(B, nmv)` `int64` tensor of policy-visible wiring role IDs in
                per-unit public MV slot order, masked via `wiring_spec.policy_visible_role_id()`
                (returning `ROLE_UNKNOWN` wherever `expose_role_to_policy` is `False` or
                `wiring_spec is None`). Never leaks raw `wiring_spec`, unmasked roles, or PID params.
        """
        ep = 0 if episode is None else int(episode)
        if ep < 0:
            ep += self.n
        if ep < 0 or ep >= self.n:
            raise IndexError(f"episode={episode} out of range for batch.n={self.n}")
        dt_val = float(self.c["dt"][ep].item()) if "dt" in self.c else 1.0
        if self.row_perm is None:
            rperm = None
        elif self.row_perm.ndim == 1:
            rperm = tuple(int(x) for x in self.row_perm.tolist())
        else:
            rperm = tuple(int(x) for x in self.row_perm[ep].tolist())
        if self.mv_perm is None:
            mperm = None
        elif self.mv_perm.ndim == 1:
            mperm = tuple(int(x) for x in self.mv_perm.tolist())
        else:
            mperm = tuple(int(x) for x in self.mv_perm[ep].tolist())

        u_rnames = self.meta.get("unit_row_names")
        if isinstance(u_rnames, (list, tuple)) and len(u_rnames) == self.n and len(u_rnames[ep]) == self.ncv:
            row_names_ep = tuple(str(x) for x in u_rnames[ep])
        else:
            row_names_ep = self.row_names

        u_mnames = self.meta.get("unit_mv_names")
        if isinstance(u_mnames, (list, tuple)) and len(u_mnames) == self.n and len(u_mnames[ep]) == self.nmv:
            mv_names_ep = tuple(str(x) for x in u_mnames[ep])
        else:
            mv_names_ep = self.mv_names

        u_runits = self.meta.get("unit_row_units")
        if isinstance(u_runits, (list, tuple)) and len(u_runits) == self.n and len(u_runits[ep]) == self.ncv:
            cv_units_ep: Optional[tuple[str, ...]] = tuple(str(x) for x in u_runits[ep])
        else:
            shared_ru = self.meta.get("row_units") or self.meta.get("cv_units")
            cv_units_ep = (
                tuple(str(x) for x in shared_ru)
                if isinstance(shared_ru, (list, tuple)) and len(shared_ru) == self.ncv
                else None
            )

        u_munits = self.meta.get("unit_mv_units")
        if isinstance(u_munits, (list, tuple)) and len(u_munits) == self.n and len(u_munits[ep]) == self.nmv:
            mv_units_ep: Optional[tuple[str, ...]] = tuple(str(x) for x in u_munits[ep])
        else:
            shared_mu = self.meta.get("mv_units")
            mv_units_ep = (
                tuple(str(x) for x in shared_mu)
                if isinstance(shared_mu, (list, tuple)) and len(shared_mu) == self.nmv
                else None
            )

        if cv_units_ep is not None and rperm is not None:
            cv_units_ep = tuple(cv_units_ep[i] for i in rperm)
        if mv_units_ep is not None and mperm is not None:
            mv_units_ep = tuple(mv_units_ep[j] for j in mperm)

        mv_wiring_role_id: Optional[torch.Tensor] = None
        if include_wiring_role:
            from hflash.wiring import policy_visible_wiring_role_id

            mv_wiring_role_id = policy_visible_wiring_role_id(self)

        return make_spec(
            self.ncv,
            self.nmv,
            dt=dt_val,
            row_names=row_names_ep,
            mv_names=mv_names_ep,
            units=units,
            paired=not unpaired,
            row_perm=rperm,
            mv_perm=mperm,
            cv_units=cv_units_ep,
            mv_units=mv_units_ep,
            mv_wiring_role_id=mv_wiring_role_id,
        )

    def public_write_point_descriptors(
        self,
        *,
        episode: int = 0,
        units: Literal["normalized", "physical"] = "physical",
        k: int = 0,
        active_only: bool = True,
    ) -> tuple[Any, ...]:
        """Return read-only public write-point descriptors from compiled `wiring_spec` for `episode`."""
        if self.wiring_spec is None:
            raise ValueError("public_write_point_descriptors requires batch.wiring_spec to be compiled")
        return self.wiring_spec.public_write_point_descriptors(
            self,
            episode=episode,
            units=units,
            k=k,
            active_only=active_only,
        )

    # ---- segment schedule queries
    def seg_at(self, k: int) -> torch.Tensor:
        if self.nseg <= 1:
            return self._zero_seg
        return ((self.seg_k <= k).sum(1) - 1).clamp_min(0)

    def _params_flat(self, seg: torch.Tensor, k: Optional[int] = None) -> torch.Tensor:
        if self.nseg <= 1:
            return self.P[:, 0]
        P1 = self.P[self.ar, seg]
        if k is not None:
            w = ((k + 1 - self.seg_k[self.ar, seg]).to(self.dtype) / self.ramp[self.ar, seg].clamp_min(1.0)).clamp(0.0, 1.0)[:, None]
            P0 = self.P[self.ar, (seg - 1).clamp_min(0)]
            P1 = P0 + w * (P1 - P0)
        return P1

    def params(
        self,
        seg: torch.Tensor,
        k: Optional[int] = None,
        *,
        subset: Optional[Sequence[str]] = None,
    ) -> dict[str, torch.Tensor]:
        return view_fields(self._params_flat(seg, k), self.lay, subset=subset)

    def _task_flat(self, seg: torch.Tensor, k: Optional[int] = None) -> torch.Tensor:
        if self.nseg <= 1:
            return self.T[:, 0]
        T1 = self.T[self.ar, seg]
        if k is None or self.tgt_ramp is None:
            return T1
        tr = self.tgt_ramp[self.ar, seg]
        w = ((k + 1 - self.seg_k[self.ar, seg]).to(self.dtype) / tr.clamp_min(1).to(self.dtype)).clamp(0.0, 1.0)
        w = torch.where(tr > 0, w, 1.0)[:, None]
        T0 = self.T[self.ar, (seg - 1).clamp_min(0)]
        # Linearly interpolate only target & reachable target along tgt_ramp
        out = T1.clone()
        for q in ("tgt", "rtgt"):
            if q in self.tlay:
                a, b, _ = self.tlay[q]
                out[:, a:b] = T0[:, a:b] + w * (T1[:, a:b] - T0[:, a:b])
        return out

    def task(
        self,
        seg: torch.Tensor,
        k: Optional[int] = None,
        *,
        subset: Optional[Sequence[str]] = None,
    ) -> dict[str, torch.Tensor]:
        T1 = self.T[:, 0] if self.nseg <= 1 else self.T[self.ar, seg]
        out = view_fields(T1, self.tlay, subset=subset)
        if k is None or self.tgt_ramp is None or self.nseg <= 1:
            return out
        need_tgt = "tgt" in out
        need_rtgt = "rtgt" in out
        if not (need_tgt or need_rtgt):
            return out
        tr = self.tgt_ramp[self.ar, seg]
        w = ((k + 1 - self.seg_k[self.ar, seg]).to(self.dtype) / tr.clamp_min(1).to(self.dtype)).clamp(0.0, 1.0)
        w = torch.where(tr > 0, w, 1.0)[:, None]
        T0 = self.T[self.ar, (seg - 1).clamp_min(0)]
        b_sz = T0.shape[0]
        if need_tgt:
            a, b, s = self.tlay["tgt"]
            t0_v = T0[:, a:b] if len(s) == 1 else T0[:, a:b].reshape(b_sz, *s)
            out["tgt"] = t0_v + w * (out["tgt"] - t0_v)
        if need_rtgt:
            a, b, s = self.tlay["rtgt"]
            r0_v = T0[:, a:b] if len(s) == 1 else T0[:, a:b].reshape(b_sz, *s)
            out["rtgt"] = r0_v + w * (out["rtgt"] - r0_v)
        return out

    def allowance_from_task(self, seg: torch.Tensor, t: dict[str, torch.Tensor], k: int) -> tuple[torch.Tensor, torch.Tensor]:
        hk = self.hold_k[:, 0] if self.nseg <= 1 else self.hold_k[self.ar, seg]
        held = (k < hk)[:, None]
        return torch.where(held, t["blo"], t["alo"]), torch.where(held, t["bhi"], t["ahi"])

    def allowance(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        seg = self.seg_at(k)
        return self.allowance_from_task(seg, self.task(seg), k)


@dataclass
class StepOut:
    """Outputs of a single environment decision step."""

    loss: torch.Tensor       # (B,) Huber training loss (capped at L_FAIL on fail)
    outside: torch.Tensor    # (B, ncv) bool — outside tracking band or zone limit
    cost: torch.Tensor       # (B,) true quadratic evaluation cost (L_FAIL on fail)
    ref: torch.Tensor        # (B, ncv) active reachable reference target
    alo: torch.Tensor        # (B, ncv) lower scoring allowance (bands)
    ahi: torch.Tensor        # (B, ncv) upper scoring allowance (bands)
    fail: torch.Tensor       # (B,) bool — numerical blowup or NaN/Inf action latch
    trip: torch.Tensor       # (B,) bool — safety interlock tripped on this step
    track: torch.Tensor      # (B,) tracking cost component
    zone: torch.Tensor       # (B,) zone violation cost component
    move: torch.Tensor       # (B,) MV move cost component
    err: torch.Tensor        # (B, ncv) tracking error in bands
    erc: torch.Tensor        # (B, ncv) costed error in bands (resting rows vs rref)
    viol: torch.Tensor       # (B, ncv) zone violation in bands
    zlo: torch.Tensor        # (B, ncv) active delayed lower zone limit
    zhi: torch.Tensor        # (B, ncv) active delayed upper zone limit
    trip_unresolved: Optional[torch.Tensor] = None  # (B,) bool when trip_check='intra_step' had uncertified units
    trip_lo_hit: Optional[torch.Tensor] = None      # (B, ncv) bool — synthetic lower interlock hit (yt < trip_lo)
    trip_hi_hit: Optional[torch.Tensor] = None      # (B, ncv) bool — synthetic upper interlock hit (yt > trip_hi)
    trip_margin_lo: Optional[torch.Tensor] = None   # (B, ncv) float — yt - trip_lo (+inf if no lower interlock; <0 on trip)
    trip_margin_hi: Optional[torch.Tensor] = None   # (B, ncv) float — trip_hi - yt (+inf if no upper interlock; <0 on trip)
