"""Typed public observation protocol for hflash (zero hard torch dependency).

Replaces legacy fixed-width flat packets with a semantic dictionary `Obs` and a
strongly-typed `PublicSpec`. Works transparently with both NumPy arrays and
PyTorch tensors (without importing PyTorch unless a tensor is passed).

Coordinate conventions:
  units="normalized" (default, dimensionless, unit- and offset-invariant):
    - CV quantities are centered at `target` and scaled by `scale` (`band` for
      tracked CVs, half-range `(hi - lo) / 2` for zone/DV CVs):
        cv_value       = (y - target) / scale          (0 when cv_known == 0)
        cv_prev        = (prev_y - target) / scale     (0 when cv_known == 0)
        cv_target      = 0
        cv_prev_target = (prev_target - target) / scale
        cv_lo          = (lo - target) / scale
        cv_hi          = (hi - target) / scale
        cv_band        = 1 * cv_mask
        cv_tol         = (tol / scale) * cv_mask       (1 for tracked CVs; bandf/scale for zone CVs)
        cv_age         = age (decision steps)
    - MV quantities separate geometric width from numerical scale (#325):
        width          = max(0, u_hi - u_lo)
        span           = max(width, max(slew / 64, 1e-9))
        radius         = width / span                  (1 for normal intervals, 0 when pinned)
        mv_pos         = 2 * (u - u_lo) / span - radius
        mv_prev_pos    = 2 * (prev_u - u_lo) / span - radius
        mv_lo          = -radius * mv_mask
        mv_hi          = +radius * mv_mask
        mv_slew        = 2 * min(slew, width) / span   (max reachable single-step travel)
        mv_slew_nom    = 2 * slew / span               (nominal action 1.0 increment)
      Optional `mv_achieved` / `mv_prev_achieved` use the same `2*(x-u_lo)/span - radius` map.
      A pinned MV (`u_lo == u_hi`, `radius == 0`) retains `mv_mask == 1`. Pass explicit `units`
      on both producer and controller (`PublicSpec.units`) for unambiguous round-tripping.
  units="physical" (true engineering / shell units):
    - CV and MV quantities retain their physical/engineering scales; unknown
      measurements (`cv_known == 0`) still mask `cv_value` and `cv_prev` to 0
      so unmeasured evidence never leaks. `cv_age` is reported in seconds
      (`age * dt`).

Slot permutation & unpaired masking:
  - `apply_permutation(obs, row_perm, mv_perm)` reorders CV and MV axes and
    jointly permutes `pairing` (and optional `pair_sign`) along `(-2, -1)` and
    `gain_sign` along `-1`.
  - `unpermute_action(action, mv_perm)` maps a policy's action from the
    permuted public MV order back to the plant's canonical MV order.
  - `apply_unpaired(obs)` zeroes `pairing`, `gain_sign`, and optional
    `pair_sign` for blind-pairing evaluation and training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Sequence, TypedDict, Union

import numpy as np

ArrayLike = Any

SCHEDULE_MAX_EVENTS: int = 2
VALID_SCHEDULE_STATUSES: tuple[str, ...] = ("confirmed", "forecast", "revoked", "unknown")


@dataclass(frozen=True)
class ScheduleEvent:
    """Causal, versioned public schedule announcement for one CV (#342).

    `available_time_s` is the earliest physical time this revision is publicly known
    (late arrivals never backfill earlier history). `effective_time_s` is when the
    target change takes effect. `status` explicitly separates `confirmed`, `forecast`,
    `revoked`, and `unknown` (`unknown` never implies 'confirmed unchanged').
    """

    cv_index: int
    event_key: str
    revision: int
    available_time_s: float
    effective_time_s: float
    target_value: float
    valid_until_s: Optional[float] = None
    lo: Optional[float] = None
    hi: Optional[float] = None
    status: Literal["confirmed", "forecast", "revoked", "unknown"] = "confirmed"

    def __post_init__(self) -> None:
        if self.status not in VALID_SCHEDULE_STATUSES:
            raise ValueError(f"Unsupported schedule status={self.status!r}; expected one of {VALID_SCHEDULE_STATUSES}")
        if self.cv_index < 0:
            raise ValueError(f"cv_index must be >= 0, got {self.cv_index}")


class ScheduleLedger:
    """Append-only causal ledger reconstructing publicly visible upcoming CV events at `now_s` (#342)."""

    def __init__(self, events: Sequence[ScheduleEvent] = ()) -> None:
        self._events: tuple[ScheduleEvent, ...] = tuple(events)

    @property
    def events(self) -> tuple[ScheduleEvent, ...]:
        return self._events

    def visible_events_at(
        self,
        now_s: float,
        *,
        include_forecast: bool = False,
    ) -> list[ScheduleEvent]:
        """Reconstruct strictly causal upcoming events visible at physical time `now_s`.

        - Ignores revisions with `available_time_s > now_s` (no future peek / no backfill).
        - Keeps only the highest `revision` per `(cv_index, event_key)` received by `now_s`.
        - Drops `revoked`, `unknown`, expired (`valid_until_s <= now_s`), and already-effective
          (`effective_time_s <= now_s`) events, plus `forecast` unless `include_forecast=True`.
        """
        now_f = float(now_s)
        latest: dict[tuple[int, str], ScheduleEvent] = {}
        for ev in self._events:
            if float(ev.available_time_s) > now_f:
                continue
            key = (int(ev.cv_index), str(ev.event_key))
            prev = latest.get(key)
            if prev is None or (int(ev.revision), float(ev.available_time_s)) > (
                int(prev.revision),
                float(prev.available_time_s),
            ):
                latest[key] = ev
        allowed = ("confirmed", "forecast") if include_forecast else ("confirmed",)
        out: list[ScheduleEvent] = []
        for ev in latest.values():
            if ev.status not in allowed:
                continue
            if float(ev.effective_time_s) <= now_f:
                continue
            if ev.valid_until_s is not None and now_f >= float(ev.valid_until_s):
                continue
            out.append(ev)
        out.sort(key=lambda e: (int(e.cv_index), float(e.effective_time_s), str(e.event_key)))
        return out


def encode_public_schedule(
    ledgers: Union[ScheduleLedger, Sequence[Optional[ScheduleLedger]], None],
    now_s: Union[float, ArrayLike],
    *,
    current_target: ArrayLike,
    scale: ArrayLike,
    cv_mask: ArrayLike,
    cv_is_tracked: ArrayLike,
    units: Literal["normalized", "physical"] = "normalized",
    max_events: int = SCHEDULE_MAX_EVENTS,
    include_forecast: bool = False,
) -> dict[str, ArrayLike]:
    """Encode earliest `max_events` upcoming confirmed tracked-CV target events into public arrays (#342).

    Returns `{'cv_sched_delta', 'cv_sched_tau_s', 'cv_sched_valid'}` with shape `(*lead, ncv, max_events)`
    matching `current_target`'s backend (NumPy or PyTorch) and dtype. Never alters current `cv_value`.
    """
    is_t = _is_torch(current_target)
    tgt_np = current_target.detach().cpu().numpy() if is_t else np.asarray(current_target, dtype=np.float64)
    scl_np = scale.detach().cpu().numpy() if _is_torch(scale) else np.asarray(scale, dtype=np.float64)
    cm_np = cv_mask.detach().cpu().numpy() if _is_torch(cv_mask) else np.asarray(cv_mask, dtype=np.float64)
    trk_np = cv_is_tracked.detach().cpu().numpy() if _is_torch(cv_is_tracked) else np.asarray(cv_is_tracked, dtype=np.float64)
    unbatched = tgt_np.ndim == 1
    if unbatched:
        tgt_b = tgt_np[None, :]
        scl_b = scl_np[None, :]
        cm_b = cm_np[None, :]
        trk_b = trk_np[None, :]
    else:
        tgt_b = tgt_np
        scl_b = scl_np
        cm_b = cm_np
        trk_b = trk_np
    B, ncv = tgt_b.shape
    K = int(max_events)
    delta_np = np.zeros((B, ncv, K), dtype=np.float64)
    tau_np = np.zeros((B, ncv, K), dtype=np.float64)
    valid_np = np.zeros((B, ncv, K), dtype=np.float64)

    if ledgers is not None:
        if isinstance(ledgers, ScheduleLedger):
            led_list: list[Optional[ScheduleLedger]] = [ledgers] * B
        else:
            led_list = list(ledgers)
            if len(led_list) != B:
                raise ValueError(f"Expected {B} schedule ledgers, got {len(led_list)}")
        if _is_torch(now_s):
            now_arr = now_s.detach().cpu().numpy().reshape(-1)
        elif isinstance(now_s, np.ndarray):
            now_arr = now_s.reshape(-1)
        else:
            now_arr = np.full((B,), float(now_s), dtype=np.float64)
        if now_arr.size == 1 and B > 1:
            now_arr = np.full((B,), float(now_arr.item()), dtype=np.float64)

        for bi in range(B):
            led = led_list[bi]
            if led is None:
                continue
            t_now = float(now_arr[bi])
            vis = led.visible_events_at(t_now, include_forecast=include_forecast)
            slot_cnt = [0] * ncv
            for ev in vis:
                ci = int(ev.cv_index)
                if ci < 0 or ci >= ncv:
                    continue
                if cm_b[bi, ci] <= 0.5 or trk_b[bi, ci] <= 0.5:
                    continue
                si = slot_cnt[ci]
                if si >= K:
                    continue
                raw_delta = float(ev.target_value) - float(tgt_b[bi, ci])
                if units == "normalized":
                    denom = max(float(scl_b[bi, ci]), 1e-12)
                    delta_np[bi, ci, si] = raw_delta / denom
                else:
                    delta_np[bi, ci, si] = raw_delta
                tau_np[bi, ci, si] = max(0.0, float(ev.effective_time_s) - t_now)
                valid_np[bi, ci, si] = 1.0
                slot_cnt[ci] = si + 1

    if unbatched:
        delta_np, tau_np, valid_np = delta_np[0], tau_np[0], valid_np[0]
    if is_t:
        t = _torch()
        dev = current_target.device
        dt_t = current_target.dtype
        return {
            "cv_sched_delta": t.as_tensor(delta_np, device=dev, dtype=dt_t),
            "cv_sched_tau_s": t.as_tensor(tau_np, device=dev, dtype=dt_t),
            "cv_sched_valid": t.as_tensor(valid_np, device=dev, dtype=dt_t),
        }
    dt_np = np.asarray(current_target).dtype
    return {
        "cv_sched_delta": delta_np.astype(dt_np, copy=False),
        "cv_sched_tau_s": tau_np.astype(dt_np, copy=False),
        "cv_sched_valid": valid_np.astype(dt_np, copy=False),
    }

OBS_KEYS: tuple[str, ...] = (
    "cv_value",
    "cv_prev",
    "cv_target",
    "cv_prev_target",
    "cv_lo",
    "cv_hi",
    "cv_band",
    "cv_tol",
    "cv_mask",
    "cv_is_tracked",
    "cv_is_zone",
    "cv_is_dv",
    "cv_known",
    "cv_age",
    "cv_priority",
    "cv_zone_weight",
    "mv_pos",
    "mv_prev_pos",
    "mv_lo",
    "mv_hi",
    "mv_slew",
    "mv_slew_nom",
    "mv_mask",
    "pairing",
    "gain_sign",
    "dt",
)

OBS_KEYS_V2: tuple[str, ...] = OBS_KEYS + (
    "cv_lo_active",
    "cv_hi_active",
)

OBS_KEYS_V3: tuple[str, ...] = OBS_KEYS_V2 + (
    "mv_achieved",
    "mv_prev_achieved",
    "mv_sat",
    "mv_ach_known",
    "mv_prev_ach_known",
    "mv_lim_conflict",
)

DEFAULT_OBS_VERSION: Literal["v1", "v2", "v3"] = "v3"


@dataclass(frozen=True)
class ObsProfile:
    """Locked, versioned public observation contract & capability declaration (#520)."""

    version: Literal["v1", "v2", "v3"]
    keys: tuple[str, ...]
    cv_1d_keys: tuple[str, ...]
    mv_1d_keys: tuple[str, ...]
    capabilities: Mapping[str, bool]

    def flat_dim(self, ncv: int, nmv: int) -> int:
        c = int(ncv)
        m = int(nmv)
        return len(self.cv_1d_keys) * c + len(self.mv_1d_keys) * m + c * m + 1

    def supports(self, capability: str) -> bool:
        return bool(self.capabilities.get(str(capability), False))


_CV_1D_KEYS: tuple[str, ...] = (
    "cv_value",
    "cv_prev",
    "cv_target",
    "cv_prev_target",
    "cv_lo",
    "cv_hi",
    "cv_band",
    "cv_tol",
    "cv_mask",
    "cv_is_tracked",
    "cv_is_zone",
    "cv_is_dv",
    "cv_known",
    "cv_age",
    "cv_priority",
    "cv_zone_weight",
)

_MV_1D_KEYS: tuple[str, ...] = (
    "mv_pos",
    "mv_prev_pos",
    "mv_lo",
    "mv_hi",
    "mv_slew",
    "mv_slew_nom",
    "mv_mask",
    "gain_sign",
)

OBS_PROFILES: dict[str, ObsProfile] = {
    "v1": ObsProfile(
        version="v1",
        keys=OBS_KEYS,
        cv_1d_keys=_CV_1D_KEYS,
        mv_1d_keys=_MV_1D_KEYS,
        capabilities={"bound_active": False, "mv_feedback": False, "mv_lim_conflict": False},
    ),
    "v2": ObsProfile(
        version="v2",
        keys=OBS_KEYS_V2,
        cv_1d_keys=_CV_1D_KEYS + ("cv_lo_active", "cv_hi_active"),
        mv_1d_keys=_MV_1D_KEYS,
        capabilities={"bound_active": True, "mv_feedback": False, "mv_lim_conflict": False},
    ),
    "v3": ObsProfile(
        version="v3",
        keys=OBS_KEYS_V3,
        cv_1d_keys=_CV_1D_KEYS + ("cv_lo_active", "cv_hi_active"),
        mv_1d_keys=_MV_1D_KEYS
        + (
            "mv_achieved",
            "mv_prev_achieved",
            "mv_sat",
            "mv_ach_known",
            "mv_prev_ach_known",
            "mv_lim_conflict",
        ),
        capabilities={"bound_active": True, "mv_feedback": True, "mv_lim_conflict": True},
    ),
}


def get_obs_profile(obs_version: str = DEFAULT_OBS_VERSION) -> ObsProfile:
    """Resolve a locked observation contract profile (`'v1'`, `'v2'`, or `'v3'`)."""
    v = str(obs_version)
    if v not in OBS_PROFILES:
        raise ValueError(f"Unsupported obs_version={obs_version!r}; expected one of {tuple(OBS_PROFILES)}")
    return OBS_PROFILES[v]


def require_obs_capabilities(profile: ObsProfile, required: Sequence[str]) -> None:
    """Fail loud if `profile` lacks any capability required by an evaluator (zero silent downgrade; #520)."""
    missing = [str(cap) for cap in required if not profile.supports(str(cap))]
    if missing:
        raise ValueError(
            f"Observation profile obs_version={profile.version!r} lacks required capabilities {missing} "
            f"(available: {dict(profile.capabilities)}); select a compatible obs_version such as 'v3' (#520)"
        )


class Obs(TypedDict):
    """Semantic public observation dictionary (numpy arrays or torch tensors)."""

    cv_value: ArrayLike
    cv_prev: ArrayLike
    cv_target: ArrayLike
    cv_prev_target: ArrayLike
    cv_lo: ArrayLike
    cv_hi: ArrayLike
    cv_band: ArrayLike
    cv_tol: ArrayLike
    cv_mask: ArrayLike
    cv_is_tracked: ArrayLike
    cv_is_zone: ArrayLike
    cv_is_dv: ArrayLike
    cv_known: ArrayLike
    cv_age: ArrayLike
    cv_priority: ArrayLike
    cv_zone_weight: ArrayLike
    mv_pos: ArrayLike
    mv_prev_pos: ArrayLike
    mv_lo: ArrayLike
    mv_hi: ArrayLike
    mv_slew: ArrayLike
    mv_slew_nom: ArrayLike
    mv_mask: ArrayLike
    pairing: ArrayLike
    gain_sign: ArrayLike
    dt: ArrayLike


@dataclass(frozen=True)
class PublicSpec:
    """Strongly-typed metadata describing the public interface of an episode or batch.

    Optional `mv_wiring_role_id` (`None` by default) carries policy-visible wiring role IDs
    (`int64` tensor/array of shape `(B, nmv)` or `(nmv,)` in public MV slot order, masked by
    `policy_visible_role_id()` so unexposed channels report `ROLE_UNKNOWN`) only when explicitly
    requested via `include_wiring_role=True`.
    """

    ncv: int
    nmv: int
    dt: float = 1.0
    row_names: tuple[str, ...] = ()
    mv_names: tuple[str, ...] = ()
    units: Literal["normalized", "physical"] = "normalized"
    paired: bool = True
    permuted: bool = False
    row_perm: Optional[tuple[int, ...]] = None
    mv_perm: Optional[tuple[int, ...]] = None
    cv_units: tuple[str, ...] = ()
    mv_units: tuple[str, ...] = ()
    mv_wiring_role_id: Optional[ArrayLike] = None

    def __post_init__(self) -> None:
        if self.ncv < 1 or self.nmv < 1:
            raise ValueError(f"ncv and nmv must be >= 1, got ({self.ncv}, {self.nmv})")
        if self.units not in ("normalized", "physical"):
            raise ValueError(f"units must be 'normalized' or 'physical', got {self.units!r}")
        if not self.row_names:
            object.__setattr__(self, "row_names", tuple(f"cv_{i}" for i in range(self.ncv)))
        elif len(self.row_names) != self.ncv:
            raise ValueError(f"len(row_names)={len(self.row_names)} != ncv={self.ncv}")
        if not self.mv_names:
            object.__setattr__(self, "mv_names", tuple(f"mv_{j}" for j in range(self.nmv)))
        elif len(self.mv_names) != self.nmv:
            raise ValueError(f"len(mv_names)={len(self.mv_names)} != nmv={self.nmv}")
        if self.row_perm is not None:
            if len(self.row_perm) != self.ncv or sorted(self.row_perm) != list(range(self.ncv)):
                raise ValueError(f"row_perm must be a permutation of 0..{self.ncv - 1}")
        if self.mv_perm is not None:
            if len(self.mv_perm) != self.nmv or sorted(self.mv_perm) != list(range(self.nmv)):
                raise ValueError(f"mv_perm must be a permutation of 0..{self.nmv - 1}")
        if self.mv_wiring_role_id is not None:
            shape = getattr(self.mv_wiring_role_id, "shape", None)
            if shape is None:
                arr = np.asarray(self.mv_wiring_role_id, dtype=np.int64)
                shape = arr.shape
            if len(shape) not in (1, 2) or int(shape[-1]) != self.nmv:
                raise ValueError(
                    f"mv_wiring_role_id must have shape (nmv,) or (B, nmv) with nmv={self.nmv}, got {tuple(shape)}"
                )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PublicSpec):
            return NotImplemented
        base_eq = (
            self.ncv == other.ncv
            and self.nmv == other.nmv
            and self.dt == other.dt
            and self.row_names == other.row_names
            and self.mv_names == other.mv_names
            and self.units == other.units
            and self.paired == other.paired
            and self.permuted == other.permuted
            and self.row_perm == other.row_perm
            and self.mv_perm == other.mv_perm
            and self.cv_units == other.cv_units
            and self.mv_units == other.mv_units
        )
        if not base_eq:
            return False
        a, b = self.mv_wiring_role_id, other.mv_wiring_role_id
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        if _is_torch(a) and _is_torch(b):
            return a.device == b.device and a.dtype == b.dtype and a.shape == b.shape and bool(_torch().equal(a, b))
        a_np = a.detach().cpu().numpy() if _is_torch(a) else np.asarray(a)
        b_np = b.detach().cpu().numpy() if _is_torch(b) else np.asarray(b)
        return a_np.shape == b_np.shape and bool(np.array_equal(a_np, b_np))

    def __hash__(self) -> int:
        if self.mv_wiring_role_id is not None:
            raise TypeError("unhashable type: 'PublicSpec' with mv_wiring_role_id tensor/array")
        return hash(
            (
                self.ncv,
                self.nmv,
                self.dt,
                self.row_names,
                self.mv_names,
                self.units,
                self.paired,
                self.permuted,
                self.row_perm,
                self.mv_perm,
                self.cv_units,
                self.mv_units,
            )
        )

    def unpermute_action(self, action: ArrayLike) -> ArrayLike:
        """Map an action from this spec's public MV order back to canonical MV order."""
        if self.mv_perm is None:
            return action
        return unpermute_action(action, self.mv_perm)


def make_spec(
    ncv: int,
    nmv: int,
    dt: float = 1.0,
    *,
    row_names: Optional[Sequence[str]] = None,
    mv_names: Optional[Sequence[str]] = None,
    units: Literal["normalized", "physical"] = "normalized",
    paired: bool = True,
    row_perm: Optional[Sequence[int]] = None,
    mv_perm: Optional[Sequence[int]] = None,
    cv_units: Optional[Sequence[str]] = None,
    mv_units: Optional[Sequence[str]] = None,
    mv_wiring_role_id: Optional[ArrayLike] = None,
) -> PublicSpec:
    """Construct a validated PublicSpec, applying optional permutations to channel names."""
    rnames = tuple(row_names) if row_names is not None else tuple(f"cv_{i}" for i in range(ncv))
    mnames = tuple(mv_names) if mv_names is not None else tuple(f"mv_{j}" for j in range(nmv))
    rperm = tuple(int(i) for i in row_perm) if row_perm is not None else None
    mperm = tuple(int(j) for j in mv_perm) if mv_perm is not None else None
    if rperm is not None:
        rnames = tuple(rnames[i] for i in rperm)
    if mperm is not None:
        mnames = tuple(mnames[j] for j in mperm)
    return PublicSpec(
        ncv=ncv,
        nmv=nmv,
        dt=float(dt),
        row_names=rnames,
        mv_names=mnames,
        units=units,
        paired=bool(paired),
        permuted=(rperm is not None or mperm is not None),
        row_perm=rperm,
        mv_perm=mperm,
        cv_units=tuple(cv_units) if cv_units is not None else (),
        mv_units=tuple(mv_units) if mv_units is not None else (),
        mv_wiring_role_id=mv_wiring_role_id,
    )


# ---------------------------------------------------------------- backend helpers (numpy / torch)
_TORCH_MOD: Any = None


def _torch() -> Any:
    global _TORCH_MOD
    if _TORCH_MOD is None:
        import torch

        _TORCH_MOD = torch
    return _TORCH_MOD


def _is_torch(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _zeros_like(x: ArrayLike) -> ArrayLike:
    if _is_torch(x):
        return x.new_zeros(x.shape)
    return np.zeros_like(x)


def _ones_like(x: ArrayLike) -> ArrayLike:
    if _is_torch(x):
        return x.new_ones(x.shape)
    return np.ones_like(x)


def _where(cond: ArrayLike, a: ArrayLike, b: ArrayLike) -> ArrayLike:
    if _is_torch(cond) or _is_torch(a) or _is_torch(b):
        return _torch().where(cond, a, b)
    return np.where(cond, a, b)


def _minimum(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    if _is_torch(a) or _is_torch(b):
        return _torch().minimum(a, b)
    return np.minimum(a, b)


def _clamp_min(a: ArrayLike, lo: float) -> ArrayLike:
    if _is_torch(a):
        return a.clamp_min(lo)
    return np.maximum(a, lo)


def _sign(a: ArrayLike) -> ArrayLike:
    if _is_torch(a):
        return a.sign()
    return np.sign(a)


def _as_index(perm: Any, ref: ArrayLike) -> ArrayLike:
    if _is_torch(ref):
        t = _torch()
        if isinstance(perm, t.Tensor) and perm.dtype == t.long and perm.device == ref.device:
            return perm
        return t.as_tensor(perm, dtype=t.long, device=ref.device)
    return np.asarray(perm, dtype=np.int64)


def _gather_last(x: ArrayLike, perm: ArrayLike) -> ArrayLike:
    """Gather along the last axis using a 1D (K,) or batched (..., K) permutation."""
    idx = _as_index(perm, x)
    if _is_torch(x):
        t = _torch()
        if idx.ndim == 1:
            return x.index_select(-1, idx)
        while idx.ndim < x.ndim:
            idx = idx.unsqueeze(0)
        idx = idx.expand(*x.shape[:-1], idx.shape[-1])
        return t.gather(x, -1, idx)
    if idx.ndim == 1:
        return np.take(x, idx, axis=-1)
    idx = np.broadcast_to(idx, (*x.shape[:-1], idx.shape[-1]))
    return np.take_along_axis(x, idx, axis=-1)


def _gather_2d(mat: ArrayLike, row_perm: Optional[ArrayLike], mv_perm: Optional[ArrayLike]) -> ArrayLike:
    """Permute the last two axes (..., ncv, nmv) of a pairing matrix."""
    out = mat
    if row_perm is not None:
        ridx = _as_index(row_perm, out)
        if _is_torch(out):
            t = _torch()
            if ridx.ndim == 1:
                out = out.index_select(-2, ridx)
            else:
                while ridx.ndim < out.ndim - 1:
                    ridx = ridx.unsqueeze(0)
                ridx = ridx.unsqueeze(-1).expand(*out.shape[:-2], ridx.shape[-1], out.shape[-1])
                out = t.gather(out, -2, ridx)
        else:
            if ridx.ndim == 1:
                out = np.take(out, ridx, axis=-2)
            else:
                ridx = np.broadcast_to(ridx[..., None], (*out.shape[:-2], ridx.shape[-1], out.shape[-1]))
                out = np.take_along_axis(out, ridx, axis=-2)
    if mv_perm is not None:
        midx = _as_index(mv_perm, out)
        if _is_torch(out):
            t = _torch()
            if midx.ndim == 1:
                out = out.index_select(-1, midx)
            else:
                while midx.ndim < out.ndim - 1:
                    midx = midx.unsqueeze(0)
                midx = midx.unsqueeze(-2).expand(*out.shape[:-1], midx.shape[-1])
                out = t.gather(out, -1, midx)
        else:
            if midx.ndim == 1:
                out = np.take(out, midx, axis=-1)
            else:
                midx = np.broadcast_to(midx[..., None, :], (*out.shape[:-1], midx.shape[-1]))
                out = np.take_along_axis(out, midx, axis=-1)
    return out


def permute_action(action: ArrayLike, mv_perm: Optional[ArrayLike]) -> ArrayLike:
    """Reorder a canonical plant-order action (..., nmv) into public permuted MV order."""
    if mv_perm is None:
        return action
    return _gather_last(action, mv_perm)


def unpermute_action(action: ArrayLike, mv_perm: Optional[ArrayLike]) -> ArrayLike:
    """Map an action (..., nmv) from public permuted MV order back to canonical plant MV order.

    Satisfies: unpermute_action(permute_action(a, p), p) == a.
    """
    if mv_perm is None:
        return action
    idx = _as_index(mv_perm, action)
    if _is_torch(action):
        t = _torch()
        if idx.ndim == 1:
            inv = t.empty_like(idx)
            inv[idx] = t.arange(idx.numel(), device=idx.device, dtype=idx.dtype)
            return action.index_select(-1, inv)
        while idx.ndim < action.ndim:
            idx = idx.unsqueeze(0)
        idx = idx.expand_as(action)
        out = t.zeros_like(action)
        return out.scatter(-1, idx, action)
    if idx.ndim == 1:
        inv = np.empty_like(idx)
        inv[idx] = np.arange(idx.size, dtype=idx.dtype)
        return np.take(action, inv, axis=-1)
    idx = np.broadcast_to(idx, action.shape)
    out = np.empty_like(action)
    np.put_along_axis(out, idx, action, axis=-1)
    return out


_OPT_CV_1D_KEYS: tuple[str, ...] = (
    "cv_meas",
    "cv_meas_band",
    "cv_frame_id",
    "cv_sample_id",
    "cv_prev_valid",
    "cv_last_valid_span",
    "cv_lo_active",
    "cv_hi_active",
    "cv_lo_is_process_limit",
    "cv_hi_is_process_limit",
)

_OPT_MV_1D_KEYS: tuple[str, ...] = (
    "mv_frame_id",
    "mv_prev_slew_nom",
    "mv_du_cmd",
    "mv_du_cmd_valid",
    "mv_du_real",
    "mv_du_real_valid",
    "mv_achieved",
    "mv_prev_achieved",
    "mv_sat",
    "mv_confirmed",
    "mv_ach_known",
    "mv_prev_ach_known",
    "mv_lim_conflict",
    "mv_write_auth",
    "mv_write_window_open",
    "mv_issue_eligible",
    "mv_pending_count",
    "mv_pending_timed_out",
    "mv_ach_same_dim",
    "mv_sp_readback",
    "mv_sp_readback_known",
    "mv_prev_sp_readback",
    "mv_prev_sp_readback_known",
    "mv_write_point_pos",
    "mv_write_point_prev_pos",
    "mv_write_point_lo",
    "mv_write_point_hi",
    "mv_write_point_slew",
    "mv_write_point_slew_nom",
    "mv_write_point_achieved",
    "mv_write_point_prev_achieved",
    "mv_write_point_sp_readback",
    "mv_write_point_prior_known",
    "mv_wp_dir_known",
    "mv_wp_dir_provenance",
    "wiring_role_id",
)


def apply_permutation(
    obs: Obs,
    row_perm: Optional[ArrayLike] = None,
    mv_perm: Optional[ArrayLike] = None,
) -> Obs:
    """Return a new Obs with CV and MV slots permuted by `row_perm` and `mv_perm`."""
    out: dict[str, Any] = dict(obs)
    if row_perm is not None:
        ref = out[_CV_1D_KEYS[0]]
        if _is_torch(ref):
            t = _torch()
            ridx = _as_index(row_perm, ref)
            ref_shape = ref.shape
            ref_dtype = ref.dtype
            batch_keys: list[str] = list(_CV_1D_KEYS)
            extra_keys: list[str] = []
            for opt_ck in _OPT_CV_1D_KEYS:
                val = out.get(opt_ck)
                if val is not None:
                    if isinstance(val, t.Tensor) and val.dtype == ref_dtype and val.shape == ref_shape:
                        batch_keys.append(opt_ck)
                    else:
                        extra_keys.append(opt_ck)
            stacked = t.stack([out[k] for k in batch_keys], dim=-2)
            if ridx.ndim == 1:
                gathered = stacked.index_select(-1, ridx)
            else:
                while ridx.ndim < ref.ndim:
                    ridx = ridx.unsqueeze(0)
                ridx_e = ridx.unsqueeze(-2).expand(*stacked.shape[:-1], ridx.shape[-1])
                gathered = t.gather(stacked, -1, ridx_e)
            for k, v in zip(batch_keys, gathered.unbind(dim=-2)):
                out[k] = v
            for opt_ck in extra_keys:
                out[opt_ck] = _gather_last(out[opt_ck], ridx)
        else:
            for k in _CV_1D_KEYS:
                out[k] = _gather_last(out[k], row_perm)
            for opt_ck in _OPT_CV_1D_KEYS:
                if opt_ck in out and out[opt_ck] is not None:
                    out[opt_ck] = _gather_last(out[opt_ck], row_perm)
        for opt_sk in ("cv_sched_delta", "cv_sched_tau_s", "cv_sched_valid"):
            if opt_sk in out and out[opt_sk] is not None:
                out[opt_sk] = _gather_2d(out[opt_sk], row_perm, None)
    if mv_perm is not None:
        ref = out[_MV_1D_KEYS[0]]
        if _is_torch(ref):
            t = _torch()
            midx = _as_index(mv_perm, ref)
            ref_shape = ref.shape
            ref_dtype = ref.dtype
            batch_keys_m: list[str] = list(_MV_1D_KEYS)
            extra_keys_m: list[str] = []
            for opt_k in _OPT_MV_1D_KEYS:
                val = out.get(opt_k)
                if val is not None:
                    if isinstance(val, t.Tensor) and val.dtype == ref_dtype and val.shape == ref_shape:
                        batch_keys_m.append(opt_k)
                    else:
                        extra_keys_m.append(opt_k)
            stacked = t.stack([out[k] for k in batch_keys_m], dim=-2)
            if midx.ndim == 1:
                gathered = stacked.index_select(-1, midx)
            else:
                while midx.ndim < ref.ndim:
                    midx = midx.unsqueeze(0)
                midx_e = midx.unsqueeze(-2).expand(*stacked.shape[:-1], midx.shape[-1])
                gathered = t.gather(stacked, -1, midx_e)
            for k, v in zip(batch_keys_m, gathered.unbind(dim=-2)):
                out[k] = v
            for opt_k in extra_keys_m:
                out[opt_k] = _gather_last(out[opt_k], midx)
        else:
            for k in _MV_1D_KEYS:
                out[k] = _gather_last(out[k], mv_perm)
            for opt_k in _OPT_MV_1D_KEYS:
                if opt_k in out and out[opt_k] is not None:
                    out[opt_k] = _gather_last(out[opt_k], mv_perm)
    if row_perm is not None or mv_perm is not None:
        out["pairing"] = _gather_2d(out["pairing"], row_perm, mv_perm)
        if "pair_sign" in out and out["pair_sign"] is not None:
            out["pair_sign"] = _gather_2d(out["pair_sign"], row_perm, mv_perm)
    return out  # type: ignore[return-value]


_PRIOR_PROV_UNKNOWN_ID: int = 4


def apply_unpaired(obs: Obs) -> Obs:
    """Return a new Obs with `pairing`, `gain_sign`, and optional `pair_sign` / direction disclosure masked."""
    out: dict[str, Any] = dict(obs)
    out["pairing"] = _zeros_like(out["pairing"])
    out["gain_sign"] = _zeros_like(out["gain_sign"])
    if "pair_sign" in out and out["pair_sign"] is not None:
        out["pair_sign"] = _zeros_like(out["pair_sign"])
    if "mv_wp_dir_known" in out and out["mv_wp_dir_known"] is not None:
        out["mv_wp_dir_known"] = _zeros_like(out["mv_wp_dir_known"])
    if "mv_write_point_prior_known" in out and out["mv_write_point_prior_known"] is not None:
        out["mv_write_point_prior_known"] = _zeros_like(out["mv_write_point_prior_known"])
    if "mv_wp_dir_provenance" in out and out["mv_wp_dir_provenance"] is not None:
        prov = out["mv_wp_dir_provenance"]
        out["mv_wp_dir_provenance"] = (
            prov.new_full(prov.shape, _PRIOR_PROV_UNKNOWN_ID)
            if _is_torch(prov)
            else np.full_like(prov, _PRIOR_PROV_UNKNOWN_ID)
        )
    return out  # type: ignore[return-value]


def resolve_obs_wp_dir_known(obs: Mapping[str, Any]) -> ArrayLike:
    """Resolve canonical `(..., nmv)` float `mv_wp_dir_known` (`1.0` known verified direction, `0.0` unknown).

    Works transparently on both NumPy arrays and PyTorch tensors, and seamlessly unifies:
      - observations produced with `include_wp_dir_prior=True` (`obs["mv_wp_dir_known"]`),
      - wired legacy observations (`obs["mv_write_point_prior_known"]` intersected with non-zero `gain_sign`),
      - unwired observations (`(abs(obs["gain_sign"]) > 0.5) & (obs["mv_mask"] > 0.5)`).
    Always strictly consistent with `obs["gain_sign"]` and `obs["mv_mask"]` (0.0 whenever inactive,
    unpaired, gain-reversing, or uncertified).
    """
    mv_mask = obs["mv_mask"]
    gain_sign = obs["gain_sign"]
    is_t = _is_torch(gain_sign) or _is_torch(mv_mask)
    mvm_b = mv_mask > 0.5
    if "mv_wp_dir_known" in obs and obs["mv_wp_dir_known"] is not None:
        known_raw = obs["mv_wp_dir_known"] > 0.5
        known_b = known_raw & mvm_b
    else:
        gs_abs = gain_sign.abs() if is_t else np.abs(gain_sign)
        known_b = (gs_abs > 0.5) & mvm_b
        if "mv_write_point_prior_known" in obs and obs["mv_write_point_prior_known"] is not None:
            known_b = known_b & (obs["mv_write_point_prior_known"] > 0.5)
    if is_t:
        return known_b.to(dtype=gain_sign.dtype)
    return np.asarray(known_b, dtype=np.asarray(gain_sign).dtype)


_SM_M64: int = 1 << 64


def _sm_s64(v: int) -> int:
    v = int(v) % _SM_M64
    return v - _SM_M64 if v >= (1 << 63) else v


_SM_C1: int = _sm_s64(0x9E3779B97F4A7C15)
_SM_C2: int = _sm_s64(0xBF58476D1CE4E5B9)
_SM_C3: int = _sm_s64(0x94D049BB133111EB)
_SM_MASK63: int = (1 << 63) - 1


def stamp_coord_frame_ids(
    scale_or_span: ArrayLike,
    origin: Optional[ArrayLike] = None,
    *,
    unit_version: int = 0,
) -> ArrayLike:
    """Compute deterministic per-channel int64 coordinate frame IDs from pre-normalization span/origin/version (#352).

    Produces a stable, process-independent 63-bit non-negative int64 fingerprint per channel so downstream
    consumers can detect co-scaled normalized limit/slew changes even when normalized tensors stay identical.
    Works transparently with both NumPy arrays and PyTorch tensors (zero hard torch dependency, zero CUDA sync).
    """
    is_t = _is_torch(scale_or_span)
    if is_t:
        t = _torch()
        dev = scale_or_span.device
        s64 = scale_or_span.detach().to(dtype=t.float64)
        s_can = t.where(s64 == 0.0, 0.0, s64)
        s_can = t.where(t.isnan(s_can), float("nan"), s_can)
        s_bits = s_can.contiguous().view(t.int64)
        if origin is not None:
            o64 = (
                origin.detach().to(device=dev, dtype=t.float64)
                if _is_torch(origin)
                else t.as_tensor(origin, device=dev, dtype=t.float64)
            )
            o64 = o64.expand_as(s64)
            o_can = t.where(o64 == 0.0, 0.0, o64)
            o_can = t.where(t.isnan(o_can), float("nan"), o_can)
            o_bits = o_can.contiguous().view(t.int64)
            h = s_bits ^ (o_bits * _SM_C1 + _SM_C2)
        else:
            h = s_bits ^ _SM_C2
        uv_term = _sm_s64((int(unit_version) & 0xFFFFFFFFFFFFFFFF) * 0x94D049BB133111EB)
        h = h ^ uv_term
        h = (h ^ ((h >> 30) & ((1 << 34) - 1))) * _SM_C2
        h = (h ^ ((h >> 27) & ((1 << 37) - 1))) * _SM_C3
        h = h ^ ((h >> 31) & ((1 << 33) - 1))
        return h & _SM_MASK63

    s_np = np.asarray(scale_or_span, dtype=np.float64)
    # Canonicalize -0.0 -> +0.0 and NaNs to a single canonical bit pattern
    s_can = np.where(s_np == 0.0, 0.0, s_np)
    s_can = np.where(np.isnan(s_can), np.nan, s_can)
    s_bits = np.ascontiguousarray(s_can).view(np.uint64)

    if origin is not None:
        o_np = np.asarray(
            origin.detach().cpu().numpy() if _is_torch(origin) else origin,
            dtype=np.float64,
        )
        o_np = np.broadcast_to(o_np, s_np.shape)
        o_can = np.where(o_np == 0.0, 0.0, o_np)
        o_can = np.where(np.isnan(o_can), np.nan, o_can)
        o_bits = np.ascontiguousarray(o_can).view(np.uint64)
    else:
        o_bits = np.zeros_like(s_bits, dtype=np.uint64)

    # SplitMix64 mixing (pure uint64 arithmetic, deterministic across runs and platforms)
    uv = np.uint64(int(unit_version) & 0xFFFFFFFFFFFFFFFF)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)
    h = s_bits ^ (o_bits * c1 + c2) ^ (uv * c3)
    h = (h ^ (h >> np.uint64(30))) * c2
    h = (h ^ (h >> np.uint64(27))) * c3
    h = h ^ (h >> np.uint64(31))
    # Map to 63-bit non-negative int64 (matches docstring; full 64-bit IDs are compared losslessly downstream)
    return (h & np.uint64(0x7FFFFFFFFFFFFFFF)).astype(np.int64)


def build_obs(
    *,
    y: ArrayLike,
    prev_y: ArrayLike,
    target: ArrayLike,
    prev_target: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
    scale: ArrayLike,
    tol: Optional[ArrayLike] = None,
    cv_mask: ArrayLike,
    cv_is_tracked: ArrayLike,
    cv_is_zone: ArrayLike,
    cv_is_dv: ArrayLike,
    cv_known: ArrayLike,
    cv_age: ArrayLike,
    cv_priority: ArrayLike,
    cv_zone_weight: Optional[ArrayLike] = None,
    cv_lo_active: Optional[ArrayLike] = None,
    cv_hi_active: Optional[ArrayLike] = None,
    cv_lo_is_process_limit: Optional[ArrayLike] = None,
    cv_hi_is_process_limit: Optional[ArrayLike] = None,
    u: ArrayLike,
    prev_u: ArrayLike,
    u_lo: ArrayLike,
    u_hi: ArrayLike,
    slew: ArrayLike,
    mv_mask: ArrayLike,
    pairing: ArrayLike,
    gain_sign: ArrayLike,
    dt: ArrayLike,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    row_perm: Optional[ArrayLike] = None,
    mv_perm: Optional[ArrayLike] = None,
    mv_achieved: Optional[ArrayLike] = None,
    mv_prev_achieved: Optional[ArrayLike] = None,
    mv_sat: Optional[ArrayLike] = None,
    mv_confirmed: Optional[ArrayLike] = None,
    mv_ach_known: Optional[ArrayLike] = None,
    mv_prev_ach_known: Optional[ArrayLike] = None,
    mv_lim_conflict: Optional[ArrayLike] = None,
    mv_wp_dir_known: Optional[ArrayLike] = None,
    mv_wp_dir_provenance: Optional[ArrayLike] = None,
    cv_frame_id: Optional[ArrayLike] = None,
    mv_frame_id: Optional[ArrayLike] = None,
    stamp_frame_ids: bool = False,
    unit_version: int = 0,
) -> Obs:
    """Build a semantic `Obs` dict in either dimensionless ('normalized') or engineering ('physical') units.

    Works identically for unbatched (1D/2D) or batched (..., ncv)/(..., nmv) NumPy arrays and PyTorch tensors.
    """
    if units not in ("normalized", "physical"):
        raise ValueError(f"units must be 'normalized' or 'physical', got {units!r}")

    is_torch_y = _is_torch(y)
    if is_torch_y:
        t = _torch()
        _can_fast_torch = (
            isinstance(u, t.Tensor)
            and isinstance(dt, t.Tensor)
            and isinstance(prev_y, t.Tensor)
            and isinstance(target, t.Tensor)
            and isinstance(prev_target, t.Tensor)
            and isinstance(lo, t.Tensor)
            and isinstance(hi, t.Tensor)
            and isinstance(scale, t.Tensor)
            and isinstance(cv_mask, t.Tensor)
            and isinstance(cv_is_tracked, t.Tensor)
            and isinstance(cv_is_zone, t.Tensor)
            and isinstance(cv_is_dv, t.Tensor)
            and isinstance(cv_known, t.Tensor)
            and isinstance(cv_age, t.Tensor)
            and isinstance(cv_priority, t.Tensor)
            and isinstance(prev_u, t.Tensor)
            and isinstance(u_lo, t.Tensor)
            and isinstance(u_hi, t.Tensor)
            and isinstance(slew, t.Tensor)
            and isinstance(mv_mask, t.Tensor)
            and isinstance(pairing, t.Tensor)
            and isinstance(gain_sign, t.Tensor)
            and (tol is None or (isinstance(tol, t.Tensor) and tol.dtype == y.dtype and tol.shape == y.shape))
            and (cv_zone_weight is None or (isinstance(cv_zone_weight, t.Tensor) and cv_zone_weight.dtype == y.dtype and cv_zone_weight.shape == y.shape))
            and (mv_achieved is None or (isinstance(mv_achieved, t.Tensor) and mv_achieved.dtype == u.dtype and mv_achieved.shape == u.shape))
            and (mv_prev_achieved is None or (isinstance(mv_prev_achieved, t.Tensor) and mv_prev_achieved.dtype == u.dtype and mv_prev_achieved.shape == u.shape))
            and y.dtype == prev_y.dtype == target.dtype == prev_target.dtype == lo.dtype == hi.dtype == scale.dtype == cv_mask.dtype
            and y.shape == prev_y.shape == target.shape == prev_target.shape == lo.shape == hi.shape == scale.shape == cv_mask.shape
            and cv_is_tracked.dtype == cv_is_zone.dtype == cv_is_dv.dtype == cv_age.dtype == cv_priority.dtype == y.dtype
            and cv_is_tracked.shape == cv_is_zone.shape == cv_is_dv.shape == cv_age.shape == cv_priority.shape == y.shape
            and u.dtype == prev_u.dtype == u_lo.dtype == u_hi.dtype == slew.dtype == mv_mask.dtype
            and u.shape == prev_u.shape == u_lo.shape == u_hi.shape == slew.shape == mv_mask.shape
        )
    else:
        _can_fast_torch = False
    if _can_fast_torch:
        dt_y = y.dtype
        dt_u = u.dtype
        known_bool = cv_known > 0
        safe_scale = scale.clamp_min(1e-12)
        safe_tol = safe_scale if tol is None else tol.clamp_min(1e-12)
        width = (u_hi - u_lo).clamp_min(0.0)
        floor = (slew / 64.0).clamp_min(1e-9)
        span = t.where(width >= floor, width, floor)
        radius = width / span
        eff_slew = t.minimum(slew, width)

        if units == "normalized":
            cv5 = (t.stack((y, prev_y, prev_target, lo, hi), dim=0) - target) / safe_scale
            cv_value, cv_prev = (t.where(known_bool, cv5[:2], 0.0) * cv_mask).unbind(0)
            cv_prev_target, cv_lo, cv_hi = (cv5[2:] * cv_mask).unbind(0)
            cv_target = y.new_zeros(y.shape)
            cv_band = cv_mask if row_perm is not None else cv_mask.clone()
            cv_tol = (safe_tol / safe_scale) * cv_mask
            cv_is_tracked_m, cv_is_zone_m, cv_is_dv_m, age_out, cv_priority_m = (
                t.stack((cv_is_tracked, cv_is_zone, cv_is_dv, cv_age, cv_priority), dim=0) * cv_mask
            ).unbind(0)
            same_ach = (mv_achieved is u) and (mv_prev_achieved is prev_u)
            if mv_achieved is not None and mv_prev_achieved is not None and not same_ach:
                mv4 = (2.0 * (t.stack((u, prev_u, mv_achieved, mv_prev_achieved), dim=0) - u_lo) / span - radius) * mv_mask
                mv_pos, mv_prev_pos, mv_ach_out, mv_prev_ach_out = mv4.unbind(0)
            else:
                mv2 = (2.0 * (t.stack((u, prev_u), dim=0) - u_lo) / span - radius) * mv_mask
                mv_pos, mv_prev_pos = mv2.unbind(0)
                if mv_achieved is None:
                    mv_ach_out = None
                elif mv_achieved is u:
                    mv_ach_out = mv_pos
                else:
                    mv_ach_out = (2.0 * (mv_achieved - u_lo) / span - radius) * mv_mask
                if mv_prev_achieved is None:
                    mv_prev_ach_out = None
                elif mv_prev_achieved is prev_u:
                    mv_prev_ach_out = mv_prev_pos
                else:
                    mv_prev_ach_out = (2.0 * (mv_prev_achieved - u_lo) / span - radius) * mv_mask
            mv_hi = radius * mv_mask
            mv_lo = -mv_hi
            mv_slew, mv_slew_nom = ((2.0 * t.stack((eff_slew, slew), dim=0) / span) * mv_mask).unbind(0)
        else:
            cv_value, cv_prev = (t.where(known_bool, t.stack((y, prev_y), dim=0), 0.0) * cv_mask).unbind(0)
            dt_ndim = dt.ndim
            dt_b = dt.reshape(*dt.shape, *((1,) * (y.ndim - dt_ndim))) if (0 < dt_ndim < y.ndim) else dt
            cv_target, cv_prev_target, cv_lo, cv_hi, cv_band, cv_tol, cv_is_tracked_m, cv_is_zone_m, cv_is_dv_m, cv_priority_m = (
                t.stack((target, prev_target, lo, hi, scale, safe_tol, cv_is_tracked, cv_is_zone, cv_is_dv, cv_priority), dim=0) * cv_mask
            ).unbind(0)
            age_out = (cv_age * dt_b) * cv_mask
            mv_pos, mv_prev_pos, mv_lo, mv_hi, mv_slew, mv_slew_nom = (
                t.stack((u, prev_u, u_lo, u_hi, eff_slew, slew), dim=0) * mv_mask
            ).unbind(0)
            mv_ach_out = None if mv_achieved is None else (mv_pos if mv_achieved is u else (mv_achieved * mv_mask))
            mv_prev_ach_out = None if mv_prev_achieved is None else (mv_prev_pos if mv_prev_achieved is prev_u else (mv_prev_achieved * mv_mask))

        not_dv = (1.0 - cv_is_dv).clamp_min(0.0)
        raw_zone_w = cv_priority if cv_zone_weight is None else cv_zone_weight
        cv_zone_weight_out = raw_zone_w.clamp_min(0.0) * cv_is_zone * not_dv * cv_mask

        obs: Obs = {
            "cv_value": cv_value,
            "cv_prev": cv_prev,
            "cv_target": cv_target,
            "cv_prev_target": cv_prev_target,
            "cv_lo": cv_lo,
            "cv_hi": cv_hi,
            "cv_band": cv_band,
            "cv_tol": cv_tol,
            "cv_mask": cv_mask,
            "cv_is_tracked": cv_is_tracked_m,
            "cv_is_zone": cv_is_zone_m,
            "cv_is_dv": cv_is_dv_m,
            "cv_known": known_bool.to(dt_y) * cv_mask,
            "cv_age": age_out,
            "cv_priority": cv_priority_m,
            "cv_zone_weight": cv_zone_weight_out,
            "mv_pos": mv_pos,
            "mv_prev_pos": mv_prev_pos,
            "mv_lo": mv_lo,
            "mv_hi": mv_hi,
            "mv_slew": mv_slew,
            "mv_slew_nom": mv_slew_nom,
            "mv_mask": mv_mask,
            "pairing": pairing * cv_mask[..., :, None] * mv_mask[..., None, :],
            "gain_sign": gain_sign.sign() * mv_mask,
            "dt": dt.clone(),
        }
        if cv_lo_active is not None:
            obs["cv_lo_active"] = (cv_lo_active > 0.5).to(dt_y) * cv_mask
        if cv_hi_active is not None:
            obs["cv_hi_active"] = (cv_hi_active > 0.5).to(dt_y) * cv_mask
        if cv_lo_is_process_limit is not None:
            obs["cv_lo_is_process_limit"] = ((cv_lo_is_process_limit > 0.5) & (cv_mask > 0.5)).to(dt_y)
        if cv_hi_is_process_limit is not None:
            obs["cv_hi_is_process_limit"] = ((cv_hi_is_process_limit > 0.5) & (cv_mask > 0.5)).to(dt_y)
        if mv_ach_out is not None:
            obs["mv_achieved"] = mv_ach_out
        if mv_prev_ach_out is not None:
            obs["mv_prev_achieved"] = mv_prev_ach_out
        if mv_sat is not None:
            obs["mv_sat"] = mv_sat.sign() * mv_mask
        if mv_confirmed is not None:
            obs["mv_confirmed"] = (mv_confirmed > 0.5).to(dt_u) * mv_mask
        if mv_ach_known is not None:
            obs["mv_ach_known"] = (mv_ach_known > 0.5).to(dt_u) * mv_mask
        if mv_prev_ach_known is not None:
            obs["mv_prev_ach_known"] = (mv_prev_ach_known > 0.5).to(dt_u) * mv_mask
        if mv_lim_conflict is not None:
            obs["mv_lim_conflict"] = (mv_lim_conflict > 0.5).to(dt_u) * mv_mask
        if mv_wp_dir_known is not None:
            obs["mv_wp_dir_known"] = ((mv_wp_dir_known > 0.5) & (mv_mask > 0.5)).to(dt_u)
        if mv_wp_dir_provenance is not None:
            prov_t = mv_wp_dir_provenance.to(device=u.device, dtype=t.long)
            obs["mv_wp_dir_provenance"] = t.where(mv_mask > 0.5, prov_t, _PRIOR_PROV_UNKNOWN_ID)

        if cv_frame_id is not None:
            obs["cv_frame_id"] = cv_frame_id.to(dtype=t.long)
        elif stamp_frame_ids:
            uv_cv = int(unit_version) * 2 + (1 if units == "normalized" else 0)
            obs["cv_frame_id"] = stamp_coord_frame_ids(safe_scale, None, unit_version=uv_cv)

        if mv_frame_id is not None:
            obs["mv_frame_id"] = mv_frame_id.to(dtype=t.long)
        elif stamp_frame_ids:
            uv_mv = int(unit_version) * 2 + (1 if units == "normalized" else 0)
            obs["mv_frame_id"] = stamp_coord_frame_ids(span, u_lo, unit_version=uv_mv)

        if unpaired:
            obs = apply_unpaired(obs)
        if row_perm is not None or mv_perm is not None:
            obs = apply_permutation(obs, row_perm=row_perm, mv_perm=mv_perm)
        return obs

    if not is_torch_y:
        def _np_float(x: Any, fallback: Any) -> np.ndarray:
            arr = np.asarray(x)
            if arr.dtype == np.float64 or arr.dtype == np.float32:
                return arr
            return np.asarray(arr, dtype=fallback)

        y_arr = np.asarray(y)
        f_cv = np.float64 if y_arr.dtype == np.float64 else np.float32
        u_arr = np.asarray(u)
        f_mv = np.float64 if u_arr.dtype == np.float64 else np.float32
        f_pair = np.result_type(f_cv, f_mv)
        y = _np_float(y_arr, f_cv)
        prev_y = _np_float(prev_y, f_cv)
        target = _np_float(target, f_cv)
        prev_target = _np_float(prev_target, f_cv)
        lo = _np_float(lo, f_cv)
        hi = _np_float(hi, f_cv)
        scale = _np_float(scale, f_cv)
        tol = _np_float(tol, f_cv) if tol is not None else scale
        cv_mask = _np_float(cv_mask, f_cv)
        cv_is_tracked = _np_float(cv_is_tracked, f_cv)
        cv_is_zone = _np_float(cv_is_zone, f_cv)
        cv_is_dv = _np_float(cv_is_dv, f_cv)
        cv_known = _np_float(cv_known, f_cv)
        cv_age = _np_float(cv_age, f_cv)
        cv_priority = _np_float(cv_priority, f_cv)
        if cv_zone_weight is not None:
            cv_zone_weight = _np_float(cv_zone_weight, f_cv)
        if cv_lo_active is not None:
            cv_lo_active = _np_float(cv_lo_active, f_cv)
        if cv_hi_active is not None:
            cv_hi_active = _np_float(cv_hi_active, f_cv)
        if cv_lo_is_process_limit is not None:
            cv_lo_is_process_limit = _np_float(cv_lo_is_process_limit, f_cv)
        if cv_hi_is_process_limit is not None:
            cv_hi_is_process_limit = _np_float(cv_hi_is_process_limit, f_cv)
        u = _np_float(u_arr, f_mv)
        prev_u = _np_float(prev_u, f_mv)
        u_lo = _np_float(u_lo, f_mv)
        u_hi = _np_float(u_hi, f_mv)
        slew = _np_float(slew, f_mv)
        mv_mask = _np_float(mv_mask, f_mv)
        pairing = _np_float(pairing, f_pair)
        gain_sign = _np_float(gain_sign, f_mv)
        dt = _np_float(dt, f_cv)
        if mv_achieved is not None:
            mv_achieved = _np_float(mv_achieved, f_mv)
        if mv_prev_achieved is not None:
            mv_prev_achieved = _np_float(mv_prev_achieved, f_mv)
        if mv_sat is not None:
            mv_sat = _np_float(mv_sat, f_mv)
        if mv_confirmed is not None:
            mv_confirmed = _np_float(mv_confirmed, f_mv)
        if mv_ach_known is not None:
            mv_ach_known = _np_float(mv_ach_known, f_mv)
        if mv_prev_ach_known is not None:
            mv_prev_ach_known = _np_float(mv_prev_ach_known, f_mv)
        if mv_lim_conflict is not None:
            mv_lim_conflict = _np_float(mv_lim_conflict, f_mv)
        if mv_wp_dir_known is not None:
            mv_wp_dir_known = _np_float(mv_wp_dir_known, f_mv)
        if mv_wp_dir_provenance is not None:
            mv_wp_dir_provenance = np.asarray(mv_wp_dir_provenance, dtype=np.int64)

    zero_cv = _zeros_like(y)
    one_cv = _ones_like(y)
    zero_mv = _zeros_like(u)
    one_mv = _ones_like(u)
    known_bool = cv_known > 0
    safe_scale = _clamp_min(scale, 1e-12)
    safe_tol = _clamp_min(scale if tol is None else tol, 1e-12)
    # Separate geometric interval width from numerical denominator scale (#325):
    # span >= max(slew / 64, 1e-9) guarantees idempotence when normalized obs are re-encoded,
    # exact odd symmetry at pinned single-point boxes (radius = 0), and bit-identical values
    # on all normal open intervals (width >= slew / 64 -> radius = 1).
    width = _clamp_min(u_hi - u_lo, 0.0)
    floor = _clamp_min(slew / 64.0, 1e-9)
    span = _where(width >= floor, width, floor)
    radius = width / span
    eff_slew = _minimum(slew, width)

    if units == "normalized":
        cv_value = _where(known_bool, (y - target) / safe_scale, zero_cv) * cv_mask
        cv_prev = _where(known_bool, (prev_y - target) / safe_scale, zero_cv) * cv_mask
        cv_target = zero_cv
        cv_prev_target = ((prev_target - target) / safe_scale) * cv_mask
        cv_lo = ((lo - target) / safe_scale) * cv_mask
        cv_hi = ((hi - target) / safe_scale) * cv_mask
        cv_band = one_cv * cv_mask
        cv_tol = (safe_tol / safe_scale) * cv_mask
        age_out = cv_age * cv_mask
        mv_pos = (2.0 * (u - u_lo) / span - radius) * mv_mask
        mv_prev_pos = (2.0 * (prev_u - u_lo) / span - radius) * mv_mask
        mv_lo = (-radius) * mv_mask
        mv_hi = radius * mv_mask
        mv_slew = (2.0 * eff_slew / span) * mv_mask
        mv_slew_nom = (2.0 * slew / span) * mv_mask
    else:
        cv_value = _where(known_bool, y, zero_cv) * cv_mask
        cv_prev = _where(known_bool, prev_y, zero_cv) * cv_mask
        cv_target = target * cv_mask
        cv_prev_target = prev_target * cv_mask
        cv_lo = lo * cv_mask
        cv_hi = hi * cv_mask
        cv_band = scale * cv_mask
        cv_tol = safe_tol * cv_mask
        dt_ndim = getattr(dt, "ndim", 0)
        if dt_ndim < y.ndim:
            dt_b = dt.reshape(*dt.shape, *((1,) * (y.ndim - dt_ndim))) if dt_ndim > 0 else dt
        else:
            dt_b = dt
        age_out = (cv_age * dt_b) * cv_mask
        mv_pos = u * mv_mask
        mv_prev_pos = prev_u * mv_mask
        mv_lo = u_lo * mv_mask
        mv_hi = u_hi * mv_mask
        mv_slew = eff_slew * mv_mask
        mv_slew_nom = slew * mv_mask

    not_dv = _clamp_min(one_cv - cv_is_dv, 0.0)
    raw_zone_w = cv_priority if cv_zone_weight is None else cv_zone_weight
    cv_zone_weight_out = _clamp_min(raw_zone_w, 0.0) * cv_is_zone * not_dv * cv_mask

    obs: Obs = {
        "cv_value": cv_value,
        "cv_prev": cv_prev,
        "cv_target": cv_target,
        "cv_prev_target": cv_prev_target,
        "cv_lo": cv_lo,
        "cv_hi": cv_hi,
        "cv_band": cv_band,
        "cv_tol": cv_tol,
        "cv_mask": cv_mask,
        "cv_is_tracked": cv_is_tracked * cv_mask,
        "cv_is_zone": cv_is_zone * cv_mask,
        "cv_is_dv": cv_is_dv * cv_mask,
        "cv_known": _where(known_bool, one_cv, zero_cv) * cv_mask,
        "cv_age": age_out,
        "cv_priority": cv_priority * cv_mask,
        "cv_zone_weight": cv_zone_weight_out,
        "mv_pos": mv_pos,
        "mv_prev_pos": mv_prev_pos,
        "mv_lo": mv_lo,
        "mv_hi": mv_hi,
        "mv_slew": mv_slew,
        "mv_slew_nom": mv_slew_nom,
        "mv_mask": mv_mask,
        "pairing": pairing * cv_mask[..., :, None] * mv_mask[..., None, :],
        "gain_sign": _sign(gain_sign) * mv_mask,
        "dt": dt.clone() if _is_torch(dt) else np.array(dt, copy=True),
    }
    if cv_lo_active is not None:
        obs["cv_lo_active"] = _where(cv_lo_active > 0.5, one_cv, zero_cv) * cv_mask
    if cv_hi_active is not None:
        obs["cv_hi_active"] = _where(cv_hi_active > 0.5, one_cv, zero_cv) * cv_mask
    if cv_lo_is_process_limit is not None:
        obs["cv_lo_is_process_limit"] = _where((cv_lo_is_process_limit > 0.5) & (cv_mask > 0.5), one_cv, zero_cv)
    if cv_hi_is_process_limit is not None:
        obs["cv_hi_is_process_limit"] = _where((cv_hi_is_process_limit > 0.5) & (cv_mask > 0.5), one_cv, zero_cv)
    if mv_achieved is not None:
        obs["mv_achieved"] = (
            ((2.0 * (mv_achieved - u_lo) / span - radius) * mv_mask)
            if units == "normalized"
            else (mv_achieved * mv_mask)
        )
    if mv_prev_achieved is not None:
        obs["mv_prev_achieved"] = (
            ((2.0 * (mv_prev_achieved - u_lo) / span - radius) * mv_mask)
            if units == "normalized"
            else (mv_prev_achieved * mv_mask)
        )
    if mv_sat is not None:
        obs["mv_sat"] = _sign(mv_sat) * mv_mask
    if mv_confirmed is not None:
        obs["mv_confirmed"] = _where(mv_confirmed > 0.5, one_mv, zero_mv) * mv_mask
    if mv_ach_known is not None:
        obs["mv_ach_known"] = _where(mv_ach_known > 0.5, one_mv, zero_mv) * mv_mask
    if mv_prev_ach_known is not None:
        obs["mv_prev_ach_known"] = _where(mv_prev_ach_known > 0.5, one_mv, zero_mv) * mv_mask
    if mv_lim_conflict is not None:
        obs["mv_lim_conflict"] = _where(mv_lim_conflict > 0.5, one_mv, zero_mv) * mv_mask
    if mv_wp_dir_known is not None:
        obs["mv_wp_dir_known"] = _where((mv_wp_dir_known > 0.5) & (mv_mask > 0.5), one_mv, zero_mv)
    if mv_wp_dir_provenance is not None:
        if _is_torch(u):
            t_mod = _torch()
            prov_t = (
                mv_wp_dir_provenance.to(device=u.device, dtype=t_mod.long)
                if _is_torch(mv_wp_dir_provenance)
                else t_mod.as_tensor(mv_wp_dir_provenance, device=u.device, dtype=t_mod.long)
            )
            obs["mv_wp_dir_provenance"] = t_mod.where(mv_mask > 0.5, prov_t, _PRIOR_PROV_UNKNOWN_ID)
        else:
            prov_np = np.asarray(mv_wp_dir_provenance, dtype=np.int64)
            obs["mv_wp_dir_provenance"] = np.where(mv_mask > 0.5, prov_np, _PRIOR_PROV_UNKNOWN_ID).astype(np.int64)

    if cv_frame_id is not None:
        obs["cv_frame_id"] = (
            cv_frame_id.to(dtype=_torch().long)
            if _is_torch(cv_frame_id)
            else np.asarray(cv_frame_id, dtype=np.int64)
        )
    elif stamp_frame_ids:
        uv_cv = int(unit_version) * 2 + (1 if units == "normalized" else 0)
        obs["cv_frame_id"] = stamp_coord_frame_ids(safe_scale, None, unit_version=uv_cv)

    if mv_frame_id is not None:
        obs["mv_frame_id"] = (
            mv_frame_id.to(dtype=_torch().long)
            if _is_torch(mv_frame_id)
            else np.asarray(mv_frame_id, dtype=np.int64)
        )
    elif stamp_frame_ids:
        uv_mv = int(unit_version) * 2 + (1 if units == "normalized" else 0)
        obs["mv_frame_id"] = stamp_coord_frame_ids(span, u_lo, unit_version=uv_mv)

    if unpaired:
        obs = apply_unpaired(obs)
    if row_perm is not None or mv_perm is not None:
        obs = apply_permutation(obs, row_perm=row_perm, mv_perm=mv_perm)
    return obs
