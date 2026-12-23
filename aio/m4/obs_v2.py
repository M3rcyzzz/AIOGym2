"""Versioned `aio.m5.obs_contract/v2` pure-public causal feature & state builder.

Solves Bottleneck #1 of AIO M.4 (`DirectPolicy`):
  - Preserves true zone stiffness (`tol_norm = cv_tol / scale_use` and `log_stiff`) instead
    of overwriting `tol_cv` with `zone_half = 1.0`.
  - Computes zone violations (`viol_lo`, `viol_hi`) and margins (`marg_lo`, `marg_hi`) in
    true tolerance-band units with smooth `symlog` (no hard `+-16` clamp saturation!).
  - Sets `err_eff == 0.0` strictly inside `[lo, hi]` for zone CVs so urgency never pulls an
    in-spec zone CV toward the zone midpoint.
  - Exposes 100% public causal sensor & actuator health cues:
      * `is_flat`: smooth consecutive-tick frozen-sensor indicator (`clamp(flat_run / 8, 0, 1)`)
      * `act_slip`: causal EMA of `(mv_acc - mv_ach) / slew_nom` for stuck/lagging valves
      * `d2y_tol`: causal 2nd-difference innovation for integrating dynamics
      * rail headroom, near-rail indicator, write authority, and pending ack state.

Constitutional guarantees:
  - 100% public instrument inputs only; ZERO `ProcessBatch`, `SimState`, or `ExternalPlantSpec`.
  - ZERO `price` or `work_order` inputs (`pure control`).
  - ZERO control-law / PID / MPC / Smith / RLS formulas.
  - Strictly unit-scale & offset invariant across engineering units (`norm`, `m3/h`, `t/h`, `K`, `kPa`).
  - Pure on-device tensor ops: ZERO `.item()`, `.nonzero()`, `.cpu()`, or `.tolist()` in forward.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F

from aio.m4.obs_contract import DEFAULT_MAX_AGE_DT_MULT, DEFAULT_MAX_AGE_MIN_S

OBS_CONTRACT_V2_VERSION: str = "aio.m5.obs_contract/v2"

CV_V2_FIELDS: tuple[str, ...] = (
    "err_eff",
    "err_scale",
    "viol_lo",
    "viol_hi",
    "marg_lo",
    "marg_hi",
    "dy_tol",
    "dy_scale",
    "d2y_tol",
    "dref_tol",
    "lo_rel",
    "hi_rel",
    "tol_norm",
    "log_stiff",
    "y_in_zone",
    "is_flat",
    "cv_age_norm",
    "cv_ok",
    "is_zone",
    "is_dv",
    "cv_weight",
    "log_dt",
    "lo_active",
    "hi_active",
    "cv_mask",
)

MV_V2_FIELDS: tuple[str, ...] = (
    "u_norm",
    "du_acc_sym",
    "mv_req",
    "slew_frac",
    "mv_headroom_lo",
    "mv_headroom_hi",
    "mv_near_rail",
    "head_lo_frac",
    "head_hi_frac",
    "act_slip_inst",
    "act_slip",
    "mv_ach_ok",
    "mv_sat",
    "mv_auth",
    "mv_ack_pending",
    "mv_mask",
)

F_CV_V2: int = len(CV_V2_FIELDS)  # 25
F_MV_V2: int = len(MV_V2_FIELDS)  # 16
F_PRIOR_V2: int = 3  # (possible_link, signed_dir, dir_known)

CV_IDX: dict[str, int] = {name: i for i, name in enumerate(CV_V2_FIELDS)}
MV_IDX: dict[str, int] = {name: i for i, name in enumerate(MV_V2_FIELDS)}

_LOG_STIFF_MAX: float = math.log(300.0)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Smooth odd-symmetric logarithmic compression `sign(x) * log1p(|x|)` (no hard clamp)."""
    return torch.sign(x) * torch.log1p(x.abs())


def parse_bound_active_scalar(val: Any) -> float:
    """Parse one public bound-active indicator into `{1.0 (active), 0.0 (inactive), nan (unknown)}`.

    Single-point public contract shared across Hflash (`{0.0, 1.0}`) and `aio.control/v1` adapters:
      - `True` or finite numeric `> 0.5`   -> `1.0` (explicitly active)
      - `False` or finite numeric in `[0, 0.5]` -> `0.0` (explicitly inactive)
      - `None`, non-finite (`NaN`/`inf`), or `< 0.0` -> `nan` (unknown / unspecified)
    """
    if val is None:
        return float("nan")
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    if (not math.isfinite(fv)) or fv < 0.0:
        return float("nan")
    return 1.0 if fv > 0.5 else 0.0


def parse_bound_active_state(
    raw: Optional[torch.Tensor],
    shape: tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-point vectorized parser for public `lo_active` / `hi_active` tensors (zero CPU sync).

    Public input contract:
      - `finite & raw > 0.5`         -> **active**   (`is_active=True`,  `is_inactive=False`, `code=+1.0`)
      - `finite & 0.0 <= raw <= 0.5` -> **inactive** (`is_active=False`, `is_inactive=True`,  `code=-1.0`)
      - `None | NaN | inf | raw < 0` -> **unknown**  (`is_active=False`, `is_inactive=False`, `code= 0.0`)

    Returns:
        `(is_active, is_inactive, code)` tensors of shape `shape`.
    """
    if raw is None:
        z_b = torch.zeros(shape, device=device, dtype=torch.bool)
        z_f = torch.zeros(shape, device=device, dtype=dtype)
        return z_b, z_b, z_f
    t = raw.to(device=device, dtype=dtype)
    finite = torch.isfinite(t)
    is_active = finite & (t > 0.5)
    is_inactive = finite & (t >= 0.0) & (t <= 0.5)
    code = torch.where(
        is_active,
        torch.ones_like(t),
        torch.where(is_inactive, -torch.ones_like(t), torch.zeros_like(t)),
    )
    return is_active, is_inactive, code


@dataclass
class ObsV2State:
    """Strictly causal public per-channel observation state carried across ticks (zero CPU sync)."""

    prev_cv: torch.Tensor          # (B, C) last valid CV value in caller coordinates
    prev_cv_valid: torch.Tensor    # (B, C) float 0/1 indicating prev_cv is initialized
    prev_ref: torch.Tensor         # (B, C) last reference/midpoint
    prev_dy_tol: torch.Tensor      # (B, C) last valid raw (dy / tol_safe) for causal d2y
    prev_dy_valid: torch.Tensor    # (B, C) float 0/1 indicating prev_dy_tol is valid
    flat_run: torch.Tensor         # (B, C) consecutive ticks with |dy| < 1e-6 * scale_use & ok
    prev_mv_acc: torch.Tensor      # (B, M) last accepted MV position
    prev_mv_valid: torch.Tensor    # (B, M) float 0/1 indicating prev_mv_acc is initialized
    act_slip_ema: torch.Tensor     # (B, M) causal EMA of (mv_acc - mv_ach) / slew_nom

    def clone(self) -> ObsV2State:
        return ObsV2State(
            prev_cv=self.prev_cv.clone(),
            prev_cv_valid=self.prev_cv_valid.clone(),
            prev_ref=self.prev_ref.clone(),
            prev_dy_tol=self.prev_dy_tol.clone(),
            prev_dy_valid=self.prev_dy_valid.clone(),
            flat_run=self.flat_run.clone(),
            prev_mv_acc=self.prev_mv_acc.clone(),
            prev_mv_valid=self.prev_mv_valid.clone(),
            act_slip_ema=self.act_slip_ema.clone(),
        )

    def detach(self) -> ObsV2State:
        return ObsV2State(
            prev_cv=self.prev_cv.detach(),
            prev_cv_valid=self.prev_cv_valid.detach(),
            prev_ref=self.prev_ref.detach(),
            prev_dy_tol=self.prev_dy_tol.detach(),
            prev_dy_valid=self.prev_dy_valid.detach(),
            flat_run=self.flat_run.detach(),
            prev_mv_acc=self.prev_mv_acc.detach(),
            prev_mv_valid=self.prev_mv_valid.detach(),
            act_slip_ema=self.act_slip_ema.detach(),
        )

    def reset_mask(self, reset_b: torch.Tensor) -> ObsV2State:
        """Reset state entries for batch units where `reset_b` `(B,)` is True."""
        rc = reset_b.to(device=self.prev_cv.device, dtype=torch.bool)[:, None]
        rm = reset_b.to(device=self.prev_mv_acc.device, dtype=torch.bool)[:, None]
        z_c = torch.zeros_like(self.prev_cv)
        z_m = torch.zeros_like(self.prev_mv_acc)
        return ObsV2State(
            prev_cv=torch.where(rc, z_c, self.prev_cv),
            prev_cv_valid=torch.where(rc, z_c, self.prev_cv_valid),
            prev_ref=torch.where(rc, z_c, self.prev_ref),
            prev_dy_tol=torch.where(rc, z_c, self.prev_dy_tol),
            prev_dy_valid=torch.where(rc, z_c, self.prev_dy_valid),
            flat_run=torch.where(rc, z_c, self.flat_run),
            prev_mv_acc=torch.where(rm, z_m, self.prev_mv_acc),
            prev_mv_valid=torch.where(rm, z_m, self.prev_mv_valid),
            act_slip_ema=torch.where(rm, z_m, self.act_slip_ema),
        )


def init_obs_v2_state(
    batch: int,
    nc: int,
    nm: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ObsV2State:
    """Create a zero-initialized causal `ObsV2State` for `(batch, nc, nm)`."""
    dev = torch.device(device)
    z_c = torch.zeros((batch, nc), device=dev, dtype=dtype)
    z_m = torch.zeros((batch, nm), device=dev, dtype=dtype)
    return ObsV2State(
        prev_cv=z_c.clone(),
        prev_cv_valid=z_c.clone(),
        prev_ref=z_c.clone(),
        prev_dy_tol=z_c.clone(),
        prev_dy_valid=z_c.clone(),
        flat_run=z_c.clone(),
        prev_mv_acc=z_m.clone(),
        prev_mv_valid=z_m.clone(),
        act_slip_ema=z_m.clone(),
    )


@dataclass
class ObsV2Step:
    """Pure-public encoded observation bundle for one tick `(B, ...)` or sequence `(B, T, ...)`."""

    cv_feat: torch.Tensor     # (..., C, F_CV_V2)
    mv_feat: torch.Tensor     # (..., M, F_MV_V2)
    dy_innov: torch.Tensor    # (..., C) causal unit-invariant 1st-diff innovation (symlog(dy/tol))
    d2y_innov: torch.Tensor   # (..., C) causal unit-invariant 2nd-diff innovation (symlog(d2y/tol))
    du_innov: torch.Tensor    # (..., M) causal unit-invariant realized MV delta in slew units
    cv_mask: torch.Tensor     # (..., C) active CV channel mask (0/1)
    mv_mask: torch.Tensor     # (..., M) active MV channel mask (0/1)
    is_dv: torch.Tensor       # (..., C) read-only DV indicator (0/1)
    is_flat: torch.Tensor     # (..., C) causal frozen-sensor score in [0, 1]
    err_eff: torch.Tensor     # (..., C) effective tracking error (0 strictly inside zone)
    viol_lo: torch.Tensor     # (..., C) symlog lower violation in tol units
    viol_hi: torch.Tensor     # (..., C) symlog upper violation in tol units
    log_stiff: torch.Tensor   # (..., C) normalized log zone stiffness in [0, 1]
    cv_weight: torch.Tensor   # (..., C) symlogged priority weight (0 for DV/inactive)
    mv_auth: torch.Tensor     # (..., M) write authority (0/1)

    def to(self, device: Optional[torch.device | str] = None, dtype: Optional[torch.dtype] = None) -> ObsV2Step:
        return ObsV2Step(
            cv_feat=self.cv_feat.to(device=device, dtype=dtype),
            mv_feat=self.mv_feat.to(device=device, dtype=dtype),
            dy_innov=self.dy_innov.to(device=device, dtype=dtype),
            d2y_innov=self.d2y_innov.to(device=device, dtype=dtype),
            du_innov=self.du_innov.to(device=device, dtype=dtype),
            cv_mask=self.cv_mask.to(device=device, dtype=dtype),
            mv_mask=self.mv_mask.to(device=device, dtype=dtype),
            is_dv=self.is_dv.to(device=device, dtype=dtype),
            is_flat=self.is_flat.to(device=device, dtype=dtype),
            err_eff=self.err_eff.to(device=device, dtype=dtype),
            viol_lo=self.viol_lo.to(device=device, dtype=dtype),
            viol_hi=self.viol_hi.to(device=device, dtype=dtype),
            log_stiff=self.log_stiff.to(device=device, dtype=dtype),
            cv_weight=self.cv_weight.to(device=device, dtype=dtype),
            mv_auth=self.mv_auth.to(device=device, dtype=dtype),
        )


def stack_obs_v2_steps(steps: list[ObsV2Step], dim: int = 1) -> ObsV2Step:
    """Stack a chronological list of `(B, ...)` `ObsV2Step` objects into `(B, T, ...)`."""
    return ObsV2Step(
        cv_feat=torch.stack([s.cv_feat for s in steps], dim=dim),
        mv_feat=torch.stack([s.mv_feat for s in steps], dim=dim),
        dy_innov=torch.stack([s.dy_innov for s in steps], dim=dim),
        d2y_innov=torch.stack([s.d2y_innov for s in steps], dim=dim),
        du_innov=torch.stack([s.du_innov for s in steps], dim=dim),
        cv_mask=torch.stack([s.cv_mask for s in steps], dim=dim),
        mv_mask=torch.stack([s.mv_mask for s in steps], dim=dim),
        is_dv=torch.stack([s.is_dv for s in steps], dim=dim),
        is_flat=torch.stack([s.is_flat for s in steps], dim=dim),
        err_eff=torch.stack([s.err_eff for s in steps], dim=dim),
        viol_lo=torch.stack([s.viol_lo for s in steps], dim=dim),
        viol_hi=torch.stack([s.viol_hi for s in steps], dim=dim),
        log_stiff=torch.stack([s.log_stiff for s in steps], dim=dim),
        cv_weight=torch.stack([s.cv_weight for s in steps], dim=dim),
        mv_auth=torch.stack([s.mv_auth for s in steps], dim=dim),
    )


def slice_obs_v2_step(seq: ObsV2Step, t: int) -> ObsV2Step:
    """Extract tick `t` `(B, ...)` from a sequence `(B, T, ...)` `ObsV2Step`."""
    return ObsV2Step(
        cv_feat=seq.cv_feat[:, t],
        mv_feat=seq.mv_feat[:, t],
        dy_innov=seq.dy_innov[:, t],
        d2y_innov=seq.d2y_innov[:, t],
        du_innov=seq.du_innov[:, t],
        cv_mask=seq.cv_mask[:, t],
        mv_mask=seq.mv_mask[:, t],
        is_dv=seq.is_dv[:, t],
        is_flat=seq.is_flat[:, t],
        err_eff=seq.err_eff[:, t],
        viol_lo=seq.viol_lo[:, t],
        viol_hi=seq.viol_hi[:, t],
        log_stiff=seq.log_stiff[:, t],
        cv_weight=seq.cv_weight[:, t],
        mv_auth=seq.mv_auth[:, t],
    )


def build_obs_v2_step(
    *,
    cv_val: torch.Tensor,
    cv_ref: torch.Tensor,
    cv_lo: torch.Tensor,
    cv_hi: torch.Tensor,
    cv_tol: torch.Tensor,
    mv_acc: torch.Tensor,
    mv_lo: torch.Tensor,
    mv_hi: torch.Tensor,
    mv_slew: torch.Tensor,
    dt: torch.Tensor,
    cv_band: Optional[torch.Tensor] = None,
    cv_ok: Optional[torch.Tensor] = None,
    cv_age: Optional[torch.Tensor] = None,
    cv_mask: Optional[torch.Tensor] = None,
    is_zone: Optional[torch.Tensor] = None,
    is_dv: Optional[torch.Tensor] = None,
    cv_weight: Optional[torch.Tensor] = None,
    lo_active: Optional[torch.Tensor] = None,
    hi_active: Optional[torch.Tensor] = None,
    mv_req: Optional[torch.Tensor] = None,
    mv_ach: Optional[torch.Tensor] = None,
    mv_ach_ok: Optional[torch.Tensor] = None,
    mv_slew_nom: Optional[torch.Tensor] = None,
    mv_sat: Optional[torch.Tensor] = None,
    mv_auth: Optional[torch.Tensor] = None,
    mv_ack_pending: Optional[torch.Tensor] = None,
    mv_mask: Optional[torch.Tensor] = None,
    mv_prev_acc: Optional[torch.Tensor] = None,
    cv_prev_val: Optional[torch.Tensor] = None,
    cv_prev_ref: Optional[torch.Tensor] = None,
    state: Optional[ObsV2State] = None,
    units: str = "physical",
    flat_run_horizon: float = 8.0,
    slip_ema_gamma: float = 0.75,
) -> tuple[ObsV2Step, ObsV2State]:
    """Build one strictly causal, unit-invariant `aio.m5.obs_contract/v2` observation step.

    All tensor inputs have shape `(B, C)` for CVs, `(B, M)` for MVs, and `(B,)` or scalar for `dt`.
    Zero `.item()`, `.nonzero()`, `.cpu()`, or host syncs anywhere in the forward path.
    Zero `price` or `work_order` inputs.

    Args:
        cv_val: Current CV measurements `(B, C)` (masked/arbitrary when `cv_ok == 0`).
        cv_ref: Current CV reference / setpoint `(B, C)` (zone midpoint used for zone CVs).
        cv_lo, cv_hi: Current CV low/high bounds `(B, C)`.
        cv_tol: True CV tolerance band `(B, C)` — NEVER overwritten to `zone_half`!
        mv_acc: Last accepted MV position / write-point `(B, M)`.
        mv_lo, mv_hi: Current MV low/high limits `(B, M)`.
        mv_slew: Reachable single-step MV slew `(B, M)`.
        dt: Decision period in seconds `(B,)` or scalar.
        cv_band: Optional macro CV scale `(B, C)` (defaults to `zone_half` for zone, `cv_tol` for setpoint).
        cv_ok: Valid measurement mask `0/1` `(B, C)` (default all 1).
        cv_age: Measurement age `(B, C)` — in seconds when `units="physical"`, in steps when `units="normalized"`.
        cv_mask: Active CV mask `0/1` `(B, C)` (default all 1).
        is_zone: Zone CV indicator `0/1` `(B, C)` (default all 0).
        is_dv: Read-only disturbance variable indicator `0/1` `(B, C)` (default all 0).
        cv_weight: Tracking / zone priority weight `(B, C)` (default all 1 for non-DV).
        lo_active, hi_active: Optional public active-bound flags `(B, C)`:
            `> 0.5` = active (encoded `+1.0`), `[0.0, 0.5]` = inactive (encoded `-1.0`),
            `None` / `NaN` / `< 0.0` = unknown/unspecified (encoded `0.0`).
        mv_req: Last requested normalized MV move in `[-1, 1]` `(B, M)` (default 0).
        mv_ach: Optional achieved MV readback `(B, M)` (default `mv_acc`, gated by `mv_ach_ok`).
        mv_ach_ok: Readback validity mask `0/1` `(B, M)` (default 1 if `mv_ach` passed else 0).
        mv_slew_nom: Nominal action-1.0 slew denominator `(B, M)` (default `mv_slew`).
        mv_sat: Directional saturation indicator in `[-1, 1]` `(B, M)` (default 0).
        mv_auth: Write authority mask `0/1` `(B, M)` (default `mv_mask`).
        mv_ack_pending: Pending unconfirmed write flag `0/1` `(B, M)` (default 0).
        mv_mask: Active MV mask `0/1` `(B, M)` (default all 1).
        mv_prev_acc: Optional explicit previous accepted MV position `(B, M)` (overrides `state.prev_mv_acc` when passed).
        cv_prev_val: Optional explicit previous CV value `(B, C)` (used only if `state` is None and `cv_prev_val` supplied).
        cv_prev_ref: Optional explicit previous CV reference `(B, C)`.
        state: Previous `ObsV2State` (initialized cleanly if None).
        units: `"physical"` (`cv_age` in seconds) or `"normalized"` (`cv_age` in decision steps).
        flat_run_horizon: Consecutive flat ticks required for `is_flat` to saturate at `1.0`.
        slip_ema_gamma: Causal EMA retention factor for `act_slip`.

    Returns:
        `(ObsV2Step, next_state)` with pure on-device float32 features.
    """
    if units not in ("physical", "normalized"):
        raise ValueError(f"Unsupported units={units!r}; expected 'physical' or 'normalized'")

    dev = cv_val.device
    out_dtype = torch.float32
    f64 = torch.float64 if cv_val.dtype == torch.float64 else torch.float32

    val = torch.nan_to_num(cv_val.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
    ref = torch.nan_to_num(cv_ref.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
    lo = torch.nan_to_num(cv_lo.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
    hi = torch.nan_to_num(cv_hi.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
    tol = torch.nan_to_num(cv_tol.to(device=dev, dtype=f64), nan=1.0, posinf=1.0, neginf=1.0)

    b, c = val.shape
    u_acc = torch.nan_to_num(mv_acc.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
    m = u_acc.shape[1]
    u_lo = torch.nan_to_num(mv_lo.to(device=dev, dtype=f64), nan=-1.0, posinf=-1.0, neginf=-1.0)
    u_hi = torch.nan_to_num(mv_hi.to(device=dev, dtype=f64), nan=1.0, posinf=1.0, neginf=1.0)
    slew = torch.nan_to_num(mv_slew.to(device=dev, dtype=f64), nan=0.1, posinf=0.1, neginf=0.1).clamp_min(0.0)
    slew_nom_raw = slew if mv_slew_nom is None else torch.nan_to_num(
        mv_slew_nom.to(device=dev, dtype=f64), nan=0.1, posinf=0.1, neginf=0.1
    )
    slew_nom_ok = (slew_nom_raw > 1e-12).to(f64)
    slew_nom = torch.where(slew_nom_raw > 1e-12, slew_nom_raw, torch.ones_like(slew_nom_raw))

    dt_t = dt.to(device=dev, dtype=f64)
    if dt_t.ndim == 0:
        dt_vec = dt_t.reshape(1).expand(b)
    elif dt_t.ndim == 1 and dt_t.shape[0] == 1 and b > 1:
        dt_vec = dt_t.expand(b)
    else:
        dt_vec = dt_t.reshape(b)
    dt_cv = dt_vec.clamp_min(1e-6)[:, None].expand(b, c)

    cm = torch.ones((b, c), device=dev, dtype=f64) if cv_mask is None else (cv_mask.to(device=dev, dtype=f64) > 0.5).to(f64)
    mm = torch.ones((b, m), device=dev, dtype=f64) if mv_mask is None else (mv_mask.to(device=dev, dtype=f64) > 0.5).to(f64)
    ok_c = cm if cv_ok is None else ((cv_ok.to(device=dev, dtype=f64) > 0.5).to(f64) * cm)
    zon = torch.zeros((b, c), device=dev, dtype=f64) if is_zone is None else ((is_zone.to(device=dev, dtype=f64) > 0.5).to(f64) * cm)
    dv = torch.zeros((b, c), device=dev, dtype=f64) if is_dv is None else ((is_dv.to(device=dev, dtype=f64) > 0.5).to(f64) * cm)
    # A DV is read-only; never simultaneously treated as a controlled zone CV.
    zon = zon * (1.0 - dv)
    is_ctrl = cm * (1.0 - dv)
    is_sp = is_ctrl * (1.0 - zon)

    if state is None:
        st = init_obs_v2_state(b, c, m, device=dev, dtype=f64)
    else:
        st = ObsV2State(
            prev_cv=state.prev_cv.to(device=dev, dtype=f64),
            prev_cv_valid=state.prev_cv_valid.to(device=dev, dtype=f64),
            prev_ref=state.prev_ref.to(device=dev, dtype=f64),
            prev_dy_tol=state.prev_dy_tol.to(device=dev, dtype=f64),
            prev_dy_valid=state.prev_dy_valid.to(device=dev, dtype=f64),
            flat_run=state.flat_run.to(device=dev, dtype=f64),
            prev_mv_acc=state.prev_mv_acc.to(device=dev, dtype=f64),
            prev_mv_valid=state.prev_mv_valid.to(device=dev, dtype=f64),
            act_slip_ema=state.act_slip_ema.to(device=dev, dtype=f64),
        )

    # ---- 1. True Zone Stiffness, One-Sided Bound Semantics & Unit-Invariant CV Geometry ----
    is_ctrl_b = is_ctrl > 0.5
    zon_b = zon > 0.5
    ok_c_b = ok_c > 0.5
    ok_ctrl_b = ok_c_b & is_ctrl_b

    # Single-point public contract parsing: active (>0.5 -> +1), inactive ([0,0.5] -> -1), unknown (None/NaN/<0 -> 0)
    _lo_act_b, lo_inact_b, lo_code = parse_bound_active_state(lo_active, (b, c), device=dev, dtype=f64)
    _hi_act_b, hi_inact_b, hi_code = parse_bound_active_state(hi_active, (b, c), device=dev, dtype=f64)
    lo_act_f = lo_code * is_ctrl
    hi_act_f = hi_code * is_ctrl

    # Inactive bounds are NEVER enabled (zero phantom violation, margin, midpoint, half-width, or stiffness!).
    lo_en_b = (~lo_inact_b) & is_ctrl_b
    hi_en_b = (~hi_inact_b) & is_ctrl_b

    # Partition controlled zone CVs into 4 exact mutually-exclusive geometries:
    zone_two = zon_b & lo_en_b & hi_en_b
    zone_lo_only = zon_b & lo_en_b & (~hi_en_b)
    zone_hi_only = zon_b & (~lo_en_b) & hi_en_b
    zone_uncon = zon_b & (~lo_en_b) & (~hi_en_b)

    # Gate out inactive display bounds BEFORE any arithmetic so arbitrary plo/phi never leak!
    zeros_c = torch.zeros_like(val)
    lo_eff = torch.where(lo_en_b, lo, zeros_c)
    hi_eff = torch.where(hi_en_b, hi, zeros_c)

    tol_safe = tol.clamp_min(1e-12)
    zone_half_raw = torch.where(zone_two, 0.5 * (hi_eff - lo_eff), zeros_c)
    zone_half = torch.maximum(zone_half_raw.clamp_min(0.0), tol_safe)
    if cv_band is not None:
        band_in = torch.nan_to_num(cv_band.to(device=dev, dtype=f64), nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-12)
        non_zone_scale = band_in
    else:
        non_zone_scale = tol_safe
    # Two-sided zones preserve true zone_half scale; one-sided & unconstrained zones anchor strictly to tol_safe
    # (100% invariant to inactive display bounds plo/phi and cv_band, and 100% invariant physical vs normalized!).
    scale_use = torch.where(zone_two, zone_half, torch.where(zon_b, tol_safe, non_zone_scale)).clamp_min(1e-12)

    # NEVER overwrite tol_norm to 1.0 on two-sided zone CVs; one-sided/unconstrained zones have tol_norm = 1.0, log_stiff = 0.0!
    tol_norm = (tol_safe / scale_use).clamp(1e-4, 10.0) * cm
    stiff_ratio = (zone_half / tol_safe).clamp(1.0, 300.0)
    log_stiff = (torch.log(stiff_ratio) / _LOG_STIFF_MAX) * zone_two.to(f64)

    zone_mid = torch.where(zone_two, 0.5 * (lo_eff + hi_eff), zeros_c)
    ref_center = torch.where(
        zone_two,
        zone_mid,
        torch.where(
            zone_lo_only,
            lo_eff,
            torch.where(
                zone_hi_only,
                hi_eff,
                torch.where(zone_uncon, val, ref),
            ),
        ),
    )

    lo_eval_b = ok_ctrl_b & lo_en_b
    hi_eval_b = ok_ctrl_b & hi_en_b
    viol_lo_raw = torch.where(lo_eval_b, F.relu(lo_eff - val) / tol_safe, zeros_c)
    viol_hi_raw = torch.where(hi_eval_b, F.relu(val - hi_eff) / tol_safe, zeros_c)
    marg_lo_raw = torch.where(lo_eval_b, F.relu(val - lo_eff) / tol_safe, zeros_c)
    marg_hi_raw = torch.where(hi_eval_b, F.relu(hi_eff - val) / tol_safe, zeros_c)

    viol_lo = symlog(viol_lo_raw)
    viol_hi = symlog(viol_hi_raw)
    marg_lo = symlog(marg_lo_raw)
    marg_hi = symlog(marg_hi_raw)

    # Setpoint CVs use symlog((ref - val) / tol_safe);
    # Zone CVs have err_eff == 0.0 strictly inside active bound(s) and viol_lo - viol_hi outside!
    err_sp = symlog(torch.where(ok_ctrl_b, (ref - val) / tol_safe, zeros_c))
    err_zone = viol_lo - viol_hi
    err_eff = torch.where(zon_b, err_zone, err_sp) * ok_ctrl_b.to(f64)
    err_scale = symlog(torch.where(ok_ctrl_b, (ref_center - val) / scale_use, zeros_c))

    in_lo = (~lo_en_b) | (val >= lo_eff)
    in_hi = (~hi_en_b) | (val <= hi_eff)
    y_in_zone = (in_lo & in_hi & zon_b & ok_c_b).to(f64)

    lo_rel = symlog(torch.where(lo_en_b, (lo_eff - ref_center) / scale_use, zeros_c))
    hi_rel = symlog(torch.where(hi_en_b, (hi_eff - ref_center) / scale_use, zeros_c))

    # ---- 2. Causal Innovations (dy, d2y, dref) & Frozen-Sensor Detector (is_flat) ----
    if cv_prev_val is not None:
        prev_y_use = torch.nan_to_num(cv_prev_val.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
        prev_y_ok = ok_c
    else:
        prev_y_use = st.prev_cv
        prev_y_ok = st.prev_cv_valid

    step_cv_ok = ok_c * prev_y_ok
    dy_raw = (val - prev_y_use) * step_cv_ok
    dy_tol_raw = (dy_raw / tol_safe) * step_cv_ok
    dy_scale_raw = (dy_raw / scale_use) * step_cv_ok

    dy_tol = symlog(dy_tol_raw)
    dy_scale = symlog(dy_scale_raw)

    d2y_ok = step_cv_ok * st.prev_dy_valid
    d2y_tol_raw = (dy_tol_raw - st.prev_dy_tol) * d2y_ok
    d2y_tol = symlog(d2y_tol_raw)

    if cv_prev_ref is not None:
        prev_ref_use = torch.nan_to_num(cv_prev_ref.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
        prev_ref_ok = is_sp
    else:
        prev_ref_use = st.prev_ref
        prev_ref_ok = st.prev_cv_valid * is_sp
    dref_tol = symlog(((ref - prev_ref_use) / tol_safe) * prev_ref_ok)

    # Strictly causal smooth frozen-sensor detector:
    # Continuous Lipschitz-bounded flat weight in [0, 1] (`1.0` for |dy|/scale <= 1e-4, `0.0` for >= 4e-3)
    # eliminates discontinuous 0/1 cliffs from float32 ULP jitter between physical and normalized frames while
    # ramping exact `min(1.0, k / flat_run_horizon)` on frozen transmitters (`dy == 0`) and dropping immediately
    # to `0.0` on active process motion (`|dy| >= 4e-3 * scale_use`). Never triggers on cold start (`prev_cv_valid=0`).
    horizon_f = max(1.0, float(flat_run_horizon))
    r_flat = dy_raw.abs() / scale_use
    w_flat = ((4e-3 - r_flat) / (4e-3 - 1e-4)).clamp(0.0, 1.0) * ok_c * st.prev_cv_valid
    next_flat_run = (st.flat_run * w_flat + w_flat).clamp(0.0, horizon_f) * cm
    is_flat = (next_flat_run / horizon_f).clamp(0.0, 1.0) * cm

    # Update CV causal state (hold prev_cv across missing samples so next valid tick still has anchor;
    # store ref_center so inactive display midpoints never leak into ObsV2State.prev_ref).
    next_prev_cv = torch.where(ok_c > 0.5, val, st.prev_cv)
    next_prev_cv_valid = torch.maximum(st.prev_cv_valid, ok_c) * cm
    next_prev_ref = torch.where(cm > 0.5, ref_center, st.prev_ref)
    next_prev_dy_tol = torch.where(step_cv_ok > 0.5, dy_tol_raw, torch.zeros_like(st.prev_dy_tol))
    next_prev_dy_valid = step_cv_ok

    # Age & weight & clock
    age_raw = torch.zeros((b, c), device=dev, dtype=f64) if cv_age is None else torch.nan_to_num(
        cv_age.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    age_steps = age_raw if units == "normalized" else (age_raw / dt_cv)
    cv_age_norm = (torch.log1p(age_steps.clamp_min(0.0)) / 5.0) * cm

    w_raw = torch.ones((b, c), device=dev, dtype=f64) if cv_weight is None else torch.nan_to_num(
        cv_weight.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    cv_weight_f = symlog(w_raw) * is_ctrl
    log_dt = (torch.log1p(dt_cv.clamp_min(0.0)) / 5.0) * cm

    cv_feat = (
        torch.stack(
            (
                err_eff,
                err_scale,
                viol_lo,
                viol_hi,
                marg_lo,
                marg_hi,
                dy_tol,
                dy_scale,
                d2y_tol,
                dref_tol,
                lo_rel,
                hi_rel,
                tol_norm,
                log_stiff,
                y_in_zone,
                is_flat,
                cv_age_norm,
                ok_c,
                zon,
                dv,
                cv_weight_f,
                log_dt,
                lo_act_f,
                hi_act_f,
                cm,
            ),
            dim=-1,
        )
        * cm[..., None]
    )

    # ---- 3. Unit-Invariant MV Geometry & Actuator Health (act_slip) ----
    width = (u_hi - u_lo).clamp_min(0.0)
    span = torch.maximum(width, (slew_nom / 64.0).clamp_min(1e-12))
    radius = width / span
    u_norm = (2.0 * (u_acc - u_lo) / span - radius).clamp(-4.0, 4.0) * mm
    slew_frac = (2.0 * torch.minimum(slew, width) / span).clamp(0.0, 2.0) * mm

    if mv_prev_acc is not None:
        prev_u_use = torch.nan_to_num(mv_prev_acc.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
        prev_u_ok = mm
    else:
        prev_u_use = st.prev_mv_acc
        prev_u_ok = st.prev_mv_valid

    du_slew_raw = ((u_acc - prev_u_use) / slew_nom) * prev_u_ok * slew_nom_ok * mm
    du_slew_clamped = du_slew_raw.clamp(-10.0, 10.0)
    du_acc_sym = symlog(du_slew_raw)

    req_f = (
        torch.zeros((b, m), device=dev, dtype=f64)
        if mv_req is None
        else torch.nan_to_num(mv_req.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 2.0) * mm
    )

    hl_steps = ((u_acc - u_lo) / slew_nom).clamp_min(0.0) * mm
    hh_steps = ((u_hi - u_acc) / slew_nom).clamp_min(0.0) * mm
    mv_headroom_lo = torch.log1p(hl_steps) * mm
    mv_headroom_hi = torch.log1p(hh_steps) * mm
    mv_near_rail = torch.maximum(torch.exp(-hl_steps), torch.exp(-hh_steps)) * mm
    head_lo_frac = ((u_acc - u_lo) / span).clamp(0.0, 2.0) * mm
    head_hi_frac = ((u_hi - u_acc) / span).clamp(0.0, 2.0) * mm

    # Causal actuator slip: EMA of (mv_acc - mv_ach) / slew_nom
    if mv_ach is not None:
        u_ach = torch.nan_to_num(mv_ach.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0)
        ach_ok = mm if mv_ach_ok is None else ((mv_ach_ok.to(device=dev, dtype=f64) > 0.5).to(f64) * mm)
    else:
        u_ach = u_acc
        ach_ok = torch.zeros((b, m), device=dev, dtype=f64)
    slip_raw = (((u_acc - u_ach) / slew_nom).clamp(-50.0, 50.0)) * ach_ok * slew_nom_ok
    g_slip = float(min(max(slip_ema_gamma, 0.0), 0.999))
    next_slip_ema = torch.where(
        ach_ok > 0.5,
        g_slip * st.act_slip_ema + (1.0 - g_slip) * slip_raw,
        g_slip * st.act_slip_ema,
    ) * mm
    act_slip_inst = symlog(slip_raw)
    act_slip = symlog(next_slip_ema)

    sat_f = (
        torch.zeros((b, m), device=dev, dtype=f64)
        if mv_sat is None
        else torch.nan_to_num(mv_sat.to(device=dev, dtype=f64), nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0) * mm
    )
    auth_f = mm if mv_auth is None else ((mv_auth.to(device=dev, dtype=f64) > 0.5).to(f64) * mm)
    ack_pend_f = (
        torch.zeros((b, m), device=dev, dtype=f64)
        if mv_ack_pending is None
        else ((mv_ack_pending.to(device=dev, dtype=f64) > 0.5).to(f64) * mm)
    )

    mv_feat = (
        torch.stack(
            (
                u_norm,
                du_acc_sym,
                req_f,
                slew_frac,
                mv_headroom_lo,
                mv_headroom_hi,
                mv_near_rail,
                head_lo_frac,
                head_hi_frac,
                act_slip_inst,
                act_slip,
                ach_ok,
                sat_f,
                auth_f,
                ack_pend_f,
                mm,
            ),
            dim=-1,
        )
        * mm[..., None]
    )

    next_state = ObsV2State(
        prev_cv=next_prev_cv.to(f64),
        prev_cv_valid=next_prev_cv_valid.to(out_dtype),
        prev_ref=next_prev_ref.to(f64),
        prev_dy_tol=next_prev_dy_tol.to(f64),
        prev_dy_valid=next_prev_dy_valid.to(out_dtype),
        flat_run=next_flat_run.to(out_dtype),
        prev_mv_acc=u_acc.to(f64),
        prev_mv_valid=mm.to(out_dtype),
        act_slip_ema=next_slip_ema.to(out_dtype),
    )

    # Unit-invariant causal innovations for M5State pair memory & in-flight pipeline:
    # Zero out innovation on flatlined/unhealthy readings so frozen sensors never corrupt pair beliefs.
    dy_innov = dy_tol * (1.0 - is_flat)
    d2y_innov = d2y_tol * (1.0 - is_flat)

    step = ObsV2Step(
        cv_feat=cv_feat.to(out_dtype),
        mv_feat=mv_feat.to(out_dtype),
        dy_innov=dy_innov.to(out_dtype),
        d2y_innov=d2y_innov.to(out_dtype),
        du_innov=du_slew_clamped.to(out_dtype),
        cv_mask=cm.to(out_dtype),
        mv_mask=mm.to(out_dtype),
        is_dv=dv.to(out_dtype),
        is_flat=is_flat.to(out_dtype),
        err_eff=err_eff.to(out_dtype),
        viol_lo=viol_lo.to(out_dtype),
        viol_hi=viol_hi.to(out_dtype),
        log_stiff=log_stiff.to(out_dtype),
        cv_weight=cv_weight_f.to(out_dtype),
        mv_auth=auth_f.to(out_dtype),
    )
    return step, next_state


def build_obs_v2_from_public_obs(
    obs: Mapping[str, Any],
    *,
    mv_req: Optional[torch.Tensor] = None,
    state: Optional[ObsV2State] = None,
    units: str = "physical",
    device: Optional[torch.device | str] = None,
) -> tuple[ObsV2Step, ObsV2State]:
    """Convenience adapter mapping a public Hflash `Obs` dict into `build_obs_v2_step`.

    Strictly reads ONLY public instrument keys (ZERO `price`, ZERO `work_order`, ZERO privileged refs).
    Supports both unbatched `(C,)` / `(M,)` and batched `(B, C)` / `(B, M)` observations.
    """
    ref_t = obs["cv_value"]
    dev = torch.device(device) if device is not None else (
        ref_t.device if isinstance(ref_t, torch.Tensor) else torch.device("cpu")
    )

    def _as_t(val: Any, expected_2d: bool = True) -> torch.Tensor:
        t = val.to(device=dev) if isinstance(val, torch.Tensor) else torch.as_tensor(val, device=dev)
        if expected_2d and t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    cv_val = _as_t(obs["cv_value"])
    use_wp = (
        obs.get("mv_write_point_pos") is not None
        and obs.get("mv_write_point_lo") is not None
        and obs.get("mv_write_point_hi") is not None
        and obs.get("mv_write_point_slew_nom") is not None
    )
    mv_acc = _as_t(obs["mv_write_point_pos"] if use_wp else obs["mv_pos"])
    mv_lo = _as_t(obs["mv_write_point_lo"] if use_wp else obs["mv_lo"])
    mv_hi = _as_t(obs["mv_write_point_hi"] if use_wp else obs["mv_hi"])
    mv_slew_nom = _as_t(
        obs["mv_write_point_slew_nom"]
        if use_wp
        else (obs["mv_slew_nom"] if obs.get("mv_slew_nom") is not None else obs["mv_slew"])
    )
    mv_slew = _as_t(
        obs["mv_write_point_slew"]
        if (use_wp and obs.get("mv_write_point_slew") is not None)
        else (mv_slew_nom if use_wp else obs["mv_slew"])
    )
    mv_ach_raw = (
        obs.get("mv_write_point_achieved")
        if (use_wp and obs.get("mv_write_point_achieved") is not None)
        else obs.get("mv_achieved")
    )
    mv_ach_ok_raw = obs.get("mv_ach_known")
    if mv_ach_ok_raw is not None and obs.get("mv_ach_same_dim") is not None:
        mv_ach_ok = (_as_t(mv_ach_ok_raw) > 0.5).float() * (_as_t(obs["mv_ach_same_dim"]) > 0.5).float()
    elif mv_ach_ok_raw is not None:
        mv_ach_ok = _as_t(mv_ach_ok_raw)
    else:
        mv_ach_ok = None
    if mv_ach_ok is not None and obs.get("mv_actual_age") is not None:
        dt_val_raw = obs["dt"]
        dt_b = (
            dt_val_raw.to(device=dev, dtype=torch.float64)
            if isinstance(dt_val_raw, torch.Tensor)
            else torch.as_tensor(dt_val_raw, device=dev, dtype=torch.float64)
        )
        dt_b = dt_b.reshape(-1, 1) if dt_b.ndim >= 1 else dt_b.reshape(1, 1)
        mv_act_age = _as_t(obs["mv_actual_age"]).to(dtype=torch.float64)
        rb_age_s = (mv_act_age * dt_b) if str(units).lower() == "normalized" else mv_act_age
        rb_max_age_s = (DEFAULT_MAX_AGE_DT_MULT * dt_b).clamp_min(DEFAULT_MAX_AGE_MIN_S)
        mv_ach_ok = mv_ach_ok * (rb_age_s <= rb_max_age_s + 1e-9).to(dtype=mv_ach_ok.dtype)

    mv_auth_raw = obs.get("mv_issue_eligible")
    if mv_auth_raw is None:
        mv_auth_raw = obs.get("mv_write_auth")
    mv_conf_raw = obs.get("mv_confirmed")
    mv_ack_pending = None if mv_conf_raw is None else (1.0 - (_as_t(mv_conf_raw) > 0.5).float())

    cv_prio = obs.get("cv_priority")
    cv_zw = obs.get("cv_zone_weight")
    cv_is_zone = _as_t(obs["cv_is_zone"]) if obs.get("cv_is_zone") is not None else None
    if cv_prio is not None and cv_zw is not None and cv_is_zone is not None:
        p_t = _as_t(cv_prio).float()
        z_t = _as_t(cv_zw).float()
        cv_weight = torch.where((cv_is_zone > 0.5) & (z_t > 0.0), z_t, p_t)
    elif cv_prio is not None:
        cv_weight = _as_t(cv_prio)
    else:
        cv_weight = None

    dt_val = obs["dt"]
    dt_t = dt_val.to(device=dev) if isinstance(dt_val, torch.Tensor) else torch.as_tensor(dt_val, device=dev)

    cv_prev_raw = obs.get("cv_prev")
    cv_prev_tgt_raw = obs.get("cv_prev_target")
    mv_prev_raw = obs.get("mv_write_point_prev_pos") if use_wp else obs.get("mv_prev_pos")

    return build_obs_v2_step(
        cv_val=cv_val,
        cv_ref=_as_t(obs["cv_target"]),
        cv_lo=_as_t(obs["cv_lo"]),
        cv_hi=_as_t(obs["cv_hi"]),
        cv_tol=_as_t(obs["cv_tol"] if obs.get("cv_tol") is not None else obs["cv_band"]),
        cv_band=_as_t(obs["cv_band"]) if obs.get("cv_band") is not None else None,
        cv_ok=_as_t(obs["cv_known"]) if obs.get("cv_known") is not None else None,
        cv_age=_as_t(obs["cv_age"]) if obs.get("cv_age") is not None else None,
        cv_mask=_as_t(obs["cv_mask"]) if obs.get("cv_mask") is not None else None,
        is_zone=cv_is_zone,
        is_dv=_as_t(obs["cv_is_dv"]) if obs.get("cv_is_dv") is not None else None,
        cv_weight=cv_weight,
        lo_active=_as_t(obs["cv_lo_active"]) if obs.get("cv_lo_active") is not None else None,
        hi_active=_as_t(obs["cv_hi_active"]) if obs.get("cv_hi_active") is not None else None,
        mv_acc=mv_acc,
        mv_lo=mv_lo,
        mv_hi=mv_hi,
        mv_slew=mv_slew,
        mv_slew_nom=mv_slew_nom,
        mv_req=None if mv_req is None else _as_t(mv_req),
        mv_ach=None if mv_ach_raw is None else _as_t(mv_ach_raw),
        mv_ach_ok=mv_ach_ok,
        mv_sat=_as_t(obs["mv_sat"]) if obs.get("mv_sat") is not None else None,
        mv_auth=None if mv_auth_raw is None else _as_t(mv_auth_raw),
        mv_ack_pending=mv_ack_pending,
        mv_mask=_as_t(obs["mv_mask"]) if obs.get("mv_mask") is not None else None,
        mv_prev_acc=None if mv_prev_raw is None else _as_t(mv_prev_raw),
        cv_prev_val=None if cv_prev_raw is None else _as_t(cv_prev_raw),
        cv_prev_ref=None if cv_prev_tgt_raw is None else _as_t(cv_prev_tgt_raw),
        dt=dt_t,
        state=state,
        units=units,
    )


__all__ = [
    "OBS_CONTRACT_V2_VERSION",
    "CV_V2_FIELDS",
    "MV_V2_FIELDS",
    "F_CV_V2",
    "F_MV_V2",
    "F_PRIOR_V2",
    "CV_IDX",
    "MV_IDX",
    "symlog",
    "parse_bound_active_scalar",
    "parse_bound_active_state",
    "ObsV2State",
    "ObsV2Step",
    "init_obs_v2_state",
    "stack_obs_v2_steps",
    "slice_obs_v2_step",
    "build_obs_v2_step",
    "build_obs_v2_from_public_obs",
]
