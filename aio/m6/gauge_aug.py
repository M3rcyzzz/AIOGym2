"""Training-time representation-invariance gauge augmentation for AIO M.6 (`#591 #104`).

Teaches a single pure-neural policy (with ZERO new deploy knobs) to separate:
  1. Site-configuration / coordinate-gauge changes on the SAME physical plant:
       - Transform A (CV side): display-span scaling `cv_band' = k_band * cv_band`
         (`k_band in [0.4, 5.0]`) keeping physical `cv_tol`, bounds, target, and PV identical.
       - Transform B (MV side): miscalibrated nominal slew ruler `mv_slew_nom' = k_slew * mv_slew_nom`
         (`k_slew in [0.20, 6.0]`) keeping real physical `[mv_lo, mv_hi]`, true physical actuator
         rate limits, plant dynamics, and actual physical moves `du_phys` identical.
  2. Real physical plant changes revealed through command vs achieved readback history.

Exact physical-equivalence rules:
  - In `hflash` and `aio.control/v1` (`AIOM6ControlV1Session`), `mv_slew` is the site-announced
    geometric box travel `min(mv_slew_nom, max(0, mv_hi - mv_lo))`, while real physical actuation
    remains governed by the unperturbed simulator (`batch.c['slew']`, limits, lag, and faults).
  - Under `mv_slew_nom' = k_slew * mv_slew_nom`:
      * Equivalent gauge target action:  `a_gauge = clip(a_sim / k_slew, -1, 1)`
      * Equivalent simulator action:     `a_sim   = clip(a_gauge * k_slew, -1, 1)`
      * Physical move consistency:       `a_gauge * mv_slew_nom' == (a_gauge * k_slew) * mv_slew_nom`
      * Honest `act_slip`: when a student commands `a_gauge` exceeding the real physical rate cap
        (`|a_gauge * k_slew| > 1`), `prev_act` retains the student's issued `a_gauge` while
        `du_slew_can = (u - prev_u) / mv_slew_nom'` reflects the real capped travel!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch

DEFAULT_GAUGE_AUG_PROB: float = 0.35
DEFAULT_CV_BAND_SCALE_RANGE: tuple[float, float] = (0.4, 5.0)
DEFAULT_MV_SLEW_SCALE_RANGE: tuple[float, float] = (0.20, 6.0)


@dataclass(frozen=True)
class GaugeAugBatch:
    """Per-episode gauge scaling factors `(k_band, k_slew)` with identity `1.0` on unaugmented rows."""

    active_u: torch.Tensor  # (B,) bool
    k_band: torch.Tensor    # (B, C) float32 > 0
    k_slew: torch.Tensor    # (B, M) float32 > 0

    def select_units(self, idx: torch.Tensor) -> "GaugeAugBatch":
        ix = idx.to(device=self.active_u.device, dtype=torch.long)
        return GaugeAugBatch(
            active_u=self.active_u.index_select(0, ix),
            k_band=self.k_band.index_select(0, ix),
            k_slew=self.k_slew.index_select(0, ix),
        )

    def repeat_interleave(self, repeats: int) -> "GaugeAugBatch":
        r = int(repeats)
        return GaugeAugBatch(
            active_u=self.active_u.repeat_interleave(r, dim=0),
            k_band=self.k_band.repeat_interleave(r, dim=0),
            k_slew=self.k_slew.repeat_interleave(r, dim=0),
        )


def make_constant_gauge(
    batch_size: int,
    n_cv: int,
    n_mv: int,
    *,
    k_band: float = 1.0,
    k_slew: float = 1.0,
    device: Union[str, torch.device] = "cpu",
) -> GaugeAugBatch:
    """Construct a deterministic constant `(k_band, k_slew)` gauge batch (for diagnostics & tests)."""
    kb = float(k_band)
    ks = float(k_slew)
    if not (math.isfinite(kb) and kb > 0.0):
        raise ValueError(f"k_band must be finite and > 0, got {k_band}")
    if not (math.isfinite(ks) and ks > 0.0):
        raise ValueError(f"k_slew must be finite and > 0, got {k_slew}")
    dev = torch.device(device)
    is_act = (kb != 1.0) or (ks != 1.0)
    return GaugeAugBatch(
        active_u=torch.full((int(batch_size),), is_act, device=dev, dtype=torch.bool),
        k_band=torch.full((int(batch_size), int(n_cv)), kb, device=dev, dtype=torch.float32),
        k_slew=torch.full((int(batch_size), int(n_mv)), ks, device=dev, dtype=torch.float32),
    )


def sample_gauge_aug(
    batch_size: int,
    n_cv: int,
    n_mv: int,
    *,
    prob: float = DEFAULT_GAUGE_AUG_PROB,
    band_range: tuple[float, float] = DEFAULT_CV_BAND_SCALE_RANGE,
    slew_range: tuple[float, float] = DEFAULT_MV_SLEW_SCALE_RANGE,
    seed: int = 0,
    device: Union[str, torch.device] = "cpu",
) -> Optional[GaugeAugBatch]:
    """Sample per-episode log-uniform `(k_band, k_slew)` gauge factors on a dedicated CPU RNG.

    Returns `None` immediately when `prob <= 0.0` or no unit in the batch is selected.
    """
    p = float(prob)
    if p <= 0.0 or int(batch_size) <= 0:
        return None
    b_lo, b_hi = float(band_range[0]), float(band_range[1])
    s_lo, s_hi = float(slew_range[0]), float(slew_range[1])
    if not (0.0 < b_lo <= b_hi and math.isfinite(b_hi)):
        raise ValueError(f"Invalid band_range={band_range!r}")
    if not (0.0 < s_lo <= s_hi and math.isfinite(s_hi)):
        raise ValueError(f"Invalid slew_range={slew_range!r}")

    B, C, M = int(batch_size), int(n_cv), int(n_mv)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    active = torch.ones(B, dtype=torch.bool) if p >= 1.0 else (torch.rand(B, generator=gen) < p)
    if not bool(active.any().item()):
        return None

    log_b = math.log(b_lo) + (math.log(b_hi) - math.log(b_lo)) * torch.rand((B, C), generator=gen, dtype=torch.float32)
    log_s = math.log(s_lo) + (math.log(s_hi) - math.log(s_lo)) * torch.rand((B, M), generator=gen, dtype=torch.float32)
    k_band = torch.where(active[:, None], torch.exp(log_b), torch.ones((B, C), dtype=torch.float32))
    k_slew = torch.where(active[:, None], torch.exp(log_s), torch.ones((B, M), dtype=torch.float32))
    dev = torch.device(device)
    return GaugeAugBatch(active_u=active.to(dev), k_band=k_band.to(dev), k_slew=k_slew.to(dev))


def _scale_like(val: Any, factor: torch.Tensor, *, invert: bool = False) -> Any:
    if isinstance(val, torch.Tensor):
        f = factor.to(device=val.device, dtype=val.dtype)
        if val.ndim == 1 and f.ndim == 2 and f.shape[0] == 1:
            f = f[0]
        return (val / f) if invert else (val * f)
    arr = np.asarray(val)
    f_np = factor.detach().cpu().numpy().astype(arr.dtype, copy=False)
    if arr.ndim == 1 and f_np.ndim == 2 and f_np.shape[0] == 1:
        f_np = f_np[0]
    return (arr / f_np) if invert else (arr * f_np)


def _min_with_width(slew_nom_new: Any, lo: Any, hi: Any) -> Any:
    if isinstance(slew_nom_new, torch.Tensor):
        lo_t = lo.to(device=slew_nom_new.device, dtype=slew_nom_new.dtype) if isinstance(lo, torch.Tensor) else torch.as_tensor(lo, device=slew_nom_new.device, dtype=slew_nom_new.dtype)
        hi_t = hi.to(device=slew_nom_new.device, dtype=slew_nom_new.dtype) if isinstance(hi, torch.Tensor) else torch.as_tensor(hi, device=slew_nom_new.device, dtype=slew_nom_new.dtype)
        return torch.minimum(slew_nom_new, (hi_t - lo_t).clamp_min(0.0))
    width = np.maximum(np.asarray(hi) - np.asarray(lo), 0.0)
    return np.minimum(np.asarray(slew_nom_new), width).astype(np.asarray(slew_nom_new).dtype, copy=False)


def apply_gauge_to_obs(obs: Mapping[str, Any], gauge: Optional[GaugeAugBatch]) -> Mapping[str, Any]:
    """Apply Transform A (`cv_band`) and Transform B (`mv_slew_nom` gauge) to a public `Obs` dict.

    Returns `obs` unchanged (zero copy) when `gauge is None`.
    Leaves physical CV values/targets/bounds/tolerances and physical MV positions/limits/achieved
    readback 100% untouched.
    """
    if gauge is None:
        return obs
    out: dict[str, Any] = dict(obs)

    # Transform A: Engineering display-span scaling on `cv_band` only (`cv_tol` & bounds unchanged).
    if obs.get("cv_band") is not None:
        out["cv_band"] = _scale_like(obs["cv_band"], gauge.k_band)

    # Transform B: Miscalibrated nominal slew ruler on MV side (`mv_pos/lo/hi/achieved` unchanged).
    if obs.get("mv_slew_nom") is not None:
        new_nom = _scale_like(obs["mv_slew_nom"], gauge.k_slew)
        out["mv_slew_nom"] = new_nom
        if obs.get("mv_slew") is not None and obs.get("mv_lo") is not None and obs.get("mv_hi") is not None:
            out["mv_slew"] = _min_with_width(new_nom, obs["mv_lo"], obs["mv_hi"])
    elif obs.get("mv_slew") is not None:
        new_sl = _scale_like(obs["mv_slew"], gauge.k_slew)
        if obs.get("mv_lo") is not None and obs.get("mv_hi") is not None:
            out["mv_slew"] = _min_with_width(new_sl, obs["mv_lo"], obs["mv_hi"])
        else:
            out["mv_slew"] = new_sl

    if obs.get("mv_prev_slew_nom") is not None:
        out["mv_prev_slew_nom"] = _scale_like(obs["mv_prev_slew_nom"], gauge.k_slew)

    if obs.get("mv_write_point_slew_nom") is not None:
        new_wp_nom = _scale_like(obs["mv_write_point_slew_nom"], gauge.k_slew)
        out["mv_write_point_slew_nom"] = new_wp_nom
        if (
            obs.get("mv_write_point_slew") is not None
            and obs.get("mv_write_point_lo") is not None
            and obs.get("mv_write_point_hi") is not None
        ):
            out["mv_write_point_slew"] = _min_with_width(
                new_wp_nom, obs["mv_write_point_lo"], obs["mv_write_point_hi"]
            )

    if obs.get("mv_du_cmd") is not None:
        out["mv_du_cmd"] = _scale_like(obs["mv_du_cmd"], gauge.k_slew, invert=True)
    if obs.get("mv_du_real") is not None:
        out["mv_du_real"] = _scale_like(obs["mv_du_real"], gauge.k_slew, invert=True)

    return out


def _align_k_slew(a: torch.Tensor, k_slew: torch.Tensor) -> torch.Tensor:
    ks = k_slew.to(device=a.device, dtype=a.dtype)
    if a.ndim == 1 and ks.ndim == 2 and ks.shape[0] == 1:
        return ks[0]
    if a.ndim == 2:
        return ks
    if a.ndim == 3:
        if a.shape[1] == ks.shape[1] and a.shape[2] != ks.shape[1]:
            return ks[:, :, None]  # (B, M, K), e.g., 5-step plan `a_o_plan`
        return ks[:, None, :]      # (B, T, M)
    if a.ndim == 4:
        return ks[:, None, :, None]  # (B, T, M, K)
    raise ValueError(f"Unsupported action rank {a.ndim} for k_slew shape {tuple(ks.shape)}")


def sim_action_to_gauge(a_sim: torch.Tensor, gauge: Optional[GaugeAugBatch]) -> torch.Tensor:
    """Convert action(s) in true simulator slew units into gauge `k_slew * mv_slew_nom` units."""
    if gauge is None:
        return a_sim
    return (a_sim / _align_k_slew(a_sim, gauge.k_slew)).clamp(-1.0, 1.0)


def gauge_action_to_sim(a_gauge: torch.Tensor, gauge: Optional[GaugeAugBatch]) -> torch.Tensor:
    """Convert action(s) in gauge `k_slew * mv_slew_nom` units back into true simulator units."""
    if gauge is None:
        return a_gauge
    return (a_gauge * _align_k_slew(a_gauge, gauge.k_slew)).clamp(-1.0, 1.0)


def scale_sr_targets_for_gauge(
    keff: torch.Tensor,
    sprof: torch.Tensor,
    gauge: Optional[GaugeAugBatch],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale step-response aux targets `(keff, sprof)` to declared action units `k_slew * mv_slew_nom`."""
    if gauge is None:
        return keff, sprof
    ks_k = gauge.k_slew.to(device=keff.device, dtype=keff.dtype)[:, None, :]
    ks_s = gauge.k_slew.to(device=sprof.device, dtype=sprof.dtype)[:, None, :, None]
    return (keff * ks_k).clamp(-150.0, 150.0), (sprof * ks_s).clamp(-150.0, 150.0)


def resolve_student_prev_act_gauge(
    exec_sim: torch.Tensor,
    a_stu_gauge: Optional[torch.Tensor],
    is_stu_u: torch.Tensor,
    alive_pre: torch.Tensor,
    gauge: Optional[GaugeAugBatch],
    *,
    use_direct_student_cmd: bool = True,
) -> torch.Tensor:
    """Resolve `obs_tr.prev_act` in gauge units so student-issued over-commands show honest `act_slip`."""
    if gauge is None:
        return exec_sim
    prev_from_sim = sim_action_to_gauge(exec_sim, gauge)
    if (not use_direct_student_cmd) or a_stu_gauge is None:
        return prev_from_sim
    stu_cmd = a_stu_gauge.to(device=exec_sim.device, dtype=exec_sim.dtype) * alive_pre[:, None].to(exec_sim.dtype)
    return torch.where(is_stu_u[:, None], stu_cmd, prev_from_sim)


def apply_affine_unit_transform(
    obs: Mapping[str, Any],
    *,
    cv_scale: float = 1.8,
    cv_offset: float = 273.15,
    mv_scale: float = 1.0,
    mv_offset: float = 0.0,
) -> dict[str, Any]:
    """Apply an exact positive affine engineering-unit transform (`y' = a*y + b`, `u' = c*u + d`) to `Obs`.

    Preserves `0.0` on masked/unknown slots (`cv_known <= 0.5` or `mask <= 0.5`), matching
    `hflash.core.step._apply_phys_map_to_obs` semantics in FP64/FP32.
    """
    a_cv, b_cv = float(cv_scale), float(cv_offset)
    a_mv, b_mv = float(mv_scale), float(mv_offset)
    if not (math.isfinite(a_cv) and a_cv > 0.0 and math.isfinite(b_cv)):
        raise ValueError(f"Invalid CV affine unit transform ({cv_scale}, {cv_offset})")
    if not (math.isfinite(a_mv) and a_mv > 0.0 and math.isfinite(b_mv)):
        raise ValueError(f"Invalid MV affine unit transform ({mv_scale}, {mv_offset})")

    out: dict[str, Any] = dict(obs)
    cm = obs["cv_mask"]
    known = obs["cv_known"] > 0.5

    def _aff(x: Any, sc: float, off: float, mask: Any) -> Any:
        if isinstance(x, torch.Tensor):
            dt_w = torch.float64 if (off != 0.0 and x.is_floating_point()) else x.dtype
            xw = x.to(dtype=dt_w)
            m = mask.to(device=x.device, dtype=dt_w)
            return (xw * sc + off) * m
        arr = np.asarray(x, dtype=(np.float64 if off != 0.0 else None))
        return (arr * sc + off) * np.asarray(mask, dtype=arr.dtype)

    def _sc(x: Any, sc: float, mask: Any, *, promote_f64: bool = False) -> Any:
        if isinstance(x, torch.Tensor):
            dt_w = torch.float64 if (promote_f64 and x.is_floating_point()) else x.dtype
            m = mask.to(device=x.device, dtype=dt_w)
            return (x.to(dtype=dt_w) * sc) * m
        arr = np.asarray(x, dtype=(np.float64 if promote_f64 else None))
        return (arr * sc) * np.asarray(mask, dtype=arr.dtype)

    def _aff_known(x: Any, sc: float, off: float, known_m: Any, mask: Any) -> Any:
        if isinstance(x, torch.Tensor):
            dt_w = torch.float64 if (off != 0.0 and x.is_floating_point()) else x.dtype
            xw = x.to(dtype=dt_w)
            km = known_m.to(device=x.device, dtype=torch.bool)
            m = mask.to(device=x.device, dtype=dt_w)
            return torch.where(km, xw * sc + off, torch.zeros_like(xw)) * m
        arr = np.asarray(x, dtype=(np.float64 if off != 0.0 else None))
        return np.where(np.asarray(known_m), arr * sc + off, 0.0).astype(arr.dtype, copy=False) * np.asarray(mask, dtype=arr.dtype)

    if a_cv != 1.0 or b_cv != 0.0:
        for k in ("cv_value", "cv_prev"):
            if obs.get(k) is not None:
                out[k] = _aff_known(obs[k], a_cv, b_cv, known, cm)
        for k in ("cv_target", "cv_prev_target", "cv_lo", "cv_hi"):
            if obs.get(k) is not None:
                out[k] = _aff(obs[k], a_cv, b_cv, cm)
        for k in ("cv_band", "cv_tol"):
            if obs.get(k) is not None:
                out[k] = _sc(obs[k], a_cv, cm, promote_f64=(b_cv != 0.0))

    if a_mv != 1.0 or b_mv != 0.0:
        mm = obs["mv_mask"]
        for k in (
            "mv_pos", "mv_prev_pos", "mv_lo", "mv_hi", "mv_achieved", "mv_prev_achieved",
            "mv_write_point_pos", "mv_write_point_prev_pos", "mv_write_point_lo", "mv_write_point_hi",
            "mv_write_point_achieved", "mv_write_point_prev_achieved",
        ):
            if obs.get(k) is not None:
                out[k] = _aff(obs[k], a_mv, b_mv, mm)
        for k in (
            "mv_slew", "mv_slew_nom", "mv_prev_slew_nom",
            "mv_write_point_slew", "mv_write_point_slew_nom",
        ):
            if obs.get(k) is not None:
                out[k] = _sc(obs[k], a_mv, mm, promote_f64=(b_mv != 0.0))

    return out


__all__ = [
    "DEFAULT_CV_BAND_SCALE_RANGE",
    "DEFAULT_GAUGE_AUG_PROB",
    "DEFAULT_MV_SLEW_SCALE_RANGE",
    "GaugeAugBatch",
    "apply_affine_unit_transform",
    "apply_gauge_to_obs",
    "gauge_action_to_sim",
    "make_constant_gauge",
    "resolve_student_prev_act_gauge",
    "sample_gauge_aug",
    "scale_sr_targets_for_gauge",
    "sim_action_to_gauge",
]
