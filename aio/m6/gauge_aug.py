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


def _align_k_slew(
    a: torch.Tensor,
    k_slew: torch.Tensor,
    *,
    mv_axis: Optional[int] = None,
) -> torch.Tensor:
    ks = k_slew.to(device=a.device, dtype=a.dtype)
    if a.ndim == 1 and ks.ndim == 2 and ks.shape[0] == 1:
        if mv_axis is not None:
            ax = int(mv_axis) + (1 if int(mv_axis) < 0 else 0)
            if ax != 0 or a.shape[0] != ks.shape[1]:
                raise ValueError(f"Invalid mv_axis={mv_axis} for 1D action shape {tuple(a.shape)} and M={ks.shape[1]}")
        return ks[0]
    if mv_axis is not None:
        ax = int(mv_axis)
        if ax < 0:
            ax += a.ndim
        if not (1 <= ax < a.ndim):
            raise ValueError(f"Invalid mv_axis={mv_axis} for action shape {tuple(a.shape)}")
        if a.shape[ax] != ks.shape[1]:
            raise ValueError(
                f"Action dim {ax} ({a.shape[ax]}) does not match k_slew M={ks.shape[1]} "
                f"for action shape {tuple(a.shape)}"
            )
        view_shape = [ks.shape[0]] + [1] * (a.ndim - 1)
        view_shape[ax] = ks.shape[1]
        return ks.reshape(view_shape)
    if a.ndim == 2:
        return ks
    if a.ndim == 3:
        if a.shape[1] == ks.shape[1]:
            return ks[:, :, None]  # (B, M, K), e.g., 5-step plan `a_o_plan` (including 12x5 where M == K == 5)
        if a.shape[2] == ks.shape[1]:
            return ks[:, None, :]  # (B, T, M)
        raise ValueError(f"Cannot align 3D action shape {tuple(a.shape)} with k_slew shape {tuple(ks.shape)}")
    if a.ndim == 4:
        return ks[:, None, :, None]  # (B, T, M, K)
    raise ValueError(f"Unsupported action rank {a.ndim} for k_slew shape {tuple(ks.shape)}")


def sim_action_to_gauge(
    a_sim: torch.Tensor,
    gauge: Optional[GaugeAugBatch],
    *,
    mv_axis: Optional[int] = None,
) -> torch.Tensor:
    """Convert action(s) in true simulator slew units into gauge `k_slew * mv_slew_nom` units."""
    if gauge is None:
        return a_sim
    return (a_sim / _align_k_slew(a_sim, gauge.k_slew, mv_axis=mv_axis)).clamp(-1.0, 1.0)


def gauge_action_to_sim(
    a_gauge: torch.Tensor,
    gauge: Optional[GaugeAugBatch],
    *,
    mv_axis: Optional[int] = None,
) -> torch.Tensor:
    """Convert action(s) in gauge `k_slew * mv_slew_nom` units back into true simulator units."""
    if gauge is None:
        return a_gauge
    return (a_gauge * _align_k_slew(a_gauge, gauge.k_slew, mv_axis=mv_axis)).clamp(-1.0, 1.0)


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
    outer_sp_scale: Optional[float] = None,
    outer_sp_offset: Optional[float] = None,
    outer_sp_mask: Optional[Any] = None,
) -> dict[str, Any]:
    """Apply an exact positive affine engineering-unit transform to a public `Obs` dict.

    Unit contract (matching `hflash.core.step._apply_phys_map_to_obs` and
    `hflash.wiring.compute_wired_public_obs_fields` in FP64/FP32):
      - CV engineering quantities (`cv_value`, `cv_prev`, `cv_target`, `cv_prev_target`,
        `cv_lo`, `cv_hi`, and scales `cv_band`, `cv_tol`) transform by `(cv_scale, cv_offset)`.
        Unknown/masked CV slots (`cv_known <= 0.5` or `cv_mask <= 0.5`) remain `0.0`.
      - Downstream actuator / valve quantities (`mv_pos`, `mv_prev_pos`, `mv_lo`, `mv_hi`,
        and scales `mv_slew`, `mv_slew_nom`, `mv_prev_slew_nom`) always transform by
        `(mv_scale, mv_offset)` on active MV slots (`mv_mask > 0.5`), remaining `0.0` where
        `mv_mask <= 0.5`.
      - Wired `outer_pi_sp` channels have upper-layer write-point coordinates (`mv_write_point_*`)
        and SP readbacks (`mv_achieved`/`mv_actual`/`mv_sp_readback`/`mv_prev_sp_readback` when
        known) expressed in inner-PV engineering units (`rb_off`/`rb_sc` in `_apply_phys_map_to_obs`),
        distinct from downstream valve units `(mv_off, mv_sc)`. Those outer-PI SP fields transform
        by `(outer_sp_scale, outer_sp_offset)`, which defaults to `(cv_scale, cv_offset)` so
        outer-PI setpoints remain unit-consistent with their inner PV; pass explicit
        `outer_sp_scale`/`outer_sp_offset` to override.
      - Direct actuator (`direct_actuator`), built-in SP (`built_in_sp`), `unknown`, and unwired
        MV readback/write-point fields transform by `(mv_scale, mv_offset)`.
      - Unknown `mv_achieved` / `mv_prev_achieved` / `mv_actual` slots (`*_known <= 0.5`) hold
        downstream valve fallback commands (`state.u` / `state.prev_u`) and therefore transform
        by `(mv_scale, mv_offset)` (preserving `mv_actual == mv_achieved` and fallback parity).
      - Unknown SP confirmation readback slots (`mv_sp_readback_known <= 0.5` or
        `mv_prev_sp_readback_known <= 0.5`) remain strictly `0.0` on `mv_sp_readback`,
        `mv_prev_sp_readback`, and `mv_write_point_sp_readback`.
      - `outer_sp_mask` (optional bool/float mask in public MV order) explicitly identifies
        `outer_pi_sp` channels; when omitted, outer-PI SP channels are inferred directly from
        public `Obs` semantics (`mv_ach_same_dim <= 0.5` with `mv_sp_readback_known > 0.5` /
        `mv_prev_sp_readback_known > 0.5`, visible `wiring_role_id == 2`, or uncertified
        readback-absent `outer_pi_sp` write-point boxes distinct from downstream valve boxes).
    """
    a_cv, b_cv = float(cv_scale), float(cv_offset)
    a_mv, b_mv = float(mv_scale), float(mv_offset)
    if not (math.isfinite(a_cv) and a_cv > 0.0 and math.isfinite(b_cv)):
        raise ValueError(f"Invalid CV affine unit transform ({cv_scale}, {cv_offset})")
    if not (math.isfinite(a_mv) and a_mv > 0.0 and math.isfinite(b_mv)):
        raise ValueError(f"Invalid MV affine unit transform ({mv_scale}, {mv_offset})")
    a_sp = a_cv if outer_sp_scale is None else float(outer_sp_scale)
    b_sp = b_cv if outer_sp_offset is None else float(outer_sp_offset)
    if not (math.isfinite(a_sp) and a_sp > 0.0 and math.isfinite(b_sp)):
        raise ValueError(f"Invalid outer-SP affine unit transform ({outer_sp_scale}, {outer_sp_offset})")

    out: dict[str, Any] = dict(obs)
    cm = obs["cv_mask"]
    known = obs["cv_known"] > 0.5

    def _to_bool(val: Any, ref: Any) -> Any:
        if isinstance(ref, torch.Tensor):
            t = val.to(device=ref.device) if isinstance(val, torch.Tensor) else torch.as_tensor(val, device=ref.device)
            return t if t.dtype == torch.bool else (t > 0.5)
        arr = np.asarray(val)
        return arr if arr.dtype == np.bool_ else (arr > 0.5)

    def _any_true(m: Any) -> bool:
        if isinstance(m, torch.Tensor):
            return bool(m.any().item())
        return bool(np.any(m))

    def _zeros_bool(ref: Any) -> Any:
        if isinstance(ref, torch.Tensor):
            return torch.zeros(ref.shape, device=ref.device, dtype=torch.bool)
        return np.zeros(np.asarray(ref).shape, dtype=bool)

    def _ones_bool(ref: Any) -> Any:
        if isinstance(ref, torch.Tensor):
            return torch.ones(ref.shape, device=ref.device, dtype=torch.bool)
        return np.ones(np.asarray(ref).shape, dtype=bool)

    def _role_is_outer(role_val: Any, ref: Any) -> Any:
        # `hflash.wiring.ROLE_OUTER_PI_SP == 2` (avoid hard hflash import inside gauge_aug)
        if isinstance(ref, torch.Tensor):
            t = role_val.to(device=ref.device) if isinstance(role_val, torch.Tensor) else torch.as_tensor(role_val, device=ref.device)
            return t.to(dtype=torch.long) == 2
        return np.asarray(role_val, dtype=np.int64) == 2

    def _any_wp_differs_from_mv(ref: Any) -> Any:
        pairs = (
            ("mv_write_point_pos", "mv_pos"),
            ("mv_write_point_lo", "mv_lo"),
            ("mv_write_point_hi", "mv_hi"),
        )
        if isinstance(ref, torch.Tensor):
            diff = torch.zeros(ref.shape, device=ref.device, dtype=torch.bool)
            for ka, kb in pairs:
                va, vb = obs.get(ka), obs.get(kb)
                if va is not None and vb is not None:
                    ta = va.to(device=ref.device, dtype=torch.float64) if isinstance(va, torch.Tensor) else torch.as_tensor(va, device=ref.device, dtype=torch.float64)
                    tb = vb.to(device=ref.device, dtype=torch.float64) if isinstance(vb, torch.Tensor) else torch.as_tensor(vb, device=ref.device, dtype=torch.float64)
                    tol = 1e-9 + 1e-7 * torch.maximum(ta.abs(), tb.abs())
                    diff = diff | ((ta - tb).abs() > tol)
            return diff
        diff_np = np.zeros(np.asarray(ref).shape, dtype=bool)
        for ka, kb in pairs:
            va, vb = obs.get(ka), obs.get(kb)
            if va is not None and vb is not None:
                aa = np.asarray(va, dtype=np.float64)
                ab = np.asarray(vb, dtype=np.float64)
                tol = 1e-9 + 1e-7 * np.maximum(np.abs(aa), np.abs(ab))
                diff_np = diff_np | (np.abs(aa - ab) > tol)
        return diff_np

    def _aff(
        x: Any,
        sc: float,
        off: float,
        mask: Any,
        *,
        use_alt: Any = None,
        sc_alt: float = 1.0,
        off_alt: float = 0.0,
        promote_f64: bool = False,
    ) -> Any:
        need_f64 = promote_f64 or (off != 0.0)
        if isinstance(x, torch.Tensor):
            dt_w = torch.float64 if (need_f64 and x.is_floating_point()) else x.dtype
            xw = x.to(dtype=dt_w)
            m = mask.to(device=x.device, dtype=dt_w) if isinstance(mask, torch.Tensor) else torch.as_tensor(mask, device=x.device, dtype=dt_w)
            base_v = xw * sc + off
            if use_alt is not None:
                alt_b = _to_bool(use_alt, xw)
                return torch.where(alt_b, xw * sc_alt + off_alt, base_v) * m
            return base_v * m
        arr = np.asarray(x, dtype=(np.float64 if need_f64 else None))
        m_np = np.asarray(mask, dtype=arr.dtype)
        base_v = arr * sc + off
        if use_alt is not None:
            alt_b = _to_bool(use_alt, arr)
            return np.where(alt_b, arr * sc_alt + off_alt, base_v).astype(arr.dtype, copy=False) * m_np
        return (base_v * m_np).astype(arr.dtype, copy=False)

    def _sc(
        x: Any,
        sc: float,
        mask: Any,
        *,
        use_alt: Any = None,
        sc_alt: float = 1.0,
        promote_f64: bool = False,
    ) -> Any:
        if isinstance(x, torch.Tensor):
            dt_w = torch.float64 if (promote_f64 and x.is_floating_point()) else x.dtype
            xw = x.to(dtype=dt_w)
            m = mask.to(device=x.device, dtype=dt_w) if isinstance(mask, torch.Tensor) else torch.as_tensor(mask, device=x.device, dtype=dt_w)
            if use_alt is not None:
                alt_b = _to_bool(use_alt, xw)
                return torch.where(alt_b, xw * sc_alt, xw * sc) * m
            return (xw * sc) * m
        arr = np.asarray(x, dtype=(np.float64 if promote_f64 else None))
        m_np = np.asarray(mask, dtype=arr.dtype)
        if use_alt is not None:
            alt_b = _to_bool(use_alt, arr)
            return np.where(alt_b, arr * sc_alt, arr * sc).astype(arr.dtype, copy=False) * m_np
        return ((arr * sc) * m_np).astype(arr.dtype, copy=False)

    def _aff_known(
        x: Any,
        sc: float,
        off: float,
        known_m: Any,
        mask: Any,
        *,
        use_alt: Any = None,
        sc_alt: float = 1.0,
        off_alt: float = 0.0,
        promote_f64: bool = False,
    ) -> Any:
        need_f64 = promote_f64 or (off != 0.0)
        if isinstance(x, torch.Tensor):
            dt_w = torch.float64 if (need_f64 and x.is_floating_point()) else x.dtype
            xw = x.to(dtype=dt_w)
            km = _to_bool(known_m, xw)
            m = mask.to(device=x.device, dtype=dt_w) if isinstance(mask, torch.Tensor) else torch.as_tensor(mask, device=x.device, dtype=dt_w)
            tr_v = xw * sc + off
            if use_alt is not None:
                alt_b = _to_bool(use_alt, xw)
                tr_v = torch.where(alt_b, xw * sc_alt + off_alt, tr_v)
            return torch.where(km, tr_v, torch.zeros_like(xw)) * m
        arr = np.asarray(x, dtype=(np.float64 if need_f64 else None))
        km_np = _to_bool(known_m, arr)
        m_np = np.asarray(mask, dtype=arr.dtype)
        tr_v = arr * sc + off
        if use_alt is not None:
            alt_b = _to_bool(use_alt, arr)
            tr_v = np.where(alt_b, arr * sc_alt + off_alt, tr_v)
        return np.where(km_np, tr_v, 0.0).astype(arr.dtype, copy=False) * m_np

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

    mv_changed = (a_mv != 1.0) or (b_mv != 0.0)
    sp_changed = (a_sp != 1.0) or (b_sp != 0.0)
    if mv_changed or sp_changed:
        mm = obs["mv_mask"]
        ref_mv = obs.get("mv_pos", mm)
        mm_b = _to_bool(mm, ref_mv)

        has_same_dim = obs.get("mv_ach_same_dim") is not None
        has_sp_known = obs.get("mv_sp_readback_known") is not None
        has_prev_sp_known = obs.get("mv_prev_sp_readback_known") is not None
        has_ach_known = obs.get("mv_ach_known") is not None
        has_prev_ach_known = obs.get("mv_prev_ach_known") is not None
        has_actual_known = obs.get("mv_actual_known") is not None
        has_role_id = obs.get("wiring_role_id") is not None

        sp_known_present_b = (_to_bool(obs["mv_sp_readback_known"], ref_mv) & mm_b) if has_sp_known else _zeros_bool(ref_mv)
        prev_sp_known_present_b = (
            (_to_bool(obs["mv_prev_sp_readback_known"], ref_mv) & mm_b) if has_prev_sp_known else _zeros_bool(ref_mv)
        )
        sp_mask_out = sp_known_present_b if has_sp_known else mm_b
        prev_sp_mask_out = prev_sp_known_present_b if has_prev_sp_known else mm_b

        outer_wp_b: Any = None
        outer_rb_curr_b: Any = None
        outer_rb_prev_b: Any = None
        outer_rb_actual_b: Any = None
        outer_sp_rb_curr_b: Any = None
        outer_sp_rb_prev_b: Any = None
        has_outer_wp = False
        has_outer_rb_curr = False
        has_outer_rb_prev = False
        has_outer_rb_actual = False
        has_outer_sp_curr = False
        has_outer_sp_prev = False

        if outer_sp_mask is not None or has_same_dim or has_role_id:
            same_dim_b = _to_bool(obs["mv_ach_same_dim"], ref_mv) if has_same_dim else _ones_bool(ref_mv)
            ach_known_b = (_to_bool(obs["mv_ach_known"], ref_mv) & mm_b) if has_ach_known else _zeros_bool(ref_mv)
            prev_ach_known_b = (_to_bool(obs["mv_prev_ach_known"], ref_mv) & mm_b) if has_prev_ach_known else _zeros_bool(ref_mv)
            actual_known_b = (_to_bool(obs["mv_actual_known"], ref_mv) & mm_b) if has_actual_known else ach_known_b

            if outer_sp_mask is not None:
                outer_wp_b = _to_bool(outer_sp_mask, ref_mv) & mm_b
                not_same_dim_b = ((~same_dim_b) & mm_b) if has_same_dim else outer_wp_b
                ach_k_eff = ach_known_b if has_ach_known else sp_known_present_b
                prev_ach_k_eff = prev_ach_known_b if has_prev_ach_known else prev_sp_known_present_b
                actual_k_eff = actual_known_b if (has_actual_known or has_ach_known) else sp_known_present_b
                outer_rb_curr_b = outer_wp_b & not_same_dim_b & ach_k_eff
                outer_rb_prev_b = outer_wp_b & not_same_dim_b & prev_ach_k_eff
                outer_rb_actual_b = outer_wp_b & not_same_dim_b & actual_k_eff
                outer_sp_rb_curr_b = outer_wp_b & sp_mask_out
                outer_sp_rb_prev_b = outer_wp_b & prev_sp_mask_out
            else:
                not_same_dim_b = ((~same_dim_b) & mm_b) if has_same_dim else _zeros_bool(ref_mv)
                # Exact public equivalence for `hflash.core.step._apply_phys_map_to_obs`:
                # `(role == outer_pi_sp) & (rb_src == sp_readback) & known <=> (mv_ach_same_dim <= 0.5) & (sp_rb_known > 0.5)`.
                outer_rb_curr_b = not_same_dim_b & sp_known_present_b
                outer_rb_prev_b = not_same_dim_b & prev_sp_known_present_b
                outer_rb_actual_b = (outer_rb_curr_b & actual_known_b) if has_actual_known else outer_rb_curr_b
                outer_sp_rb_curr_b = outer_rb_curr_b
                outer_sp_rb_prev_b = outer_rb_prev_b
                outer_wp_b = outer_rb_curr_b | outer_rb_prev_b
                if has_role_id:
                    outer_wp_b = outer_wp_b | (_role_is_outer(obs["wiring_role_id"], ref_mv) & mm_b)
                if has_same_dim and obs.get("mv_write_point_pos") is not None:
                    wp_prior_unk_b = (
                        (~_to_bool(obs["mv_write_point_prior_known"], ref_mv))
                        if obs.get("mv_write_point_prior_known") is not None
                        else _ones_bool(ref_mv)
                    )
                    wp_diff_b = _any_wp_differs_from_mv(ref_mv)
                    rb_known_any_b = ach_known_b | actual_known_b
                    outer_wp_b = outer_wp_b | (not_same_dim_b & (~rb_known_any_b) & wp_prior_unk_b & wp_diff_b)

            has_outer_wp = _any_true(outer_wp_b)
            has_outer_rb_curr = _any_true(outer_rb_curr_b)
            has_outer_rb_prev = _any_true(outer_rb_prev_b)
            has_outer_rb_actual = _any_true(outer_rb_actual_b)
            has_outer_sp_curr = _any_true(outer_sp_rb_curr_b)
            has_outer_sp_prev = _any_true(outer_sp_rb_prev_b)

        has_outer_any = (
            has_outer_wp
            or has_outer_rb_curr
            or has_outer_rb_prev
            or has_outer_rb_actual
            or has_outer_sp_curr
            or has_outer_sp_prev
        )
        if mv_changed or (has_outer_any and sp_changed):
            promote_mv_f64 = (b_mv != 0.0) or (has_outer_any and b_sp != 0.0)
            for k in ("mv_pos", "mv_prev_pos", "mv_lo", "mv_hi"):
                if obs.get(k) is not None:
                    out[k] = _aff(obs[k], a_mv, b_mv, mm, promote_f64=promote_mv_f64)
            for k in ("mv_slew", "mv_slew_nom", "mv_prev_slew_nom"):
                if obs.get(k) is not None:
                    out[k] = _sc(obs[k], a_mv, mm, promote_f64=promote_mv_f64)

            if obs.get("mv_achieved") is not None:
                out["mv_achieved"] = _aff(
                    obs["mv_achieved"],
                    a_mv,
                    b_mv,
                    mm,
                    use_alt=(outer_rb_curr_b if has_outer_rb_curr else None),
                    sc_alt=a_sp,
                    off_alt=b_sp,
                    promote_f64=promote_mv_f64,
                )
            if obs.get("mv_prev_achieved") is not None:
                out["mv_prev_achieved"] = _aff(
                    obs["mv_prev_achieved"],
                    a_mv,
                    b_mv,
                    mm,
                    use_alt=(outer_rb_prev_b if has_outer_rb_prev else None),
                    sc_alt=a_sp,
                    off_alt=b_sp,
                    promote_f64=promote_mv_f64,
                )
            if obs.get("mv_actual") is not None:
                out["mv_actual"] = _aff(
                    obs["mv_actual"],
                    a_mv,
                    b_mv,
                    mm,
                    use_alt=(outer_rb_actual_b if has_outer_rb_actual else None),
                    sc_alt=a_sp,
                    off_alt=b_sp,
                    promote_f64=promote_mv_f64,
                )
            if obs.get("mv_sp_readback") is not None:
                out["mv_sp_readback"] = _aff_known(
                    obs["mv_sp_readback"],
                    a_mv,
                    b_mv,
                    sp_mask_out,
                    mm,
                    use_alt=(outer_sp_rb_curr_b if has_outer_sp_curr else None),
                    sc_alt=a_sp,
                    off_alt=b_sp,
                    promote_f64=promote_mv_f64,
                )
            if obs.get("mv_prev_sp_readback") is not None:
                out["mv_prev_sp_readback"] = _aff_known(
                    obs["mv_prev_sp_readback"],
                    a_mv,
                    b_mv,
                    prev_sp_mask_out,
                    mm,
                    use_alt=(outer_sp_rb_prev_b if has_outer_sp_prev else None),
                    sc_alt=a_sp,
                    off_alt=b_sp,
                    promote_f64=promote_mv_f64,
                )

            wp_alt = outer_wp_b if has_outer_wp else None
            for k in (
                "mv_write_point_pos",
                "mv_write_point_prev_pos",
                "mv_write_point_lo",
                "mv_write_point_hi",
                "mv_write_point_achieved",
                "mv_write_point_prev_achieved",
            ):
                if obs.get(k) is not None:
                    out[k] = _aff(
                        obs[k],
                        a_mv,
                        b_mv,
                        mm,
                        use_alt=wp_alt,
                        sc_alt=a_sp,
                        off_alt=b_sp,
                        promote_f64=promote_mv_f64,
                    )
            for k in ("mv_write_point_slew", "mv_write_point_slew_nom"):
                if obs.get(k) is not None:
                    out[k] = _sc(
                        obs[k],
                        a_mv,
                        mm,
                        use_alt=wp_alt,
                        sc_alt=a_sp,
                        promote_f64=promote_mv_f64,
                    )
            if obs.get("mv_write_point_sp_readback") is not None:
                out["mv_write_point_sp_readback"] = _aff_known(
                    obs["mv_write_point_sp_readback"],
                    a_mv,
                    b_mv,
                    sp_mask_out,
                    mm,
                    use_alt=wp_alt,
                    sc_alt=a_sp,
                    off_alt=b_sp,
                    promote_f64=promote_mv_f64,
                )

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
