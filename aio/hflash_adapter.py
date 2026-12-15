"""Downstream AIOGym2 adapter for hflash (`obs_to_aio_packet`, `physics_state_to_priv_features`,
`HflashPolicyAdapter`, and `hflash.bench` plugin factories `policy` & `packet`).

Keeps `hflash` 100% free of `aio` imports while allowing any `aio.net.AIO`, `aio.seqnet.SeqAIO`,
or `aio.net.PrivCritic` model (and any released checkpoint) to train directly on `hflash` batches
and evaluate on `AIOGym-Bench H5` via:

    python -m hflash.bench eval --suite synth-12x5 --ctl aio.hflash_adapter:policy --arg <ckpt>
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

import hflash
from aio import interface as IF
from aio import net as N
from aio.frame import canonical
from hflash.core.types import ProcessBatch, SimState
from hflash.protocol.obs import Obs, PublicSpec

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


def _select_aio_shape(ncv: int, nmv: int) -> tuple[int, int]:
    """Return `(ncv, nmv)` if already in `aio.interface.SHAPES`, else smallest enclosing shape."""
    for s_ncv, s_nmv in IF.SHAPES:
        if ncv == s_ncv and nmv == s_nmv:
            return s_ncv, s_nmv
    for s_ncv, s_nmv in IF.SHAPES:
        if ncv <= s_ncv and nmv <= s_nmv:
            return s_ncv, s_nmv
    raise ValueError(
        f"hflash observation shape ({ncv}, {nmv}) exceeds maximum aio.interface.SHAPES {IF.SHAPES[-1]}"
    )


def _as_tensor(val: Any, *, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        if device is not None or (dtype is not None and val.is_floating_point()):
            return val.to(device=device if device is not None else val.device, dtype=dtype if (dtype is not None and val.is_floating_point()) else val.dtype)
        return val
    t = torch.as_tensor(np.asarray(val), dtype=dtype or torch.float32)
    return t.to(device=device) if device is not None else t


def _invert_perm(perm: torch.Tensor) -> torch.Tensor:
    """Invert a 1D `(K,)` or batched `(B, K)` permutation tensor."""
    if perm.ndim == 1:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
        return inv
    inv = torch.empty_like(perm)
    ar = torch.arange(perm.shape[-1], device=perm.device, dtype=perm.dtype).expand_as(perm)
    inv.scatter_(-1, perm, ar)
    return inv


def _unpermute_obs_to_canonical(
    obs: Mapping[str, torch.Tensor],
    row_perm: Optional[torch.Tensor],
    mv_perm: Optional[torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Map a public permuted `Obs` back into canonical plant channel order (differentiable)."""
    out = dict(obs)
    if row_perm is not None:
        inv_r = _invert_perm(row_perm.to(obs["cv_value"].device, torch.long))
        for key in _CV_1D_KEYS:
            if key not in out:
                continue
            x = out[key]
            out[key] = x.index_select(-1, inv_r) if inv_r.ndim == 1 else torch.gather(x, -1, inv_r)
        p = out["pairing"]
        if inv_r.ndim == 1:
            out["pairing"] = p.index_select(-2, inv_r)
        else:
            out["pairing"] = torch.gather(p, -2, inv_r.unsqueeze(-1).expand(-1, -1, p.shape[-1]))
    if mv_perm is not None:
        inv_m = _invert_perm(mv_perm.to(obs["mv_pos"].device, torch.long))
        for key in _MV_1D_KEYS:
            x = out[key]
            out[key] = x.index_select(-1, inv_m) if inv_m.ndim == 1 else torch.gather(x, -1, inv_m)
        p = out["pairing"]
        if inv_m.ndim == 1:
            out["pairing"] = p.index_select(-1, inv_m)
        else:
            out["pairing"] = torch.gather(p, -1, inv_m.unsqueeze(-2).expand(-1, p.shape[-2], -1))
    return out


# ==============================================================================
# 1. Differentiable Obs -> aio/interface.py flat packet conversion
# ==============================================================================
def obs_to_aio_packet(
    obs: Mapping[str, Any],
    *,
    units: Optional[Literal["normalized", "physical"]] = None,
    pad_to_aio_shape: bool = True,
    target_shape: Optional[tuple[int, int]] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Losslessly convert a semantic `hflash` `Obs` (`normalized` or `physical`) to an
    `aio.interface` flat packet tensor (`12x5` -> 234, `24x10` -> 588, `48x20` -> 1656).

    Pure PyTorch tensor operations — preserves full autograd gradients when `obs` contains
    differentiable PyTorch tensors. Supports unbatched `(ncv,)`, batched `(B, ncv)`, and
    sequence `(B, T, ncv)` observations.
    """
    ref = obs["cv_value"]
    dev = torch.device(device) if device is not None else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu"))
    dt = dtype if dtype is not None else (ref.dtype if isinstance(ref, torch.Tensor) and ref.is_floating_point() else torch.float32)

    g = lambda k: _as_tensor(obs[k], device=dev, dtype=dt)  # noqa: E731

    cv_value = g("cv_value")
    cv_prev = g("cv_prev")
    cv_target = g("cv_target")
    cv_prev_target = g("cv_prev_target")
    cv_lo = g("cv_lo")
    cv_hi = g("cv_hi")
    cv_band = g("cv_band")
    cv_mask = g("cv_mask")
    cv_is_tracked = g("cv_is_tracked")
    cv_is_dv = g("cv_is_dv")
    cv_known = g("cv_known")
    cv_age = g("cv_age")
    cv_priority = g("cv_priority")

    mv_pos = g("mv_pos")
    mv_prev_pos = g("mv_prev_pos")
    mv_lo = g("mv_lo")
    mv_hi = g("mv_hi")
    mv_slew = g("mv_slew")
    mv_mask = g("mv_mask")
    pairing = g("pairing")
    gain_sign = g("gain_sign")
    dt_obs = g("dt")

    lead_shape = cv_value.shape[:-1]
    ncv = int(cv_value.shape[-1])
    nmv = int(mv_pos.shape[-1])

    # Broadcast dt to match leading dimensions of cv_value (..., 1) -> (..., ncv)
    dt_b = dt_obs
    while dt_b.ndim < cv_value.ndim - 1:
        dt_b = dt_b.unsqueeze(-1)
    if dt_b.ndim == cv_value.ndim - 1:
        dt_b = dt_b.unsqueeze(-1)
    dt_cv = dt_b.expand_as(cv_value)

    if units is None:
        with torch.no_grad():
            mv_act = mv_mask > 0.5
            cv_act = cv_mask > 0.5
            mv_norm = (
                True
                if not bool(mv_act.any())
                else bool((((mv_lo + 1.0).abs() <= 1e-4) & ((mv_hi - 1.0).abs() <= 1e-4))[mv_act].all())
            )
            cv_norm = (
                True
                if not bool(cv_act.any())
                else bool((((cv_band - 1.0).abs() <= 1e-4) & (cv_target.abs() <= 1e-4))[cv_act].all())
            )
            is_norm = mv_norm and cv_norm
    elif units == "normalized":
        is_norm = True
    elif units == "physical":
        is_norm = False
    else:
        raise ValueError(f"units must be None, 'normalized', or 'physical', got {units!r}")

    safe_band = cv_band.clamp_min(1e-12)
    known_bool = cv_known > 0.5
    zero_cv = torch.zeros_like(cv_value)
    one_cv = torch.ones_like(cv_value)

    # CV features (CF = 12) matching aio/sim/core.py:observe & aio/interface.py:encode
    cv_err = torch.where(known_bool, (cv_value - cv_target) / safe_band, zero_cv)
    cv_dy = torch.where(known_bool, (cv_value - cv_prev) / safe_band, zero_cv)
    cv_lo_rel = (cv_lo - cv_target) / safe_band
    cv_hi_rel = (cv_hi - cv_target) / safe_band
    cv_driven = 1.0 - cv_is_dv
    cv_kn_f = torch.where(known_bool, one_cv, zero_cv)
    age_steps = cv_age if is_norm else (cv_age / dt_cv.clamp_min(1e-9))
    cv_log_age = torch.where(age_steps > 0.0, torch.log1p(age_steps.clamp_min(0.0)), zero_cv)
    cv_log_dt = torch.log1p(dt_cv.clamp_min(0.0)) / 10.0
    cv_dtgt = (cv_target - cv_prev_target) / safe_band

    cv = (
        torch.stack(
            (
                cv_err,
                cv_dy,
                cv_lo_rel,
                cv_hi_rel,
                cv_driven,
                cv_priority,
                cv_is_tracked,
                cv_kn_f,
                cv_log_age,
                cv_log_dt,
                cv_dtgt,
                one_cv,
            ),
            dim=-1,
        )
        * cv_mask[..., None]
    )

    # MV features (MF = 6) matching aio/sim/core.py:observe & aio/interface.py:encode
    span = (mv_hi - mv_lo).clamp_min(1e-9)
    mv_0 = 2.0 * (mv_pos - mv_lo) / span - 1.0
    mv_1 = 2.0 * (mv_pos - mv_prev_pos) / span
    mv_2 = 2.0 * torch.minimum(mv_slew, span) / span
    mv_3 = -torch.ones_like(mv_pos)
    mv_4 = gain_sign
    mv_5 = torch.ones_like(mv_pos)
    mv = torch.stack((mv_0, mv_1, mv_2, mv_3, mv_4, mv_5), dim=-1) * mv_mask[..., None]

    links = pairing * cv_mask[..., :, None] * mv_mask[..., None, :]

    if target_shape is not None:
        t_ncv, t_nmv = int(target_shape[0]), int(target_shape[1])
        if ncv > t_ncv or nmv > t_nmv:
            raise ValueError(f"Obs shape {(ncv, nmv)} exceeds requested target_shape {(t_ncv, t_nmv)}")
    elif pad_to_aio_shape:
        t_ncv, t_nmv = _select_aio_shape(ncv, nmv)
    else:
        t_ncv, t_nmv = ncv, nmv

    if t_ncv != ncv or t_nmv != nmv:
        pad_c = t_ncv - ncv
        pad_m = t_nmv - nmv
        if pad_c > 0:
            cv = F.pad(cv, (0, 0, 0, pad_c))
        if pad_m > 0:
            mv = F.pad(mv, (0, 0, 0, pad_m))
        links = F.pad(links, (0, pad_m, 0, pad_c))

    return torch.cat(
        (
            cv.reshape(*lead_shape, t_ncv * IF.CF),
            mv.reshape(*lead_shape, t_nmv * IF.MF),
            links.reshape(*lead_shape, t_ncv * t_nmv),
        ),
        dim=-1,
    )


# ==============================================================================
# 2. Strictly PhysicsState + observe() -> PrivCritic feature tuple
# ==============================================================================
def physics_state_to_priv_features(
    batch: ProcessBatch,
    state: SimState,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct `aio.net.PrivCritic` inputs `(cv_feat, mv_feat, edge, cm, mm, g)` with exact
    widths `(PRIV_CV=25, PRIV_MV=10, PRIV_EDGE=4, PRIV_G=2)` strictly via
    `hflash.physics_state(batch, state, k)` and `hflash.observe(batch, state, k, units='physical')`.

    Preserves live PyTorch autograd gradients through `delay_buffer`, `y_true`, `cv_internal`,
    `u_cmd`, `u_act`, `valve_stem`, `linear_modes`, `time_scale`, and `mech_x`, supporting both
    linear-kernel batches and all 38 mechanistic plant families.
    """
    ps = hflash.physics_state(batch, state, k)
    obs_pub = hflash.observe(batch, state, k, units="physical", apply_phys_map=False)
    obs = _unpermute_obs_to_canonical(
        obs_pub,
        getattr(batch, "row_perm", None),
        getattr(batch, "mv_perm", None),
    )

    y_true = ps.y_true.float()
    v_int = ps.cv_internal.float()
    u_cmd = ps.u_cmd.float()
    u_act = ps.u_act.float()
    xv = ps.valve_stem.float()
    buf = ps.delay_buffer.float()
    phi = ps.time_scale.float()
    active_refs = ps.active_refs.float()
    alo = ps.alo.float()
    ahi = ps.ahi.float()
    dist_true = ps.disturbance_true.float()
    is_mech = ps.is_mech

    n, ncv = y_true.shape
    nmv = u_cmd.shape[1]
    dev = y_true.device

    cv_value = obs["cv_value"].float()
    cv_target = obs["cv_target"].float()
    cv_lo = obs["cv_lo"].float()
    cv_hi = obs["cv_hi"].float()
    scale = obs["cv_band"].float().clamp_min(1e-6)
    rowm = obs["cv_mask"].float()
    trk = obs["cv_is_tracked"].float()
    zon = obs["cv_is_zone"].float()
    dvr = obs["cv_is_dv"].float()
    prc = (trk + zon).clamp_max(1.0)
    known = obs["cv_known"].float()
    cv_prio = obs["cv_priority"].float()

    mv_prev = obs["mv_prev_pos"].float()
    u_lo = obs["mv_lo"].float()
    u_hi = obs["mv_hi"].float()
    slew = obs["mv_slew"].float().clamp_min(1e-6)
    mvm = obs["mv_mask"].float()
    pairing = obs["pairing"].float()
    gain_sign = obs["gain_sign"].float()

    # Tracking & zone errors on true noiseless values
    err_ref = (y_true - active_refs) / scale
    err_tgt = (y_true - cv_target) / scale
    err_meas = ((y_true - cv_value) / scale) * known
    ex_trk = torch.maximum(alo - 1.0 - err_ref, err_ref - ahi - 1.0) * trk
    ex_zon = (torch.maximum(cv_lo - y_true, y_true - cv_hi) / scale - ahi) * zon

    # Live linear mode states (l1, l2, sr, si) and mechanistic ODE states (`mech_x`)
    if ps.linear_modes is not None:
        sr, si, l1, l2 = (t.float() for t in ps.linear_modes)
        mode_mv = 0.5 * (sr[:, :, :nmv, 0] + sr[:, :, :nmv, 1]) - 0.5 * (si[:, :, :nmv, 0] + si[:, :, :nmv, 1])
    else:
        l1 = v_int
        l2 = v_int
        mode_mv = torch.zeros(n, ncv, nmv, dtype=torch.float32, device=dev)

    if ps.mech_x is not None and bool(is_mech.any()):
        mx_f = ps.mech_x.float()
        mx_rms = N.symlog(mx_f.square().mean(dim=-1).clamp_min(1e-12).sqrt())[:, None].expand(n, ncv)
        mx_mean = N.symlog(mx_f.mean(dim=-1))[:, None].expand(n, ncv)
        lag1_feat = torch.where(is_mech[:, None], mx_rms, N.symlog((l1 - v_int) / scale * prc))
        lag2_feat = torch.where(is_mech[:, None], mx_mean, N.symlog((l2 - l1) / scale * prc))
    else:
        lag1_feat = N.symlog((l1 - v_int) / scale * prc)
        lag2_feat = N.symlog((l2 - l1) / scale * prc)

    # Dead-time-indexed delay pipeline features — LIVE autograd gradients through `ps.delay_buffer`!
    buf_mv = buf[:, :, :nmv]  # (n, D, nmv)
    d_len = buf_mv.shape[1]
    buf_now = buf_mv[:, 0]  # (n, nmv)
    dd_mv = ps.dead_time_steps[:, :, :nmv].clamp(0, d_len - 1).long()  # (n, ncv, nmv)
    dd_f = dd_mv.float()

    s_idx = torch.arange(d_len, device=dev)[None, None, None, :]  # (1, 1, 1, D)
    dd_e = dd_mv[..., None]  # (n, ncv, nmv, 1)
    b_exp = buf_mv.transpose(1, 2)[:, None, :, :]  # (n, 1, nmv, D)

    buf_exit = torch.gather(b_exp.expand(n, ncv, nmv, d_len), 3, dd_e)[..., 0]
    m_n16 = (s_idx >= (dd_e - 16).clamp_min(0)) & (s_idx < dd_e)
    cnt_n16 = m_n16.float().sum(-1)
    buf_n16 = torch.where(cnt_n16 > 0, (b_exp * m_n16.float()).sum(-1) / cnt_n16.clamp_min(1.0), buf_now[:, None, :])

    m_pipe = s_idx < dd_e
    cnt_pipe = m_pipe.float().sum(-1)
    buf_pipe = torch.where(cnt_pipe > 0, (b_exp * m_pipe.float()).sum(-1) / cnt_pipe.clamp_min(1.0), buf_now[:, None, :])

    m_new16 = s_idx < dd_e.clamp_max(16)
    cnt_new16 = m_new16.float().sum(-1)
    buf_new16 = torch.where(cnt_new16 > 0, (b_exp * m_new16.float()).sum(-1) / cnt_new16.clamp_min(1.0), buf_now[:, None, :])

    # Combine signed commissioning pairing + active-MV uniform coupling so delay_buffer gradients
    # remain active in BOTH paired and blind/unpaired modes across all linear and mechanistic plants.
    sign_eff = torch.where(gain_sign.abs() > 0.5, gain_sign, torch.ones_like(gain_sign))
    signed_pair = pairing * sign_eff[:, None, :]
    mvm_norm = mvm / mvm.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pair_w = (signed_pair + 0.25 * mvm_norm[:, None, :]) * prc[:, :, None] * mvm[:, None, :]

    pend_exit = (pair_w * (buf_exit - mode_mv)).sum(-1)
    pend_n16 = (pair_w * (buf_n16 - mode_mv)).sum(-1)
    pend_pipe = (pair_w * (buf_pipe - mode_mv)).sum(-1)
    pend_new16 = (pair_w * (buf_new16 - mode_mv)).sum(-1)
    pend_inf = (pair_w * (buf_now[:, None, :] - mode_mv)).sum(-1)
    pipe_int = (pair_w * ((b_exp - mode_mv[..., None]) * m_pipe.float()).sum(-1)).sum(-1) / 16.0

    # Disturbance summary (0 when ndq == 0)
    if dist_true.shape[1] > 0:
        dist_mag = dist_true.mean(dim=-1, keepdim=True).expand(n, ncv) * prc
    else:
        dist_mag = torch.zeros(n, ncv, dtype=torch.float32, device=dev)

    max_dd_row = (dd_f * mvm[:, None, :]).amax(-1) / 64.0
    phi_row = (phi - 1.0)[:, None].expand(n, ncv)
    mech_row = is_mech.float()[:, None].expand(n, ncv)

    # 25 CV features (PRIV_CV = 25)
    cv_feat = (
        torch.stack(
            (
                N.symlog(err_ref * trk),
                N.symlog(err_tgt * trk),
                N.symlog(err_meas * rowm),
                N.symlog(ex_trk.clamp_min(-2.0)),
                N.symlog(ex_zon.clamp(-5.0, 50.0)),
                N.symlog((v_int - 0.5) / scale * prc),
                lag1_feat,
                lag2_feat,
                N.symlog((l1 - 0.5) / scale * prc),
                N.symlog((l2 - 0.5) / scale * prc),
                N.symlog(pend_exit * 5.0),
                N.symlog(pend_n16 * 5.0),
                N.symlog(pend_pipe * 5.0),
                N.symlog(pend_new16 * 5.0),
                N.symlog(pend_inf * 5.0),
                N.symlog((err_ref + pend_inf) * trk),
                N.symlog(pipe_int),
                N.symlog(phi_row),
                N.symlog(dist_mag),
                max_dd_row,
                mech_row,
                trk,
                zon,
                dvr,
                N.symlog(cv_prio * trk),
            ),
            dim=-1,
        )
        * rowm[..., None]
    )

    # 10 MV features (PRIV_MV = 10)
    span = (u_hi - u_lo).clamp_min(1e-6)
    k4 = min(4, d_len)
    buf_4 = buf_mv[:, :k4].mean(dim=1)
    buf_16 = buf_mv[:, k4 : min(16, d_len)].mean(dim=1) if d_len > k4 else buf_mv[:, -1]

    mv_feat = (
        torch.stack(
            (
                2.0 * (u_cmd - u_lo) / span - 1.0,
                2.0 * (u_act - u_lo) / span - 1.0,
                2.0 * (xv - u_lo) / span - 1.0,
                ((u_cmd - mv_prev) / slew).clamp(-2.0, 2.0),
                ((u_cmd - u_lo) / slew).clamp(-5.0, 50.0) / 10.0,
                ((u_hi - u_cmd) / slew).clamp(-5.0, 50.0) / 10.0,
                (slew / span).clamp(0.0, 2.0),
                N.symlog((buf_now - buf_4) * 5.0),
                N.symlog((buf_4 - buf_16) * 5.0),
                mvm,
            ),
            dim=-1,
        )
        * mvm[..., None]
    )

    # 4 EDGE features (PRIV_EDGE = 4)
    edge = (
        torch.stack(
            (
                signed_pair,
                pairing,
                dd_f / 64.0,
                N.symlog((buf_now[:, None, :] - mode_mv) * 5.0),
            ),
            dim=-1,
        )
        * rowm[:, :, None, None]
        * mvm[:, None, :, None]
    )

    # 2 GLOBAL features (PRIV_G = 2)
    g = torch.stack(
        (
            prc.sum(-1) / float(max(ncv, 1)),
            (ps.failed | ps.tripped).float(),
        ),
        dim=-1,
    )
    return cv_feat, mv_feat, edge, rowm, mvm, g


# ==============================================================================
# 3. HflashPolicyAdapter (PublicController for AIO / SeqAIO) & CLI plugin hooks
# ==============================================================================
class HflashPolicyAdapter:
    """Wrap any `aio.net.AIO` or `aio.seqnet.SeqAIO` network as a strict `hflash.bench.PublicController`.

    Implements `reset(spec)`, `resume(spec)`, `restart(failed_mask)`, and `act(obs)` with zero
    access to `ProcessBatch` or `SimState`, plus `.step(obs_or_packet)` for single-plant callers.
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        net: torch.nn.Module,
        *,
        device: Optional[Union[str, torch.device]] = None,
        stay: bool = True,
        paired: Optional[bool] = None,
        seed: int = 0,
    ) -> None:
        self.net = net.eval()
        try:
            p0 = next(self.net.parameters())
            net_dev = p0.device
        except StopIteration:
            net_dev = torch.device("cpu")
        self.device = torch.device(device) if device is not None else net_dev
        self.net.to(self.device)
        self.stay = bool(stay)
        self.paired_override = paired
        self.probe = float(getattr(self.net, "probe", 0.0))
        self.seed = int(seed)
        self._spec: Optional[PublicSpec] = None
        self._unpaired_active: bool = N.blind_main(self.net) if paired is None else (not paired)
        self._h: Optional[torch.Tensor] = None
        self._prev: Optional[torch.Tensor] = None
        self._g = torch.Generator(device=self.device).manual_seed(self.seed)

    def _clear_memory(self) -> None:
        self._h = None
        self._prev = None
        if hasattr(self.net, "forget"):
            self.net.forget()

    def reset(self, spec: Optional[PublicSpec] = None) -> None:
        self._spec = spec
        if self.paired_override is None:
            spec_unpaired = (not spec.paired) if spec is not None else False
            self._unpaired_active = spec_unpaired or N.blind_main(self.net)
        else:
            self._unpaired_active = not self.paired_override
        self._clear_memory()
        self._g = torch.Generator(device=self.device).manual_seed(self.seed)

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec
        if self.paired_override is None:
            self._unpaired_active = (not spec.paired) or N.blind_main(self.net)
        if not self.stay:
            self._clear_memory()

    def restart(self, failed_mask: torch.Tensor) -> None:
        keep = (~failed_mask.to(self.device, torch.bool)).float()
        if self._h is not None:
            self._h = self._h * keep[None, :, None]
        if self._prev is not None:
            self._prev = self._prev * keep[:, None]

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        ref = obs["mv_pos"]
        in_is_torch = isinstance(ref, torch.Tensor)
        in_dev = ref.device if in_is_torch else torch.device("cpu")
        in_dtype = ref.dtype if (in_is_torch and ref.is_floating_point()) else torch.float32
        unbatched = (ref.ndim == 1) if in_is_torch else (np.asarray(ref).ndim == 1)
        orig_nmv = int(ref.shape[-1]) if in_is_torch else int(np.asarray(ref).shape[-1])

        units_hint = self._spec.units if self._spec is not None else None
        pkt = obs_to_aio_packet(
            obs,
            units=units_hint,
            pad_to_aio_shape=True,
            device=self.device,
            dtype=torch.float32,
        )
        if unbatched:
            pkt = pkt.unsqueeze(0)

        b = pkt.shape[0]
        _, pad_nmv = IF.shape(pkt.shape[-1])
        unp_t = torch.ones(b, dtype=torch.bool, device=self.device) if self._unpaired_active else None
        o, s = canonical(pkt, unp_t)

        if self._prev is None or self._prev.shape != (b, pad_nmv):
            self._prev = torch.zeros(b, pad_nmv, dtype=torch.float32, device=self.device)
            self._h = None

        mean, second, mask, _, self._h = self.net.steps(o[:, None], self._prev[:, None], self._h)
        z = mean[:, 0]
        if self.probe > 0.0 and (self._unpaired_active or not getattr(self.net, "unpaired", 0.0)):
            z = z + self.probe * (N.probing(second[:, 0]) > 0) * torch.randn(
                z.shape, generator=self._g, device=z.device, dtype=z.dtype
            )
        a_can = torch.tanh(z) * mask[:, 0]
        self._prev = a_can
        a_out = (a_can * s)[:, :orig_nmv]
        if unbatched:
            a_out = a_out[0]
        return a_out.to(device=in_dev, dtype=in_dtype)

    @torch.no_grad()
    def step(self, obs_or_packet: Union[Obs, torch.Tensor, np.ndarray]) -> np.ndarray:
        """Convenience single-plant step accepting either a semantic `Obs` dict or flat `aio.interface` packet."""
        if isinstance(obs_or_packet, Mapping):
            return self.act(obs_or_packet).detach().cpu().numpy()  # type: ignore[arg-type]
        pkt = torch.as_tensor(obs_or_packet, dtype=torch.float32, device=self.device)
        unbatched = pkt.ndim == 1
        if unbatched:
            pkt = pkt.unsqueeze(0)
        b = pkt.shape[0]
        _, nmv = IF.shape(pkt.shape[-1])
        unp_t = torch.ones(b, dtype=torch.bool, device=self.device) if self._unpaired_active else None
        o, s = canonical(pkt, unp_t)
        if self._prev is None or self._prev.shape != (b, nmv):
            self._prev = torch.zeros(b, nmv, dtype=torch.float32, device=self.device)
            self._h = None
        mean, second, mask, _, self._h = self.net.steps(o[:, None], self._prev[:, None], self._h)
        z = mean[:, 0]
        if self.probe > 0.0 and (self._unpaired_active or not getattr(self.net, "unpaired", 0.0)):
            z = z + self.probe * (N.probing(second[:, 0]) > 0) * torch.randn(
                z.shape, generator=self._g, device=z.device, dtype=z.dtype
            )
        self._prev = torch.tanh(z) * mask[:, 0]
        out = self._prev * s
        return (out[0] if unbatched else out).detach().cpu().numpy()


def _load_net_and_meta(arg: Optional[str], device: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    if not arg:
        raise ValueError("aio.hflash_adapter requires --arg PATH to a .pt checkpoint or released model directory")
    p = Path(arg)
    if p.is_dir():
        net = N.released(p, device=device)
        meta: dict[str, Any] = {"name": f"aio:{p.name}", "path": str(p), "format": "released", "privileged": False}
    else:
        net, ck = N.load(p, device=device)
        cfg = ck.get("config") if isinstance(ck.get("config"), dict) else {}
        meta = {
            "name": f"aio:{p.stem}",
            "path": str(p),
            "format": "checkpoint",
            "iter": ck.get("iter", ck.get("it", ck.get("iteration"))),
            "trainer": cfg.get("trainer"),
            "privileged": False,
        }
    return net, meta


def policy(arg: Optional[str], device: str = "cpu", **kw: Any) -> tuple[HflashPolicyAdapter, dict[str, Any]]:
    """`hflash.bench` plugin factory: load an AIO/SeqAIO checkpoint (.pt) or released folder as `PublicController`."""
    net, meta = _load_net_and_meta(arg, device)
    return HflashPolicyAdapter(net, device=device, **kw), meta


def packet(arg: Optional[str], device: str = "cpu", **kw: Any) -> tuple[HflashPolicyAdapter, dict[str, Any]]:
    """`hflash.bench` & packet-controller factory: load a released folder or checkpoint (.pt)."""
    net, meta = _load_net_and_meta(arg, device)
    return HflashPolicyAdapter(net, device=device, **kw), meta


__all__ = [
    "HflashPolicyAdapter",
    "hflash_next_cpu",
    "hflash_public_masks",
    "hflash_rel_labels",
    "obs_to_aio_packet",
    "packet",
    "physics_state_to_priv_features",
    "policy",
]


def _permute_2d_pub(
    x: torch.Tensor,
    row_perm: Optional[torch.Tensor],
    mv_perm: Optional[torch.Tensor],
) -> torch.Tensor:
    """Permute a `(B, ncv, nmv)` canonical tensor into public `(row_perm, mv_perm)` order."""
    out = x
    if row_perm is not None:
        rp = row_perm.to(device=out.device, dtype=torch.long)
        if rp.ndim == 1:
            out = out.index_select(1, rp)
        else:
            out = torch.gather(out, 1, rp.unsqueeze(-1).expand(-1, -1, out.shape[-1]))
    if mv_perm is not None:
        mp = mv_perm.to(device=out.device, dtype=torch.long)
        if mp.ndim == 1:
            out = out.index_select(2, mp)
        else:
            out = torch.gather(out, 2, mp.unsqueeze(-2).expand(-1, out.shape[-2], -1))
    return out


@torch.no_grad()
def hflash_public_masks(
    obs: Mapping[str, torch.Tensor],
    ncv: int,
    nmv: int,
    *,
    pad_to_aio_shape: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract active process-row mask `(B, t_ncv)` and published pairing `(B, t_ncv, t_nmv)` in public order."""
    cm = obs["cv_mask"].float()
    mm = obs["mv_mask"].float()
    rows = (obs["cv_is_tracked"].float() + obs["cv_is_zone"].float()).clamp_max(1.0) * cm
    link = obs["pairing"].float() * cm[:, :, None] * mm[:, None, :]
    if pad_to_aio_shape:
        t_ncv, t_nmv = _select_aio_shape(ncv, nmv)
        if t_ncv != ncv:
            rows = F.pad(rows, (0, t_ncv - ncv))
        if t_ncv != ncv or t_nmv != nmv:
            link = F.pad(link, (0, t_nmv - nmv, 0, t_ncv - ncv))
    return rows, link


@torch.no_grad()
def hflash_rel_labels(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    s: torch.Tensor,
    *,
    pad_to_aio_shape: bool = True,
) -> torch.Tensor:
    """Fast GPU-only instantaneous local gain labels `(B, 1, t_ncv, t_nmv, 1)` in asinh direct-acting public order.

    Captures exact analytical `output_curve_deriv` (including gain reversals in `strong_nonlinear`),
    `valve_flow_deriv`, integrating-row ramp scaling, public `row_perm`/`mv_perm` slot permutation,
    and direct-acting sign `s`, with zero host syncs.
    """
    from hflash.core.linear_kernel import output_curve_deriv, valve_flow_deriv

    ncv, nmv = batch.ncv, batch.nmv
    seg = batch.seg_at(k)
    P = batch.params(seg, k)
    t = batch.task(seg, k)
    c = batch.c
    dq_du = valve_flow_deriv(state.xv.float(), P["gam"].float()) * c["mvm"].float()
    dh_dv = output_curve_deriv(
        state.v.float(),
        P["wa"].float(),
        c.get("curve_kind"),
        P.get("wb"),
        P.get("wc"),
    )
    ig_scale = torch.where(c["integ"] > 0, torch.full_like(dh_dv, 16.0), torch.ones_like(dh_dv))
    scale = t["scale"].float().clamp_min(1e-9)
    K_mv = P["K"][:, :, :nmv].float()
    G = K_mv * (dh_dv * ig_scale / scale)[:, :, None] * (dq_du * c["slew"].float())[:, None, :]
    G = G * c["rowm"].float()[:, :, None] * c["mvm"].float()[:, None, :]
    G = _permute_2d_pub(G, batch.row_perm, batch.mv_perm)
    if pad_to_aio_shape:
        t_ncv, t_nmv = _select_aio_shape(ncv, nmv)
        if t_ncv != ncv or t_nmv != nmv:
            G = F.pad(G, (0, t_nmv - nmv, 0, t_ncv - ncv))
    G_dir = G * s.to(device=G.device, dtype=G.dtype)[:, None, :]
    return torch.asinh(G_dir)[:, None, :, :, None]


def hflash_next_cpu(meta: dict[str, Any], n: int, dtype: torch.dtype, seed: int) -> ProcessBatch:
    """Build the next continuation window on CPU from a `ProcessBatch`'s CPU-resident `meta` tail."""
    from types import SimpleNamespace

    hf_seed = 1_000_000 + (((int(seed) * 2654435761) ^ (int(seed) >> 16)) % 120_000_000)
    stub = SimpleNamespace(mech_groups=[], meta=meta, device=torch.device("cpu"), dtype=dtype, n=n)
    return hflash.next_window(stub, seed=hf_seed)
