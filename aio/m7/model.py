"""AIO M.7 (`OmniGrow`): Function-Preserving Residual Expansion of `AIO M.2.30M.OmniPlan`.

Constitutional deployment guarantees:
  - `M7Policy` is ONE unified pure-neural policy (`self.base: AIOM2Net` + `self.grow: OmniGrowResidualBranch`)
    saved in a SINGLE deploy checkpoint (`actor.pt`), executing in ONE forward pass per tick.
  - ZERO runtime model switching, ZERO formulas/PID/MPC/QP, ZERO privileged inputs or aux/critic heads.
  - Exact Step-0 function preservation: `grow_mu_out` & `grow_ls_out` are initialized to exact zero
    right BEFORE `_collapse_dual_outputs`, guaranteeing bit-exact FP32 equivalence (`max |Δ| == 0.0`)
    to `AIO M.2.30M.OmniPlan` across both `1x` known-sign fast path and `2x` dual-slot blind path.
  - Exact MV sign-mirror equivariance even AFTER arbitrary non-zero `grow` updates.
  - Reuses battle-tested `AIOM2Net`, `GaplessEdgePipeM6`, `CoupledGraphBlock(selective_graph=True)`,
    `M6State`, and `extract_m6_step_features` with zero duplicated graph/attention code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from aio.dense_apc import RMSNorm, _to_tensor, symlog
from aio.dense_v3 import LOG_STD_MAX, LOG_STD_MIN
from aio.m2_net import (
    AIOM2Net,
    CF_M2,
    MF_M2,
    PolicyStateM2,
    SLEW_COORD_CAPPED_V1,
    SLEW_COORD_NOMINAL_V2,
    _clean_state_dict_m2,
    _pad_and_place_mv_slots,
    _swap_mv_slots,
    clone_expand_policy_state_m2,
    encode_public_obs_m2_dual,
    flip_mv_feat_m2,
)
from aio.m6.model import (
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    CoupledGraphBlock,
    GaplessEdgePipeM6,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    extract_m6_step_features,
)

AIOM2Policy = AIOM2Net  # Canonical alias

CF_M7: int = CF_M2
MF_M7_BASE: int = MF_M2
MF_M7_RICH: int = 20  # 16-D M.6 rich MV features + 4 strictly public write-point/auth/readback channels
M7_ARCH_VERSION: str = "aio.m7.omnigrow/1.0"

# Canonical `AIO M.2.30M.OmniPlan` backbone configuration (30,393,146 params)
DEFAULT_M7_BASE_CFG: dict[str, Any] = {
    "d": 384,
    "n_layers": 8,
    "n_heads": 8,
    "d_pair": 48,
    "n_plan_iters": 3,
    "window": 256,
    "max_lag": 128,
    "slew_coord_version": SLEW_COORD_NOMINAL_V2,
}

# (d_grow, d_edge, n_layers, n_heads, d_ff, temp_every)
# Total params with 30.39M OmniPlan base:
#   tiny     ->  31.19M (  0.80M grow)
#   pilot    ->  55.30M ( 24.91M grow)
#   medium   -> 109.27M ( 78.87M grow)
#   flagship -> 250.32M (219.93M grow)
M7_SIZES: dict[str, tuple[int, int, int, int, int, int]] = {
    "tiny": (128, 32, 2, 4, 384, 2),
    "pilot": (448, 96, 8, 7, 1216, 2),
    "medium": (768, 128, 9, 12, 2048, 2),
    "flagship": (1024, 160, 14, 16, 2880, 2),
}


def _normalize_base_cfg(raw: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    cfg = dict(DEFAULT_M7_BASE_CFG)
    if raw is not None:
        cfg.update(dict(raw))
    if cfg.get("lag_bins") is not None:
        cfg["lag_bins"] = [[int(a), int(b)] for a, b in cfg["lag_bins"]]
    if cfg.get("lags") is not None:
        cfg["lags"] = [int(x) for x in cfg["lags"]]
    if not cfg.get("slew_coord_version"):
        cfg["slew_coord_version"] = SLEW_COORD_CAPPED_V1
    return cfg


def _instantiate_base_net(base_cfg: Mapping[str, Any]) -> AIOM2Net:
    kw = dict(base_cfg)
    if kw.get("lag_bins") is not None:
        kw["lag_bins"] = tuple((int(a), int(b)) for a, b in kw["lag_bins"])
    if kw.get("lags") is not None:
        kw["lags"] = tuple(int(x) for x in kw["lags"])
    return AIOM2Net(**kw)


def _resolve_n_kv_heads(n_heads: int) -> int:
    target = max(1, int(n_heads) // 4)
    for h in range(max(2, target), 0, -1):
        if int(n_heads) % h == 0:
            return h
    return 1


@dataclass(frozen=True)
class M7Config:
    """Configuration for `M7Policy` (`AIO M.7 OmniGrow`)."""

    size: str = "pilot"
    d_grow: int = 0
    d_edge: int = 0
    n_layers: int = 0
    n_heads: int = 0
    d_ff: int = 0
    temp_every: int = 2
    temp_window: int = 128
    max_lag: int = 128
    k_per_bin: int = 4
    k_pipe: int = 8
    use_nominal_slew_grow: bool = True
    base_cfg: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.size in M7_SIZES:
            sd, sde, sl, sh, sff, ste = M7_SIZES[self.size]
        elif self.d_grow > 0 and self.d_edge > 0 and self.n_layers > 0 and self.n_heads > 0 and self.d_ff > 0:
            sd, sde, sl, sh, sff, ste = self.d_grow, self.d_edge, self.n_layers, self.n_heads, self.d_ff, self.temp_every
        else:
            raise ValueError(f"Unknown M7 size={self.size!r}; expected one of {tuple(M7_SIZES)} or explicit dims")
        d_grow = int(self.d_grow or sd)
        d_edge = int(self.d_edge or sde)
        n_layers = int(self.n_layers or sl)
        n_heads = int(self.n_heads or sh)
        d_ff = int(self.d_ff or sff)
        temp_every = max(1, int(self.temp_every or ste))
        if d_grow % n_heads != 0:
            raise ValueError(f"d_grow={d_grow} must be divisible by n_heads={n_heads}")
        if (d_grow // n_heads) % 2 != 0:
            raise ValueError(f"head_dim={d_grow // n_heads} must be even for 1D RoPE")
        object.__setattr__(self, "d_grow", d_grow)
        object.__setattr__(self, "d_edge", d_edge)
        object.__setattr__(self, "n_layers", n_layers)
        object.__setattr__(self, "n_heads", n_heads)
        object.__setattr__(self, "d_ff", d_ff)
        object.__setattr__(self, "temp_every", temp_every)
        object.__setattr__(self, "temp_window", max(1, int(self.temp_window)))
        object.__setattr__(self, "max_lag", max(1, int(self.max_lag)))
        object.__setattr__(self, "k_per_bin", max(1, int(self.k_per_bin)))
        object.__setattr__(self, "k_pipe", max(1, int(self.k_pipe)))
        object.__setattr__(self, "use_nominal_slew_grow", bool(self.use_nominal_slew_grow))
        object.__setattr__(self, "base_cfg", _normalize_base_cfg(self.base_cfg))

    @property
    def head_dim(self) -> int:
        return self.d_grow // self.n_heads

    @property
    def n_kv_heads(self) -> int:
        return _resolve_n_kv_heads(self.n_heads)

    @property
    def n_temp_layers(self) -> int:
        return sum(1 for i in range(self.n_layers) if (i % self.temp_every == self.temp_every - 1))

    @property
    def d_base(self) -> int:
        assert self.base_cfg is not None
        return int(self.base_cfg["d"])

    @property
    def d_pair_base(self) -> int:
        assert self.base_cfg is not None
        return int(self.base_cfg["d_pair"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M7Config":
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: data[k] for k in valid if k in data})


def m7_param_count(cfg_or_model: Union[M7Config, nn.Module]) -> int:
    if isinstance(cfg_or_model, nn.Module):
        return sum(p.numel() for p in cfg_or_model.parameters())
    with torch.device("meta"):
        return sum(p.numel() for p in M7Policy(cfg_or_model).parameters())


def m7_grow_param_count(cfg_or_model: Union[M7Config, "M7Policy"]) -> int:
    if isinstance(cfg_or_model, M7Policy):
        return sum(p.numel() for p in cfg_or_model.grow.parameters())
    with torch.device("meta"):
        return sum(p.numel() for p in M7Policy(cfg_or_model).grow.parameters())


def m7_model_name(cfg_or_model: Union[M7Config, "M7Policy"]) -> str:
    """Canonical Constitution §4 display name: `AIO M.7.<params>M.OmniGrow`."""
    n_p = m7_param_count(cfg_or_model)
    pm = float(n_p) / 1e6
    tag = f"{int(round(pm))}M" if pm >= 0.95 else f"{pm:.1f}M"
    return f"AIO M.7.{tag}.OmniGrow"


# ==============================================================================
# 1. Odd-Symmetric Public Feature Extraction (Shared by forward_seq & forward_step)
# ==============================================================================
@dataclass
class M7ObsTracker:
    """Per-unit causal observation tracker for both `base` (`AIOM2Net`) and `grow` (`OmniGrow`)."""

    m6_tracker: M6ObsTracker
    prev_act_base: torch.Tensor         # (B, M) float32
    readback_stale_steps: torch.Tensor  # (B, M) float32
    has_prev: torch.Tensor              # (B,) bool

    def detach(self) -> "M7ObsTracker":
        return M7ObsTracker(
            m6_tracker=self.m6_tracker.detach(),
            prev_act_base=self.prev_act_base.detach(),
            readback_stale_steps=self.readback_stale_steps.detach(),
            has_prev=self.has_prev.detach(),
        )

    def with_prev_act(
        self,
        prev_act_base: torch.Tensor,
        prev_act_rich: Optional[torch.Tensor] = None,
    ) -> "M7ObsTracker":
        pab = prev_act_base.detach().to(device=self.prev_act_base.device, dtype=self.prev_act_base.dtype).clone()
        par = pab if prev_act_rich is None else prev_act_rich.detach().to(device=pab.device, dtype=pab.dtype).clone()
        return M7ObsTracker(
            m6_tracker=self.m6_tracker.with_prev_act(par),
            prev_act_base=pab,
            readback_stale_steps=self.readback_stale_steps,
            has_prev=self.has_prev,
        )

    def reset_rows(self, mask: torch.Tensor) -> "M7ObsTracker":
        rm = mask.to(device=self.has_prev.device, dtype=torch.bool).reshape(-1)
        return M7ObsTracker(
            m6_tracker=self.m6_tracker.reset_rows(rm),
            prev_act_base=torch.where(rm[:, None], torch.zeros_like(self.prev_act_base), self.prev_act_base),
            readback_stale_steps=torch.where(
                rm[:, None], torch.zeros_like(self.readback_stale_steps), self.readback_stale_steps
            ),
            has_prev=self.has_prev & (~rm),
        )

    def repeat_interleave(self, repeats: int) -> "M7ObsTracker":
        k = int(repeats)
        tr = self.m6_tracker
        m6_rep = M6ObsTracker(
            *(t.repeat_interleave(k, dim=0).contiguous() for t in (tr.prev_y, tr.prev_tgt, tr.prev_u, tr.prev_act, tr.has_prev))
        )
        return M7ObsTracker(
            m6_tracker=m6_rep,
            prev_act_base=self.prev_act_base.repeat_interleave(k, dim=0).contiguous(),
            readback_stale_steps=self.readback_stale_steps.repeat_interleave(k, dim=0).contiguous(),
            has_prev=self.has_prev.repeat_interleave(k, dim=0).contiguous(),
        )


def flip_mv_feat_m7(mv_feat: torch.Tensor) -> torch.Tensor:
    """Exact sign-reversal involution on 20-D rich M.7 MV features.

    Dims 0..15 follow `flip_mv_feat_m2` (16-D M.3/M.6 features).
    Extra 4 strictly public channels:
      - 16 (`has_write_point`):    EVEN
      - 17 (`mv_write_auth`):      EVEN
      - 18 (`cmd_vs_real_gap_can`): ODD (negated)
      - 19 (`readback_stale_age`): EVEN
    """
    head16 = flip_mv_feat_m2(mv_feat[..., :16])
    extra4 = torch.stack(
        (
            mv_feat[..., 16],
            mv_feat[..., 17],
            -mv_feat[..., 18],
            mv_feat[..., 19],
        ),
        dim=-1,
    )
    return torch.cat((head16, extra4), dim=-1)


def _as_2d(val: Any, dev: torch.device, dtype: torch.dtype, unbatched: bool) -> torch.Tensor:
    t = _to_tensor(val, dev, dtype)
    return t.unsqueeze(0) if (unbatched and t.ndim == 1) else t


def extract_m7_step_features(
    obs: Mapping[str, Any],
    prev_state: Optional[M7ObsTracker] = None,
    *,
    units: Optional[str] = None,
    use_nominal_slew_base: bool = True,
    use_nominal_slew_grow: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, Any], M7ObsTracker]:
    """Extract BOTH exact `AIOM2Net` base features AND 20-D rich `OmniGrow` features from public `Obs`.

    Guarantees:
      - Base features (`cv_f_base`, `mv_f_base`, `pair_base`) match `AIOM2Controller` bit-for-bit.
      - Rich features (`cv_f_rich` 24-D, `mv_f_rich` 20-D, `pair_prior` 3-D) are 100% public,
        unit-/offset-invariant, and exact odd/even symmetric under MV sign-mirroring.
    """
    ref = obs["cv_value"]
    dev = torch.device(device) if device is not None else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu"))
    y_raw = _to_tensor(obs["cv_value"], dev, torch.float32)
    unbatched = y_raw.ndim == 1

    # 1. Rich M.6 24-D CV + 16-D MV write-point/readback features
    eff_units_rich = units if units in ("physical", "normalized") else "normalized"
    prev_m6 = prev_state.m6_tracker if prev_state is not None else None
    cv_f_rich, mv_f_16, pair_prior, _, _, s_sign_r, _, next_m6 = extract_m6_step_features(
        obs, prev_m6, units=eff_units_rich, use_nominal_slew=use_nominal_slew_grow, device=dev, dtype=dtype
    )
    B, M = int(mv_f_16.shape[0]), int(mv_f_16.shape[1])

    # 2. Exact `AIOM2Controller` base features (raw `obs` untouched when prev keys are already present!)
    obs_base: Mapping[str, Any] = obs
    if any(obs.get(k) is None for k in ("cv_prev", "cv_prev_target", "mv_prev_pos")):
        obs_b_dict = dict(obs)
        has_p = prev_state.has_prev.to(dev, torch.bool) if prev_state is not None else torch.zeros(B, device=dev, dtype=torch.bool)
        if obs_b_dict.get("cv_prev") is None:
            v = torch.where(has_p[:, None], prev_m6.prev_y.to(dev), _as_2d(obs["cv_value"], dev, torch.float32, unbatched)) if prev_m6 is not None else _as_2d(obs["cv_value"], dev, torch.float32, unbatched)
            obs_b_dict["cv_prev"] = v[0] if unbatched else v
        if obs_b_dict.get("cv_prev_target") is None:
            v = torch.where(has_p[:, None], prev_m6.prev_tgt.to(dev), _as_2d(obs["cv_target"], dev, torch.float32, unbatched)) if prev_m6 is not None else _as_2d(obs["cv_target"], dev, torch.float32, unbatched)
            obs_b_dict["cv_prev_target"] = v[0] if unbatched else v
        if obs_b_dict.get("mv_prev_pos") is None:
            v = torch.where(has_p[:, None], prev_m6.prev_u.to(dev), _as_2d(obs["mv_pos"], dev, torch.float32, unbatched)) if prev_m6 is not None else _as_2d(obs["mv_pos"], dev, torch.float32, unbatched)
            obs_b_dict["mv_prev_pos"] = v[0] if unbatched else v
        obs_base = obs_b_dict

    prev_act_b_in: Optional[torch.Tensor] = None
    if prev_state is not None:
        pab = torch.where(
            prev_state.has_prev.to(dev, torch.bool)[:, None],
            prev_state.prev_act_base.to(dev, torch.float32),
            torch.zeros((B, M), device=dev, dtype=torch.float32),
        )
        prev_act_b_in = pab[0] if unbatched else pab

    cv_f_base, mv_f_base, pair_base, cm, mm, s_sign, dual_mv, pair_is_signed = encode_public_obs_m2_dual(
        obs_base, prev_act_b_in, device=dev, dtype=torch.float32, units=units,
        mv_dim=MF_M7_BASE, use_nominal_slew=use_nominal_slew_base,
    )
    if unbatched:
        cv_f_base, mv_f_base, pair_base, cm, mm, s_sign, dual_mv = (
            t.unsqueeze(0) for t in (cv_f_base, mv_f_base, pair_base, cm, mm, s_sign, dual_mv)
        )

    # 3. Four strictly public write-point / write-auth / cmd-vs-real / stale-readback channels
    has_wp_keys = all(
        obs.get(k) is not None
        for k in ("mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi", "mv_write_point_slew_nom")
    )
    has_wp_ch = mm.to(dtype) if has_wp_keys else torch.zeros((B, M), device=dev, dtype=dtype)

    if has_wp_keys:
        w_lo = _as_2d(obs["mv_write_point_lo"], dev, torch.float64, unbatched)
        w_hi = _as_2d(obs["mv_write_point_hi"], dev, torch.float64, unbatched)
        w_sn = _as_2d(obs["mv_write_point_slew_nom"], dev, torch.float64, unbatched)
        w_sl = _as_2d(obs["mv_write_point_slew"], dev, torch.float64, unbatched) if obs.get("mv_write_point_slew") is not None else w_sn
    else:
        w_lo = _as_2d(obs["mv_lo"], dev, torch.float64, unbatched)
        w_hi = _as_2d(obs["mv_hi"], dev, torch.float64, unbatched)
        w_sl = _as_2d(obs["mv_slew"], dev, torch.float64, unbatched)
        w_sn = _as_2d(obs["mv_slew_nom"], dev, torch.float64, unbatched) if obs.get("mv_slew_nom") is not None else w_sl
    pinned = ((w_hi - w_lo).clamp_min(0.0) <= 1e-9 * w_sn.clamp_min(1e-12)) | (w_sl <= 1e-12)
    auth_ok = (mm > 0.5) & (~pinned)
    if obs.get("mv_lim_conflict") is not None:
        auth_ok = auth_ok & (_as_2d(obs["mv_lim_conflict"], dev, torch.float32, unbatched) <= 0.5)
    if obs.get("mv_write_auth") is not None:
        auth_ok = auth_ok & (_as_2d(obs["mv_write_auth"], dev, torch.float32, unbatched) > 0.5)
    if obs.get("mv_issue_eligible") is not None:
        auth_ok = auth_ok & (_as_2d(obs["mv_issue_eligible"], dev, torch.float32, unbatched) > 0.5)
    elif obs.get("mv_write_window_open") is not None:
        auth_ok = auth_ok & (_as_2d(obs["mv_write_window_open"], dev, torch.float32, unbatched) > 0.5)
    mv_write_auth_ch = auth_ok.to(dtype) * mm.to(dtype)

    if obs.get("mv_du_real") is not None:
        du_real = _as_2d(obs["mv_du_real"], dev, dtype, unbatched)
        if obs.get("mv_du_cmd") is not None:
            du_cmd = _as_2d(obs["mv_du_cmd"], dev, dtype, unbatched)
            if obs.get("mv_du_cmd_valid") is not None:
                c_val = (_as_2d(obs["mv_du_cmd_valid"], dev, dtype, unbatched) > 0.5).to(dtype) * mm.to(dtype)
            else:
                c_val = mm.to(dtype)
        elif prev_state is not None:
            du_cmd = prev_state.m6_tracker.prev_act.to(dev, dtype)
            c_val = prev_state.has_prev.to(dev, dtype)[:, None] * mm.to(dtype)
        else:
            du_cmd = torch.zeros_like(du_real)
            c_val = torch.zeros_like(mm, dtype=dtype)
        cmd_vs_real_ch = symlog((du_cmd - du_real) * s_sign_r.to(dtype)) * c_val
    else:
        cmd_vs_real_ch = torch.zeros((B, M), device=dev, dtype=dtype)

    is_stale = torch.zeros((B, M), device=dev, dtype=torch.bool)
    if obs.get("mv_confirmed") is not None:
        is_stale = is_stale | (_as_2d(obs["mv_confirmed"], dev, torch.float32, unbatched) <= 0.5)
    if obs.get("mv_write_window_open") is not None:
        is_stale = is_stale | (_as_2d(obs["mv_write_window_open"], dev, torch.float32, unbatched) <= 0.5)
    if has_wp_keys and obs.get("mv_ach_known") is not None:
        is_stale = is_stale | (_as_2d(obs["mv_ach_known"], dev, torch.float32, unbatched) <= 0.5)
    is_stale = is_stale & (mm > 0.5)
    if prev_state is not None:
        prev_stale = torch.where(
            prev_state.has_prev.to(dev, torch.bool)[:, None],
            prev_state.readback_stale_steps.to(dev, torch.float32),
            torch.zeros((B, M), device=dev, dtype=torch.float32),
        )
    else:
        prev_stale = torch.zeros((B, M), device=dev, dtype=torch.float32)
    next_stale = torch.where(is_stale, prev_stale + 1.0, torch.zeros_like(prev_stale)) * mm.float()
    stale_age_ch = torch.log1p(next_stale).to(dtype) * mm.to(dtype)

    mv_f_rich = torch.cat(
        (mv_f_16, has_wp_ch[..., None], mv_write_auth_ch[..., None], cmd_vs_real_ch[..., None], stale_age_ch[..., None]),
        dim=-1,
    ) * mm.to(dtype)[..., None]

    next_tr = M7ObsTracker(
        m6_tracker=next_m6,
        prev_act_base=torch.zeros((B, M), device=dev, dtype=torch.float32),
        readback_stale_steps=next_stale.detach(),
        has_prev=torch.ones(B, device=dev, dtype=torch.bool),
    )
    step_inputs: dict[str, Any] = {
        "cv_f_base": cv_f_base,
        "mv_f_base": mv_f_base,
        "pair_base": pair_base,
        "cv_f_rich": cv_f_rich,
        "mv_f_rich": mv_f_rich,
        "pair_prior": pair_prior,
        "cv_mask": cm,
        "mv_mask": mm,
        "s_sign": s_sign,
        "dual_mv": dual_mv,
        "pair_is_signed": bool(pair_is_signed),
    }
    return step_inputs, next_tr


# ==============================================================================
# 2. Unified Recurrent State (`M7State`)
# ==============================================================================
@dataclass
class M7State:
    base: Optional[PolicyStateM2]
    grow: Optional[M6State]
    grow_slot_sign: Optional[torch.Tensor] = None  # (B, nmv_phys) while grow is in 1x fast path

    def detach(self) -> "M7State":
        b = self.base
        if b is not None:
            b = PolicyStateM2(
                gru_h=b.gru_h.detach(),
                ms_ema=type(b.ms_ema)(e1=b.ms_ema.e1.detach(), e2=b.ms_ema.e2.detach()),
                pair0=(
                    type(b.pair0)(
                        ema=b.pair0.ema.detach(), km_ring=b.pair0.km_ring.detach(),
                        prev_cv=b.pair0.prev_cv.detach(), prev_mv=b.pair0.prev_mv.detach(),
                        ptr=b.pair0.ptr, filled=b.pair0.filled,
                    )
                    if b.pair0 is not None else None
                ),
                pair_mid=(
                    type(b.pair_mid)(
                        ema=b.pair_mid.ema.detach(), km_ring=b.pair_mid.km_ring.detach(),
                        prev_cv=b.pair_mid.prev_cv.detach(), prev_mv=b.pair_mid.prev_mv.detach(),
                        ptr=b.pair_mid.ptr, filled=b.pair_mid.filled,
                    )
                    if b.pair_mid is not None else None
                ),
                pipe=(
                    type(b.pipe)(mv_ring=b.pipe.mv_ring.detach(), ptr=b.pipe.ptr, filled=b.pipe.filled)
                    if b.pipe is not None else None
                ),
                gram_ema=b.gram_ema.detach() if b.gram_ema is not None else None,
                layers=[
                    type(lc)(
                        k_ring=lc.k_ring.detach(), v_ring=lc.v_ring.detach(),
                        k_lag_ring=lc.k_lag_ring.detach(), v_lag_ring=lc.v_lag_ring.detach(),
                        ptr=lc.ptr, filled=lc.filled, lag_ptr=lc.lag_ptr,
                        w_lag_ring=lc.w_lag_ring.detach() if lc.w_lag_ring is not None else None,
                    )
                    for lc in b.layers
                ],
                step=b.step,
                slot_sign=b.slot_sign.detach() if b.slot_sign is not None else None,
                last_on=b.last_on.detach() if b.last_on is not None else None,
            )
        return M7State(
            base=b,
            grow=self.grow.detach() if self.grow is not None else None,
            grow_slot_sign=self.grow_slot_sign.detach() if self.grow_slot_sign is not None else None,
        )

    def clear_short_term_context(self, *, keep_plant_memory: bool = True) -> "M7State":
        return M7State(
            base=None,
            grow=self.grow.clear_short_term_context(keep_plant_memory=keep_plant_memory) if self.grow is not None else None,
            grow_slot_sign=None,
        )


def _expand_m6_state_to_dual(
    st: M6State,
    C: int,
    M: int,
    slot_sign: Optional[torch.Tensor],
) -> M6State:
    """Expand a 1x-slot `M6State` (`Ms = M`) to `2x` dual slots (`Ms = 2*M`) cleanly."""
    if st.k_ring.shape[1] == 2 * M:
        return st
    gru_h = torch.cat((st.gru_h[:, :C], _pad_and_place_mv_slots(st.gru_h[:, C:], M, 1, slot_sign)), dim=1)
    prev_h = torch.cat((st.prev_h[:, :C], _pad_and_place_mv_slots(st.prev_h[:, C:], M, 1, slot_sign)), dim=1)
    edge_ema = _pad_and_place_mv_slots(st.edge_ema, M, 2, slot_sign)
    k_ring = _pad_and_place_mv_slots(st.k_ring, M, 1, slot_sign)
    pipe_ring = _pad_and_place_mv_slots(st.pipe_ring, M, 1, slot_sign)
    t_k = (
        torch.cat((st.t_k_ring[:, :, :C], _pad_and_place_mv_slots(st.t_k_ring[:, :, C:], M, 2, slot_sign)), dim=2)
        if st.t_k_ring is not None else None
    )
    t_v = (
        torch.cat((st.t_v_ring[:, :, :C], _pad_and_place_mv_slots(st.t_v_ring[:, :, C:], M, 2, slot_sign)), dim=2)
        if st.t_v_ring is not None else None
    )
    return M6State(
        gru_h=gru_h, prev_h=prev_h, edge_ema=edge_ema, k_ring=k_ring, pipe_ring=pipe_ring,
        has_prev=st.has_prev, ptr=st.ptr, filled=st.filled, step_count=st.step_count,
        t_k_ring=t_k.transpose(0, 1).contiguous().transpose(0, 1) if t_k is not None else None,
        t_v_ring=t_v.transpose(0, 1).contiguous().transpose(0, 1) if t_v is not None else None,
        t_filled=st.t_filled, t_ptr=st.t_ptr, t_all_full=st.t_all_full, t_min_filled=st.t_min_filled,
    )


def _expand_rich_inputs_to_slots(
    mv_f_rich: torch.Tensor,
    pair_prior: torch.Tensor,
    mv_mask: torch.Tensor,
    dual_b: Optional[torch.Tensor],
    mv_mask_slot: torch.Tensor,
    mv_weight_slot: Optional[torch.Tensor],
    *,
    pair_is_signed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand 20-D rich MV features & 3-D `pair_prior` into canonical slot order matching `base`."""
    if dual_b is None:
        return mv_f_rich, pair_prior, mv_mask
    M = int(mv_mask.shape[-1])
    mm_neg = mv_mask_slot[..., M:]
    mv_neg = flip_mv_feat_m7(mv_f_rich) * mm_neg[..., None].to(mv_f_rich.dtype)
    mv_rich_slot = torch.cat((mv_f_rich, mv_neg), dim=-2)

    p0 = pair_prior[..., 0]
    p0_neg = ((-p0) if pair_is_signed else p0) * mm_neg[..., None, :].to(pair_prior.dtype)
    ev_pos = pair_prior[..., 1:3]
    ev_neg = ev_pos * mm_neg[..., None, :, None].to(pair_prior.dtype)
    prior_slot = torch.cat(
        (pair_prior, torch.cat((p0_neg[..., None], ev_neg), dim=-1)),
        dim=-2,
    )
    w_slot = mv_weight_slot if mv_weight_slot is not None else mv_mask_slot
    return mv_rich_slot, prior_slot, w_slot


# ==============================================================================
# 3. Selective-Graph Temporal Residual Branch (`OmniGrowResidualBranch`)
# ==============================================================================
class OmniGrowResidualBranch(nn.Module):
    """Function-preserving residual branch reusing `GaplessEdgePipeM6` + `CoupledGraphBlock(selective_graph=True)`."""

    def __init__(self, cfg: M7Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_grow
        de = cfg.d_edge

        # Base + rich public token encoders
        self.cv_base_norm = RMSNorm(cfg.d_base)
        self.cv_base_proj = nn.Linear(cfg.d_base, d, bias=False)
        self.cv_rich_proj = nn.Linear(CF_M7, d)

        self.mv_base_norm = RMSNorm(cfg.d_base)
        self.mv_base_proj = nn.Linear(cfg.d_base, d, bias=False)
        self.mv_rich_proj = nn.Linear(MF_M7_RICH + 2, d)  # rich 20-D + [mu_base_slot, ls_base_slot]

        self.role_cv = nn.Parameter(torch.empty(d))
        self.role_mv = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.role_cv, std=0.02)
        nn.init.normal_(self.role_mv, std=0.02)

        # Base edge projection fused into selective edge representation
        self.z_base_norm = RMSNorm(cfg.d_pair_base)
        self.z_base_proj = nn.Linear(cfg.d_pair_base, de, bias=False)
        nn.init.normal_(self.z_base_proj.weight, std=0.02)

        # Causal per-node infinite-horizon GRU memory over fused (base + rich) embeddings
        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02 / math.sqrt(max(1.0, float(d) / 256.0)))

        # Reused 15-bin gapless selective edge memory & in-flight pipeline over 16-D write-point MV features
        pipe_cfg = M6Config(
            size="custom",
            d_ch=d,
            d_edge=de,
            n_layers=1,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            k_per_bin=cfg.k_per_bin,
            k_pipe=cfg.k_pipe,
            max_lag=cfg.max_lag,
            selective_graph=True,
        )
        self.edge_pipe = GaplessEdgePipeM6(pipe_cfg)

        # Stack of selective coupled graph blocks with interleaved 1D-RoPE GQA temporal attention
        self.blocks = nn.ModuleList(
            [
                CoupledGraphBlock(
                    d,
                    de,
                    cfg.n_heads,
                    cfg.d_ff,
                    n_layers=cfg.n_layers,
                    use_temporal=(layer_idx % cfg.temp_every == cfg.temp_every - 1),
                    temp_window=cfg.temp_window,
                    selective_graph=True,
                )
                for layer_idx in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(d)

        # EXACT ZERO-INIT residual readout heads (guarantees bit-exact Step-0 function preservation!)
        self.grow_mu_out = nn.Linear(d, 1)
        self.grow_ls_out = nn.Linear(d, 1)
        nn.init.zeros_(self.grow_mu_out.weight)
        nn.init.zeros_(self.grow_mu_out.bias)
        nn.init.zeros_(self.grow_ls_out.weight)
        nn.init.zeros_(self.grow_ls_out.bias)

    def init_state(
        self,
        B: int,
        C: int,
        Ms: int,
        device: Union[str, torch.device],
        dtype: torch.dtype = torch.float32,
    ) -> M6State:
        dev = torch.device(device)
        w_p = self.edge_pipe.max_lag + 1
        n_t = self.cfg.n_temp_layers
        t_k = (
            torch.zeros(n_t, B, C + Ms, self.cfg.n_kv_heads, self.cfg.temp_window, self.cfg.head_dim, device=dev, dtype=dtype).transpose(0, 1)
            if n_t > 0 else None
        )
        t_v = (
            torch.zeros(n_t, B, C + Ms, self.cfg.n_kv_heads, self.cfg.temp_window, self.cfg.head_dim, device=dev, dtype=dtype).transpose(0, 1)
            if n_t > 0 else None
        )
        t_f = torch.zeros(B, device=dev, dtype=torch.long) if n_t > 0 else None
        return M6State(
            torch.zeros(B, C + Ms, self.cfg.d_grow, device=dev, dtype=dtype),
            torch.zeros(B, C + Ms, self.cfg.d_grow, device=dev, dtype=dtype),
            torch.zeros(B, C, Ms, self.edge_pipe.c_ema, device=dev, dtype=dtype),
            torch.zeros(B, Ms, w_p, self.edge_pipe.k_p, device=dev, dtype=dtype),
            torch.zeros(B, Ms, w_p, self.edge_pipe.k_pipe, device=dev, dtype=dtype),
            torch.zeros(B, device=dev, dtype=torch.bool),
            0, 0, 0, t_k, t_v, t_f, 0, False, 0,
        )

    def _embed_nodes(
        self,
        h_cv_base: torch.Tensor,
        h_mv_base_slot: torch.Tensor,
        mu_base_slot: torch.Tensor,
        ls_base_slot: torch.Tensor,
        cv_f_rich: torch.Tensor,
        mv_f_rich_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = h_cv_base.dtype
        hc = (
            self.cv_base_proj(self.cv_base_norm(h_cv_base))
            + self.cv_rich_proj(cv_f_rich.to(dt))
            + self.role_cv.to(dt)
        ) * cv_mask.to(dt)[..., None]
        mv_in = torch.cat(
            (mv_f_rich_slot.to(dt), mu_base_slot.to(dt)[..., None], ls_base_slot.to(dt)[..., None]),
            dim=-1,
        )
        hm = (
            self.mv_base_proj(self.mv_base_norm(h_mv_base_slot))
            + self.mv_rich_proj(mv_in)
            + self.role_mv.to(dt)
        ) * mm_slot.to(dt)[..., None]
        return torch.cat((hc, hm), dim=-2), torch.cat((cv_mask, mm_slot), dim=-1)

    def _extract_temp_prefix(
        self, state: Optional[M6State], dev: torch.device
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], int]:
        if state is None or state.t_k_ring is None or state.t_v_ring is None or state.t_filled is None:
            return None, None, None, 0
        pf = state.t_filled.to(device=dev, dtype=torch.long)
        W = self.cfg.temp_window
        L_p = min(W - 1, int(pf.max().item())) if pf.numel() > 0 else 0
        if L_p <= 0:
            return None, None, pf, 0
        slots = (int(state.t_ptr) - torch.arange(L_p, 0, -1, device=dev, dtype=torch.long)) % W
        return state.t_k_ring.to(dev).index_select(4, slots), state.t_v_ring.to(dev).index_select(4, slots), pf, L_p

    def forward_seq(
        self,
        h_cv_base: torch.Tensor,
        h_mv_base_slot: torch.Tensor,
        z_pair_base_slot: torch.Tensor,
        mu_base_slot: torch.Tensor,
        ls_base_slot: torch.Tensor,
        cv_f_rich: torch.Tensor,
        mv_f_rich_slot: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: Optional[M6State] = None,
        *,
        grad_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, M6State]:
        B, T, C, _ = h_cv_base.shape
        Ms = int(h_mv_base_slot.shape[2])
        N = C + Ms
        dev, dt = h_cv_base.device, h_cv_base.dtype

        x0, on = self._embed_nodes(
            h_cv_base, h_mv_base_slot, mu_base_slot, ls_base_slot, cv_f_rich, mv_f_rich_slot, cv_mask, mm_slot
        )
        h0 = (
            state.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_grow).contiguous()
            if state is not None
            else torch.zeros(1, B * N, self.cfg.d_grow, device=dev, dtype=torch.float32)
        )
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).transpose(1, 2).reshape(B * N, T, self.cfg.d_grow).float(), h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, T, self.cfg.d_grow).transpose(1, 2))) * on.to(dt)[..., None]

        h_p0 = torch.where(state.has_prev.to(dev)[:, None, None], state.prev_h.to(dev, dt), h[:, 0]) if state is not None else h[:, 0]
        dh = (h - torch.cat((h_p0[:, None], h[:, :-1]), dim=1)) * on.to(dt)[..., None]

        e_pipe, d_cv, ema_end, k_r, p_r, ptr_n, fill_n = self.edge_pipe.forward_seq(
            h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:],
            mv_f_rich_slot[..., :16].to(dt), pair_prior_slot.to(dt),
            cv_mask.to(dt), mm_slot.to(dt), w_slot.to(dt), state,
        )
        pm = (cv_mask[..., :, None] * mm_slot[..., None, :]).to(dt)[..., None]
        e_cm = (e_pipe + self.z_base_proj(self.z_base_norm(z_pair_base_slot)).to(dt)) * pm

        x = torch.cat((h[:, :, :C] + d_cv, h[:, :, C:]), dim=2)
        cm_f, mm_f, ws_f = cv_mask.reshape(B * T, C), mm_slot.reshape(B * T, Ms), w_slot.reshape(B * T, Ms)
        e_f = e_cm.reshape(B * T, C, Ms, self.cfg.d_edge)
        hp_f = pair_prior_slot[..., 2].reshape(B * T, C, Ms)
        on_f, key_log_mask, inv_c, inv_m, log_n = M6Policy._graph_aux_inputs(cm_f, mm_f, ws_f, dt)
        on_seq = on_f.reshape(B, T, N)

        t0 = int(state.step_count) if state is not None else 0
        kp_all, vp_all, pf, L_p = self._extract_temp_prefix(state, dev) if self.cfg.n_temp_layers > 0 else (None, None, None, 0)
        use_ckpt = bool(grad_ckpt) and self.training and torch.is_grad_enabled()
        tk_list, tv_list, ti = [], [], 0
        for blk in self.blocks:
            has_t = blk.temp_attn is not None
            kp_l = kp_all[:, ti] if (has_t and kp_all is not None) else None
            vp_l = vp_all[:, ti] if (has_t and vp_all is not None) else None
            if use_ckpt:
                x, kr, vr = torch.utils.checkpoint.checkpoint(
                    blk, x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                    kp_l, vp_l, pf, t0, use_reentrant=False,
                )
            else:
                x, kr, vr = blk(
                    x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                    kp_l, vp_l, pf, t0,
                )
            if has_t:
                assert kr is not None and vr is not None
                tk_list.append(kr)
                tv_list.append(vr)
                ti += 1

        x = self.final_norm(x) * on_seq.to(x.dtype)[..., None]
        h_mv_grow = x[:, :, C:]
        delta_mu = self.grow_mu_out(h_mv_grow)[..., 0] * mm_slot.to(x.dtype)
        delta_ls = self.grow_ls_out(h_mv_grow)[..., 0] * mm_slot.to(x.dtype)

        if tk_list:
            W = self.cfg.temp_window
            prev_f = (
                state.t_filled.to(device=dev, dtype=torch.long)
                if (state is not None and state.t_filled is not None)
                else torch.zeros(B, device=dev, dtype=torch.long)
            )
            t_k_n = torch.stack(tk_list, dim=0).transpose(0, 1).detach()
            t_v_n = torch.stack(tv_list, dim=0).transpose(0, 1).detach()
            t_f_n = (prev_f + T).clamp_max(W)
            t_ptr_n = min(W, L_p + T) % W
            prev_min = W if (state is not None and state.t_all_full) else (int(state.t_min_filled) if state is not None else 0)
            t_min_n = min(prev_min + T, W)
            t_af_n = t_min_n >= W
        else:
            t_k_n = t_v_n = t_f_n = None
            t_ptr_n = 0
            t_af_n = False
            t_min_n = 0

        st_n = M6State(
            h_n.reshape(B, N, self.cfg.d_grow).detach(), h[:, -1].float().detach(),
            ema_end.detach(), k_r.detach(), p_r.detach(),
            torch.ones(B, device=dev, dtype=torch.bool), ptr_n, fill_n, t0 + T,
            t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n,
        )
        return delta_mu, delta_ls, st_n

    def forward_step(
        self,
        h_cv_base: torch.Tensor,
        h_mv_base_slot: torch.Tensor,
        z_pair_base_slot: torch.Tensor,
        mu_base_slot: torch.Tensor,
        ls_base_slot: torch.Tensor,
        cv_f_rich: torch.Tensor,
        mv_f_rich_slot: torch.Tensor,
        pair_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: Optional[M6State] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, M6State]:
        B, C, _ = h_cv_base.shape
        Ms = int(h_mv_base_slot.shape[1])
        N = C + Ms
        dev, dt = h_cv_base.device, h_cv_base.dtype
        st = state if state is not None else self.init_state(B, C, Ms, dev, torch.float32)

        x0, on = self._embed_nodes(
            h_cv_base, h_mv_base_slot, mu_base_slot, ls_base_slot, cv_f_rich, mv_f_rich_slot, cv_mask, mm_slot
        )
        h0 = st.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_grow).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_grow).float(), h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, self.cfg.d_grow))) * on.to(dt)[..., None]
        dh = torch.where(st.has_prev.to(dev, torch.bool)[:, None, None], h - st.prev_h.to(dev, dt), torch.zeros_like(h)) * on.to(dt)[..., None]

        e_pipe, d_cv, ema_n, k_r, p_r, ptr_n, fill_n = self.edge_pipe.forward_step(
            h[:, :C], dh[:, :C], h[:, C:], dh[:, C:],
            mv_f_rich_slot[..., :16].to(dt), pair_prior_slot.to(dt),
            cv_mask.to(dt), mm_slot.to(dt), w_slot.to(dt), st,
        )
        pm = (cv_mask[:, :, None] * mm_slot[:, None, :]).to(dt)[..., None]
        e_cm = (e_pipe + self.z_base_proj(self.z_base_norm(z_pair_base_slot)).to(dt)) * pm

        x = torch.cat((h[:, :C] + d_cv, h[:, C:]), dim=1)
        on_s, key_log_mask, inv_c, inv_m, log_n = M6Policy._graph_aux_inputs(cv_mask, mm_slot, w_slot, x.dtype)
        hp_s = pair_prior_slot[..., 2]
        tk_list, tv_list, ti = [], [], 0
        for blk in self.blocks:
            if blk.temp_attn is not None:
                assert st.t_k_ring is not None and st.t_v_ring is not None and st.t_filled is not None
                x, kr, vr = blk.forward_step(
                    x, e_cm, hp_s, cv_mask, mm_slot, w_slot, on_s, key_log_mask, inv_c, inv_m, log_n,
                    st.t_k_ring[:, ti], st.t_v_ring[:, ti], st.t_ptr, st.t_filled, st.step_count,
                )
                assert kr is not None and vr is not None
                tk_list.append(kr)
                tv_list.append(vr)
                ti += 1
            else:
                x, _, _ = blk.forward_step(x, e_cm, hp_s, cv_mask, mm_slot, w_slot, on_s, key_log_mask, inv_c, inv_m, log_n)

        x = self.final_norm(x) * on_s.to(x.dtype)[..., None]
        h_mv_grow = x[:, C:]
        delta_mu = self.grow_mu_out(h_mv_grow)[..., 0] * mm_slot.to(x.dtype)
        delta_ls = self.grow_ls_out(h_mv_grow)[..., 0] * mm_slot.to(x.dtype)

        if tk_list:
            W = self.cfg.temp_window
            assert st.t_filled is not None
            t_k_n = torch.stack(tk_list, dim=0).transpose(0, 1).detach()
            t_v_n = torch.stack(tv_list, dim=0).transpose(0, 1).detach()
            t_f_n = (st.t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
            t_ptr_n = (int(st.t_ptr) + 1) % W
            t_min_n = min(W if st.t_all_full else int(st.t_min_filled) + 1, W)
            t_af_n = bool(st.t_all_full) or (t_min_n >= W)
        else:
            t_k_n = t_v_n = t_f_n = None
            t_ptr_n = 0
            t_af_n = False
            t_min_n = 0

        st_n = M6State(
            h_n.reshape(B, N, self.cfg.d_grow).detach(), h.float().detach(),
            ema_n.detach(), k_r.detach(), p_r.detach(),
            torch.ones(B, device=dev, dtype=torch.bool), ptr_n, fill_n, st.step_count + 1,
            t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n,
        )
        return delta_mu, delta_ls, st_n


# ==============================================================================
# 4. Single Unified Pure-Neural Policy (`M7Policy`)
# ==============================================================================
class M7Policy(nn.Module):
    """Single unified pure-neural AIO M.7 (`OmniGrow`) policy (`self.base` + `self.grow`)."""

    def __init__(self, cfg: Optional[M7Config] = None, *, freeze_base: bool = False) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else M7Config()
        assert self.cfg.base_cfg is not None
        self.base: AIOM2Net = _instantiate_base_net(self.cfg.base_cfg)
        self.grow: OmniGrowResidualBranch = OmniGrowResidualBranch(self.cfg)
        self._freeze_base: bool = False
        self.set_freeze_base(freeze_base)

    def set_freeze_base(self, freeze: bool) -> None:
        self._freeze_base = bool(freeze)
        for p in self.base.parameters():
            p.requires_grad_(not self._freeze_base)
        if self._freeze_base:
            self.base.eval()

    @property
    def freeze_base(self) -> bool:
        return self._freeze_base

    def train(self, mode: bool = True) -> "M7Policy":
        super().train(mode)
        if self._freeze_base:
            self.base.eval()
        return self

    def _collapse_pair(
        self,
        mu_slot: torch.Tensor,
        ls_slot: torch.Tensor,
        h_mv_slot: torch.Tensor,
        dual_b: Optional[torch.Tensor],
        mm_slot: torch.Tensor,
        mm_phys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dual_b is not None:
            mu_p, ls_p, _, _ = self.base.planner._collapse_dual_outputs(
                mu_slot, ls_slot, h_mv_slot, [], dual_b, mm_slot
            )
            return mu_p, ls_p
        return mu_slot * mm_phys.to(mu_slot.dtype), ls_slot

    def forward_seq(
        self,
        cv_f_base: torch.Tensor,
        mv_f_base: torch.Tensor,
        pair_base: torch.Tensor,
        cv_f_rich: torch.Tensor,
        mv_f_rich: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: Optional[torch.Tensor] = None,
        *,
        pair_is_signed: bool = True,
        force_dual: bool = False,
        grow_state: Optional[M6State] = None,
        grad_ckpt: bool = False,
        base_grad_ckpt: bool | int | str = False,
    ) -> dict[str, Any]:
        """Full sequence forward returning both combined `(mu_phys, log_std_phys)` and base `(mu_base_phys, log_std_base_phys)`."""
        base_grad = (
            torch.is_grad_enabled()
            and (not self._freeze_base)
            and any(p.requires_grad for p in self.base.parameters())
        )
        with torch.set_grad_enabled(base_grad):
            base_pre = self.base.forward_seq_pre_collapse(
                cv_f_base, mv_f_base, pair_base, cv_mask, mv_mask,
                dual_mv=dual_mv, pair_is_signed=pair_is_signed,
                canonical_sign=(s_sign if dual_mv is not None else None),
                force_dual=force_dual,
                grad_ckpt=(base_grad_ckpt if base_grad else False),
            )

        mu_b_can = base_pre["mu_slot"]
        ls_b_can = base_pre["log_std_slot"]
        h_cv_b = base_pre["h_cv"]
        h_mv_b_can = base_pre["h_mv_slot"]
        zp_b_can = base_pre["z_pair_slot"]
        mm_slot_can = base_pre["mv_mask_slot"]
        mw_slot_can = base_pre["mv_weight_slot"]
        dual_b = base_pre["dual_b"]
        use_dual = bool(base_pre["use_dual"])
        mm_phys = base_pre["mm_phys"]

        mv_r_can, prior_can, w_slot_can = _expand_rich_inputs_to_slots(
            mv_f_rich, pair_prior, mv_mask, dual_b, mm_slot_can, mw_slot_can, pair_is_signed=pair_is_signed
        )

        # In 2x dual mode, run grow's recurrent/temporal layers in time-invariant physical slots `[+phys, -phys]`
        if use_dual:
            h_mv_in = _swap_mv_slots(h_mv_b_can, s_sign, -2)
            zp_in = _swap_mv_slots(zp_b_can, s_sign, -2)
            mu_b_in = _swap_mv_slots(mu_b_can, s_sign, -1)
            ls_b_in = _swap_mv_slots(ls_b_can, s_sign, -1)
            mv_r_in = _swap_mv_slots(mv_r_can, s_sign, -2)
            prior_in = _swap_mv_slots(prior_can, s_sign, -2)
            mm_in = _swap_mv_slots(mm_slot_can, s_sign, -1)
            w_in = _swap_mv_slots(w_slot_can, s_sign, -1)
        else:
            h_mv_in, zp_in, mu_b_in, ls_b_in = h_mv_b_can, zp_b_can, mu_b_can, ls_b_can
            mv_r_in, prior_in, mm_in, w_in = mv_r_can, prior_can, mm_slot_can, w_slot_can

        d_mu_g, d_ls_g, next_grow_st = self.grow.forward_seq(
            h_cv_b, h_mv_in, zp_in, mu_b_in, ls_b_in,
            cv_f_rich, mv_r_in, prior_in, cv_mask, mm_in, w_in,
            state=grow_state, grad_ckpt=grad_ckpt,
        )
        d_mu_can = _swap_mv_slots(d_mu_g, s_sign, -1) if use_dual else d_mu_g
        d_ls_can = _swap_mv_slots(d_ls_g, s_sign, -1) if use_dual else d_ls_g

        mm_sc_f = mm_slot_can.float()
        mu_slot = mu_b_can.float() + d_mu_can.float() * mm_sc_f
        ls_slot = (ls_b_can.float() + d_ls_can.float()).clamp(LOG_STD_MIN, LOG_STD_MAX) * mm_sc_f + (-2.1) * (1.0 - mm_sc_f)

        mu_phys, ls_phys = self._collapse_pair(mu_slot, ls_slot, h_mv_b_can, dual_b, mm_sc_f, mm_phys)
        mu_base_phys, ls_base_phys = self._collapse_pair(
            mu_b_can.float(), ls_b_can.float(), h_mv_b_can, dual_b, mm_sc_f, mm_phys
        )
        a_can = torch.tanh(mu_phys) * mm_phys.float()
        a_pub = a_can * s_sign.float()
        return {
            "mu_phys": mu_phys,
            "log_std_phys": ls_phys,
            "a_can": a_can,
            "a_pub": a_pub,
            "mu_base_phys": mu_base_phys,
            "log_std_base_phys": ls_base_phys,
            "delta_mu_phys": mu_phys - mu_base_phys,
            "grow_state": next_grow_st,
        }

    def forward_step(
        self,
        cv_f_base: torch.Tensor,
        mv_f_base: torch.Tensor,
        pair_base: torch.Tensor,
        cv_f_rich: torch.Tensor,
        mv_f_rich: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: Optional[torch.Tensor] = None,
        state: Optional[M7State] = None,
        *,
        pair_is_signed: bool = True,
        force_dual: bool = False,
    ) -> dict[str, Any]:
        """Single-step O(W) forward matching `forward_seq` and `AIOM2Net.forward_step` (bit-exact at Step 0)."""
        B, C, _ = cv_f_base.shape
        M = int(mv_f_base.shape[1])
        base_st = state.base if state is not None else None
        grow_st = state.grow if state is not None else None
        grow_ss = state.grow_slot_sign if state is not None else None

        base_pre, next_base_st = self.base.forward_step_pre_collapse(
            cv_f_base, mv_f_base, pair_base, cv_mask, mv_mask, base_st,
            dual_mv=dual_mv, pair_is_signed=pair_is_signed,
            canonical_sign=(s_sign if dual_mv is not None else None),
            force_dual=force_dual,
        )

        mu_b_can = base_pre["mu_slot"]
        ls_b_can = base_pre["log_std_slot"]
        h_cv_b = base_pre["h_cv"]
        h_mv_b_can = base_pre["h_mv_slot"]
        zp_b_can = base_pre["z_pair_slot"]
        mm_slot_can = base_pre["mv_mask_slot"]
        mw_slot_can = base_pre["mv_weight_slot"]
        dual_b = base_pre["dual_b"]
        use_dual = bool(base_pre["use_dual"])
        mm_phys = base_pre["mm_phys"]

        if use_dual and grow_st is not None and int(grow_st.k_ring.shape[1]) == M:
            grow_st = _expand_m6_state_to_dual(grow_st, C, M, grow_ss)

        mv_r_can, prior_can, w_slot_can = _expand_rich_inputs_to_slots(
            mv_f_rich, pair_prior, mv_mask, dual_b, mm_slot_can, mw_slot_can, pair_is_signed=pair_is_signed
        )

        if use_dual:
            h_mv_in = _swap_mv_slots(h_mv_b_can, s_sign, -2)
            zp_in = _swap_mv_slots(zp_b_can, s_sign, -2)
            mu_b_in = _swap_mv_slots(mu_b_can, s_sign, -1)
            ls_b_in = _swap_mv_slots(ls_b_can, s_sign, -1)
            mv_r_in = _swap_mv_slots(mv_r_can, s_sign, -2)
            prior_in = _swap_mv_slots(prior_can, s_sign, -2)
            mm_in = _swap_mv_slots(mm_slot_can, s_sign, -1)
            w_in = _swap_mv_slots(w_slot_can, s_sign, -1)
        else:
            h_mv_in, zp_in, mu_b_in, ls_b_in = h_mv_b_can, zp_b_can, mu_b_can, ls_b_can
            mv_r_in, prior_in, mm_in, w_in = mv_r_can, prior_can, mm_slot_can, w_slot_can

        d_mu_g, d_ls_g, next_grow_st = self.grow.forward_step(
            h_cv_b, h_mv_in, zp_in, mu_b_in, ls_b_in,
            cv_f_rich, mv_r_in, prior_in, cv_mask, mm_in, w_in,
            state=grow_st,
        )
        d_mu_can = _swap_mv_slots(d_mu_g, s_sign, -1) if use_dual else d_mu_g
        d_ls_can = _swap_mv_slots(d_ls_g, s_sign, -1) if use_dual else d_ls_g

        mm_sc_f = mm_slot_can.float()
        mu_slot = mu_b_can.float() + d_mu_can.float() * mm_sc_f
        ls_slot = (ls_b_can.float() + d_ls_can.float()).clamp(LOG_STD_MIN, LOG_STD_MAX) * mm_sc_f + (-2.1) * (1.0 - mm_sc_f)

        mu_phys, ls_phys = self._collapse_pair(mu_slot, ls_slot, h_mv_b_can, dual_b, mm_sc_f, mm_phys)
        mu_base_phys, ls_base_phys = self._collapse_pair(
            mu_b_can.float(), ls_b_can.float(), h_mv_b_can, dual_b, mm_sc_f, mm_phys
        )
        a_can = torch.tanh(mu_phys) * mm_phys.float()
        a_pub = a_can * s_sign.float()
        next_state = M7State(
            base=next_base_st,
            grow=next_grow_st,
            grow_slot_sign=(s_sign.detach().clone() if not use_dual else None),
        )
        return {
            "mu_phys": mu_phys,
            "log_std_phys": ls_phys,
            "a_can": a_can,
            "a_pub": a_pub,
            "mu_base_phys": mu_base_phys,
            "log_std_base_phys": ls_base_phys,
            "delta_mu_phys": mu_phys - mu_base_phys,
            "state": next_state,
        }

    @staticmethod
    def clone_expand_state(state: Optional[M7State], K: int) -> Optional[M7State]:
        """Clone each unit in `M7State` into `K` independent parallel rollout branches."""
        if state is None:
            return None
        k_int = int(K)
        base_exp: Optional[PolicyStateM2] = None
        if state.base is not None:
            B_orig = int(state.base.ms_ema.e1.shape[0])
            N_st = int(state.base.ms_ema.e1.shape[1])
            idx_b = torch.arange(B_orig, device=state.base.gru_h.device, dtype=torch.long)
            base_exp = clone_expand_policy_state_m2(state.base, idx_b, k_int, B_orig=B_orig, N=N_st)
        grow_exp = M6Policy.clone_expand_state(state.grow, k_int) if state.grow is not None else None
        ss_exp = state.grow_slot_sign.repeat_interleave(k_int, dim=0).contiguous() if state.grow_slot_sign is not None else None
        return M7State(base=base_exp, grow=grow_exp, grow_slot_sign=ss_exp)

    @staticmethod
    def reset_state_rows(state: Optional[M7State], mask: torch.Tensor) -> Optional[M7State]:
        """Zero out recurrent state for rows where `mask == True`."""
        if state is None:
            return None
        rm_any = bool(mask.any().item())
        if not rm_any:
            return state
        grow_r = M6Policy.reset_state_rows(state.grow, mask) if state.grow is not None else None
        b = state.base
        base_r: Optional[PolicyStateM2] = None
        if b is not None:
            B = int(b.ms_ema.e1.shape[0])
            N_st = int(b.ms_ema.e1.shape[1])
            rm = mask.to(device=b.gru_h.device, dtype=torch.bool).reshape(B)

            def _z0(t: torch.Tensor) -> torch.Tensor:
                return torch.where(rm.reshape(B, *([1] * (t.ndim - 1))), torch.zeros_like(t), t)

            nl, _, d = b.gru_h.shape
            gh = _z0(b.gru_h.reshape(nl, B, N_st, d).transpose(0, 1)).transpose(0, 1).reshape(nl, B * N_st, d).contiguous()
            ms = type(b.ms_ema)(e1=_z0(b.ms_ema.e1), e2=_z0(b.ms_ema.e2))
            p0 = (
                type(b.pair0)(
                    ema=_z0(b.pair0.ema), km_ring=_z0(b.pair0.km_ring),
                    prev_cv=_z0(b.pair0.prev_cv), prev_mv=_z0(b.pair0.prev_mv),
                    ptr=b.pair0.ptr, filled=b.pair0.filled,
                )
                if b.pair0 is not None else None
            )
            pm = (
                type(b.pair_mid)(
                    ema=_z0(b.pair_mid.ema), km_ring=_z0(b.pair_mid.km_ring),
                    prev_cv=_z0(b.pair_mid.prev_cv), prev_mv=_z0(b.pair_mid.prev_mv),
                    ptr=b.pair_mid.ptr, filled=b.pair_mid.filled,
                )
                if b.pair_mid is not None else None
            )
            pp = (
                type(b.pipe)(mv_ring=_z0(b.pipe.mv_ring), ptr=b.pipe.ptr, filled=b.pipe.filled)
                if b.pipe is not None else None
            )
            gr = _z0(b.gram_ema) if b.gram_ema is not None else None
            new_ls = []
            for lc in b.layers:
                _, H, W, dh = lc.k_ring.shape
                kr = _z0(lc.k_ring.reshape(B, N_st, H, W, dh)).reshape(B * N_st, H, W, dh).contiguous()
                vr = _z0(lc.v_ring.reshape(B, N_st, H, W, dh)).reshape(B * N_st, H, W, dh).contiguous()
                new_ls.append(
                    type(lc)(
                        k_ring=kr, v_ring=vr,
                        k_lag_ring=_z0(lc.k_lag_ring), v_lag_ring=_z0(lc.v_lag_ring),
                        ptr=lc.ptr, filled=lc.filled, lag_ptr=lc.lag_ptr,
                        w_lag_ring=_z0(lc.w_lag_ring) if lc.w_lag_ring is not None else None,
                    )
                )
            base_r = PolicyStateM2(
                gru_h=gh, ms_ema=ms, pair0=p0, pair_mid=pm, pipe=pp, gram_ema=gr,
                layers=new_ls, step=b.step,
                slot_sign=(_z0(b.slot_sign) if b.slot_sign is not None else None),
                last_on=(_z0(b.last_on) if b.last_on is not None else None),
            )
        ss_r = None
        if state.grow_slot_sign is not None:
            rm_ss = mask.to(device=state.grow_slot_sign.device, dtype=torch.bool).reshape(-1)
            ss_r = torch.where(rm_ss[:, None], torch.ones_like(state.grow_slot_sign), state.grow_slot_sign)
        return M7State(base=base_r, grow=grow_r, grow_slot_sign=ss_r)


# ==============================================================================
# 5. Clean Deploy Checkpoint I/O & OmniPlan Base Loader
# ==============================================================================
def _assert_clean_m7_state_dict(state_dict: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("M.7 deploy state_dict must be a non-empty Mapping")
    clean: dict[str, torch.Tensor] = {}
    for raw_k, val in state_dict.items():
        k = str(raw_k).replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
            if frag in k.lower():
                raise ValueError(f"Deploy checkpoint rejected: forbidden training-only key {k!r} (matched {frag!r})")
        if not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected tensor weight for key {k!r}, got {type(val).__name__}")
        clean[k] = val
    return clean


def export_m7_deploy_state_dict(policy: M7Policy) -> dict[str, torch.Tensor]:
    if not isinstance(policy, M7Policy):
        raise TypeError(f"export_m7_deploy_state_dict expects M7Policy, got {type(policy).__name__}")
    return _assert_clean_m7_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})


def save_m7_checkpoint(
    policy: M7Policy,
    path: Union[str, Path],
    *,
    checkpoint_step: Optional[int] = None,
    meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": M7_ARCH_VERSION,
        "model_name": m7_model_name(policy),
        "params": m7_param_count(policy),
        "grow_params": m7_grow_param_count(policy),
        "config": policy.cfg.to_dict(),
        "state_dict": export_m7_deploy_state_dict(policy),
    }
    if checkpoint_step is not None:
        payload["checkpoint_step"] = int(checkpoint_step)
    if meta:
        for mk in meta:
            if any(frag in str(mk).lower() for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS):
                raise ValueError(f"Forbidden training-only metadata key {mk!r}")
        payload["meta"] = dict(meta)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


def load_m7_checkpoint(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> tuple[M7Policy, dict[str, Any]]:
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"M.7 deploy checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint in {ckpt_path}, got {type(raw).__name__}")
    if str(raw.get("arch") or "") != M7_ARCH_VERSION:
        raise ValueError(f"Checkpoint {ckpt_path} arch={raw.get('arch')!r} != {M7_ARCH_VERSION!r}")
    for top_k in raw:
        if any(frag in str(top_k).lower() for frag in (*FORBIDDEN_DEPLOY_KEY_FRAGMENTS, "optimizer", "wrapper", "ema_state")):
            raise ValueError(f"Checkpoint {ckpt_path} contains forbidden training-only section {top_k!r}")
    if "config" not in raw or "state_dict" not in raw:
        raise ValueError(f"Checkpoint {ckpt_path} missing required 'config' or 'state_dict'")
    cfg = M7Config.from_dict(raw["config"])
    pol = M7Policy(cfg)
    pol.load_state_dict(_assert_clean_m7_state_dict(raw["state_dict"]), strict=True)
    pol.to(torch.device(device)).eval()
    return pol, {
        "arch": str(raw.get("arch") or M7_ARCH_VERSION),
        "model_name": str(raw.get("model_name") or m7_model_name(pol)),
        "params": int(raw.get("params") or m7_param_count(pol)),
        "grow_params": int(raw.get("grow_params") or m7_grow_param_count(pol)),
        "checkpoint_step": raw.get("checkpoint_step"),
        "config": cfg.to_dict(),
        "path": str(ckpt_path),
    }


def extract_base_cfg_from_ckpt(base_ckpt: Union[str, Path]) -> dict[str, Any]:
    """Read `policy_cfg` from an `AIO M.2 OmniPlan` `.pt` file or HF snapshot directory."""
    p = Path(base_ckpt).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Base OmniPlan checkpoint not found: {p}")
    if p.is_dir():
        cfg_p = p / "config.json"
        if not cfg_p.is_file():
            raise FileNotFoundError(f"Base OmniPlan dir missing config.json: {cfg_p}")
        doc = json.loads(cfg_p.read_text(encoding="utf-8"))
        return _normalize_base_cfg(doc["policy_cfg"])
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ck, Mapping) or "policy_cfg" not in ck:
        raise ValueError(f"Base OmniPlan checkpoint {p} missing 'policy_cfg'")
    return _normalize_base_cfg(ck["policy_cfg"])


def load_base_omniplan_into_m7(
    policy: M7Policy,
    base_ckpt: Union[str, Path],
    *,
    prefer_ema: bool = True,
) -> dict[str, Any]:
    """Load `AIO M.2 OmniPlan` weights (`.pt` or HF safetensors dir) cleanly into `policy.base`."""
    p = Path(base_ckpt).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Base OmniPlan checkpoint not found: {p}")
    if p.is_dir():
        sf_p = p / "model.safetensors"
        if not sf_p.is_file():
            raise FileNotFoundError(f"Base OmniPlan dir missing model.safetensors: {sf_p}")
        from safetensors.torch import load_file as load_safetensors

        sd = load_safetensors(str(sf_p), device="cpu")
        policy.base.load_state_dict(_clean_state_dict_m2(sd), strict=True)
        return {"source": str(p), "used_ema": False}
    ck = torch.load(p, map_location="cpu", weights_only=False)
    used_ema = bool(prefer_ema and isinstance(ck, Mapping) and ck.get("policy_ema") is not None)
    sd_raw = ck["policy_ema"] if used_ema else ck["policy"]
    policy.base.load_state_dict(_clean_state_dict_m2(sd_raw), strict=True)
    return {"source": str(p), "used_ema": used_ema, "meta": ck.get("meta", {})}


__all__ = [
    "AIOM2Policy",
    "CF_M7",
    "DEFAULT_M7_BASE_CFG",
    "FORBIDDEN_DEPLOY_KEY_FRAGMENTS",
    "M7Config",
    "M7ObsTracker",
    "M7Policy",
    "M7State",
    "M7_ARCH_VERSION",
    "M7_SIZES",
    "MF_M7_BASE",
    "MF_M7_RICH",
    "OmniGrowResidualBranch",
    "export_m7_deploy_state_dict",
    "extract_base_cfg_from_ckpt",
    "extract_m7_step_features",
    "flip_mv_feat_m7",
    "load_base_omniplan_into_m7",
    "load_m7_checkpoint",
    "m7_grow_param_count",
    "m7_model_name",
    "m7_param_count",
    "save_m7_checkpoint",
]
