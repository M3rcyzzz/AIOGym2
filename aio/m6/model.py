"""AIO M.6 Core Pure-Neural Architecture (`M6Policy`) & Separate Train-Only `M6AuxPhysicsHeads`.

Constitutional guarantees:
  - 100% pure dense PyTorch ops (`GRU`, 15-bin gapless causal lag memory, in-flight MV pipe,
    `L` per-tick edge-biased fully coupled `CV<->MV<->MV<->CV` graph attention + SwiGLU blocks).
  - ZERO `RunningStandardize`, ZERO `mu_center`, ZERO `amp_brake`, ZERO slow-path freeze,
    ZERO formulas, ZERO Python loops over CVs/MVs.
  - Exact `forward_seq == step` bit-parity (`< 1e-4` in FP32) and exact dual-slot MV odd symmetry.
  - `M6AuxPhysicsHeads` is structurally separate from `M6Policy` and impossible to leak to deploy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from aio.dense_apc import RMSNorm, _to_tensor, symlog
from aio.m2_net import (
    CF_M2,
    DEFAULT_LAG_BINS_M2,
    MF_M3,
    _aggregate_bins_seq,
    _aggregate_bins_step,
    _build_bin_matrix,
    _swap_mv_slots,
    encode_public_obs_m2_dual,
    expand_dual_mv_inputs,
    resolve_lag_bins,
)

CF_M6: int = CF_M2
MF_M6: int = MF_M3
M6_ARCH_VERSION: str = "aio.m6.pure_graph/1.0"
LOG_STD_MIN, LOG_STD_MAX, LOG_STD_INIT_BIAS = -4.0, 0.5, -1.8
FORBIDDEN_DEPLOY_KEY_FRAGMENTS: tuple[str, ...] = ("aux", "critic", "oracle", "privileged", "sysid")

# (d_ch, d_edge, n_layers, n_heads) with head_dim = 64
M6_SIZES: dict[str, tuple[int, int, int, int]] = {
    "small": (320, 96, 4, 5),
    "base": (512, 128, 6, 8),
    "large": (640, 160, 6, 10),
    "xl": (768, 192, 6, 12),
    "flagship": (1536, 320, 8, 24),
}
M6_SIZE_DFF: dict[str, int] = {"flagship": 3104}
M6_SIZE_DFF_NO_TEMPORAL: dict[str, int] = {"flagship": 3760}


def _resolve_n_kv_heads(n_heads: int) -> int:
    target = max(1, int(n_heads) // 4)
    for h in range(max(2, target), 0, -1):
        if int(n_heads) % h == 0:
            return h
    return 1


def _default_d_ff(d_ch: int, *, use_temporal: bool = True) -> int:
    mult = 2.8 if use_temporal else 3.2
    return max(64, ((int(round(mult * d_ch)) + 32) // 64) * 64)


@dataclass(frozen=True)
class M6Config:
    size: str = "large"
    d_ch: int = 0
    d_edge: int = 0
    n_layers: int = 0
    n_heads: int = 0
    d_ff: int = 0
    k_per_bin: int = 4
    k_pipe: int = 8
    max_lag: int = 128
    fast_gamma: float = 0.88
    slow_gamma: float = 0.985
    use_nominal_slew: bool = True
    use_temporal: bool = True
    temp_window: int = 128
    selective_graph: bool = False

    def __post_init__(self) -> None:
        if self.size in M6_SIZES:
            sd, sde, sl, sh = M6_SIZES[self.size]
        elif self.d_ch > 0 and self.d_edge > 0 and self.n_layers > 0 and self.n_heads > 0:
            sd, sde, sl, sh = self.d_ch, self.d_edge, self.n_layers, self.n_heads
        else:
            raise ValueError(f"Unknown M6 size={self.size!r}; expected one of {tuple(M6_SIZES)} or explicit dims")
        d_ch, d_edge = (self.d_ch or sd), (self.d_edge or sde)
        n_layers, n_heads = (self.n_layers or sl), (self.n_heads or sh)
        if d_ch % n_heads != 0:
            raise ValueError(f"d_ch={d_ch} must be divisible by n_heads={n_heads}")
        if (d_ch // n_heads) % 2 != 0:
            raise ValueError(f"head_dim={d_ch // n_heads} must be even for 1D RoPE")
        use_t = bool(self.use_temporal)
        dff_map = M6_SIZE_DFF if use_t else M6_SIZE_DFF_NO_TEMPORAL
        d_ff = self.d_ff if self.d_ff > 0 else dff_map.get(self.size, _default_d_ff(d_ch, use_temporal=use_t))
        for k, v in (("d_ch", d_ch), ("d_edge", d_edge), ("n_layers", n_layers), ("n_heads", n_heads), ("d_ff", d_ff), ("temp_window", max(1, int(self.temp_window)))):
            object.__setattr__(self, k, int(v))
        object.__setattr__(self, "use_temporal", use_t)
        object.__setattr__(self, "selective_graph", bool(self.selective_graph))

    @property
    def head_dim(self) -> int:
        return self.d_ch // self.n_heads

    @property
    def n_kv_heads(self) -> int:
        return _resolve_n_kv_heads(self.n_heads)

    @property
    def n_temp_layers(self) -> int:
        return (self.n_layers // 2) if self.use_temporal else 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M6Config":
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: data[k] for k in valid if k in data})


def m6_model_name(cfg: M6Config) -> str:
    return f"aio-m6-{cfg.size}-d{cfg.d_ch}-l{cfg.n_layers}"


def m6_param_count(cfg_or_model: Union[M6Config, nn.Module]) -> int:
    if isinstance(cfg_or_model, nn.Module):
        return sum(p.numel() for p in cfg_or_model.parameters())
    with torch.device("meta"):
        return sum(p.numel() for p in M6Policy(cfg_or_model).parameters())


# ==============================================================================
# 1. Odd-Symmetric, Drift-Free Public Feature Extraction (Reusing aio/m2_net.py)
# ==============================================================================
@dataclass
class M6ObsTracker:
    """Per-unit causal tracker for `prev_y`, `prev_tgt`, `prev_u`, `prev_act`."""

    prev_y: torch.Tensor
    prev_tgt: torch.Tensor
    prev_u: torch.Tensor
    prev_act: torch.Tensor
    has_prev: torch.Tensor

    def detach(self) -> "M6ObsTracker":
        return M6ObsTracker(self.prev_y.detach(), self.prev_tgt.detach(), self.prev_u.detach(), self.prev_act.detach(), self.has_prev.detach())

    def with_prev_act(self, prev_act: torch.Tensor) -> "M6ObsTracker":
        pa = prev_act.detach().to(device=self.prev_u.device, dtype=self.prev_u.dtype).clone()
        return M6ObsTracker(self.prev_y, self.prev_tgt, self.prev_u, pa, self.has_prev)

    def reset_rows(self, mask: torch.Tensor) -> "M6ObsTracker":
        rm = mask.to(device=self.has_prev.device, dtype=torch.bool).reshape(-1)
        z = lambda t: torch.where(rm[:, None], torch.zeros_like(t), t)  # noqa: E731
        return M6ObsTracker(z(self.prev_y), z(self.prev_tgt), z(self.prev_u), z(self.prev_act), self.has_prev & (~rm))


def _as_batched(val: Any, dev: torch.device, dtype: torch.dtype, unbatched: bool, ndim_b: int = 2) -> torch.Tensor:
    t = _to_tensor(val, dev, dtype)
    return t.unsqueeze(0) if (unbatched and t.ndim == ndim_b - 1) else t


def extract_m6_step_features(
    obs: Mapping[str, Any],
    prev_state: Optional[M6ObsTracker] = None,
    *,
    units: str = "normalized",
    use_nominal_slew: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, M6ObsTracker]:
    """Extract batched odd-symmetric public M.6 step features via `aio.m2_net.encode_public_obs_m2_dual`.

    Returns `(cv_feat (B,C,24), mv_feat (B,M,16), pair_prior (B,C,M,3), cv_mask (B,C),
    mv_mask (B,M), s_sign (B,M), dual_mv (B,M), next_obs_tracker)`.
    """
    ref = obs["cv_value"]
    dev = torch.device(device) if device is not None else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu"))
    work_dt = torch.float64 if str(units).strip().lower() == "physical" else dtype

    y_raw = _to_tensor(obs["cv_value"], dev, work_dt)
    unbatched = y_raw.ndim == 1
    y = y_raw.unsqueeze(0) if unbatched else y_raw
    tgt = _as_batched(obs["cv_target"], dev, work_dt, unbatched)
    known = _as_batched(obs["cv_known"], dev, work_dt, unbatched) > 0.5

    obs_eff: dict[str, Any] = dict(obs)
    if all(obs.get(k) is not None for k in ("mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi", "mv_write_point_slew_nom")):
        obs_eff["mv_pos"] = obs["mv_write_point_pos"]
        obs_eff["mv_lo"] = obs["mv_write_point_lo"]
        obs_eff["mv_hi"] = obs["mv_write_point_hi"]
        obs_eff["mv_slew_nom"] = obs["mv_write_point_slew_nom"]
        obs_eff["mv_slew"] = obs["mv_write_point_slew"] if obs.get("mv_write_point_slew") is not None else obs["mv_write_point_slew_nom"]
        if obs.get("mv_write_point_prev_pos") is not None:
            obs_eff["mv_prev_pos"] = obs["mv_write_point_prev_pos"]
        if obs.get("mv_write_point_achieved") is not None:
            obs_eff["mv_achieved"] = obs["mv_write_point_achieved"]
    if obs.get("mv_ach_known") is not None and obs.get("mv_ach_same_dim") is not None:
        ak_eff = ((_as_batched(obs["mv_ach_known"], dev, work_dt, unbatched) > 0.5) & (_as_batched(obs["mv_ach_same_dim"], dev, work_dt, unbatched) > 0.5)).to(work_dt)
        obs_eff["mv_ach_known"] = ak_eff[0] if unbatched else ak_eff

    u = _as_batched(obs_eff["mv_pos"], dev, work_dt, unbatched)
    B, M = u.shape
    has_prev = prev_state.has_prev.to(dev, torch.bool) if prev_state is not None else torch.zeros(B, device=dev, dtype=torch.bool)
    for k_prev, cur, tr_attr in (("cv_prev", y, "prev_y"), ("cv_prev_target", tgt, "prev_tgt"), ("mv_prev_pos", u, "prev_u")):
        if obs_eff.get(k_prev) is None:
            val = torch.where(has_prev[:, None], getattr(prev_state, tr_attr).to(dev, work_dt), cur) if prev_state is not None else cur
            obs_eff[k_prev] = val[0] if unbatched else val
    prev_act_in = None
    if prev_state is not None:
        pa = torch.where(has_prev[:, None], prev_state.prev_act.to(dev, work_dt), torch.zeros((B, M), device=dev, dtype=work_dt))
        prev_act_in = pa[0] if unbatched else pa

    cv_f, mv_f, pair_raw, cm, mm, s_sign, dual_mv, pair_is_signed = encode_public_obs_m2_dual(
        obs_eff, prev_act_in, device=dev, dtype=work_dt, units=units, mv_dim=MF_M6, use_nominal_slew=use_nominal_slew
    )
    if unbatched:
        cv_f, mv_f, pair_raw, cm, mm, s_sign, dual_mv = (t.unsqueeze(0) for t in (cv_f, mv_f, pair_raw, cm, mm, s_sign, dual_mv))

    edge_m = cm[:, :, None] * mm[:, None, :]
    gs = _as_batched(obs["gain_sign"], dev, work_dt, unbatched)
    pairing_t = _as_batched(obs["pairing"], dev, work_dt, unbatched, ndim_b=3)
    pair_clean = (pair_raw if pair_is_signed else pair_raw * (gs.abs() > 0.5).to(work_dt)[:, None, :]) * edge_m
    pair_known = (pair_clean.abs() > 0.5).to(work_dt) * edge_m
    has_prior = ((pair_clean.abs() > 0.5) | ((pairing_t.abs() * edge_m) > 0.5)).to(work_dt) * edge_m
    pair_prior = torch.stack((pair_clean, pair_known, has_prior), dim=-1)

    next_y = torch.where(known, y, prev_state.prev_y.to(dev, work_dt) if prev_state is not None else y)
    next_tr = M6ObsTracker(next_y.detach().to(dtype), tgt.detach().to(dtype), u.detach().to(dtype), torch.zeros((B, M), device=dev, dtype=dtype), torch.ones(B, device=dev, dtype=torch.bool))
    return cv_f.to(dtype), mv_f.to(dtype), pair_prior.to(dtype), cm.to(dtype), mm.to(dtype), s_sign.to(dtype), dual_mv.to(torch.bool), next_tr


def _expand_m6_dual_slots(
    mv_feat: torch.Tensor, pair_prior: torch.Tensor, mv_mask: torch.Tensor, dual_mv: torch.Tensor, s_sign: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand `M` physical MVs to `2*M` physical orientation slots `[+phys, -phys]` with exact odd symmetry."""
    mv_slot, pair_clean_slot, mm_slot, w_slot = expand_dual_mv_inputs(
        mv_feat, pair_prior[..., 0], mv_mask, dual_mv, pair_is_signed=True
    )
    mm_neg = mm_slot[..., mv_mask.shape[-1] :]
    ev_pos = pair_prior[..., 1:3]
    prior_slot = torch.cat((pair_clean_slot.unsqueeze(-1), torch.cat((ev_pos, ev_pos * mm_neg[..., None, :, None]), dim=-2)), dim=-1)
    # Place canonical known-negative MVs into `-phys` slots so recurrent state is time-invariant across blind<->known flips
    return (
        _swap_mv_slots(mv_slot, s_sign, -2),
        _swap_mv_slots(prior_slot, s_sign, -2),
        _swap_mv_slots(mm_slot, s_sign, -1),
        _swap_mv_slots(w_slot, s_sign, -1),
    )


# ==============================================================================
# 2. Recurrent State (`M6State`) — Batch-First Tensors + Sliding-Window KV Cache
# ==============================================================================
@dataclass
class M6State:
    gru_h: torch.Tensor                        # (B, C + M_slots, d_ch)
    prev_h: torch.Tensor                       # (B, C + M_slots, d_ch)
    edge_ema: torch.Tensor                     # (B, C, M_slots, c_ema)
    k_ring: torch.Tensor                       # (B, M_slots, max_lag + 1, k_per_bin)
    pipe_ring: torch.Tensor                    # (B, M_slots, max_lag + 1, k_pipe)
    has_prev: torch.Tensor                     # (B,) bool
    ptr: int
    filled: int
    step_count: int = 0
    t_k_ring: Optional[torch.Tensor] = None    # (B, n_temp, N, W_temp, n_kv_heads, head_dim)
    t_v_ring: Optional[torch.Tensor] = None    # (B, n_temp, N, W_temp, n_kv_heads, head_dim)
    t_filled: Optional[torch.Tensor] = None    # (B,) long in [0, W_temp]
    t_ptr: int = 0

    def _map(self, fn: Callable[[torch.Tensor], torch.Tensor], has_prev: Optional[torch.Tensor] = None) -> "M6State":
        return M6State(
            fn(self.gru_h), fn(self.prev_h), fn(self.edge_ema), fn(self.k_ring), fn(self.pipe_ring),
            fn(self.has_prev) if has_prev is None else has_prev, self.ptr, self.filled, self.step_count,
            fn(self.t_k_ring) if self.t_k_ring is not None else None,
            fn(self.t_v_ring) if self.t_v_ring is not None else None,
            fn(self.t_filled) if self.t_filled is not None else None,
            self.t_ptr,
        )

    def detach(self) -> "M6State":
        return self._map(lambda t: t.detach())

    def clear_short_term_context(self, *, keep_plant_memory: bool = True) -> "M6State":
        return M6State(
            torch.zeros_like(self.gru_h), torch.zeros_like(self.prev_h),
            self.edge_ema.detach().clone() if keep_plant_memory else torch.zeros_like(self.edge_ema),
            torch.zeros_like(self.k_ring), torch.zeros_like(self.pipe_ring),
            torch.zeros_like(self.has_prev), 0, 0, 0,
            torch.zeros_like(self.t_k_ring) if self.t_k_ring is not None else None,
            torch.zeros_like(self.t_v_ring) if self.t_v_ring is not None else None,
            torch.zeros_like(self.t_filled) if self.t_filled is not None else None,
            0,
        )


# ==============================================================================
# 3. Single 15-Bin Gapless Causal Edge Memory + In-Flight Pipeline
# ==============================================================================
class GaplessEdgePipeM6(nn.Module):
    """Bit-exact 15-bin gapless causal cross-correlation edge memory + in-flight MV move pipeline."""

    def __init__(self, cfg: M6Config) -> None:
        super().__init__()
        self.d_ch, self.d_edge = cfg.d_ch, cfg.d_edge
        self.selective_graph: bool = bool(cfg.selective_graph)
        self.lag_bins = resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=cfg.max_lag)
        self.n_bins = len(self.lag_bins)
        self.max_lag = max(hi for _, hi in self.lag_bins)
        self.k_p, self.k_pipe = cfg.k_per_bin, cfg.k_pipe
        self.d_raw, self.c_ema, self.d_pipe = self.n_bins * self.k_p, 2 * self.n_bins * self.k_p, self.n_bins * self.k_pipe

        self.qn, self.qdn, self.kn, self.kdn = RMSNorm(self.d_ch), RMSNorm(self.d_ch), RMSNorm(self.d_ch), RMSNorm(self.d_ch)
        self.q_cur, self.q_dif = nn.Linear(self.d_ch, self.d_raw, bias=False), nn.Linear(self.d_ch, self.d_raw, bias=False)
        self.k_cur, self.k_dif = nn.Linear(self.d_ch, self.k_p, bias=False), nn.Linear(self.d_ch, self.k_p, bias=False)
        self.cv_gate = nn.Linear(self.d_ch, 1)
        nn.init.zeros_(self.cv_gate.weight)
        nn.init.constant_(self.cv_gate.bias, 0.5)

        init_logits = torch.empty(self.c_ema, dtype=torch.float32)
        init_logits[: self.d_raw] = math.log(cfg.fast_gamma / (1.0 - cfg.fast_gamma))
        init_logits[self.d_raw :] = math.log(cfg.slow_gamma / (1.0 - cfg.slow_gamma))
        self.decay_logits = nn.Parameter(init_logits)

        self.edge_proj = nn.Sequential(nn.Linear(self.c_ema + 3, self.d_edge), RMSNorm(self.d_edge), nn.SiLU(), nn.Linear(self.d_edge, self.d_edge))
        nn.init.normal_(self.edge_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.edge_proj[-1].bias)
        self.axial_mix = nn.Sequential(
            nn.Linear(3 * self.d_edge, self.d_edge),
            RMSNorm(self.d_edge),
            nn.SiLU(),
            nn.Linear(self.d_edge, self.d_edge),
        )
        nn.init.zeros_(self.axial_mix[-1].weight)
        nn.init.zeros_(self.axial_mix[-1].bias)
        self.edge_out_norm = RMSNorm(self.d_edge)

        self.pipe_mv_norm = RMSNorm(MF_M6)
        self.mv_pipe_proj = nn.Linear(MF_M6, self.k_pipe, bias=False)
        self.pipe_edge_norm = RMSNorm(self.d_edge)
        self.pipe_edge_kern = nn.Linear(self.d_edge, self.d_pipe, bias=False)
        nn.init.normal_(self.pipe_edge_kern.weight, std=0.05)
        self.pipe_out = nn.Sequential(nn.Linear(self.d_pipe, self.d_ch), RMSNorm(self.d_ch), nn.SiLU(), nn.Linear(self.d_ch, self.d_ch))
        nn.init.normal_(self.pipe_out[-1].weight, std=0.005 / math.sqrt(max(1.0, float(self.d_ch) / 256.0)))
        nn.init.zeros_(self.pipe_out[-1].bias)

        self.register_buffer("_lo_t", torch.tensor([a for a, _ in self.lag_bins], dtype=torch.long), persistent=False)
        self.register_buffer("_hi_t", torch.tensor([b for _, b in self.lag_bins], dtype=torch.long), persistent=False)
        self.register_buffer("_scale_mean", torch.tensor([1.0 / float(b - a + 1) for a, b in self.lag_bins], dtype=torch.float32), persistent=False)
        self.register_buffer("_scale_sqrt", torch.tensor([1.0 / math.sqrt(float(b - a + 1)) for a, b in self.lag_bins], dtype=torch.float32), persistent=False)
        self.register_buffer("_ar_lags", torch.arange(1, self.max_lag + 1, dtype=torch.long), persistent=False)
        self.register_buffer("_bin_mean", _build_bin_matrix(self.lag_bins, self.max_lag, mode="mean"), persistent=False)
        self.register_buffer("_bin_sqrt", _build_bin_matrix(self.lag_bins, self.max_lag, mode="sqrt_sum"), persistent=False)

        if self.selective_graph:
            self.pipe_sel_norm: Optional[RMSNorm] = RMSNorm(self.d_edge)
            self.pipe_sel: Optional[nn.Linear] = nn.Linear(self.d_edge, 1, bias=True)
            nn.init.normal_(self.pipe_sel.weight, std=0.02)
            nn.init.constant_(self.pipe_sel.bias, -3.5)
            self.pipe_sel_prior: Optional[nn.Parameter] = nn.Parameter(torch.full((), 5.5, dtype=torch.float32))
            self.pipe_null: Optional[nn.Parameter] = nn.Parameter(torch.full((), -0.5, dtype=torch.float32))
        else:
            self.pipe_sel_norm = None
            self.pipe_sel = None
            self.pipe_sel_prior = None
            self.pipe_null = None

    def _gammas(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits.float()).clamp(0.45, 0.998)

    def _proj_qkm(
        self, h_cv: torch.Tensor, dh_cv: torch.Tensor, h_mv: torch.Tensor, dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor, cv_mask: torch.Tensor, mm_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qn_c = self.qn(h_cv)
        q = torch.tanh(self.q_cur(qn_c) + self.q_dif(self.qdn(dh_cv))).reshape(*h_cv.shape[:-1], self.n_bins, self.k_p)
        q_g = q * torch.sigmoid(self.cv_gate(qn_c)).unsqueeze(-1) * cv_mask[..., None, None]
        k = torch.tanh(self.k_cur(self.kn(h_mv)) + self.k_dif(self.kdn(dh_mv))) * mm_slot[..., None]
        m = torch.tanh(self.mv_pipe_proj(self.pipe_mv_norm(mv_feat_slot))) * mm_slot[..., None]
        return q_g, k, m

    def _extract_prefix(self, ring: torch.Tensor, ptr: int, filled: int) -> torch.Tensor:
        offsets = torch.arange(self.max_lag, 0, -1, device=ring.device, dtype=torch.long)
        pref = ring.index_select(2, (ptr - offsets) % (self.max_lag + 1)).permute(0, 2, 1, 3)
        return pref * (offsets <= filled).to(pref.dtype)[None, :, None, None]

    def _finish_edge_pipe(
        self, ema: torch.Tensor, pair_prior_slot: torch.Tensor, m_bins: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, dt: torch.dtype,
        *, return_sel_logits: bool = False,
    ) -> Union[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        pm = (cv_mask[..., :, None] * mm_slot[..., None, :]).to(dt)[..., None]
        e_cm = self.edge_proj(torch.cat((ema.to(dt), pair_prior_slot.to(dt)), dim=-1)) * pm
        e_f = e_cm.float()
        z_pipe: Optional[torch.Tensor] = None
        if self.selective_graph:
            assert (
                self.pipe_sel_norm is not None
                and self.pipe_sel is not None
                and self.pipe_sel.bias is not None
                and self.pipe_sel_prior is not None
                and self.pipe_null is not None
            )
            with torch.amp.autocast(device_type=e_cm.device.type, enabled=False):
                edge_m_f = (cv_mask.float() > 0.5).float()[..., :, None] * (mm_slot.float() > 0.5).float()[..., None, :]
                hp_f = pair_prior_slot[..., 2].float()
                ws_f = w_slot.float()
                e_sel_f = self.pipe_sel_norm(e_f).float()
                z_pipe = (
                    F.linear(e_sel_f, self.pipe_sel.weight.float(), self.pipe_sel.bias.float())[..., 0]
                    + self.pipe_sel_prior.float() * hp_f
                )
                g_pipe = torch.sigmoid(z_pipe).square() * edge_m_f
                g_null_pipe = torch.sigmoid(self.pipe_null.float()).square()
                w_pipe_c2m = g_pipe / (g_pipe.sum(dim=-2, keepdim=True) + g_null_pipe + 1e-8)
                g_pipe_m = g_pipe * ws_f[..., None, :]
                w_pipe_m2c = g_pipe_m / (g_pipe_m.sum(dim=-1, keepdim=True) + g_null_pipe + 1e-8)
                e_cv_ctx = (e_f * w_pipe_c2m[..., None]).sum(dim=-3, keepdim=True).to(dt)
                e_mv_ctx = (e_f * w_pipe_m2c[..., None]).sum(dim=-2, keepdim=True).to(dt)
            e_cm = (e_cm + self.axial_mix(torch.cat((e_cm, e_cv_ctx.expand_as(e_cm), e_mv_ctx.expand_as(e_cm)), dim=-1))) * pm
            e_cm = self.edge_out_norm(e_cm) * pm
            w_kern = self.pipe_edge_kern(self.pipe_edge_norm(e_cm)).to(dt) * pm
            with torch.amp.autocast(device_type=e_cm.device.type, enabled=False):
                pipe_raw = torch.einsum(
                    "...ij,...ijd,...jd->...id",
                    w_pipe_m2c,
                    w_kern.float(),
                    (m_bins.to(dt) * mm_slot.to(dt)[..., None]).float(),
                )
        else:
            inv_c = cv_mask.float().sum(dim=-1).clamp_min(1.0).reciprocal()[..., None, None, None]
            inv_m = w_slot.float().sum(dim=-1).clamp_min(1.0).reciprocal()[..., None, None, None]
            e_cv_ctx = ((e_f * cv_mask.float()[..., :, None, None]).sum(dim=-3, keepdim=True) * inv_c).to(dt)
            e_mv_ctx = ((e_f * w_slot.float()[..., None, :, None]).sum(dim=-2, keepdim=True) * inv_m).to(dt)
            e_cm = (e_cm + self.axial_mix(torch.cat((e_cm, e_cv_ctx.expand_as(e_cm), e_mv_ctx.expand_as(e_cm)), dim=-1))) * pm
            e_cm = self.edge_out_norm(e_cm) * pm
            w_kern = self.pipe_edge_kern(self.pipe_edge_norm(e_cm)).to(dt) * pm
            pipe_raw = torch.einsum("...ijd,...jd->...id", w_kern.float(), (m_bins.to(dt) * w_slot.to(dt)[..., None]).float()) * inv_m[..., 0]
        delta_h_cv = self.pipe_out(symlog(pipe_raw).to(dt)) * cv_mask[..., None]
        if return_sel_logits:
            return e_cm, delta_h_cv, z_pipe
        return e_cm, delta_h_cv

    def forward_seq(
        self, h_cv: torch.Tensor, dh_cv: torch.Tensor, h_mv: torch.Tensor, dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor, pair_prior_slot: torch.Tensor, cv_mask: torch.Tensor,
        mm_slot: torch.Tensor, w_slot: torch.Tensor, state: Optional[M6State], *, ema_block: int = 128,
        return_sel_logits: bool = False,
    ) -> tuple[Any, ...]:
        B, T, C, _ = h_cv.shape
        Ms, dev, dt = h_mv.shape[2], h_cv.device, h_cv.dtype
        q_g, k, m_t = self._proj_qkm(h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot)

        if state is not None:
            k_pref = self._extract_prefix(state.k_ring, state.ptr, state.filled).to(dev, torch.float32)
            p_pref = self._extract_prefix(state.pipe_ring, state.ptr, state.filled).to(dev, torch.float32)
            e_carry, prev_filled = state.edge_ema.to(dev, torch.float32), state.filled
        else:
            k_pref = torch.zeros(B, self.max_lag, Ms, self.k_p, device=dev, dtype=torch.float32)
            p_pref = torch.zeros(B, self.max_lag, Ms, self.k_pipe, device=dev, dtype=torch.float32)
            e_carry, prev_filled = torch.zeros(B, C, Ms, self.c_ema, device=dev, dtype=torch.float32), 0

        k_pad, p_pad = torch.cat((k_pref, k.float()), dim=1), torch.cat((p_pref, m_t.float()), dim=1)
        k_bins = _aggregate_bins_seq(k_pad, T, self.max_lag, self._lo_t, self._hi_t, self._scale_mean)
        m_bins = _aggregate_bins_seq(p_pad, T, self.max_lag, self._lo_t, self._hi_t, self._scale_sqrt).reshape(B, T, Ms, self.d_pipe)

        pm_f = (cv_mask[..., :, None] * mm_slot[..., None, :]).float()
        psi = (q_g.float().unsqueeze(3) * k_bins.unsqueeze(2)).reshape(B, T, C, Ms, self.d_raw) * pm_f[..., None]
        gam = self._gammas()
        omg, d_raw, n_p = 1.0 - gam, self.d_raw, B * C * Ms
        e_all = e_carry.reshape(n_p, self.c_ema).transpose(0, 1).contiguous()
        e_cf, e_cs, gam_f, gam_s, omg_f, omg_s = e_all[:d_raw], e_all[d_raw:], gam[:d_raw], gam[d_raw:], omg[:d_raw], omg[d_raw:]

        chunks, cached_lc, mats = [], -1, None
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for s0 in range(0, T, ema_block):
                lc = min(s0 + ema_block, T) - s0
                u_mat = psi[:, s0 : s0 + lc].permute(4, 0, 2, 3, 1).reshape(d_raw, n_p, lc)
                if lc != cached_lc:
                    ar = torch.arange(lc, device=dev, dtype=torch.long)
                    diff = ar[:, None] - ar[None, :]
                    d_cl = diff.clamp_min(0).float()
                    causal = diff >= 0
                    mt_f = ((gam_f[:, None, None] ** d_cl[None]) * omg_f[:, None, None]).masked_fill(~causal[None], 0.0).transpose(1, 2).contiguous()
                    mt_s = ((gam_s[:, None, None] ** d_cl[None]) * omg_s[:, None, None]).masked_fill(~causal[None], 0.0).transpose(1, 2).contiguous()
                    mats = (mt_f, mt_s, (gam_f[:, None] ** (ar.float() + 1.0)[None]).unsqueeze(1), (gam_s[:, None] ** (ar.float() + 1.0)[None]).unsqueeze(1))
                    cached_lc = lc
                assert mats is not None
                ef_m, es_m = torch.bmm(u_mat, mats[0]) + e_cf.unsqueeze(-1) * mats[2], torch.bmm(u_mat, mats[1]) + e_cs.unsqueeze(-1) * mats[3]
                e_cf, e_cs = ef_m[:, :, -1], es_m[:, :, -1]
                chunks.append(torch.cat((ef_m, es_m), dim=0).reshape(self.c_ema, B, C, Ms, lc).permute(1, 4, 2, 3, 0))

        e_seq = torch.cat(chunks, dim=1)
        e_end = torch.cat((e_cf, e_cs), dim=0).transpose(0, 1).reshape(B, C, Ms, self.c_ema)
        w_p = self.max_lag + 1
        k_ring = torch.zeros(B, Ms, w_p, self.k_p, device=dev, dtype=torch.float32)
        p_ring = torch.zeros(B, Ms, w_p, self.k_pipe, device=dev, dtype=torch.float32)
        k_ring[:, :, : self.max_lag] = k_pad[:, -self.max_lag :].permute(0, 2, 1, 3)
        p_ring[:, :, : self.max_lag] = p_pad[:, -self.max_lag :].permute(0, 2, 1, 3)
        if return_sel_logits:
            e_cm, delta_h_cv, z_pipe = self._finish_edge_pipe(
                e_seq, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt, return_sel_logits=True
            )
            return e_cm, delta_h_cv, e_end, k_ring, p_ring, self.max_lag % w_p, min(prev_filled + T, self.max_lag), z_pipe
        e_cm, delta_h_cv = self._finish_edge_pipe(e_seq, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
        return e_cm, delta_h_cv, e_end, k_ring, p_ring, self.max_lag % w_p, min(prev_filled + T, self.max_lag)

    def forward_step(
        self, h_cv: torch.Tensor, dh_cv: torch.Tensor, h_mv: torch.Tensor, dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor, pair_prior_slot: torch.Tensor, cv_mask: torch.Tensor,
        mm_slot: torch.Tensor, w_slot: torch.Tensor, state: M6State,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        B, C, _ = h_cv.shape
        Ms, dt, w_p = h_mv.shape[1], h_cv.dtype, self.max_lag + 1
        q_g, k_cur, m_cur = self._proj_qkm(h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot)

        k_bins = _aggregate_bins_step(state.k_ring, state.ptr, state.filled, self.max_lag, self._ar_lags, self._bin_mean)
        m_bins = _aggregate_bins_step(state.pipe_ring, state.ptr, state.filled, self.max_lag, self._ar_lags, self._bin_sqrt).reshape(B, Ms, self.d_pipe)
        k_ring_n, p_ring_n = state.k_ring.clone(), state.pipe_ring.clone()
        k_ring_n[:, :, state.ptr], p_ring_n[:, :, state.ptr] = k_cur.float(), m_cur.float()

        pm_f = (cv_mask[:, :, None] * mm_slot[:, None, :]).float()
        psi = (q_g.float().unsqueeze(2) * k_bins.unsqueeze(1)).reshape(B, C, Ms, self.d_raw) * pm_f[..., None]
        gam = self._gammas()
        ema_next = gam * state.edge_ema.float() + (1.0 - gam) * torch.cat((psi, psi), dim=-1)
        e_cm, delta_h_cv = self._finish_edge_pipe(ema_next, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
        return e_cm, delta_h_cv, ema_next, k_ring_n, p_ring_n, (state.ptr + 1) % w_p, min(state.filled + 1, self.max_lag)


# ==============================================================================
# 4. Interleaved Causal RoPE Sliding-Window Temporal Attn & Coupled Graph Block
# ==============================================================================
def _apply_rope_1d(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t1, t2 = t.chunk(2, dim=-1)
    return torch.cat((t1 * cos - t2 * sin, t1 * sin + t2 * cos), dim=-1)


class CausalTemporalAttn(nn.Module):
    """Per-node causal sliding-window 1D-RoPE GQA self-attention with exact seq==step KV cache."""

    def __init__(self, d_ch: int, n_heads: int, window: int = 128, *, n_layers: int = 1) -> None:
        super().__init__()
        self.d_ch, self.n_heads, self.head_dim = d_ch, n_heads, d_ch // n_heads
        self.n_kv_heads = _resolve_n_kv_heads(n_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.window = max(1, int(window))
        res_scale = 1.0 / math.sqrt(2.0 * max(1, int(n_layers)))

        self.norm = RMSNorm(d_ch)
        self.q_proj = nn.Linear(d_ch, d_ch, bias=False)
        self.k_proj = nn.Linear(d_ch, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_ch, self.n_kv_heads * self.head_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_ch, d_ch, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(res_scale)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim)))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, pos: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        ang = pos.to(device=self._inv_freq.device, dtype=torch.float32)[:, None] * self._inv_freq[None, :]
        return ang.cos().to(dtype), ang.sin().to(dtype)

    def forward_seq(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        k_pref: Optional[torch.Tensor] = None,
        v_pref: Optional[torch.Tensor] = None,
        pref_filled: Optional[torch.Tensor] = None,
        t0: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, _ = x.shape
        H, H_kv, dh, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window
        dev, dt = x.device, x.dtype

        xn = self.norm(x)
        q = self.q_norm(self.q_proj(xn).reshape(B, T, N, H, dh)).permute(0, 2, 3, 1, 4)
        k = self.k_norm(self.k_proj(xn).reshape(B, T, N, H_kv, dh)).permute(0, 2, 3, 1, 4)
        v = self.v_proj(xn).reshape(B, T, N, H_kv, dh).permute(0, 2, 3, 1, 4)

        cos, sin = self._rope_cos_sin(torch.arange(t0, t0 + T, device=dev, dtype=torch.long), dt)
        q = _apply_rope_1d(q, cos[None, None, None], sin[None, None, None])
        k = _apply_rope_1d(k, cos[None, None, None], sin[None, None, None])

        if k_pref is not None and v_pref is not None and k_pref.shape[2] > 0:
            L_p = int(k_pref.shape[2])
            k_all = torch.cat((k_pref.to(device=dev, dtype=dt).permute(0, 1, 3, 2, 4), k), dim=3)
            v_all = torch.cat((v_pref.to(device=dev, dtype=dt).permute(0, 1, 3, 2, 4), v), dim=3)
        else:
            L_p = 0
            k_all, v_all = k, v

        L_k = L_p + T
        q_idx = torch.arange(T, device=dev, dtype=torch.long)[:, None] + L_p
        k_idx = torch.arange(L_k, device=dev, dtype=torch.long)[None, :]
        diff = q_idx - k_idx
        win_ok = (diff >= 0) & (diff < W)
        if L_p > 0 and pref_filled is not None and bool((pref_filled < L_p).any().item()):
            pf = pref_filled.to(device=dev, dtype=torch.long).clamp_max(L_p)
            k_valid = k_idx >= (L_p - pf[:, None])
            attn_mask = (win_ok[None, None, None] & k_valid[:, None, None, None, :]).expand(B, N, 1, T, L_k).reshape(B * N, 1, T, L_k)
        else:
            attn_mask = win_ok

        y = F.scaled_dot_product_attention(
            q.reshape(B * N, H, T, dh),
            k_all.reshape(B * N, H_kv, L_k, dh),
            v_all.reshape(B * N, H_kv, L_k, dh),
            attn_mask=attn_mask,
            enable_gqa=(self.n_rep > 1),
        )
        y = y.reshape(B, N, H, T, dh).permute(0, 3, 1, 2, 4).reshape(B, T, N, self.d_ch)
        x_out = x + self.out_proj(y) * on[..., None]

        # Pack last min(W, L_k) rotated keys/values chronologically into detached ring buffer of size W
        n_keep = min(W, L_k)
        k_ring = k_all.new_zeros(B, N, W, H_kv, dh)
        v_ring = v_all.new_zeros(B, N, W, H_kv, dh)
        k_ring[:, :, :n_keep] = k_all[:, :, :, -n_keep:].permute(0, 1, 3, 2, 4).detach()
        v_ring[:, :, :n_keep] = v_all[:, :, :, -n_keep:].permute(0, 1, 3, 2, 4).detach()
        return x_out, k_ring, v_ring

    def forward_step(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        t_ptr: int,
        t_filled: torch.Tensor,
        t0: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        H, H_kv, dh, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window
        dev, dt = x.device, x.dtype

        xn = self.norm(x)
        q = self.q_norm(self.q_proj(xn).reshape(B, N, H, dh)).unsqueeze(-2)
        k_cur = self.k_norm(self.k_proj(xn).reshape(B, N, H_kv, dh)).unsqueeze(-2)
        v_cur = self.v_proj(xn).reshape(B, N, H_kv, dh).unsqueeze(-2)

        cos, sin = self._rope_cos_sin(torch.tensor([t0], device=dev, dtype=torch.long), dt)
        q = _apply_rope_1d(q, cos[None, None, None], sin[None, None, None])
        k_cur = _apply_rope_1d(k_cur, cos[None, None, None], sin[None, None, None])

        k_ring_n = k_ring.to(device=dev, dtype=dt).clone()
        v_ring_n = v_ring.to(device=dev, dtype=dt).clone()
        k_ring_n[:, :, t_ptr] = k_cur.squeeze(-2)
        v_ring_n[:, :, t_ptr] = v_cur.squeeze(-2)

        filled_n = (t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
        if bool((filled_n == W).all().item()):
            attn_mask = None
        else:
            slot_age = (int(t_ptr) - torch.arange(W, device=dev, dtype=torch.long)) % W
            valid = slot_age[None, :] < filled_n[:, None]
            attn_mask = valid[:, None, None, None, :].expand(B, N, 1, 1, W).reshape(B * N, 1, 1, W)

        y = F.scaled_dot_product_attention(
            q.reshape(B * N, H, 1, dh),
            k_ring_n.permute(0, 1, 3, 2, 4).reshape(B * N, H_kv, W, dh),
            v_ring_n.permute(0, 1, 3, 2, 4).reshape(B * N, H_kv, W, dh),
            attn_mask=attn_mask,
            enable_gqa=(self.n_rep > 1),
        )
        y = y.reshape(B, N, self.d_ch)
        return x + self.out_proj(y) * on[..., None], k_ring_n.detach(), v_ring_n.detach()


class CoupledGraphBlock(nn.Module):
    """Optional Interleaved Causal Temporal Attn + Pre-RMSNorm Edge-Biased Coupled Graph Attn + SwiGLU."""

    def __init__(
        self, d_ch: int, d_edge: int, n_heads: int, d_ff: int, *,
        n_layers: int = 1, use_temporal: bool = False, temp_window: int = 128,
        selective_graph: bool = False,
    ) -> None:
        super().__init__()
        self.d_ch, self.n_heads, self.head_dim = d_ch, n_heads, d_ch // n_heads
        self.selective_graph: bool = bool(selective_graph)
        res_scale = 1.0 / math.sqrt(2.0 * max(1, int(n_layers)))
        self.temp_attn: Optional[CausalTemporalAttn] = (
            CausalTemporalAttn(d_ch, n_heads, window=temp_window, n_layers=n_layers) if use_temporal else None
        )
        self.norm_attn, self.norm_edge = RMSNorm(d_ch), RMSNorm(d_edge)
        self.qkv_proj, self.out_proj = nn.Linear(d_ch, 3 * d_ch, bias=False), nn.Linear(d_ch, d_ch, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.log_n_alpha = nn.Parameter(torch.full((n_heads,), 0.2))
        self.edge_to_bias_c2m = nn.Linear(d_edge, n_heads, bias=False)
        self.edge_to_bias_m2c = nn.Linear(d_edge, n_heads, bias=False)
        nn.init.normal_(self.edge_to_bias_c2m.weight, std=0.01)
        nn.init.normal_(self.edge_to_bias_m2c.weight, std=0.01)
        self.prior_bias_c2m = nn.Parameter(torch.full((n_heads,), 0.5))
        self.prior_bias_m2c = nn.Parameter(torch.full((n_heads,), 0.5))

        self.norm_bi = RMSNorm(d_ch)
        self.v_cv_proj, self.v_mv_proj = nn.Linear(d_ch, d_edge, bias=False), nn.Linear(d_ch, d_edge, bias=False)
        self.msg_c2m_out, self.msg_m2c_out = nn.Linear(d_edge, d_ch, bias=False), nn.Linear(d_edge, d_ch, bias=False)
        nn.init.normal_(self.msg_c2m_out.weight, std=0.02 * res_scale)
        nn.init.normal_(self.msg_m2c_out.weight, std=0.02 * res_scale)

        self.norm_ffn = RMSNorm(d_ch)
        self.ffn_gate_up = nn.Linear(d_ch, 2 * d_ff, bias=False)
        self.ffn_down = nn.Linear(d_ff, d_ch, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(res_scale)
            self.ffn_down.weight.mul_(res_scale)

        if self.selective_graph:
            self.sel_c2m: Optional[nn.Linear] = nn.Linear(d_edge, 1, bias=True)
            self.sel_m2c: Optional[nn.Linear] = nn.Linear(d_edge, 1, bias=True)
            nn.init.normal_(self.sel_c2m.weight, std=0.02)
            nn.init.constant_(self.sel_c2m.bias, -3.5)
            nn.init.normal_(self.sel_m2c.weight, std=0.02)
            nn.init.constant_(self.sel_m2c.bias, -3.5)
            self.sel_prior_c2m: Optional[nn.Parameter] = nn.Parameter(torch.full((), 5.5, dtype=torch.float32))
            self.sel_prior_m2c: Optional[nn.Parameter] = nn.Parameter(torch.full((), 5.5, dtype=torch.float32))
            self.null_c2m: Optional[nn.Parameter] = nn.Parameter(torch.full((), -0.5, dtype=torch.float32))
            self.null_m2c: Optional[nn.Parameter] = nn.Parameter(torch.full((), -0.5, dtype=torch.float32))
            self.attn_sink_k: Optional[nn.Parameter] = nn.Parameter(torch.zeros(n_heads, self.head_dim))
            nn.init.normal_(self.attn_sink_k, std=0.02)
            self.attn_sink_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(n_heads))
        else:
            self.sel_c2m = None
            self.sel_m2c = None
            self.sel_prior_c2m = None
            self.sel_prior_m2c = None
            self.null_c2m = None
            self.null_m2c = None
            self.attn_sink_k = None
            self.attn_sink_bias = None

    def _spatial_and_ffn(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
        *, return_sel_logits: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
        N_bt, C, Ms, _ = e_cm.shape
        N, H, dh = C + Ms, self.n_heads, self.head_dim

        qkv = self.qkv_proj(self.norm_attn(x)).reshape(N_bt, N, 3, H, dh)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        q_scale = (1.0 + F.softplus(self.log_n_alpha.float())[None, :, None, None] * log_n[:, None, None, None]).to(q.dtype)
        q, k = self.q_norm(q) * q_scale, self.k_norm(k)

        en = self.norm_edge(e_cm)
        hp = has_prior_slot.to(en.dtype)
        b_c2m = self.edge_to_bias_c2m(en).permute(0, 3, 1, 2) + self.prior_bias_c2m.to(en.dtype)[None, :, None, None] * hp[:, None, :, :]
        b_m2c = self.edge_to_bias_m2c(en).permute(0, 3, 2, 1) + self.prior_bias_m2c.to(en.dtype)[None, :, None, None] * hp.transpose(1, 2)[:, None, :, :]
        attn_bias = torch.cat(
            (torch.cat((b_c2m.new_zeros(N_bt, H, C, C), b_c2m), dim=-1), torch.cat((b_m2c, b_c2m.new_zeros(N_bt, H, Ms, Ms)), dim=-1)),
            dim=-2,
        ) + key_log_mask.to(b_c2m.dtype)
        if self.selective_graph:
            assert self.attn_sink_k is not None and self.attn_sink_bias is not None
            k_sink = self.k_norm(self.attn_sink_k).to(k.dtype)[None, :, None, :].expand(N_bt, H, 1, dh)
            v_sink = v.new_zeros(N_bt, H, 1, dh)
            k = torch.cat((k, k_sink), dim=-2)
            v = torch.cat((v, v_sink), dim=-2)
            log_n_phys = (cv_mask.float().sum(dim=-1) + w_slot.float().sum(dim=-1)).clamp_min(1.0).log()
            sink_bias = (self.attn_sink_bias.float()[None, :] + log_n_phys[:, None]).to(attn_bias.dtype)[:, :, None, None].expand(N_bt, H, N, 1)
            attn_bias = torch.cat((attn_bias, sink_bias), dim=-1)
        x = x + self.out_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias).transpose(1, 2).reshape(N_bt, N, self.d_ch)) * on[..., None]

        z_c2m: Optional[torch.Tensor] = None
        z_m2c: Optional[torch.Tensor] = None
        xb = self.norm_bi(x)
        if self.selective_graph:
            assert self.sel_c2m is not None and self.sel_m2c is not None
            assert self.sel_c2m.bias is not None and self.sel_m2c.bias is not None
            assert self.sel_prior_c2m is not None and self.sel_prior_m2c is not None
            assert self.null_c2m is not None and self.null_m2c is not None
            with torch.amp.autocast(device_type=en.device.type, enabled=False):
                en_f, hp_f = en.float(), hp.float()
                edge_m_f = (cv_mask.float() > 0.5).float()[..., :, None] * (mm_slot.float() > 0.5).float()[..., None, :]
                ws_f = w_slot.float()

                z_c2m = (
                    F.linear(en_f, self.sel_c2m.weight.float(), self.sel_c2m.bias.float())[..., 0]
                    + self.sel_prior_c2m.float() * hp_f
                )
                g_c2m = torch.sigmoid(z_c2m).square() * edge_m_f
                g_null_c2m = torch.sigmoid(self.null_c2m.float()).square()
                w_c2m = g_c2m / (g_c2m.sum(dim=-2, keepdim=True) + g_null_c2m + 1e-8)

                z_m2c = (
                    F.linear(en_f, self.sel_m2c.weight.float(), self.sel_m2c.bias.float())[..., 0]
                    + self.sel_prior_m2c.float() * hp_f
                )
                g_m2c = torch.sigmoid(z_m2c).square() * edge_m_f * ws_f[:, None, :]
                g_null_m2c = torch.sigmoid(self.null_m2c.float()).square()
                w_m2c = g_m2c / (g_m2c.sum(dim=-1, keepdim=True) + g_null_m2c + 1e-8)

            msg_c2m = torch.einsum("ncm,ncmd,ncd->nmd", w_c2m.to(en.dtype), en, self.v_cv_proj(xb[:, :C]) * cv_mask[..., None])
            msg_m2c = torch.einsum("ncm,ncmd,nmd->ncd", w_m2c.to(en.dtype), en, self.v_mv_proj(xb[:, C:]) * mm_slot[..., None])
        else:
            msg_c2m = torch.einsum("ncmd,ncd->nmd", en, self.v_cv_proj(xb[:, :C]) * cv_mask[..., None]) * inv_ncv
            msg_m2c = torch.einsum("ncmd,nmd->ncd", en, self.v_mv_proj(xb[:, C:]) * w_slot[..., None]) * inv_nmv
        x = x + torch.cat((self.msg_m2c_out(msg_m2c) * cv_mask[..., None], self.msg_c2m_out(msg_c2m) * mm_slot[..., None]), dim=1)

        gate, up = self.ffn_gate_up(self.norm_ffn(x)).chunk(2, dim=-1)
        x_out = x + self.ffn_down(F.silu(gate) * up) * on[..., None]
        if return_sel_logits:
            return x_out, z_c2m, z_m2c
        return x_out

    def forward(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
        k_pref: Optional[torch.Tensor] = None, v_pref: Optional[torch.Tensor] = None,
        pref_filled: Optional[torch.Tensor] = None, t0: int = 0,
        return_sel_logits: bool = False,
    ) -> tuple[Any, ...]:
        B, T, N, _ = x.shape
        C, Ms = e_cm.shape[1], e_cm.shape[2]
        k_r = v_r = None
        if self.temp_attn is not None:
            x, k_r, v_r = self.temp_attn.forward_seq(x, on, k_pref, v_pref, pref_filled, t0)
        if return_sel_logits:
            x_sp, z_c2m, z_m2c = self._spatial_and_ffn(
                x.reshape(B * T, N, self.d_ch), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n, return_sel_logits=True,
            )
            z_c2m_out = z_c2m.reshape(B, T, C, Ms) if z_c2m is not None else None
            z_m2c_out = z_m2c.reshape(B, T, C, Ms) if z_m2c is not None else None
            return x_sp.reshape(B, T, N, self.d_ch), k_r, v_r, z_c2m_out, z_m2c_out
        x_sp = self._spatial_and_ffn(
            x.reshape(B * T, N, self.d_ch), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n,
        )
        return x_sp.reshape(B, T, N, self.d_ch), k_r, v_r

    def forward_step(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
        k_ring: Optional[torch.Tensor] = None, v_ring: Optional[torch.Tensor] = None,
        t_ptr: int = 0, t_filled: Optional[torch.Tensor] = None, t0: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        k_r = v_r = None
        if self.temp_attn is not None:
            assert k_ring is not None and v_ring is not None and t_filled is not None
            x, k_r, v_r = self.temp_attn.forward_step(x, on, k_ring, v_ring, t_ptr, t_filled, t0)
        return self._spatial_and_ffn(x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n), k_r, v_r


# ==============================================================================
# 5. Deploy-Only Pure-Neural Policy (`M6Policy`) & Checkpoint I/O
# ==============================================================================
class M6Policy(nn.Module):
    """Standalone deploy-only AIO M.6 pure-neural policy (ZERO aux heads, critic, or formulas)."""

    def __init__(self, cfg: Optional[M6Config] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else M6Config()
        d = self.cfg.d_ch
        self.cv_proj, self.mv_proj = nn.Linear(CF_M6, d), nn.Linear(MF_M6, d)
        self.role_cv, self.role_mv = nn.Parameter(torch.empty(d)), nn.Parameter(torch.empty(d))
        nn.init.normal_(self.role_cv, std=0.02)
        nn.init.normal_(self.role_mv, std=0.02)

        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02 / math.sqrt(max(1.0, float(d) / 256.0)))

        self.edge_pipe = GaplessEdgePipeM6(self.cfg)
        self.blocks = nn.ModuleList(
            [
                CoupledGraphBlock(
                    d, self.cfg.d_edge, self.cfg.n_heads, self.cfg.d_ff,
                    n_layers=self.cfg.n_layers,
                    use_temporal=(self.cfg.use_temporal and (layer_idx % 2 == 1)),
                    temp_window=self.cfg.temp_window,
                    selective_graph=self.cfg.selective_graph,
                )
                for layer_idx in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(d)
        d_ro = min(256, d)
        self.mu_head = nn.Sequential(
            nn.Linear(d, d_ro, bias=False),
            RMSNorm(d_ro),
            nn.SiLU(),
            nn.Linear(d_ro, 1),
        )
        nn.init.normal_(self.mu_head[0].weight, std=1.0 / math.sqrt(float(d)))
        nn.init.normal_(self.mu_head[3].weight, std=0.02 / math.sqrt(float(d_ro)))
        nn.init.zeros_(self.mu_head[3].bias)
        self.log_std_head = nn.Linear(d, 1)
        ls_init_std = 0.02 / math.sqrt(float(d))
        nn.init.normal_(self.log_std_head.weight, std=ls_init_std)
        nn.init.constant_(self.log_std_head.bias, LOG_STD_INIT_BIAS)

    def init_state(self, B: int, C: int, M_slots: int, device: Union[str, torch.device], dtype: torch.dtype = torch.float32) -> M6State:
        dev, w_p = torch.device(device), self.edge_pipe.max_lag + 1
        n_t = self.cfg.n_temp_layers
        t_k = torch.zeros(B, n_t, C + M_slots, self.cfg.temp_window, self.cfg.n_kv_heads, self.cfg.head_dim, device=dev, dtype=dtype) if n_t > 0 else None
        t_v = torch.zeros(B, n_t, C + M_slots, self.cfg.temp_window, self.cfg.n_kv_heads, self.cfg.head_dim, device=dev, dtype=dtype) if n_t > 0 else None
        t_f = torch.zeros(B, device=dev, dtype=torch.long) if n_t > 0 else None
        return M6State(
            torch.zeros(B, C + M_slots, self.cfg.d_ch, device=dev, dtype=dtype),
            torch.zeros(B, C + M_slots, self.cfg.d_ch, device=dev, dtype=dtype),
            torch.zeros(B, C, M_slots, self.edge_pipe.c_ema, device=dev, dtype=dtype),
            torch.zeros(B, M_slots, w_p, self.edge_pipe.k_p, device=dev, dtype=dtype),
            torch.zeros(B, M_slots, w_p, self.edge_pipe.k_pipe, device=dev, dtype=dtype),
            torch.zeros(B, device=dev, dtype=torch.bool), 0, 0, 0, t_k, t_v, t_f, 0,
        )

    @staticmethod
    def clone_expand_state(state: M6State, K: int) -> M6State:
        return state._map(lambda t: t.repeat_interleave(int(K), dim=0).contiguous())

    @staticmethod
    def select_state(state: M6State, idx: torch.Tensor) -> M6State:
        i = idx.to(device=state.gru_h.device, dtype=torch.long)
        return state._map(lambda t: t[i].contiguous())

    @staticmethod
    def reset_state_rows(state: M6State, mask: torch.Tensor) -> M6State:
        rm = mask.to(device=state.gru_h.device, dtype=torch.bool).reshape(-1)
        return state._map(lambda t: torch.where(rm.reshape(-1, *([1] * (t.ndim - 1))), torch.zeros_like(t), t), has_prev=state.has_prev & (~rm))

    def _embed_nodes(
        self, cv_feat: torch.Tensor, mv_slot: torch.Tensor, cv_mask: torch.Tensor, mm_slot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x0 = torch.cat(((self.cv_proj(cv_feat) + self.role_cv) * cv_mask[..., None], (self.mv_proj(mv_slot) + self.role_mv) * mm_slot[..., None]), dim=-2)
        return x0, torch.cat((cv_mask, mm_slot), dim=-1)

    @staticmethod
    def _graph_aux_inputs(
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        on = torch.cat((cv_mask, mm_slot), dim=-1)
        w_all = torch.cat((cv_mask, w_slot), dim=-1)
        neg = -1e4 if dtype == torch.float16 else -1e9
        key_log_mask = torch.where((on > 0.5) & (w_all > 0.0), torch.log(w_all.float().clamp_min(1e-6)), torch.full_like(w_all.float(), neg))[:, None, None, :]
        inv_c = cv_mask.float().sum(dim=-1).clamp_min(1.0).reciprocal().to(dtype)[:, None, None]
        inv_m = w_slot.float().sum(dim=-1).clamp_min(1.0).reciprocal().to(dtype)[:, None, None]
        log_n = torch.log(on.float().sum(dim=-1).clamp_min(1.0) / 16.0).clamp_min(0.0)
        return on, key_log_mask, inv_c, inv_m, log_n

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
        return state.t_k_ring.to(dev).index_select(3, slots), state.t_v_ring.to(dev).index_select(3, slots), pf, L_p

    def _run_graph_blocks_seq(
        self, h_cv: torch.Tensor, h_mv: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, state: Optional[M6State],
        *, grad_ckpt: bool = False, return_sel_logits: bool = False,
    ) -> tuple[Any, ...]:
        B, T, C, _ = h_cv.shape
        Ms = h_mv.shape[2]
        dev, dt = h_cv.device, h_cv.dtype
        x = torch.cat((h_cv, h_mv), dim=2)
        cm_f, mm_f, ws_f = cv_mask.reshape(B * T, C), mm_slot.reshape(B * T, Ms), w_slot.reshape(B * T, Ms)
        e_f, hp_f = e_cm.reshape(B * T, C, Ms, self.cfg.d_edge), has_prior_slot.reshape(B * T, C, Ms)
        on_f, key_log_mask, inv_c, inv_m, log_n = self._graph_aux_inputs(cm_f, mm_f, ws_f, dt)
        on_seq = on_f.reshape(B, T, C + Ms)

        t0 = int(state.step_count) if state is not None else 0
        kp_all, vp_all, pf, L_p = self._extract_temp_prefix(state, dev) if self.cfg.n_temp_layers > 0 else (None, None, None, 0)
        use_ckpt = bool(grad_ckpt) and self.training and torch.is_grad_enabled()
        tk_list, tv_list, ti = [], [], 0
        sel_c2m_list: list[torch.Tensor] = []
        sel_m2c_list: list[torch.Tensor] = []
        for blk in self.blocks:
            has_t = blk.temp_attn is not None
            kp_l = kp_all[:, ti] if (has_t and kp_all is not None) else None
            vp_l = vp_all[:, ti] if (has_t and vp_all is not None) else None
            if return_sel_logits:
                if use_ckpt:
                    x, kr, vr, zc_l, zm_l = torch.utils.checkpoint.checkpoint(
                        blk, x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                        kp_l, vp_l, pf, t0, True, use_reentrant=False,
                    )
                else:
                    x, kr, vr, zc_l, zm_l = blk(
                        x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                        kp_l, vp_l, pf, t0, return_sel_logits=True,
                    )
                assert zc_l is not None and zm_l is not None
                sel_c2m_list.append(zc_l)
                sel_m2c_list.append(zm_l)
            else:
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

        x = self.final_norm(x) * on_seq[..., None]
        if tk_list:
            W = self.cfg.temp_window
            prev_f = state.t_filled.to(device=dev, dtype=torch.long) if (state is not None and state.t_filled is not None) else torch.zeros(B, device=dev, dtype=torch.long)
            t_k_n, t_v_n = torch.stack(tk_list, dim=1).detach(), torch.stack(tv_list, dim=1).detach()
            t_f_n = (prev_f + T).clamp_max(W)
            t_ptr_n = min(W, L_p + T) % W
        else:
            t_k_n = t_v_n = t_f_n = None
            t_ptr_n = 0
        if return_sel_logits:
            return (
                x[:, :, :C], x[:, :, C:], t_k_n, t_v_n, t_f_n, t_ptr_n,
                torch.stack(sel_c2m_list, dim=0), torch.stack(sel_m2c_list, dim=0),
            )
        return x[:, :, :C], x[:, :, C:], t_k_n, t_v_n, t_f_n, t_ptr_n

    def _run_graph_blocks_step(
        self, h_cv: torch.Tensor, h_mv: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, state: M6State,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], int]:
        C = h_cv.shape[1]
        x = torch.cat((h_cv, h_mv), dim=1)
        on, key_log_mask, inv_c, inv_m, log_n = self._graph_aux_inputs(cv_mask, mm_slot, w_slot, x.dtype)
        tk_list, tv_list, ti = [], [], 0
        for blk in self.blocks:
            if blk.temp_attn is not None:
                assert state.t_k_ring is not None and state.t_v_ring is not None and state.t_filled is not None
                x, kr, vr = blk.forward_step(
                    x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_c, inv_m, log_n,
                    state.t_k_ring[:, ti], state.t_v_ring[:, ti], state.t_ptr, state.t_filled, state.step_count,
                )
                assert kr is not None and vr is not None
                tk_list.append(kr)
                tv_list.append(vr)
                ti += 1
            else:
                x, _, _ = blk.forward_step(x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_c, inv_m, log_n)
        x = self.final_norm(x) * on[..., None]
        if tk_list:
            W = self.cfg.temp_window
            assert state.t_filled is not None
            t_k_n, t_v_n = torch.stack(tk_list, dim=1).detach(), torch.stack(tv_list, dim=1).detach()
            t_f_n = (state.t_filled.to(device=x.device, dtype=torch.long) + 1).clamp_max(W)
            t_ptr_n = (int(state.t_ptr) + 1) % W
        else:
            t_k_n = t_v_n = t_f_n = None
            t_ptr_n = 0
        return x[:, :C], x[:, C:], t_k_n, t_v_n, t_f_n, t_ptr_n

    def _readout(
        self, h_mv: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor, mm_slot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M = mv_mask.shape[-1]
        mu_s = _swap_mv_slots(self.mu_head(h_mv)[..., 0].float() * mm_slot.float(), s_sign, -1)
        ls_s = _swap_mv_slots(self.log_std_head(h_mv)[..., 0].float().clamp(LOG_STD_MIN, LOG_STD_MAX), s_sign, -1)
        dual_b, mm_f = dual_mv.to(mu_s.device, torch.bool) & (mv_mask > 0.5), mv_mask.float()
        mu_phys = torch.where(dual_b, 0.5 * (mu_s[..., :M] - mu_s[..., M:]), mu_s[..., :M]) * mm_f
        ls_phys = torch.where(dual_b, 0.5 * (ls_s[..., :M] + ls_s[..., M:]), ls_s[..., :M]) * mm_f + LOG_STD_INIT_BIAS * (1.0 - mm_f)
        a_can = torch.tanh(mu_phys) * mm_f
        return mu_phys, ls_phys, a_can, a_can * s_sign.float()

    def forward_seq(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor, cv_mask: torch.Tensor,
        mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor, state: Optional[M6State] = None,
        *, return_features: bool = False, return_aux: bool = False, grad_ckpt: bool = False,
    ) -> dict[str, Any]:
        B, T, C, _ = cv_feat.shape
        M, dev, dt = mv_feat.shape[2], cv_feat.device, cv_feat.dtype
        Ms, N = 2 * M, C + 2 * M
        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(mv_feat, pair_prior, mv_mask, dual_mv, s_sign)
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)

        h0 = state.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous() if state is not None else torch.zeros(1, B * N, self.cfg.d_ch, device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).transpose(1, 2).reshape(B * N, T, self.cfg.d_ch).float(), h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, T, self.cfg.d_ch).transpose(1, 2))) * on[..., None]

        h_p0 = torch.where(state.has_prev.to(dev)[:, None, None], state.prev_h.to(dev, dt), h[:, 0]) if state is not None else h[:, 0]
        dh = (h - torch.cat((h_p0[:, None], h[:, :-1]), dim=1)) * on[..., None]

        need_sel_aux = bool(return_aux) and self.cfg.selective_graph
        if need_sel_aux:
            e_cm, d_cv, ema_end, k_r, p_r, ptr_n, fill_n, z_pipe = self.edge_pipe.forward_seq(
                h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot, state,
                return_sel_logits=True,
            )
            h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, sel_c2m, sel_m2c = self._run_graph_blocks_seq(
                h[:, :, :C] + d_cv, h[:, :, C:], e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, state,
                grad_ckpt=grad_ckpt, return_sel_logits=True,
            )
        else:
            e_cm, d_cv, ema_end, k_r, p_r, ptr_n, fill_n = self.edge_pipe.forward_seq(
                h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot, state
            )
            h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n = self._run_graph_blocks_seq(
                h[:, :, :C] + d_cv, h[:, :, C:], e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, state, grad_ckpt=grad_ckpt
            )
            z_pipe = sel_c2m = sel_m2c = None
        mu_p, ls_p, a_can, a_pub = self._readout(h_mv_o, mv_mask, s_sign, dual_mv, mm_slot)
        st_n = M6State(
            h_n.reshape(B, N, self.cfg.d_ch).detach(), h[:, -1].float().detach(), ema_end.detach(), k_r.detach(), p_r.detach(),
            torch.ones(B, device=dev, dtype=torch.bool), ptr_n, fill_n, (state.step_count if state is not None else 0) + T,
            t_k_n, t_v_n, t_f_n, t_ptr_n,
        )
        out: dict[str, Any] = {"mu_phys": mu_p, "log_std_phys": ls_p, "a_can": a_can, "a_pub": a_pub, "state": st_n}
        if return_features:
            h_mv_can = _swap_mv_slots(h_mv_o, s_sign, -2)
            e_cm_can = _swap_mv_slots(e_cm, s_sign, -2)
            out["h_cv"] = h_cv_o
            out["h_mv_phys"] = h_mv_can[:, :, :M, :] * mv_mask[..., None].to(h_mv_o.dtype)
            out["e_cm_phys"] = e_cm_can[:, :, :, :M, :] * (cv_mask[:, :, :, None] * mv_mask[:, :, None, :])[..., None].to(e_cm.dtype)
        if need_sel_aux:
            assert z_pipe is not None and sel_c2m is not None and sel_m2c is not None
            out["aux"] = {
                "sel_logits_pipe": z_pipe,
                "sel_logits_c2m": sel_c2m,
                "sel_logits_m2c": sel_m2c,
            }
        return out

    def step(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor, cv_mask: torch.Tensor,
        mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor, state: Optional[M6State] = None,
    ) -> dict[str, Any]:
        B, C, _ = cv_feat.shape
        M, dev, dt = mv_feat.shape[1], cv_feat.device, cv_feat.dtype
        Ms, N = 2 * M, C + 2 * M
        st = state if state is not None else self.init_state(B, C, Ms, dev, torch.float32)
        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(mv_feat, pair_prior, mv_mask, dual_mv, s_sign)
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)

        h0 = st.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float(), h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, self.cfg.d_ch))) * on[..., None]
        dh = torch.where(st.has_prev.to(dev, torch.bool)[:, None, None], h - st.prev_h.to(dev, dt), torch.zeros_like(h)) * on[..., None]

        e_cm, d_cv, ema_n, k_r, p_r, ptr_n, fill_n = self.edge_pipe.forward_step(
            h[:, :C], dh[:, :C], h[:, C:], dh[:, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot, st
        )
        _, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n = self._run_graph_blocks_step(
            h[:, :C] + d_cv, h[:, C:], e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, st
        )
        mu_p, ls_p, a_can, a_pub = self._readout(h_mv_o, mv_mask, s_sign, dual_mv, mm_slot)
        st_n = M6State(
            h_n.reshape(B, N, self.cfg.d_ch).detach(), h.float().detach(), ema_n.detach(), k_r.detach(), p_r.detach(),
            torch.ones(B, device=dev, dtype=torch.bool), ptr_n, fill_n, st.step_count + 1,
            t_k_n, t_v_n, t_f_n, t_ptr_n,
        )
        return {"mu_phys": mu_p, "log_std_phys": ls_p, "a_can": a_can, "a_pub": a_pub, "state": st_n}

    def export_deploy_state_dict(self) -> dict[str, torch.Tensor]:
        return export_deploy_state_dict(self)

    def save_deploy_checkpoint(self, path: Union[str, Path], *, checkpoint_step: Optional[int] = None, meta: Optional[Mapping[str, Any]] = None) -> Path:
        return save_deploy_checkpoint(self, path, checkpoint_step=checkpoint_step, meta=meta)

    @classmethod
    def load_deploy_checkpoint(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> tuple["M6Policy", dict[str, Any]]:
        return load_deploy_checkpoint(path, device=device)


def _assert_clean_m6_state_dict(state_dict: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("M.6 deploy state_dict must be a non-empty Mapping")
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


def export_deploy_state_dict(policy: M6Policy) -> dict[str, torch.Tensor]:
    if not isinstance(policy, M6Policy):
        raise TypeError(f"export_deploy_state_dict expects M6Policy, got {type(policy).__name__}")
    return _assert_clean_m6_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})


def save_deploy_checkpoint(
    policy: M6Policy, path: Union[str, Path], *, checkpoint_step: Optional[int] = None, meta: Optional[Mapping[str, Any]] = None
) -> Path:
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": M6_ARCH_VERSION, "model_name": m6_model_name(policy.cfg),
        "params": m6_param_count(policy), "config": policy.cfg.to_dict(), "state_dict": export_deploy_state_dict(policy),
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


def load_deploy_checkpoint(path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> tuple[M6Policy, dict[str, Any]]:
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"M.6 deploy checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint in {ckpt_path}, got {type(raw).__name__}")
    for top_k in raw:
        if any(frag in str(top_k).lower() for frag in (*FORBIDDEN_DEPLOY_KEY_FRAGMENTS, "optimizer", "wrapper", "ema_state")):
            raise ValueError(f"Checkpoint {ckpt_path} contains forbidden training-only section {top_k!r}")
    if "config" not in raw or "state_dict" not in raw:
        raise ValueError(f"Checkpoint {ckpt_path} missing required 'config' or 'state_dict'")
    cfg = M6Config.from_dict(raw["config"])
    pol = M6Policy(cfg)
    pol.load_state_dict(_assert_clean_m6_state_dict(raw["state_dict"]), strict=True)
    pol.to(torch.device(device)).eval()
    return pol, {
        "arch": str(raw.get("arch") or M6_ARCH_VERSION), "model_name": str(raw.get("model_name") or m6_model_name(cfg)),
        "params": int(raw.get("params") or m6_param_count(pol)), "checkpoint_step": raw.get("checkpoint_step"),
        "config": cfg.to_dict(), "path": str(ckpt_path),
    }


# ==============================================================================
# 6. Separate Train-Only Auxiliary Physics Heads (`M6AuxPhysicsHeads`)
# ==============================================================================
class M6AuxPhysicsHeads(nn.Module):
    """Training-only physics supervision heads (NEVER embedded inside `M6Policy`)."""

    def __init__(self, d_ch: int, d_edge: int, d_pair_hidden: Optional[int] = None) -> None:
        super().__init__()
        d_h = int(d_pair_hidden) if d_pair_hidden is not None else max(64, int(d_edge))
        self.pair_norm = RMSNorm(d_edge)
        self.pair_mlp = nn.Sequential(nn.Linear(d_edge, d_h), nn.SiLU(), nn.Linear(d_h, 9))
        self.cv_mlp = nn.Sequential(nn.Linear(d_ch, max(64, d_ch // 2)), nn.SiLU(), nn.Linear(max(64, d_ch // 2), 4))
        self.mv_mlp = nn.Sequential(nn.Linear(d_ch, max(64, d_ch // 2)), nn.SiLU(), nn.Linear(max(64, d_ch // 2), 6))

    def forward(self, h_cv: torch.Tensor, h_mv_phys: torch.Tensor, e_cm_phys: torch.Tensor) -> dict[str, torch.Tensor]:
        pr = self.pair_mlp(self.pair_norm(e_cm_phys))
        pair_pred = torch.cat((torch.tanh(pr[..., 0:1]), pr[..., 1:2], torch.sigmoid(pr[..., 2:3]), pr[..., 3:9]), dim=-1)
        mr = self.mv_mlp(h_mv_phys)
        return {"pair_pred": pair_pred, "cv_pred": self.cv_mlp(h_cv), "mv_pred": torch.cat((torch.tanh(mr[..., :5]), mr[..., 5:6]), dim=-1)}


def _wmean(loss_elem: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    den = weight.sum()
    return torch.where(den > 1e-8, (loss_elem * weight).sum() / den.clamp_min(1e-8), torch.zeros_like(den))


def compute_aux_physics_loss(
    preds: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor], masks: Mapping[str, torch.Tensor], *, plan_coef: float = 0.8
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute M.2-proven physics aux loss (`5x` unpub edges, `1+4*rhp`, `1+3*frozen/stuck`, `t_rel>=12`)."""
    pp, cp, mp = preds["pair_pred"].float(), preds["cv_pred"].float(), preds["mv_pred"].float()
    dev = pp.device
    B, T, C, M, _ = pp.shape
    alive = masks["alive"].to(dev, torch.float32) if "alive" in masks else torch.ones(B, T, device=dev)
    cm, mm = masks["cv_mask"].to(dev, torch.float32) * alive[:, :, None], masks["mv_mask"].to(dev, torch.float32) * alive[:, :, None]
    pm = cm[:, :, :, None] * mm[:, :, None, :]

    t_rel = masks["t_rel"].to(dev) if "t_rel" in masks else torch.arange(T, device=dev)
    t_ge_12 = (t_rel >= 12).float()[None, :, None, None] if t_rel.ndim == 1 else (t_rel >= 12).float()[:, :, None, None]
    pm_id = pm * t_ge_12
    is_unpub = masks["is_unpub"].to(dev, torch.bool) if "is_unpub" in masks else (~masks["disclosed"].to(dev, torch.bool) if "disclosed" in masks else torch.ones((B, T, C, M), device=dev, dtype=torch.bool))
    hl = masks["has_linear"].to(dev, torch.float32) if "has_linear" in masks else torch.ones(B, device=dev)
    hl_cv = hl[:, None, None] if hl.ndim == 1 else hl[:, :, None]

    keff = targets["keff"].to(dev, torch.float32)
    act_k = (keff.abs() > 0.05).float()
    sgn_t = torch.where(act_k > 0.5, torch.sign(keff), torch.zeros_like(keff))
    logk_t = torch.log(keff.abs() + 1e-2)
    is_rhp = targets["is_rhp"].to(dev, torch.float32)
    is_fr = targets["is_frozen"].to(dev, torch.float32)
    is_st = targets["is_stuck"].to(dev, torch.float32)
    sprof = targets["sprof"].to(dev, torch.float32)

    l_sgn = _wmean(F.smooth_l1_loss(pp[..., 0], sgn_t, reduction="none"), pm_id * torch.where(is_unpub, 5.0, 1.0) * (0.3 + 2.0 * act_k))
    l_logk = _wmean(F.smooth_l1_loss(pp[..., 1], logk_t, reduction="none"), pm_id * act_k * torch.where(is_unpub, 2.5, 1.0))
    l_dead = _wmean(F.smooth_l1_loss(pp[..., 2], targets["dead_norm"].to(dev, torch.float32), reduction="none"), pm_id * hl_cv[..., None] * act_k)
    l_coup = _wmean(F.binary_cross_entropy_with_logits(pp[..., 3], act_k, reduction="none"), pm_id * torch.where(is_unpub, 2.0, 1.0))
    l_sprof = _wmean(F.smooth_l1_loss(pp[..., 4:8], sprof, reduction="none"), (pm_id * (0.25 + 1.5 * act_k) * torch.where(is_unpub, 2.0, 1.0))[..., None].expand_as(sprof))
    l_rhp = _wmean(F.binary_cross_entropy_with_logits(pp[..., 8], is_rhp, reduction="none"), pm_id * act_k * (1.0 + 4.0 * is_rhp))
    l_frozen = _wmean(F.binary_cross_entropy_with_logits(cp[..., 0], is_fr, reduction="none"), cm * (1.0 + 3.0 * is_fr))
    l_err = _wmean(F.smooth_l1_loss(cp[..., 1], targets["err_true"].to(dev, torch.float32), reduction="none"), cm)
    l_infl = _wmean(F.smooth_l1_loss(cp[..., 2], targets["in_flight_eff"].to(dev, torch.float32), reduction="none"), cm * hl_cv)
    l_dist = _wmean(F.smooth_l1_loss(cp[..., 3], targets["dist_eff"].to(dev, torch.float32), reduction="none"), cm * hl_cv)
    l_stuck = _wmean(F.binary_cross_entropy_with_logits(mp[..., 5], is_st, reduction="none"), mm * (1.0 + 3.0 * is_st))

    if plan_coef > 0.0 and "a_fut" in targets:
        a_fut = targets["a_fut"].to(dev, torch.float32)
        w_pl = masks["plan_mask"].to(dev, torch.float32) if "plan_mask" in masks else mm[..., None].expand_as(a_fut)
        l_plan = _wmean(F.smooth_l1_loss(mp[..., :5], a_fut, beta=0.10, reduction="none"), w_pl[..., None].expand_as(a_fut) if w_pl.ndim == 3 else w_pl)
    else:
        l_plan = torch.zeros((), device=dev)

    total = (
        2.2 * l_sgn + 0.8 * l_logk + 0.6 * l_dead + 0.4 * l_coup + 1.0 * l_sprof + 0.7 * l_rhp
        + 0.6 * l_frozen + 0.4 * l_err + 0.7 * l_infl + 0.35 * l_dist + 0.6 * l_stuck + float(plan_coef) * l_plan
    )
    with torch.no_grad():
        su = (keff.abs() > 0.25) & (pm_id > 0.5) & is_unpub
        u_cnt = float(su.sum().item())
        u_acc = float((((pp[..., 0] * sgn_t) > 0)[su].float().sum().item()) / u_cnt) if u_cnt > 0 else float("nan")
    return total, {
        "total": float(total.item()), "l_sgn": float(l_sgn.item()), "l_logk": float(l_logk.item()), "l_dead": float(l_dead.item()),
        "l_coup": float(l_coup.item()), "l_sprof": float(l_sprof.item()), "l_rhp": float(l_rhp.item()), "l_frozen": float(l_frozen.item()),
        "l_err": float(l_err.item()), "l_infl": float(l_infl.item()), "l_dist": float(l_dist.item()), "l_stuck": float(l_stuck.item()),
        "l_plan": float(l_plan.item()), "unpub_sgn_acc": u_acc,
    }


def _balanced_bce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    w_pos = weight * target
    w_neg = weight * (1.0 - target)
    sp, sn = w_pos.sum(), w_neg.sum()
    has_p, has_n = sp > 1e-8, sn > 1e-8
    lp = torch.where(has_p, (bce * w_pos).sum() / sp.clamp_min(1e-8), torch.zeros_like(sp))
    ln = torch.where(has_n, (bce * w_neg).sum() / sn.clamp_min(1e-8), torch.zeros_like(sn))
    return torch.where(has_p & has_n, 0.5 * (lp + ln), torch.where(has_p, lp, ln))


_G_NULL_REF: float = (1.0 / (1.0 + math.exp(0.5))) ** 2


def _bg_mass_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    edge_weight: torch.Tensor,
    *,
    red_dim: int,
    recv_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    pos_f = (target > 0.5).float()
    neg_f = 1.0 - pos_f
    g = torch.sigmoid(logits.float()).square() * edge_weight
    g_pos = (g * pos_f).sum(dim=red_dim)
    g_neg = (g * neg_f).sum(dim=red_dim)
    has_neg = ((edge_weight * neg_f).sum(dim=red_dim) > 1e-8).float()
    rw = has_neg if recv_weight is None else (recv_weight * has_neg)
    bg_mass = g_neg / (g_pos + g_neg + _G_NULL_REF + 1e-6)
    den = rw.sum()
    return torch.where(den > 1e-8, (bg_mass * rw).sum() / den.clamp_min(1e-8), torch.zeros_like(den))


def compute_selective_edge_bce_loss(
    sel_aux: Mapping[str, torch.Tensor],
    keff: torch.Tensor,
    *,
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    dual_mv: torch.Tensor,
    s_sign: torch.Tensor,
    alive: Optional[torch.Tensor] = None,
    has_prior: Optional[torch.Tensor] = None,
    t_rel: Optional[torch.Tensor] = None,
    pre: int = 0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Training-only balanced BCE + direct background-mass suppression on selective edge logits against `|K_ij| > 0`."""
    z_pipe = sel_aux["sel_logits_pipe"][:, pre:]
    z_c2m = sel_aux["sel_logits_c2m"][:, :, pre:]
    z_m2c = sel_aux["sel_logits_m2c"][:, :, pre:]
    dev = z_pipe.device
    B, T, C, M = keff.shape

    al = alive.to(dev, torch.float32) if alive is not None else torch.ones((B, T), device=dev, dtype=torch.float32)
    cm = (cv_mask.to(dev, torch.float32) > 0.5).float() * al[:, :, None]
    mm = (mv_mask.to(dev, torch.float32) > 0.5).float() * al[:, :, None]
    pm_phys = cm[:, :, :, None] * mm[:, :, None, :]

    abs_k = keff.to(dev, torch.float32).abs() * pm_phys
    row_col_scale = torch.minimum(abs_k.amax(dim=-1, keepdim=True), abs_k.amax(dim=-2, keepdim=True))
    act_phys = ((abs_k > (0.05 * row_col_scale).clamp_min(1e-3)) & (pm_phys > 0.5)).float()

    t_r = t_rel.to(dev) if t_rel is not None else torch.arange(pre, pre + T, device=dev)
    t_ge_12 = (t_r >= 12)[None, :, None, None] if t_r.ndim == 1 else (t_r >= 12)[:, :, None, None]
    hp_b = (
        (has_prior.to(dev, torch.float32) > 0.5)
        if has_prior is not None
        else torch.zeros((B, T, C, M), device=dev, dtype=torch.bool)
    )
    causal_ok = (t_ge_12 | hp_b).float()

    dual_b = dual_mv.to(dev, torch.bool) & (mm > 0.5)
    w_pos = torch.where(dual_b, 0.5 * mm, mm)
    w_neg = torch.where(dual_b, 0.5 * mm, torch.zeros_like(mm))
    w_slot = _swap_mv_slots(torch.cat((w_pos, w_neg), dim=-1), s_sign.to(dev), -1)
    mm_slot = (w_slot > 0.0).float()

    target_slot = torch.cat((act_phys, act_phys), dim=-1)
    causal_slot = torch.cat((causal_ok, causal_ok), dim=-1)
    w_edge_slot = causal_slot * cm[:, :, :, None] * w_slot[:, :, None, :]
    m_c2m_slot = causal_slot * cm[:, :, :, None] * mm_slot[:, :, None, :]

    t_lay = target_slot.unsqueeze(0).expand_as(z_c2m)
    w_lay = w_edge_slot.unsqueeze(0).expand_as(z_c2m)
    m_c2m_lay = m_c2m_slot.unsqueeze(0).expand_as(z_c2m)
    ws_lay = w_slot.unsqueeze(0).expand(z_c2m.shape[0], B, T, 2 * M)

    l_pipe = _balanced_bce(z_pipe, target_slot, w_edge_slot)
    l_c2m = _balanced_bce(z_c2m, t_lay, w_lay)
    l_m2c = _balanced_bce(z_m2c, t_lay, w_lay)
    bce_loss = (l_pipe + l_c2m + l_m2c) / 3.0

    bg_pipe = 0.5 * (
        _bg_mass_loss(z_pipe, target_slot, w_edge_slot, red_dim=-1)
        + _bg_mass_loss(z_pipe, target_slot, m_c2m_slot, red_dim=-2, recv_weight=w_slot)
    )
    bg_c2m = _bg_mass_loss(z_c2m, t_lay, m_c2m_lay, red_dim=-2, recv_weight=ws_lay)
    bg_m2c = _bg_mass_loss(z_m2c, t_lay, w_lay, red_dim=-1)
    bg_mass_loss = (bg_pipe + bg_c2m + bg_m2c) / 3.0
    total = bce_loss + bg_mass_loss

    with torch.no_grad():
        g_c2m = torch.sigmoid(z_c2m.float()).square() * w_edge_slot.unsqueeze(0)
        tot_g = g_c2m.sum()
        has_neg_e = (w_edge_slot * (1.0 - target_slot)).sum() > 1e-8
        bg_frac = (
            float(((g_c2m * (1.0 - target_slot.unsqueeze(0))).sum() / tot_g.clamp_min(1e-8)).item())
            if (bool(has_neg_e.item()) and float(tot_g.item()) > 1e-8)
            else float("nan")
        )
    return total, {
        "sel_bce": float(total.item()),
        "sel_bce_pipe": float(l_pipe.item()),
        "sel_bce_c2m": float(l_c2m.item()),
        "sel_bce_m2c": float(l_m2c.item()),
        "sel_bg_mass": float(bg_mass_loss.item()),
        "sel_bg_frac": bg_frac,
    }


__all__ = [
    "CF_M6", "FORBIDDEN_DEPLOY_KEY_FRAGMENTS", "LOG_STD_INIT_BIAS", "LOG_STD_MAX", "LOG_STD_MIN",
    "M6AuxPhysicsHeads", "M6Config", "M6ObsTracker", "M6Policy", "M6State", "M6_ARCH_VERSION", "M6_SIZES", "MF_M6",
    "CausalTemporalAttn", "CoupledGraphBlock", "GaplessEdgePipeM6", "compute_aux_physics_loss",
    "compute_selective_edge_bce_loss", "export_deploy_state_dict",
    "extract_m6_step_features", "load_deploy_checkpoint", "m6_model_name", "m6_param_count", "save_deploy_checkpoint",
]
