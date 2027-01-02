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
import copy
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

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
    resolve_mv_unit_slew,
)
from aio.m6.edge_pipe_v2 import (
    VALID_EDGE_PRIOR_MODES,
    _SOFTMAX_SINK_INIT_PRIOR,
    BiCausalEdgePipeBridge,
    BiCausalEdgePipeState,
    BiCausalNormEdgePipe,
    apply_edge_prior_logit,
)
from aio.m6.latent_coord_v2 import (
    CascadedMSState,
    CascadedMSVelocityEMA,
    MidEdgeRefiner,
    TwoHopSharedNeighborBias,
    TwoIterLatentReadout,
)

CF_M6: int = CF_M2
MF_M6: int = MF_M3
MF_M6_V2: int = 20
VALID_OBS_VERSIONS: tuple[str, ...] = ("m2_legacy", "clean_v2", "clean_v3")
CLEAN_OBS_VERSIONS: tuple[str, ...] = ("clean_v2", "clean_v3")
VALID_ACTION_SPACES: tuple[str, ...] = ("slew_v1", "box_v2")
VALID_EDGE_GATE_MODES: tuple[str, ...] = ("sigmoid_sq", "softmax_sink")
VALID_EDGE_PIPE_MODES: tuple[str, ...] = ("gapless", "bicausal_bridge", "bicausal")
BOX_V2_LINEAR: float = 0.04
BOX_V2_CUBIC: float = 0.46
BOX_V2_MAX_DELTA: float = BOX_V2_LINEAR + BOX_V2_CUBIC
_SOFTMAX_SINK_INIT_NULL: float = -2.5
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
    obs_version: str = "m2_legacy"
    action_space: str = "slew_v1"
    edge_gate_mode: str = "sigmoid_sq"
    edge_prior_mode: Optional[str] = None
    phys_log_n: bool = False
    use_latent_coord_v2: bool = False
    edge_pipe_mode: str = "gapless"
    single_slot_mv: bool = False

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
        obs_v = str(self.obs_version).strip()
        if obs_v not in VALID_OBS_VERSIONS:
            raise ValueError(f"Unsupported obs_version={self.obs_version!r}; expected one of {VALID_OBS_VERSIONS}")
        act_s = str(self.action_space).strip()
        if act_s not in VALID_ACTION_SPACES:
            raise ValueError(f"Unsupported action_space={self.action_space!r}; expected one of {VALID_ACTION_SPACES}")
        eg_m = str(self.edge_gate_mode).strip()
        if eg_m not in VALID_EDGE_GATE_MODES:
            raise ValueError(f"Unsupported edge_gate_mode={self.edge_gate_mode!r}; expected one of {VALID_EDGE_GATE_MODES}")
        ep_pr = (
            ("soft_or" if eg_m == "softmax_sink" else "additive")
            if self.edge_prior_mode is None
            else str(self.edge_prior_mode).strip()
        )
        if ep_pr not in VALID_EDGE_PRIOR_MODES:
            raise ValueError(f"Unsupported edge_prior_mode={self.edge_prior_mode!r}; expected one of {VALID_EDGE_PRIOR_MODES}")
        ep_m = str(self.edge_pipe_mode).strip()
        if ep_m not in VALID_EDGE_PIPE_MODES:
            raise ValueError(f"Unsupported edge_pipe_mode={self.edge_pipe_mode!r}; expected one of {VALID_EDGE_PIPE_MODES}")
        use_t = bool(self.use_temporal)
        dff_map = M6_SIZE_DFF if use_t else M6_SIZE_DFF_NO_TEMPORAL
        d_ff = self.d_ff if self.d_ff > 0 else dff_map.get(self.size, _default_d_ff(d_ch, use_temporal=use_t))
        for k, v in (("d_ch", d_ch), ("d_edge", d_edge), ("n_layers", n_layers), ("n_heads", n_heads), ("d_ff", d_ff), ("temp_window", max(1, int(self.temp_window)))):
            object.__setattr__(self, k, int(v))
        object.__setattr__(self, "use_temporal", use_t)
        object.__setattr__(self, "selective_graph", bool(self.selective_graph))
        object.__setattr__(self, "obs_version", obs_v)
        object.__setattr__(self, "action_space", act_s)
        object.__setattr__(self, "edge_gate_mode", eg_m)
        object.__setattr__(self, "edge_prior_mode", ep_pr)
        object.__setattr__(self, "phys_log_n", bool(self.phys_log_n))
        object.__setattr__(self, "use_latent_coord_v2", bool(self.use_latent_coord_v2))
        object.__setattr__(self, "edge_pipe_mode", ep_m)
        object.__setattr__(self, "single_slot_mv", bool(self.single_slot_mv))

    @property
    def cf_dim(self) -> int:
        return CF_M6

    @property
    def mf_dim(self) -> int:
        return MF_M6_V2 if self.obs_version in CLEAN_OBS_VERSIONS else MF_M6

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
        kw = {k: data[k] for k in valid if k in data}
        if "edge_prior_mode" not in kw:
            kw["edge_prior_mode"] = "additive"
        return cls(**kw)


def m6_model_name(cfg: M6Config) -> str:
    return f"aio-m6-{cfg.size}-d{cfg.d_ch}-l{cfg.n_layers}"


def m6_param_count(cfg_or_model: Union[M6Config, nn.Module]) -> int:
    if isinstance(cfg_or_model, nn.Module):
        return sum(p.numel() for p in cfg_or_model.parameters())
    with torch.device("meta"):
        return sum(p.numel() for p in M6Policy(cfg_or_model).parameters())


def _configure_m6_dynamo() -> None:
    """Configure TorchDynamo/Inductor for multi-shape M.6 compilation without size-threshold recompile storms."""
    try:
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(int(getattr(_dynamo.config, "cache_size_limit", 0)), 128)
        if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
            _dynamo.config.accumulated_cache_size_limit = max(
                int(getattr(_dynamo.config, "accumulated_cache_size_limit", 0)), 512
            )
    except Exception:
        pass
    try:
        import torch.fx.experimental._config as _fx_cfg

        _fx_cfg.use_duck_shape = False
    except Exception:
        pass
    try:
        import torch._inductor.config as _ind_cfg

        if hasattr(_ind_cfg, "triton") and hasattr(_ind_cfg.triton, "mix_order_reduction"):
            # Disable Inductor's 5 MiB / 4096 mix-order reduction heuristic, which inserts
            # symbolic size-threshold guards (`numel < 5242880`) into every dynamic graph and
            # causes combinatorial recompiles across varying `(B, T, C, M)` plant domains.
            _ind_cfg.triton.mix_order_reduction = False
    except Exception:
        pass


def _m6_compile_shape_ok(B: int, C: int, M: int, T: int = 2, *, allow_b1: bool = True) -> bool:
    """Gate compiled dispatch away from `dim == 1` spatial/time dims (`B >= 1` when static or `allow_b1=True`)."""
    min_b = 1 if allow_b1 else 2
    return (int(B) >= min_b) and (int(T) >= 2) and (int(C) >= 2) and (int(M) >= 2)


def _compile_m6_callable(
    fn: Callable[..., Any],
    *,
    mode: str = "default",
    dynamic: bool = True,
    backend: str = "inductor",
) -> Callable[..., Any]:
    if not hasattr(torch, "compile"):
        return fn
    kw: dict[str, Any] = {"dynamic": bool(dynamic), "backend": str(backend)}
    if str(backend) == "inductor":
        kw["mode"] = str(mode)
    return torch.compile(fn, **kw)


def _deepcopy_strip_compiled(mod: nn.Module, memo: dict[int, Any]) -> Any:
    saved = getattr(mod, "_compiled_fns", None)
    if saved is not None:
        mod._compiled_fns = {}
    try:
        cls = mod.__class__
        dup = cls.__new__(cls)
        memo[id(mod)] = dup
        for k, v in mod.__dict__.items():
            setattr(dup, k, copy.deepcopy(v, memo))
        if saved is not None:
            dup._compiled_fns = {}
        gru_mod = getattr(dup, "gru", None)
        if isinstance(gru_mod, nn.GRU):
            try:
                gru_mod.flatten_parameters()
            except Exception:
                pass
        return dup
    finally:
        if saved is not None:
            mod._compiled_fns = saved


# ==============================================================================
# 1. Odd-Symmetric, Drift-Free Public Feature Extraction & Box-V2 Action Map
# ==============================================================================
def y_to_box_v2(
    y: torch.Tensor,
    *,
    linear: float = BOX_V2_LINEAR,
    cubic: float = BOX_V2_CUBIC,
) -> torch.Tensor:
    """Strictly odd, monotonic smooth map `y in [-1, 1] -> delta_box in [-0.50, +0.50]` of `W_mv`."""
    return y * (float(linear) + float(cubic) * y * y)


def box_v2_to_y(
    d: torch.Tensor,
    *,
    linear: float = BOX_V2_LINEAR,
    cubic: float = BOX_V2_CUBIC,
) -> torch.Tensor:
    """Exact analytical depressed-cubic Cardano inverse of `y_to_box_v2` (+2 Newton polish steps, err < 1e-7)."""
    b_lin = float(linear)
    b_cub = float(cubic)
    max_d = b_lin + b_cub
    dt_w = torch.float64 if d.dtype == torch.float64 else torch.float32
    d_cl = d.to(dt_w).clamp(-max_d, max_d)
    if b_cub <= 1e-12:
        y = (d_cl / max(b_lin, 1e-12)).clamp(-1.0, 1.0)
        return y.to(dtype=d.dtype if d.is_floating_point() else torch.float32)
    d_abs = d_cl.abs()
    p3 = (b_lin / b_cub) / 3.0
    h = 0.5 * (d_abs / b_cub)
    u = torch.pow(h + torch.sqrt(h * h + p3 * p3 * p3), 1.0 / 3.0)
    y_abs = (u - p3 / u).clamp_min(0.0)
    y = torch.where(d_cl >= 0.0, y_abs, -y_abs)
    for _ in range(2):
        y = y - (y * (b_lin + b_cub * y * y) - d_cl) / (b_lin + 3.0 * b_cub * y * y)
    y = torch.where(d_cl == 0.0, torch.zeros_like(y), y).clamp(-1.0, 1.0)
    return y.to(dtype=d.dtype if d.is_floating_point() else torch.float32)


def _obs_for_mv_slew(obs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return obs view with `mv_write_point_*` bound/slew keys projected onto `mv_*` when present."""
    has_wp = all(obs.get(k) is not None for k in ("mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi"))
    if not has_wp:
        return obs
    out = dict(obs)
    out["mv_pos"] = obs["mv_write_point_pos"]
    out["mv_lo"] = obs["mv_write_point_lo"]
    out["mv_hi"] = obs["mv_write_point_hi"]
    if obs.get("mv_write_point_slew_nom") is not None:
        out["mv_slew_nom"] = obs["mv_write_point_slew_nom"]
        out["mv_slew"] = (
            obs["mv_write_point_slew"] if obs.get("mv_write_point_slew") is not None else obs["mv_write_point_slew_nom"]
        )
    elif obs.get("mv_write_point_slew") is not None:
        out["mv_slew"] = obs["mv_write_point_slew"]
    return out


def resolve_mv_box_span(
    obs: Mapping[str, Any],
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
    unbatched: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Resolve `(u, u_lo, u_hi, W_mv, open_box, has_wp)` preferring `mv_write_point_pos/lo/hi` when all present."""
    has_wp = all(obs.get(k) is not None for k in ("mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi"))
    ref = obs["mv_write_point_pos"] if has_wp else obs["mv_pos"]
    dev = torch.device(device) if device is not None else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu"))
    u_raw = _to_tensor(ref, dev, dtype)
    is_unb = (u_raw.ndim == 1) if unbatched is None else bool(unbatched)
    u = u_raw.unsqueeze(0) if (is_unb and u_raw.ndim == 1) else u_raw
    u_lo = _as_batched(obs["mv_write_point_lo"] if has_wp else obs["mv_lo"], dev, dtype, is_unb)
    u_hi = _as_batched(obs["mv_write_point_hi"] if has_wp else obs["mv_hi"], dev, dtype, is_unb)
    width = (u_hi - u_lo).clamp_min(0.0)
    open_box = width > 1e-9
    w_mv = torch.where(open_box, width, torch.ones_like(width))
    return u, u_lo, u_hi, w_mv, open_box, has_wp


def _align_mv_leading(t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Align `(B, M)` or `(M,)` tensor `t` to broadcast cleanly with `target` (`(M,)`, `(B, M)`, `(B, M, K)`, `(B, T, M)`)."""
    if t.shape == target.shape:
        return t
    if target.ndim == 1 and t.ndim == 2 and t.shape[0] == 1:
        return t[0]
    if target.ndim == 2 and t.ndim == 1:
        return t.unsqueeze(0)
    if target.ndim == 3 and t.ndim == 2:
        if target.shape[1] == t.shape[1] and target.shape[0] == t.shape[0]:
            return t.unsqueeze(-1)
        if target.shape[2] == t.shape[1] and target.shape[0] == t.shape[0]:
            return t.unsqueeze(1)
    if target.ndim == 4 and t.ndim == 2 and target.shape[0] == t.shape[0] and target.shape[2] == t.shape[1]:
        return t[:, None, :, None]
    return t


def box_v2_to_slew_action(
    delta_box_pub: torch.Tensor,
    obs: Mapping[str, Any],
    *,
    use_nominal_slew: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert physical box-fraction move `delta_box_pub` into normalized slew action in `[-1, 1]`."""
    dev = torch.device(device) if device is not None else delta_box_pub.device
    use_f64 = (
        dtype == torch.float64
        or dev.type == "cpu"
        or any(
            isinstance(obs.get(k), torch.Tensor) and obs[k].dtype == torch.float64
            for k in ("mv_lo", "mv_hi", "mv_write_point_lo", "mv_write_point_hi", "mv_slew_nom", "mv_write_point_slew_nom")
        )
    )
    work_dt = torch.float64 if use_f64 else dtype
    _, _, _, w_mv, open_box, _ = resolve_mv_box_span(obs, device=dev, dtype=work_dt)
    slew_unit, ok = resolve_mv_unit_slew(_obs_for_mv_slew(obs), use_nominal_slew=use_nominal_slew, device=dev, dtype=work_dt)
    if slew_unit.ndim == 1 and w_mv.ndim == 2:
        slew_unit, ok = slew_unit.unsqueeze(0), ok.unsqueeze(0)
    d_w = delta_box_pub.to(device=dev, dtype=work_dt)
    w_a = _align_mv_leading(w_mv, d_w)
    ob_a = _align_mv_leading(open_box, d_w)
    su_a = _align_mv_leading(slew_unit, d_w)
    ok_a = _align_mv_leading(ok, d_w)
    valid = ok_a & ob_a
    out = torch.where(valid, ((d_w * w_a) / su_a).clamp(-1.0, 1.0), torch.zeros_like(d_w))
    return out.to(dtype=dtype)


def slew_action_to_box_v2(
    a_slew: torch.Tensor,
    obs: Mapping[str, Any],
    *,
    use_nominal_slew: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert normalized slew action(s) into exact physical box-fraction displacement `du_phys / W_mv`."""
    dev = torch.device(device) if device is not None else a_slew.device
    use_f64 = (
        dtype == torch.float64
        or dev.type == "cpu"
        or any(
            isinstance(obs.get(k), torch.Tensor) and obs[k].dtype == torch.float64
            for k in ("mv_lo", "mv_hi", "mv_write_point_lo", "mv_write_point_hi", "mv_slew_nom", "mv_write_point_slew_nom")
        )
    )
    work_dt = torch.float64 if use_f64 else dtype
    _, _, _, w_mv, open_box, _ = resolve_mv_box_span(obs, device=dev, dtype=work_dt)
    slew_unit, ok = resolve_mv_unit_slew(_obs_for_mv_slew(obs), use_nominal_slew=use_nominal_slew, device=dev, dtype=work_dt)
    if slew_unit.ndim == 1 and w_mv.ndim == 2:
        slew_unit, ok = slew_unit.unsqueeze(0), ok.unsqueeze(0)
    a_w = a_slew.to(device=dev, dtype=work_dt)
    w_a = _align_mv_leading(w_mv, a_w)
    ob_a = _align_mv_leading(open_box, a_w)
    su_a = _align_mv_leading(slew_unit, a_w)
    ok_a = _align_mv_leading(ok, a_w)
    valid = ok_a & ob_a
    out = torch.where(valid, (a_w * su_a) / w_a, torch.zeros_like(a_w))
    return out.to(dtype=dtype)


def clip_delta_box_to_bounds(
    delta_box_pub: torch.Tensor,
    obs: Mapping[str, Any],
    write_auth_mask: torch.Tensor,
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Clip physical box-fraction command strictly by `[u_lo, u_hi]` and `write_auth_mask` (NEVER by `mv_slew_nom`)."""
    dev = torch.device(device) if device is not None else delta_box_pub.device
    u, u_lo, u_hi, w_mv, open_box, _ = resolve_mv_box_span(obs, device=dev, dtype=dtype)
    d_w = delta_box_pub.to(device=dev, dtype=dtype)
    if d_w.ndim == 1 and u.ndim == 2:
        d_w = d_w.unsqueeze(0)
    auth = write_auth_mask.to(device=dev, dtype=torch.bool)
    if auth.ndim == 1 and u.ndim == 2:
        auth = auth.unsqueeze(0)
    lo_box = (u_lo - u) / w_mv
    hi_box = (u_hi - u) / w_mv
    clipped = torch.minimum(torch.maximum(d_w, lo_box), hi_box)
    return torch.where(open_box & auth, clipped, torch.zeros_like(clipped))


@dataclass
class M6ObsTracker:
    """Per-unit causal tracker for `prev_y`, `prev_tgt`, `prev_u`, `prev_act`, plus optional `clean_v2` fields."""

    prev_y: torch.Tensor
    prev_tgt: torch.Tensor
    prev_u: torch.Tensor
    prev_act: torch.Tensor
    has_prev: torch.Tensor
    prev_du_req_box: Optional[torch.Tensor] = None
    prev_ach: Optional[torch.Tensor] = None
    has_prev_ach: Optional[torch.Tensor] = None
    readback_stale_steps: Optional[torch.Tensor] = None

    def detach(self) -> "M6ObsTracker":
        return M6ObsTracker(
            self.prev_y.detach(),
            self.prev_tgt.detach(),
            self.prev_u.detach(),
            self.prev_act.detach(),
            self.has_prev.detach(),
            self.prev_du_req_box.detach() if self.prev_du_req_box is not None else None,
            self.prev_ach.detach() if self.prev_ach is not None else None,
            self.has_prev_ach.detach() if self.has_prev_ach is not None else None,
            self.readback_stale_steps.detach() if self.readback_stale_steps is not None else None,
        )

    def with_prev_act(
        self, prev_act: torch.Tensor, *, prev_du_req_box: Optional[torch.Tensor] = None
    ) -> "M6ObsTracker":
        pa = prev_act.detach().to(device=self.prev_u.device, dtype=self.prev_u.dtype).clone()
        dr = (
            prev_du_req_box.detach().to(device=self.prev_u.device, dtype=self.prev_u.dtype).clone()
            if prev_du_req_box is not None
            else self.prev_du_req_box
        )
        return M6ObsTracker(
            self.prev_y, self.prev_tgt, self.prev_u, pa, self.has_prev,
            dr, self.prev_ach, self.has_prev_ach, self.readback_stale_steps,
        )

    def with_prev_du_req_box(self, prev_du_req_box: torch.Tensor) -> "M6ObsTracker":
        dr = prev_du_req_box.detach().to(device=self.prev_u.device, dtype=self.prev_u.dtype).clone()
        return M6ObsTracker(
            self.prev_y, self.prev_tgt, self.prev_u, self.prev_act, self.has_prev,
            dr, self.prev_ach, self.has_prev_ach, self.readback_stale_steps,
        )

    def repeat_interleave(self, repeats: int) -> "M6ObsTracker":
        k = int(repeats)
        rep = lambda t: t.repeat_interleave(k, dim=0).contiguous()  # noqa: E731
        return M6ObsTracker(
            rep(self.prev_y),
            rep(self.prev_tgt),
            rep(self.prev_u),
            rep(self.prev_act),
            rep(self.has_prev),
            rep(self.prev_du_req_box) if self.prev_du_req_box is not None else None,
            rep(self.prev_ach) if self.prev_ach is not None else None,
            rep(self.has_prev_ach) if self.has_prev_ach is not None else None,
            rep(self.readback_stale_steps) if self.readback_stale_steps is not None else None,
        )

    def reset_rows(self, mask: torch.Tensor) -> "M6ObsTracker":
        rm = mask.to(device=self.has_prev.device, dtype=torch.bool).reshape(-1)
        z = lambda t: torch.where(rm[:, None], torch.zeros_like(t), t)  # noqa: E731
        return M6ObsTracker(
            z(self.prev_y),
            z(self.prev_tgt),
            z(self.prev_u),
            z(self.prev_act),
            self.has_prev & (~rm),
            z(self.prev_du_req_box) if self.prev_du_req_box is not None else None,
            z(self.prev_ach) if self.prev_ach is not None else None,
            (self.has_prev_ach & (~rm[:, None])) if self.has_prev_ach is not None else None,
            z(self.readback_stale_steps) if self.readback_stale_steps is not None else None,
        )


def _as_batched(val: Any, dev: torch.device, dtype: torch.dtype, unbatched: bool, ndim_b: int = 2) -> torch.Tensor:
    t = _to_tensor(val, dev, dtype)
    return t.unsqueeze(0) if (unbatched and t.ndim == ndim_b - 1) else t


def resolve_mv_wp_dir_known(
    obs: Mapping[str, Any],
    *,
    device: Optional[Union[str, torch.device]] = None,
    unbatched: Optional[bool] = None,
) -> torch.Tensor:
    """Resolve `(B, M)` bool mask of MVs with verified write-point->primary CV direction.

    Reads `obs.get("mv_wp_dir_known")` FIRST when present and intersects with
    `(obs["gain_sign"].abs() > 0.5)` so a missing/zero `gain_sign` can never be
    forged into `+1` while `mv_wp_dir_known=False` still suppresses stale `gain_sign`.
    Falls back cleanly to `(obs["gain_sign"].abs() > 0.5)` when absent (zero syncs).
    """
    gs_raw = obs["gain_sign"]
    dev = (
        torch.device(device)
        if device is not None
        else (gs_raw.device if isinstance(gs_raw, torch.Tensor) else torch.device("cpu"))
    )
    gs = _to_tensor(gs_raw, dev, torch.float32)
    is_unb = (gs.ndim == 1) if unbatched is None else bool(unbatched)
    if is_unb and gs.ndim == 1:
        gs = gs.unsqueeze(0)
    gs_known = gs.abs() > 0.5
    wp_raw = obs.get("mv_wp_dir_known")
    if wp_raw is not None:
        t = _to_tensor(wp_raw, dev, torch.float32)
        if is_unb and t.ndim == 1:
            t = t.unsqueeze(0)
        return (t > 0.5) & gs_known
    return gs_known


def flip_mv_feat_m6_v2(mv_feat: torch.Tensor) -> torch.Tensor:
    """Exact sign-reversal involution on canonical 20-D `clean_v2` MV features.

    - Negates ODD indices `{0, 1, 2, 3, 10, 11, 12, 19}`.
    - Swaps headroom pairs `4 <-> 5` and `6 <-> 7`.
    - Preserves EVEN indices `{8, 9, 13, 14, 15, 16, 17, 18}`.
    """
    return torch.stack(
        (
            -mv_feat[..., 0],
            -mv_feat[..., 1],
            -mv_feat[..., 2],
            -mv_feat[..., 3],
            mv_feat[..., 5],
            mv_feat[..., 4],
            mv_feat[..., 7],
            mv_feat[..., 6],
            mv_feat[..., 8],
            mv_feat[..., 9],
            -mv_feat[..., 10],
            -mv_feat[..., 11],
            -mv_feat[..., 12],
            mv_feat[..., 13],
            mv_feat[..., 14],
            mv_feat[..., 15],
            mv_feat[..., 16],
            mv_feat[..., 17],
            mv_feat[..., 18],
            -mv_feat[..., 19],
        ),
        dim=-1,
    )


def extract_m6_clean_v2_step_features(
    obs: Mapping[str, Any],
    prev_state: Optional[M6ObsTracker] = None,
    *,
    units: str = "normalized",
    use_nominal_slew: bool = True,
    action_space: str = "box_v2",
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
    include_sp_readback_same_dim: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, M6ObsTracker]:
    """Zero-debt `clean_v2`/`clean_v3` public feature extractor: 24-D CV (zero `cv_band`, zero `log_dt`) + 20-D MV (zero `mv_slew_nom`)."""
    u_mode = str(units).strip().lower()
    if u_mode not in ("normalized", "physical"):
        raise ValueError(f"Unsupported units={units!r}; expected 'normalized' or 'physical'")
    ref = obs["cv_value"]
    dev = torch.device(device) if device is not None else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu"))
    work_dt = torch.float64 if u_mode == "physical" else dtype

    y_raw = _to_tensor(obs["cv_value"], dev, work_dt)
    unbatched = y_raw.ndim == 1
    y = y_raw.unsqueeze(0) if unbatched else y_raw
    B, C = y.shape
    tgt = _as_batched(obs["cv_target"], dev, work_dt, unbatched)
    lo = _as_batched(obs["cv_lo"], dev, work_dt, unbatched)
    hi = _as_batched(obs["cv_hi"], dev, work_dt, unbatched)
    cv_mask = _as_batched(obs["cv_mask"], dev, work_dt, unbatched)
    is_trk = _as_batched(obs["cv_is_tracked"], dev, work_dt, unbatched)
    is_zon = _as_batched(obs["cv_is_zone"], dev, work_dt, unbatched)
    is_dv = _as_batched(obs["cv_is_dv"], dev, work_dt, unbatched)
    known_b = _as_batched(obs["cv_known"], dev, work_dt, unbatched) > 0.5
    age = _as_batched(obs["cv_age"], dev, work_dt, unbatched)
    prio = _as_batched(obs["cv_priority"], dev, work_dt, unbatched)

    has_prev = prev_state.has_prev.to(dev, torch.bool) if prev_state is not None else torch.zeros(B, device=dev, dtype=torch.bool)
    if obs.get("cv_prev") is not None:
        prev_y = _as_batched(obs["cv_prev"], dev, work_dt, unbatched)
    elif prev_state is not None:
        prev_y = torch.where(has_prev[:, None], prev_state.prev_y.to(dev, work_dt), y)
    else:
        prev_y = y
    if obs.get("cv_prev_target") is not None:
        prev_tgt = _as_batched(obs["cv_prev_target"], dev, work_dt, unbatched)
    elif prev_state is not None:
        prev_tgt = torch.where(has_prev[:, None], prev_state.prev_tgt.to(dev, work_dt), tgt)
    else:
        prev_tgt = tgt

    # Physical engineering span W_cv and tolerance tol (NEVER reads cv_band!)
    span_cv_raw = (hi - lo).clamp_min(1e-12)
    if obs.get("cv_tol") is not None:
        tol = _as_batched(obs["cv_tol"], dev, work_dt, unbatched).clamp_min(1e-12)
    else:
        tol = span_cv_raw
    w_cv = torch.maximum((hi - lo).clamp_min(0.0), tol)

    if u_mode == "normalized":
        age_steps = age
    else:
        dt_b = _to_tensor(obs["dt"], dev, work_dt)
        if unbatched and dt_b.ndim == 0:
            dt_b = dt_b.reshape(1)
        while dt_b.ndim < y.ndim:
            dt_b = dt_b.unsqueeze(-1)
        dt_cv = dt_b.expand_as(y).clamp_min(1e-6)
        age_steps = age / dt_cv

    # MV coordinates (prefer mv_write_point_* when pos/lo/hi all present)
    u, u_lo, u_hi, w_mv, open_box, has_wp = resolve_mv_box_span(obs, device=dev, dtype=work_dt, unbatched=unbatched)
    M = u.shape[1]
    open_box_f = open_box.to(work_dt)
    mv_mask = _as_batched(obs["mv_mask"], dev, work_dt, unbatched)
    gain_sign = _as_batched(obs["gain_sign"], dev, work_dt, unbatched)
    pairing = _as_batched(obs["pairing"], dev, work_dt, unbatched, ndim_b=3)
    has_pair_sign = obs.get("pair_sign") is not None
    pair_sign = _as_batched(obs["pair_sign"], dev, work_dt, unbatched, ndim_b=3) if has_pair_sign else None

    dir_known_b = resolve_mv_wp_dir_known(obs, device=dev, unbatched=unbatched)
    s_sign = torch.where(dir_known_b & (gain_sign < -0.5), -torch.ones_like(gain_sign), torch.ones_like(gain_sign))
    edge_m = cv_mask[:, :, None] * mv_mask[:, None, :]
    if pair_sign is not None:
        ps_clean = pair_sign.clamp(-1.0, 1.0) * edge_m
        pair_clean = ps_clean * s_sign[:, None, :]
        pub_deg = ps_clean.abs().sum(dim=-1)
    else:
        ps_clean = None
        pair_raw = pairing * edge_m
        pair_clean = pair_raw * dir_known_b.to(work_dt)[:, None, :] * edge_m
        pub_deg = pair_raw.abs().sum(dim=-1)
    pair_known = (pair_clean.abs() > 0.5).to(work_dt) * edge_m
    has_prior = ((pair_clean.abs() > 0.5) | ((pairing.abs() * edge_m) > 0.5)).to(work_dt) * edge_m
    pair_prior = torch.stack((pair_clean, pair_known, has_prior), dim=-1)
    dual_mv = (~dir_known_b) & (mv_mask > 0.5)

    # 24-D CV features (zero cv_band, zero log_dt)
    zero_cv = torch.zeros_like(y)
    is_flat = (((y - prev_y).abs() < 1e-7 * tol) & known_b & (age_steps < 0.5)).to(work_dt)
    has_pub_pair = (pub_deg > 0.5).to(work_dt)
    log_n_mv_pub = torch.log1p(pub_deg)
    y_in_zone = ((y >= lo) & (y <= hi) & (is_zon > 0.5) & known_b).to(work_dt)
    cv_feat = (
        torch.stack(
            (
                symlog(torch.where(known_b, (y - tgt) / w_cv, zero_cv)),
                symlog(torch.where(known_b, (y - prev_y) / w_cv, zero_cv)),
                symlog(torch.where(known_b, (y - tgt) / tol, zero_cv)),
                symlog(torch.where(known_b, (y - prev_y) / tol, zero_cv)),
                symlog(torch.where(known_b, F.relu(lo - y) / tol, zero_cv)),
                symlog(torch.where(known_b, F.relu(y - hi) / tol, zero_cv)),
                symlog(torch.where(known_b, F.relu(y - lo) / tol, zero_cv)),
                symlog(torch.where(known_b, F.relu(hi - y) / tol, zero_cv)),
                symlog((lo - tgt) / w_cv),
                symlog((hi - tgt) / w_cv),
                symlog((tgt - prev_tgt) / tol),
                symlog((tgt - prev_tgt) / w_cv),
                torch.log((w_cv / tol).clamp(1.0, 2000.0)),
                is_trk,
                is_zon,
                is_dv,
                symlog(prio),
                known_b.to(work_dt),
                torch.log1p(age_steps.clamp_min(0.0)),
                cv_mask,
                is_flat,
                has_pub_pair,
                log_n_mv_pub,
                y_in_zone,
            ),
            dim=-1,
        )
        * cv_mask[..., None]
    )

    # MV previous position & previous physical requested box displacement
    if has_wp and obs.get("mv_write_point_prev_pos") is not None:
        prev_u = _as_batched(obs["mv_write_point_prev_pos"], dev, work_dt, unbatched)
    elif (not has_wp) and obs.get("mv_prev_pos") is not None:
        prev_u = _as_batched(obs["mv_prev_pos"], dev, work_dt, unbatched)
    elif prev_state is not None:
        prev_u = torch.where(has_prev[:, None], prev_state.prev_u.to(dev, work_dt), u)
    else:
        prev_u = u

    if prev_state is not None and prev_state.prev_du_req_box is not None:
        prev_du_req_box = torch.where(has_prev[:, None], prev_state.prev_du_req_box.to(dev, work_dt), torch.zeros((B, M), device=dev, dtype=work_dt))
    elif prev_state is not None and action_space != "box_v2":
        pa = torch.where(has_prev[:, None], prev_state.prev_act.to(dev, work_dt), torch.zeros((B, M), device=dev, dtype=work_dt))
        prev_du_req_box = slew_action_to_box_v2(pa, obs, use_nominal_slew=use_nominal_slew, device=dev, dtype=work_dt)
    else:
        prev_du_req_box = torch.zeros((B, M), device=dev, dtype=work_dt)

    # 20-D MV features (zero mv_slew_nom dependence + native §2.3 field semantics + exact odd/even symmetry)
    u_can = (((2.0 * (u - u_lo) / w_mv - 1.0) * open_box_f) * s_sign).clamp(-4.0, 4.0)
    du_box = ((u - prev_u) / w_mv) * open_box_f
    du_box_can = symlog(du_box * 16.0 * s_sign) * open_box_f
    du_req_box_can = symlog(prev_du_req_box * 16.0 * s_sign) * open_box_f
    act_slip_box_can = symlog((prev_du_req_box - du_box) * 16.0 * s_sign) * open_box_f
    head_lo_box = torch.where(s_sign < 0.0, (u_hi - u) / w_mv, (u - u_lo) / w_mv).clamp(0.0, 2.0) * open_box_f
    head_hi_box = torch.where(s_sign < 0.0, (u - u_lo) / w_mv, (u_hi - u) / w_mv).clamp(0.0, 2.0) * open_box_f
    log_head_lo_box = torch.log1p(head_lo_box * 16.0)
    log_head_hi_box = torch.log1p(head_hi_box * 16.0)
    if ps_clean is not None:
        sign_can = (dir_known_b | (ps_clean.abs().amax(dim=-2) > 0.5)).to(work_dt)
    else:
        sign_can = dir_known_b.to(work_dt)

    # Achieved readback, same-dim mask & inner-loop velocity
    u_ach_raw = (
        obs["mv_write_point_achieved"]
        if (has_wp and obs.get("mv_write_point_achieved") is not None)
        else obs.get("mv_achieved")
    )
    has_ach = u_ach_raw is not None
    has_ak = obs.get("mv_ach_known") is not None
    if has_ak:
        ak_b = (_as_batched(obs["mv_ach_known"], dev, work_dt, unbatched) > 0.5) & (mv_mask > 0.5)
    else:
        ak_b = (mv_mask > 0.5) if has_ach else torch.zeros((B, M), device=dev, dtype=torch.bool)
    if obs.get("mv_ach_same_dim") is not None:
        same_dim_b = _as_batched(obs["mv_ach_same_dim"], dev, work_dt, unbatched) > 0.5
        if include_sp_readback_same_dim and has_wp and obs.get("mv_sp_readback_known") is not None:
            same_dim_b = same_dim_b | (_as_batched(obs["mv_sp_readback_known"], dev, work_dt, unbatched) > 0.5)
        ak_same_b = ak_b & same_dim_b
    else:
        ak_same_b = ak_b
    mv_ach_same_dim_ch = ak_same_b.to(work_dt)

    if has_ach:
        u_ach = _as_batched(u_ach_raw, dev, work_dt, unbatched)
        ak_same_f = ak_same_b.to(work_dt)
        u_ach_gap_box = symlog(((u - u_ach) / w_mv) * 16.0 * s_sign) * ak_same_f * open_box_f
        if prev_state is not None and prev_state.prev_ach is not None and prev_state.has_prev_ach is not None:
            prev_ach = prev_state.prev_ach.to(dev, work_dt)
            has_prev_ach_b = prev_state.has_prev_ach.to(dev, torch.bool) & has_prev[:, None]
            u_ach_du_box = symlog(((u_ach - prev_ach) / w_mv) * 16.0 * s_sign) * ak_same_f * open_box_f * has_prev_ach_b.to(work_dt)
        else:
            u_ach_du_box = torch.zeros_like(u_can)
        next_prev_ach = torch.where(ak_same_b, u_ach, torch.zeros_like(u))
        next_has_prev_ach = ak_same_b
    else:
        u_ach_gap_box = torch.zeros_like(u_can)
        u_ach_du_box = torch.zeros_like(u_can)
        next_prev_ach = torch.zeros_like(u)
        next_has_prev_ach = torch.zeros((B, M), device=dev, dtype=torch.bool)

    if obs.get("mv_sat") is not None:
        ms_raw = _as_batched(obs["mv_sat"], dev, work_dt, unbatched)
        mv_sat_can = ms_raw.clamp(-1.0, 1.0) * s_sign * (ak_b.to(work_dt) if has_ak else mv_mask)
    else:
        mv_sat_can = torch.zeros_like(u_can)

    if obs.get("mv_confirmed") is not None:
        mv_conf_can = (_as_batched(obs["mv_confirmed"], dev, work_dt, unbatched) > 0.5).to(work_dt) * mv_mask
    else:
        mv_conf_can = mv_mask

    has_write_point_ch = mv_mask if has_wp else torch.zeros_like(mv_mask)

    # Exact scale-invariant write authority (NEVER checks mv_slew <= 1e-12; only > 0.0!)
    auth_b = (mv_mask > 0.5) & open_box
    if obs.get("mv_lim_conflict") is not None:
        auth_b = auth_b & (_as_batched(obs["mv_lim_conflict"], dev, work_dt, unbatched) <= 0.5)
    if obs.get("mv_write_auth") is not None:
        auth_b = auth_b & (_as_batched(obs["mv_write_auth"], dev, work_dt, unbatched) > 0.5)
    if obs.get("mv_issue_eligible") is not None:
        auth_b = auth_b & (_as_batched(obs["mv_issue_eligible"], dev, work_dt, unbatched) > 0.5)
    elif obs.get("mv_write_window_open") is not None:
        auth_b = auth_b & (_as_batched(obs["mv_write_window_open"], dev, work_dt, unbatched) > 0.5)
    slew_pos_raw = (
        obs["mv_write_point_slew"] if (has_wp and obs.get("mv_write_point_slew") is not None)
        else (obs["mv_write_point_slew_nom"] if (has_wp and obs.get("mv_write_point_slew_nom") is not None) else obs.get("mv_slew"))
    )
    if slew_pos_raw is not None:
        auth_b = auth_b & (_as_batched(slew_pos_raw, dev, work_dt, unbatched) > 0.0)
    mv_write_auth_ch = auth_b.to(work_dt)

    # Readback stale steps counter
    is_stale = torch.zeros((B, M), device=dev, dtype=torch.bool)
    if obs.get("mv_confirmed") is not None:
        is_stale = is_stale | (_as_batched(obs["mv_confirmed"], dev, work_dt, unbatched) <= 0.5)
    if obs.get("mv_write_window_open") is not None:
        is_stale = is_stale | (_as_batched(obs["mv_write_window_open"], dev, work_dt, unbatched) <= 0.5)
    if has_wp and obs.get("mv_ach_known") is not None:
        is_stale = is_stale | (_as_batched(obs["mv_ach_known"], dev, work_dt, unbatched) <= 0.5)
    is_stale = is_stale & (mv_mask > 0.5)
    if prev_state is not None and prev_state.readback_stale_steps is not None:
        prev_stale = torch.where(has_prev[:, None], prev_state.readback_stale_steps.to(dev, work_dt), torch.zeros((B, M), device=dev, dtype=work_dt))
    else:
        prev_stale = torch.zeros((B, M), device=dev, dtype=work_dt)
    next_stale = torch.where(is_stale, prev_stale + 1.0, torch.zeros_like(prev_stale)) * mv_mask
    readback_stale_age = torch.log1p(next_stale)

    # Channel 19: cmd_vs_real_box_can — k_slew cancels identically: (du/k)*(k*s)/W == du*s/W
    if obs.get("mv_du_cmd") is not None and obs.get("mv_du_real") is not None:
        du_cmd = _as_batched(obs["mv_du_cmd"], dev, work_dt, unbatched)
        du_real = _as_batched(obs["mv_du_real"], dev, work_dt, unbatched)
        if has_wp and obs.get("mv_write_point_slew_nom") is not None:
            slew_nom_eff = _as_batched(obs["mv_write_point_slew_nom"], dev, work_dt, unbatched)
        elif obs.get("mv_prev_slew_nom") is not None:
            slew_nom_eff = _as_batched(obs["mv_prev_slew_nom"], dev, work_dt, unbatched)
        elif obs.get("mv_slew_nom") is not None:
            slew_nom_eff = _as_batched(obs["mv_slew_nom"], dev, work_dt, unbatched)
        elif obs.get("mv_slew") is not None:
            slew_nom_eff = _as_batched(obs["mv_slew"], dev, work_dt, unbatched)
        else:
            slew_nom_eff = torch.zeros_like(w_mv)
        cmd_valid_b = (mv_mask > 0.5) & (slew_nom_eff > 0.0)
        if obs.get("mv_du_cmd_valid") is not None:
            cmd_valid_b = cmd_valid_b & (_as_batched(obs["mv_du_cmd_valid"], dev, work_dt, unbatched) > 0.5)
        if obs.get("mv_du_real_valid") is not None:
            cmd_valid_b = cmd_valid_b & (_as_batched(obs["mv_du_real_valid"], dev, work_dt, unbatched) > 0.5)
        cmd_vs_real_box_can = (
            symlog((du_cmd - du_real) * (slew_nom_eff / w_mv) * 16.0 * s_sign)
            * cmd_valid_b.to(work_dt)
            * open_box_f
        )
    else:
        cmd_vs_real_box_can = torch.zeros_like(u_can)

    mv_feat = (
        torch.stack(
            (
                u_can,
                du_box_can,
                du_req_box_can,
                act_slip_box_can,
                head_lo_box,
                head_hi_box,
                log_head_lo_box,
                log_head_hi_box,
                sign_can,
                mv_mask,
                u_ach_gap_box,
                u_ach_du_box,
                mv_sat_can,
                mv_conf_can,
                has_write_point_ch,
                mv_write_auth_ch,
                mv_ach_same_dim_ch,
                readback_stale_age,
                open_box_f,
                cmd_vs_real_box_can,
            ),
            dim=-1,
        )
        * mv_mask[..., None]
    )

    prev_y_carry = torch.where(has_prev[:, None], prev_state.prev_y.to(dev, work_dt), y) if prev_state is not None else y
    next_y = torch.where(known_b, y, prev_y_carry)
    # Keep tracker in `work_dt` (FP64 for physical units, FP32 for normalized) to guarantee exact affine-unit invariance.
    next_tr = M6ObsTracker(
        prev_y=next_y.detach().to(work_dt),
        prev_tgt=tgt.detach().to(work_dt),
        prev_u=u.detach().to(work_dt),
        prev_act=torch.zeros((B, M), device=dev, dtype=work_dt),
        has_prev=torch.ones(B, device=dev, dtype=torch.bool),
        prev_du_req_box=None,
        prev_ach=next_prev_ach.detach().to(work_dt),
        has_prev_ach=next_has_prev_ach.detach(),
        readback_stale_steps=next_stale.detach().to(work_dt),
    )
    return (
        cv_feat.to(dtype),
        mv_feat.to(dtype),
        pair_prior.to(dtype),
        cv_mask.to(dtype),
        mv_mask.to(dtype),
        s_sign.to(dtype),
        dual_mv.to(torch.bool),
        next_tr,
    )


def extract_m6_step_features(
    obs: Mapping[str, Any],
    prev_state: Optional[M6ObsTracker] = None,
    *,
    units: str = "normalized",
    use_nominal_slew: bool = True,
    obs_version: str = "m2_legacy",
    action_space: str = "slew_v1",
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, M6ObsTracker]:
    """Extract batched odd-symmetric public M.6 step features (`m2_legacy` 16-D MV or `clean_v2` 20-D MV).

    Returns `(cv_feat (B,C,24), mv_feat (B,M,16|20), pair_prior (B,C,M,3), cv_mask (B,C),
    mv_mask (B,M), s_sign (B,M), dual_mv (B,M), next_obs_tracker)`.
    """
    ov = str(obs_version).strip()
    if ov in CLEAN_OBS_VERSIONS:
        return extract_m6_clean_v2_step_features(
            obs,
            prev_state,
            units=units,
            use_nominal_slew=use_nominal_slew,
            action_space=action_space,
            device=device,
            dtype=dtype,
            include_sp_readback_same_dim=(ov == "clean_v3"),
        )
    if ov != "m2_legacy":
        raise ValueError(f"Unsupported obs_version={obs_version!r}; expected one of {VALID_OBS_VERSIONS}")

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

    has_wp_dir_flag = obs.get("mv_wp_dir_known") is not None
    if has_wp_dir_flag:
        dir_known_b = resolve_mv_wp_dir_known(obs, device=dev, unbatched=unbatched)
        gs_orig = _as_batched(obs["gain_sign"], dev, work_dt, unbatched)
        gs_eff = torch.where(dir_known_b, gs_orig, torch.zeros_like(gs_orig))
        obs_eff["gain_sign"] = gs_eff[0] if unbatched else gs_eff

    cv_f, mv_f, pair_raw, cm, mm, s_sign, dual_mv, pair_is_signed = encode_public_obs_m2_dual(
        obs_eff, prev_act_in, device=dev, dtype=work_dt, units=units, mv_dim=MF_M6, use_nominal_slew=use_nominal_slew
    )
    if unbatched:
        cv_f, mv_f, pair_raw, cm, mm, s_sign, dual_mv = (t.unsqueeze(0) for t in (cv_f, mv_f, pair_raw, cm, mm, s_sign, dual_mv))

    edge_m = cm[:, :, None] * mm[:, None, :]
    gs = _as_batched(obs_eff["gain_sign"], dev, work_dt, unbatched)
    pairing_t = _as_batched(obs["pairing"], dev, work_dt, unbatched, ndim_b=3)
    if has_wp_dir_flag:
        dir_known_f = dir_known_b.to(work_dt)
        pair_clean = (pair_raw if pair_is_signed else pair_raw * dir_known_f[:, None, :]) * edge_m
        sign_can_ov = (dir_known_b | (pair_clean.abs().amax(dim=-2) > 0.5)).to(work_dt) * mm
        mv_f = mv_f.clone()
        mv_f[..., 6] = sign_can_ov
        dual_mv = (~dir_known_b) & (mm > 0.5)
    else:
        pair_clean = (pair_raw if pair_is_signed else pair_raw * (gs.abs() > 0.5).to(work_dt)[:, None, :]) * edge_m
    pair_known = (pair_clean.abs() > 0.5).to(work_dt) * edge_m
    has_prior = ((pair_clean.abs() > 0.5) | ((pairing_t.abs() * edge_m) > 0.5)).to(work_dt) * edge_m
    pair_prior = torch.stack((pair_clean, pair_known, has_prior), dim=-1)

    next_y = torch.where(known, y, prev_state.prev_y.to(dev, work_dt) if prev_state is not None else y)
    next_tr = M6ObsTracker(next_y.detach().to(dtype), tgt.detach().to(dtype), u.detach().to(dtype), torch.zeros((B, M), device=dev, dtype=dtype), torch.ones(B, device=dev, dtype=torch.bool))
    return cv_f.to(dtype), mv_f.to(dtype), pair_prior.to(dtype), cm.to(dtype), mm.to(dtype), s_sign.to(dtype), dual_mv.to(torch.bool), next_tr


def _expand_m6_dual_slots(
    mv_feat: torch.Tensor, pair_prior: torch.Tensor, mv_mask: torch.Tensor, dual_mv: torch.Tensor, s_sign: torch.Tensor,
    *, compact_ms: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand `M` physical MVs to `2*M` physical orientation slots `[+phys, -phys]` with exact odd symmetry.

    When `compact_ms=True` (caller guarantees no active `dual_mv` slots and time-invariant canonical signs on active
    MVs across the sequence/episode), returns the compact `Ms = M` canonical slots directly with zero copy/swap.
    """
    if compact_ms:
        return mv_feat, pair_prior, mv_mask, mv_mask
    if int(mv_feat.shape[-1]) == MF_M6_V2:
        dual_b = dual_mv.to(device=mv_mask.device, dtype=torch.bool) & (mv_mask > 0.5)
        mm_neg = mv_mask * dual_b.to(mv_mask.dtype)
        mv_neg = flip_mv_feat_m6_v2(mv_feat) * mm_neg[..., None]
        pair_clean = pair_prior[..., 0]
        pair_clean_slot = torch.cat((pair_clean, (-pair_clean) * mm_neg[..., None, :]), dim=-1)
        mv_slot = torch.cat((mv_feat, mv_neg), dim=-2)
        mm_slot = torch.cat((mv_mask, mm_neg), dim=-1)
        w_pos = torch.where(dual_b, 0.5 * mv_mask, mv_mask)
        w_neg = torch.where(dual_b, 0.5 * mv_mask, torch.zeros_like(mv_mask))
        w_slot = torch.cat((w_pos, w_neg), dim=-1)
    else:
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
    t_k_ring: Optional[torch.Tensor] = None    # (B, n_temp, N, n_kv_heads, W_temp, head_dim)
    t_v_ring: Optional[torch.Tensor] = None    # (B, n_temp, N, n_kv_heads, W_temp, head_dim)
    t_filled: Optional[torch.Tensor] = None    # (B,) long in [0, W_temp]
    t_ptr: int = 0
    t_all_full: bool = False
    t_min_filled: int = 0
    ms_cv_state: Optional[CascadedMSState] = None  # (B, C, d_ms) e1/e2 when use_latent_coord_v2=True
    ms_mv_state: Optional[CascadedMSState] = None  # (B, M_slots, d_ms) e1/e2 when use_latent_coord_v2=True
    bicausal_state: Optional[BiCausalEdgePipeState] = None  # when edge_pipe_mode in ("bicausal_bridge", "bicausal")

    def _map(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        has_prev: Optional[torch.Tensor] = None,
        *,
        kv_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        ms_fn: Optional[Callable[[CascadedMSState], CascadedMSState]] = None,
        bc_fn: Optional[Callable[[BiCausalEdgePipeState], BiCausalEdgePipeState]] = None,
        t_all_full: Optional[bool] = None,
        t_min_filled: Optional[int] = None,
    ) -> "M6State":
        f_kv = fn if kv_fn is None else kv_fn
        f_ms = (lambda s: CascadedMSState(e1=fn(s.e1), e2=fn(s.e2))) if ms_fn is None else ms_fn
        f_bc = (lambda s: s._map(fn)) if bc_fn is None else bc_fn
        return M6State(
            fn(self.gru_h), fn(self.prev_h), fn(self.edge_ema), fn(self.k_ring), fn(self.pipe_ring),
            fn(self.has_prev) if has_prev is None else has_prev, self.ptr, self.filled, self.step_count,
            f_kv(self.t_k_ring) if self.t_k_ring is not None else None,
            f_kv(self.t_v_ring) if self.t_v_ring is not None else None,
            fn(self.t_filled) if self.t_filled is not None else None,
            self.t_ptr,
            self.t_all_full if t_all_full is None else bool(t_all_full),
            self.t_min_filled if t_min_filled is None else int(t_min_filled),
            f_ms(self.ms_cv_state) if self.ms_cv_state is not None else None,
            f_ms(self.ms_mv_state) if self.ms_mv_state is not None else None,
            f_bc(self.bicausal_state) if self.bicausal_state is not None else None,
        )

    def detach(self) -> "M6State":
        return self._map(lambda t: t.detach())

    def clear_short_term_context(self, *, keep_plant_memory: bool = True) -> "M6State":
        return M6State(
            torch.zeros_like(self.gru_h), torch.zeros_like(self.prev_h),
            self.edge_ema.detach().clone() if keep_plant_memory else torch.zeros_like(self.edge_ema),
            torch.zeros_like(self.k_ring), torch.zeros_like(self.pipe_ring),
            torch.zeros_like(self.has_prev), 0, 0, 0,
            torch.zeros_like(self.t_k_ring.transpose(0, 1)).transpose(0, 1) if self.t_k_ring is not None else None,
            torch.zeros_like(self.t_v_ring.transpose(0, 1)).transpose(0, 1) if self.t_v_ring is not None else None,
            torch.zeros_like(self.t_filled) if self.t_filled is not None else None,
            0,
            False,
            0,
            CascadedMSState(torch.zeros_like(self.ms_cv_state.e1), torch.zeros_like(self.ms_cv_state.e2))
            if self.ms_cv_state is not None else None,
            CascadedMSState(torch.zeros_like(self.ms_mv_state.e1), torch.zeros_like(self.ms_mv_state.e2))
            if self.ms_mv_state is not None else None,
            self.bicausal_state.clear_short_term_context(keep_plant_memory=keep_plant_memory)
            if self.bicausal_state is not None else None,
        )


def _cat_m6_states(sts: Sequence[M6State]) -> M6State:
    """Concatenate a sequence of `M6State` (or `M7DeepState`) objects along batch dim 0."""
    s0 = sts[0]
    if type(s0).__name__ == "M7DeepState" and getattr(type(s0), "__module__", "") == "aio.m7.deep_policy":
        from aio.m7.deep_policy import cat_m7_deep_states

        return cat_m7_deep_states(sts)  # type: ignore[arg-type, return-value]
    has_kv = s0.t_k_ring is not None
    has_ms_cv = s0.ms_cv_state is not None
    has_ms_mv = s0.ms_mv_state is not None
    has_bc = s0.bicausal_state is not None
    return M6State(
        torch.cat([s.gru_h for s in sts], dim=0),
        torch.cat([s.prev_h for s in sts], dim=0),
        torch.cat([s.edge_ema for s in sts], dim=0),
        torch.cat([s.k_ring for s in sts], dim=0),
        torch.cat([s.pipe_ring for s in sts], dim=0),
        torch.cat([s.has_prev for s in sts], dim=0),
        s0.ptr, s0.filled, s0.step_count,
        torch.cat([s.t_k_ring.transpose(0, 1) for s in sts if s.t_k_ring is not None], dim=1).transpose(0, 1) if has_kv else None,
        torch.cat([s.t_v_ring.transpose(0, 1) for s in sts if s.t_v_ring is not None], dim=1).transpose(0, 1) if has_kv else None,
        torch.cat([s.t_filled for s in sts if s.t_filled is not None], dim=0) if s0.t_filled is not None else None,
        s0.t_ptr,
        all(s.t_all_full for s in sts) if has_kv else False,
        min(s.t_min_filled for s in sts) if has_kv else 0,
        CascadedMSState(
            e1=torch.cat([s.ms_cv_state.e1 for s in sts if s.ms_cv_state is not None], dim=0),
            e2=torch.cat([s.ms_cv_state.e2 for s in sts if s.ms_cv_state is not None], dim=0),
        ) if has_ms_cv else None,
        CascadedMSState(
            e1=torch.cat([s.ms_mv_state.e1 for s in sts if s.ms_mv_state is not None], dim=0),
            e2=torch.cat([s.ms_mv_state.e2 for s in sts if s.ms_mv_state is not None], dim=0),
        ) if has_ms_mv else None,
        BiCausalEdgePipeState.cat([s.bicausal_state for s in sts if s.bicausal_state is not None])
        if has_bc else None,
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
        self.edge_gate_mode: str = str(cfg.edge_gate_mode)
        self.edge_prior_mode: str = str(cfg.edge_prior_mode)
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

        mf_dim = int(cfg.mf_dim)
        self.pipe_mv_norm = RMSNorm(mf_dim)
        self.mv_pipe_proj = nn.Linear(mf_dim, self.k_pipe, bias=False)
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
            use_soft_or = self.edge_gate_mode == "softmax_sink" and self.edge_prior_mode == "soft_or"
            prior_init = _SOFTMAX_SINK_INIT_PRIOR if use_soft_or else 5.5
            self.pipe_sel_prior: Optional[nn.Parameter] = nn.Parameter(torch.full((), prior_init, dtype=torch.float32))
            null_init = _SOFTMAX_SINK_INIT_NULL if self.edge_gate_mode == "softmax_sink" else -0.5
            self.pipe_null: Optional[nn.Parameter] = nn.Parameter(torch.full((), null_init, dtype=torch.float32))
        else:
            self.pipe_sel_norm = None
            self.pipe_sel = None
            self.pipe_sel_prior = None
            self.pipe_null = None
        self._compiled_fns: dict[str, Any] = {}
        self._compile_min_b: int = 1

    def __deepcopy__(self, memo: dict[int, Any]) -> "GaplessEdgePipeM6":
        return _deepcopy_strip_compiled(self, memo)

    def set_compile_hooks(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        seq_mode: str = "default",
        step_mode: str = "default",
        dynamic: bool = True,
        backend: str = "inductor",
        allow_b1: Optional[bool] = None,
    ) -> None:
        self._compiled_fns.clear()
        eff_allow_b1 = (not bool(dynamic)) if allow_b1 is None else bool(allow_b1)
        self._compile_min_b = 1 if eff_allow_b1 else 2
        if seq or step:
            _configure_m6_dynamo()
        if seq:
            self._compiled_fns["seq_proj_qkm"] = _compile_m6_callable(
                self._proj_qkm, mode=seq_mode, dynamic=dynamic, backend=backend
            )
            self._compiled_fns["seq_finish_base"] = _compile_m6_callable(
                self._finish_edge_pipe_base, mode=seq_mode, dynamic=dynamic, backend=backend
            )
            if self.selective_graph:
                self._compiled_fns["seq_finish_sel"] = _compile_m6_callable(
                    self._finish_edge_pipe_sel, mode=seq_mode, dynamic=dynamic, backend=backend
                )
        if step:
            self._compiled_fns["step_core"] = _compile_m6_callable(
                self._forward_step_core, mode=step_mode, dynamic=dynamic, backend=backend
            )
            self._compiled_fns["step_core_inplace"] = _compile_m6_callable(
                self._forward_step_core_inplace, mode=step_mode, dynamic=dynamic, backend=backend
            )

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

    def _finish_edge_pipe_impl(
        self, ema: torch.Tensor, pair_prior_slot: torch.Tensor, m_bins: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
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
                z_pipe_raw = F.linear(e_sel_f, self.pipe_sel.weight.float(), self.pipe_sel.bias.float())[..., 0]
                z_pipe = apply_edge_prior_logit(
                    z_pipe_raw, self.pipe_sel_prior, hp_f, self.edge_gate_mode, self.edge_prior_mode
                )
                if self.edge_gate_mode == "softmax_sink":
                    c_sz, ms_sz = z_pipe.shape[-2], z_pipe.shape[-1]
                    lead = z_pipe.shape[:-2]
                    log_c = cv_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0).log()
                    sink_c2m = (self.pipe_null.float() + log_c)[..., None, :].expand(*lead, 1, ms_sz)
                    logits_c2m = torch.cat((z_pipe.masked_fill(edge_m_f < 0.5, -1e9), sink_c2m), dim=-2)
                    w_pipe_c2m = torch.softmax(logits_c2m, dim=-2)[..., :-1, :] * edge_m_f

                    log_m = ws_f.sum(dim=-1, keepdim=True).clamp_min(1.0).log()
                    log_ws = torch.log(ws_f.clamp_min(1e-6))[..., None, :]
                    sink_m2c = (self.pipe_null.float() + log_m)[..., :, None].expand(*lead, c_sz, 1)
                    inv_m2c = (edge_m_f < 0.5) | (ws_f[..., None, :] <= 0.0)
                    logits_m2c = torch.cat(((z_pipe + log_ws).masked_fill(inv_m2c, -1e9), sink_m2c), dim=-1)
                    w_pipe_m2c = torch.softmax(logits_m2c, dim=-1)[..., :-1] * edge_m_f
                else:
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
        return e_cm, delta_h_cv, z_pipe

    def _finish_edge_pipe_base(
        self, ema: torch.Tensor, pair_prior_slot: torch.Tensor, m_bins: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_cm, delta_h_cv, _ = self._finish_edge_pipe_impl(ema, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
        return e_cm, delta_h_cv

    def _finish_edge_pipe_sel(
        self, ema: torch.Tensor, pair_prior_slot: torch.Tensor, m_bins: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_cm, delta_h_cv, z_pipe = self._finish_edge_pipe_impl(ema, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
        assert z_pipe is not None
        return e_cm, delta_h_cv, z_pipe

    def _finish_edge_pipe(
        self, ema: torch.Tensor, pair_prior_slot: torch.Tensor, m_bins: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, dt: torch.dtype,
        *, return_sel_logits: bool = False,
    ) -> Union[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        can_comp = (
            ema.ndim == 5
            and ema.shape[0] >= self._compile_min_b
            and ema.shape[1] >= 2
            and ema.shape[2] >= 2
            and ema.shape[3] >= 2
        )
        if return_sel_logits:
            if self.selective_graph:
                fn_sel = self._compiled_fns.get("seq_finish_sel", self._finish_edge_pipe_sel) if can_comp else self._finish_edge_pipe_sel
                return fn_sel(ema, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
            fn_base = self._compiled_fns.get("seq_finish_base", self._finish_edge_pipe_base) if can_comp else self._finish_edge_pipe_base
            e_cm, delta_h_cv = fn_base(ema, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
            return e_cm, delta_h_cv, None
        fn_base = self._compiled_fns.get("seq_finish_base", self._finish_edge_pipe_base) if can_comp else self._finish_edge_pipe_base
        return fn_base(ema, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)

    def forward_seq(
        self, h_cv: torch.Tensor, dh_cv: torch.Tensor, h_mv: torch.Tensor, dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor, pair_prior_slot: torch.Tensor, cv_mask: torch.Tensor,
        mm_slot: torch.Tensor, w_slot: torch.Tensor, state: Optional[M6State], *, ema_block: int = 128,
        return_sel_logits: bool = False,
    ) -> tuple[Any, ...]:
        B, T, C, _ = h_cv.shape
        Ms, dev, dt = h_mv.shape[2], h_cv.device, h_cv.dtype
        can_comp = (B >= self._compile_min_b) and (T >= 2) and (C >= 2) and (Ms >= 2)
        proj_fn = self._compiled_fns.get("seq_proj_qkm", self._proj_qkm) if can_comp else self._proj_qkm
        q_g, k, m_t = proj_fn(h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot)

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

    def _forward_step_core(
        self, h_cv: torch.Tensor, dh_cv: torch.Tensor, h_mv: torch.Tensor, dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor, pair_prior_slot: torch.Tensor, cv_mask: torch.Tensor,
        mm_slot: torch.Tensor, w_slot: torch.Tensor,
        k_ring: torch.Tensor, pipe_ring: torch.Tensor, edge_ema: torch.Tensor,
        ptr_t: torch.Tensor, filled_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = h_cv.shape
        Ms, dt = h_mv.shape[1], h_cv.dtype
        q_g, k_cur, m_cur = self._proj_qkm(h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot)

        k_bins = _aggregate_bins_step(k_ring, ptr_t[0], filled_t, self.max_lag, self._ar_lags, self._bin_mean)
        m_bins = _aggregate_bins_step(pipe_ring, ptr_t[0], filled_t, self.max_lag, self._ar_lags, self._bin_sqrt).reshape(B, Ms, self.d_pipe)
        k_ring_n = k_ring.to(h_cv.device).index_copy(2, ptr_t, k_cur.to(k_ring.dtype).unsqueeze(2))
        p_ring_n = pipe_ring.to(h_cv.device).index_copy(2, ptr_t, m_cur.to(pipe_ring.dtype).unsqueeze(2))

        pm_f = (cv_mask[:, :, None] * mm_slot[:, None, :]).float()
        psi = (q_g.float().unsqueeze(2) * k_bins.unsqueeze(1)).reshape(B, C, Ms, self.d_raw) * pm_f[..., None]
        gam = self._gammas()
        ema_next = gam * edge_ema.float() + (1.0 - gam) * torch.cat((psi, psi), dim=-1)
        e_cm, delta_h_cv = self._finish_edge_pipe_base(ema_next, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
        return e_cm, delta_h_cv, ema_next, k_ring_n, p_ring_n

    def _forward_step_core_inplace(
        self, h_cv: torch.Tensor, dh_cv: torch.Tensor, h_mv: torch.Tensor, dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor, pair_prior_slot: torch.Tensor, cv_mask: torch.Tensor,
        mm_slot: torch.Tensor, w_slot: torch.Tensor,
        k_ring: torch.Tensor, pipe_ring: torch.Tensor, edge_ema: torch.Tensor,
        ptr_t: torch.Tensor, filled_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = h_cv.shape
        Ms, dt = h_mv.shape[1], h_cv.dtype
        q_g, k_cur, m_cur = self._proj_qkm(h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot)

        k_bins = _aggregate_bins_step(k_ring, ptr_t[0], filled_t, self.max_lag, self._ar_lags, self._bin_mean)
        m_bins = _aggregate_bins_step(pipe_ring, ptr_t[0], filled_t, self.max_lag, self._ar_lags, self._bin_sqrt).reshape(B, Ms, self.d_pipe)
        k_ring.index_copy_(2, ptr_t, k_cur.to(k_ring.dtype).unsqueeze(2))
        pipe_ring.index_copy_(2, ptr_t, m_cur.to(pipe_ring.dtype).unsqueeze(2))

        pm_f = (cv_mask[:, :, None] * mm_slot[:, None, :]).float()
        psi = (q_g.float().unsqueeze(2) * k_bins.unsqueeze(1)).reshape(B, C, Ms, self.d_raw) * pm_f[..., None]
        gam = self._gammas()
        ema_next = gam * edge_ema.float() + (1.0 - gam) * torch.cat((psi, psi), dim=-1)
        e_cm, delta_h_cv = self._finish_edge_pipe_base(ema_next, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
        return e_cm, delta_h_cv, ema_next

    def forward_step(
        self, h_cv: torch.Tensor, dh_cv: torch.Tensor, h_mv: torch.Tensor, dh_mv: torch.Tensor,
        mv_feat_slot: torch.Tensor, pair_prior_slot: torch.Tensor, cv_mask: torch.Tensor,
        mm_slot: torch.Tensor, w_slot: torch.Tensor, state: M6State,
        *, inplace_state: bool = False, step_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        w_p = self.max_lag + 1
        B_s, C_s, _ = h_cv.shape
        Ms_s = h_mv.shape[1]
        eff_inplace = (
            bool(inplace_state)
            and (not torch.is_grad_enabled())
            and state.k_ring.device == h_cv.device
            and state.pipe_ring.device == h_cv.device
        )
        can_comp = (B_s >= self._compile_min_b) and (C_s >= 2) and (Ms_s >= 2)
        step_fn = self._compiled_fns.get("step_core_inplace" if eff_inplace else "step_core") if can_comp else None
        if step_fn is not None or step_meta is not None:
            if step_meta is not None:
                ptr_t, filled_t = step_meta
            else:
                m2 = torch.tensor([state.ptr, state.filled], device=h_cv.device, dtype=torch.long)
                ptr_t, filled_t = m2[0:1], m2[1]
            if eff_inplace:
                fn_ip = step_fn if step_fn is not None else self._forward_step_core_inplace
                e_cm, delta_h_cv, ema_next = fn_ip(
                    h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, pair_prior_slot, cv_mask, mm_slot, w_slot,
                    state.k_ring, state.pipe_ring, state.edge_ema, ptr_t, filled_t,
                )
                return e_cm, delta_h_cv, ema_next, state.k_ring, state.pipe_ring, (state.ptr + 1) % w_p, min(state.filled + 1, self.max_lag)
            fn = step_fn if step_fn is not None else self._forward_step_core
            e_cm, delta_h_cv, ema_next, k_ring_n, p_ring_n = fn(
                h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, pair_prior_slot, cv_mask, mm_slot, w_slot,
                state.k_ring, state.pipe_ring, state.edge_ema, ptr_t, filled_t,
            )
            return e_cm, delta_h_cv, ema_next, k_ring_n, p_ring_n, (state.ptr + 1) % w_p, min(state.filled + 1, self.max_lag)

        B, C, _ = h_cv.shape
        Ms, dt = h_mv.shape[1], h_cv.dtype
        q_g, k_cur, m_cur = self._proj_qkm(h_cv, dh_cv, h_mv, dh_mv, mv_feat_slot, cv_mask, mm_slot)

        k_bins = _aggregate_bins_step(state.k_ring, state.ptr, state.filled, self.max_lag, self._ar_lags, self._bin_mean)
        m_bins = _aggregate_bins_step(state.pipe_ring, state.ptr, state.filled, self.max_lag, self._ar_lags, self._bin_sqrt).reshape(B, Ms, self.d_pipe)
        eff_inplace = (
            bool(inplace_state)
            and (not torch.is_grad_enabled())
            and state.k_ring.device == k_cur.device
            and state.pipe_ring.device == m_cur.device
        )
        if eff_inplace:
            k_ring_n, p_ring_n = state.k_ring, state.pipe_ring
        else:
            k_ring_n, p_ring_n = state.k_ring.to(k_cur.device).clone(), state.pipe_ring.to(m_cur.device).clone()
        k_ring_n[:, :, state.ptr] = k_cur.to(k_ring_n.dtype)
        p_ring_n[:, :, state.ptr] = m_cur.to(p_ring_n.dtype)

        pm_f = (cv_mask[:, :, None] * mm_slot[:, None, :]).float()
        psi = (q_g.float().unsqueeze(2) * k_bins.unsqueeze(1)).reshape(B, C, Ms, self.d_raw) * pm_f[..., None]
        gam = self._gammas()
        ema_next = gam * state.edge_ema.float() + (1.0 - gam) * torch.cat((psi, psi), dim=-1)
        e_cm, delta_h_cv = self._finish_edge_pipe_base(ema_next, pair_prior_slot, m_bins, cv_mask, mm_slot, w_slot, dt)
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
        self.register_buffer("_ar_w", torch.arange(self.window, dtype=torch.long), persistent=False)
        self._compiled_fns: dict[str, Any] = {}
        self._compile_dynamic: bool = True
        self._compile_min_b: int = 1

    def __deepcopy__(self, memo: dict[int, Any]) -> "CausalTemporalAttn":
        return _deepcopy_strip_compiled(self, memo)

    def set_compile_hooks(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        seq_mode: str = "default",
        step_mode: str = "default",
        dynamic: bool = True,
        backend: str = "inductor",
        allow_b1: Optional[bool] = None,
    ) -> None:
        self._compiled_fns.clear()
        self._compile_dynamic = bool(dynamic)
        eff_allow_b1 = (not bool(dynamic)) if allow_b1 is None else bool(allow_b1)
        self._compile_min_b = 1 if eff_allow_b1 else 2
        if seq or step:
            _configure_m6_dynamo()
        if seq:
            self._compiled_fns["seq_nopref"] = _compile_m6_callable(
                self._forward_seq_nopref_core, mode=seq_mode, dynamic=dynamic, backend=backend
            )
            self._compiled_fns["seq_pref"] = _compile_m6_callable(
                self._forward_seq_pref_core, mode=seq_mode, dynamic=dynamic, backend=backend
            )
        if step:
            self._compiled_fns["step_core"] = _compile_m6_callable(
                self._forward_step_core, mode=step_mode, dynamic=dynamic, backend=backend
            )
            self._compiled_fns["step_core_inplace"] = _compile_m6_callable(
                self._forward_step_core_inplace, mode=step_mode, dynamic=dynamic, backend=backend
            )

    def _rope_cos_sin(self, pos: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        ang = pos.to(device=self._inv_freq.device, dtype=torch.float32)[:, None] * self._inv_freq[None, :]
        return ang.cos().to(dtype), ang.sin().to(dtype)

    def _forward_seq_nopref_core(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, _ = x.shape
        H, H_kv, dh, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window
        dev = x.device

        xn = self.norm(x)
        q = self.q_norm(self.q_proj(xn).reshape(B, T, N, H, dh)).permute(0, 2, 3, 1, 4)
        k = self.k_norm(self.k_proj(xn).reshape(B, T, N, H_kv, dh)).permute(0, 2, 3, 1, 4)
        v = self.v_proj(xn).reshape(B, T, N, H_kv, dh).permute(0, 2, 3, 1, 4)

        q = _apply_rope_1d(q, cos[None, None, None], sin[None, None, None])
        k = _apply_rope_1d(k, cos[None, None, None], sin[None, None, None])

        q_idx = torch.arange(T, device=dev, dtype=torch.long)[:, None]
        k_idx = torch.arange(T, device=dev, dtype=torch.long)[None, :]
        diff = q_idx - k_idx
        win_ok = (diff >= 0) & (diff < W)

        y = F.scaled_dot_product_attention(
            q.reshape(B * N, H, T, dh),
            k.reshape(B * N, H_kv, T, dh),
            v.reshape(B * N, H_kv, T, dh),
            attn_mask=win_ok,
            enable_gqa=(self.n_rep > 1),
        )
        y = y.reshape(B, N, H, T, dh).permute(0, 3, 1, 2, 4).reshape(B, T, N, self.d_ch)
        x_out = x + self.out_proj(y) * on[..., None]

        # Pack last min(W, T) rotated keys/values chronologically into SDPA-native detached ring buffer (B, N, H_kv, W, dh)
        if T >= W:
            k_ring = k[:, :, :, -W:].detach().contiguous()
            v_ring = v[:, :, :, -W:].detach().contiguous()
        else:
            k_ring = k.new_zeros(B, N, H_kv, W, dh)
            v_ring = v.new_zeros(B, N, H_kv, W, dh)
            k_ring[:, :, :, :T] = k.detach()
            v_ring[:, :, :, :T] = v.detach()
        return x_out, k_ring, v_ring

    def _forward_seq_pref_core(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_pref: torch.Tensor,
        v_pref: torch.Tensor,
        pf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, _ = x.shape
        H, H_kv, dh, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window
        dev, dt = x.device, x.dtype

        xn = self.norm(x)
        q = self.q_norm(self.q_proj(xn).reshape(B, T, N, H, dh)).permute(0, 2, 3, 1, 4)
        k = self.k_norm(self.k_proj(xn).reshape(B, T, N, H_kv, dh)).permute(0, 2, 3, 1, 4)
        v = self.v_proj(xn).reshape(B, T, N, H_kv, dh).permute(0, 2, 3, 1, 4)

        q = _apply_rope_1d(q, cos[None, None, None], sin[None, None, None])
        k = _apply_rope_1d(k, cos[None, None, None], sin[None, None, None])

        L_p = k_pref.shape[3]
        k_all = torch.cat((k_pref.to(device=dev, dtype=dt), k), dim=3)
        v_all = torch.cat((v_pref.to(device=dev, dtype=dt), v), dim=3)
        L_k = L_p + T
        q_idx = torch.arange(T, device=dev, dtype=torch.long)[:, None] + L_p
        k_idx = torch.arange(L_k, device=dev, dtype=torch.long)[None, :]
        diff = q_idx - k_idx
        win_ok = (diff >= 0) & (diff < W)
        k_valid = k_idx >= (L_p - pf.to(device=dev, dtype=torch.long).clamp_max(L_p)[:, None])
        attn_mask = (win_ok[None, None, None] & k_valid[:, None, None, None, :]).expand(B, N, 1, T, L_k).reshape(B * N, 1, T, L_k)

        y = F.scaled_dot_product_attention(
            q.reshape(B * N, H, T, dh),
            k_all.reshape(B * N, H_kv, L_k, dh),
            v_all.reshape(B * N, H_kv, L_k, dh),
            attn_mask=attn_mask,
            enable_gqa=(self.n_rep > 1),
        )
        y = y.reshape(B, N, H, T, dh).permute(0, 3, 1, 2, 4).reshape(B, T, N, self.d_ch)
        x_out = x + self.out_proj(y) * on[..., None]

        # Pack last min(W, L_k) rotated keys/values chronologically into SDPA-native detached ring buffer (B, N, H_kv, W, dh)
        if L_k >= W:
            k_ring = k_all[:, :, :, -W:].detach().contiguous()
            v_ring = v_all[:, :, :, -W:].detach().contiguous()
        else:
            k_ring = k_all.new_zeros(B, N, H_kv, W, dh)
            v_ring = v_all.new_zeros(B, N, H_kv, W, dh)
            k_ring[:, :, :, :L_k] = k_all.detach()
            v_ring[:, :, :, :L_k] = v_all.detach()
        return x_out, k_ring, v_ring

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
        dev, dt = x.device, x.dtype
        can_comp = (B >= self._compile_min_b) and (T >= 2) and (N >= 4)
        cos, sin = self._rope_cos_sin(torch.arange(t0, t0 + T, device=dev, dtype=torch.long), dt)
        if k_pref is not None and v_pref is not None and k_pref.shape[3] > 0:
            L_p = int(k_pref.shape[3])
            pf = pref_filled if pref_filled is not None else torch.full((B,), L_p, device=dev, dtype=torch.long)
            # Under static compilation (`dynamic=False`), left-pad short prefix KV up to fixed `W`
            # whenever `L_p + T >= W` so variable event-centered prefix lengths share one static graph.
            W = self.window
            if (
                can_comp
                and ("seq_pref" in self._compiled_fns)
                and (not self._compile_dynamic)
                and (0 < L_p < W)
                and (L_p + T >= W)
            ):
                pad_l = W - L_p
                k_pad = k_pref.new_zeros((k_pref.shape[0], k_pref.shape[1], k_pref.shape[2], W, k_pref.shape[4]))
                v_pad = v_pref.new_zeros((v_pref.shape[0], v_pref.shape[1], v_pref.shape[2], W, v_pref.shape[4]))
                k_pad[:, :, :, pad_l:] = k_pref
                v_pad[:, :, :, pad_l:] = v_pref
                k_pref, v_pref, L_p = k_pad, v_pad, W
            fn_p = self._compiled_fns.get("seq_pref", self._forward_seq_pref_core) if (can_comp and L_p >= 2) else self._forward_seq_pref_core
            return fn_p(x, on, cos, sin, k_pref, v_pref, pf)
        fn_np = self._compiled_fns.get("seq_nopref", self._forward_seq_nopref_core) if can_comp else self._forward_seq_nopref_core
        return fn_np(x, on, cos, sin)

    def _forward_step_core(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        t_ptr_t: torch.Tensor,
        t_filled: torch.Tensor,
        t0_t: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
        all_full: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        H, H_kv, dh, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window
        dev, dt = x.device, x.dtype

        xn = self.norm(x)
        q = self.q_norm(self.q_proj(xn).reshape(B, N, H, dh)).unsqueeze(-2)
        k_cur = self.k_norm(self.k_proj(xn).reshape(B, N, H_kv, dh))
        v_cur = self.v_proj(xn).reshape(B, N, H_kv, dh)

        ang = t0_t[0].to(dtype=torch.float32) * self._inv_freq
        cos, sin = ang.cos().to(dt), ang.sin().to(dt)
        q = _apply_rope_1d(q, cos, sin)
        k_cur = _apply_rope_1d(k_cur, cos, sin)

        k_ring_n = k_ring.to(device=dev, dtype=dt).index_copy(3, t_ptr_t, k_cur.to(dt).unsqueeze(3))
        v_ring_n = v_ring.to(device=dev, dtype=dt).index_copy(3, t_ptr_t, v_cur.to(dt).unsqueeze(3))

        if all_full:
            attn_m: Optional[torch.Tensor] = None
        elif step_mask is not None:
            attn_m = step_mask
        else:
            filled_n = (t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
            slot_age = torch.remainder(t_ptr_t[0] - self._ar_w, W)
            valid = slot_age[None, :] < filled_n[:, None]
            attn_m = valid[:, None, None, None, :].expand(B, N, 1, 1, W).reshape(B * N, 1, 1, W)

        # Zero-copy GQA-as-`q_len=n_rep` SDPA: avoids 4x KV copy when `attn_m` is non-None (2.45x faster, bit-identical).
        y = F.scaled_dot_product_attention(
            q.reshape(B * N, H_kv, self.n_rep, dh),
            k_ring_n.to(q.dtype).reshape(B * N, H_kv, W, dh),
            v_ring_n.to(q.dtype).reshape(B * N, H_kv, W, dh),
            attn_mask=attn_m,
        )
        y = y.reshape(B, N, self.d_ch)
        return x + self.out_proj(y) * on[..., None], k_ring_n.detach(), v_ring_n.detach()

    def _forward_step_core_inplace(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        t_ptr_t: torch.Tensor,
        t0_t: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        H, H_kv, dh, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window
        dt = x.dtype

        xn = self.norm(x)
        q = self.q_norm(self.q_proj(xn).reshape(B, N, H, dh)).unsqueeze(-2)
        k_cur = self.k_norm(self.k_proj(xn).reshape(B, N, H_kv, dh))
        v_cur = self.v_proj(xn).reshape(B, N, H_kv, dh)

        ang = t0_t[0].to(dtype=torch.float32) * self._inv_freq
        cos, sin = ang.cos().to(dt), ang.sin().to(dt)
        q = _apply_rope_1d(q, cos, sin)
        k_cur = _apply_rope_1d(k_cur, cos, sin)

        k_ring.index_copy_(3, t_ptr_t, k_cur.to(k_ring.dtype).unsqueeze(3))
        v_ring.index_copy_(3, t_ptr_t, v_cur.to(v_ring.dtype).unsqueeze(3))

        # Zero-copy GQA-as-`q_len=n_rep` SDPA: avoids 4x KV copy when `step_mask` is non-None (2.45x faster, bit-identical).
        y = F.scaled_dot_product_attention(
            q.reshape(B * N, H_kv, self.n_rep, dh),
            k_ring.to(q.dtype).reshape(B * N, H_kv, W, dh),
            v_ring.to(q.dtype).reshape(B * N, H_kv, W, dh),
            attn_mask=step_mask,
        )
        y = y.reshape(B, N, self.d_ch)
        return x + self.out_proj(y) * on[..., None]

    def forward_step(
        self,
        x: torch.Tensor,
        on: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        t_ptr: int,
        t_filled: torch.Tensor,
        t0: int,
        *,
        all_full: Optional[bool] = None,
        inplace_state: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        mask_ready: bool = False,
        step_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        dev, dt, W = x.device, x.dtype, self.window
        eff_inplace = (
            bool(inplace_state)
            and (not torch.is_grad_enabled())
            and k_ring.device == dev
            and k_ring.dtype == dt
            and k_ring.is_contiguous()
            and v_ring.device == dev
            and v_ring.dtype == dt
            and v_ring.is_contiguous()
        )
        can_comp = (B >= self._compile_min_b) and (N >= 4)
        step_fn = self._compiled_fns.get("step_core_inplace" if eff_inplace else "step_core") if can_comp else None
        if step_fn is not None or step_meta is not None:
            if step_meta is not None:
                t_ptr_t, t0_t = step_meta
            else:
                m2 = torch.tensor([int(t_ptr), int(t0)], device=dev, dtype=torch.long)
                t_ptr_t, t0_t = m2[0:1], m2[1:2]
            if mask_ready:
                s_mask = attn_mask
                af_b = s_mask is None
            elif all_full:
                s_mask = None
                af_b = True
            else:
                s_mask = None
                af_b = False
            if eff_inplace:
                if (not mask_ready) and (not af_b):
                    filled_n = (t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
                    slot_age = torch.remainder(t_ptr_t[0] - self._ar_w, W)
                    valid = slot_age[None, :] < filled_n[:, None]
                    s_mask = valid[:, None, None, None, :].expand(B, N, 1, 1, W).reshape(B * N, 1, 1, W)
                fn_ip = step_fn if step_fn is not None else self._forward_step_core_inplace
                x_o = fn_ip(x, on, k_ring, v_ring, t_ptr_t, t0_t, s_mask)
                return x_o, k_ring.detach(), v_ring.detach()
            fn = step_fn if step_fn is not None else self._forward_step_core
            return fn(x, on, k_ring, v_ring, t_ptr_t, t_filled, t0_t, s_mask, af_b)

        B, N, _ = x.shape
        H, H_kv, dh, W = self.n_heads, self.n_kv_heads, self.head_dim, self.window
        dev, dt = x.device, x.dtype

        xn = self.norm(x)
        q = self.q_norm(self.q_proj(xn).reshape(B, N, H, dh)).unsqueeze(-2)
        k_cur = self.k_norm(self.k_proj(xn).reshape(B, N, H_kv, dh))
        v_cur = self.v_proj(xn).reshape(B, N, H_kv, dh)

        ang = float(t0) * self._inv_freq
        cos, sin = ang.cos().to(dt), ang.sin().to(dt)
        q = _apply_rope_1d(q, cos, sin)
        k_cur = _apply_rope_1d(k_cur, cos, sin)

        eff_inplace = (
            bool(inplace_state)
            and (not torch.is_grad_enabled())
            and k_ring.device == dev
            and k_ring.dtype == dt
            and v_ring.device == dev
            and v_ring.dtype == dt
        )
        if eff_inplace:
            k_ring_n, v_ring_n = k_ring, v_ring
        else:
            k_ring_n = k_ring.to(device=dev, dtype=dt).clone()
            v_ring_n = v_ring.to(device=dev, dtype=dt).clone()
        k_ring_n[:, :, :, t_ptr] = k_cur
        v_ring_n[:, :, :, t_ptr] = v_cur

        if mask_ready:
            step_mask = attn_mask
        elif all_full:
            step_mask = None
        else:
            filled_n = (t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
            if all_full is None and bool((filled_n == W).all().item()):
                step_mask = None
            else:
                slot_age = (int(t_ptr) - self._ar_w) % W
                valid = slot_age[None, :] < filled_n[:, None]
                step_mask = valid[:, None, None, None, :].expand(B, N, 1, 1, W).reshape(B * N, 1, 1, W)

        # Zero-copy GQA-as-`q_len=n_rep` SDPA: avoids 4x KV copy when `step_mask` is non-None (2.45x faster, bit-identical).
        y = F.scaled_dot_product_attention(
            q.reshape(B * N, H_kv, self.n_rep, dh),
            k_ring_n.reshape(B * N, H_kv, W, dh),
            v_ring_n.reshape(B * N, H_kv, W, dh),
            attn_mask=step_mask,
        )
        y = y.reshape(B, N, self.d_ch)
        return x + self.out_proj(y) * on[..., None], k_ring_n.detach(), v_ring_n.detach()


class CoupledGraphBlock(nn.Module):
    """Optional Interleaved Causal Temporal Attn + Pre-RMSNorm Edge-Biased Coupled Graph Attn + SwiGLU."""

    def __init__(
        self, d_ch: int, d_edge: int, n_heads: int, d_ff: int, *,
        n_layers: int = 1, use_temporal: bool = False, temp_window: int = 128,
        selective_graph: bool = False, edge_gate_mode: str = "sigmoid_sq",
        edge_prior_mode: Optional[str] = None,
        use_latent_coord_v2: bool = False,
    ) -> None:
        super().__init__()
        self.d_ch, self.n_heads, self.head_dim = d_ch, n_heads, d_ch // n_heads
        self.selective_graph: bool = bool(selective_graph)
        self.edge_gate_mode: str = str(edge_gate_mode)
        self.edge_prior_mode: str = (
            ("soft_or" if self.edge_gate_mode == "softmax_sink" else "additive")
            if edge_prior_mode is None
            else str(edge_prior_mode)
        )
        self.use_latent_coord_v2: bool = bool(use_latent_coord_v2)
        res_scale = 1.0 / math.sqrt(2.0 * max(1, int(n_layers)))
        self.temp_attn: Optional[CausalTemporalAttn] = (
            CausalTemporalAttn(d_ch, n_heads, window=temp_window, n_layers=n_layers) if use_temporal else None
        )
        self.two_hop_bias: Optional[TwoHopSharedNeighborBias] = (
            TwoHopSharedNeighborBias(d_edge, n_heads) if self.use_latent_coord_v2 else None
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
            use_soft_or = self.edge_gate_mode == "softmax_sink" and self.edge_prior_mode == "soft_or"
            prior_init = _SOFTMAX_SINK_INIT_PRIOR if use_soft_or else 5.5
            self.sel_prior_c2m: Optional[nn.Parameter] = nn.Parameter(torch.full((), prior_init, dtype=torch.float32))
            self.sel_prior_m2c: Optional[nn.Parameter] = nn.Parameter(torch.full((), prior_init, dtype=torch.float32))
            null_init = _SOFTMAX_SINK_INIT_NULL if self.edge_gate_mode == "softmax_sink" else -0.5
            self.null_c2m: Optional[nn.Parameter] = nn.Parameter(torch.full((), null_init, dtype=torch.float32))
            self.null_m2c: Optional[nn.Parameter] = nn.Parameter(torch.full((), null_init, dtype=torch.float32))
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
        self._compiled_fns: dict[str, Any] = {}
        self._compile_min_b: int = 1

    def __deepcopy__(self, memo: dict[int, Any]) -> "CoupledGraphBlock":
        return _deepcopy_strip_compiled(self, memo)

    def set_compile_hooks(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        seq_mode: str = "default",
        step_mode: str = "default",
        dynamic: bool = True,
        backend: str = "inductor",
        is_last_layer: bool = False,
        allow_b1: Optional[bool] = None,
    ) -> None:
        self._compiled_fns.clear()
        eff_allow_b1 = (not bool(dynamic)) if allow_b1 is None else bool(allow_b1)
        self._compile_min_b = 1 if eff_allow_b1 else 2
        if seq or step:
            _configure_m6_dynamo()
        if self.temp_attn is not None:
            self.temp_attn.set_compile_hooks(
                seq=seq, step=step, seq_mode=seq_mode, step_mode=step_mode,
                dynamic=dynamic, backend=backend, allow_b1=eff_allow_b1,
            )
        if seq:
            self._compiled_fns["seq_spatial_base"] = _compile_m6_callable(
                self._spatial_and_ffn_seq_base, mode=seq_mode, dynamic=dynamic, backend=backend
            )
            if self.selective_graph:
                self._compiled_fns["seq_spatial_sel"] = _compile_m6_callable(
                    self._spatial_and_ffn_seq_sel, mode=seq_mode, dynamic=dynamic, backend=backend
                )
            if is_last_layer:
                self._compiled_fns["seq_spatial_mv_only"] = _compile_m6_callable(
                    self._spatial_and_ffn_seq_mv_only, mode=seq_mode, dynamic=dynamic, backend=backend
                )
                if self.use_latent_coord_v2:
                    self._compiled_fns["seq_spatial_mv_cv_pre"] = _compile_m6_callable(
                        self._spatial_and_ffn_seq_mv_cv_pre, mode=seq_mode, dynamic=dynamic, backend=backend
                    )
                    self._compiled_fns["seq_spatial_base_cv_pre"] = _compile_m6_callable(
                        self._spatial_and_ffn_seq_base_cv_pre, mode=seq_mode, dynamic=dynamic, backend=backend
                    )
                    if self.selective_graph:
                        self._compiled_fns["seq_spatial_sel_cv_pre"] = _compile_m6_callable(
                            self._spatial_and_ffn_seq_sel_cv_pre, mode=seq_mode, dynamic=dynamic, backend=backend
                        )
        if step:
            self._compiled_fns["step_spatial_base"] = _compile_m6_callable(
                self._spatial_and_ffn_base, mode=step_mode, dynamic=dynamic, backend=backend
            )
            if is_last_layer:
                self._compiled_fns["step_spatial_mv_only"] = _compile_m6_callable(
                    self._spatial_and_ffn_mv_only, mode=step_mode, dynamic=dynamic, backend=backend
                )
                if self.use_latent_coord_v2:
                    self._compiled_fns["step_spatial_mv_cv_pre"] = _compile_m6_callable(
                        self._spatial_and_ffn_mv_cv_pre, mode=step_mode, dynamic=dynamic, backend=backend
                    )
                    self._compiled_fns["step_spatial_base_cv_pre"] = _compile_m6_callable(
                        self._spatial_and_ffn_base_cv_pre, mode=step_mode, dynamic=dynamic, backend=backend
                    )

    def _spatial_and_ffn_base(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> torch.Tensor:
        out = self._spatial_and_ffn(
            x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=False,
        )
        assert isinstance(out, torch.Tensor)
        return out

    def _spatial_and_ffn_mv_only(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> torch.Tensor:
        out = self._spatial_and_ffn(
            x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=True,
        )
        assert isinstance(out, torch.Tensor)
        return out

    def _spatial_and_ffn_mv_cv_pre(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self._spatial_and_ffn(
            x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=True, return_cv_pre_tail=True,
        )
        assert isinstance(out, tuple)
        return out[0], out[1]

    def _spatial_and_ffn_base_cv_pre(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self._spatial_and_ffn(
            x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=False, return_cv_pre_tail=True,
        )
        assert isinstance(out, tuple)
        return out[0], out[1]

    def _spatial_and_ffn_seq_base(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> torch.Tensor:
        B, T, N, d = x.shape
        out = self._spatial_and_ffn(
            x.reshape(B * T, N, d), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=False,
        )
        assert isinstance(out, torch.Tensor)
        return out.reshape(B, T, N, d)

    def _spatial_and_ffn_seq_mv_only(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> torch.Tensor:
        B, T, N, d = x.shape
        Ms = e_cm.shape[2]
        out = self._spatial_and_ffn(
            x.reshape(B * T, N, d), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=True,
        )
        assert isinstance(out, torch.Tensor)
        return out.reshape(B, T, Ms, d)

    def _spatial_and_ffn_seq_mv_cv_pre(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, N, d = x.shape
        C, Ms = e_cm.shape[1], e_cm.shape[2]
        out = self._spatial_and_ffn(
            x.reshape(B * T, N, d), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=True, return_cv_pre_tail=True,
        )
        assert isinstance(out, tuple)
        return out[0].reshape(B, T, Ms, d), out[1].reshape(B, T, C, d)

    def _spatial_and_ffn_seq_base_cv_pre(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, N, d = x.shape
        C = e_cm.shape[1]
        out = self._spatial_and_ffn(
            x.reshape(B * T, N, d), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=False, skip_cv_tail=False, return_cv_pre_tail=True,
        )
        assert isinstance(out, tuple)
        return out[0].reshape(B, T, N, d), out[1].reshape(B, T, C, d)

    def _spatial_and_ffn_seq_sel(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, d = x.shape
        C, Ms = e_cm.shape[1], e_cm.shape[2]
        out = self._spatial_and_ffn(
            x.reshape(B * T, N, d), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=True, skip_cv_tail=False,
        )
        assert isinstance(out, tuple) and out[1] is not None and out[2] is not None
        return out[0].reshape(B, T, N, d), out[1].reshape(B, T, C, Ms), out[2].reshape(B, T, C, Ms)

    def _spatial_and_ffn_seq_sel_cv_pre(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, d = x.shape
        C, Ms = e_cm.shape[1], e_cm.shape[2]
        out = self._spatial_and_ffn(
            x.reshape(B * T, N, d), e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on.reshape(B * T, N), key_log_mask, inv_ncv, inv_nmv, log_n,
            return_sel_logits=True, skip_cv_tail=False, return_cv_pre_tail=True,
        )
        assert isinstance(out, tuple) and out[1] is not None and out[2] is not None
        return out[0].reshape(B, T, N, d), out[1].reshape(B, T, C, Ms), out[2].reshape(B, T, C, Ms), out[3].reshape(B, T, C, d)

    def _spatial_and_ffn(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
        *, return_sel_logits: bool = False, skip_cv_tail: bool = False,
        cv_bias: Optional[torch.Tensor] = None, mv_bias: Optional[torch.Tensor] = None,
        return_cv_pre_tail: bool = False,
    ) -> Union[torch.Tensor, tuple[Any, ...]]:
        if skip_cv_tail and return_sel_logits:
            raise ValueError("skip_cv_tail=True is incompatible with return_sel_logits=True")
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
        if cv_bias is not None and mv_bias is not None:
            b_cc = cv_bias.to(b_c2m.dtype)
            b_mm = mv_bias.to(b_c2m.dtype)
        elif self.two_hop_bias is not None:
            th = self.two_hop_bias(e_cm, cv_mask, mm_slot, mv_weight=w_slot)
            b_cc = th.b_cc.permute(0, 3, 1, 2).to(b_c2m.dtype)
            b_mm = th.b_mm.permute(0, 3, 1, 2).to(b_c2m.dtype)
        else:
            b_cc = b_c2m.new_zeros(N_bt, H, C, C)
            b_mm = b_c2m.new_zeros(N_bt, H, Ms, Ms)
        attn_bias = torch.cat(
            (torch.cat((b_cc, b_c2m), dim=-1), torch.cat((b_m2c, b_mm), dim=-1)),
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
        x_cv_pre = x[:, :C] if return_cv_pre_tail else None

        if skip_cv_tail:
            # Last-layer MV-only tail: skips dead m2c edge gate/aggregation + CV SwiGLU FFN with 0.000e+00 MV parity.
            xb_cv = self.norm_bi(x[:, :C])
            if self.selective_graph:
                assert self.sel_c2m is not None and self.sel_c2m.bias is not None
                assert self.sel_prior_c2m is not None and self.null_c2m is not None
                with torch.amp.autocast(device_type=en.device.type, enabled=False):
                    en_f, hp_f = en.float(), hp.float()
                    edge_m_f = (cv_mask.float() > 0.5).float()[..., :, None] * (mm_slot.float() > 0.5).float()[..., None, :]
                    zc_raw = F.linear(en_f, self.sel_c2m.weight.float(), self.sel_c2m.bias.float())[..., 0]
                    z_c2m = apply_edge_prior_logit(
                        zc_raw, self.sel_prior_c2m, hp_f, self.edge_gate_mode, self.edge_prior_mode
                    )
                    if self.edge_gate_mode == "softmax_sink":
                        log_c = cv_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0).log()
                        sink_c2m = (self.null_c2m.float() + log_c)[..., None, :].expand(N_bt, 1, Ms)
                        logits_c2m = torch.cat((z_c2m.masked_fill(edge_m_f < 0.5, -1e9), sink_c2m), dim=-2)
                        w_c2m = torch.softmax(logits_c2m, dim=-2)[..., :-1, :] * edge_m_f
                    else:
                        g_c2m = torch.sigmoid(z_c2m).square() * edge_m_f
                        g_null_c2m = torch.sigmoid(self.null_c2m.float()).square()
                        w_c2m = g_c2m / (g_c2m.sum(dim=-2, keepdim=True) + g_null_c2m + 1e-8)
                msg_c2m = torch.einsum("ncm,ncmd,ncd->nmd", w_c2m.to(en.dtype), en, self.v_cv_proj(xb_cv) * cv_mask[..., None])
            else:
                msg_c2m = torch.einsum("ncmd,ncd->nmd", en, self.v_cv_proj(xb_cv) * cv_mask[..., None]) * inv_ncv
            x_mv = x[:, C:] + self.msg_c2m_out(msg_c2m) * mm_slot[..., None]
            gate, up = self.ffn_gate_up(self.norm_ffn(x_mv)).chunk(2, dim=-1)
            x_mv = x_mv + self.ffn_down(F.silu(gate) * up) * mm_slot[..., None]
            if torch.is_grad_enabled():
                # Keep exact zero (non-None) gradients on skipped m2c params during training/DDP/MuonAdamW parity.
                zero_a = (self.v_mv_proj.weight.float().sum() + self.msg_m2c_out.weight.float().sum()) * 0.0
                if self.selective_graph:
                    assert (
                        self.sel_m2c is not None
                        and self.sel_m2c.bias is not None
                        and self.sel_prior_m2c is not None
                        and self.null_m2c is not None
                    )
                    zero_a = zero_a + (
                        self.sel_m2c.weight.float().sum()
                        + self.sel_m2c.bias.float().sum()
                        + self.sel_prior_m2c.float().sum()
                        + self.null_m2c.float().sum()
                    ) * 0.0
                x_mv = x_mv + zero_a.to(x_mv.dtype)
            if return_cv_pre_tail:
                assert x_cv_pre is not None
                return x_mv, x_cv_pre
            return x_mv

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

                zc_raw = F.linear(en_f, self.sel_c2m.weight.float(), self.sel_c2m.bias.float())[..., 0]
                zm_raw = F.linear(en_f, self.sel_m2c.weight.float(), self.sel_m2c.bias.float())[..., 0]
                z_c2m = apply_edge_prior_logit(
                    zc_raw, self.sel_prior_c2m, hp_f, self.edge_gate_mode, self.edge_prior_mode
                )
                z_m2c = apply_edge_prior_logit(
                    zm_raw, self.sel_prior_m2c, hp_f, self.edge_gate_mode, self.edge_prior_mode
                )
                if self.edge_gate_mode == "softmax_sink":
                    log_c = cv_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0).log()
                    sink_c2m = (self.null_c2m.float() + log_c)[..., None, :].expand(N_bt, 1, Ms)
                    logits_c2m = torch.cat((z_c2m.masked_fill(edge_m_f < 0.5, -1e9), sink_c2m), dim=-2)
                    w_c2m = torch.softmax(logits_c2m, dim=-2)[..., :-1, :] * edge_m_f

                    log_m = ws_f.sum(dim=-1, keepdim=True).clamp_min(1.0).log()
                    log_ws = torch.log(ws_f.clamp_min(1e-6))[:, None, :]
                    sink_m2c = (self.null_m2c.float() + log_m)[..., :, None].expand(N_bt, C, 1)
                    inv_m2c = (edge_m_f < 0.5) | (ws_f[:, None, :] <= 0.0)
                    logits_m2c = torch.cat(((z_m2c + log_ws).masked_fill(inv_m2c, -1e9), sink_m2c), dim=-1)
                    w_m2c = torch.softmax(logits_m2c, dim=-1)[..., :-1] * edge_m_f
                else:
                    g_c2m = torch.sigmoid(z_c2m).square() * edge_m_f
                    g_null_c2m = torch.sigmoid(self.null_c2m.float()).square()
                    w_c2m = g_c2m / (g_c2m.sum(dim=-2, keepdim=True) + g_null_c2m + 1e-8)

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
            if return_cv_pre_tail:
                assert x_cv_pre is not None
                return x_out, z_c2m, z_m2c, x_cv_pre
            return x_out, z_c2m, z_m2c
        if return_cv_pre_tail:
            assert x_cv_pre is not None
            return x_out, x_cv_pre
        return x_out

    def forward(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
        k_pref: Optional[torch.Tensor] = None, v_pref: Optional[torch.Tensor] = None,
        pref_filled: Optional[torch.Tensor] = None, t0: int = 0,
        return_sel_logits: bool = False,
        skip_cv_tail: bool = False,
        return_cv_pre_tail: bool = False,
    ) -> tuple[Any, ...]:
        """Run temporal + coupled spatial/bipartite/FFN block.

        When `skip_cv_tail=True` (valid only when `return_sel_logits=False`, e.g. last block when CV features
        and aux logits are unused), skips `m2c` and CV FFN and returns MV-only tensor `(B, T, Ms, d_ch)`.
        When `return_cv_pre_tail=True`, also appends post-attention CV states `(B, T, C, d_ch)` to the tuple.
        """
        B, T, N, _ = x.shape
        C, Ms = e_cm.shape[1], e_cm.shape[2]
        k_r = v_r = None
        if self.temp_attn is not None:
            x, k_r, v_r = self.temp_attn.forward_seq(x, on, k_pref, v_pref, pref_filled, t0)
        can_comp = (B >= self._compile_min_b) and (T >= 2) and (C >= 2) and (Ms >= 2)
        if skip_cv_tail:
            if return_sel_logits:
                raise ValueError("skip_cv_tail=True is incompatible with return_sel_logits=True")
            if return_cv_pre_tail:
                fn_mv_cv = (
                    self._compiled_fns.get("seq_spatial_mv_cv_pre", self._spatial_and_ffn_seq_mv_cv_pre)
                    if can_comp else self._spatial_and_ffn_seq_mv_cv_pre
                )
                x_mv, x_cv_pre = fn_mv_cv(
                    x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                    on, key_log_mask, inv_ncv, inv_nmv, log_n,
                )
                return x_mv, k_r, v_r, x_cv_pre
            fn_mv = (
                self._compiled_fns.get("seq_spatial_mv_only", self._spatial_and_ffn_seq_mv_only)
                if can_comp else self._spatial_and_ffn_seq_mv_only
            )
            x_mv = fn_mv(
                x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                on, key_log_mask, inv_ncv, inv_nmv, log_n,
            )
            return x_mv, k_r, v_r
        if return_sel_logits:
            if self.selective_graph:
                if return_cv_pre_tail:
                    fn_sel_cv = (
                        self._compiled_fns.get("seq_spatial_sel_cv_pre", self._spatial_and_ffn_seq_sel_cv_pre)
                        if can_comp else self._spatial_and_ffn_seq_sel_cv_pre
                    )
                    x_sp, z_c2m, z_m2c, x_cv_pre = fn_sel_cv(
                        x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                        on, key_log_mask, inv_ncv, inv_nmv, log_n,
                    )
                    return x_sp, k_r, v_r, z_c2m, z_m2c, x_cv_pre
                fn_sel = self._compiled_fns.get("seq_spatial_sel", self._spatial_and_ffn_seq_sel) if can_comp else self._spatial_and_ffn_seq_sel
                x_sp, z_c2m, z_m2c = fn_sel(
                    x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                    on, key_log_mask, inv_ncv, inv_nmv, log_n,
                )
                return x_sp, k_r, v_r, z_c2m, z_m2c
            if return_cv_pre_tail:
                fn_base_cv = (
                    self._compiled_fns.get("seq_spatial_base_cv_pre", self._spatial_and_ffn_seq_base_cv_pre)
                    if can_comp else self._spatial_and_ffn_seq_base_cv_pre
                )
                x_sp, x_cv_pre = fn_base_cv(
                    x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                    on, key_log_mask, inv_ncv, inv_nmv, log_n,
                )
                return x_sp, k_r, v_r, None, None, x_cv_pre
            fn_base = self._compiled_fns.get("seq_spatial_base", self._spatial_and_ffn_seq_base) if can_comp else self._spatial_and_ffn_seq_base
            x_sp = fn_base(
                x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                on, key_log_mask, inv_ncv, inv_nmv, log_n,
            )
            return x_sp, k_r, v_r, None, None
        if return_cv_pre_tail:
            fn_base_cv = (
                self._compiled_fns.get("seq_spatial_base_cv_pre", self._spatial_and_ffn_seq_base_cv_pre)
                if can_comp else self._spatial_and_ffn_seq_base_cv_pre
            )
            x_sp, x_cv_pre = fn_base_cv(
                x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
                on, key_log_mask, inv_ncv, inv_nmv, log_n,
            )
            return x_sp, k_r, v_r, x_cv_pre
        fn_base = self._compiled_fns.get("seq_spatial_base", self._spatial_and_ffn_seq_base) if can_comp else self._spatial_and_ffn_seq_base
        x_sp = fn_base(
            x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot,
            on, key_log_mask, inv_ncv, inv_nmv, log_n,
        )
        return x_sp, k_r, v_r

    def forward_step(
        self, x: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, on: torch.Tensor,
        key_log_mask: torch.Tensor, inv_ncv: torch.Tensor, inv_nmv: torch.Tensor, log_n: torch.Tensor,
        k_ring: Optional[torch.Tensor] = None, v_ring: Optional[torch.Tensor] = None,
        t_ptr: int = 0, t_filled: Optional[torch.Tensor] = None, t0: int = 0,
        *, all_full: Optional[bool] = None, inplace_state: bool = False,
        attn_mask: Optional[torch.Tensor] = None, mask_ready: bool = False,
        step_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        skip_cv_tail: bool = False,
        return_cv_pre_tail: bool = False,
    ) -> tuple[Any, ...]:
        k_r = v_r = None
        if self.temp_attn is not None:
            assert k_ring is not None and v_ring is not None and t_filled is not None
            x, k_r, v_r = self.temp_attn.forward_step(
                x, on, k_ring, v_ring, t_ptr, t_filled, t0,
                all_full=all_full, inplace_state=inplace_state, attn_mask=attn_mask, mask_ready=mask_ready,
                step_meta=step_meta,
            )
        can_comp_s = (x.shape[0] >= self._compile_min_b) and (e_cm.shape[1] >= 2) and (e_cm.shape[2] >= 2)
        if skip_cv_tail:
            if return_cv_pre_tail:
                fn_mv_cv = (
                    self._compiled_fns.get("step_spatial_mv_cv_pre", self._spatial_and_ffn_mv_cv_pre)
                    if can_comp_s else self._spatial_and_ffn_mv_cv_pre
                )
                x_mv, x_cv_pre = fn_mv_cv(x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n)
                return x_mv, k_r, v_r, x_cv_pre
            fn_mv = (
                self._compiled_fns.get("step_spatial_mv_only", self._spatial_and_ffn_mv_only)
                if can_comp_s else self._spatial_and_ffn_mv_only
            )
            return fn_mv(x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n), k_r, v_r
        if return_cv_pre_tail:
            fn_sp_cv = (
                self._compiled_fns.get("step_spatial_base_cv_pre", self._spatial_and_ffn_base_cv_pre)
                if can_comp_s else self._spatial_and_ffn_base_cv_pre
            )
            x_sp, x_cv_pre = fn_sp_cv(x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n)
            return x_sp, k_r, v_r, x_cv_pre
        fn_sp = self._compiled_fns.get("step_spatial_base", self._spatial_and_ffn_base) if can_comp_s else self._spatial_and_ffn_base
        return fn_sp(x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_ncv, inv_nmv, log_n), k_r, v_r


# ==============================================================================
# 5. Deploy-Only Pure-Neural Policy (`M6Policy`) & Checkpoint I/O
# ==============================================================================
class M6Policy(nn.Module):
    """Standalone deploy-only AIO M.6 pure-neural policy (ZERO aux heads, critic, or formulas)."""

    def __init__(self, cfg: Optional[M6Config] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else M6Config()
        d = self.cfg.d_ch
        self.cv_proj, self.mv_proj = nn.Linear(self.cfg.cf_dim, d), nn.Linear(self.cfg.mf_dim, d)
        self.role_cv, self.role_mv = nn.Parameter(torch.empty(d)), nn.Parameter(torch.empty(d))
        nn.init.normal_(self.role_cv, std=0.02)
        nn.init.normal_(self.role_mv, std=0.02)

        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02 / math.sqrt(max(1.0, float(d) / 256.0)))

        if self.cfg.edge_pipe_mode == "bicausal":
            self.edge_pipe: Union[GaplessEdgePipeM6, BiCausalNormEdgePipe] = BiCausalNormEdgePipe(self.cfg)
            self.edge_pipe_bridge: Optional[BiCausalEdgePipeBridge] = None
        elif self.cfg.edge_pipe_mode == "bicausal_bridge":
            self.edge_pipe = GaplessEdgePipeM6(self.cfg)
            self.edge_pipe_bridge = BiCausalEdgePipeBridge(self.cfg)
        else:
            self.edge_pipe = GaplessEdgePipeM6(self.cfg)
            self.edge_pipe_bridge = None
        self.blocks = nn.ModuleList(
            [
                CoupledGraphBlock(
                    d, self.cfg.d_edge, self.cfg.n_heads, self.cfg.d_ff,
                    n_layers=self.cfg.n_layers,
                    use_temporal=(self.cfg.use_temporal and (layer_idx % 2 == 1)),
                    temp_window=self.cfg.temp_window,
                    selective_graph=self.cfg.selective_graph,
                    edge_gate_mode=self.cfg.edge_gate_mode,
                    edge_prior_mode=self.cfg.edge_prior_mode,
                    use_latent_coord_v2=self.cfg.use_latent_coord_v2,
                )
                for layer_idx in range(self.cfg.n_layers)
            ]
        )
        if self.cfg.use_latent_coord_v2:
            self.ms_ema: Optional[CascadedMSVelocityEMA] = CascadedMSVelocityEMA(d)
            self.mid_edge_refiner: Optional[MidEdgeRefiner] = MidEdgeRefiner(d, self.cfg.d_edge)
            self.latent_readout: Optional[TwoIterLatentReadout] = TwoIterLatentReadout(d, self.cfg.d_edge, n_iters=2)
        else:
            self.ms_ema = None
            self.mid_edge_refiner = None
            self.latent_readout = None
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
        self._compiled_fns: dict[str, Any] = {}
        self._compile_allow_b1: bool = True

    def __deepcopy__(self, memo: dict[int, Any]) -> "M6Policy":
        return _deepcopy_strip_compiled(self, memo)

    def compile_modules(
        self,
        *,
        seq: bool = True,
        step: bool = True,
        mode: str = "default",
        seq_mode: Optional[str] = None,
        step_mode: Optional[str] = None,
        dynamic: bool = True,
        backend: str = "inductor",
        step_fused: bool = True,
        allow_b1: Optional[bool] = None,
    ) -> "M6Policy":
        """Attach `torch.compile` hooks to pure-tensor hot paths without altering `state_dict()` keys."""
        self.uncompile_modules()
        if not (seq or step) or not hasattr(torch, "compile"):
            return self
        _configure_m6_dynamo()
        eff_allow_b1 = (not bool(dynamic)) if allow_b1 is None else bool(allow_b1)
        self._compile_allow_b1 = eff_allow_b1
        s_mode = str(seq_mode if seq_mode is not None else mode)
        st_mode = str(step_mode if step_mode is not None else mode)
        eff_step_fused = bool(step_fused) and (self.cfg.edge_pipe_mode == "gapless")
        sub_step = bool(step) and (not eff_step_fused)
        if isinstance(self.edge_pipe, GaplessEdgePipeM6):
            self.edge_pipe.set_compile_hooks(
                seq=bool(seq), step=sub_step, seq_mode=s_mode, step_mode=st_mode,
                dynamic=bool(dynamic), backend=str(backend), allow_b1=eff_allow_b1,
            )
        last_li = len(self.blocks) - 1
        for li, blk in enumerate(self.blocks):
            blk.set_compile_hooks(
                seq=bool(seq), step=sub_step, seq_mode=s_mode, step_mode=st_mode,
                dynamic=bool(dynamic), backend=str(backend), is_last_layer=(li == last_li),
                allow_b1=eff_allow_b1,
            )
        if seq:
            self._compiled_fns["seq_embed"] = _compile_m6_callable(
                self._seq_embed_core, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
            )
            self._compiled_fns["seq_embed_compact"] = _compile_m6_callable(
                self._seq_embed_compact_core, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
            )
            self._compiled_fns["seq_readout"] = _compile_m6_callable(
                self._readout, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
            )
            self._compiled_fns["seq_readout_compact"] = _compile_m6_callable(
                self._readout_compact, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
            )
            if self.latent_readout is not None:
                self._compiled_fns["seq_readout_coord_v2"] = _compile_m6_callable(
                    self._readout_coord_v2, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["seq_readout_compact_coord_v2"] = _compile_m6_callable(
                    self._readout_compact_coord_v2, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
                )
        if step:
            self._compiled_fns["step_active"] = True
            if eff_step_fused:
                self._compiled_fns["step_pre_gru"] = _compile_m6_callable(
                    self._step_pre_gru_core, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["step_pre_gru_compact"] = _compile_m6_callable(
                    self._step_pre_gru_compact_core, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["step_post_gru"] = _compile_m6_callable(
                    self._step_post_gru_core, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["step_post_gru_inplace"] = _compile_m6_callable(
                    self._step_post_gru_core_inplace, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["step_post_gru_compact"] = _compile_m6_callable(
                    self._step_post_gru_compact_core, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["step_post_gru_compact_inplace"] = _compile_m6_callable(
                    self._step_post_gru_compact_core_inplace, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
        return self

    def uncompile_modules(self) -> "M6Policy":
        """Clear all compiled fast-path hooks (returns `self` to eager execution)."""
        self._compiled_fns.clear()
        if isinstance(self.edge_pipe, GaplessEdgePipeM6):
            self.edge_pipe.set_compile_hooks(seq=False, step=False)
        for blk in self.blocks:
            blk.set_compile_hooks(seq=False, step=False)
        return self

    def clear_compiled_modules(self) -> None:
        self.uncompile_modules()

    def init_state(
        self,
        B: int,
        C: int,
        M_slots: int,
        device: Union[str, torch.device],
        dtype: Optional[torch.dtype] = None,
        *,
        kv_dtype: Optional[torch.dtype] = None,
    ) -> M6State:
        dev = torch.device(device)
        st_dt = torch.float32 if dtype is None else dtype
        if kv_dtype is not None:
            kv_dt = kv_dtype
        elif dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            kv_dt = torch.get_autocast_dtype("cuda")
        elif dtype is not None:
            kv_dt = dtype
        else:
            kv_dt = self.cv_proj.weight.dtype
        n_t = self.cfg.n_temp_layers
        # Layer-major storage transposed to logical `(B, n_t, N, H_kv, W, dh)` so each `[:, ti]` is contiguous (zero-copy SDPA view).
        t_k = (
            torch.zeros(n_t, B, C + M_slots, self.cfg.n_kv_heads, self.cfg.temp_window, self.cfg.head_dim, device=dev, dtype=kv_dt).transpose(0, 1)
            if n_t > 0 else None
        )
        t_v = (
            torch.zeros(n_t, B, C + M_slots, self.cfg.n_kv_heads, self.cfg.temp_window, self.cfg.head_dim, device=dev, dtype=kv_dt).transpose(0, 1)
            if n_t > 0 else None
        )
        t_f = torch.zeros(B, device=dev, dtype=torch.long) if n_t > 0 else None
        ms_cv_s = self.ms_ema.init_state(B, C, dev, st_dt) if self.ms_ema is not None else None
        ms_mv_s = self.ms_ema.init_state(B, M_slots, dev, st_dt) if self.ms_ema is not None else None
        if self.cfg.edge_pipe_mode == "bicausal":
            assert isinstance(self.edge_pipe, BiCausalNormEdgePipe)
            edge_ema = torch.zeros(B, C, M_slots, 0, device=dev, dtype=st_dt)
            k_ring = torch.zeros(B, M_slots, 0, 0, device=dev, dtype=st_dt)
            pipe_ring = torch.zeros(B, M_slots, 0, 0, device=dev, dtype=st_dt)
            bc_s: Optional[BiCausalEdgePipeState] = self.edge_pipe.init_state(B, C, M_slots, dev, st_dt)
        else:
            assert isinstance(self.edge_pipe, GaplessEdgePipeM6)
            w_p = self.edge_pipe.max_lag + 1
            edge_ema = torch.zeros(B, C, M_slots, self.edge_pipe.c_ema, device=dev, dtype=st_dt)
            k_ring = torch.zeros(B, M_slots, w_p, self.edge_pipe.k_p, device=dev, dtype=st_dt)
            pipe_ring = torch.zeros(B, M_slots, w_p, self.edge_pipe.k_pipe, device=dev, dtype=st_dt)
            bc_s = (
                self.edge_pipe_bridge.init_state(B, C, M_slots, dev, st_dt)
                if self.edge_pipe_bridge is not None else None
            )
        return M6State(
            torch.zeros(B, C + M_slots, self.cfg.d_ch, device=dev, dtype=st_dt),
            torch.zeros(B, C + M_slots, self.cfg.d_ch, device=dev, dtype=st_dt),
            edge_ema,
            k_ring,
            pipe_ring,
            torch.zeros(B, device=dev, dtype=torch.bool), 0, 0, 0, t_k, t_v, t_f, 0, False, 0,
            ms_cv_s, ms_mv_s, bc_s,
        )

    @staticmethod
    def clone_expand_state(state: M6State, K: int) -> M6State:
        if hasattr(state, "clone_expand"):
            return state.clone_expand(int(K))  # type: ignore[no-any-return]
        k_i = int(K)
        return state._map(
            lambda t: t.repeat_interleave(k_i, dim=0).contiguous(),
            kv_fn=lambda t: t.transpose(0, 1).repeat_interleave(k_i, dim=1).contiguous().transpose(0, 1),
            ms_fn=lambda s: s.clone_expand(k_i),
            bc_fn=lambda s: s.clone_expand(k_i),
        )

    @staticmethod
    def select_state(state: M6State, idx: torch.Tensor) -> M6State:
        if hasattr(state, "select"):
            return state.select(idx)  # type: ignore[no-any-return]
        i = idx.to(device=state.gru_h.device, dtype=torch.long)
        return state._map(
            lambda t: t[i].contiguous(),
            kv_fn=lambda t: t.transpose(0, 1).index_select(1, i).contiguous().transpose(0, 1),
            ms_fn=lambda s: s.select(i),
            bc_fn=lambda s: s.select(i),
        )

    @staticmethod
    def reset_state_rows(state: M6State, mask: torch.Tensor) -> M6State:
        if hasattr(state, "reset_rows"):
            return state.reset_rows(mask)  # type: ignore[no-any-return]
        rm = mask.to(device=state.gru_h.device, dtype=torch.bool).reshape(-1)
        rm_kv = rm.reshape(1, -1, 1, 1, 1, 1)
        return state._map(
            lambda t: torch.where(rm.reshape(-1, *([1] * (t.ndim - 1))), torch.zeros_like(t), t),
            has_prev=state.has_prev & (~rm),
            kv_fn=lambda t: torch.where(rm_kv, torch.zeros_like(t.transpose(0, 1)), t.transpose(0, 1)).transpose(0, 1),
            ms_fn=lambda s: s.reset_rows(rm),
            bc_fn=lambda s: s.reset_rows(rm),
            t_all_full=False,
            t_min_filled=0,
        )

    @staticmethod
    def cat_states(sts: Sequence[M6State]) -> M6State:
        return _cat_m6_states(sts)

    def _embed_nodes(
        self, cv_feat: torch.Tensor, mv_slot: torch.Tensor, cv_mask: torch.Tensor, mm_slot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x0 = torch.cat(((self.cv_proj(cv_feat) + self.role_cv) * cv_mask[..., None], (self.mv_proj(mv_slot) + self.role_mv) * mm_slot[..., None]), dim=-2)
        return x0, torch.cat((cv_mask, mm_slot), dim=-1)

    def _expand_compact_state_to_dual(
        self, state: M6State, C: int, M: int, s_sign: torch.Tensor
    ) -> M6State:
        """Promote a compact `Ms = M` state to `Ms = 2*M` physical-slot layout with exact dead-slot state."""
        dev = state.gru_h.device
        B = int(state.gru_h.shape[0])
        ss = s_sign.to(device=dev)
        mv_gh = state.gru_h[:, C:]
        if state.step_count > 0:
            with torch.no_grad():
                gru_dev = self.gru.weight_ih_l0.device
                z_in = torch.zeros(1, int(state.step_count), self.cfg.d_ch, device=gru_dev, dtype=torch.float32)
                with torch.amp.autocast(device_type=gru_dev.type, enabled=False):
                    _, h_z = self.gru(z_in)
            h_z_b = h_z.to(device=dev, dtype=state.gru_h.dtype).reshape(1, 1, self.cfg.d_ch).expand(B, M, self.cfg.d_ch)
            dead_gh = torch.where(state.has_prev.to(device=dev, dtype=torch.bool)[:, None, None], h_z_b, torch.zeros_like(mv_gh))
        else:
            dead_gh = torch.zeros_like(mv_gh)
        gru_h_2m = torch.cat((state.gru_h[:, :C], _swap_mv_slots(torch.cat((mv_gh, dead_gh), dim=1), ss, 1)), dim=1)
        mv_ph = state.prev_h[:, C:]
        prev_h_2m = torch.cat((state.prev_h[:, :C], _swap_mv_slots(torch.cat((mv_ph, torch.zeros_like(mv_ph)), dim=1), ss, 1)), dim=1)
        edge_ema_2m = _swap_mv_slots(torch.cat((state.edge_ema, torch.zeros_like(state.edge_ema)), dim=2), ss, 2)
        k_ring_2m = _swap_mv_slots(torch.cat((state.k_ring, torch.zeros_like(state.k_ring)), dim=1), ss, 1)
        pipe_ring_2m = _swap_mv_slots(torch.cat((state.pipe_ring, torch.zeros_like(state.pipe_ring)), dim=1), ss, 1)

        def _exp_kv(t_ring: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t_ring is None:
                return None
            mv_kv = t_ring[:, :, C:]
            sw = _swap_mv_slots(torch.cat((mv_kv, torch.zeros_like(mv_kv)), dim=2), ss, 2)
            full_kv = torch.cat((t_ring[:, :, :C], sw), dim=2)
            return full_kv.transpose(0, 1).contiguous().transpose(0, 1)

        ms_cv_2m = state.ms_cv_state
        ms_mv_2m = (
            CascadedMSState(
                e1=_swap_mv_slots(torch.cat((state.ms_mv_state.e1, torch.zeros_like(state.ms_mv_state.e1)), dim=1), ss, 1),
                e2=_swap_mv_slots(torch.cat((state.ms_mv_state.e2, torch.zeros_like(state.ms_mv_state.e2)), dim=1), ss, 1),
            )
            if state.ms_mv_state is not None else None
        )
        if state.bicausal_state is not None:
            bc = state.bicausal_state
            _exp_ms = lambda t, dim: _swap_mv_slots(torch.cat((t, torch.zeros_like(t)), dim=dim), ss, dim)  # noqa: E731
            bc_2m: Optional[BiCausalEdgePipeState] = BiCausalEdgePipeState(
                fwd_num_f=_exp_ms(bc.fwd_num_f, 2),
                fwd_sq_f=bc.fwd_sq_f,
                fwd_sk_f=_exp_ms(bc.fwd_sk_f, 1),
                fwd_w_f=_exp_ms(bc.fwd_w_f, 1),
                fwd_num_s=_exp_ms(bc.fwd_num_s, 2),
                fwd_sq_s=_exp_ms(bc.fwd_sq_s, 2),
                fwd_sk_s=_exp_ms(bc.fwd_sk_s, 1),
                fwd_w_s=_exp_ms(bc.fwd_w_s, 1),
                rev_num_f=_exp_ms(bc.rev_num_f, 2),
                rev_sq_f=_exp_ms(bc.rev_sq_f, 1),
                rev_sk_f=bc.rev_sk_f,
                rev_w_f=_exp_ms(bc.rev_w_f, 1),
                rev_num_s=_exp_ms(bc.rev_num_s, 2),
                rev_sq_s=_exp_ms(bc.rev_sq_s, 1),
                rev_sk_s=_exp_ms(bc.rev_sk_s, 2),
                rev_w_s=_exp_ms(bc.rev_w_s, 1),
                k_mv_ring=_exp_ms(bc.k_mv_ring, 1),
                pipe_ring=_exp_ms(bc.pipe_ring, 1),
                exc_ring=_exp_ms(bc.exc_ring, 1),
                k_cv_ring=bc.k_cv_ring,
                ptr=bc.ptr,
                filled=bc.filled,
                rev_ptr=bc.rev_ptr,
                rev_filled=bc.rev_filled,
            )
        else:
            bc_2m = None

        return M6State(
            gru_h_2m, prev_h_2m, edge_ema_2m, k_ring_2m, pipe_ring_2m,
            state.has_prev, state.ptr, state.filled, state.step_count,
            _exp_kv(state.t_k_ring), _exp_kv(state.t_v_ring), state.t_filled,
            state.t_ptr, state.t_all_full, state.t_min_filled,
            ms_cv_2m, ms_mv_2m, bc_2m,
        )

    def _bicausal_exc_and_conf(
        self, mv_slot: torch.Tensor, mm_slot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract strictly sign-even excitation magnitude & confirmation mask from public `mv_slot`."""
        exc_u = mv_slot[..., 1]
        conf_idx = 13 if self.cfg.obs_version in CLEAN_OBS_VERSIONS else 15
        conf_m = mv_slot[..., conf_idx] * mm_slot
        return exc_u, conf_m

    def _seq_embed_core(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C, _ = cv_feat.shape
        N = C + 2 * mv_feat.shape[2]
        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(mv_feat, pair_prior, mv_mask, dual_mv, s_sign)
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        x_gru = self.gru_norm(x0).transpose(1, 2).reshape(B * N, T, self.cfg.d_ch).float()
        return mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru

    def _seq_embed_compact_core(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C, _ = cv_feat.shape
        N = C + mv_feat.shape[2]
        mv_slot, prior_slot, mm_slot, w_slot = mv_feat, pair_prior, mv_mask, mv_mask
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        x_gru = self.gru_norm(x0).transpose(1, 2).reshape(B * N, T, self.cfg.d_ch).float()
        return mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru

    def _step_pre_gru_core(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = cv_feat.shape
        N = C + 2 * mv_feat.shape[1]
        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(mv_feat, pair_prior, mv_mask, dual_mv, s_sign)
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        x_gru = self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float()
        return mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru

    def _step_pre_gru_compact_core(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = cv_feat.shape
        N = C + mv_feat.shape[1]
        mv_slot, prior_slot, mm_slot, w_slot = mv_feat, pair_prior, mv_mask, mv_mask
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        x_gru = self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float()
        return mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru

    def _step_post_gru_impl(
        self, g_out: torch.Tensor, x0: torch.Tensor, on: torch.Tensor,
        mv_slot: torch.Tensor, prior_slot: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor,
        prev_h: torch.Tensor, has_prev: torch.Tensor, edge_ema: torch.Tensor,
        k_ring: torch.Tensor, pipe_ring: torch.Tensor, step_meta: torch.Tensor,
        dt: torch.dtype,
        t_k_lm: Optional[torch.Tensor] = None,
        t_v_lm: Optional[torch.Tensor] = None,
        t_f_n: Optional[torch.Tensor] = None,
        ms_cv_e1: Optional[torch.Tensor] = None,
        ms_cv_e2: Optional[torch.Tensor] = None,
        ms_mv_e1: Optional[torch.Tensor] = None,
        ms_mv_e2: Optional[torch.Tensor] = None,
        *, compact_ms: bool = False, inplace_state: bool = False,
    ) -> tuple[Any, ...]:
        B, C = cv_mask.shape[0], cv_mask.shape[1]
        N = x0.shape[1]
        dev = x0.device
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, self.cfg.d_ch))) * on[..., None]
        dh = torch.where(has_prev.to(dev, torch.bool)[:, None, None], h - prev_h.to(dev, dt), torch.zeros_like(h)) * on[..., None]

        ptr_t = step_meta[0:1]
        filled_t = step_meta[1]
        t_ptr_t = step_meta[2:3]
        t0_t = step_meta[3:4]

        if inplace_state:
            e_cm, d_cv, ema_n = self.edge_pipe._forward_step_core_inplace(
                h[:, :C], dh[:, :C], h[:, C:], dh[:, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot,
                k_ring, pipe_ring, edge_ema, ptr_t, filled_t,
            )
            k_r = p_r = None
        else:
            e_cm, d_cv, ema_n, k_r, p_r = self.edge_pipe._forward_step_core(
                h[:, :C], dh[:, :C], h[:, C:], dh[:, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot,
                k_ring, pipe_ring, edge_ema, ptr_t, filled_t,
            )
        h_cv_in = h[:, :C] + d_cv
        h_mv_in = h[:, C:]
        if self.ms_ema is not None:
            assert ms_cv_e1 is not None and ms_cv_e2 is not None and ms_mv_e1 is not None and ms_mv_e2 is not None
            d_ms_cv, ms_cv_n = self.ms_ema.step(
                h_cv_in, state=CascadedMSState(e1=ms_cv_e1, e2=ms_cv_e2), mask=cv_mask
            )
            d_ms_mv, ms_mv_n = self.ms_ema.step(
                h_mv_in, state=CascadedMSState(e1=ms_mv_e1, e2=ms_mv_e2), mask=mm_slot
            )
            h_cv_in = h_cv_in + d_ms_cv
            h_mv_in = h_mv_in + d_ms_mv
            ms_cv_e1_n: Optional[torch.Tensor] = ms_cv_n.e1
            ms_cv_e2_n: Optional[torch.Tensor] = ms_cv_n.e2
            ms_mv_e1_n: Optional[torch.Tensor] = ms_mv_n.e1
            ms_mv_e2_n: Optional[torch.Tensor] = ms_mv_n.e2
        else:
            ms_cv_e1_n = ms_cv_e2_n = ms_mv_e1_n = ms_mv_e2_n = None
        x = torch.cat((h_cv_in, h_mv_in), dim=1)
        on_g, key_log_mask, inv_c, inv_m, log_n = self._graph_aux_inputs(
            cv_mask, mm_slot, w_slot, x.dtype, phys_log_n=self.cfg.phys_log_n
        )
        hp_slot = prior_slot[..., 2]

        step_mask: Optional[torch.Tensor] = None
        if self.cfg.n_temp_layers > 0:
            assert t_f_n is not None
            W = self.cfg.temp_window
            ar_w = next(blk.temp_attn._ar_w for blk in self.blocks if blk.temp_attn is not None)
            slot_age = torch.remainder(t_ptr_t[0] - ar_w, W)
            valid = slot_age[None, :] < t_f_n[:, None]
            step_mask = valid[:, None, None, None, :].expand(B, N, 1, 1, W).reshape(B * N, 1, 1, W)

        tk_list: list[torch.Tensor] = []
        tv_list: list[torch.Tensor] = []
        ti = 0
        last_li = len(self.blocks) - 1
        mid_li = len(self.blocks) // 2
        x_mv: Optional[torch.Tensor] = None
        x_cv_pre: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            if self.mid_edge_refiner is not None and li == mid_li:
                e_cm = self.mid_edge_refiner(x[:, :C], x[:, C:], e_cm, cv_mask, mm_slot)
            if blk.temp_attn is not None:
                assert t_k_lm is not None and t_v_lm is not None
                if inplace_state:
                    x = blk.temp_attn._forward_step_core_inplace(
                        x, on_g, t_k_lm[ti], t_v_lm[ti], t_ptr_t, t0_t, step_mask
                    )
                else:
                    assert t_f_n is not None
                    x, kr, vr = blk.temp_attn._forward_step_core(
                        x, on_g, t_k_lm[ti], t_v_lm[ti], t_ptr_t, t_f_n, t0_t,
                        step_mask=step_mask, all_full=False,
                    )
                    tk_list.append(kr)
                    tv_list.append(vr)
                ti += 1
            if li == last_li:
                if self.latent_readout is not None:
                    x_mv, x_cv_pre = blk._spatial_and_ffn_mv_cv_pre(
                        x, e_cm, hp_slot, cv_mask, mm_slot, w_slot, on_g, key_log_mask, inv_c, inv_m, log_n
                    )
                else:
                    x_mv = blk._spatial_and_ffn_mv_only(
                        x, e_cm, hp_slot, cv_mask, mm_slot, w_slot, on_g, key_log_mask, inv_c, inv_m, log_n
                    )
            else:
                x = blk._spatial_and_ffn_base(
                    x, e_cm, hp_slot, cv_mask, mm_slot, w_slot, on_g, key_log_mask, inv_c, inv_m, log_n
                )
        assert x_mv is not None
        h_mv_o = self.final_norm(x_mv) * mm_slot[..., None]
        if self.latent_readout is not None:
            assert x_cv_pre is not None
            h_cv_ro = self.final_norm(x_cv_pre) * cv_mask[..., None]
            if compact_ms:
                mu_p, ls_p, a_can, a_pub = self._readout_compact_coord_v2(
                    h_cv_ro, h_mv_o, e_cm, cv_mask, mv_mask, s_sign
                )
            else:
                mu_p, ls_p, a_can, a_pub = self._readout_coord_v2(
                    h_cv_ro, h_mv_o, e_cm, cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot
                )
        else:
            if compact_ms:
                mu_p, ls_p, a_can, a_pub = self._readout_compact(h_mv_o, mv_mask, s_sign)
            else:
                mu_p, ls_p, a_can, a_pub = self._readout(h_mv_o, mv_mask, s_sign, dual_mv, mm_slot)
        if inplace_state:
            if self.ms_ema is not None:
                return mu_p, ls_p, a_can, a_pub, h, ema_n, ms_cv_e1_n, ms_cv_e2_n, ms_mv_e1_n, ms_mv_e2_n
            return mu_p, ls_p, a_can, a_pub, h, ema_n
        assert k_r is not None and p_r is not None
        if tk_list:
            t_k_n = torch.stack(tk_list, dim=0).transpose(0, 1)
            t_v_n = torch.stack(tv_list, dim=0).transpose(0, 1)
            if self.ms_ema is not None:
                return mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r, t_k_n, t_v_n, ms_cv_e1_n, ms_cv_e2_n, ms_mv_e1_n, ms_mv_e2_n
            return mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r, t_k_n, t_v_n
        if self.ms_ema is not None:
            return mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r, ms_cv_e1_n, ms_cv_e2_n, ms_mv_e1_n, ms_mv_e2_n
        return mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r

    def _step_post_gru_core(
        self, g_out: torch.Tensor, x0: torch.Tensor, on: torch.Tensor,
        mv_slot: torch.Tensor, prior_slot: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor,
        prev_h: torch.Tensor, has_prev: torch.Tensor, edge_ema: torch.Tensor,
        k_ring: torch.Tensor, pipe_ring: torch.Tensor, step_meta: torch.Tensor,
        dt: torch.dtype,
        t_k_lm: Optional[torch.Tensor] = None,
        t_v_lm: Optional[torch.Tensor] = None,
        t_f_n: Optional[torch.Tensor] = None,
        ms_cv_e1: Optional[torch.Tensor] = None,
        ms_cv_e2: Optional[torch.Tensor] = None,
        ms_mv_e1: Optional[torch.Tensor] = None,
        ms_mv_e2: Optional[torch.Tensor] = None,
    ) -> tuple[Any, ...]:
        return self._step_post_gru_impl(
            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot,
            cv_mask, mv_mask, s_sign, dual_mv, prev_h, has_prev, edge_ema,
            k_ring, pipe_ring, step_meta, dt, t_k_lm, t_v_lm, t_f_n,
            ms_cv_e1, ms_cv_e2, ms_mv_e1, ms_mv_e2,
            compact_ms=False, inplace_state=False,
        )

    def _step_post_gru_core_inplace(
        self, g_out: torch.Tensor, x0: torch.Tensor, on: torch.Tensor,
        mv_slot: torch.Tensor, prior_slot: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor,
        prev_h: torch.Tensor, has_prev: torch.Tensor, edge_ema: torch.Tensor,
        k_ring: torch.Tensor, pipe_ring: torch.Tensor, step_meta: torch.Tensor,
        dt: torch.dtype,
        t_k_lm: Optional[torch.Tensor] = None,
        t_v_lm: Optional[torch.Tensor] = None,
        t_f_n: Optional[torch.Tensor] = None,
        ms_cv_e1: Optional[torch.Tensor] = None,
        ms_cv_e2: Optional[torch.Tensor] = None,
        ms_mv_e1: Optional[torch.Tensor] = None,
        ms_mv_e2: Optional[torch.Tensor] = None,
    ) -> tuple[Any, ...]:
        return self._step_post_gru_impl(
            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot,
            cv_mask, mv_mask, s_sign, dual_mv, prev_h, has_prev, edge_ema,
            k_ring, pipe_ring, step_meta, dt, t_k_lm, t_v_lm, t_f_n,
            ms_cv_e1, ms_cv_e2, ms_mv_e1, ms_mv_e2,
            compact_ms=False, inplace_state=True,
        )

    def _step_post_gru_compact_core(
        self, g_out: torch.Tensor, x0: torch.Tensor, on: torch.Tensor,
        mv_slot: torch.Tensor, prior_slot: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor,
        prev_h: torch.Tensor, has_prev: torch.Tensor, edge_ema: torch.Tensor,
        k_ring: torch.Tensor, pipe_ring: torch.Tensor, step_meta: torch.Tensor,
        dt: torch.dtype,
        t_k_lm: Optional[torch.Tensor] = None,
        t_v_lm: Optional[torch.Tensor] = None,
        t_f_n: Optional[torch.Tensor] = None,
        ms_cv_e1: Optional[torch.Tensor] = None,
        ms_cv_e2: Optional[torch.Tensor] = None,
        ms_mv_e1: Optional[torch.Tensor] = None,
        ms_mv_e2: Optional[torch.Tensor] = None,
    ) -> tuple[Any, ...]:
        return self._step_post_gru_impl(
            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot,
            cv_mask, mv_mask, s_sign, dual_mv, prev_h, has_prev, edge_ema,
            k_ring, pipe_ring, step_meta, dt, t_k_lm, t_v_lm, t_f_n,
            ms_cv_e1, ms_cv_e2, ms_mv_e1, ms_mv_e2,
            compact_ms=True, inplace_state=False,
        )

    def _step_post_gru_compact_core_inplace(
        self, g_out: torch.Tensor, x0: torch.Tensor, on: torch.Tensor,
        mv_slot: torch.Tensor, prior_slot: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor,
        cv_mask: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor,
        prev_h: torch.Tensor, has_prev: torch.Tensor, edge_ema: torch.Tensor,
        k_ring: torch.Tensor, pipe_ring: torch.Tensor, step_meta: torch.Tensor,
        dt: torch.dtype,
        t_k_lm: Optional[torch.Tensor] = None,
        t_v_lm: Optional[torch.Tensor] = None,
        t_f_n: Optional[torch.Tensor] = None,
        ms_cv_e1: Optional[torch.Tensor] = None,
        ms_cv_e2: Optional[torch.Tensor] = None,
        ms_mv_e1: Optional[torch.Tensor] = None,
        ms_mv_e2: Optional[torch.Tensor] = None,
    ) -> tuple[Any, ...]:
        return self._step_post_gru_impl(
            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot,
            cv_mask, mv_mask, s_sign, dual_mv, prev_h, has_prev, edge_ema,
            k_ring, pipe_ring, step_meta, dt, t_k_lm, t_v_lm, t_f_n,
            ms_cv_e1, ms_cv_e2, ms_mv_e1, ms_mv_e2,
            compact_ms=True, inplace_state=True,
        )

    @staticmethod
    def _graph_aux_inputs(
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        dtype: torch.dtype,
        *,
        phys_log_n: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        on = torch.cat((cv_mask, mm_slot), dim=-1)
        w_all = torch.cat((cv_mask, w_slot), dim=-1)
        neg = -1e4 if dtype == torch.float16 else -1e9
        key_log_mask = torch.where((on > 0.5) & (w_all > 0.0), torch.log(w_all.float().clamp_min(1e-6)), torch.full_like(w_all.float(), neg))[:, None, None, :]
        inv_c = cv_mask.float().sum(dim=-1).clamp_min(1.0).reciprocal().to(dtype)[:, None, None]
        inv_m = w_slot.float().sum(dim=-1).clamp_min(1.0).reciprocal().to(dtype)[:, None, None]
        n_eff = w_all.float().sum(dim=-1) if phys_log_n else on.float().sum(dim=-1)
        log_n = torch.log(n_eff.clamp_min(1.0) / 16.0).clamp_min(0.0)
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
        return state.t_k_ring.to(dev).index_select(4, slots), state.t_v_ring.to(dev).index_select(4, slots), pf, L_p

    def _run_graph_blocks_seq(
        self, h_cv: torch.Tensor, h_mv: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, state: Optional[M6State],
        *, grad_ckpt: bool = False, return_sel_logits: bool = False, skip_last_cv_tail: bool = False,
        return_coord_ctx: bool = False,
    ) -> tuple[Any, ...]:
        B, T, C, _ = h_cv.shape
        Ms = h_mv.shape[2]
        dev, dt = h_cv.device, h_cv.dtype
        x = torch.cat((h_cv, h_mv), dim=2)
        cm_f, mm_f, ws_f = cv_mask.contiguous().reshape(B * T, C), mm_slot.contiguous().reshape(B * T, Ms), w_slot.contiguous().reshape(B * T, Ms)
        e_f, hp_f = e_cm.contiguous().reshape(B * T, C, Ms, self.cfg.d_edge), has_prior_slot.contiguous().reshape(B * T, C, Ms)
        _, key_log_mask, inv_c, inv_m, log_n = self._graph_aux_inputs(
            cm_f, mm_f, ws_f, dt, phys_log_n=self.cfg.phys_log_n
        )
        on_seq = torch.cat((cv_mask, mm_slot), dim=-1).contiguous()

        t0 = int(state.step_count) if state is not None else 0
        kp_all, vp_all, pf, L_p = self._extract_temp_prefix(state, dev) if self.cfg.n_temp_layers > 0 else (None, None, None, 0)
        use_ckpt = bool(grad_ckpt) and self.training and torch.is_grad_enabled()
        skip_tail = bool(skip_last_cv_tail) and (not bool(return_sel_logits))
        tk_list, tv_list, ti = [], [], 0
        sel_c2m_list: list[torch.Tensor] = []
        sel_m2c_list: list[torch.Tensor] = []
        last_li = len(self.blocks) - 1
        mid_li = len(self.blocks) // 2
        x_mv_last: Optional[torch.Tensor] = None
        x_cv_pre_last: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            if self.mid_edge_refiner is not None and li == mid_li:
                x_bt = x.reshape(B * T, C + Ms, self.cfg.d_ch)
                if use_ckpt:
                    e_f = torch.utils.checkpoint.checkpoint(
                        self.mid_edge_refiner, x_bt[:, :C], x_bt[:, C:], e_f, cm_f, mm_f,
                        use_reentrant=False,
                    )
                else:
                    e_f = self.mid_edge_refiner(x_bt[:, :C], x_bt[:, C:], e_f, cm_f, mm_f)
            has_t = blk.temp_attn is not None
            kp_l = kp_all[:, ti] if (has_t and kp_all is not None) else None
            vp_l = vp_all[:, ti] if (has_t and vp_all is not None) else None
            need_cv_pre = bool(return_coord_ctx) and (li == last_li)
            if return_sel_logits:
                if need_cv_pre:
                    if use_ckpt:
                        x, kr, vr, zc_l, zm_l, x_cv_pre_last = torch.utils.checkpoint.checkpoint(
                            blk, x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, True, False, True, use_reentrant=False,
                        )
                    else:
                        x, kr, vr, zc_l, zm_l, x_cv_pre_last = blk(
                            x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, return_sel_logits=True, return_cv_pre_tail=True,
                        )
                else:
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
            elif skip_tail and (li == last_li):
                if need_cv_pre:
                    if use_ckpt:
                        x_mv_last, kr, vr, x_cv_pre_last = torch.utils.checkpoint.checkpoint(
                            blk, x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, False, True, True, use_reentrant=False,
                        )
                    else:
                        x_mv_last, kr, vr, x_cv_pre_last = blk(
                            x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, return_sel_logits=False, skip_cv_tail=True, return_cv_pre_tail=True,
                        )
                else:
                    if use_ckpt:
                        x_mv_last, kr, vr = torch.utils.checkpoint.checkpoint(
                            blk, x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, False, True, use_reentrant=False,
                        )
                    else:
                        x_mv_last, kr, vr = blk(
                            x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, return_sel_logits=False, skip_cv_tail=True,
                        )
            else:
                if need_cv_pre:
                    if use_ckpt:
                        x, kr, vr, x_cv_pre_last = torch.utils.checkpoint.checkpoint(
                            blk, x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, False, False, True, use_reentrant=False,
                        )
                    else:
                        x, kr, vr, x_cv_pre_last = blk(
                            x, e_f, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                            kp_l, vp_l, pf, t0, return_cv_pre_tail=True,
                        )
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

        if skip_tail:
            assert x_mv_last is not None
            h_cv_o: Optional[torch.Tensor] = None
            h_mv_o = self.final_norm(x_mv_last) * mm_slot[..., None]
        else:
            x = self.final_norm(x) * on_seq[..., None]
            h_cv_o = x[:, :, :C]
            h_mv_o = x[:, :, C:]
        if tk_list:
            W = self.cfg.temp_window
            prev_f = state.t_filled.to(device=dev, dtype=torch.long) if (state is not None and state.t_filled is not None) else torch.zeros(B, device=dev, dtype=torch.long)
            t_k_n = torch.stack(tk_list, dim=0).transpose(0, 1).detach()
            t_v_n = torch.stack(tv_list, dim=0).transpose(0, 1).detach()
            t_f_n = (prev_f + T).clamp_max(W)
            t_ptr_n = min(W, L_p + T) % W
            prev_min = W if (state is not None and state.t_all_full) else (int(state.t_min_filled) if state is not None else 0)
            t_min_n = min(prev_min + T, W)
            t_all_full_n = t_min_n >= W
        else:
            t_k_n = t_v_n = t_f_n = None
            t_ptr_n = 0
            t_all_full_n = False
            t_min_n = 0
        if return_coord_ctx:
            assert x_cv_pre_last is not None
            h_cv_ro = self.final_norm(x_cv_pre_last) * cv_mask[..., None]
            e_cm_out = e_f.reshape(B, T, C, Ms, self.cfg.d_edge)
            if return_sel_logits:
                return (
                    h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_all_full_n, t_min_n,
                    torch.stack(sel_c2m_list, dim=0), torch.stack(sel_m2c_list, dim=0),
                    h_cv_ro, e_cm_out,
                )
            return h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_all_full_n, t_min_n, h_cv_ro, e_cm_out
        if return_sel_logits:
            return (
                h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_all_full_n, t_min_n,
                torch.stack(sel_c2m_list, dim=0), torch.stack(sel_m2c_list, dim=0),
            )
        return h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_all_full_n, t_min_n

    def _run_graph_blocks_step(
        self, h_cv: torch.Tensor, h_mv: torch.Tensor, e_cm: torch.Tensor, has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor, mm_slot: torch.Tensor, w_slot: torch.Tensor, state: M6State,
        *, inplace_state: bool = False, temp_step_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        skip_last_cv_tail: bool = True, return_coord_ctx: bool = False,
    ) -> tuple[Any, ...]:
        B, C, _ = h_cv.shape
        x = torch.cat((h_cv, h_mv), dim=1)
        N, dev, dt = x.shape[1], x.device, x.dtype
        on, key_log_mask, inv_c, inv_m, log_n = self._graph_aux_inputs(
            cv_mask, mm_slot, w_slot, dt, phys_log_n=self.cfg.phys_log_n
        )
        eff_inplace = bool(inplace_state) and (not torch.is_grad_enabled())

        n_t = self.cfg.n_temp_layers
        if n_t > 0:
            W = self.cfg.temp_window
            assert state.t_k_ring is not None and state.t_v_ring is not None and state.t_filled is not None
            t_min_n = min(W if state.t_all_full else int(state.t_min_filled) + 1, W)
            all_full_n = bool(state.t_all_full) or (t_min_n >= W)
            if eff_inplace and state.t_filled.device == dev and state.t_filled.dtype == torch.long:
                t_f_n = state.t_filled.add_(1).clamp_max_(W)
            else:
                t_f_n = (state.t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
            if all_full_n:
                step_attn_mask = None
            else:
                ar_w = next(blk.temp_attn._ar_w for blk in self.blocks if blk.temp_attn is not None)
                t_ptr_val: Union[int, torch.Tensor] = temp_step_meta[0][0] if temp_step_meta is not None else int(state.t_ptr)
                slot_age = torch.remainder(t_ptr_val - ar_w, W)
                valid = slot_age[None, :] < t_f_n[:, None]
                step_attn_mask = valid[:, None, None, None, :].expand(B, N, 1, 1, W).reshape(B * N, 1, 1, W)
            if eff_inplace:
                if (
                    state.t_k_ring.device == dev
                    and state.t_k_ring.dtype == dt
                    and state.t_k_ring[:, 0].is_contiguous()
                    and state.t_v_ring.device == dev
                    and state.t_v_ring.dtype == dt
                    and state.t_v_ring[:, 0].is_contiguous()
                ):
                    t_k_buf, t_v_buf = state.t_k_ring, state.t_v_ring
                else:
                    t_k_buf = state.t_k_ring.to(device=dev, dtype=dt).transpose(0, 1).contiguous().transpose(0, 1)
                    t_v_buf = state.t_v_ring.to(device=dev, dtype=dt).transpose(0, 1).contiguous().transpose(0, 1)
            else:
                t_k_buf, t_v_buf = state.t_k_ring, state.t_v_ring
        else:
            t_f_n = None
            t_min_n = 0
            all_full_n = False
            step_attn_mask = None
            t_k_buf = t_v_buf = None

        tk_list, tv_list, ti = [], [], 0
        last_li = len(self.blocks) - 1
        mid_li = len(self.blocks) // 2
        x_mv_last: Optional[torch.Tensor] = None
        x_cv_pre_last: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            if self.mid_edge_refiner is not None and li == mid_li:
                e_cm = self.mid_edge_refiner(x[:, :C], x[:, C:], e_cm, cv_mask, mm_slot)
            is_tail_skip = bool(skip_last_cv_tail) and (li == last_li)
            need_cv_pre = bool(return_coord_ctx) and (li == last_li)
            if blk.temp_attn is not None:
                assert t_k_buf is not None and t_v_buf is not None and t_f_n is not None
                res = blk.forward_step(
                    x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_c, inv_m, log_n,
                    t_k_buf[:, ti], t_v_buf[:, ti], state.t_ptr, t_f_n, state.step_count,
                    all_full=all_full_n, inplace_state=eff_inplace, attn_mask=step_attn_mask, mask_ready=True,
                    step_meta=temp_step_meta, skip_cv_tail=is_tail_skip, return_cv_pre_tail=need_cv_pre,
                )
                if need_cv_pre:
                    x_step, kr, vr, x_cv_pre_last = res
                else:
                    x_step, kr, vr = res
                if not eff_inplace:
                    assert kr is not None and vr is not None
                    tk_list.append(kr)
                    tv_list.append(vr)
                ti += 1
            else:
                res = blk.forward_step(
                    x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_c, inv_m, log_n,
                    skip_cv_tail=is_tail_skip, return_cv_pre_tail=need_cv_pre,
                )
                if need_cv_pre:
                    x_step, _, _, x_cv_pre_last = res
                else:
                    x_step, _, _ = res
            if is_tail_skip:
                x_mv_last = x_step
            else:
                x = x_step
        if skip_last_cv_tail:
            assert x_mv_last is not None
            h_cv_o: Optional[torch.Tensor] = None
            h_mv_o = self.final_norm(x_mv_last) * mm_slot[..., None]
        else:
            x = self.final_norm(x) * on[..., None]
            h_cv_o = x[:, :C]
            h_mv_o = x[:, C:]
        if n_t > 0:
            W = self.cfg.temp_window
            if eff_inplace:
                assert t_k_buf is not None and t_v_buf is not None
                t_k_n, t_v_n = t_k_buf.detach(), t_v_buf.detach()
            else:
                t_k_n = torch.stack(tk_list, dim=0).transpose(0, 1).detach()
                t_v_n = torch.stack(tv_list, dim=0).transpose(0, 1).detach()
            t_ptr_n = (int(state.t_ptr) + 1) % W
        else:
            t_k_n = t_v_n = None
            t_ptr_n = 0
        if return_coord_ctx:
            assert x_cv_pre_last is not None
            h_cv_ro = self.final_norm(x_cv_pre_last) * cv_mask[..., None]
            return h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, all_full_n, t_min_n, h_cv_ro, e_cm
        return h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, all_full_n, t_min_n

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

    def _readout_compact(
        self, h_mv: torch.Tensor, mv_mask: torch.Tensor, s_sign: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mm_f = mv_mask.float()
        mu_phys = self.mu_head(h_mv)[..., 0].float() * mm_f
        ls_phys = (
            self.log_std_head(h_mv)[..., 0].float().clamp(LOG_STD_MIN, LOG_STD_MAX) * mm_f
            + LOG_STD_INIT_BIAS * (1.0 - mm_f)
        )
        a_can = torch.tanh(mu_phys) * mm_f
        return mu_phys, ls_phys, a_can, a_can * s_sign.float()

    def _readout_coord_v2(
        self,
        h_cv_ro: torch.Tensor,
        h_mv: torch.Tensor,
        e_cm: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.latent_readout is not None
        M = mv_mask.shape[-1]
        mu_s_init = _swap_mv_slots(self.mu_head(h_mv)[..., 0].float() * mm_slot.float(), s_sign, -1)
        h_mv_can = _swap_mv_slots(h_mv, s_sign, -2)
        e_cm_can = _swap_mv_slots(e_cm, s_sign, -2)
        mm_can = _swap_mv_slots(mm_slot, s_sign, -1)
        w_can = _swap_mv_slots(w_slot, s_sign, -1)
        dual_b, mm_f = dual_mv.to(mu_s_init.device, torch.bool) & (mv_mask > 0.5), mv_mask.float()
        mu_s = (
            self.latent_readout(
                h_cv_ro, h_mv_can, e_cm_can, mu_s_init, cv_mask, mm_can, mv_weight=w_can, dual_mv=dual_b
            ).float()
            * mm_can.float()
        )
        ls_s = _swap_mv_slots(self.log_std_head(h_mv)[..., 0].float().clamp(LOG_STD_MIN, LOG_STD_MAX), s_sign, -1)
        mu_phys = torch.where(dual_b, 0.5 * (mu_s[..., :M] - mu_s[..., M:]), mu_s[..., :M]) * mm_f
        ls_phys = torch.where(dual_b, 0.5 * (ls_s[..., :M] + ls_s[..., M:]), ls_s[..., :M]) * mm_f + LOG_STD_INIT_BIAS * (1.0 - mm_f)
        a_can = torch.tanh(mu_phys) * mm_f
        return mu_phys, ls_phys, a_can, a_can * s_sign.float()

    def _readout_compact_coord_v2(
        self,
        h_cv_ro: torch.Tensor,
        h_mv: torch.Tensor,
        e_cm: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.latent_readout is not None
        mm_f = mv_mask.float()
        mu_raw = self.mu_head(h_mv)[..., 0].float() * mm_f
        mu_phys = (
            self.latent_readout(
                h_cv_ro, h_mv, e_cm, mu_raw, cv_mask, mv_mask, mv_weight=mv_mask, dual_mv=None
            ).float()
            * mm_f
        )
        ls_phys = (
            self.log_std_head(h_mv)[..., 0].float().clamp(LOG_STD_MIN, LOG_STD_MAX) * mm_f
            + LOG_STD_INIT_BIAS * (1.0 - mm_f)
        )
        a_can = torch.tanh(mu_phys) * mm_f
        return mu_phys, ls_phys, a_can, a_can * s_sign.float()

    def forward_seq(
        self, cv_feat: torch.Tensor, mv_feat: torch.Tensor, pair_prior: torch.Tensor, cv_mask: torch.Tensor,
        mv_mask: torch.Tensor, s_sign: torch.Tensor, dual_mv: torch.Tensor, state: Optional[M6State] = None,
        *, return_features: bool = False, return_aux: bool = False, grad_ckpt: bool = False,
        compact_ms: bool = False,
    ) -> dict[str, Any]:
        """Run full-sequence forward pass.

        Args:
            compact_ms: When True, runs the zero-sync compact `Ms = M` fast-path (`N = C + M` tokens,
                halving MV tokens & edges). Caller guarantees no active `dual_mv` slots and time-invariant
                canonical signs on active MVs across the sequence/episode. If an existing `state` already
                has `M_slots == 2 * M`, gracefully stays on `2 * M` without reallocating state buffers.
        """
        B, T, C, _ = cv_feat.shape
        M, dev, dt = mv_feat.shape[2], cv_feat.device, cv_feat.dtype
        if self.cfg.single_slot_mv:
            if state is not None:
                st_ms = int(state.edge_ema.shape[2]) if state.bicausal_state is None else int(state.bicausal_state.k_mv_ring.shape[1])
                if st_ms != M:
                    raise ValueError(
                        f"M6Policy(single_slot_mv=True) requires state slot count Ms == M ({M}), got {st_ms}"
                    )
            use_compact = True
        elif state is not None:
            st_ms = int(state.edge_ema.shape[2]) if state.bicausal_state is None else int(state.bicausal_state.k_mv_ring.shape[1])
            if st_ms == 2 * M:
                use_compact = False
            elif st_ms == M:
                if compact_ms:
                    use_compact = True
                else:
                    state = self._expand_compact_state_to_dual(state, C, M, s_sign[:, 0])
                    use_compact = False
            else:
                raise ValueError(
                    f"M6State slot count {st_ms} incompatible with M={M} (expected {M} or {2 * M})"
                )
        else:
            use_compact = bool(compact_ms)
        Ms = M if use_compact else (2 * M)
        N = C + Ms
        can_comp_seq = _m6_compile_shape_ok(B, C, M, T, allow_b1=self._compile_allow_b1)
        embed_key = "seq_embed_compact" if use_compact else "seq_embed"
        embed_fn = self._compiled_fns.get(embed_key) if can_comp_seq else None
        if embed_fn is not None:
            cv_feat = cv_feat.contiguous()
            mv_feat = mv_feat.contiguous()
            pair_prior = pair_prior.contiguous()
            cv_mask = cv_mask.contiguous()
            mv_mask = mv_mask.contiguous()
            if use_compact:
                mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = embed_fn(
                    cv_feat, mv_feat, pair_prior, cv_mask, mv_mask
                )
            else:
                s_sign = s_sign.contiguous()
                dual_mv = dual_mv.contiguous()
                mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = embed_fn(
                    cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv
                )
        else:
            mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(
                mv_feat, pair_prior, mv_mask, dual_mv, s_sign, compact_ms=use_compact
            )
            x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
            x_gru = None

        h0 = state.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous() if state is not None else torch.zeros(1, B * N, self.cfg.d_ch, device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            gru_in = x_gru if x_gru is not None else self.gru_norm(x0).transpose(1, 2).reshape(B * N, T, self.cfg.d_ch).float()
            g_out, h_n = self.gru(gru_in, h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, T, self.cfg.d_ch).transpose(1, 2))) * on[..., None]

        h_p0 = torch.where(state.has_prev.to(dev)[:, None, None], state.prev_h.to(dev, dt), h[:, 0]) if state is not None else h[:, 0]
        dh = (h - torch.cat((h_p0[:, None], h[:, :-1]), dim=1)) * on[..., None]

        need_sel_aux = bool(return_aux) and self.cfg.selective_graph
        skip_last_cv_tail = (not bool(return_features)) and (not need_sel_aux)
        use_v2 = self.latent_readout is not None
        if self.cfg.edge_pipe_mode == "bicausal":
            assert isinstance(self.edge_pipe, BiCausalNormEdgePipe)
            exc_u, conf_m = self._bicausal_exc_and_conf(mv_slot, mm_slot)
            bc_in = state.bicausal_state if state is not None else None
            if need_sel_aux:
                e_cm, d_cv, bc_n, z_pipe = self.edge_pipe.forward_seq(
                    h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:], mv_slot, prior_slot,
                    cv_mask, mm_slot, w_slot, bc_in,
                    confirm_mask=conf_m, excitation_u=exc_u, return_sel_logits=True,
                    grad_ckpt=bool(grad_ckpt),
                )
            else:
                e_cm, d_cv, bc_n = self.edge_pipe.forward_seq(
                    h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:], mv_slot, prior_slot,
                    cv_mask, mm_slot, w_slot, bc_in,
                    confirm_mask=conf_m, excitation_u=exc_u,
                    grad_ckpt=bool(grad_ckpt),
                )
                z_pipe = None
            ema_end = torch.zeros(B, C, Ms, 0, device=dev, dtype=torch.float32)
            k_r = torch.zeros(B, Ms, 0, 0, device=dev, dtype=torch.float32)
            p_r = torch.zeros(B, Ms, 0, 0, device=dev, dtype=torch.float32)
            ptr_n = 0
            fill_n = 0
        else:
            assert isinstance(self.edge_pipe, GaplessEdgePipeM6)
            if need_sel_aux:
                e_cm, d_cv, ema_end, k_r, p_r, ptr_n, fill_n, z_pipe = self.edge_pipe.forward_seq(
                    h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot, state,
                    return_sel_logits=True,
                )
            else:
                e_cm, d_cv, ema_end, k_r, p_r, ptr_n, fill_n = self.edge_pipe.forward_seq(
                    h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot, state
                )
                z_pipe = None
            if self.edge_pipe_bridge is not None:
                exc_u, conf_m = self._bicausal_exc_and_conf(mv_slot, mm_slot)
                bc_in = state.bicausal_state if state is not None else None
                e_cm, d_cv, bc_n = self.edge_pipe_bridge.forward_seq(
                    h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:], mv_slot, prior_slot,
                    cv_mask, mm_slot, w_slot, bc_in,
                    base_e_cm=e_cm, base_delta_h_cv=d_cv,
                    confirm_mask=conf_m, excitation_u=exc_u,
                    grad_ckpt=bool(grad_ckpt),
                )
            else:
                bc_n = None

        h_cv_in = h[:, :, :C] + d_cv
        h_mv_in = h[:, :, C:]
        if self.ms_ema is not None:
            ms_cv_0 = state.ms_cv_state if state is not None else None
            ms_mv_0 = state.ms_mv_state if state is not None else None
            d_ms_cv, ms_cv_n = self.ms_ema.forward_seq(h_cv_in, state=ms_cv_0, mask=cv_mask)
            d_ms_mv, ms_mv_n = self.ms_ema.forward_seq(h_mv_in, state=ms_mv_0, mask=mm_slot)
            h_cv_in = h_cv_in + d_ms_cv
            h_mv_in = h_mv_in + d_ms_mv
        else:
            ms_cv_n = ms_mv_n = None

        h_cv_ro: Optional[torch.Tensor] = None
        e_cm_out = e_cm
        if need_sel_aux:
            gb_res = self._run_graph_blocks_seq(
                h_cv_in, h_mv_in, e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, state,
                grad_ckpt=grad_ckpt, return_sel_logits=True, skip_last_cv_tail=False,
                return_coord_ctx=use_v2,
            )
            if use_v2:
                h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n, sel_c2m, sel_m2c, h_cv_ro, e_cm_out = gb_res
            else:
                h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n, sel_c2m, sel_m2c = gb_res
        else:
            gb_res = self._run_graph_blocks_seq(
                h_cv_in, h_mv_in, e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, state,
                grad_ckpt=grad_ckpt, skip_last_cv_tail=skip_last_cv_tail,
                return_coord_ctx=use_v2,
            )
            if use_v2:
                h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n, h_cv_ro, e_cm_out = gb_res
            else:
                h_cv_o, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n = gb_res
            sel_c2m = sel_m2c = None

        if use_v2:
            assert h_cv_ro is not None
            if use_compact:
                ro_cv2_fn = (
                    self._compiled_fns.get("seq_readout_compact_coord_v2", self._readout_compact_coord_v2)
                    if can_comp_seq else self._readout_compact_coord_v2
                )
                mu_p, ls_p, a_can, a_pub = ro_cv2_fn(
                    h_cv_ro.contiguous() if can_comp_seq else h_cv_ro,
                    h_mv_o.contiguous() if can_comp_seq else h_mv_o,
                    e_cm_out.contiguous() if can_comp_seq else e_cm_out,
                    cv_mask, mv_mask, s_sign,
                )
            else:
                ro_v2_fn = (
                    self._compiled_fns.get("seq_readout_coord_v2", self._readout_coord_v2)
                    if can_comp_seq else self._readout_coord_v2
                )
                mu_p, ls_p, a_can, a_pub = ro_v2_fn(
                    h_cv_ro.contiguous() if can_comp_seq else h_cv_ro,
                    h_mv_o.contiguous() if can_comp_seq else h_mv_o,
                    e_cm_out.contiguous() if can_comp_seq else e_cm_out,
                    cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot,
                )
        elif use_compact:
            ro_c_fn = self._compiled_fns.get("seq_readout_compact", self._readout_compact) if can_comp_seq else self._readout_compact
            mu_p, ls_p, a_can, a_pub = ro_c_fn(
                h_mv_o.contiguous() if can_comp_seq else h_mv_o, mv_mask, s_sign
            )
        else:
            ro_fn = self._compiled_fns.get("seq_readout", self._readout) if can_comp_seq else self._readout
            mu_p, ls_p, a_can, a_pub = ro_fn(
                h_mv_o.contiguous() if can_comp_seq else h_mv_o, mv_mask, s_sign, dual_mv, mm_slot
            )
        st_n = M6State(
            h_n.reshape(B, N, self.cfg.d_ch).detach(), h[:, -1].float().detach(), ema_end.detach(), k_r.detach(), p_r.detach(),
            torch.ones(B, device=dev, dtype=torch.bool), ptr_n, fill_n, (state.step_count if state is not None else 0) + T,
            t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n,
            ms_cv_n.detach() if ms_cv_n is not None else None,
            ms_mv_n.detach() if ms_mv_n is not None else None,
            bc_n.detach() if bc_n is not None else None,
        )
        out: dict[str, Any] = {"mu_phys": mu_p, "log_std_phys": ls_p, "a_can": a_can, "a_pub": a_pub, "state": st_n}
        if self.cfg.action_space == "box_v2":
            db_can = y_to_box_v2(a_can)
            out["delta_box_can"] = db_can
            out["delta_box_pub"] = db_can * s_sign.float()
        if return_features:
            assert h_cv_o is not None
            out["h_cv"] = h_cv_o
            if use_compact:
                out["h_mv_phys"] = h_mv_o * mv_mask[..., None].to(h_mv_o.dtype)
                out["e_cm_phys"] = e_cm_out * (cv_mask[:, :, :, None] * mv_mask[:, :, None, :])[..., None].to(e_cm_out.dtype)
            else:
                h_mv_can = _swap_mv_slots(h_mv_o, s_sign, -2)
                e_cm_can = _swap_mv_slots(e_cm_out, s_sign, -2)
                out["h_mv_phys"] = h_mv_can[:, :, :M, :] * mv_mask[..., None].to(h_mv_o.dtype)
                out["e_cm_phys"] = e_cm_can[:, :, :, :M, :] * (cv_mask[:, :, :, None] * mv_mask[:, :, None, :])[..., None].to(e_cm_out.dtype)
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
        *, inplace_state: bool = False, compact_ms: bool = False,
    ) -> dict[str, Any]:
        """Run single-tick recurrent forward pass (deploy & online rollout).

        Args:
            compact_ms: When True, runs the zero-sync compact `Ms = M` fast-path (`N = C + M` tokens,
                halving MV tokens & edges). Caller guarantees no active `dual_mv` slots and time-invariant
                canonical signs on active MVs across the episode. If an existing `state` already has
                `M_slots == 2 * M`, gracefully stays on `2 * M` so ring buffers never reallocate.
        """
        B, C, _ = cv_feat.shape
        M, dev, dt = mv_feat.shape[1], cv_feat.device, cv_feat.dtype
        fresh_state = state is None
        if self.cfg.single_slot_mv:
            if state is not None:
                st_ms = int(state.edge_ema.shape[2]) if state.bicausal_state is None else int(state.bicausal_state.k_mv_ring.shape[1])
                if st_ms != M:
                    raise ValueError(
                        f"M6Policy(single_slot_mv=True) requires state slot count Ms == M ({M}), got {st_ms}"
                    )
            use_compact = True
        elif state is not None:
            st_ms = int(state.edge_ema.shape[2]) if state.bicausal_state is None else int(state.bicausal_state.k_mv_ring.shape[1])
            if st_ms == 2 * M:
                use_compact = False
            elif st_ms == M:
                if compact_ms:
                    use_compact = True
                else:
                    state = self._expand_compact_state_to_dual(state, C, M, s_sign)
                    use_compact = False
            else:
                raise ValueError(
                    f"M6State slot count {st_ms} incompatible with M={M} (expected {M} or {2 * M})"
                )
        else:
            use_compact = bool(compact_ms)
        Ms = M if use_compact else (2 * M)
        N = C + Ms

        post_fn_oop = self._compiled_fns.get("step_post_gru_compact" if use_compact else "step_post_gru")
        post_fn_ip = self._compiled_fns.get("step_post_gru_compact_inplace" if use_compact else "step_post_gru_inplace")
        if (post_fn_oop is not None or post_fn_ip is not None) and _m6_compile_shape_ok(B, C, M, allow_b1=self._compile_allow_b1):
            cv_feat = cv_feat.contiguous()
            mv_feat = mv_feat.contiguous()
            pair_prior = pair_prior.contiguous()
            cv_mask = cv_mask.contiguous()
            mv_mask = mv_mask.contiguous()
            s_sign = s_sign.contiguous()
            dual_mv = dual_mv.contiguous()
            if use_compact:
                pre_c_fn = self._compiled_fns.get("step_pre_gru_compact", self._step_pre_gru_compact_core)
                mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = pre_c_fn(
                    cv_feat, mv_feat, pair_prior, cv_mask, mv_mask
                )
            else:
                pre_fn = self._compiled_fns.get("step_pre_gru", self._step_pre_gru_core)
                mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru = pre_fn(
                    cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv
                )
            st = self.init_state(B, C, Ms, dev, torch.float32, kv_dtype=x0.dtype) if fresh_state else state
            assert st is not None
            use_ip = bool(inplace_state) and (not torch.is_grad_enabled()) and (post_fn_ip is not None)
            h0 = st.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous()
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                g_out, h_n = self.gru(x_gru, h0)
            step_meta = torch.tensor([st.ptr, st.filled, st.t_ptr, st.step_count], device=dev, dtype=torch.long)
            w_p = self.edge_pipe.max_lag + 1
            ptr_n = (st.ptr + 1) % w_p
            fill_n = min(st.filled + 1, self.edge_pipe.max_lag)
            n_t = self.cfg.n_temp_layers
            if n_t > 0:
                W = self.cfg.temp_window
                assert st.t_k_ring is not None and st.t_v_ring is not None and st.t_filled is not None
                t_min_n = min(W if st.t_all_full else int(st.t_min_filled) + 1, W)
                t_af_n = bool(st.t_all_full) or (t_min_n >= W)
                t_ptr_n = (int(st.t_ptr) + 1) % W
                if use_ip and st.t_filled.device == dev and st.t_filled.dtype == torch.long:
                    t_f_n: Optional[torch.Tensor] = st.t_filled.add_(1).clamp_max_(W)
                else:
                    t_f_n = (st.t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
            else:
                t_min_n = 0
                t_af_n = False
                t_ptr_n = 0
                t_f_n = None

            prev_h_c = st.prev_h.to(dev, torch.float32).contiguous() if (st.prev_h.device != dev or not st.prev_h.is_contiguous()) else st.prev_h
            has_prev_c = st.has_prev.to(dev, torch.bool).contiguous() if (st.has_prev.device != dev or not st.has_prev.is_contiguous()) else st.has_prev
            edge_ema_c = st.edge_ema.to(dev, torch.float32).contiguous() if (st.edge_ema.device != dev or not st.edge_ema.is_contiguous()) else st.edge_ema
            use_v2 = self.ms_ema is not None
            if use_v2:
                assert self.ms_ema is not None
                ms_cv_s = st.ms_cv_state if st.ms_cv_state is not None else self.ms_ema.init_state(B, C, dev, torch.float32)
                ms_mv_s = st.ms_mv_state if st.ms_mv_state is not None else self.ms_ema.init_state(B, Ms, dev, torch.float32)
                ms_cv_e1_c: Optional[torch.Tensor] = ms_cv_s.e1.to(dev, torch.float32).contiguous() if (ms_cv_s.e1.device != dev or ms_cv_s.e1.dtype != torch.float32 or not ms_cv_s.e1.is_contiguous()) else ms_cv_s.e1
                ms_cv_e2_c: Optional[torch.Tensor] = ms_cv_s.e2.to(dev, torch.float32).contiguous() if (ms_cv_s.e2.device != dev or ms_cv_s.e2.dtype != torch.float32 or not ms_cv_s.e2.is_contiguous()) else ms_cv_s.e2
                ms_mv_e1_c: Optional[torch.Tensor] = ms_mv_s.e1.to(dev, torch.float32).contiguous() if (ms_mv_s.e1.device != dev or ms_mv_s.e1.dtype != torch.float32 or not ms_mv_s.e1.is_contiguous()) else ms_mv_s.e1
                ms_mv_e2_c: Optional[torch.Tensor] = ms_mv_s.e2.to(dev, torch.float32).contiguous() if (ms_mv_s.e2.device != dev or ms_mv_s.e2.dtype != torch.float32 or not ms_mv_s.e2.is_contiguous()) else ms_mv_s.e2
            else:
                ms_cv_e1_c = ms_cv_e2_c = ms_mv_e1_c = ms_mv_e2_c = None

            ms_cv_st_n: Optional[CascadedMSState] = None
            ms_mv_st_n: Optional[CascadedMSState] = None
            if use_ip:
                assert post_fn_ip is not None
                k_ring_buf = st.k_ring if (st.k_ring.device == dev and st.k_ring.is_contiguous()) else st.k_ring.to(dev).contiguous()
                p_ring_buf = st.pipe_ring if (st.pipe_ring.device == dev and st.pipe_ring.is_contiguous()) else st.pipe_ring.to(dev).contiguous()
                if n_t > 0:
                    assert st.t_k_ring is not None and st.t_v_ring is not None
                    kv_dt = x0.dtype
                    if (
                        st.t_k_ring.device == dev
                        and st.t_k_ring.dtype == kv_dt
                        and st.t_k_ring.transpose(0, 1).is_contiguous()
                        and st.t_v_ring.device == dev
                        and st.t_v_ring.dtype == kv_dt
                        and st.t_v_ring.transpose(0, 1).is_contiguous()
                    ):
                        t_k_buf, t_v_buf = st.t_k_ring, st.t_v_ring
                    else:
                        t_k_buf = st.t_k_ring.to(device=dev, dtype=kv_dt).transpose(0, 1).contiguous().transpose(0, 1)
                        t_v_buf = st.t_v_ring.to(device=dev, dtype=kv_dt).transpose(0, 1).contiguous().transpose(0, 1)
                    # `.detach()` on the contiguous layer-major view produces a zero-copy leaf (`_base is None`)
                    # sharing `t_k_buf`'s storage, eliminating Dynamo `_base.stride()[0]` guards across ticks 0 -> 1+.
                    t_k_lm = t_k_buf.transpose(0, 1).detach()
                    t_v_lm = t_v_buf.transpose(0, 1).detach()
                    if use_v2:
                        mu_p, ls_p, a_can, a_pub, h, ema_n, mc1, mc2, mm1, mm2 = post_fn_ip(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_buf, p_ring_buf, step_meta, dt,
                            t_k_lm, t_v_lm, t_f_n, ms_cv_e1_c, ms_cv_e2_c, ms_mv_e1_c, ms_mv_e2_c,
                        )
                        ms_cv_st_n = CascadedMSState(e1=mc1.detach(), e2=mc2.detach())
                        ms_mv_st_n = CascadedMSState(e1=mm1.detach(), e2=mm2.detach())
                    else:
                        mu_p, ls_p, a_can, a_pub, h, ema_n = post_fn_ip(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_buf, p_ring_buf, step_meta, dt,
                            t_k_lm, t_v_lm, t_f_n,
                        )
                    t_k_n: Optional[torch.Tensor] = t_k_buf.detach()
                    t_v_n: Optional[torch.Tensor] = t_v_buf.detach()
                else:
                    if use_v2:
                        mu_p, ls_p, a_can, a_pub, h, ema_n, mc1, mc2, mm1, mm2 = post_fn_ip(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_buf, p_ring_buf, step_meta, dt,
                            None, None, None, ms_cv_e1_c, ms_cv_e2_c, ms_mv_e1_c, ms_mv_e2_c,
                        )
                        ms_cv_st_n = CascadedMSState(e1=mc1.detach(), e2=mc2.detach())
                        ms_mv_st_n = CascadedMSState(e1=mm1.detach(), e2=mm2.detach())
                    else:
                        mu_p, ls_p, a_can, a_pub, h, ema_n = post_fn_ip(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_buf, p_ring_buf, step_meta, dt,
                        )
                    t_k_n = t_v_n = None
                k_r, p_r = k_ring_buf.detach(), p_ring_buf.detach()
                if st.has_prev.device == dev and st.has_prev.dtype == torch.bool:
                    st.has_prev.fill_(True)
                    has_prev_n = st.has_prev
                else:
                    has_prev_n = torch.ones(B, device=dev, dtype=torch.bool)
            else:
                assert post_fn_oop is not None
                k_ring_c = st.k_ring.to(dev).contiguous() if (st.k_ring.device != dev or not st.k_ring.is_contiguous()) else st.k_ring
                p_ring_c = st.pipe_ring.to(dev).contiguous() if (st.pipe_ring.device != dev or not st.pipe_ring.is_contiguous()) else st.pipe_ring
                if n_t > 0:
                    assert st.t_k_ring is not None and st.t_v_ring is not None
                    kv_dt = x0.dtype
                    t_k_lm = st.t_k_ring.to(device=dev, dtype=kv_dt).transpose(0, 1).contiguous().detach()
                    t_v_lm = st.t_v_ring.to(device=dev, dtype=kv_dt).transpose(0, 1).contiguous().detach()
                    if use_v2:
                        mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r, t_k_n, t_v_n, mc1, mc2, mm1, mm2 = post_fn_oop(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_c, p_ring_c, step_meta, dt,
                            t_k_lm, t_v_lm, t_f_n, ms_cv_e1_c, ms_cv_e2_c, ms_mv_e1_c, ms_mv_e2_c,
                        )
                        ms_cv_st_n = CascadedMSState(e1=mc1.detach(), e2=mc2.detach())
                        ms_mv_st_n = CascadedMSState(e1=mm1.detach(), e2=mm2.detach())
                    else:
                        mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r, t_k_n, t_v_n = post_fn_oop(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_c, p_ring_c, step_meta, dt,
                            t_k_lm, t_v_lm, t_f_n,
                        )
                    t_k_n, t_v_n = t_k_n.detach(), t_v_n.detach()
                else:
                    if use_v2:
                        mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r, mc1, mc2, mm1, mm2 = post_fn_oop(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_c, p_ring_c, step_meta, dt,
                            None, None, None, ms_cv_e1_c, ms_cv_e2_c, ms_mv_e1_c, ms_mv_e2_c,
                        )
                        ms_cv_st_n = CascadedMSState(e1=mc1.detach(), e2=mc2.detach())
                        ms_mv_st_n = CascadedMSState(e1=mm1.detach(), e2=mm2.detach())
                    else:
                        mu_p, ls_p, a_can, a_pub, h, ema_n, k_r, p_r = post_fn_oop(
                            g_out, x0, on, mv_slot, prior_slot, mm_slot, w_slot, cv_mask, mv_mask, s_sign, dual_mv,
                            prev_h_c, has_prev_c, edge_ema_c, k_ring_c, p_ring_c, step_meta, dt,
                        )
                    t_k_n = t_v_n = None
                k_r, p_r = k_r.detach(), p_r.detach()
                has_prev_n = torch.ones(B, device=dev, dtype=torch.bool)

            st_n = M6State(
                h_n.reshape(B, N, self.cfg.d_ch).detach(), h.float().detach(), ema_n.detach(), k_r, p_r,
                has_prev_n, ptr_n, fill_n, st.step_count + 1,
                t_k_n, t_v_n, t_f_n.detach() if t_f_n is not None else None, t_ptr_n, t_af_n, t_min_n,
                ms_cv_st_n, ms_mv_st_n,
            )
            out: dict[str, Any] = {"mu_phys": mu_p, "log_std_phys": ls_p, "a_can": a_can, "a_pub": a_pub, "state": st_n}
            if self.cfg.action_space == "box_v2":
                db_can = y_to_box_v2(a_can)
                out["delta_box_can"] = db_can
                out["delta_box_pub"] = db_can * s_sign.float()
            return out

        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(
            mv_feat, pair_prior, mv_mask, dual_mv, s_sign, compact_ms=use_compact
        )
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        st = self.init_state(B, C, Ms, dev, torch.float32, kv_dtype=x0.dtype) if fresh_state else state
        assert st is not None
        step_comp = bool(self._compiled_fns.get("step_active")) and _m6_compile_shape_ok(B, C, M, allow_b1=self._compile_allow_b1)
        eff_inplace = (bool(inplace_state) or (fresh_state and (not step_comp))) and (not torch.is_grad_enabled())

        h0 = st.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float(), h0)
        h = (x0 + self.gru_out(g_out.to(dt).reshape(B, N, self.cfg.d_ch))) * on[..., None]
        dh = torch.where(st.has_prev.to(dev, torch.bool)[:, None, None], h - st.prev_h.to(dev, dt), torch.zeros_like(h)) * on[..., None]

        if step_comp:
            m4 = torch.tensor([st.ptr, st.filled, st.t_ptr, st.step_count], device=dev, dtype=torch.long)
            edge_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = (m4[0:1], m4[1])
            temp_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = (m4[2:3], m4[3:4])
        else:
            edge_meta = None
            temp_meta = None

        if self.cfg.edge_pipe_mode == "bicausal":
            assert isinstance(self.edge_pipe, BiCausalNormEdgePipe)
            exc_u, conf_m = self._bicausal_exc_and_conf(mv_slot, mm_slot)
            e_cm, d_cv, bc_n = self.edge_pipe.step(
                h[:, :C], dh[:, :C], h[:, C:], dh[:, C:], mv_slot, prior_slot,
                cv_mask, mm_slot, w_slot, st.bicausal_state,
                confirm_mask=conf_m, excitation_u=exc_u, inplace_state=eff_inplace,
            )
            ema_n, k_r, p_r, ptr_n, fill_n = st.edge_ema, st.k_ring, st.pipe_ring, 0, 0
        else:
            assert isinstance(self.edge_pipe, GaplessEdgePipeM6)
            e_cm, d_cv, ema_n, k_r, p_r, ptr_n, fill_n = self.edge_pipe.forward_step(
                h[:, :C], dh[:, :C], h[:, C:], dh[:, C:], mv_slot, prior_slot, cv_mask, mm_slot, w_slot, st,
                inplace_state=eff_inplace, step_meta=edge_meta,
            )
            if self.edge_pipe_bridge is not None:
                exc_u, conf_m = self._bicausal_exc_and_conf(mv_slot, mm_slot)
                e_cm, d_cv, bc_n = self.edge_pipe_bridge.step(
                    h[:, :C], dh[:, :C], h[:, C:], dh[:, C:], mv_slot, prior_slot,
                    cv_mask, mm_slot, w_slot, st.bicausal_state,
                    base_e_cm=e_cm, base_delta_h_cv=d_cv,
                    confirm_mask=conf_m, excitation_u=exc_u, inplace_state=eff_inplace,
                )
            else:
                bc_n = None
        h_cv_in = h[:, :C] + d_cv
        h_mv_in = h[:, C:]
        if self.ms_ema is not None:
            d_ms_cv, ms_cv_n = self.ms_ema.step(h_cv_in, state=st.ms_cv_state, mask=cv_mask)
            d_ms_mv, ms_mv_n = self.ms_ema.step(h_mv_in, state=st.ms_mv_state, mask=mm_slot)
            h_cv_in = h_cv_in + d_ms_cv
            h_mv_in = h_mv_in + d_ms_mv
        else:
            ms_cv_n = ms_mv_n = None

        use_v2 = self.latent_readout is not None
        gb_step_res = self._run_graph_blocks_step(
            h_cv_in, h_mv_in, e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, st,
            inplace_state=eff_inplace, temp_step_meta=temp_meta, skip_last_cv_tail=True,
            return_coord_ctx=use_v2,
        )
        if use_v2:
            _, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n, h_cv_ro, e_cm_out = gb_step_res
            if use_compact:
                mu_p, ls_p, a_can, a_pub = self._readout_compact_coord_v2(
                    h_cv_ro, h_mv_o, e_cm_out, cv_mask, mv_mask, s_sign
                )
            else:
                mu_p, ls_p, a_can, a_pub = self._readout_coord_v2(
                    h_cv_ro, h_mv_o, e_cm_out, cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot
                )
        else:
            _, h_mv_o, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n = gb_step_res
            if use_compact:
                mu_p, ls_p, a_can, a_pub = self._readout_compact(h_mv_o, mv_mask, s_sign)
            else:
                mu_p, ls_p, a_can, a_pub = self._readout(h_mv_o, mv_mask, s_sign, dual_mv, mm_slot)
        if eff_inplace and st.has_prev.device == dev and st.has_prev.dtype == torch.bool:
            st.has_prev.fill_(True)
            has_prev_n = st.has_prev
        else:
            has_prev_n = torch.ones(B, device=dev, dtype=torch.bool)
        st_n = M6State(
            h_n.reshape(B, N, self.cfg.d_ch).detach(), h.float().detach(), ema_n.detach(), k_r.detach(), p_r.detach(),
            has_prev_n, ptr_n, fill_n, st.step_count + 1,
            t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n,
            ms_cv_n.detach() if ms_cv_n is not None else None,
            ms_mv_n.detach() if ms_mv_n is not None else None,
            bc_n.detach() if bc_n is not None else None,
        )
        out = {"mu_phys": mu_p, "log_std_phys": ls_p, "a_can": a_can, "a_pub": a_pub, "state": st_n}
        if self.cfg.action_space == "box_v2":
            db_can = y_to_box_v2(a_can)
            out["delta_box_can"] = db_can
            out["delta_box_pub"] = db_can * s_sign.float()
        return out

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
    if type(policy).__name__ == "M7DeepPolicy" and getattr(type(policy), "__module__", "") == "aio.m7.deep_policy":
        return policy.save_deploy_checkpoint(path, checkpoint_step=checkpoint_step, meta=meta)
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
    arch_low = str(raw.get("arch") or "").strip().lower()
    cfg_peek = raw.get("config")
    is_m7_deep = (
        arch_low in ("aio.m7.deep_policy/1.0", "m7_deep", "m7-deep")
        or arch_low.startswith("aio.m7.deep_policy")
        or (not arch_low and isinstance(raw.get("m7_deep_cfg"), Mapping))
        or (
            not arch_low
            and isinstance(cfg_peek, Mapping)
            and any(k in cfg_peek for k in ("k_rev", "haar_min_width", "rev_lags", "skip_cv_tail", "n_readout_iters"))
        )
    )
    if is_m7_deep:
        from aio.m7.deep_policy import load_m7_deep_checkpoint

        return load_m7_deep_checkpoint(ckpt_path, device=device)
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
        self._compiled_fns: dict[str, Any] = {}
        self._compile_min_b: int = 1

    def __deepcopy__(self, memo: dict[int, Any]) -> "M6AuxPhysicsHeads":
        return _deepcopy_strip_compiled(self, memo)

    def compile_modules(
        self,
        *,
        mode: str = "default",
        dynamic: bool = True,
        backend: str = "inductor",
        allow_b1: Optional[bool] = None,
    ) -> "M6AuxPhysicsHeads":
        """Attach `torch.compile` hook to `_forward_impl` without altering `state_dict()` keys."""
        self.uncompile_modules()
        if not hasattr(torch, "compile"):
            return self
        _configure_m6_dynamo()
        eff_allow_b1 = (not bool(dynamic)) if allow_b1 is None else bool(allow_b1)
        self._compile_min_b = 1 if eff_allow_b1 else 2
        self._compiled_fns["forward"] = _compile_m6_callable(
            self._forward_impl, mode=str(mode), dynamic=bool(dynamic), backend=str(backend)
        )
        return self

    def uncompile_modules(self) -> "M6AuxPhysicsHeads":
        self._compiled_fns.clear()
        return self

    def _forward_impl(
        self, h_cv: torch.Tensor, h_mv_phys: torch.Tensor, e_cm_phys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pr = self.pair_mlp(self.pair_norm(e_cm_phys))
        pair_pred = torch.cat((torch.tanh(pr[..., 0:1]), pr[..., 1:2], torch.sigmoid(pr[..., 2:3]), pr[..., 3:9]), dim=-1)
        mr = self.mv_mlp(h_mv_phys)
        cv_pred = self.cv_mlp(h_cv)
        mv_pred = torch.cat((torch.tanh(mr[..., :5]), mr[..., 5:6]), dim=-1)
        return pair_pred, cv_pred, mv_pred

    def forward(self, h_cv: torch.Tensor, h_mv_phys: torch.Tensor, e_cm_phys: torch.Tensor) -> dict[str, torch.Tensor]:
        can_comp = (
            h_cv.ndim == 4
            and h_cv.shape[0] >= self._compile_min_b
            and h_cv.shape[1] >= 2
            and h_cv.shape[2] >= 2
            and h_mv_phys.shape[2] >= 2
        )
        fn = self._compiled_fns.get("forward") if can_comp else None
        if fn is not None:
            B, T, C = int(h_cv.shape[0]), int(h_cv.shape[1]), int(h_cv.shape[2])
            M = int(h_mv_phys.shape[2])
            N_bt = B * T
            pp_f, cp_f, mp_f = fn(
                h_cv.contiguous().reshape(N_bt, C, h_cv.shape[-1]),
                h_mv_phys.contiguous().reshape(N_bt, M, h_mv_phys.shape[-1]),
                e_cm_phys.contiguous().reshape(N_bt, C, M, e_cm_phys.shape[-1]),
            )
            pair_pred = pp_f.reshape(B, T, C, M, pp_f.shape[-1])
            cv_pred = cp_f.reshape(B, T, C, cp_f.shape[-1])
            mv_pred = mp_f.reshape(B, T, M, mp_f.shape[-1])
        else:
            pair_pred, cv_pred, mv_pred = self._forward_impl(h_cv, h_mv_phys, e_cm_phys)
        return {"pair_pred": pair_pred, "cv_pred": cv_pred, "mv_pred": mv_pred}


def _wmean(loss_elem: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    den = weight.sum()
    return torch.where(den > 1e-8, (loss_elem * weight).sum() / den.clamp_min(1e-8), torch.zeros_like(den))


def compute_aux_physics_loss(
    preds: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    masks: Mapping[str, torch.Tensor],
    *,
    plan_coef: float = 0.8,
    sprof_symlog: bool = True,
    return_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute M.2-proven physics aux loss (`5x` unpub edges, `1+4*rhp`, `1+3*frozen/stuck`, `t_rel>=12`).

    When `sprof_symlog=True` (default), applies odd-symmetric `symlog(sprof)` to the `[S4, S16, S48, S128]`
    step-response profile target so `box_v2` stroke-scaled profiles (up to `+-150`) stay `O(1)` aligned with
    `log(|keff| + 1e-2)` and `symlog(err_true / in_flight_eff / dist_eff)` instead of dominating `l_aux`.
    """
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
    sprof_t = symlog(sprof) if bool(sprof_symlog) else sprof

    l_sgn = _wmean(F.smooth_l1_loss(pp[..., 0], sgn_t, reduction="none"), pm_id * torch.where(is_unpub, 5.0, 1.0) * (0.3 + 2.0 * act_k))
    l_logk = _wmean(F.smooth_l1_loss(pp[..., 1], logk_t, reduction="none"), pm_id * act_k * torch.where(is_unpub, 2.5, 1.0))
    l_dead = _wmean(F.smooth_l1_loss(pp[..., 2], targets["dead_norm"].to(dev, torch.float32), reduction="none"), pm_id * hl_cv[..., None] * act_k)
    l_coup = _wmean(F.binary_cross_entropy_with_logits(pp[..., 3], act_k, reduction="none"), pm_id * torch.where(is_unpub, 2.0, 1.0))
    l_sprof = _wmean(F.smooth_l1_loss(pp[..., 4:8], sprof_t, reduction="none"), (pm_id * (0.25 + 1.5 * act_k) * torch.where(is_unpub, 2.0, 1.0))[..., None].expand_as(sprof_t))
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
        if not return_metrics:
            u_cnt_t = su.sum().to(torch.float32)
            u_hit_t = (((pp[..., 0] * sgn_t) > 0) & su).sum().to(torch.float32)
            u_has_t = (u_cnt_t > 0.5).to(torch.float32)
            u_acc_t = torch.where(u_cnt_t > 0.5, u_hit_t / u_cnt_t.clamp_min(1.0), torch.zeros_like(u_cnt_t))
            return total, {"unpub_sgn_acc_t": u_acc_t, "unpub_sgn_has_t": u_has_t}
        u_cnt = float(su.sum().item())
        u_acc = float((((pp[..., 0] * sgn_t) > 0)[su].float().sum().item()) / u_cnt) if u_cnt > 0 else float("nan")
    return total, {
        "total": float(total.item()), "l_sgn": float(l_sgn.item()), "l_logk": float(l_logk.item()), "l_dead": float(l_dead.item()),
        "l_coup": float(l_coup.item()), "l_sprof": float(l_sprof.item()), "l_rhp": float(l_rhp.item()), "l_frozen": float(l_frozen.item()),
        "l_err": float(l_err.item()), "l_infl": float(l_infl.item()), "l_dist": float(l_dist.item()), "l_stuck": float(l_stuck.item()),
        "l_plan": float(l_plan.item()), "unpub_sgn_acc": u_acc,
    }


def _balanced_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    *,
    neg_logit_shift: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    z_f = logits.float()
    if neg_logit_shift is not None:
        z_eff = torch.where(
            target > 0.5,
            z_f,
            z_f + neg_logit_shift.to(device=z_f.device, dtype=torch.float32),
        )
    else:
        z_eff = z_f
    bce = F.binary_cross_entropy_with_logits(z_eff, target, reduction="none")
    w_pos = weight * target
    w_neg = weight * (1.0 - target)
    sp, sn = w_pos.sum(), w_neg.sum()
    has_p, has_n = sp > 1e-8, sn > 1e-8
    lp = torch.where(has_p, (bce * w_pos).sum() / sp.clamp_min(1e-8), torch.zeros_like(sp))
    ln = torch.where(has_n, (bce * w_neg).sum() / sn.clamp_min(1e-8), torch.zeros_like(sn))
    return torch.where(has_p & has_n, 0.5 * (lp + ln), torch.where(has_p, lp, ln))


_G_NULL_REF: float = (1.0 / (1.0 + math.exp(0.5))) ** 2


def _resolve_null_tensor(
    null_logit: Optional[torch.Tensor],
    ref: torch.Tensor,
    *,
    default: float,
) -> torch.Tensor:
    """Broadcast an optional learned null-logit tensor (`()`, `(L,)`, or ND) onto `ref` (detached)."""
    if null_logit is None:
        return ref.new_full((1,) * ref.ndim, float(default), dtype=torch.float32)
    nt = null_logit.detach().to(device=ref.device, dtype=torch.float32)
    if nt.ndim == 0:
        return nt.reshape((1,) * ref.ndim)
    if nt.ndim == 1 and ref.ndim >= 2 and nt.shape[0] == ref.shape[0]:
        return nt.reshape((nt.shape[0],) + (1,) * (ref.ndim - 1))
    while nt.ndim < ref.ndim:
        nt = nt.unsqueeze(-1)
    return nt


def _bg_mass_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    edge_weight: torch.Tensor,
    *,
    red_dim: int,
    recv_weight: Optional[torch.Tensor] = None,
    edge_gate_mode: str = "sigmoid_sq",
    null_logit: Optional[torch.Tensor] = None,
    n_active: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    pos_f = (target > 0.5).float()
    neg_f = 1.0 - pos_f
    has_neg = ((edge_weight * neg_f).sum(dim=red_dim) > 1e-8).float()
    rw = has_neg if recv_weight is None else (recv_weight * has_neg)
    if edge_gate_mode == "softmax_sink":
        z_f = logits.float()
        n_eff = (
            n_active.to(device=z_f.device, dtype=torch.float32).clamp_min(1.0)
            if n_active is not None
            else edge_weight.sum(dim=red_dim, keepdim=True).clamp_min(1.0)
        )
        log_w = torch.log(edge_weight.clamp_min(1e-6))
        null_t = _resolve_null_tensor(null_logit, z_f, default=_SOFTMAX_SINK_INIT_NULL)
        sink_shape = list(z_f.shape)
        sink_shape[red_dim] = 1
        sink = (null_t + torch.log(n_eff)).expand(*sink_shape)
        z_masked = (z_f + log_w).masked_fill(edge_weight <= 1e-8, -1e9)
        w_s = torch.softmax(torch.cat((z_masked, sink), dim=red_dim), dim=red_dim)
        w_edges = w_s.narrow(red_dim, 0, z_f.shape[red_dim]) * (edge_weight > 1e-8).float()
        bg_mass = (w_edges * neg_f).sum(dim=red_dim)
    else:
        g = torch.sigmoid(logits.float()).square() * edge_weight
        g_pos = (g * pos_f).sum(dim=red_dim)
        g_neg = (g * neg_f).sum(dim=red_dim)
        if null_logit is not None:
            g_null: Union[float, torch.Tensor] = torch.sigmoid(
                _resolve_null_tensor(null_logit, logits, default=-0.5).squeeze(red_dim)
            ).square()
        else:
            g_null = _G_NULL_REF
        bg_mass = g_neg / (g_pos + g_neg + g_null + 1e-6)
    den = rw.sum()
    return torch.where(den > 1e-8, (bg_mass * rw).sum() / den.clamp_min(1e-8), torch.zeros_like(den))


def _softmax_sink_margin_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    edge_weight: torch.Tensor,
    *,
    red_dim: int,
    recv_weight: Optional[torch.Tensor] = None,
    null_logit: Optional[torch.Tensor] = None,
    n_active: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scale-invariant per-positive-edge softmax-with-sink margin NLL and disconnected sink NLL.

    Every active positive edge `p` must individually beat the background + sink competition
    `lse_neg_sink = logsumexp(z_bg + log(w_bg), sink)` via `softplus(lse_neg_sink - z_p)`,
    averaged with `edge_weight` over active positives. Reduces identically to `lse_all - z_p`
    for single-positive receivers while preventing one high-logit prior edge from starving
    unpriored true edges on multi-input MIMO plants (`24x10`, `48x20`), and preserves exact
    dual-slot MV (`0.5 + 0.5 == 1.0`) invariance.
    """
    z_f = logits.float()
    active_e = edge_weight > 1e-8
    pos_e = active_e & (target > 0.5)
    neg_e = active_e & (~pos_e)
    pos_w = edge_weight * pos_e.float()
    pos_w_sum = pos_w.sum(dim=red_dim)
    has_pos = pos_w_sum > 1e-8
    has_neg = (edge_weight * neg_e.float()).sum(dim=red_dim) > 1e-8
    valid_r = has_pos | has_neg
    rw = valid_r.float() if recv_weight is None else (recv_weight * valid_r.float())

    n_eff = (
        n_active.to(device=z_f.device, dtype=torch.float32).clamp_min(1.0)
        if n_active is not None
        else edge_weight.sum(dim=red_dim, keepdim=True).clamp_min(1.0)
    )
    log_w = torch.log(edge_weight.clamp_min(1e-6))
    null_t = _resolve_null_tensor(null_logit, z_f, default=_SOFTMAX_SINK_INIT_NULL)
    sink_shape = list(z_f.shape)
    sink_shape[red_dim] = 1
    sink = (null_t + torch.log(n_eff)).expand(*sink_shape)

    z_neg_masked = (z_f + log_w).masked_fill(~neg_e, -1e9)
    lse_neg_sink = torch.logsumexp(torch.cat((z_neg_masked, sink), dim=red_dim), dim=red_dim, keepdim=True)

    pos_loss_each = F.softplus(lse_neg_sink - z_f)
    pos_nll = (pos_loss_each * pos_w).sum(dim=red_dim) / pos_w_sum.clamp_min(1e-8)
    sink_nll = (lse_neg_sink.squeeze(red_dim) - sink.squeeze(red_dim)).clamp_min(0.0)
    nll = torch.where(has_pos, pos_nll, sink_nll)
    den = rw.sum()
    return torch.where(den > 1e-8, (nll * rw).sum() / den.clamp_min(1e-8), torch.zeros_like(den))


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
    edge_gate_mode: str = "sigmoid_sq",
    policy: Optional[M6Policy] = None,
    null_pipe: Optional[torch.Tensor] = None,
    null_c2m: Optional[torch.Tensor] = None,
    null_m2c: Optional[torch.Tensor] = None,
    log_n_margin: bool = False,
    log_n_margin_coef: float = 1.0,
    return_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Training-only balanced BCE + direct background-mass suppression on selective edge logits against `|K_ij| > 0`.

    Optional M.6.3 upgrades (backward-compatible defaults):
      - Learned null parameters: pass `policy=policy` or explicit `null_pipe`/`null_c2m`/`null_m2c`
        (or keys `sel_null_pipe`/`sel_null_c2m`/`sel_null_m2c` in `sel_aux`) so `softmax_sink`
        losses and telemetry use the model's actual learned sink thresholds instead of hardcoded `-2.5`.
      - `log_n_margin=True`: shifts negative/background BCE threshold by `-log(N_active)` AND
        adds scale-invariant `softmax_sink` positive-set NLL (`-log w_pos`) so true edges cleanly
        beat both `z_offmean + log(N)` and `null + log(N)` at `N=48+`.
    """
    z_pipe = sel_aux["sel_logits_pipe"][:, pre:]
    z_c2m = sel_aux["sel_logits_c2m"][:, :, pre:]
    z_m2c = sel_aux["sel_logits_m2c"][:, :, pre:]
    dev = z_pipe.device
    B, T, C, M = keff.shape
    ms_in = int(z_pipe.shape[-1])
    if ms_in == M:
        compact_slots = True
    elif ms_in == 2 * M:
        compact_slots = False
    else:
        raise ValueError(f"Expected sel_logits last dim M={M} or 2*M={2 * M}, got {ms_in}")

    eff_null_pipe = null_pipe if null_pipe is not None else sel_aux.get("sel_null_pipe")
    eff_null_c2m = null_c2m if null_c2m is not None else sel_aux.get("sel_null_c2m")
    eff_null_m2c = null_m2c if null_m2c is not None else sel_aux.get("sel_null_m2c")
    if policy is not None and policy.cfg.selective_graph:
        if eff_null_pipe is None and policy.edge_pipe.pipe_null is not None:
            eff_null_pipe = policy.edge_pipe.pipe_null
        if eff_null_c2m is None and all(blk.null_c2m is not None for blk in policy.blocks):
            eff_null_c2m = torch.stack([blk.null_c2m for blk in policy.blocks], dim=0)  # type: ignore[misc]
        if eff_null_m2c is None:
            m2c_nulls = [blk.null_m2c for blk in policy.blocks if blk.null_m2c is not None]
            if m2c_nulls:
                eff_null_m2c = torch.stack(m2c_nulls, dim=0)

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

    if compact_slots:
        w_slot = mm
        mm_slot = mm
        target_slot = act_phys
        causal_slot = causal_ok
    else:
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
    ws_lay = w_slot.unsqueeze(0).expand(z_c2m.shape[0], B, T, ms_in)
    has_m2c = int(z_m2c.shape[0]) > 0
    if has_m2c:
        t_m2c = t_lay if int(z_m2c.shape[0]) == int(z_c2m.shape[0]) else target_slot.unsqueeze(0).expand_as(z_m2c)
        w_m2c = w_lay if int(z_m2c.shape[0]) == int(z_c2m.shape[0]) else w_edge_slot.unsqueeze(0).expand_as(z_m2c)
    else:
        t_m2c = w_m2c = None

    n_c_act = cm.sum(dim=-1).clamp_min(1.0)[:, :, None, None]          # (B, T, 1, 1)
    n_m_act = w_slot.sum(dim=-1).clamp_min(1.0)[:, :, None, None]      # (B, T, 1, 1)
    n_c_act_lay = n_c_act.unsqueeze(0)                                 # (1, B, T, 1, 1)
    n_m_act_lay = n_m_act.unsqueeze(0)                                 # (1, B, T, 1, 1)

    if log_n_margin:
        log_c_shift = torch.log(n_c_act)
        log_m_shift = torch.log(n_m_act)
        l_pipe = _balanced_bce(z_pipe, target_slot, w_edge_slot, neg_logit_shift=torch.maximum(log_c_shift, log_m_shift))
        l_c2m = _balanced_bce(z_c2m, t_lay, w_lay, neg_logit_shift=log_c_shift.unsqueeze(0))
        l_m2c = (
            _balanced_bce(z_m2c, t_m2c, w_m2c, neg_logit_shift=log_m_shift.unsqueeze(0))
            if has_m2c
            else torch.zeros((), device=dev, dtype=torch.float32)
        )
    else:
        l_pipe = _balanced_bce(z_pipe, target_slot, w_edge_slot)
        l_c2m = _balanced_bce(z_c2m, t_lay, w_lay)
        l_m2c = _balanced_bce(z_m2c, t_m2c, w_m2c) if has_m2c else torch.zeros((), device=dev, dtype=torch.float32)
    bce_loss = (l_pipe + l_c2m + l_m2c) / (3.0 if has_m2c else 2.0)

    n_act_m_pipe = n_m_act if log_n_margin else None
    n_act_c_pipe = n_c_act if log_n_margin else None
    n_act_c_lay = n_c_act_lay if log_n_margin else None
    n_act_m_lay = n_m_act_lay if log_n_margin else None

    bg_pipe = 0.5 * (
        _bg_mass_loss(
            z_pipe, target_slot, w_edge_slot, red_dim=-1,
            edge_gate_mode=edge_gate_mode, null_logit=eff_null_pipe, n_active=n_act_m_pipe,
        )
        + _bg_mass_loss(
            z_pipe, target_slot, m_c2m_slot, red_dim=-2, recv_weight=w_slot,
            edge_gate_mode=edge_gate_mode, null_logit=eff_null_pipe, n_active=n_act_c_pipe,
        )
    )
    bg_c2m = _bg_mass_loss(
        z_c2m, t_lay, m_c2m_lay, red_dim=-2, recv_weight=ws_lay,
        edge_gate_mode=edge_gate_mode, null_logit=eff_null_c2m, n_active=n_act_c_lay,
    )
    bg_m2c = (
        _bg_mass_loss(
            z_m2c, t_m2c, w_m2c, red_dim=-1,
            edge_gate_mode=edge_gate_mode, null_logit=eff_null_m2c, n_active=n_act_m_lay,
        )
        if has_m2c
        else torch.zeros((), device=dev, dtype=torch.float32)
    )
    bg_mass_loss = (bg_pipe + bg_c2m + bg_m2c) / (3.0 if has_m2c else 2.0)

    if log_n_margin and edge_gate_mode == "softmax_sink":
        m_pipe = 0.5 * (
            _softmax_sink_margin_loss(
                z_pipe, target_slot, w_edge_slot, red_dim=-1,
                null_logit=eff_null_pipe, n_active=n_m_act,
            )
            + _softmax_sink_margin_loss(
                z_pipe, target_slot, m_c2m_slot, red_dim=-2, recv_weight=w_slot,
                null_logit=eff_null_pipe, n_active=n_c_act,
            )
        )
        m_c2m = _softmax_sink_margin_loss(
            z_c2m, t_lay, m_c2m_lay, red_dim=-2, recv_weight=ws_lay,
            null_logit=eff_null_c2m, n_active=n_c_act_lay,
        )
        m_m2c = (
            _softmax_sink_margin_loss(
                z_m2c, t_m2c, w_m2c, red_dim=-1,
                null_logit=eff_null_m2c, n_active=n_m_act_lay,
            )
            if has_m2c
            else torch.zeros((), device=dev, dtype=torch.float32)
        )
        margin_nll_loss = (m_pipe + m_c2m + m_m2c) / (3.0 if has_m2c else 2.0)
        total = bce_loss + bg_mass_loss + float(log_n_margin_coef) * margin_nll_loss
    else:
        margin_nll_loss = torch.zeros((), device=dev, dtype=torch.float32)
        total = bce_loss + bg_mass_loss

    with torch.no_grad():
        if edge_gate_mode == "softmax_sink":
            z_f = z_c2m.float()
            n_eff_c = n_c_act_lay if log_n_margin else m_c2m_lay.sum(dim=-2, keepdim=True).clamp_min(1.0)
            log_w_c = torch.log(m_c2m_lay.clamp_min(1e-6))
            null_c_t = _resolve_null_tensor(eff_null_c2m, z_f, default=_SOFTMAX_SINK_INIT_NULL)
            sink_c = (null_c_t + torch.log(n_eff_c)).expand(z_f.shape[0], B, T, 1, ms_in)
            z_m_c = (z_f + log_w_c).masked_fill(m_c2m_lay <= 1e-8, -1e9)
            w_s_c = torch.softmax(torch.cat((z_m_c, sink_c), dim=-2), dim=-2)
            w_edges_c = w_s_c.narrow(-2, 0, C) * (m_c2m_lay > 1e-8).float()
            bg_per_mv = (w_edges_c * (1.0 - t_lay)).sum(dim=-2)
            has_neg_mv = (m_c2m_lay * (1.0 - t_lay)).sum(dim=-2) > 1e-8
            rw_bg = ws_lay * has_neg_mv.float()
            den_bg = rw_bg.sum()
            valid_bg = den_bg > 1e-8
            bg_frac_t = torch.where(
                valid_bg,
                (bg_per_mv * rw_bg).sum() / den_bg.clamp_min(1e-8),
                torch.zeros_like(den_bg),
            )
        else:
            g_c2m = torch.sigmoid(z_c2m.float()).square() * w_edge_slot.unsqueeze(0)
            tot_g = g_c2m.sum()
            has_neg_e = (w_edge_slot * (1.0 - target_slot)).sum() > 1e-8
            valid_bg = has_neg_e & (tot_g > 1e-8)
            bg_frac_t = torch.where(
                valid_bg,
                (g_c2m * (1.0 - target_slot.unsqueeze(0))).sum() / tot_g.clamp_min(1e-8),
                torch.zeros_like(tot_g),
            )
        if not return_metrics:
            return total, {"sel_bg_frac_t": bg_frac_t, "sel_bg_has_t": valid_bg.to(torch.float32)}
        bg_frac = float(bg_frac_t.item()) if bool(valid_bg.item()) else float("nan")
    return total, {
        "sel_bce": float(total.item()),
        "sel_bce_pipe": float(l_pipe.item()),
        "sel_bce_c2m": float(l_c2m.item()),
        "sel_bce_m2c": float(l_m2c.item()),
        "sel_bg_mass": float(bg_mass_loss.item()),
        "sel_margin_nll": float(margin_nll_loss.item()),
        "sel_bg_frac": bg_frac,
    }


__all__ = [
    "BOX_V2_CUBIC", "BOX_V2_LINEAR", "BOX_V2_MAX_DELTA", "CF_M6", "CLEAN_OBS_VERSIONS", "FORBIDDEN_DEPLOY_KEY_FRAGMENTS",
    "LOG_STD_INIT_BIAS", "LOG_STD_MAX", "LOG_STD_MIN",
    "M6AuxPhysicsHeads", "M6Config", "M6ObsTracker", "M6Policy", "M6State", "M6_ARCH_VERSION", "M6_SIZES",
    "MF_M6", "MF_M6_V2", "VALID_ACTION_SPACES", "VALID_EDGE_GATE_MODES", "VALID_EDGE_PIPE_MODES", "VALID_OBS_VERSIONS",
    "CausalTemporalAttn", "CoupledGraphBlock", "GaplessEdgePipeM6",
    "box_v2_to_slew_action", "box_v2_to_y", "_cat_m6_states", "clip_delta_box_to_bounds", "compute_aux_physics_loss",
    "compute_selective_edge_bce_loss", "export_deploy_state_dict",
    "extract_m6_clean_v2_step_features", "extract_m6_step_features", "flip_mv_feat_m6_v2",
    "load_deploy_checkpoint", "m6_model_name", "m6_param_count", "resolve_mv_box_span",
    "resolve_mv_wp_dir_known",
    "save_deploy_checkpoint", "slew_action_to_box_v2", "y_to_box_v2",
]
