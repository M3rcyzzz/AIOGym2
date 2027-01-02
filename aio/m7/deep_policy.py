"""AIO M.7-Deep: Clean-Slate Depth-Rebalanced Pure-Neural Policy (`M7DeepPolicy`).

Composes Swarm O's three verified first-principles architectural upgrades into one clean,
modular, deploy-zero-formula `M6Policy`-compatible pure-neural architecture:
  1. `BiCausalNormEdgePipe` (PR #759): orthonormal `1/sqrt(w)` box + 2-phase Haar dipoles,
     confidence-shrunk streaming cosine normalization, short-lag reverse (`y -> u`, lags `0..4`)
     closed-loop feedback channels, and excitation- + confirmation-gated slow memory retention.
  2. `latent_coord_v2` (PR #757): lightweight `d_ms = d_ch // 4` 2-stage `CascadedMSVelocityEMA`,
     per-block symmetric scale-invariant `TwoHopSharedNeighborBias` (`CV<->CV` & `MV<->MV`),
     mid-depth `MidEdgeRefiner` at `L // 2`, and weight-tied 2-iteration forward-impact
     `TwoIterLatentReadout` with plant-wide max-alarm pooling.
  3. Depth-Rebalanced Geometry + Fast-Path Pruning (Swarm O §4 Upgrade 3a/3b & PR #756):
     - Depth-rebalanced presets (`small ~7M`, `base ~25M`, `medium ~38M`, `lean ~141M`, `deep ~245M`) with
       `head_dim = 64`, `L = 6 / 8 / 10 / 10 / 14`, and `-44%` FP32 GRU & `-32%` KV cache vs `M.6 250M`.
     - Zero-sync compact `Ms = M` fast-path (`compact_ms=True`) bit-close (`< 1e-5`) to `Ms = 2*M`.
     - Structural last-layer CV-tail pruning (`skip_cv_tail=True`): omits dead `blocks[L-1]`
       `m2c` weights (`M1`) and skips redundant last-layer CV SwiGLU FFN identically in `forward_seq`
       and `step`, passing post-spatial-attention `h_cv` cleanly into `TwoIterLatentReadout`.

Constitutional & engineering guarantees:
  - 100% pure dense PyTorch ops; ZERO formulas, ZERO privileged inputs, ZERO aux/critic heads,
    ZERO `.item()` GPU-CPU syncs in hot paths (`aten._local_scalar_dense == 0`).
  - Exact `forward_seq == step` parity (`< 1e-5` FP32) across masks, resets, wraparound, and
    both `compact_ms=False` and `compact_ms=True`.
  - Exact per-MV sign/mirror equivariance (`dual_mv` slot swap + odd action flip `< 1e-5`) and
    exact `S_C x S_M` CV/MV permutation equivariance across arbitrary plant shapes.
  - Subclasses `M6Policy` with identical `forward_seq`/`step` return dicts and `_map`-compatible
    `M7DeepState`, plugging straight into `AIOM6PublicController`, `AIOM6ControlV1Session`
    (`aio.control/v1`), and `CRN-RLOO v2`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from aio.dense_apc import RMSNorm
from aio.m2_net import DEFAULT_LAG_BINS_M2, _swap_mv_slots, resolve_lag_bins
from aio.m6.edge_pipe_v2 import (
    DEFAULT_REV_LAGS,
    VALID_EDGE_PRIOR_MODES,
    _SOFTMAX_SINK_INIT_PRIOR,
    BiCausalEdgePipeState,
    BiCausalNormEdgePipe,
    apply_edge_prior_logit,
    build_haar_lag_basis,
)
from aio.m6.latent_coord_v2 import (
    CascadedMSState,
    CascadedMSVelocityEMA,
    MidEdgeRefiner,
    TwoHopSharedNeighborBias,
    TwoIterLatentReadout,
)
from aio.m6.model import (
    BOX_V2_CUBIC,
    BOX_V2_LINEAR,
    BOX_V2_MAX_DELTA,
    CF_M6,
    CLEAN_OBS_VERSIONS,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    LOG_STD_INIT_BIAS,
    LOG_STD_MAX,
    LOG_STD_MIN,
    MF_M6,
    MF_M6_V2,
    VALID_ACTION_SPACES,
    VALID_EDGE_GATE_MODES,
    VALID_OBS_VERSIONS,
    CausalTemporalAttn,
    M6Policy,
    _assert_clean_m6_state_dict,
    _compile_m6_callable,
    _configure_m6_dynamo,
    _deepcopy_strip_compiled,
    _expand_m6_dual_slots,
    _resolve_n_kv_heads,
    y_to_box_v2,
)

from aio.m7.edge_kernels import (
    c2m_bipartite_msg,
    dual_bipartite_msg,
    sel_logits_dual,
    sel_logits_single,
)

M7_DEEP_ARCH_VERSION: str = "aio.m7.deep_policy/1.0"
_SOFTMAX_SINK_INIT_NULL: float = -2.5


def _unit_rms_edge(e_cm: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Shared weight-free unit-RMS normalization of `e_cm` reused across graph blocks sharing `e_cm`.

    Uses fused `F.rms_norm` when available so autograd never materializes or retains a multi-GB
    FP32 copy of `e_cm` across all graph blocks on wide-square plants.
    """
    if hasattr(F, "rms_norm"):
        return F.rms_norm(e_cm, (int(e_cm.shape[-1]),), None, eps)
    ef = e_cm.float()
    return (ef * torch.rsqrt(ef.square().mean(dim=-1, keepdim=True) + eps)).to(e_cm.dtype)

# Depth-rebalanced presets: (d_ch, d_edge, n_layers, n_heads, d_ff), all with head_dim = 64.
# Exact default (`clean_v2`, `selective_graph=True`, `skip_cv_tail=True`) param counts:
#   small  ->   6.96M  (d=256,  de=96,  L=6,  H=4,  H_kv=2, dff=576,  n_temp=3)
#   base   ->  25.02M  (d=448,  de=128, L=8,  H=7,  H_kv=1, dff=1088, n_temp=4)
#   medium ->  37.97M  (d=512,  de=128, L=10, H=8,  H_kv=2, dff=1152, n_temp=5)
#   lean   -> 140.84M  (d=1024, de=256, L=10, H=16, H_kv=4, dff=2048, n_temp=5)
#   deep   -> 245.39M  (d=1152, de=256, L=14, H=18, H_kv=3, dff=2432, n_temp=7)
M7_DEEP_SIZES: dict[str, tuple[int, int, int, int, int]] = {
    "small": (256, 96, 6, 4, 576),
    "base": (448, 128, 8, 7, 1088),
    "medium": (512, 128, 10, 8, 1152),
    "lean": (1024, 256, 10, 16, 2048),
    "deep": (1152, 256, 14, 18, 2432),
}


def _default_deep_d_ff(d_ch: int) -> int:
    return max(64, ((int(round(2.125 * d_ch)) + 32) // 64) * 64)


@dataclass(frozen=True)
class M7DeepConfig:
    """Validated configuration for clean-slate `M7DeepPolicy` (duck-type compatible with `M6Config`)."""

    size: str = "deep"
    d_ch: int = 0
    d_edge: int = 0
    n_layers: int = 0
    n_heads: int = 0
    d_ff: int = 0
    k_per_bin: int = 4
    k_rev: int = 2
    k_pipe: int = 8
    max_lag: int = 128
    haar_min_width: int = 4
    rev_lags: tuple[int, ...] = DEFAULT_REV_LAGS
    fast_gamma: float = 0.88
    slow_gamma: float = 0.985
    use_nominal_slew: bool = True
    use_temporal: bool = True
    temp_window: int = 128
    selective_graph: bool = True
    obs_version: str = "clean_v2"
    action_space: str = "box_v2"
    edge_gate_mode: str = "softmax_sink"
    edge_prior_mode: str = "soft_or"
    phys_log_n: bool = True
    skip_cv_tail: bool = True
    use_cascaded_ms: bool = True
    use_two_hop: bool = True
    use_mid_refiner: bool = True
    use_latent_readout: bool = True
    n_readout_iters: int = 2
    box_v2_linear: float = BOX_V2_LINEAR
    box_v2_cubic: Optional[float] = None
    single_slot_mv: bool = False

    def __post_init__(self) -> None:
        if self.size in M7_DEEP_SIZES:
            sd, sde, sl, sh, sff = M7_DEEP_SIZES[self.size]
        elif self.d_ch > 0 and self.d_edge > 0 and self.n_layers > 0 and self.n_heads > 0:
            sd, sde, sl, sh = self.d_ch, self.d_edge, self.n_layers, self.n_heads
            sff = self.d_ff if self.d_ff > 0 else _default_deep_d_ff(sd)
        else:
            raise ValueError(
                f"Unknown M7Deep size={self.size!r}; expected one of {tuple(M7_DEEP_SIZES)} or explicit dims"
            )
        d_ch = int(self.d_ch or sd)
        d_edge = int(self.d_edge or sde)
        n_layers = int(self.n_layers or sl)
        n_heads = int(self.n_heads or sh)
        d_ff = int(self.d_ff or sff)

        if d_ch % n_heads != 0:
            raise ValueError(f"d_ch={d_ch} must be divisible by n_heads={n_heads}")
        if (d_ch // n_heads) % 2 != 0:
            raise ValueError(f"head_dim={d_ch // n_heads} must be even for 1D RoPE")
        if d_edge < 2:
            raise ValueError(f"d_edge must be >= 2 for BiCausalNormEdgePipe [odd, even] split, got {d_edge}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")

        obs_v = str(self.obs_version).strip()
        if obs_v not in VALID_OBS_VERSIONS:
            raise ValueError(f"Unsupported obs_version={self.obs_version!r}; expected one of {VALID_OBS_VERSIONS}")
        act_s = str(self.action_space).strip()
        if act_s not in VALID_ACTION_SPACES:
            raise ValueError(f"Unsupported action_space={self.action_space!r}; expected one of {VALID_ACTION_SPACES}")
        eg_m = str(self.edge_gate_mode).strip()
        if eg_m not in VALID_EDGE_GATE_MODES:
            raise ValueError(
                f"Unsupported edge_gate_mode={self.edge_gate_mode!r}; expected one of {VALID_EDGE_GATE_MODES}"
            )
        ep_pr = str(self.edge_prior_mode).strip()
        if ep_pr not in VALID_EDGE_PRIOR_MODES:
            raise ValueError(
                f"Unsupported edge_prior_mode={self.edge_prior_mode!r}; expected one of {VALID_EDGE_PRIOR_MODES}"
            )

        b_lin = float(self.box_v2_linear)
        if not (math.isfinite(b_lin) and b_lin > 0.0):
            raise ValueError(f"Invalid box_v2_linear={b_lin}")
        if b_lin > BOX_V2_MAX_DELTA + 1e-9:
            raise ValueError(
                f"box_v2_linear ({b_lin:.4f}) exceeds BOX_V2_MAX_DELTA ({BOX_V2_MAX_DELTA})"
            )
        if self.box_v2_cubic is None:
            b_cub = BOX_V2_CUBIC if b_lin == BOX_V2_LINEAR else max(0.0, float(BOX_V2_MAX_DELTA - b_lin))
        else:
            b_cub = float(self.box_v2_cubic)
        if not (math.isfinite(b_cub) and b_cub >= 0.0):
            raise ValueError(f"Invalid box_v2 coeffs: linear={b_lin}, cubic={b_cub}")
        if b_lin + b_cub > BOX_V2_MAX_DELTA + 1e-9:
            raise ValueError(
                f"box_v2_linear + box_v2_cubic ({b_lin + b_cub:.4f}) exceeds BOX_V2_MAX_DELTA ({BOX_V2_MAX_DELTA})"
            )

        rev_clean = tuple(sorted({int(l) for l in self.rev_lags}))
        if not rev_clean or rev_clean[0] < 0:
            raise ValueError(f"rev_lags must be non-empty non-negative ints, got {self.rev_lags!r}")

        for k, v in (
            ("d_ch", d_ch),
            ("d_edge", d_edge),
            ("n_layers", n_layers),
            ("n_heads", n_heads),
            ("d_ff", d_ff),
            ("k_per_bin", max(1, int(self.k_per_bin))),
            ("k_rev", max(1, int(self.k_rev))),
            ("k_pipe", max(1, int(self.k_pipe))),
            ("max_lag", max(1, int(self.max_lag))),
            ("haar_min_width", max(2, int(self.haar_min_width))),
            ("temp_window", max(1, int(self.temp_window))),
            ("n_readout_iters", max(1, int(self.n_readout_iters))),
        ):
            object.__setattr__(self, k, v)
        object.__setattr__(self, "rev_lags", rev_clean)
        object.__setattr__(self, "fast_gamma", float(self.fast_gamma))
        object.__setattr__(self, "slow_gamma", float(self.slow_gamma))
        object.__setattr__(self, "use_nominal_slew", bool(self.use_nominal_slew))
        object.__setattr__(self, "use_temporal", bool(self.use_temporal))
        object.__setattr__(self, "selective_graph", bool(self.selective_graph))
        object.__setattr__(self, "obs_version", obs_v)
        object.__setattr__(self, "action_space", act_s)
        object.__setattr__(self, "edge_gate_mode", eg_m)
        object.__setattr__(self, "edge_prior_mode", ep_pr)
        object.__setattr__(self, "phys_log_n", bool(self.phys_log_n))
        object.__setattr__(self, "skip_cv_tail", bool(self.skip_cv_tail))
        object.__setattr__(self, "use_cascaded_ms", bool(self.use_cascaded_ms))
        object.__setattr__(self, "use_two_hop", bool(self.use_two_hop))
        object.__setattr__(self, "use_mid_refiner", bool(self.use_mid_refiner))
        object.__setattr__(self, "use_latent_readout", bool(self.use_latent_readout))
        object.__setattr__(self, "box_v2_linear", b_lin)
        object.__setattr__(self, "box_v2_cubic", b_cub)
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

    @property
    def mid_layer_idx(self) -> int:
        return self.n_layers // 2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rev_lags"] = list(self.rev_lags)
        return d

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "M7DeepConfig":
        p = str(preset).strip()
        if p not in M7_DEEP_SIZES:
            raise ValueError(f"Unknown M7Deep preset={preset!r}; expected one of {tuple(M7_DEEP_SIZES)}")
        kw = dict(overrides)
        kw.pop("size", None)
        return cls(size=p, **kw)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M7DeepConfig":
        valid = cls.__dataclass_fields__.keys()
        kw = {k: data[k] for k in valid if k in data}
        if "edge_prior_mode" not in kw:
            kw["edge_prior_mode"] = "additive"
        if "rev_lags" in kw and kw["rev_lags"] is not None:
            kw["rev_lags"] = tuple(int(x) for x in kw["rev_lags"])
        return cls(**kw)


# ==============================================================================
# 1. Unified Recurrent State (`M7DeepState`) — Drop-In `M6Policy._map` Compatible
# ==============================================================================
@dataclass
class M7DeepState:
    """Recurrent state for `M7DeepPolicy` (zero `.item()` syncs, compatible with `M6Policy` state ops)."""

    gru_h: torch.Tensor                        # (B, C + Ms, d_ch) float32
    prev_h: torch.Tensor                       # (B, C + Ms, d_ch) float32
    ms_state: Optional[CascadedMSState]        # (B, C + Ms, d_ms) float32
    edge_state: BiCausalEdgePipeState          # BiCausalNormEdgePipe EMAs + lag rings
    has_prev: torch.Tensor                     # (B,) bool
    step_count: int = 0
    t_k_ring: Optional[torch.Tensor] = None    # (B, n_temp, N, H_kv, W, dh) layer-major transposed
    t_v_ring: Optional[torch.Tensor] = None    # (B, n_temp, N, H_kv, W, dh) layer-major transposed
    t_filled: Optional[torch.Tensor] = None    # (B,) long in [0, W]
    t_ptr: int = 0
    t_all_full: bool = False
    t_min_filled: int = 0
    t_max_filled: int = 0

    @property
    def ms_slots(self) -> int:
        return int(self.edge_state.k_mv_ring.shape[1])

    def _map(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        has_prev: Optional[torch.Tensor] = None,
        *,
        kv_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        ms_fn: Optional[Callable[[CascadedMSState], CascadedMSState]] = None,
        bicausal_fn: Optional[Callable[[BiCausalEdgePipeState], BiCausalEdgePipeState]] = None,
        t_all_full: Optional[bool] = None,
        t_min_filled: Optional[int] = None,
        t_max_filled: Optional[int] = None,
        **_: Any,
    ) -> "M7DeepState":
        f_kv = fn if kv_fn is None else kv_fn
        if self.ms_state is None:
            ms_n = None
        elif ms_fn is not None:
            ms_n = ms_fn(self.ms_state)
        else:
            ms_n = CascadedMSState(e1=fn(self.ms_state.e1), e2=fn(self.ms_state.e2))
        edge_n = bicausal_fn(self.edge_state) if bicausal_fn is not None else self.edge_state._map(fn)
        return M7DeepState(
            gru_h=fn(self.gru_h),
            prev_h=fn(self.prev_h),
            ms_state=ms_n,
            edge_state=edge_n,
            has_prev=fn(self.has_prev) if has_prev is None else has_prev,
            step_count=self.step_count,
            t_k_ring=f_kv(self.t_k_ring) if self.t_k_ring is not None else None,
            t_v_ring=f_kv(self.t_v_ring) if self.t_v_ring is not None else None,
            t_filled=fn(self.t_filled) if self.t_filled is not None else None,
            t_ptr=self.t_ptr,
            t_all_full=self.t_all_full if t_all_full is None else bool(t_all_full),
            t_min_filled=self.t_min_filled if t_min_filled is None else int(t_min_filled),
            t_max_filled=self.t_max_filled if t_max_filled is None else int(t_max_filled),
        )

    def detach(self) -> "M7DeepState":
        return self._map(lambda t: t.detach())

    def clone_expand(self, repeats: int) -> "M7DeepState":
        k_i = int(repeats)
        return self._map(
            lambda t: t.repeat_interleave(k_i, dim=0).contiguous(),
            kv_fn=lambda t: t.transpose(0, 1).repeat_interleave(k_i, dim=1).contiguous().transpose(0, 1),
        )

    def select(self, idx: torch.Tensor) -> "M7DeepState":
        i = idx.to(device=self.gru_h.device, dtype=torch.long)
        return self._map(
            lambda t: t[i].contiguous(),
            kv_fn=lambda t: t.transpose(0, 1).index_select(1, i).contiguous().transpose(0, 1),
        )

    def reset_rows(self, mask: torch.Tensor) -> "M7DeepState":
        rm = mask.to(device=self.gru_h.device, dtype=torch.bool).reshape(-1)
        rm_kv = rm.reshape(1, -1, 1, 1, 1, 1)
        return self._map(
            lambda t: torch.where(rm.reshape(-1, *([1] * (t.ndim - 1))), torch.zeros_like(t), t),
            has_prev=self.has_prev & (~rm),
            kv_fn=lambda t: torch.where(rm_kv, torch.zeros_like(t.transpose(0, 1)), t.transpose(0, 1)).transpose(0, 1),
            t_all_full=False,
            t_min_filled=0,
        )

    def clear_short_term_context(self, *, keep_plant_memory: bool = True) -> "M7DeepState":
        ms_z = (
            CascadedMSState(e1=torch.zeros_like(self.ms_state.e1), e2=torch.zeros_like(self.ms_state.e2))
            if self.ms_state is not None
            else None
        )
        return M7DeepState(
            gru_h=torch.zeros_like(self.gru_h),
            prev_h=torch.zeros_like(self.prev_h),
            ms_state=ms_z,
            edge_state=self.edge_state.clear_short_term_context(keep_plant_memory=keep_plant_memory),
            has_prev=torch.zeros_like(self.has_prev),
            step_count=0,
            t_k_ring=torch.zeros_like(self.t_k_ring.transpose(0, 1)).transpose(0, 1) if self.t_k_ring is not None else None,
            t_v_ring=torch.zeros_like(self.t_v_ring.transpose(0, 1)).transpose(0, 1) if self.t_v_ring is not None else None,
            t_filled=torch.zeros_like(self.t_filled) if self.t_filled is not None else None,
            t_ptr=0,
            t_all_full=False,
            t_min_filled=0,
            t_max_filled=0,
        )


def cat_m7_deep_states(sts: Sequence[M7DeepState]) -> M7DeepState:
    """Concatenate a sequence of `M7DeepState` chunks along the batch dimension `dim=0`."""
    if not sts:
        raise ValueError("cat_m7_deep_states requires at least one state")
    s0 = sts[0]
    has_kv = s0.t_k_ring is not None
    has_ms = s0.ms_state is not None

    def _cat_es(attr: str) -> torch.Tensor:
        return torch.cat([getattr(s.edge_state, attr) for s in sts], dim=0)

    es0 = s0.edge_state
    edge_cat = BiCausalEdgePipeState(
        fwd_num_f=_cat_es("fwd_num_f"),
        fwd_sq_f=_cat_es("fwd_sq_f"),
        fwd_sk_f=_cat_es("fwd_sk_f"),
        fwd_w_f=_cat_es("fwd_w_f"),
        fwd_num_s=_cat_es("fwd_num_s"),
        fwd_sq_s=_cat_es("fwd_sq_s"),
        fwd_sk_s=_cat_es("fwd_sk_s"),
        fwd_w_s=_cat_es("fwd_w_s"),
        rev_num_f=_cat_es("rev_num_f"),
        rev_sq_f=_cat_es("rev_sq_f"),
        rev_sk_f=_cat_es("rev_sk_f"),
        rev_w_f=_cat_es("rev_w_f"),
        rev_num_s=_cat_es("rev_num_s"),
        rev_sq_s=_cat_es("rev_sq_s"),
        rev_sk_s=_cat_es("rev_sk_s"),
        rev_w_s=_cat_es("rev_w_s"),
        k_mv_ring=_cat_es("k_mv_ring"),
        pipe_ring=_cat_es("pipe_ring"),
        exc_ring=_cat_es("exc_ring"),
        k_cv_ring=_cat_es("k_cv_ring"),
        ptr=es0.ptr,
        filled=es0.filled,
        rev_ptr=es0.rev_ptr,
        rev_filled=es0.rev_filled,
    )
    ms_cat = (
        CascadedMSState(
            e1=torch.cat([s.ms_state.e1 for s in sts if s.ms_state is not None], dim=0),
            e2=torch.cat([s.ms_state.e2 for s in sts if s.ms_state is not None], dim=0),
        )
        if has_ms
        else None
    )
    return M7DeepState(
        gru_h=torch.cat([s.gru_h for s in sts], dim=0),
        prev_h=torch.cat([s.prev_h for s in sts], dim=0),
        ms_state=ms_cat,
        edge_state=edge_cat,
        has_prev=torch.cat([s.has_prev for s in sts], dim=0),
        step_count=s0.step_count,
        t_k_ring=(
            torch.cat([s.t_k_ring.transpose(0, 1) for s in sts if s.t_k_ring is not None], dim=1).transpose(0, 1)
            if has_kv
            else None
        ),
        t_v_ring=(
            torch.cat([s.t_v_ring.transpose(0, 1) for s in sts if s.t_v_ring is not None], dim=1).transpose(0, 1)
            if has_kv
            else None
        ),
        t_filled=(
            torch.cat([s.t_filled for s in sts if s.t_filled is not None], dim=0)
            if s0.t_filled is not None
            else None
        ),
        t_ptr=s0.t_ptr,
        t_all_full=all(s.t_all_full for s in sts) if has_kv else False,
        t_min_filled=min(s.t_min_filled for s in sts) if has_kv else 0,
        t_max_filled=max(s.t_max_filled for s in sts) if has_kv else 0,
    )


# ==============================================================================
# 2. Depth-Rebalanced Coupled Graph Block w/ 2-Hop Shared-Neighbor Bias
# ==============================================================================
class DeepCoupledGraphBlock(nn.Module):
    """Interleaved 1D-RoPE GQA Temporal Attn + 2-Hop Edge-Biased Coupled Graph Attn + SwiGLU.

    Upgrades `CoupledGraphBlock` with:
      - `TwoHopSharedNeighborBias` populating the `(C, C)` and `(Ms, Ms)` attention bias quadrants
        (instead of hardcoded zeros), enabling direct 2-hop MV<->MV and CV<->CV decoupling.
      - Optional structural `has_cv_tail=False` on the final block `blocks[L-1]`, omitting dead
        `m2c` weights (`M1`) and skipping redundant last-layer CV SwiGLU FFN identically in
        `forward_seq` and `step` while returning post-spatial-attention `x_cv` for `TwoIterLatentReadout`.
    """

    def __init__(
        self,
        d_ch: int,
        d_edge: int,
        n_heads: int,
        d_ff: int,
        *,
        n_layers: int = 1,
        use_temporal: bool = False,
        temp_window: int = 128,
        selective_graph: bool = True,
        edge_gate_mode: str = "softmax_sink",
        edge_prior_mode: str = "soft_or",
        use_two_hop: bool = True,
        has_cv_tail: bool = True,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.d_edge = int(d_edge)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_ch // self.n_heads
        self.selective_graph = bool(selective_graph)
        self.edge_gate_mode = str(edge_gate_mode)
        self.edge_prior_mode = str(edge_prior_mode)
        self.has_cv_tail = bool(has_cv_tail)
        res_scale = 1.0 / math.sqrt(2.0 * max(1, int(n_layers)))

        self.temp_attn: Optional[CausalTemporalAttn] = (
            CausalTemporalAttn(self.d_ch, self.n_heads, window=temp_window, n_layers=n_layers)
            if use_temporal
            else None
        )
        self.two_hop: Optional[TwoHopSharedNeighborBias] = (
            TwoHopSharedNeighborBias(self.d_edge, self.n_heads) if use_two_hop else None
        )

        self.norm_attn = RMSNorm(self.d_ch)
        self.norm_edge = RMSNorm(self.d_edge)
        self.qkv_proj = nn.Linear(self.d_ch, 3 * self.d_ch, bias=False)
        self.out_proj = nn.Linear(self.d_ch, self.d_ch, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # When `selective_graph=True`, `attn_sink` (`attn_sink_bias + log(n_phys)`) already provides exact
        # O(N) scale invariance; applying `log_n_alpha` query amplification on top fights the sink and
        # breaks N=1..48 loop-count invariance by inflating random cross-loop q*k noise at N=48.
        self.log_n_alpha: Optional[nn.Parameter] = (
            None if self.selective_graph else nn.Parameter(torch.full((self.n_heads,), 0.2))
        )
        self.edge_to_bias_c2m = nn.Linear(self.d_edge, self.n_heads, bias=False)
        self.edge_to_bias_m2c = nn.Linear(self.d_edge, self.n_heads, bias=False)
        nn.init.normal_(self.edge_to_bias_c2m.weight, std=0.01)
        nn.init.normal_(self.edge_to_bias_m2c.weight, std=0.01)
        self.prior_bias_c2m = nn.Parameter(torch.full((self.n_heads,), 0.5))
        self.prior_bias_m2c = nn.Parameter(torch.full((self.n_heads,), 0.5))

        self.norm_bi = RMSNorm(self.d_ch)
        self.v_cv_proj = nn.Linear(self.d_ch, self.d_edge, bias=False)
        self.msg_c2m_out = nn.Linear(self.d_edge, self.d_ch, bias=False)
        nn.init.normal_(self.msg_c2m_out.weight, std=0.02 * res_scale)
        if self.has_cv_tail:
            self.v_mv_proj: Optional[nn.Linear] = nn.Linear(self.d_ch, self.d_edge, bias=False)
            self.msg_m2c_out: Optional[nn.Linear] = nn.Linear(self.d_edge, self.d_ch, bias=False)
            nn.init.normal_(self.msg_m2c_out.weight, std=0.02 * res_scale)
        else:
            self.v_mv_proj = None
            self.msg_m2c_out = None

        self.norm_ffn = RMSNorm(self.d_ch)
        self.ffn_gate_up = nn.Linear(self.d_ch, 2 * int(d_ff), bias=False)
        self.ffn_down = nn.Linear(int(d_ff), self.d_ch, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(res_scale)
            self.ffn_down.weight.mul_(res_scale)

        if self.selective_graph:
            null_init = _SOFTMAX_SINK_INIT_NULL if self.edge_gate_mode == "softmax_sink" else -0.5
            use_soft_or = self.edge_gate_mode == "softmax_sink" and self.edge_prior_mode == "soft_or"
            prior_init = _SOFTMAX_SINK_INIT_PRIOR if use_soft_or else 5.5
            self.sel_c2m: Optional[nn.Linear] = nn.Linear(self.d_edge, 1, bias=True)
            nn.init.normal_(self.sel_c2m.weight, std=0.02)
            nn.init.constant_(self.sel_c2m.bias, -3.5)
            self.sel_prior_c2m: Optional[nn.Parameter] = nn.Parameter(torch.full((), prior_init, dtype=torch.float32))
            self.null_c2m: Optional[nn.Parameter] = nn.Parameter(torch.full((), null_init, dtype=torch.float32))
            if self.has_cv_tail:
                self.sel_m2c: Optional[nn.Linear] = nn.Linear(self.d_edge, 1, bias=True)
                nn.init.normal_(self.sel_m2c.weight, std=0.02)
                nn.init.constant_(self.sel_m2c.bias, -3.5)
                self.sel_prior_m2c: Optional[nn.Parameter] = nn.Parameter(torch.full((), prior_init, dtype=torch.float32))
                self.null_m2c: Optional[nn.Parameter] = nn.Parameter(torch.full((), null_init, dtype=torch.float32))
            else:
                self.sel_m2c = None
                self.sel_prior_m2c = None
                self.null_m2c = None
            self.attn_sink_k: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.n_heads, self.head_dim))
            nn.init.normal_(self.attn_sink_k, std=0.02)
            self.attn_sink_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.n_heads))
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

    def __deepcopy__(self, memo: dict[int, Any]) -> "DeepCoupledGraphBlock":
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
                sel_target = (
                    self._spatial_and_ffn_seq_sel_full if self.has_cv_tail else self._spatial_and_ffn_seq_sel_mv
                )
                self._compiled_fns["seq_spatial_sel"] = _compile_m6_callable(
                    sel_target, mode=seq_mode, dynamic=dynamic, backend=backend
                )
        if step:
            self._compiled_fns["step_spatial_base"] = _compile_m6_callable(
                self._spatial_and_ffn_step_base, mode=step_mode, dynamic=dynamic, backend=backend
            )

    def _spatial_and_ffn_step_base(
        self,
        x: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        on: torch.Tensor,
        key_log_mask: torch.Tensor,
        inv_ncv: torch.Tensor,
        inv_nmv: torch.Tensor,
        log_n: torch.Tensor,
    ) -> torch.Tensor:
        out = self._spatial_and_ffn(
            x, e_cm, has_prior_slot, cv_mask, mm_slot, w_slot, on,
            key_log_mask, inv_ncv, inv_nmv, log_n, return_sel_logits=False, e_is_unit=True,
        )
        assert isinstance(out, torch.Tensor)
        return out

    def _spatial_and_ffn_seq_base(
        self,
        x_bt: torch.Tensor,
        e_unit: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        on_bt: torch.Tensor,
        key_log_mask: torch.Tensor,
        inv_ncv: torch.Tensor,
        inv_nmv: torch.Tensor,
        log_n: torch.Tensor,
    ) -> torch.Tensor:
        out = self._spatial_and_ffn(
            x_bt, e_unit, has_prior_slot, cv_mask, mm_slot, w_slot,
            on_bt, key_log_mask, inv_ncv, inv_nmv, log_n, return_sel_logits=False, e_is_unit=True,
        )
        assert isinstance(out, torch.Tensor)
        return out

    def _spatial_and_ffn_seq_sel_full(
        self,
        x_bt: torch.Tensor,
        e_unit: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        on_bt: torch.Tensor,
        key_log_mask: torch.Tensor,
        inv_ncv: torch.Tensor,
        inv_nmv: torch.Tensor,
        log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = self._spatial_and_ffn(
            x_bt, e_unit, has_prior_slot, cv_mask, mm_slot, w_slot,
            on_bt, key_log_mask, inv_ncv, inv_nmv, log_n, return_sel_logits=True, e_is_unit=True,
        )
        assert isinstance(res, tuple) and res[1] is not None and res[2] is not None
        return res[0], res[1], res[2]

    def _spatial_and_ffn_seq_sel_mv(
        self,
        x_bt: torch.Tensor,
        e_unit: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        on_bt: torch.Tensor,
        key_log_mask: torch.Tensor,
        inv_ncv: torch.Tensor,
        inv_nmv: torch.Tensor,
        log_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res = self._spatial_and_ffn(
            x_bt, e_unit, has_prior_slot, cv_mask, mm_slot, w_slot,
            on_bt, key_log_mask, inv_ncv, inv_nmv, log_n, return_sel_logits=True, e_is_unit=True,
        )
        assert isinstance(res, tuple) and res[1] is not None
        return res[0], res[1]

    def _spatial_and_ffn(
        self,
        x: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        on: torch.Tensor,
        key_log_mask: torch.Tensor,
        inv_ncv: torch.Tensor,
        inv_nmv: torch.Tensor,
        log_n: torch.Tensor,
        *,
        return_sel_logits: bool = False,
        e_is_unit: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
        N_bt, C, Ms, _ = e_cm.shape
        N, H, dh = C + Ms, self.n_heads, self.head_dim
        dt = e_cm.dtype

        qkv = self.qkv_proj(self.norm_attn(x)).reshape(N_bt, N, 3, H, dh)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        if self.log_n_alpha is not None:
            q_scale = (1.0 + F.softplus(self.log_n_alpha.float())[None, :, None, None] * log_n[:, None, None, None]).to(
                q.dtype
            )
            q, k = self.q_norm(q) * q_scale, self.k_norm(k)
        else:
            q, k = self.q_norm(q), self.k_norm(k)

        e_unit = e_cm if e_is_unit else _unit_rms_edge(e_cm, self.norm_edge.eps)
        w_ne = self.norm_edge.weight.to(dt)
        hp = has_prior_slot.to(dt)
        if self.two_hop is not None:
            w_2h = self.two_hop.norm_edge.weight.to(dt)
            r_th = self.two_hop.rank
            w_edge_4in1 = torch.cat(
                (
                    self.edge_to_bias_c2m.weight.to(dt) * w_ne,
                    self.edge_to_bias_m2c.weight.to(dt) * w_ne,
                    self.two_hop.proj_mv.weight.to(dt) * w_2h,
                    self.two_hop.proj_cv.weight.to(dt) * w_2h,
                ),
                dim=0,
            )
            p_c2m, p_m2c, p_zmv, p_zcv = F.linear(e_unit, w_edge_4in1).split((H, H, r_th, r_th), dim=-1)
            b_c2m = p_c2m.permute(0, 3, 1, 2) + self.prior_bias_c2m.to(dt)[None, :, None, None] * hp[:, None, :, :]
            b_m2c = (
                p_m2c.permute(0, 3, 2, 1)
                + self.prior_bias_m2c.to(dt)[None, :, None, None] * hp.transpose(1, 2)[:, None, :, :]
            )
            th = self.two_hop.forward_from_proj(
                p_zmv, p_zcv, cv_mask, mm_slot, mv_weight=w_slot, out_dtype=dt, heads_first=True
            )
            b_cc, b_mm = th.b_cc, th.b_mm
        else:
            w_edge_2in1 = torch.cat(
                (
                    self.edge_to_bias_c2m.weight.to(dt) * w_ne,
                    self.edge_to_bias_m2c.weight.to(dt) * w_ne,
                ),
                dim=0,
            )
            p_c2m, p_m2c = F.linear(e_unit, w_edge_2in1).split((H, H), dim=-1)
            b_c2m = p_c2m.permute(0, 3, 1, 2) + self.prior_bias_c2m.to(dt)[None, :, None, None] * hp[:, None, :, :]
            b_m2c = (
                p_m2c.permute(0, 3, 2, 1)
                + self.prior_bias_m2c.to(dt)[None, :, None, None] * hp.transpose(1, 2)[:, None, :, :]
            )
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
            sink_bias = (
                (self.attn_sink_bias.float()[None, :] + log_n_phys[:, None])
                .to(attn_bias.dtype)[:, :, None, None]
                .expand(N_bt, H, N, 1)
            )
            attn_bias = torch.cat((attn_bias, sink_bias), dim=-1)

        x = (
            x
            + self.out_proj(
                F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
                .transpose(1, 2)
                .reshape(N_bt, N, self.d_ch)
            )
            * on[..., None]
        )

        z_c2m: Optional[torch.Tensor] = None
        z_m2c: Optional[torch.Tensor] = None

        if not self.has_cv_tail:
            # Pruned last-layer tail: compute c2m + MV SwiGLU FFN only; pass post-spatial-attn x_cv cleanly.
            xb_cv = self.norm_bi(x[:, :C])
            if self.selective_graph:
                assert self.sel_c2m is not None and self.sel_c2m.bias is not None
                assert self.sel_prior_c2m is not None and self.null_c2m is not None
                with torch.amp.autocast(device_type=e_unit.device.type, enabled=False):
                    w_ne_f = self.norm_edge.weight.float()
                    w_sel_c = self.sel_c2m.weight.float().squeeze(0) * w_ne_f
                    hp_f = hp.float()
                    edge_m_f = (cv_mask.float() > 0.5).float()[..., :, None] * (mm_slot.float() > 0.5).float()[
                        ..., None, :
                    ]
                    zc_raw = sel_logits_single(e_unit, w_sel_c, self.sel_c2m.bias.float())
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
                v_cv = self.v_cv_proj(xb_cv) * cv_mask[..., None]
                msg_c2m = c2m_bipartite_msg(e_unit, w_c2m.to(dt), v_cv) * w_ne
            else:
                en = e_unit * w_ne
                msg_c2m = torch.einsum("ncmd,ncd->nmd", en, self.v_cv_proj(xb_cv) * cv_mask[..., None]) * inv_ncv
            x_mv = x[:, C:] + self.msg_c2m_out(msg_c2m) * mm_slot[..., None]
            gate, up = self.ffn_gate_up(self.norm_ffn(x_mv)).chunk(2, dim=-1)
            x_mv = x_mv + self.ffn_down(F.silu(gate) * up) * mm_slot[..., None]
            x_out = torch.cat((x[:, :C], x_mv), dim=1)
            if return_sel_logits:
                return x_out, z_c2m, None
            return x_out

        assert self.v_mv_proj is not None and self.msg_m2c_out is not None
        xb = self.norm_bi(x)
        if self.selective_graph:
            assert self.sel_c2m is not None and self.sel_m2c is not None
            assert self.sel_c2m.bias is not None and self.sel_m2c.bias is not None
            assert self.sel_prior_c2m is not None and self.sel_prior_m2c is not None
            assert self.null_c2m is not None and self.null_m2c is not None
            with torch.amp.autocast(device_type=e_unit.device.type, enabled=False):
                w_ne_f = self.norm_edge.weight.float()
                w_sel_c = self.sel_c2m.weight.float().squeeze(0) * w_ne_f
                w_sel_m = self.sel_m2c.weight.float().squeeze(0) * w_ne_f
                hp_f = hp.float()
                edge_m_f = (cv_mask.float() > 0.5).float()[..., :, None] * (mm_slot.float() > 0.5).float()[..., None, :]
                ws_f = w_slot.float()

                zc_raw, zm_raw = sel_logits_dual(
                    e_unit, w_sel_c, self.sel_c2m.bias.float(), w_sel_m, self.sel_m2c.bias.float()
                )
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

            v_cv = self.v_cv_proj(xb[:, :C]) * cv_mask[..., None]
            v_mv = self.v_mv_proj(xb[:, C:]) * mm_slot[..., None]
            oc_raw, om_raw = dual_bipartite_msg(e_unit, w_c2m.to(dt), w_m2c.to(dt), v_cv, v_mv)
            msg_c2m = oc_raw * w_ne
            msg_m2c = om_raw * w_ne
        else:
            en = e_unit * w_ne
            msg_c2m = torch.einsum("ncmd,ncd->nmd", en, self.v_cv_proj(xb[:, :C]) * cv_mask[..., None]) * inv_ncv
            msg_m2c = torch.einsum("ncmd,nmd->ncd", en, self.v_mv_proj(xb[:, C:]) * w_slot[..., None]) * inv_nmv

        x = x + torch.cat(
            (self.msg_m2c_out(msg_m2c) * cv_mask[..., None], self.msg_c2m_out(msg_c2m) * mm_slot[..., None]),
            dim=1,
        )
        gate, up = self.ffn_gate_up(self.norm_ffn(x)).chunk(2, dim=-1)
        x_out = x + self.ffn_down(F.silu(gate) * up) * on[..., None]
        if return_sel_logits:
            return x_out, z_c2m, z_m2c
        return x_out

    def forward(
        self,
        x: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        on: torch.Tensor,
        key_log_mask: torch.Tensor,
        inv_ncv: torch.Tensor,
        inv_nmv: torch.Tensor,
        log_n: torch.Tensor,
        k_pref: Optional[torch.Tensor] = None,
        v_pref: Optional[torch.Tensor] = None,
        pref_filled: Optional[torch.Tensor] = None,
        t0: int = 0,
        return_sel_logits: bool = False,
        e_is_unit: bool = False,
    ) -> tuple[Any, ...]:
        B, T, N, d = x.shape
        C, Ms = int(e_cm.shape[1]), int(e_cm.shape[2])
        k_r = v_r = None
        if self.temp_attn is not None:
            x, k_r, v_r = self.temp_attn.forward_seq(x, on, k_pref, v_pref, pref_filled, t0)
        e_u = e_cm if e_is_unit else _unit_rms_edge(e_cm, self.norm_edge.eps)
        N_bt = B * T
        x_bt = x.reshape(N_bt, N, d)
        on_bt = on.reshape(N_bt, N)
        # Flatten `(B, T) -> (B*T,)` before compiled dispatch so `B=1` and `B>=2` share ONE graph!
        can_comp = (B >= self._compile_min_b) and (T >= 2) and (C >= 2) and (Ms >= 2)
        if return_sel_logits:
            if self.selective_graph:
                if self.has_cv_tail:
                    fn_sel = (
                        self._compiled_fns.get("seq_spatial_sel", self._spatial_and_ffn_seq_sel_full)
                        if can_comp
                        else self._spatial_and_ffn_seq_sel_full
                    )
                    x_sp, zc, zm = fn_sel(
                        x_bt, e_u, has_prior_slot, cv_mask, mm_slot, w_slot,
                        on_bt, key_log_mask, inv_ncv, inv_nmv, log_n,
                    )
                    return x_sp.reshape(B, T, N, d), k_r, v_r, zc.reshape(B, T, C, Ms), zm.reshape(B, T, C, Ms)
                fn_sel_mv = (
                    self._compiled_fns.get("seq_spatial_sel", self._spatial_and_ffn_seq_sel_mv)
                    if can_comp
                    else self._spatial_and_ffn_seq_sel_mv
                )
                x_sp, zc = fn_sel_mv(
                    x_bt, e_u, has_prior_slot, cv_mask, mm_slot, w_slot,
                    on_bt, key_log_mask, inv_ncv, inv_nmv, log_n,
                )
                return x_sp.reshape(B, T, N, d), k_r, v_r, zc.reshape(B, T, C, Ms), None
            fn_base = (
                self._compiled_fns.get("seq_spatial_base", self._spatial_and_ffn_seq_base)
                if can_comp
                else self._spatial_and_ffn_seq_base
            )
            x_sp = fn_base(
                x_bt, e_u, has_prior_slot, cv_mask, mm_slot, w_slot,
                on_bt, key_log_mask, inv_ncv, inv_nmv, log_n,
            )
            return x_sp.reshape(B, T, N, d), k_r, v_r, None, None
        fn_base = (
            self._compiled_fns.get("seq_spatial_base", self._spatial_and_ffn_seq_base)
            if can_comp
            else self._spatial_and_ffn_seq_base
        )
        x_sp = fn_base(
            x_bt, e_u, has_prior_slot, cv_mask, mm_slot, w_slot,
            on_bt, key_log_mask, inv_ncv, inv_nmv, log_n,
        )
        return x_sp.reshape(B, T, N, d), k_r, v_r

    def forward_step(
        self,
        x: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        on: torch.Tensor,
        key_log_mask: torch.Tensor,
        inv_ncv: torch.Tensor,
        inv_nmv: torch.Tensor,
        log_n: torch.Tensor,
        k_ring: Optional[torch.Tensor] = None,
        v_ring: Optional[torch.Tensor] = None,
        t_ptr: int = 0,
        t_filled: Optional[torch.Tensor] = None,
        t0: int = 0,
        *,
        all_full: Optional[bool] = None,
        inplace_state: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        mask_ready: bool = False,
        step_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        e_is_unit: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, C, Ms = int(x.shape[0]), int(e_cm.shape[1]), int(e_cm.shape[2])
        k_r = v_r = None
        if self.temp_attn is not None:
            assert k_ring is not None and v_ring is not None and t_filled is not None
            x, k_r, v_r = self.temp_attn.forward_step(
                x, on, k_ring, v_ring, t_ptr, t_filled, t0,
                all_full=all_full, inplace_state=inplace_state, attn_mask=attn_mask, mask_ready=mask_ready,
                step_meta=step_meta,
            )
        e_u = e_cm if e_is_unit else _unit_rms_edge(e_cm, self.norm_edge.eps)
        can_comp = (B >= self._compile_min_b) and (C >= 2) and (Ms >= 2)
        fn_step = (
            self._compiled_fns.get("step_spatial_base", self._spatial_and_ffn_step_base)
            if can_comp
            else self._spatial_and_ffn_step_base
        )
        x_sp = fn_step(
            x, e_u, has_prior_slot, cv_mask, mm_slot, w_slot, on,
            key_log_mask, inv_ncv, inv_nmv, log_n,
        )
        return x_sp, k_r, v_r


# ==============================================================================
# 3. Clean-Slate Deploy-Only Pure-Neural Policy (`M7DeepPolicy`)
# ==============================================================================
class M7DeepPolicy(M6Policy):
    """Clean-slate AIO M.7-Deep pure-neural policy (`M6Policy`-compatible, deploy-only, zero formulas).

    Subclasses `M6Policy` without instantiating legacy M.6 layers so it plugs directly into
    `AIOM6PublicController`, `AIOM6ControlV1Session` (`aio.control/v1`), and `CRN-RLOO v2`.
    """

    def __init__(self, cfg: Optional[M7DeepConfig] = None) -> None:
        nn.Module.__init__(self)
        self.cfg: M7DeepConfig = cfg if cfg is not None else M7DeepConfig()
        d = self.cfg.d_ch
        de = self.cfg.d_edge

        self.cv_proj = nn.Linear(self.cfg.cf_dim, d)
        self.mv_proj = nn.Linear(self.cfg.mf_dim, d)
        self.role_cv = nn.Parameter(torch.empty(d))
        self.role_mv = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.role_cv, std=0.02)
        nn.init.normal_(self.role_mv, std=0.02)

        # Causal per-node infinite-horizon GRU + lightweight 2-stage cascaded multi-scale velocity/curvature EMA
        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02 / math.sqrt(max(1.0, float(d) / 256.0)))
        self.ms_ema: Optional[CascadedMSVelocityEMA] = (
            CascadedMSVelocityEMA(d) if self.cfg.use_cascaded_ms else None
        )

        # Bidirectional cosine-normalized, Haar-dipole, excitation-gated edge memory & in-flight pipeline
        self.edge_pipe = BiCausalNormEdgePipe(
            d_ch=d,
            d_edge=de,
            mf_dim=self.cfg.mf_dim,
            k_per_bin=self.cfg.k_per_bin,
            k_rev=self.cfg.k_rev,
            k_pipe=self.cfg.k_pipe,
            max_lag=self.cfg.max_lag,
            haar_min_width=self.cfg.haar_min_width,
            rev_lags=self.cfg.rev_lags,
            fast_gamma=self.cfg.fast_gamma,
            slow_gamma=self.cfg.slow_gamma,
            selective_graph=self.cfg.selective_graph,
            edge_gate_mode=self.cfg.edge_gate_mode,
            edge_prior_mode=self.cfg.edge_prior_mode,
            include_pipe=True,
        )

        # Depth-rebalanced coupled graph blocks with interleaved 1D-RoPE temporal attn & 2-hop shared-neighbor bias
        last_li = self.cfg.n_layers - 1
        self.blocks = nn.ModuleList(
            [
                DeepCoupledGraphBlock(
                    d,
                    de,
                    self.cfg.n_heads,
                    self.cfg.d_ff,
                    n_layers=self.cfg.n_layers,
                    use_temporal=(self.cfg.use_temporal and (layer_idx % 2 == 1)),
                    temp_window=self.cfg.temp_window,
                    selective_graph=self.cfg.selective_graph,
                    edge_gate_mode=self.cfg.edge_gate_mode,
                    edge_prior_mode=self.cfg.edge_prior_mode,
                    use_two_hop=self.cfg.use_two_hop,
                    has_cv_tail=(layer_idx < last_li) or (not self.cfg.skip_cv_tail),
                )
                for layer_idx in range(self.cfg.n_layers)
            ]
        )

        # Single mid-network residual edge refiner at L // 2
        self.mid_edge_refiner: Optional[MidEdgeRefiner] = (
            MidEdgeRefiner(d, de) if (self.cfg.use_mid_refiner and self.cfg.n_layers >= 2) else None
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
        nn.init.normal_(self.log_std_head.weight, std=0.02 / math.sqrt(float(d)))
        nn.init.constant_(self.log_std_head.bias, LOG_STD_INIT_BIAS)

        # Weight-tied 2-iteration forward-impact latent coordination readout w/ plant-wide max-alarm pooling
        self.latent_readout: Optional[TwoIterLatentReadout] = (
            TwoIterLatentReadout(d, de, n_iters=self.cfg.n_readout_iters)
            if self.cfg.use_latent_readout
            else None
        )
        self._compiled_fns: dict[str, Any] = {}
        self._compile_min_b: int = 1

    def __deepcopy__(self, memo: dict[int, Any]) -> "M7DeepPolicy":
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
        step_fused: bool = False,
        allow_b1: Optional[bool] = None,
    ) -> "M7DeepPolicy":
        """Attach selective `torch.compile` hooks to heavy pure-tensor inner blocks without altering `state_dict()` keys."""
        _ = step_fused
        self.uncompile_modules()
        if not (seq or step) or not hasattr(torch, "compile"):
            return self
        try:
            _configure_m6_dynamo()
            eff_allow_b1 = (not bool(dynamic)) if allow_b1 is None else bool(allow_b1)
            self._compile_min_b = 1 if eff_allow_b1 else 2
            s_mode = str(seq_mode if seq_mode is not None else mode)
            st_mode = str(step_mode if step_mode is not None else mode)
            for blk in self.blocks:
                blk.set_compile_hooks(
                    seq=bool(seq),
                    step=bool(step),
                    seq_mode=s_mode,
                    step_mode=st_mode,
                    dynamic=bool(dynamic),
                    backend=str(backend),
                    allow_b1=eff_allow_b1,
                )
            if seq or step:
                self.edge_pipe.set_compile_hooks(
                    seq=bool(seq),
                    step=bool(step),
                    seq_mode=s_mode,
                    step_mode=st_mode,
                    dynamic=bool(dynamic),
                    backend=str(backend),
                    allow_b1=eff_allow_b1,
                )
            if seq:
                if self.mid_edge_refiner is not None:
                    self._compiled_fns["mid_edge_refiner_seq"] = _compile_m6_callable(
                        self.mid_edge_refiner, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
                    )
                self._compiled_fns["seq_readout_compact"] = _compile_m6_callable(
                    self._deep_readout_compact_core, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["seq_readout_dual"] = _compile_m6_callable(
                    self._deep_readout_dual_core, mode=s_mode, dynamic=bool(dynamic), backend=str(backend)
                )
            if step:
                if self.mid_edge_refiner is not None:
                    self._compiled_fns["mid_edge_refiner_step"] = _compile_m6_callable(
                        self.mid_edge_refiner, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                    )
                self._compiled_fns["step_readout_compact"] = _compile_m6_callable(
                    self._deep_readout_compact_core, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
                self._compiled_fns["step_readout_dual"] = _compile_m6_callable(
                    self._deep_readout_dual_core, mode=st_mode, dynamic=bool(dynamic), backend=str(backend)
                )
        except Exception:
            self.uncompile_modules()
        return self

    def uncompile_modules(self) -> "M7DeepPolicy":
        """Clear all compiled fast-path hooks (returns `self` to eager execution)."""
        self._compiled_fns.clear()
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
    ) -> M7DeepState:
        dev = torch.device(device)
        st_dt = torch.float32 if dtype is None else dtype
        if kv_dtype is not None:
            kv_dt = kv_dtype
        elif torch.is_autocast_enabled(dev.type):
            kv_dt = torch.get_autocast_dtype(dev.type)
        elif dtype is not None:
            kv_dt = dtype
        else:
            kv_dt = self.cv_proj.weight.dtype
        N = C + M_slots
        n_t = self.cfg.n_temp_layers
        t_k = (
            torch.zeros(
                n_t, B, N, self.cfg.n_kv_heads, self.cfg.temp_window, self.cfg.head_dim, device=dev, dtype=kv_dt
            ).transpose(0, 1)
            if n_t > 0
            else None
        )
        t_v = (
            torch.zeros(
                n_t, B, N, self.cfg.n_kv_heads, self.cfg.temp_window, self.cfg.head_dim, device=dev, dtype=kv_dt
            ).transpose(0, 1)
            if n_t > 0
            else None
        )
        t_f = torch.zeros(B, device=dev, dtype=torch.long) if n_t > 0 else None
        ms_st = self.ms_ema.init_state(B, N, dev, st_dt) if self.ms_ema is not None else None
        edge_st = self.edge_pipe.init_state(B, C, M_slots, dev, st_dt)
        return M7DeepState(
            gru_h=torch.zeros(B, N, self.cfg.d_ch, device=dev, dtype=st_dt),
            prev_h=torch.zeros(B, N, self.cfg.d_ch, device=dev, dtype=st_dt),
            ms_state=ms_st,
            edge_state=edge_st,
            has_prev=torch.zeros(B, device=dev, dtype=torch.bool),
            step_count=0,
            t_k_ring=t_k,
            t_v_ring=t_v,
            t_filled=t_f,
            t_ptr=0,
            t_all_full=False,
            t_min_filled=0,
            t_max_filled=0,
        )

    def _extract_pipe_gates(
        self, mv_slot: torch.Tensor, mm_slot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract strictly public, sign-even `(confirm_mask, excitation_u)` from canonical MV slots."""
        conf_idx = 13 if self.cfg.obs_version in CLEAN_OBS_VERSIONS else 15
        confirm_mask = mv_slot[..., conf_idx].clamp(0.0, 1.0) * mm_slot
        excitation_u = mv_slot[..., 1] * mm_slot
        return confirm_mask, excitation_u

    def _apply_box_v2(self, a_can: torch.Tensor) -> torch.Tensor:
        if self.cfg.box_v2_linear == BOX_V2_LINEAR and self.cfg.box_v2_cubic == BOX_V2_CUBIC:
            return y_to_box_v2(a_can)
        return a_can * (self.cfg.box_v2_linear + self.cfg.box_v2_cubic * a_can * a_can)

    def _expand_compact_state_to_dual(
        self, state: M7DeepState, C: int, M: int, s_sign: torch.Tensor
    ) -> M7DeepState:
        """Promote a compact `Ms = M` `M7DeepState` to `Ms = 2*M` physical-slot layout cleanly."""
        dev = state.gru_h.device
        B = int(state.gru_h.shape[0])
        ss = s_sign.to(device=dev)

        def _exp_mv(t: torch.Tensor, dim: int) -> torch.Tensor:
            return _swap_mv_slots(torch.cat((t, torch.zeros_like(t)), dim=dim), ss, dim)

        def _exp_node(t: torch.Tensor, dim: int, dead_mv: Optional[torch.Tensor] = None) -> torch.Tensor:
            cv_part = t.narrow(dim, 0, C)
            mv_part = t.narrow(dim, C, M)
            d_mv = torch.zeros_like(mv_part) if dead_mv is None else dead_mv
            return torch.cat((cv_part, _swap_mv_slots(torch.cat((mv_part, d_mv), dim=dim), ss, dim)), dim=dim)

        mv_gh = state.gru_h[:, C:]
        if state.step_count > 0:
            with torch.no_grad():
                gru_dev = self.gru.weight_ih_l0.device
                z_in = torch.zeros(1, int(state.step_count), self.cfg.d_ch, device=gru_dev, dtype=torch.float32)
                with torch.amp.autocast(device_type=gru_dev.type, enabled=False):
                    _, h_z = self.gru(z_in)
            h_z_b = h_z.to(device=dev, dtype=state.gru_h.dtype).reshape(1, 1, self.cfg.d_ch).expand(B, M, self.cfg.d_ch)
            dead_gh = torch.where(
                state.has_prev.to(device=dev, dtype=torch.bool)[:, None, None], h_z_b, torch.zeros_like(mv_gh)
            )
        else:
            dead_gh = torch.zeros_like(mv_gh)

        gru_h_2m = _exp_node(state.gru_h, 1, dead_mv=dead_gh)
        prev_h_2m = _exp_node(state.prev_h, 1)
        ms_2m = (
            CascadedMSState(e1=_exp_node(state.ms_state.e1, 1), e2=_exp_node(state.ms_state.e2, 1))
            if state.ms_state is not None
            else None
        )

        es = state.edge_state
        es_2m = BiCausalEdgePipeState(
            fwd_num_f=_exp_mv(es.fwd_num_f, 2),
            fwd_sq_f=es.fwd_sq_f,
            fwd_sk_f=_exp_mv(es.fwd_sk_f, 1),
            fwd_w_f=_exp_mv(es.fwd_w_f, 1),
            fwd_num_s=_exp_mv(es.fwd_num_s, 2),
            fwd_sq_s=_exp_mv(es.fwd_sq_s, 2),
            fwd_sk_s=_exp_mv(es.fwd_sk_s, 1),
            fwd_w_s=_exp_mv(es.fwd_w_s, 1),
            rev_num_f=_exp_mv(es.rev_num_f, 2),
            rev_sq_f=_exp_mv(es.rev_sq_f, 1),
            rev_sk_f=es.rev_sk_f,
            rev_w_f=_exp_mv(es.rev_w_f, 1),
            rev_num_s=_exp_mv(es.rev_num_s, 2),
            rev_sq_s=_exp_mv(es.rev_sq_s, 1),
            rev_sk_s=_exp_mv(es.rev_sk_s, 2),
            rev_w_s=_exp_mv(es.rev_w_s, 1),
            k_mv_ring=_exp_mv(es.k_mv_ring, 1),
            pipe_ring=_exp_mv(es.pipe_ring, 1),
            exc_ring=_exp_mv(es.exc_ring, 1),
            k_cv_ring=es.k_cv_ring,
            ptr=es.ptr,
            filled=es.filled,
            rev_ptr=es.rev_ptr,
            rev_filled=es.rev_filled,
        )

        def _exp_kv(t_ring: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t_ring is None:
                return None
            full_kv = _exp_node(t_ring, 2)
            return full_kv.transpose(0, 1).contiguous().transpose(0, 1)

        return M7DeepState(
            gru_h=gru_h_2m,
            prev_h=prev_h_2m,
            ms_state=ms_2m,
            edge_state=es_2m,
            has_prev=state.has_prev,
            step_count=state.step_count,
            t_k_ring=_exp_kv(state.t_k_ring),
            t_v_ring=_exp_kv(state.t_v_ring),
            t_filled=state.t_filled,
            t_ptr=state.t_ptr,
            t_all_full=state.t_all_full,
            t_min_filled=state.t_min_filled,
            t_max_filled=state.t_max_filled,
        )

    def _extract_temp_prefix_zero_sync(
        self, state: Optional[M7DeepState], dev: torch.device
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """Extract sliding-window KV prefix using Python-int `t_max_filled` (ZERO `.item()` syncs!)."""
        if state is None or state.t_k_ring is None or state.t_v_ring is None or state.t_filled is None:
            return None, None, None, 0
        pf = state.t_filled.to(device=dev, dtype=torch.long)
        W = self.cfg.temp_window
        L_p = min(W - 1, int(state.t_max_filled))
        if L_p <= 0:
            return None, None, pf, 0
        slots = (int(state.t_ptr) - torch.arange(L_p, 0, -1, device=dev, dtype=torch.long)) % W
        return (
            state.t_k_ring.to(dev).index_select(4, slots),
            state.t_v_ring.to(dev).index_select(4, slots),
            pf,
            L_p,
        )

    def _readout_edge_gate_logit(
        self, e_cm: torch.Tensor, has_prior_slot: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Reuse `blocks[-1]`'s `sel_bce`-supervised selective gate logit for `TwoIterLatentReadout`."""
        if not self.cfg.selective_graph:
            return None
        last_blk = self.blocks[-1]
        assert isinstance(last_blk, DeepCoupledGraphBlock)
        if last_blk.sel_c2m is None or last_blk.sel_prior_c2m is None:
            return None
        assert last_blk.sel_c2m.bias is not None
        with torch.amp.autocast(device_type=e_cm.device.type, enabled=False):
            en_f = last_blk.norm_edge(e_cm).float()
            z_raw = F.linear(en_f, last_blk.sel_c2m.weight.float(), last_blk.sel_c2m.bias.float())[..., 0]
            return apply_edge_prior_logit(
                z_raw,
                last_blk.sel_prior_c2m,
                has_prior_slot.float(),
                last_blk.edge_gate_mode,
                last_blk.edge_prior_mode,
            )

    def _deep_readout_compact_core(
        self,
        h_cv_o: torch.Tensor,
        h_mv_o: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mm_f = mv_mask.float()
        mu_init = self.mu_head(h_mv_o)[..., 0].float() * mm_f
        if self.latent_readout is not None:
            eg_logit = self._readout_edge_gate_logit(e_cm, has_prior_slot)
            mu_phys = (
                self.latent_readout(
                    h_cv_o, h_mv_o, e_cm, mu_init, cv_mask, mv_mask,
                    mv_weight=mv_mask, dual_mv=None, edge_gate_logit=eg_logit,
                ).float()
                * mm_f
            )
        else:
            mu_phys = mu_init
        ls_phys = (
            self.log_std_head(h_mv_o)[..., 0].float().clamp(LOG_STD_MIN, LOG_STD_MAX) * mm_f
            + LOG_STD_INIT_BIAS * (1.0 - mm_f)
        )
        a_can = torch.tanh(mu_phys) * mm_f
        return mu_phys, ls_phys, a_can, a_can * s_sign.float()

    def _deep_readout_dual_core(
        self,
        h_cv_o: torch.Tensor,
        h_mv_o: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mm_f = mv_mask.float()
        M = int(mv_mask.shape[-1])
        dual_b = dual_mv.to(h_mv_o.device, torch.bool) & (mv_mask > 0.5)
        mu_slot_raw = self.mu_head(h_mv_o)[..., 0].float() * mm_slot.float()
        mu_can_init = _swap_mv_slots(mu_slot_raw, s_sign, -1)

        if self.latent_readout is not None:
            # Canonical slot ordering puts active known-sign MVs into [:M] (matching compact_ms=True)
            # and dual MVs into (+can, -can) pairs so `_reconcile_dual_action` is exact for both!
            h_mv_can = _swap_mv_slots(h_mv_o, s_sign, -2)
            e_cm_can = _swap_mv_slots(e_cm, s_sign, -2)
            hp_can = _swap_mv_slots(has_prior_slot, s_sign, -1)
            mm_can = _swap_mv_slots(mm_slot, s_sign, -1)
            w_can = _swap_mv_slots(w_slot, s_sign, -1)
            eg_logit = self._readout_edge_gate_logit(e_cm_can, hp_can)
            mu_s = self.latent_readout(
                h_cv_o, h_mv_can, e_cm_can, mu_can_init, cv_mask, mm_can,
                mv_weight=w_can, dual_mv=dual_b, edge_gate_logit=eg_logit,
            ).float()
        else:
            mu_s = mu_can_init

        ls_s = _swap_mv_slots(
            self.log_std_head(h_mv_o)[..., 0].float().clamp(LOG_STD_MIN, LOG_STD_MAX), s_sign, -1
        )
        mu_phys = torch.where(dual_b, 0.5 * (mu_s[..., :M] - mu_s[..., M:]), mu_s[..., :M]) * mm_f
        ls_phys = (
            torch.where(dual_b, 0.5 * (ls_s[..., :M] + ls_s[..., M:]), ls_s[..., :M]) * mm_f
            + LOG_STD_INIT_BIAS * (1.0 - mm_f)
        )
        a_can = torch.tanh(mu_phys) * mm_f
        return mu_phys, ls_phys, a_can, a_can * s_sign.float()

    def _deep_readout(
        self,
        h_cv_o: torch.Tensor,
        h_mv_o: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        *,
        use_compact: bool,
        grad_ckpt: bool = False,
        ckpt_time_chunk: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """1-shot `mu_head` + weight-tied 2-iteration forward-impact `TwoIterLatentReadout` + dual collapse."""
        is_seq = h_cv_o.ndim == 4
        if is_seq:
            B, T, C = int(h_cv_o.shape[0]), int(h_cv_o.shape[1]), int(h_cv_o.shape[2])
            Ms = int(h_mv_o.shape[2])
            M = int(mv_mask.shape[2])
            can_comp_spatial = (B >= self._compile_min_b) and (C >= 2) and (Ms >= 2)
            can_comp = can_comp_spatial and (T >= 2)
        else:
            B, C, Ms = int(h_cv_o.shape[0]), int(h_cv_o.shape[1]), int(h_mv_o.shape[1])
            M = int(mv_mask.shape[1])
            can_comp_spatial = False
            can_comp = (B >= self._compile_min_b) and (C >= 2) and (Ms >= 2)

        def _call_compact_flat(
            fn_c: Callable[..., Any],
            hc_s: torch.Tensor, hm_s: torch.Tensor, ec_s: torch.Tensor, hp_s: torch.Tensor,
            cm_s: torch.Tensor, mm_s: torch.Tensor, ss_s: torch.Tensor,
            *, ckpt: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            b_s, t_s = int(hc_s.shape[0]), int(hc_s.shape[1])
            n_bt = b_s * t_s
            args = (
                hc_s.reshape(n_bt, C, hc_s.shape[-1]),
                hm_s.reshape(n_bt, Ms, hm_s.shape[-1]),
                ec_s.reshape(n_bt, C, Ms, ec_s.shape[-1]),
                hp_s.reshape(n_bt, C, Ms),
                cm_s.reshape(n_bt, C),
                mm_s.reshape(n_bt, M),
                ss_s.reshape(n_bt, M),
            )
            mu_f, ls_f, ac_f, ap_f = (
                torch.utils.checkpoint.checkpoint(fn_c, *args, use_reentrant=False) if ckpt else fn_c(*args)
            )
            return mu_f.reshape(b_s, t_s, M), ls_f.reshape(b_s, t_s, M), ac_f.reshape(b_s, t_s, M), ap_f.reshape(b_s, t_s, M)

        def _call_dual_flat(
            fn_d: Callable[..., Any],
            hc_s: torch.Tensor, hm_s: torch.Tensor, ec_s: torch.Tensor, hp_s: torch.Tensor,
            cm_s: torch.Tensor, mm_s: torch.Tensor, ss_s: torch.Tensor,
            dm_s: torch.Tensor, mms_s: torch.Tensor, ws_s: torch.Tensor,
            *, ckpt: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            b_s, t_s = int(hc_s.shape[0]), int(hc_s.shape[1])
            n_bt = b_s * t_s
            args = (
                hc_s.reshape(n_bt, C, hc_s.shape[-1]),
                hm_s.reshape(n_bt, Ms, hm_s.shape[-1]),
                ec_s.reshape(n_bt, C, Ms, ec_s.shape[-1]),
                hp_s.reshape(n_bt, C, Ms),
                cm_s.reshape(n_bt, C),
                mm_s.reshape(n_bt, M),
                ss_s.reshape(n_bt, M),
                dm_s.reshape(n_bt, M),
                mms_s.reshape(n_bt, Ms),
                ws_s.reshape(n_bt, Ms),
            )
            mu_f, ls_f, ac_f, ap_f = (
                torch.utils.checkpoint.checkpoint(fn_d, *args, use_reentrant=False) if ckpt else fn_d(*args)
            )
            return mu_f.reshape(b_s, t_s, M), ls_f.reshape(b_s, t_s, M), ac_f.reshape(b_s, t_s, M), ap_f.reshape(b_s, t_s, M)

        use_ckpt = is_seq and bool(grad_ckpt) and torch.is_grad_enabled() and (self.latent_readout is not None)
        if use_ckpt:
            default_chk = 32 if (C * Ms > 1200) else 64
            chunk_t = max(1, int(ckpt_time_chunk) if ckpt_time_chunk is not None else default_chk)
            if use_compact:
                key = "seq_readout_compact"
                if T <= chunk_t:
                    fn_c = self._compiled_fns.get(key, self._deep_readout_compact_core) if can_comp else self._deep_readout_compact_core
                    return _call_compact_flat(
                        fn_c, h_cv_o, h_mv_o, e_cm, has_prior_slot, cv_mask, mv_mask, s_sign, ckpt=True
                    )
                mu_l: list[torch.Tensor] = []
                ls_l: list[torch.Tensor] = []
                ac_l: list[torch.Tensor] = []
                ap_l: list[torch.Tensor] = []
                for s0 in range(0, T, chunk_t):
                    s1 = min(s0 + chunk_t, T)
                    fn_c = (
                        self._compiled_fns.get(key, self._deep_readout_compact_core)
                        if (can_comp_spatial and (s1 - s0) >= 2)
                        else self._deep_readout_compact_core
                    )
                    mu_c, ls_c, ac_c, ap_c = _call_compact_flat(
                        fn_c,
                        h_cv_o[:, s0:s1], h_mv_o[:, s0:s1], e_cm[:, s0:s1], has_prior_slot[:, s0:s1],
                        cv_mask[:, s0:s1], mv_mask[:, s0:s1], s_sign[:, s0:s1],
                        ckpt=True,
                    )
                    mu_l.append(mu_c)
                    ls_l.append(ls_c)
                    ac_l.append(ac_c)
                    ap_l.append(ap_c)
                return (
                    torch.cat(mu_l, dim=1),
                    torch.cat(ls_l, dim=1),
                    torch.cat(ac_l, dim=1),
                    torch.cat(ap_l, dim=1),
                )
            key = "seq_readout_dual"
            if T <= chunk_t:
                fn_d = self._compiled_fns.get(key, self._deep_readout_dual_core) if can_comp else self._deep_readout_dual_core
                return _call_dual_flat(
                    fn_d, h_cv_o, h_mv_o, e_cm, has_prior_slot, cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot, ckpt=True
                )
            mu_l = []
            ls_l = []
            ac_l = []
            ap_l = []
            for s0 in range(0, T, chunk_t):
                s1 = min(s0 + chunk_t, T)
                fn_d = (
                    self._compiled_fns.get(key, self._deep_readout_dual_core)
                    if (can_comp_spatial and (s1 - s0) >= 2)
                    else self._deep_readout_dual_core
                )
                mu_c, ls_c, ac_c, ap_c = _call_dual_flat(
                    fn_d,
                    h_cv_o[:, s0:s1], h_mv_o[:, s0:s1], e_cm[:, s0:s1], has_prior_slot[:, s0:s1],
                    cv_mask[:, s0:s1], mv_mask[:, s0:s1], s_sign[:, s0:s1],
                    dual_mv[:, s0:s1], mm_slot[:, s0:s1], w_slot[:, s0:s1],
                    ckpt=True,
                )
                mu_l.append(mu_c)
                ls_l.append(ls_c)
                ac_l.append(ac_c)
                ap_l.append(ap_c)
            return (
                torch.cat(mu_l, dim=1),
                torch.cat(ls_l, dim=1),
                torch.cat(ac_l, dim=1),
                torch.cat(ap_l, dim=1),
            )

        if is_seq:
            if use_compact:
                fn_c = self._compiled_fns.get("seq_readout_compact", self._deep_readout_compact_core) if can_comp else self._deep_readout_compact_core
                return _call_compact_flat(
                    fn_c, h_cv_o, h_mv_o, e_cm, has_prior_slot, cv_mask, mv_mask, s_sign, ckpt=False
                )
            fn_d = self._compiled_fns.get("seq_readout_dual", self._deep_readout_dual_core) if can_comp else self._deep_readout_dual_core
            return _call_dual_flat(
                fn_d, h_cv_o, h_mv_o, e_cm, has_prior_slot, cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot, ckpt=False
            )

        if use_compact:
            fn_c = self._compiled_fns.get("step_readout_compact", self._deep_readout_compact_core) if can_comp else self._deep_readout_compact_core
            return fn_c(h_cv_o, h_mv_o, e_cm, has_prior_slot, cv_mask, mv_mask, s_sign)
        fn_d = self._compiled_fns.get("step_readout_dual", self._deep_readout_dual_core) if can_comp else self._deep_readout_dual_core
        return fn_d(h_cv_o, h_mv_o, e_cm, has_prior_slot, cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot)

    def _run_graph_blocks_seq(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: Optional[M7DeepState],
        *,
        grad_ckpt: bool = False,
        return_sel_logits: bool = False,
    ) -> tuple[Any, ...]:
        B, T, C, _ = h_cv.shape
        Ms = int(h_mv.shape[2])
        dev, dt = h_cv.device, h_cv.dtype
        x = torch.cat((h_cv, h_mv), dim=2)
        cm_f = cv_mask.contiguous().reshape(B * T, C)
        mm_f = mm_slot.contiguous().reshape(B * T, Ms)
        ws_f = w_slot.contiguous().reshape(B * T, Ms)
        e_u = _unit_rms_edge(e_cm.contiguous().reshape(B * T, C, Ms, self.cfg.d_edge))
        hp_f = has_prior_slot.contiguous().reshape(B * T, C, Ms)
        _, key_log_mask, inv_c, inv_m, log_n = self._graph_aux_inputs(
            cm_f, mm_f, ws_f, dt, phys_log_n=self.cfg.phys_log_n
        )
        on_seq = torch.cat((cv_mask, mm_slot), dim=-1).contiguous()

        t0 = int(state.step_count) if state is not None else 0
        kp_all, vp_all, pf, L_p = (
            self._extract_temp_prefix_zero_sync(state, dev) if self.cfg.n_temp_layers > 0 else (None, None, None, 0)
        )
        use_ckpt = bool(grad_ckpt) and self.training and torch.is_grad_enabled()
        mid_idx = self.cfg.mid_layer_idx
        tk_list: list[torch.Tensor] = []
        tv_list: list[torch.Tensor] = []
        sel_c2m_list: list[torch.Tensor] = []
        sel_m2c_list: list[torch.Tensor] = []
        ti = 0

        can_comp_mid_spatial = (B >= self._compile_min_b) and (C >= 2) and (Ms >= 2)
        can_comp_mid = can_comp_mid_spatial and (T >= 2)

        def _call_mid_flat(
            mid_fn: Callable[..., torch.Tensor],
            xc_s: torch.Tensor, xm_s: torch.Tensor, ec_s: torch.Tensor, cm_s: torch.Tensor, mm_s: torch.Tensor,
            *, ckpt: bool,
        ) -> torch.Tensor:
            b_s, t_s = int(xc_s.shape[0]), int(xc_s.shape[1])
            n_bt = b_s * t_s
            args = (
                xc_s.reshape(n_bt, C, xc_s.shape[-1]),
                xm_s.reshape(n_bt, Ms, xm_s.shape[-1]),
                ec_s.reshape(n_bt, C, Ms, self.cfg.d_edge),
                cm_s.reshape(n_bt, C),
                mm_s.reshape(n_bt, Ms),
            )
            out_f = torch.utils.checkpoint.checkpoint(mid_fn, *args, use_reentrant=False) if ckpt else mid_fn(*args)
            return out_f.reshape(b_s, t_s, C, Ms, self.cfg.d_edge)

        for li, blk in enumerate(self.blocks):
            if li == mid_idx and self.mid_edge_refiner is not None:
                if use_ckpt:
                    chunk_t = 32 if (C * Ms > 1200) else 64
                    if T <= chunk_t:
                        mid_fn = (
                            self._compiled_fns.get("mid_edge_refiner_seq", self.mid_edge_refiner)
                            if can_comp_mid
                            else self.mid_edge_refiner
                        )
                        e_cm = _call_mid_flat(
                            mid_fn, x[:, :, :C], x[:, :, C:], e_cm, cv_mask, mm_slot, ckpt=True
                        )
                    else:
                        e_cm_chunks: list[torch.Tensor] = []
                        for s0 in range(0, T, chunk_t):
                            s1 = min(s0 + chunk_t, T)
                            mid_fn = (
                                self._compiled_fns.get("mid_edge_refiner_seq", self.mid_edge_refiner)
                                if (can_comp_mid_spatial and (s1 - s0) >= 2)
                                else self.mid_edge_refiner
                            )
                            e_cm_chunks.append(
                                _call_mid_flat(
                                    mid_fn,
                                    x[:, s0:s1, :C],
                                    x[:, s0:s1, C:],
                                    e_cm[:, s0:s1],
                                    cv_mask[:, s0:s1],
                                    mm_slot[:, s0:s1],
                                    ckpt=True,
                                )
                            )
                        e_cm = torch.cat(e_cm_chunks, dim=1)
                else:
                    mid_fn = (
                        self._compiled_fns.get("mid_edge_refiner_seq", self.mid_edge_refiner)
                        if can_comp_mid
                        else self.mid_edge_refiner
                    )
                    e_cm = _call_mid_flat(mid_fn, x[:, :, :C], x[:, :, C:], e_cm, cv_mask, mm_slot, ckpt=False)
                e_u = _unit_rms_edge(e_cm.contiguous().reshape(B * T, C, Ms, self.cfg.d_edge))

            has_t = blk.temp_attn is not None
            kp_l = kp_all[:, ti] if (has_t and kp_all is not None) else None
            vp_l = vp_all[:, ti] if (has_t and vp_all is not None) else None
            if return_sel_logits:
                if use_ckpt:
                    x, kr, vr, zc_l, zm_l = torch.utils.checkpoint.checkpoint(
                        blk, x, e_u, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                        kp_l, vp_l, pf, t0, True, True, use_reentrant=False,
                    )
                else:
                    x, kr, vr, zc_l, zm_l = blk(
                        x, e_u, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                        kp_l, vp_l, pf, t0, return_sel_logits=True, e_is_unit=True,
                    )
                if zc_l is not None:
                    sel_c2m_list.append(zc_l)
                if zm_l is not None:
                    sel_m2c_list.append(zm_l)
            else:
                if use_ckpt:
                    x, kr, vr = torch.utils.checkpoint.checkpoint(
                        blk, x, e_u, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                        kp_l, vp_l, pf, t0, False, True, use_reentrant=False,
                    )
                else:
                    x, kr, vr = blk(
                        x, e_u, hp_f, cm_f, mm_f, ws_f, on_seq, key_log_mask, inv_c, inv_m, log_n,
                        kp_l, vp_l, pf, t0, e_is_unit=True,
                    )
            if has_t:
                assert kr is not None and vr is not None
                tk_list.append(kr)
                tv_list.append(vr)
                ti += 1

        x = self.final_norm(x) * on_seq[..., None]
        h_cv_o = x[:, :, :C]
        h_mv_o = x[:, :, C:]

        if tk_list:
            W = self.cfg.temp_window
            prev_f = (
                state.t_filled.to(device=dev, dtype=torch.long)
                if (state is not None and state.t_filled is not None)
                else torch.zeros(B, device=dev, dtype=torch.long)
            )
            t_k_n: Optional[torch.Tensor] = torch.stack(tk_list, dim=0).transpose(0, 1).detach()
            t_v_n: Optional[torch.Tensor] = torch.stack(tv_list, dim=0).transpose(0, 1).detach()
            t_f_n: Optional[torch.Tensor] = (prev_f + T).clamp_max(W)
            t_ptr_n = min(W, L_p + T) % W
            prev_min = W if (state is not None and state.t_all_full) else (int(state.t_min_filled) if state is not None else 0)
            prev_max = int(state.t_max_filled) if state is not None else 0
            t_min_n = min(prev_min + T, W)
            t_max_n = min(prev_max + T, W)
            t_all_full_n = t_min_n >= W
        else:
            t_k_n = t_v_n = t_f_n = None
            t_ptr_n = 0
            t_all_full_n = False
            t_min_n = 0
            t_max_n = 0

        if return_sel_logits:
            z_c2m_out = torch.stack(sel_c2m_list, dim=0)
            z_m2c_out = (
                torch.stack(sel_m2c_list, dim=0)
                if sel_m2c_list
                else z_c2m_out.new_zeros((0, B, T, C, Ms))
            )
            return h_cv_o, h_mv_o, e_cm, t_k_n, t_v_n, t_f_n, t_ptr_n, t_all_full_n, t_min_n, t_max_n, z_c2m_out, z_m2c_out
        return h_cv_o, h_mv_o, e_cm, t_k_n, t_v_n, t_f_n, t_ptr_n, t_all_full_n, t_min_n, t_max_n

    def _run_graph_blocks_step(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        e_cm: torch.Tensor,
        has_prior_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        state: M7DeepState,
        *,
        inplace_state: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        int,
        bool,
        int,
        int,
    ]:
        B, C, _ = h_cv.shape
        x = torch.cat((h_cv, h_mv), dim=1)
        N, dev, dt = int(x.shape[1]), x.device, x.dtype
        on, key_log_mask, inv_c, inv_m, log_n = self._graph_aux_inputs(
            cv_mask, mm_slot, w_slot, dt, phys_log_n=self.cfg.phys_log_n
        )
        eff_inplace = bool(inplace_state) and (not torch.is_grad_enabled())

        n_t = self.cfg.n_temp_layers
        if n_t > 0:
            W = self.cfg.temp_window
            assert state.t_k_ring is not None and state.t_v_ring is not None and state.t_filled is not None
            t_min_n = min(W if state.t_all_full else int(state.t_min_filled) + 1, W)
            t_max_n = min(int(state.t_max_filled) + 1, W)
            all_full_n = bool(state.t_all_full) or (t_min_n >= W)
            if eff_inplace and state.t_filled.device == dev and state.t_filled.dtype == torch.long:
                t_f_n: Optional[torch.Tensor] = state.t_filled.add_(1).clamp_max_(W)
            else:
                t_f_n = (state.t_filled.to(device=dev, dtype=torch.long) + 1).clamp_max(W)
            if all_full_n:
                step_attn_mask = None
            else:
                ar_w = next(blk.temp_attn._ar_w for blk in self.blocks if blk.temp_attn is not None)
                slot_age = torch.remainder(int(state.t_ptr) - ar_w, W)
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
            t_max_n = 0
            all_full_n = False
            step_attn_mask = None
            t_k_buf = t_v_buf = None

        mid_idx = self.cfg.mid_layer_idx
        tk_list: list[torch.Tensor] = []
        tv_list: list[torch.Tensor] = []
        ti = 0

        Ms = int(h_mv.shape[1])
        can_comp_mid = (B >= self._compile_min_b) and (C >= 2) and (Ms >= 2)
        has_comp_temp = n_t > 0 and any(
            (blk.temp_attn is not None) and bool(blk.temp_attn._compiled_fns)
            for blk in self.blocks
        )
        if has_comp_temp:
            m2 = torch.tensor([int(state.t_ptr), int(state.step_count)], device=dev, dtype=torch.long)
            hoisted_temp_meta: Optional[tuple[torch.Tensor, torch.Tensor]] = (m2[0:1], m2[1:2])
        else:
            hoisted_temp_meta = None
        e_u = _unit_rms_edge(e_cm)
        for li, blk in enumerate(self.blocks):
            if li == mid_idx and self.mid_edge_refiner is not None:
                mid_fn = (
                    self._compiled_fns.get("mid_edge_refiner_step", self.mid_edge_refiner)
                    if can_comp_mid
                    else self.mid_edge_refiner
                )
                e_cm = mid_fn(x[:, :C], x[:, C:], e_cm, cv_mask, mm_slot)
                e_u = _unit_rms_edge(e_cm)

            if blk.temp_attn is not None:
                assert t_k_buf is not None and t_v_buf is not None and t_f_n is not None
                x, kr, vr = blk.forward_step(
                    x, e_u, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_c, inv_m, log_n,
                    t_k_buf[:, ti], t_v_buf[:, ti], state.t_ptr, t_f_n, state.step_count,
                    all_full=all_full_n, inplace_state=eff_inplace, attn_mask=step_attn_mask, mask_ready=True,
                    step_meta=hoisted_temp_meta,
                    e_is_unit=True,
                )
                if not eff_inplace:
                    assert kr is not None and vr is not None
                    tk_list.append(kr)
                    tv_list.append(vr)
                ti += 1
            else:
                x, _, _ = blk.forward_step(
                    x, e_u, has_prior_slot, cv_mask, mm_slot, w_slot, on, key_log_mask, inv_c, inv_m, log_n,
                    e_is_unit=True,
                )

        x = self.final_norm(x) * on[..., None]
        h_cv_o = x[:, :C]
        h_mv_o = x[:, C:]

        if n_t > 0:
            W = self.cfg.temp_window
            if eff_inplace:
                assert t_k_buf is not None and t_v_buf is not None
                t_k_n: Optional[torch.Tensor] = t_k_buf.detach()
                t_v_n: Optional[torch.Tensor] = t_v_buf.detach()
            else:
                t_k_n = torch.stack(tk_list, dim=0).transpose(0, 1).detach()
                t_v_n = torch.stack(tv_list, dim=0).transpose(0, 1).detach()
            t_ptr_n = (int(state.t_ptr) + 1) % W
        else:
            t_k_n = t_v_n = None
            t_ptr_n = 0

        return h_cv_o, h_mv_o, e_cm, t_k_n, t_v_n, t_f_n, t_ptr_n, all_full_n, t_min_n, t_max_n

    def forward_seq(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        state: Optional[M7DeepState] = None,
        *,
        return_features: bool = False,
        return_aux: bool = False,
        grad_ckpt: bool = False,
        compact_ms: bool = False,
    ) -> dict[str, Any]:
        """Run full-sequence forward pass (100% `M6Policy`-compatible signature & return dict)."""
        B, T, C, _ = cv_feat.shape
        M, dev, dt = int(mv_feat.shape[2]), cv_feat.device, cv_feat.dtype
        if self.cfg.single_slot_mv:
            if state is not None:
                st_ms = state.ms_slots
                if st_ms != M:
                    raise ValueError(
                        f"M7DeepPolicy(single_slot_mv=True) requires state slot count Ms == M ({M}), got {st_ms}"
                    )
            use_compact = True
        elif state is not None:
            st_ms = state.ms_slots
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
                    f"M7DeepState slot count {st_ms} incompatible with M={M} (expected {M} or {2 * M})"
                )
        else:
            use_compact = bool(compact_ms)

        Ms = M if use_compact else (2 * M)
        N = C + Ms
        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(
            mv_feat, pair_prior, mv_mask, dual_mv, s_sign, compact_ms=use_compact
        )
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)

        h0 = (
            state.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous()
            if state is not None
            else torch.zeros(1, B * N, self.cfg.d_ch, device=dev, dtype=torch.float32)
        )
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).transpose(1, 2).reshape(B * N, T, self.cfg.d_ch).float(), h0)
        h_core = x0 + self.gru_out(g_out.to(dt).reshape(B, N, T, self.cfg.d_ch).transpose(1, 2))

        if self.ms_ema is not None:
            ms_delta, ms_st_n = self.ms_ema.forward_seq(
                x0, state=(state.ms_state if state is not None else None), mask=on
            )
            h = (h_core + ms_delta) * on[..., None]
        else:
            ms_st_n = None
            h = h_core * on[..., None]

        h_p0 = (
            torch.where(state.has_prev.to(dev)[:, None, None], state.prev_h.to(dev, dt), h[:, 0])
            if state is not None
            else h[:, 0]
        )
        dh = (h - torch.cat((h_p0[:, None], h[:, :-1]), dim=1)) * on[..., None]

        confirm_mask, excitation_u = self._extract_pipe_gates(mv_slot, mm_slot)
        need_sel_aux = bool(return_aux) and self.cfg.selective_graph
        edge_st_in = state.edge_state if state is not None else None
        if need_sel_aux:
            e_cm, d_cv, edge_st_n, z_pipe = self.edge_pipe.forward_seq(
                h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:],
                mv_slot, prior_slot, cv_mask, mm_slot, w_slot,
                edge_st_in, confirm_mask=confirm_mask, excitation_u=excitation_u, return_sel_logits=True,
                grad_ckpt=bool(grad_ckpt),
            )
            (
                h_cv_o, h_mv_o, e_cm_ref, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n, t_max_n,
                sel_c2m, sel_m2c,
            ) = self._run_graph_blocks_seq(
                h[:, :, :C] + d_cv, h[:, :, C:], e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, state,
                grad_ckpt=grad_ckpt, return_sel_logits=True,
            )
        else:
            e_cm, d_cv, edge_st_n = self.edge_pipe.forward_seq(
                h[:, :, :C], dh[:, :, :C], h[:, :, C:], dh[:, :, C:],
                mv_slot, prior_slot, cv_mask, mm_slot, w_slot,
                edge_st_in, confirm_mask=confirm_mask, excitation_u=excitation_u,
                grad_ckpt=bool(grad_ckpt),
            )
            (
                h_cv_o, h_mv_o, e_cm_ref, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n, t_max_n,
            ) = self._run_graph_blocks_seq(
                h[:, :, :C] + d_cv, h[:, :, C:], e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, state,
                grad_ckpt=grad_ckpt, return_sel_logits=False,
            )
            z_pipe = sel_c2m = sel_m2c = None

        mu_p, ls_p, a_can, a_pub = self._deep_readout(
            h_cv_o, h_mv_o, e_cm_ref, prior_slot[..., 2], cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot,
            use_compact=use_compact,
            grad_ckpt=bool(grad_ckpt) and self.training,
        )
        st_n = M7DeepState(
            gru_h=h_n.reshape(B, N, self.cfg.d_ch).detach(),
            prev_h=h[:, -1].float().detach(),
            ms_state=ms_st_n.detach() if ms_st_n is not None else None,
            edge_state=edge_st_n.detach(),
            has_prev=torch.ones(B, device=dev, dtype=torch.bool),
            step_count=(state.step_count if state is not None else 0) + T,
            t_k_ring=t_k_n,
            t_v_ring=t_v_n,
            t_filled=t_f_n.detach() if t_f_n is not None else None,
            t_ptr=t_ptr_n,
            t_all_full=t_af_n,
            t_min_filled=t_min_n,
            t_max_filled=t_max_n,
        )
        out: dict[str, Any] = {
            "mu_phys": mu_p,
            "log_std_phys": ls_p,
            "a_can": a_can,
            "a_pub": a_pub,
            "state": st_n,
        }
        if self.cfg.action_space == "box_v2":
            db_can = self._apply_box_v2(a_can)
            out["delta_box_can"] = db_can
            out["delta_box_pub"] = db_can * s_sign.float()
        if return_features:
            out["h_cv"] = h_cv_o
            if use_compact:
                out["h_mv_phys"] = h_mv_o * mv_mask[..., None].to(h_mv_o.dtype)
                out["e_cm_phys"] = e_cm_ref * (cv_mask[:, :, :, None] * mv_mask[:, :, None, :])[..., None].to(
                    e_cm_ref.dtype
                )
            else:
                h_mv_can = _swap_mv_slots(h_mv_o, s_sign, -2)
                e_cm_can = _swap_mv_slots(e_cm_ref, s_sign, -2)
                out["h_mv_phys"] = h_mv_can[:, :, :M, :] * mv_mask[..., None].to(h_mv_o.dtype)
                out["e_cm_phys"] = e_cm_can[:, :, :, :M, :] * (
                    cv_mask[:, :, :, None] * mv_mask[:, :, None, :]
                )[..., None].to(e_cm_ref.dtype)
        if need_sel_aux:
            assert z_pipe is not None and sel_c2m is not None and sel_m2c is not None
            aux_d: dict[str, Any] = {
                "sel_logits_pipe": z_pipe,
                "sel_logits_c2m": sel_c2m,
                "sel_logits_m2c": sel_m2c,
            }
            if self.edge_pipe.pipe_null is not None:
                aux_d["sel_null_pipe"] = self.edge_pipe.pipe_null
            if all(blk.null_c2m is not None for blk in self.blocks):
                aux_d["sel_null_c2m"] = torch.stack([blk.null_c2m for blk in self.blocks], dim=0)  # type: ignore[misc]
            m2c_nulls = [blk.null_m2c for blk in self.blocks if blk.null_m2c is not None]
            if m2c_nulls:
                aux_d["sel_null_m2c"] = torch.stack(m2c_nulls, dim=0)
            out["aux"] = aux_d
        return out

    def _step_pre_gru_core(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = cv_feat.shape
        N = C + 2 * mv_feat.shape[1]
        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(
            mv_feat, pair_prior, mv_mask, dual_mv, s_sign, compact_ms=False
        )
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        x_gru = self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float()
        return mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru

    def _step_pre_gru_compact_core(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = cv_feat.shape
        N = C + mv_feat.shape[1]
        mv_slot, prior_slot, mm_slot, w_slot = mv_feat, pair_prior, mv_mask, mv_mask
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        x_gru = self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float()
        return mv_slot, prior_slot, mm_slot, w_slot, x0, on, x_gru

    def _step_post_gru_inplace_impl(
        self,
        g_out: torch.Tensor,
        x0: torch.Tensor,
        on: torch.Tensor,
        mv_slot: torch.Tensor,
        prior_slot: torch.Tensor,
        mm_slot: torch.Tensor,
        w_slot: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        prev_h: torch.Tensor,
        has_prev: torch.Tensor,
        ms_e1: Optional[torch.Tensor],
        ms_e2: Optional[torch.Tensor],
        edge_bufs: tuple[torch.Tensor, ...],
        step_meta: torch.Tensor,
        dt: torch.dtype,
        t_k_lm: Optional[torch.Tensor] = None,
        t_v_lm: Optional[torch.Tensor] = None,
        t_f_n: Optional[torch.Tensor] = None,
        *,
        compact_ms: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Static-buffer tensor-cursor post-GRU step (zero Python cursors, 100% CUDA-Graph capture safe).

        `step_meta` is a 6-element `int64` GPU tensor: `[ptr, filled, rev_ptr, rev_filled, t_ptr, step_count]`.
        Calls raw uncompiled inner sub-kernels directly so CUDA Graph capture never conflicts with
        `compile_modules(seq=True, step=True)` hooks attached to `self`.
        """
        B, C = int(cv_mask.shape[0]), int(cv_mask.shape[1])
        N = int(x0.shape[1])
        dev = x0.device

        h_core = x0 + self.gru_out(g_out.to(dt).reshape(B, N, self.cfg.d_ch))
        if self.ms_ema is not None:
            assert ms_e1 is not None and ms_e2 is not None
            ms_delta, ms_st_n = self.ms_ema.step(
                x0, state=CascadedMSState(e1=ms_e1, e2=ms_e2), mask=on
            )
            h = (h_core + ms_delta) * on[..., None]
            ms_e1_n: Optional[torch.Tensor] = ms_st_n.e1
            ms_e2_n: Optional[torch.Tensor] = ms_st_n.e2
        else:
            h = h_core * on[..., None]
            ms_e1_n = ms_e2_n = None

        dh = (
            torch.where(has_prev.to(dev, torch.bool)[:, None, None], h - prev_h.to(dev, dt), torch.zeros_like(h))
            * on[..., None]
        )
        confirm_mask, excitation_u = self._extract_pipe_gates(mv_slot, mm_slot)

        ptr_t = step_meta[0:1]
        filled_t = step_meta[1]
        rev_ptr_t = step_meta[2:3]
        rev_filled_t = step_meta[3]
        t_ptr_t = step_meta[4:5]
        t0_t = step_meta[5:6]

        e_cm, d_cv = self.edge_pipe._forward_step_core_inplace(
            h[:, :C], dh[:, :C], h[:, C:], dh[:, C:],
            mv_slot, prior_slot, cv_mask, mm_slot, w_slot,
            confirm_mask, excitation_u,
            *edge_bufs,
            ptr_t, filled_t, rev_ptr_t, rev_filled_t,
        )

        x = torch.cat((h[:, :C] + d_cv, h[:, C:]), dim=1)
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

        mid_idx = self.cfg.mid_layer_idx
        ti = 0
        e_u = _unit_rms_edge(e_cm)
        for li, blk in enumerate(self.blocks):
            if li == mid_idx and self.mid_edge_refiner is not None:
                e_cm = self.mid_edge_refiner(x[:, :C], x[:, C:], e_cm, cv_mask, mm_slot)
                e_u = _unit_rms_edge(e_cm)
            if blk.temp_attn is not None:
                assert t_k_lm is not None and t_v_lm is not None
                x = blk.temp_attn._forward_step_core_inplace(
                    x, on_g, t_k_lm[ti], t_v_lm[ti], t_ptr_t, t0_t, step_mask
                )
                ti += 1
            x = blk._spatial_and_ffn_step_base(
                x, e_u, hp_slot, cv_mask, mm_slot, w_slot, on_g,
                key_log_mask, inv_c, inv_m, log_n,
            )

        x = self.final_norm(x) * on_g[..., None]
        h_cv_o = x[:, :C]
        h_mv_o = x[:, C:]

        if compact_ms:
            mu_p, ls_p, a_can, a_pub = self._deep_readout_compact_core(
                h_cv_o, h_mv_o, e_cm, hp_slot, cv_mask, mv_mask, s_sign
            )
        else:
            mu_p, ls_p, a_can, a_pub = self._deep_readout_dual_core(
                h_cv_o, h_mv_o, e_cm, hp_slot, cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot
            )
        return mu_p, ls_p, a_can, a_pub, h, ms_e1_n, ms_e2_n

    def step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        state: Optional[M7DeepState] = None,
        *,
        inplace_state: bool = False,
        compact_ms: bool = False,
    ) -> dict[str, Any]:
        """Run single-tick recurrent forward pass (deploy & online rollout, zero `.item()` syncs)."""
        B, C, _ = cv_feat.shape
        M, dev, dt = int(mv_feat.shape[1]), cv_feat.device, cv_feat.dtype
        fresh_state = state is None
        if self.cfg.single_slot_mv:
            if state is not None:
                st_ms = state.ms_slots
                if st_ms != M:
                    raise ValueError(
                        f"M7DeepPolicy(single_slot_mv=True) requires state slot count Ms == M ({M}), got {st_ms}"
                    )
            use_compact = True
        elif state is not None:
            st_ms = state.ms_slots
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
                    f"M7DeepState slot count {st_ms} incompatible with M={M} (expected {M} or {2 * M})"
                )
        else:
            use_compact = bool(compact_ms)

        Ms = M if use_compact else (2 * M)
        N = C + Ms
        mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(
            mv_feat, pair_prior, mv_mask, dual_mv, s_sign, compact_ms=use_compact
        )
        x0, on = self._embed_nodes(cv_feat, mv_slot, cv_mask, mm_slot)
        st = self.init_state(B, C, Ms, dev, torch.float32, kv_dtype=x0.dtype) if fresh_state else state
        assert st is not None
        eff_inplace = (bool(inplace_state) or fresh_state) and (not torch.is_grad_enabled())

        h0 = st.gru_h.to(dev, torch.float32).reshape(1, B * N, self.cfg.d_ch).contiguous()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_out, h_n = self.gru(self.gru_norm(x0).reshape(B * N, 1, self.cfg.d_ch).float(), h0)
        h_core = x0 + self.gru_out(g_out.to(dt).reshape(B, N, self.cfg.d_ch))

        if self.ms_ema is not None:
            ms_delta, ms_st_n = self.ms_ema.step(x0, state=st.ms_state, mask=on)
            h = (h_core + ms_delta) * on[..., None]
        else:
            ms_st_n = None
            h = h_core * on[..., None]

        dh = (
            torch.where(st.has_prev.to(dev, torch.bool)[:, None, None], h - st.prev_h.to(dev, dt), torch.zeros_like(h))
            * on[..., None]
        )
        confirm_mask, excitation_u = self._extract_pipe_gates(mv_slot, mm_slot)
        e_cm, d_cv, edge_st_n = self.edge_pipe.step(
            h[:, :C], dh[:, :C], h[:, C:], dh[:, C:],
            mv_slot, prior_slot, cv_mask, mm_slot, w_slot,
            st.edge_state, confirm_mask=confirm_mask, excitation_u=excitation_u, inplace_state=eff_inplace,
        )
        (
            h_cv_o, h_mv_o, e_cm_ref, t_k_n, t_v_n, t_f_n, t_ptr_n, t_af_n, t_min_n, t_max_n,
        ) = self._run_graph_blocks_step(
            h[:, :C] + d_cv, h[:, C:], e_cm, prior_slot[..., 2], cv_mask, mm_slot, w_slot, st,
            inplace_state=eff_inplace,
        )
        mu_p, ls_p, a_can, a_pub = self._deep_readout(
            h_cv_o, h_mv_o, e_cm_ref, prior_slot[..., 2], cv_mask, mv_mask, s_sign, dual_mv, mm_slot, w_slot,
            use_compact=use_compact,
        )

        if eff_inplace and st.has_prev.device == dev and st.has_prev.dtype == torch.bool:
            st.has_prev.fill_(True)
            has_prev_n = st.has_prev
        else:
            has_prev_n = torch.ones(B, device=dev, dtype=torch.bool)

        st_n = M7DeepState(
            gru_h=h_n.reshape(B, N, self.cfg.d_ch).detach(),
            prev_h=h.float().detach(),
            ms_state=ms_st_n.detach() if ms_st_n is not None else None,
            edge_state=edge_st_n.detach(),
            has_prev=has_prev_n,
            step_count=st.step_count + 1,
            t_k_ring=t_k_n,
            t_v_ring=t_v_n,
            t_filled=t_f_n.detach() if t_f_n is not None else None,
            t_ptr=t_ptr_n,
            t_all_full=t_af_n,
            t_min_filled=t_min_n,
            t_max_filled=t_max_n,
        )
        out: dict[str, Any] = {
            "mu_phys": mu_p,
            "log_std_phys": ls_p,
            "a_can": a_can,
            "a_pub": a_pub,
            "state": st_n,
        }
        if self.cfg.action_space == "box_v2":
            db_can = self._apply_box_v2(a_can)
            out["delta_box_can"] = db_can
            out["delta_box_pub"] = db_can * s_sign.float()
        return out

    def export_deploy_state_dict(self) -> dict[str, torch.Tensor]:
        return export_m7_deep_deploy_state_dict(self)

    def save_deploy_checkpoint(
        self,
        path: Union[str, Path],
        *,
        checkpoint_step: Optional[int] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        return save_m7_deep_checkpoint(self, path, checkpoint_step=checkpoint_step, meta=meta)

    @classmethod
    def load_deploy_checkpoint(
        cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu"
    ) -> tuple["M7DeepPolicy", dict[str, Any]]:
        return load_m7_deep_checkpoint(path, device=device)


# ==============================================================================
# 4. Analytical Parameter / FLOP Accounting & Deploy Checkpoint I/O
# ==============================================================================
def m7_deep_param_count(cfg_or_model: Union[M7DeepConfig, nn.Module]) -> int:
    if isinstance(cfg_or_model, nn.Module):
        return sum(p.numel() for p in cfg_or_model.parameters())
    with torch.device("meta"):
        return sum(p.numel() for p in M7DeepPolicy(cfg_or_model).parameters())


def m7_deep_param_breakdown(cfg_or_model: Union[M7DeepConfig, M7DeepPolicy]) -> dict[str, int]:
    """Return exact per-module parameter counts for `M7DeepPolicy` (zero memory via `meta` device)."""
    if isinstance(cfg_or_model, M7DeepPolicy):
        pol = cfg_or_model
    else:
        with torch.device("meta"):
            pol = M7DeepPolicy(cfg_or_model)

    def _cnt(mod: Optional[nn.Module]) -> int:
        return sum(p.numel() for p in mod.parameters()) if mod is not None else 0

    embed = _cnt(pol.cv_proj) + _cnt(pol.mv_proj) + pol.role_cv.numel() + pol.role_mv.numel()
    gru = _cnt(pol.gru_norm) + _cnt(pol.gru) + _cnt(pol.gru_out)
    ms_ema = _cnt(pol.ms_ema)
    edge_pipe = _cnt(pol.edge_pipe)
    temp_attn = sum(_cnt(blk.temp_attn) for blk in pol.blocks)
    two_hop = sum(_cnt(blk.two_hop) for blk in pol.blocks)
    mid_refiner = _cnt(pol.mid_edge_refiner)
    spatial_attn = sum(
        _cnt(blk.norm_attn) + _cnt(blk.norm_edge) + _cnt(blk.qkv_proj) + _cnt(blk.out_proj)
        + _cnt(blk.q_norm) + _cnt(blk.k_norm)
        + (blk.log_n_alpha.numel() if blk.log_n_alpha is not None else 0)
        + _cnt(blk.edge_to_bias_c2m) + _cnt(blk.edge_to_bias_m2c)
        + blk.prior_bias_c2m.numel() + blk.prior_bias_m2c.numel()
        + (blk.attn_sink_k.numel() if blk.attn_sink_k is not None else 0)
        + (blk.attn_sink_bias.numel() if blk.attn_sink_bias is not None else 0)
        for blk in pol.blocks
    )
    bipartite_msg = sum(
        _cnt(blk.norm_bi) + _cnt(blk.v_cv_proj) + _cnt(blk.msg_c2m_out)
        + _cnt(blk.v_mv_proj) + _cnt(blk.msg_m2c_out)
        + _cnt(blk.sel_c2m) + _cnt(blk.sel_m2c)
        + (blk.sel_prior_c2m.numel() if blk.sel_prior_c2m is not None else 0)
        + (blk.sel_prior_m2c.numel() if blk.sel_prior_m2c is not None else 0)
        + (blk.null_c2m.numel() if blk.null_c2m is not None else 0)
        + (blk.null_m2c.numel() if blk.null_m2c is not None else 0)
        for blk in pol.blocks
    )
    ffn = sum(_cnt(blk.norm_ffn) + _cnt(blk.ffn_gate_up) + _cnt(blk.ffn_down) for blk in pol.blocks)
    head = _cnt(pol.final_norm) + _cnt(pol.mu_head) + _cnt(pol.log_std_head)
    latent_readout = _cnt(pol.latent_readout)
    total = sum(p.numel() for p in pol.parameters())
    return {
        "total": total,
        "embed": embed,
        "gru": gru,
        "cascaded_ms": ms_ema,
        "edge_pipe": edge_pipe,
        "temp_attn": temp_attn,
        "two_hop": two_hop,
        "mid_refiner": mid_refiner,
        "spatial_attn": spatial_attn,
        "bipartite_msg": bipartite_msg,
        "ffn": ffn,
        "head": head,
        "latent_readout": latent_readout,
    }


def m7_deep_step_flops(
    cfg: M7DeepConfig,
    C: int,
    M: int,
    *,
    compact_ms: bool = True,
    window: Optional[int] = None,
) -> dict[str, int]:
    """Analytical single-step (`B=1, T=1`, full KV window) FLOP breakdown (`2 * MACs`) for `M7DeepPolicy`."""
    d, de, L, H, dff = cfg.d_ch, cfg.d_edge, cfg.n_layers, cfg.n_heads, cfg.d_ff
    dh, H_kv = cfg.head_dim, cfg.n_kv_heads
    W = int(window if window is not None else cfg.temp_window)
    Ms = M if (bool(compact_ms) or bool(cfg.single_slot_mv)) else (2 * M)
    N = C + Ms

    # Embeddings
    fl_embed = 2 * (C * cfg.cf_dim * d + Ms * cfg.mf_dim * d)
    # GRU (1-layer FP32) + gru_out
    fl_gru = 2 * N * (3 * d * (d + d) + d * d)
    # CascadedMSVelocityEMA (d_ms = d // 4)
    d_ms = max(16, ((d // 4) // 4) * 4)
    fl_ms = 2 * N * (d * d_ms + 3 * d_ms * d) if cfg.use_cascaded_ms else 0

    # BiCausalNormEdgePipe (exact box+Haar forward taps + reverse taps)
    lag_bins = resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=cfg.max_lag)
    ml_eff = max(hi for _, hi in lag_bins)
    _, _, haar_idx = build_haar_lag_basis(lag_bins, ml_eff, haar_min_width=cfg.haar_min_width)
    n_fwd_taps = len(lag_bins) + len(haar_idx)
    n_rev = len(cfg.rev_lags)
    d_fwd = n_fwd_taps * cfg.k_per_bin
    d_rev = n_rev * cfg.k_rev
    d_pipe = n_fwd_taps * cfg.k_pipe
    de_odd = de // 2
    de_even = de - de_odd
    c_odd = 2 * (d_fwd + d_rev) + 1
    c_even = c_odd + 6
    fl_ep_proj = 2 * (
        C * (2 * d * d_fwd + d + 2 * d * cfg.k_rev)
        + Ms * (2 * d * cfg.k_per_bin + 2 * d * d_rev + cfg.mf_dim * cfg.k_pipe + d)
    )
    fl_ep_lag = 2 * Ms * ml_eff * n_fwd_taps * (cfg.k_per_bin + cfg.k_pipe + 2)
    fl_ep_edge = 2 * C * Ms * (
        c_odd * de_odd + c_even * de_even + de_even * de_odd + de_odd * de_odd + de_even * de_even
        + 3 * de_even * de_even + de_even * de_even + 3 * de_even * de_odd + de_odd * de_odd
        + (de_even if cfg.selective_graph else 0)
    )
    fl_ep_pipe = 2 * (C * Ms * de_odd * d_pipe + C * Ms * d_pipe + C * (d_pipe * d + d * d))
    fl_edge_pipe = fl_ep_proj + fl_ep_lag + fl_ep_edge + fl_ep_pipe

    # Temporal attention (n_temp layers, full window W)
    n_temp = cfg.n_temp_layers
    fl_temp_1 = 2 * N * (d * d + 2 * d * (H_kv * dh) + d * d + 2 * H * W * dh)
    fl_temp = n_temp * fl_temp_1

    # Spatial attention (all L layers)
    n_keys = N + (1 if cfg.selective_graph else 0)
    fl_sp_1 = 2 * (N * 4 * d * d + 2 * H * N * n_keys * dh + 2 * C * Ms * de * H)
    fl_spatial = L * fl_sp_1

    # Two-hop shared-neighbor bias (all L layers)
    r_th = min(32, max(8, de // 8))
    fl_th_1 = 2 * (2 * C * Ms * de * r_th + C * Ms * Ms * r_th + C * C * Ms * r_th + (Ms * Ms + C * C) * r_th * H)
    fl_two_hop = (L * fl_th_1) if cfg.use_two_hop else 0

    # Mid-edge refiner (1 layer at L // 2)
    fl_mid = (
        2 * (C * d * de + Ms * d * de + C * Ms * (3 * de * de + de * de + 3 * de * de))
        if (cfg.use_mid_refiner and L >= 2)
        else 0
    )

    # Bipartite messages + SwiGLU FFN (respecting pruned last-layer CV tail!)
    fl_c2m_1 = 2 * (C * d * de + C * Ms * de + Ms * de * d)
    fl_m2c_1 = 2 * (Ms * d * de + C * Ms * de + C * de * d)
    n_m2c_layers = (L - 1) if cfg.skip_cv_tail else L
    fl_bi = L * fl_c2m_1 + n_m2c_layers * fl_m2c_1

    fl_ffn_full = 2 * N * 3 * d * dff
    fl_ffn_mv = 2 * Ms * 3 * d * dff
    fl_ffn = ((L - 1) * fl_ffn_full + fl_ffn_mv) if cfg.skip_cv_tail else (L * fl_ffn_full)

    # Head + TwoIterLatentReadout
    d_ro = min(256, d)
    d_ero = min(128, de)
    r_att = min(16, max(4, d_ero // 4))
    fl_head = 2 * Ms * (d * d_ro + d_ro + d)
    if cfg.use_latent_readout:
        fl_ro_pre = 2 * (
            C * d * d_ro
            + Ms * d * d_ro
            + C * Ms * (2 * de * d_ero + de * r_att + 2 * r_att * 4 + (de if cfg.selective_graph else 0))
        )
        fl_ro_iter = 2 * (
            Ms * (d_ro + 1) * d_ero
            + C * Ms * d_ero
            + C * ((d_ro + d_ero) * d_ro + d_ro * d_ro + d_ro * d_ero + d_ro * 4 + d_ro)
            + 2 * C * Ms * d_ro
            + Ms * (2 * d_ro * d_ero + d_ero * d_ero + d_ero * (2 * d_ero))
            + C * Ms * d_ero
            + Ms * ((d_ro + d_ero + 1) * d_ro + d_ero * d_ro + d_ro * d_ro + d_ro)
        )
        fl_ro = fl_ro_pre + cfg.n_readout_iters * fl_ro_iter
    else:
        fl_ro = 0

    total = fl_embed + fl_gru + fl_ms + fl_edge_pipe + fl_temp + fl_spatial + fl_two_hop + fl_mid + fl_bi + fl_ffn + fl_head + fl_ro
    return {
        "total": total,
        "embed": fl_embed,
        "gru": fl_gru,
        "cascaded_ms": fl_ms,
        "edge_pipe": fl_edge_pipe,
        "temp_attn": fl_temp,
        "spatial_attn": fl_spatial,
        "two_hop": fl_two_hop,
        "mid_refiner": fl_mid,
        "bipartite_msg": fl_bi,
        "ffn": fl_ffn,
        "head": fl_head,
        "latent_readout": fl_ro,
    }


def m7_deep_model_name(cfg_or_model: Union[M7DeepConfig, M7DeepPolicy]) -> str:
    n_p = m7_deep_param_count(cfg_or_model)
    pm = float(n_p) / 1e6
    tag = f"{int(round(pm))}M" if pm >= 0.95 else f"{pm:.1f}M"
    return f"AIO M.7.{tag}.Deep"


def export_m7_deep_deploy_state_dict(policy: M7DeepPolicy) -> dict[str, torch.Tensor]:
    if not isinstance(policy, M7DeepPolicy):
        raise TypeError(f"export_m7_deep_deploy_state_dict expects M7DeepPolicy, got {type(policy).__name__}")
    return _assert_clean_m6_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})


def save_m7_deep_checkpoint(
    policy: M7DeepPolicy,
    path: Union[str, Path],
    *,
    checkpoint_step: Optional[int] = None,
    meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": M7_DEEP_ARCH_VERSION,
        "model_name": m7_deep_model_name(policy),
        "params": m7_deep_param_count(policy),
        "config": policy.cfg.to_dict(),
        "state_dict": export_m7_deep_deploy_state_dict(policy),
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


def load_m7_deep_checkpoint(
    path: Union[str, Path], device: Union[str, torch.device] = "cpu"
) -> tuple[M7DeepPolicy, dict[str, Any]]:
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"M.7-Deep deploy checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint in {ckpt_path}, got {type(raw).__name__}")
    for top_k in raw:
        if any(frag in str(top_k).lower() for frag in (*FORBIDDEN_DEPLOY_KEY_FRAGMENTS, "optimizer", "wrapper", "ema_state")):
            raise ValueError(f"Checkpoint {ckpt_path} contains forbidden training-only section {top_k!r}")
    cfg_raw = raw.get("config") if isinstance(raw.get("config"), Mapping) else raw.get("m7_deep_cfg")
    if not isinstance(cfg_raw, Mapping) or "state_dict" not in raw:
        raise ValueError(f"Checkpoint {ckpt_path} missing required 'config' or 'state_dict'")
    cfg = M7DeepConfig.from_dict(cfg_raw)
    pol = M7DeepPolicy(cfg)
    pol.load_state_dict(_assert_clean_m6_state_dict(raw["state_dict"]), strict=True)
    pol.to(torch.device(device)).eval()
    return pol, {
        "arch": str(raw.get("arch") or M7_DEEP_ARCH_VERSION),
        "model_name": str(raw.get("model_name") or m7_deep_model_name(pol)),
        "params": int(raw.get("params") or m7_deep_param_count(pol)),
        "checkpoint_step": raw.get("checkpoint_step"),
        "config": cfg.to_dict(),
        "path": str(ckpt_path),
    }


__all__ = [
    "DeepCoupledGraphBlock",
    "M7DeepConfig",
    "M7DeepPolicy",
    "M7DeepState",
    "M7_DEEP_ARCH_VERSION",
    "M7_DEEP_SIZES",
    "cat_m7_deep_states",
    "export_m7_deep_deploy_state_dict",
    "load_m7_deep_checkpoint",
    "m7_deep_model_name",
    "m7_deep_param_breakdown",
    "m7_deep_param_count",
    "m7_deep_step_flops",
    "save_m7_deep_checkpoint",
]
