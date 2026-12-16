"""AIO M.3 (`OmniFound`): Pure-Neural Predictive-Surprise Self-Adapting Universal APC Foundation Model.

Constitutional deployment guarantees:
  - `AIOM3Net` + `AIOM3Controller` is ONE standalone pure neural network mapping public `Obs`
    history directly to valve move increments `a_t in [-1, 1]^{nmv}`.
  - ZERO formulas at deploy: no PID, no RLS, no DMC/MPC solver, no Kalman/Smith equations,
    no privileged inputs or auxiliary heads (`_contains_forbidden_ref(ctl) is None`).
  - Three generational pure-neural breakthroughs over `AIO M.2` (`OmniPlan`):
      1. `CausalSurpriseModuleM3` (Deployable Predictive-Coding Innovation Loop): predicts
         expected 1-step public CV innovation `dy_hat_0[t]` from Layer-0 causal state
         `(h_cv0[t-1], z_pair0[t-1])`, realized public MV step `du_slew_can[t]`, and in-flight
         MV pipe `m_bins[t]`, then feeds pure-neural prediction surprise
         `e_surp[t] = symlog(dy_obs[t] - dy_hat_0[t])` directly into CV tokens BEFORE all
         Transformer blocks & `pair_mem_mid` & `LatentMPCPlanner`. Instant step-1 regime-shift,
         fault, and model-mismatch detection with 100% parallel `forward_seq == forward_step` parity!
      2. `DeployableWorldHeadM3` (Pre-Calibrated Built-In Public World Predictor): lightweight
         pure-neural multi-horizon public CV delta head `[dy_{+1}, dy_{+4}, dy_{+16}]` trained
         across the entire universal pretraining corpus so on-site zero-Oracle Test-Time Training
         (`OnlineFieldLearner`) works from step 0 with zero cold-start world-model warm-up!
      3. `ScaleAwareLatentMPCPlannerM3`: extends `LatentMPCPlannerM2` with public unit-/permutation-
         invariant plant-scale context `[log1p(ncv), log1p(nmv), log((ncv+1)/(nmv+1))]` modulating
         plant-wide damping seamlessly from `1x1` / `4x2` SISO loops up to `48x20`+ giant MIMO units.

Canonical named configurations (strictly `AIO M.<ver>.<params>.<feature>`):
  - `AIO M.3.32M.OmniFound`: `d=384, n_layers=8, n_heads=8, d_pair=48, n_plan_iters=3`
  - `AIO M.3.55M.OmniFound`: `d=448, n_layers=10, n_heads=8, d_pair=64, n_plan_iters=3`
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from aio.dense_apc import MAX_ROPE_POS, RMSNorm, symlog
from aio.dense_v3 import (
    DEFAULT_LAGS_V3,
    LOG_STD_MAX,
    LOG_STD_MIN,
    AxialPairMixV3,
    LayerCacheV3,
    NeuralMVGramV3,
    PairRefinerV3,
    SpatioTemporalBlockV3,
)
from aio.m2_net import (
    CF_M2,
    MF_M2,
    MF_M3,
    SLEW_COORD_CAPPED_V1,
    SLEW_COORD_NOMINAL_V2,
    VALID_SLEW_COORD_VERSIONS,
    AuxWorldHeadsM2,
    CascadedEMACache,
    CascadedMultiScaleMemoryM2,
    GaplessLagPairMemoryM2,
    GaplessPairCache,
    LatentMPCPlannerM2,
    NeuralPipelineMemoryM2,
    NonFiniteObservationError,
    PipeRingCache,
    _clean_state_dict_m2,
    _expand_gapless_pair_to_dual,
    check_encoded_obs_finite,
    _expand_gru_h_to_dual,
    _expand_layer_cache_to_dual,
    _pad_and_place_mv_slots,
    _physical_slots,
    _planner_slots,
    _swap_mv_slots,
    collapse_dual_mv_tensor,
    encode_public_obs_m2,
    encode_public_obs_m2_dual,
    expand_dual_mv_inputs,
    parse_grad_ckpt_mode,
    resolve_lag_bins,
    resolve_mv_unit_slew,
)
from hflash.protocol.obs import Obs, PublicSpec


# ==============================================================================
# 1. Deployable Pure-Neural Causal Predictive-Coding Surprise Loop (`CausalSurpriseModuleM3`)
# ==============================================================================
@dataclass
class SurpriseCacheM3:
    prev_hcv: torch.Tensor  # (B, ncv, d)
    prev_zp: torch.Tensor   # (B, ncv, nmv, d_pair)
    has_prev: bool


SURPRISE_NORM_LEGACY_V1: str = "legacy_v1"
SURPRISE_NORM_V2: str = "norm_v2"
VALID_SURPRISE_NORM_VERSIONS: tuple[str, ...] = (SURPRISE_NORM_LEGACY_V1, SURPRISE_NORM_V2)


class CausalSurpriseModuleM3(nn.Module):
    """Pure-neural Layer-0 predictive-coding innovation / surprise loop (100% parallel in `T`, zero formulas).

    Strictly causal: at step `t`, uses ONLY `(h_cv0[t-1], z_pair0[t-1])` from history `<= t-1`
    plus current public realized MV move `du_slew_can[t]` (`mv_feat[..., 8]`) and causal in-flight
    MV history `m_bins_flat[t]` to predict expected 1-step public CV innovation `dy_hat_0[t]`,
    then injects `symlog(dy_obs_pub[t] - dy_hat_0[t])` directly into CV tokens ahead of the
    Transformer trunk. Bit-exact `forward_seq == forward_step (<1e-4)`.
    """

    def __init__(
        self,
        d: int,
        d_pair: int,
        d_pipe: int,
        max_dy: float = 6.0,
        *,
        norm_version: str = SURPRISE_NORM_V2,
    ) -> None:
        super().__init__()
        nv = str(norm_version).strip().lower()
        if nv not in VALID_SURPRISE_NORM_VERSIONS:
            raise ValueError(
                f"Unsupported surprise_norm_version={norm_version!r}; expected one of {VALID_SURPRISE_NORM_VERSIONS}"
            )
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.d_pipe = int(d_pipe)
        self.max_dy = float(max_dy)
        self.norm_version: str = nv
        self._inv_sqrt_pipe: float = 1.0 / (float(max(1, self.d_pipe)) ** 0.5)

        self.h_norm = RMSNorm(self.d)
        self.z_norm = RMSNorm(self.d_pair)
        self.drift_mlp = nn.Sequential(nn.Linear(self.d, self.d // 4), nn.SiLU(), nn.Linear(self.d // 4, 1))
        self.edge_mlp = nn.Sequential(nn.Linear(self.d_pair, self.d_pair), nn.SiLU(), nn.Linear(self.d_pair, 1))
        self.pipe_w = nn.Linear(self.d_pair, self.d_pipe, bias=False)

        nn.init.normal_(self.drift_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.drift_mlp[-1].bias)
        nn.init.normal_(self.edge_mlp[-1].weight, std=0.04)
        nn.init.zeros_(self.edge_mlp[-1].bias)
        nn.init.normal_(self.pipe_w.weight, std=0.03)

        self.surp_out = nn.Sequential(
            nn.Linear(3, self.d // 2),
            RMSNorm(self.d // 2),
            nn.SiLU(),
            nn.Linear(self.d // 2, self.d),
        )
        nn.init.zeros_(self.surp_out[-1].weight)
        nn.init.zeros_(self.surp_out[-1].bias)

    def _predict_and_encode(
        self,
        h_cv_prev: torch.Tensor,
        z_pair_prev: torch.Tensor,
        m_bins_flat: torch.Tensor,
        du_slew_can: torch.Tensor,
        dy_obs_pub: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        has_prev_mask: torch.Tensor,
        *,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Shapes: (B, T, ncv, d), (B, T, ncv, M_slots, d_pair), (B, T, M_slots, d_pipe), ...
        dt = h_cv_prev.dtype
        w_m = mm if mv_weight is None else mv_weight
        pm = (cm[..., :, None] * mm[..., None, :]).float()
        drift = self.drift_mlp(self.h_norm(h_cv_prev))[..., 0].float()
        zn = self.z_norm(z_pair_prev)
        ew = self.edge_mlp(zn)[..., 0].float() * pm
        pw = self.pipe_w(zn).float() * pm[..., None]

        if self.norm_version == SURPRISE_NORM_V2:
            # Size-invariant scaling across 4x2..48x20+ and dual-MV splitting (`sum(w_m)` == active physical nmv),
            # matching MultiScalePipeMem's `symlog` compression so `l_surp` gradients never explode with `nmv * d_pipe`.
            n_mv_eff = w_m.float().sum(dim=-1).clamp_min(1.0)
            inv_sqrt_mv = n_mv_eff.rsqrt()[..., None]
            act_eff = torch.einsum("btij,btj->bti", ew, (du_slew_can * w_m).float()) * inv_sqrt_mv
            m_comp = symlog(m_bins_flat.float()) * w_m.float()[..., None]
            pipe_eff = torch.einsum("btijd,btjd->bti", pw, m_comp) * (inv_sqrt_mv * self._inv_sqrt_pipe)
        else:
            act_eff = torch.einsum("btij,btj->bti", ew, (du_slew_can * w_m).float())
            pipe_eff = torch.einsum("btijd,btjd->bti", pw, (m_bins_flat * w_m[..., None]).float())
        raw = drift + act_eff + pipe_eff
        valid = cm.float() * has_prev_mask.float()
        dy_hat = self.max_dy * torch.tanh(raw / self.max_dy) * valid
        dy_obs_f = dy_obs_pub.float()
        dy_obs_ok = (valid > 0.5) & torch.isfinite(dy_obs_f)
        dy_obs_safe = torch.where(dy_obs_ok, dy_obs_f, torch.zeros_like(dy_obs_f))
        e_surp = torch.where(dy_obs_ok, symlog((dy_obs_safe - dy_hat).clamp(-50.0, 50.0)), torch.zeros_like(dy_hat))
        surp_in = torch.stack((e_surp, e_surp.abs(), dy_hat), dim=-1).to(dt)
        delta_h = self.surp_out(surp_in) * valid.to(dt)[..., None]
        return delta_h, dy_hat, e_surp

    def forward_seq(
        self,
        h_cv0: torch.Tensor,
        z_pair0: torch.Tensor,
        m_bins_flat: torch.Tensor,
        du_slew_can: torch.Tensor,
        dy_obs_pub: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        *,
        state0: Optional[SurpriseCacheM3] = None,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, SurpriseCacheM3]:
        B, T, ncv, _ = h_cv0.shape
        dev, dt = h_cv0.device, h_cv0.dtype
        if state0 is not None and state0.has_prev:
            h_prev = torch.cat((state0.prev_hcv[:, None].to(device=dev, dtype=dt), h_cv0[:, :-1]), dim=1)
            z_prev = torch.cat((state0.prev_zp[:, None].to(device=dev, dtype=dt), z_pair0[:, :-1]), dim=1)
            has_prev = torch.ones(B, T, ncv, device=dev, dtype=torch.float32)
        else:
            h_prev = torch.cat((torch.zeros_like(h_cv0[:, :1]), h_cv0[:, :-1]), dim=1)
            z_prev = torch.cat((torch.zeros_like(z_pair0[:, :1]), z_pair0[:, :-1]), dim=1)
            has_prev = torch.ones(B, T, ncv, device=dev, dtype=torch.float32)
            has_prev[:, 0] = 0.0

        delta_h, dy_hat, e_surp = self._predict_and_encode(
            h_prev, z_prev, m_bins_flat, du_slew_can, dy_obs_pub, cm, mm, has_prev, mv_weight=mv_weight
        )
        end_cache = SurpriseCacheM3(
            prev_hcv=h_cv0[:, -1].detach(),
            prev_zp=z_pair0[:, -1].detach(),
            has_prev=True,
        )
        return delta_h, dy_hat, e_surp, end_cache

    def forward_step(
        self,
        h_cv0: torch.Tensor,
        z_pair0: torch.Tensor,
        m_bins_flat: torch.Tensor,
        du_slew_can: torch.Tensor,
        dy_obs_pub: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        state0: Optional[SurpriseCacheM3],
        *,
        mv_weight: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, SurpriseCacheM3]:
        B, _, ncv, _ = h_cv0.shape
        dev, dt = h_cv0.device, h_cv0.dtype
        if state0 is not None and state0.has_prev:
            h_prev = state0.prev_hcv[:, None].to(device=dev, dtype=dt)
            z_prev = state0.prev_zp[:, None].to(device=dev, dtype=dt)
            has_prev = torch.ones(B, 1, ncv, device=dev, dtype=torch.float32)
        else:
            h_prev = torch.zeros_like(h_cv0)
            z_prev = torch.zeros_like(z_pair0)
            has_prev = torch.zeros(B, 1, ncv, device=dev, dtype=torch.float32)

        delta_h, dy_hat, e_surp = self._predict_and_encode(
            h_prev, z_prev, m_bins_flat, du_slew_can, dy_obs_pub, cm, mm, has_prev, mv_weight=mv_weight
        )
        next_cache = SurpriseCacheM3(
            prev_hcv=h_cv0[:, 0].detach(),
            prev_zp=z_pair0[:, 0].detach(),
            has_prev=True,
        )
        return delta_h, dy_hat, e_surp, next_cache


# ==============================================================================
# 2. Pre-Calibrated Deployable Multi-Horizon Public World Predictor (`DeployableWorldHeadM3`)
# ==============================================================================
WORLD_PRED_UNITS_BAND: str = "band"
WORLD_PRED_UNITS_TOL: str = "tol"
VALID_WORLD_PRED_UNITS: tuple[str, ...] = (WORLD_PRED_UNITS_BAND, WORLD_PRED_UNITS_TOL)
M3_POLICY_CFG_VERSION: int = 2


def resolve_aio_m3_policy_cfg(
    raw_cfg: Mapping[str, Any],
    *,
    from_checkpoint: bool = True,
    ckpt_arch: Optional[str] = None,
) -> dict[str, Any]:
    """Single shared versioned config reader for `AIOM3Net` across load, resume, dev_val, export, and field adapt (#269).

    Rules:
      - Normalizes `lags` and `lag_bins` into canonical integer tuples.
      - Explicit `world_pred_units` (`'band'` or `'tol'`) is ALWAYS validated and preserved verbatim.
      - Missing/`None` `world_pred_units` infers legacy `'tol'` ONLY when loading an existing M.3
        checkpoint (`from_checkpoint=True`); fresh instantiation defaults to `'band'`.
    """
    if not isinstance(raw_cfg, Mapping):
        raise TypeError(f"Expected policy_cfg mapping, got {type(raw_cfg).__name__}")
    if ckpt_arch is not None:
        arch_s = str(ckpt_arch).strip().lower()
        if arch_s and ("m3" not in arch_s):
            raise ValueError(f"Expected M.3 checkpoint arch, got {ckpt_arch!r}")
    cfg = dict(raw_cfg)
    if "lag_bins" in cfg and cfg["lag_bins"] is not None:
        cfg["lag_bins"] = tuple((int(a), int(b)) for a, b in cfg["lag_bins"])
    if "lags" in cfg and cfg["lags"] is not None:
        cfg["lags"] = tuple(int(x) for x in cfg["lags"])
    raw_units = cfg.get("world_pred_units")
    if raw_units is None:
        cfg["world_pred_units"] = WORLD_PRED_UNITS_TOL if from_checkpoint else WORLD_PRED_UNITS_BAND
    else:
        wp_units = str(raw_units).strip().lower()
        if wp_units not in VALID_WORLD_PRED_UNITS:
            raise ValueError(
                f"Unsupported world_pred_units={raw_units!r}; expected one of {VALID_WORLD_PRED_UNITS}"
            )
        cfg["world_pred_units"] = wp_units
    raw_mv_in = cfg.get("d_mv_in")
    if raw_mv_in is None:
        cfg["d_mv_in"] = MF_M2 if from_checkpoint else MF_M3
    else:
        mv_in_i = int(raw_mv_in)
        if mv_in_i not in (MF_M2, MF_M3):
            raise ValueError(f"Unsupported d_mv_in={raw_mv_in!r}; expected {MF_M2} or {MF_M3}")
        cfg["d_mv_in"] = mv_in_i
    raw_use_belief = cfg.get("use_belief")
    if raw_use_belief is None:
        cfg["use_belief"] = False if from_checkpoint else True
    else:
        cfg["use_belief"] = bool(raw_use_belief)
    raw_use_sched = cfg.get("use_schedule")
    cfg["use_schedule"] = False if raw_use_sched is None else bool(raw_use_sched)
    if "schedule_max_events" in cfg and cfg["schedule_max_events"] is not None:
        cfg["schedule_max_events"] = int(cfg["schedule_max_events"])
    if "d_belief_node" in cfg and cfg["d_belief_node"] is not None:
        cfg["d_belief_node"] = int(cfg["d_belief_node"])
    if "d_belief_edge" in cfg and cfg["d_belief_edge"] is not None:
        cfg["d_belief_edge"] = int(cfg["d_belief_edge"])
    raw_scv = cfg.get("slew_coord_version")
    if raw_scv is None:
        cfg["slew_coord_version"] = SLEW_COORD_CAPPED_V1 if from_checkpoint else SLEW_COORD_NOMINAL_V2
    else:
        scv = str(raw_scv).strip().lower()
        if scv not in VALID_SLEW_COORD_VERSIONS:
            raise ValueError(
                f"Unsupported slew_coord_version={raw_scv!r}; expected one of {VALID_SLEW_COORD_VERSIONS}"
            )
        cfg["slew_coord_version"] = scv
    raw_snv = cfg.get("surprise_norm_version")
    if raw_snv is None:
        cfg["surprise_norm_version"] = SURPRISE_NORM_LEGACY_V1 if from_checkpoint else SURPRISE_NORM_V2
    else:
        snv = str(raw_snv).strip().lower()
        if snv not in VALID_SURPRISE_NORM_VERSIONS:
            raise ValueError(
                f"Unsupported surprise_norm_version={raw_snv!r}; expected one of {VALID_SURPRISE_NORM_VERSIONS}"
            )
        cfg["surprise_norm_version"] = snv
    return cfg


def validate_aio_m3_surprise_norm_version(net: nn.Module, *, label: str = "AIOM3Net") -> str:
    """Verify `net.surprise_norm_version` and `net.surprise_mod.norm_version` are valid and strictly aligned."""
    raw = getattr(net, "_orig_mod", net)
    net_v = str(getattr(raw, "surprise_norm_version", SURPRISE_NORM_LEGACY_V1)).strip().lower()
    mod = getattr(raw, "surprise_mod", None)
    mod_v = str(getattr(mod, "norm_version", SURPRISE_NORM_LEGACY_V1)).strip().lower() if mod is not None else net_v
    if net_v not in VALID_SURPRISE_NORM_VERSIONS:
        raise ValueError(
            f"{label}: invalid surprise_norm_version={getattr(raw, 'surprise_norm_version', None)!r}; "
            f"expected one of {VALID_SURPRISE_NORM_VERSIONS}"
        )
    if mod_v not in VALID_SURPRISE_NORM_VERSIONS:
        raise ValueError(
            f"{label}: invalid surprise_mod.norm_version={getattr(mod, 'norm_version', None)!r}; "
            f"expected one of {VALID_SURPRISE_NORM_VERSIONS}"
        )
    if net_v != mod_v:
        raise ValueError(
            f"{label}: surprise_norm_version ({net_v!r}) != surprise_mod.norm_version ({mod_v!r})"
        )
    return net_v


def migrate_aio_m3_surprise_norm_to_v2(
    policy: "AIOM3Net",
    *,
    policy_ema: Optional["AIOM3Net"] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    at_iter: Optional[int] = None,
) -> dict[str, Any]:
    """Explicit, auditable migration of a legacy `CausalSurpriseModuleM3` (`legacy_v1`) to size-invariant `norm_v2`.

    Preserves all trained weights (zero-shot action shift < 1% MAE on trained M.3 models) while:
      1. Switching `policy.surprise_norm_version` & `policy.surprise_mod.norm_version` to `'norm_v2'`.
      2. Mirroring `'norm_v2'` onto `policy_ema` so EMA never mixes coordinate conventions.
      3. Clearing stale inflated optimizer moments ONLY for `surprise_mod` and `pipe_mem.mv_proj`
         so Adam immediately adapts at the well-conditioned `norm_v2` gradient scale without disturbing
         the rest of the network's optimizer state.
    """
    cur_v = validate_aio_m3_surprise_norm_version(policy, label="policy")
    if policy_ema is not None:
        ema_v = validate_aio_m3_surprise_norm_version(policy_ema, label="policy_ema")
        if ema_v != cur_v:
            raise ValueError(f"M.3 surprise_norm migration mismatch: policy={cur_v!r} != policy_ema={ema_v!r}")
    if cur_v == SURPRISE_NORM_V2:
        return {
            "migrated": False,
            "from_version": cur_v,
            "to_version": SURPRISE_NORM_V2,
            "method": "noop",
            "cleared_opt_state_tensors": 0,
            "at_iter": at_iter,
        }
    raw_pol = getattr(policy, "_orig_mod", policy)
    raw_pol.surprise_norm_version = SURPRISE_NORM_V2
    raw_pol.surprise_mod.norm_version = SURPRISE_NORM_V2
    if policy_ema is not None:
        raw_ema = getattr(policy_ema, "_orig_mod", policy_ema)
        raw_ema.surprise_norm_version = SURPRISE_NORM_V2
        raw_ema.surprise_mod.norm_version = SURPRISE_NORM_V2
    cleared_opt = 0
    if opt is not None:
        target_params: list[nn.Parameter] = list(raw_pol.surprise_mod.parameters())
        pipe_mem = getattr(raw_pol, "pipe_mem", None)
        mv_proj = getattr(pipe_mem, "mv_proj", None) if pipe_mem is not None else None
        if mv_proj is not None:
            target_params.extend(list(mv_proj.parameters()))
        seen_ids: set[int] = set()
        for p in target_params:
            if id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            if p in opt.state:
                opt.state.pop(p, None)
                cleared_opt += 1
    validate_aio_m3_surprise_norm_version(policy, label="migrated policy")
    if policy_ema is not None:
        validate_aio_m3_surprise_norm_version(policy_ema, label="migrated policy_ema")
    return {
        "migrated": True,
        "from_version": cur_v,
        "to_version": SURPRISE_NORM_V2,
        "method": "in_place_norm_v2_with_surprise_opt_reset",
        "cleared_opt_state_tensors": cleared_opt,
        "at_iter": at_iter,
    }


def validate_aio_m3_world_pred_units(net: nn.Module, *, label: str = "AIOM3Net") -> str:
    """Verify `net.world_pred_units` and `net.world_pred.output_units` are valid and strictly aligned (#269)."""
    raw = getattr(net, "_orig_mod", net)
    net_units = str(getattr(raw, "world_pred_units", "")).strip().lower()
    head = getattr(raw, "world_pred", None)
    head_units = str(getattr(head, "output_units", "")).strip().lower() if head is not None else ""
    if net_units not in VALID_WORLD_PRED_UNITS:
        raise ValueError(
            f"{label}: invalid world_pred_units={getattr(raw, 'world_pred_units', None)!r}; "
            f"expected one of {VALID_WORLD_PRED_UNITS}"
        )
    if head_units not in VALID_WORLD_PRED_UNITS:
        raise ValueError(
            f"{label}: invalid world_pred.output_units={getattr(head, 'output_units', None)!r}; "
            f"expected one of {VALID_WORLD_PRED_UNITS}"
        )
    if net_units != head_units:
        raise ValueError(
            f"{label}: world_pred_units ({net_units!r}) != world_pred.output_units ({head_units!r})"
        )
    return net_units


def migrate_aio_m3_world_pred_to_band(
    policy: "AIOM3Net",
    *,
    policy_ema: Optional["AIOM3Net"] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    at_iter: Optional[int] = None,
) -> dict[str, Any]:
    """Explicit, auditable migration of a legacy `'tol'` M.3 world head to `'band'` units (#269).

    Never silently renames trained `dy/tol` weights as `dy/band` (conversion depends on per-channel,
    per-step `tol / band`). Instead:
      1. Resets `policy.world_pred` in-place to a fresh `DeployableWorldHeadM3(..., output_units='band')`
         and updates `policy.world_pred_units = 'band'`.
      2. Mirrors the freshly reset `world_pred` head & `'band'` unit onto `policy_ema` so EMA never
         blends legacy `tol` weights into `band` coordinates.
      3. Clears optimizer state entries for `policy.world_pred.parameters()` so stale `tol` moments
         never corrupt recalibration.
    """
    cur_u = validate_aio_m3_world_pred_units(policy, label="policy")
    if policy_ema is not None:
        ema_u = validate_aio_m3_world_pred_units(policy_ema, label="policy_ema")
        if ema_u != cur_u:
            raise ValueError(f"M.3 migration unit mismatch: policy={cur_u!r} != policy_ema={ema_u!r}")
    if cur_u == WORLD_PRED_UNITS_BAND:
        return {
            "migrated": False,
            "from_units": cur_u,
            "to_units": WORLD_PRED_UNITS_BAND,
            "method": "noop",
            "reset_param_count": 0,
            "cleared_opt_state_tensors": 0,
            "at_iter": at_iter,
            "requires_recalibration": False,
        }
    ref_p = next(policy.world_pred.parameters())
    fresh_head = DeployableWorldHeadM3(
        d=policy.d,
        d_pair=policy.d_pair,
        max_delta=policy.world_pred.max_delta,
        output_units=WORLD_PRED_UNITS_BAND,
    ).to(device=ref_p.device, dtype=ref_p.dtype)
    fresh_sd = {k: v.detach().clone() for k, v in fresh_head.state_dict().items()}
    policy.world_pred.load_state_dict(fresh_sd, strict=True)
    policy.world_pred.output_units = WORLD_PRED_UNITS_BAND
    policy.world_pred_units = WORLD_PRED_UNITS_BAND
    if policy_ema is not None:
        ema_ref_p = next(policy_ema.world_pred.parameters())
        policy_ema.world_pred.load_state_dict(
            {k: v.to(device=ema_ref_p.device, dtype=ema_ref_p.dtype) for k, v in fresh_sd.items()},
            strict=True,
        )
        policy_ema.world_pred.output_units = WORLD_PRED_UNITS_BAND
        policy_ema.world_pred_units = WORLD_PRED_UNITS_BAND
    cleared_opt = 0
    if opt is not None:
        for p in policy.world_pred.parameters():
            if p in opt.state:
                opt.state.pop(p, None)
                cleared_opt += 1
    validate_aio_m3_world_pred_units(policy, label="migrated policy")
    if policy_ema is not None:
        validate_aio_m3_world_pred_units(policy_ema, label="migrated policy_ema")
    return {
        "migrated": True,
        "from_units": cur_u,
        "to_units": WORLD_PRED_UNITS_BAND,
        "method": "world_pred_head_reset",
        "reset_param_count": sum(int(p.numel()) for p in policy.world_pred.parameters()),
        "cleared_opt_state_tensors": cleared_opt,
        "at_iter": at_iter,
        "requires_recalibration": True,
    }


class DeployableWorldHeadM3(nn.Module):
    """Built-in pure-neural multi-horizon public dynamics predictor `[dy_{+1}, dy_{+4}, dy_{+16}]`.

    Pretrained across ALL synthetic & mechanistic plants on 100% public CV increments so on-site
    zero-Oracle Test-Time Training (`OnlineFieldLearner`) starts pre-calibrated at step 0!

    `output_units` declares the coordinate convention of the head's output (#265):
      - `'band'` (default): observation-bandwidth normalized `(y_{t+h} - y_t) / band_t`, aligned
        directly with `OnlineFieldLearner` (`_compute_ttt_loss_audit` and `_compute_imagined_cost`).
      - `'tol'`: legacy pre-#265 tolerance-normalized `(y_{t+h} - y_t) / tol`, automatically
        converted per channel at origin step `t` via unclipped `tol / band` on handover.
    """

    HORIZONS: tuple[int, ...] = (1, 4, 16)

    def __init__(
        self,
        d: int,
        d_pair: int,
        max_delta: float = 8.0,
        *,
        output_units: str = WORLD_PRED_UNITS_BAND,
    ) -> None:
        super().__init__()
        units_str = str(output_units).strip().lower()
        if units_str not in VALID_WORLD_PRED_UNITS:
            raise ValueError(f"Unsupported output_units={output_units!r}; expected one of {VALID_WORLD_PRED_UNITS}")
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.n_h = len(self.HORIZONS)
        self.max_delta = float(max_delta)
        self.output_units: str = units_str

        self.drift_mlp = nn.Sequential(nn.Linear(self.d, self.d // 2), nn.SiLU(), nn.Linear(self.d // 2, self.n_h))
        self.edge_sens = nn.Sequential(nn.Linear(self.d_pair, self.d_pair), nn.SiLU(), nn.Linear(self.d_pair, self.n_h))
        nn.init.normal_(self.drift_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.drift_mlp[-1].bias)
        nn.init.normal_(self.edge_sens[-1].weight, std=0.05)
        nn.init.zeros_(self.edge_sens[-1].bias)

    def forward(
        self,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_can: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
    ) -> torch.Tensor:
        drift = self.drift_mlp(h_cv).float()
        pm = (cm[..., :, None] * mm[..., None, :]).float().unsqueeze(-1)
        sens = self.edge_sens(z_pair).float() * pm
        act_eff = torch.einsum("...ijk,...j->...ik", sens, (a_can * mm).float())
        raw = (drift + act_eff) * cm.float()[..., None]
        return self.max_delta * torch.tanh(raw / self.max_delta)


# ==============================================================================
# 3. Scale-Aware Deployable Pure-Neural Latent MPC Planner (`ScaleAwareLatentMPCPlannerM3`)
# ==============================================================================
class ScaleAwareLatentMPCPlannerM3(LatentMPCPlannerM2):
    """Extends `LatentMPCPlannerM2` with public permutation-/unit-invariant plant-scale conditioning
    `[log1p(ncv)/4, log1p(nmv)/4, log((ncv+1)/(nmv+1))]` modulating plant-wide safety damping."""

    def __init__(self, d: int = 448, d_pair: int = 64, n_iters: int = 3) -> None:
        super().__init__(d=d, d_pair=d_pair, n_iters=n_iters)
        self.scale_gate = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.scale_gate[-1].weight)
        nn.init.zeros_(self.scale_gate[-1].bias)

    def forward(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        mv_weight: Optional[torch.Tensor] = None,
        dual_mv: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        H = self.att_heads
        dh_p = self.d_pair // H
        w_m = mv_mask if mv_weight is None else mv_weight
        pm = (cv_mask[..., :, None] * mv_mask[..., None, :])[..., None].to(z_pair.dtype)
        cm_ok = (cv_mask > 0.5)[..., :, None, None]

        mu = self.mu_init(h_mv)[..., 0] * mv_mask
        mus: list[torch.Tensor] = [mu]

        for r in range(self.n_iters):
            mu_eff = self._reconcile_dual_mu(mu, dual_mv, mv_mask)
            a_r = torch.tanh(mu_eff) * mv_mask
            mv_n1 = self.mv_norm1[r](h_mv)
            mv_act = self.act_enc[r](torch.cat((mv_n1, a_r[..., None]), dim=-1)) * mv_mask[..., None]
            ew = torch.tanh(self.edge_fwd[r](z_pair)) * pm
            mv_act_w = mv_act.float() if mv_weight is None else (mv_act.float() * w_m.float()[..., None])
            imp_cv = symlog(torch.einsum("...ijd,...jd->...id", ew.float(), mv_act_w)).to(h_cv.dtype)
            h_cv = h_cv + self.cv_fwd[r](torch.cat((self.cv_norm1[r](h_cv), imp_cv), dim=-1)) * cv_mask[..., None]

            cv_n2 = self.cv_norm2[r](h_cv)
            cv_v = self.cv_val[r](cv_n2) * cv_mask[..., None]
            e_c2m = self.att_e[r](z_pair) + self.att_c[r](cv_n2).unsqueeze(-2)
            w_c2m = torch.softmax(e_c2m.float().masked_fill(~cm_ok, -1e4), dim=-3).to(z_pair.dtype) * cv_mask[..., :, None, None]
            zp_w = (z_pair.reshape(*z_pair.shape[:-1], H, dh_p) * w_c2m.unsqueeze(-1)).reshape_as(z_pair)
            fb_mv = torch.einsum("...ijd,...id->...jd", zp_w, cv_v)

            alarm = self.alarm_proj[r](self._plant_pool(h_cv, cv_mask)).unsqueeze(-2).expand(*h_mv.shape[:-1], self.d_pair)
            mv_in = torch.cat((self.mv_norm2[r](h_mv), fb_mv, alarm, a_r[..., None]), dim=-1)
            h_mv = h_mv + self.mv_ref[r](mv_in) * mv_mask[..., None]
            mu = (mu + self.delta_mu[r](h_mv)[..., 0]) * mv_mask
            mus.append(mu)

        n_cv_act = cv_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        n_mv_act = w_m.sum(dim=-1, keepdim=True).clamp_min(1.0)
        scale_feat = torch.cat(
            (
                torch.log1p(n_cv_act) / 4.0,
                torch.log1p(n_mv_act) / 4.0,
                torch.log((n_cv_act + 1.0) / (n_mv_act + 1.0)),
            ),
            dim=-1,
        ).to(h_cv.dtype)
        p_logit = self.plant_gate(self._plant_pool(h_cv, cv_mask)) + self.scale_gate(scale_feat)
        damp = 0.25 + 1.75 * torch.sigmoid(self.mu_gate(h_mv)[..., 0] + p_logit)
        mu_final = damp * (mu + 0.15 * torch.tanh(self.mu_fine(h_mv)[..., 0])) * mv_mask
        log_std = self.log_std_head(h_mv)[..., 0].clamp(LOG_STD_MIN, LOG_STD_MAX) * mv_mask + (-2.1) * (1.0 - mv_mask)
        if dual_mv is not None:
            mu_final, log_std, h_mv, mus = self._collapse_dual_outputs(
                mu_final, log_std, h_mv, mus, dual_mv, mv_mask
            )
        return mu_final, log_std, h_cv, h_mv, mus


# ==============================================================================
# 3.5. Clearable Pure-Neural Online Belief State (`OnlineBeliefModuleM3`, #277)
# ==============================================================================
BELIEF_MAX_DELAY: int = 24
BELIEF_RING_H: int = 48  # >= max_horizon(16) + max_delay(24) and >= 2 * max_delay for sparse slow analyzers
_UNSET_SAMP_T: int = -1_000_000


def _inv_symlog(x: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `symlog(r) = sign(r) * log1p(|r|)` (clamped for fp32 safety)."""
    return torch.sign(x) * torch.expm1(x.abs().clamp_max(12.0))


def _causal_gated_scan(
    decay: torch.Tensor,
    inp: torch.Tensor,
    state0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) parallel associative scan for z[t] = decay[t] * z[t-1] + inp[t] (fp32)."""
    T = int(inp.shape[1])
    a = decay.float()
    b = inp.float()
    if a.shape != b.shape:
        a = a.expand_as(b)
    if T == 1:
        z0 = a[:, 0] * state0.float() + b[:, 0]
        return z0[:, None], z0
    b0 = a[:, 0] * state0.float() + b[:, 0]
    b = torch.cat((b0[:, None], b[:, 1:]), dim=1)
    stride = 1
    while stride < T:
        b_new = a[:, stride:] * b[:, :-stride] + b[:, stride:]
        a_new = a[:, stride:] * a[:, :-stride]
        b = torch.cat((b[:, :stride], b_new), dim=1)
        a = torch.cat((a[:, :stride], a_new), dim=1)
        stride <<= 1
    return b, b[:, -1]


@dataclass
class BeliefCacheM3:
    """Explicitly clearable, freezable, swappable fast/slow online belief state (#277, #298, #300, #306)."""

    z_cv_fast: torch.Tensor           # (B, ncv, d_node)
    z_cv_slow: torch.Tensor           # (B, ncv, d_node)
    z_mv_fast: torch.Tensor           # (B, M_slots, d_node)
    z_mv_slow: torch.Tensor           # (B, M_slots, d_node)
    z_edge_fast: torch.Tensor         # (B, ncv, M_slots, d_edge)
    z_edge_slow: torch.Tensor         # (B, ncv, M_slots, d_edge)
    pred_ring: torch.Tensor           # (B, H, ncv, 3) chronological symlog delta preds, index -1 is t-1
    pred_valid_ring: torch.Tensor     # (B, H, ncv)
    pred_band_ring: torch.Tensor      # (B, H, ncv) origin band at prediction step
    pred_frame_ring: torch.Tensor     # (B, H, ncv) int64 coordinate frame id at prediction step (#313)
    pred_step1_lin_ring: torch.Tensor # (B, H, ncv) linear 1-step predicted delta (raw y units)
    arr_t_ring: torch.Tensor          # (B, H, ncv) int64 collection timestamp of accepted arrivals (or _UNSET_SAMP_T)
    arr_y_ring: torch.Tensor          # (B, H, ncv) float32 accepted sample value
    arr_frame_ring: torch.Tensor      # (B, H, ncv) int64 coordinate frame id of accepted arrivals (#313)
    mv_act_ring: torch.Tensor         # (B, H, M_slots) accepted-command voluntary excitation
    mv_real_ring: torch.Tensor        # (B, H, M_slots) realized non-saturated voluntary excitation (#306)
    mv_real_tot_ring: torch.Tensor    # (B, H, M_slots) realized total displacement incl. forced cap moves (#306)
    mv_real_valid_ring: torch.Tensor  # (B, H, M_slots) 1.0 iff 2 consecutive true readbacks exist (#306)
    prev_gap_slew: torch.Tensor       # (B, M_slots) last canonical (u - u_ach) / slew * s_sign (#306)
    prev_ach_known: torch.Tensor      # (B, M_slots) 1.0 iff previous step had genuine actuator readback (#306)
    prev_slew_norm: torch.Tensor      # (B, M_slots) last mv_feat[..., 3] for legacy denominator-change guard (#310)
    last_samp_t: torch.Tensor         # (B, ncv) int64 monotonic max accepted collection time
    last_samp_id: torch.Tensor        # (B, ncv) int64 monotonic max accepted explicit sample id
    y_rec_last: torch.Tensor          # (B, ncv) float32 reconstructed y fallback when cv_value is absent
    mv_coact_ema: torch.Tensor        # (B, M_slots, M_slots)
    mv_e_ema: torch.Tensor            # (B, M_slots)
    mv_sat_ema: torch.Tensor          # (B, M_slots)
    mv_conf_ema: torch.Tensor         # (B, M_slots)
    steps_seen: int = 0

    def memory_bytes(self) -> int:
        tensors = (
            self.z_cv_fast, self.z_cv_slow, self.z_mv_fast, self.z_mv_slow,
            self.z_edge_fast, self.z_edge_slow, self.pred_ring, self.pred_valid_ring,
            self.pred_band_ring, self.pred_frame_ring, self.pred_step1_lin_ring,
            self.arr_t_ring, self.arr_y_ring, self.arr_frame_ring,
            self.mv_act_ring, self.mv_real_ring, self.mv_real_tot_ring, self.mv_real_valid_ring,
            self.prev_gap_slew, self.prev_ach_known, self.prev_slew_norm,
            self.last_samp_t, self.last_samp_id, self.y_rec_last,
            self.mv_coact_ema, self.mv_e_ema, self.mv_sat_ema, self.mv_conf_ema,
        )
        return int(sum(t.numel() * t.element_size() for t in tensors))

    def zeros_like(self) -> "BeliefCacheM3":
        return BeliefCacheM3(
            z_cv_fast=torch.zeros_like(self.z_cv_fast),
            z_cv_slow=torch.zeros_like(self.z_cv_slow),
            z_mv_fast=torch.zeros_like(self.z_mv_fast),
            z_mv_slow=torch.zeros_like(self.z_mv_slow),
            z_edge_fast=torch.zeros_like(self.z_edge_fast),
            z_edge_slow=torch.zeros_like(self.z_edge_slow),
            pred_ring=torch.zeros_like(self.pred_ring),
            pred_valid_ring=torch.zeros_like(self.pred_valid_ring),
            pred_band_ring=torch.ones_like(self.pred_band_ring),
            pred_frame_ring=torch.full_like(self.pred_frame_ring, -1),
            pred_step1_lin_ring=torch.zeros_like(self.pred_step1_lin_ring),
            arr_t_ring=torch.full_like(self.arr_t_ring, _UNSET_SAMP_T),
            arr_y_ring=torch.zeros_like(self.arr_y_ring),
            arr_frame_ring=torch.full_like(self.arr_frame_ring, -1),
            mv_act_ring=torch.zeros_like(self.mv_act_ring),
            mv_real_ring=torch.zeros_like(self.mv_real_ring),
            mv_real_tot_ring=torch.zeros_like(self.mv_real_tot_ring),
            mv_real_valid_ring=torch.zeros_like(self.mv_real_valid_ring),
            prev_gap_slew=torch.zeros_like(self.prev_gap_slew),
            prev_ach_known=torch.zeros_like(self.prev_ach_known),
            prev_slew_norm=torch.zeros_like(self.prev_slew_norm),
            last_samp_t=torch.full_like(self.last_samp_t, _UNSET_SAMP_T),
            last_samp_id=torch.full_like(self.last_samp_id, _UNSET_SAMP_T),
            y_rec_last=torch.zeros_like(self.y_rec_last),
            mv_coact_ema=torch.zeros_like(self.mv_coact_ema),
            mv_e_ema=torch.zeros_like(self.mv_e_ema),
            mv_sat_ema=torch.zeros_like(self.mv_sat_ema),
            mv_conf_ema=torch.zeros_like(self.mv_conf_ema),
            steps_seen=0,
        )

    def index_select(self, idx: torch.Tensor) -> "BeliefCacheM3":
        ix = idx.to(device=self.z_cv_fast.device, dtype=torch.long)
        return BeliefCacheM3(
            z_cv_fast=self.z_cv_fast[ix].clone(),
            z_cv_slow=self.z_cv_slow[ix].clone(),
            z_mv_fast=self.z_mv_fast[ix].clone(),
            z_mv_slow=self.z_mv_slow[ix].clone(),
            z_edge_fast=self.z_edge_fast[ix].clone(),
            z_edge_slow=self.z_edge_slow[ix].clone(),
            pred_ring=self.pred_ring[ix].clone(),
            pred_valid_ring=self.pred_valid_ring[ix].clone(),
            pred_band_ring=self.pred_band_ring[ix].clone(),
            pred_frame_ring=self.pred_frame_ring[ix].clone(),
            pred_step1_lin_ring=self.pred_step1_lin_ring[ix].clone(),
            arr_t_ring=self.arr_t_ring[ix].clone(),
            arr_y_ring=self.arr_y_ring[ix].clone(),
            arr_frame_ring=self.arr_frame_ring[ix].clone(),
            mv_act_ring=self.mv_act_ring[ix].clone(),
            mv_real_ring=self.mv_real_ring[ix].clone(),
            mv_real_tot_ring=self.mv_real_tot_ring[ix].clone(),
            mv_real_valid_ring=self.mv_real_valid_ring[ix].clone(),
            prev_gap_slew=self.prev_gap_slew[ix].clone(),
            prev_ach_known=self.prev_ach_known[ix].clone(),
            prev_slew_norm=self.prev_slew_norm[ix].clone(),
            last_samp_t=self.last_samp_t[ix].clone(),
            last_samp_id=self.last_samp_id[ix].clone(),
            y_rec_last=self.y_rec_last[ix].clone(),
            mv_coact_ema=self.mv_coact_ema[ix].clone(),
            mv_e_ema=self.mv_e_ema[ix].clone(),
            mv_sat_ema=self.mv_sat_ema[ix].clone(),
            mv_conf_ema=self.mv_conf_ema[ix].clone(),
            steps_seen=int(self.steps_seen),
        )


def _snapshot_belief_cache(
    bc: Optional[BeliefCacheM3],
    *,
    dst_device: Optional[torch.device] = None,
) -> Optional[BeliefCacheM3]:
    if bc is None:
        return None
    dev = bc.z_cv_fast.device if dst_device is None else dst_device

    def _cp(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(device=dev).clone()

    return BeliefCacheM3(
        z_cv_fast=_cp(bc.z_cv_fast),
        z_cv_slow=_cp(bc.z_cv_slow),
        z_mv_fast=_cp(bc.z_mv_fast),
        z_mv_slow=_cp(bc.z_mv_slow),
        z_edge_fast=_cp(bc.z_edge_fast),
        z_edge_slow=_cp(bc.z_edge_slow),
        pred_ring=_cp(bc.pred_ring),
        pred_valid_ring=_cp(bc.pred_valid_ring),
        pred_band_ring=_cp(bc.pred_band_ring),
        pred_frame_ring=_cp(bc.pred_frame_ring),
        pred_step1_lin_ring=_cp(bc.pred_step1_lin_ring),
        arr_t_ring=_cp(bc.arr_t_ring),
        arr_y_ring=_cp(bc.arr_y_ring),
        arr_frame_ring=_cp(bc.arr_frame_ring),
        mv_act_ring=_cp(bc.mv_act_ring),
        mv_real_ring=_cp(bc.mv_real_ring),
        mv_real_tot_ring=_cp(bc.mv_real_tot_ring),
        mv_real_valid_ring=_cp(bc.mv_real_valid_ring),
        prev_gap_slew=_cp(bc.prev_gap_slew),
        prev_ach_known=_cp(bc.prev_ach_known),
        prev_slew_norm=_cp(bc.prev_slew_norm),
        last_samp_t=_cp(bc.last_samp_t),
        last_samp_id=_cp(bc.last_samp_id),
        y_rec_last=_cp(bc.y_rec_last),
        mv_coact_ema=_cp(bc.mv_coact_ema),
        mv_e_ema=_cp(bc.mv_e_ema),
        mv_sat_ema=_cp(bc.mv_sat_ema),
        mv_conf_ema=_cp(bc.mv_conf_ema),
        steps_seen=int(bc.steps_seen),
    )


def _clone_expand_belief_cache(
    bc: Optional[BeliefCacheM3],
    idx: torch.Tensor,
    K_int: int,
    tgt_dev: torch.device,
) -> Optional[BeliefCacheM3]:
    if bc is None:
        return None

    def _mv(t: torch.Tensor) -> torch.Tensor:
        t_dst = t[idx].to(device=tgt_dev).contiguous()
        return t_dst.repeat_interleave(K_int, dim=0).contiguous() if K_int > 1 else t_dst.clone()

    return BeliefCacheM3(
        z_cv_fast=_mv(bc.z_cv_fast),
        z_cv_slow=_mv(bc.z_cv_slow),
        z_mv_fast=_mv(bc.z_mv_fast),
        z_mv_slow=_mv(bc.z_mv_slow),
        z_edge_fast=_mv(bc.z_edge_fast),
        z_edge_slow=_mv(bc.z_edge_slow),
        pred_ring=_mv(bc.pred_ring),
        pred_valid_ring=_mv(bc.pred_valid_ring),
        pred_band_ring=_mv(bc.pred_band_ring),
        pred_frame_ring=_mv(bc.pred_frame_ring),
        pred_step1_lin_ring=_mv(bc.pred_step1_lin_ring),
        arr_t_ring=_mv(bc.arr_t_ring),
        arr_y_ring=_mv(bc.arr_y_ring),
        arr_frame_ring=_mv(bc.arr_frame_ring),
        mv_act_ring=_mv(bc.mv_act_ring),
        mv_real_ring=_mv(bc.mv_real_ring),
        mv_real_tot_ring=_mv(bc.mv_real_tot_ring),
        mv_real_valid_ring=_mv(bc.mv_real_valid_ring),
        prev_gap_slew=_mv(bc.prev_gap_slew),
        prev_ach_known=_mv(bc.prev_ach_known),
        prev_slew_norm=_mv(bc.prev_slew_norm),
        last_samp_t=_mv(bc.last_samp_t),
        last_samp_id=_mv(bc.last_samp_id),
        y_rec_last=_mv(bc.y_rec_last),
        mv_coact_ema=_mv(bc.mv_coact_ema),
        mv_e_ema=_mv(bc.mv_e_ema),
        mv_sat_ema=_mv(bc.mv_sat_ema),
        mv_conf_ema=_mv(bc.mv_conf_ema),
        steps_seen=int(bc.steps_seen),
    )


def _expand_belief_cache_to_dual(
    bc: Optional[BeliefCacheM3],
    nmv: int,
    slot_sign: Optional[torch.Tensor] = None,
) -> Optional[BeliefCacheM3]:
    if bc is None or int(bc.z_mv_fast.shape[1]) == 2 * int(nmv):
        return bc
    return BeliefCacheM3(
        z_cv_fast=bc.z_cv_fast,
        z_cv_slow=bc.z_cv_slow,
        z_mv_fast=_pad_and_place_mv_slots(bc.z_mv_fast, nmv, 1, slot_sign),
        z_mv_slow=_pad_and_place_mv_slots(bc.z_mv_slow, nmv, 1, slot_sign),
        z_edge_fast=_pad_and_place_mv_slots(bc.z_edge_fast, nmv, 2, slot_sign),
        z_edge_slow=_pad_and_place_mv_slots(bc.z_edge_slow, nmv, 2, slot_sign),
        pred_ring=bc.pred_ring,
        pred_valid_ring=bc.pred_valid_ring,
        pred_band_ring=bc.pred_band_ring,
        pred_frame_ring=bc.pred_frame_ring,
        pred_step1_lin_ring=bc.pred_step1_lin_ring,
        arr_t_ring=bc.arr_t_ring,
        arr_y_ring=bc.arr_y_ring,
        arr_frame_ring=bc.arr_frame_ring,
        mv_act_ring=_pad_and_place_mv_slots(bc.mv_act_ring, nmv, 2, slot_sign),
        mv_real_ring=_pad_and_place_mv_slots(bc.mv_real_ring, nmv, 2, slot_sign),
        mv_real_tot_ring=_pad_and_place_mv_slots(bc.mv_real_tot_ring, nmv, 2, slot_sign),
        mv_real_valid_ring=_pad_and_place_mv_slots(bc.mv_real_valid_ring, nmv, 2, slot_sign),
        prev_gap_slew=_pad_and_place_mv_slots(bc.prev_gap_slew, nmv, 1, slot_sign),
        prev_ach_known=_pad_and_place_mv_slots(bc.prev_ach_known, nmv, 1, slot_sign),
        prev_slew_norm=_pad_and_place_mv_slots(bc.prev_slew_norm, nmv, 1, slot_sign),
        last_samp_t=bc.last_samp_t,
        last_samp_id=bc.last_samp_id,
        y_rec_last=bc.y_rec_last,
        mv_coact_ema=_pad_and_place_mv_slots(_pad_and_place_mv_slots(bc.mv_coact_ema, nmv, 1, slot_sign), nmv, 2, slot_sign),
        mv_e_ema=_pad_and_place_mv_slots(bc.mv_e_ema, nmv, 1, slot_sign),
        mv_sat_ema=_pad_and_place_mv_slots(bc.mv_sat_ema, nmv, 1, slot_sign),
        mv_conf_ema=_pad_and_place_mv_slots(bc.mv_conf_ema, nmv, 1, slot_sign),
        steps_seen=int(bc.steps_seen),
    )


class OnlineBeliefModuleM3(nn.Module):
    """Clearable pure-neural fast/slow online belief state between encoder and planner (#277).

    Zero formulas at deploy. Features:
      - Multi-horizon `(1, 4, 16)` pending public-CV prediction verification strictly on fresh
        measurements (`cv_fresh`), with sample-collection-time lag lookup for delayed analyzers
        and explicit out-of-window rejection (`lag > 16`, never misassigned to `t-1`).
      - Realized/confirmed/non-saturated actuator gating (`du_slew_can * mv_confirmed * (1 - |mv_sat|)`)
        plus sign-/permutation-/1x-vs-2x-invariant causal co-movement collinearity confidence (`indep_exc`).
      - Fast & slow node (`d_node=64`) and pair-edge (`d_edge=16`) gated belief states updated via
        exact `O(log T)` parallel scan in `forward_seq` and `O(1)` step in `forward_step` (`< 1e-4` parity).
      - Fully clearable, freezable (`freeze_belief=True`), and swappable for counterfactual falsification.
    """

    def __init__(
        self,
        d: int,
        d_pair: int,
        *,
        d_node: int = 64,
        d_edge: int = 16,
        max_dy: float = 6.0,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.d_node = int(d_node)
        self.d_edge = int(d_edge)
        self.max_dy = float(max_dy)

        self.h_cv_norm = RMSNorm(self.d)
        self.h_mv_norm = RMSNorm(self.d)
        self.z_pair_norm = RMSNorm(self.d_pair)

        # Multi-horizon (1, 4, 16) pending public-CV delta predictor (pure neural):
        # 6 edge channels = [cmd_1, cmd_4, cmd_16, real_tot_1, real_tot_4, real_tot_16] (#306)
        self.pred_node = nn.Sequential(nn.Linear(self.d, max(32, self.d // 4)), nn.SiLU(), nn.Linear(max(32, self.d // 4), 3))
        self.pred_edge = nn.Sequential(nn.Linear(self.d_pair, self.d_pair), nn.SiLU(), nn.Linear(self.d_pair, 6))
        nn.init.normal_(self.pred_node[-1].weight, std=0.02)
        nn.init.zeros_(self.pred_node[-1].bias)
        nn.init.normal_(self.pred_edge[-1].weight, std=0.03)
        nn.init.zeros_(self.pred_edge[-1].bias)

        # Fast/slow gated belief update projections: separate trunk vs evidence projections
        # so causal innovation/action evidence preserves O(1) SNR at any model width (d=32..768).
        self.cv_h_proj = nn.Linear(self.d, 4 * self.d_node)
        self.cv_ev_proj = nn.Linear(10, 4 * self.d_node)
        self.mv_h_proj = nn.Linear(self.d, 4 * self.d_node)
        self.mv_ev_proj = nn.Linear(11, 4 * self.d_node)
        self.edge_z_proj = nn.Linear(self.d_pair, 4 * self.d_edge)
        self.edge_ev_proj = nn.Linear(13, 4 * self.d_edge)

        # Residual belief readout into encoder representations ahead of planner:
        # Pool edge belief into both CV (weighted by `w_m`) and MV (weighted by `cv_mask`) so
        # identified channel dynamics feed `h_mv` & `h_cv` directly ahead of planner iteration 0.
        self.cv_out = nn.Sequential(RMSNorm(2 * self.d_node + 2 * self.d_edge), nn.SiLU(), nn.Linear(2 * self.d_node + 2 * self.d_edge, self.d))
        self.mv_out = nn.Sequential(RMSNorm(2 * self.d_node + 2 * self.d_edge), nn.SiLU(), nn.Linear(2 * self.d_node + 2 * self.d_edge, self.d))
        self.edge_out = nn.Sequential(RMSNorm(2 * self.d_edge), nn.SiLU(), nn.Linear(2 * self.d_edge, self.d_pair))
        for out_mod in (self.cv_out, self.mv_out, self.edge_out):
            nn.init.normal_(out_mod[-1].weight, std=0.05)
            nn.init.zeros_(out_mod[-1].bias)

    def init_state(
        self,
        B: int,
        ncv: int,
        nmv: int,
        *,
        device: torch.device,
    ) -> BeliefCacheM3:
        z = lambda *shape: torch.zeros(*shape, device=device, dtype=torch.float32)  # noqa: E731
        return BeliefCacheM3(
            z_cv_fast=z(B, ncv, self.d_node),
            z_cv_slow=z(B, ncv, self.d_node),
            z_mv_fast=z(B, nmv, self.d_node),
            z_mv_slow=z(B, nmv, self.d_node),
            z_edge_fast=z(B, ncv, nmv, self.d_edge),
            z_edge_slow=z(B, ncv, nmv, self.d_edge),
            pred_ring=z(B, BELIEF_RING_H, ncv, 3),
            pred_valid_ring=z(B, BELIEF_RING_H, ncv),
            pred_band_ring=torch.ones(B, BELIEF_RING_H, ncv, device=device, dtype=torch.float32),
            pred_frame_ring=torch.full((B, BELIEF_RING_H, ncv), -1, device=device, dtype=torch.long),
            pred_step1_lin_ring=z(B, BELIEF_RING_H, ncv),
            arr_t_ring=torch.full((B, BELIEF_RING_H, ncv), _UNSET_SAMP_T, device=device, dtype=torch.long),
            arr_y_ring=z(B, BELIEF_RING_H, ncv),
            arr_frame_ring=torch.full((B, BELIEF_RING_H, ncv), -1, device=device, dtype=torch.long),
            mv_act_ring=z(B, BELIEF_RING_H, nmv),
            mv_real_ring=z(B, BELIEF_RING_H, nmv),
            mv_real_tot_ring=z(B, BELIEF_RING_H, nmv),
            mv_real_valid_ring=z(B, BELIEF_RING_H, nmv),
            prev_gap_slew=z(B, nmv),
            prev_ach_known=z(B, nmv),
            prev_slew_norm=z(B, nmv),
            last_samp_t=torch.full((B, ncv), _UNSET_SAMP_T, device=device, dtype=torch.long),
            last_samp_id=torch.full((B, ncv), _UNSET_SAMP_T, device=device, dtype=torch.long),
            y_rec_last=z(B, ncv),
            mv_coact_ema=z(B, nmv, nmv),
            mv_e_ema=z(B, nmv),
            mv_sat_ema=z(B, nmv),
            mv_conf_ema=z(B, nmv),
            steps_seen=0,
        )

    def _run_window(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        state0: Optional[BeliefCacheM3] = None,
        mv_weight: Optional[torch.Tensor] = None,
        freeze_belief: bool = False,
        cv_value: Optional[torch.Tensor] = None,
        cv_band: Optional[torch.Tensor] = None,
        cv_sample_id: Optional[torch.Tensor] = None,
        cv_frame_id: Optional[torch.Tensor] = None,
        cv_age_steps: Optional[torch.Tensor] = None,
        mv_ach_known: Optional[torch.Tensor] = None,
        mv_du_real: Optional[torch.Tensor] = None,
        mv_du_real_valid: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, BeliefCacheM3]:
        """Unified causal window forward used by BOTH `forward_seq` (T>=1) and `forward_step` (T=1)."""
        B, T, ncv, _ = h_cv.shape
        nmv = int(h_mv.shape[2])
        dev, dt = h_cv.device, h_cv.dtype
        st0 = self.init_state(B, ncv, nmv, device=dev) if state0 is None else state0

        cm_f = cv_mask.float()
        mm_f = mv_mask.float()
        w_m = (mv_mask if mv_weight is None else mv_weight).float()
        pm_f = cm_f[..., :, None] * mm_f[..., None, :]

        # 1. Public sample arrival clock separation (#300) and realized/confirmed actuator gating
        dy_obs = cv_feat[..., 1].float()
        cv_known = cv_feat[..., 16].float() > 0.5
        cv_valid = (cm_f > 0.5) & cv_known
        if cv_age_steps is not None:
            age_in = cv_age_steps.to(device=dev, dtype=torch.float32)
            if age_in.ndim == 2:
                age_in = age_in[:, None]
            age_fin = torch.isfinite(age_in)
            age_raw = torch.where(age_fin, age_in, torch.zeros_like(age_in))
            cv_age = age_raw.clamp(0.0, 256.0)
            age_in_range = age_fin & (age_raw >= -1e-6) & (age_raw <= 256.0)
        else:
            age_feat = cv_feat[..., 17].float()
            age_fin = torch.isfinite(age_feat)
            age_feat_safe = torch.where(age_fin, age_feat, torch.zeros_like(age_feat))
            age_raw = torch.expm1(age_feat_safe.clamp(0.0, 6.0))
            cv_age = age_raw.clamp(0.0, 256.0)
            age_in_range = age_fin & (age_feat_safe >= -1e-6) & (age_raw <= 256.0)
        age_int = cv_age.round().long()
        # Keep every fresh/late arrival event, but only pair integer-step forecasts with
        # readings collected on the decision-step grid (#320). Tolerate FP32 roundoff.
        grid_tol = (8.0 * torch.finfo(torch.float32).eps) * cv_age.abs().clamp_min(1.0)
        aligned = age_in_range & ((cv_age - age_int.float()).abs() <= grid_tol)

        step_idx = torch.arange(int(st0.steps_seen), int(st0.steps_seen) + T, device=dev, dtype=torch.long)[None, :, None]
        t_samp_cand = step_idx - age_int  # collection timestamp in decision steps

        if cv_sample_id is not None:
            sid_t = cv_sample_id.to(device=dev, dtype=torch.long)
            if sid_t.ndim == 2:
                sid_t = sid_t[:, None]
            id_cand = torch.where(cv_valid, sid_t, torch.full_like(sid_t, _UNSET_SAMP_T))
            all_id = torch.cat((st0.last_samp_id.to(device=dev, dtype=torch.long)[:, None], id_cand), dim=1)
            cum_id = torch.cummax(all_id, dim=1).values
            prev_last_id = cum_id[:, :-1]
            cur_last_id_end = cum_id[:, -1]
            is_arrival = cv_valid & (id_cand > prev_last_id)
            t_arr_cand = torch.where(is_arrival & aligned, t_samp_cand, torch.full_like(t_samp_cand, _UNSET_SAMP_T))
            all_t = torch.cat((st0.last_samp_t.to(device=dev, dtype=torch.long)[:, None], t_arr_cand), dim=1)
            cum_t = torch.cummax(all_t, dim=1).values
            prev_last_samp_t = cum_t[:, :-1]
            cur_last_samp_t_end = cum_t[:, -1]
        else:
            cur_last_id_end = st0.last_samp_id.to(device=dev, dtype=torch.long)
            t_cand = torch.where(cv_valid, t_samp_cand, torch.full_like(t_samp_cand, _UNSET_SAMP_T))
            all_t = torch.cat((st0.last_samp_t.to(device=dev, dtype=torch.long)[:, None], t_cand), dim=1)
            cum_t = torch.cummax(all_t, dim=1).values
            prev_last_samp_t = cum_t[:, :-1]
            cur_last_samp_t_end = cum_t[:, -1]
            is_arrival = cv_valid & (t_cand > prev_last_samp_t)

        d_lag = age_int
        fresh_b = is_arrival & (d_lag == 0)
        late_in_win_b = is_arrival & (d_lag > 0) & (d_lag <= BELIEF_MAX_DELAY)
        late_oow_b = is_arrival & (d_lag > BELIEF_MAX_DELAY)
        in_win_arr_b = fresh_b | late_in_win_b
        fresh_f = fresh_b.float()
        late_in_win = late_in_win_b.float()
        late_oow = late_oow_b.float()
        in_win_arr_f = in_win_arr_b.float()

        du_cmd = mv_feat[..., 8].float() * mm_f
        du_cmd_unclip = ((_inv_symlog(mv_feat[..., 1].float()) * 0.25) / mv_feat[..., 3].float().clamp_min(1e-6)) * mm_f
        du_cmd_exact = torch.where(du_cmd.abs() >= 1.999, du_cmd_unclip, du_cmd) * mm_f
        act_slip = mv_feat[..., 9].float() * mm_f
        if mv_ach_known is not None:
            ak_t = mv_ach_known.to(device=dev, dtype=torch.float32)
            if ak_t.ndim == 2:
                ak_t = ak_t[:, None]
            has_rb = (ak_t > 0.5) & (mm_f > 0.5)
        else:
            has_rb = torch.zeros((B, T, nmv), device=dev, dtype=torch.bool)
        has_rb_f = has_rb.float()
        if int(mv_feat.shape[-1]) >= MF_M3:
            u_ach_gap = mv_feat[..., 12].float() * mm_f * has_rb_f
            gap_slew_can = _inv_symlog(mv_feat[..., 13].float()) * has_rb_f
            mv_sat_abs = mv_feat[..., 14].float().abs().clamp(0.0, 1.0) * mm_f
            mv_conf = mv_feat[..., 15].float().clamp(0.0, 1.0) * mm_f
        else:
            u_ach_gap = torch.zeros_like(du_cmd)
            gap_slew_can = torch.zeros_like(du_cmd)
            mv_sat_abs = torch.zeros_like(du_cmd)
            mv_conf = mm_f
        # Dual evidence channels (#306, #310):
        #   1) Accepted-command voluntary excitation (`u_cmd_exc` -> `mv_act_ring`)
        #   2) Realized actuator displacement (`u_real_tot` -> `mv_real_tot_ring`) in current-step
        #      effective slew `s[t]` coordinates:
        #        - Preferred path (#310): pre-aligned `mv_du_real = ((v[t] - v[t-1]) / s[t]) * s_sign`
        #          computed from same-frame `(mv_achieved, mv_prev_achieved, mv_slew)` so limit narrowing
        #          never mixes `1/s[t]` with `1/s[t-1]`.
        #        - Legacy normalized fallback: uses `du_cmd_exact - (gap[t] - gap[t-1])` ONLY when
        #          `slew_norm[t]` matches `slew_norm[t-1]`; marks denominator-switch steps invalid (`0.0`).
        #   3) Realized voluntary excitation (`u_real_exc` -> `mv_real_ring`, excludes forced cap slams `sat=1`)
        u_cmd_exc = du_cmd * mv_conf * (1.0 - mv_sat_abs)
        slew_norm_cur = mv_feat[..., 3].float() * mm_f
        prev_gap_seq = torch.cat((st0.prev_gap_slew.to(device=dev, dtype=torch.float32)[:, None], gap_slew_can[:, :-1]), dim=1)
        prev_ak_seq = torch.cat((st0.prev_ach_known.to(device=dev, dtype=torch.float32)[:, None], has_rb_f[:, :-1]), dim=1)
        prev_sn_seq = torch.cat((st0.prev_slew_norm.to(device=dev, dtype=torch.float32)[:, None], slew_norm_cur[:, :-1]), dim=1)
        if mv_du_real is not None:
            du_r_in = mv_du_real.to(device=dev, dtype=torch.float32)
            if du_r_in.ndim == 2:
                du_r_in = du_r_in[:, None]
            if mv_du_real_valid is not None:
                du_v_in = mv_du_real_valid.to(device=dev, dtype=torch.float32)
                if du_v_in.ndim == 2:
                    du_v_in = du_v_in[:, None]
                du_v_ok = du_v_in > 0.5
            else:
                du_v_ok = torch.ones_like(has_rb)
            has_real_delta = has_rb & (prev_ak_seq > 0.5) & du_v_ok
            has_real_delta_f = has_real_delta.float()
            u_real_tot = du_r_in * has_real_delta_f
        else:
            sn_max = torch.maximum(slew_norm_cur.abs(), prev_sn_seq.abs()).clamp_min(1e-6)
            same_scale = (
                (prev_sn_seq > 0.0)
                & (slew_norm_cur < 1.999)
                & (prev_sn_seq < 1.999)
                & ((slew_norm_cur - prev_sn_seq).abs() <= 1e-4 * sn_max)
            )
            has_real_delta = has_rb & (prev_ak_seq > 0.5) & same_scale
            has_real_delta_f = has_real_delta.float()
            u_real_tot = (du_cmd_exact - (gap_slew_can - prev_gap_seq)) * has_real_delta_f
        u_real_exc = u_real_tot * mv_conf * (1.0 - mv_sat_abs)
        u_real_tot_sym = symlog(u_real_tot.clamp(-50.0, 50.0))

        # 2. Pure-neural multi-horizon (1, 4, 16) pending prediction from post-encoder features:
        # accepts BOTH accepted-command voluntary excitation AND realized total displacement (incl. cap slams)
        h_cv_n = self.h_cv_norm(h_cv)
        h_mv_n = self.h_mv_norm(h_mv)
        z_p_n = self.z_pair_norm(z_pair)

        p_node = self.pred_node(h_cv_n).float()
        p_edge = self.pred_edge(z_p_n).float() * pm_f[..., None]
        p_mv = (
            torch.einsum("btijh,btj->btih", p_edge[..., :3], u_cmd_exc * w_m)
            + torch.einsum("btijh,btj->btih", p_edge[..., 3:6], u_real_tot_sym * w_m)
        )
        pred_dy = self.max_dy * torch.tanh((p_node + p_mv) / self.max_dy) * cm_f[..., None]

        # 3. Exact unit-matched & collection-time-aligned prediction verification (#298, #300)
        if cv_value is not None:
            y_cur = cv_value.to(device=dev, dtype=torch.float32)
            if y_cur.ndim == 2:
                y_cur = y_cur[:, None]
            if cv_band is not None:
                band_cur = cv_band.to(device=dev, dtype=torch.float32)
                if band_cur.ndim == 2:
                    band_cur = band_cur[:, None]
                band_cur = band_cur.clamp_min(1e-9)
            else:
                band_cur = torch.ones_like(y_cur)
            y_rec_end = st0.y_rec_last.to(device=dev, dtype=torch.float32)
            val_ok = torch.isfinite(y_cur) & torch.isfinite(band_cur)
            y_cur = torch.where(val_ok, y_cur, torch.zeros_like(y_cur))
            band_cur = torch.where(val_ok, band_cur, torch.ones_like(band_cur))
        else:
            # Exact linear reconstruction by inverting single-step symlog BEFORE summing (#298)
            dy_inv_ok = torch.isfinite(dy_obs) & (dy_obs.abs() < 11.9)
            dy_obs_safe = torch.where(dy_inv_ok, dy_obs, torch.zeros_like(dy_obs))
            dy_lin_arr = _inv_symlog(dy_obs_safe) * (is_arrival & dy_inv_ok).float()
            y_cur = st0.y_rec_last.to(device=dev, dtype=torch.float32)[:, None] + dy_lin_arr.cumsum(dim=1)
            band_cur = torch.ones_like(y_cur)
            y_rec_end = y_cur[:, -1]
            val_ok = dy_inv_ok & torch.isfinite(y_cur)
            y_cur = torch.where(val_ok, y_cur, torch.zeros_like(y_cur))

        H = BELIEF_RING_H
        if cv_frame_id is not None:
            frame_cur = cv_frame_id.to(device=dev, dtype=torch.long)
            if frame_cur.ndim == 2:
                frame_cur = frame_cur[:, None]
            if frame_cur.shape != (B, T, ncv):
                frame_cur = frame_cur.expand(B, T, ncv)
        else:
            frame_cur = torch.zeros((B, T, ncv), device=dev, dtype=torch.long)

        pred_all = torch.cat((st0.pred_ring.to(device=dev, dtype=torch.float32), pred_dy), dim=1)
        pvalid_all = torch.cat((st0.pred_valid_ring.to(device=dev, dtype=torch.float32), cm_f), dim=1)
        pband_all = torch.cat((st0.pred_band_ring.to(device=dev, dtype=torch.float32), band_cur), dim=1)
        pframe_all = torch.cat((st0.pred_frame_ring.to(device=dev, dtype=torch.long), frame_cur), dim=1)
        p1_lin_cur = _inv_symlog(pred_dy[..., 0].clamp(-6.0, 6.0)) * band_cur * cm_f
        p1lin_all = torch.cat((st0.pred_step1_lin_ring.to(device=dev, dtype=torch.float32), p1_lin_cur), dim=1)

        arr_store_ok = is_arrival & val_ok & aligned
        arr_t_cur = torch.where(arr_store_ok, t_samp_cand, torch.full_like(t_samp_cand, _UNSET_SAMP_T))
        arr_y_cur = torch.where(arr_store_ok, y_cur, torch.zeros_like(y_cur))
        arr_frame_cur = torch.where(arr_store_ok, frame_cur, torch.full_like(frame_cur, -1))
        arr_t_all = torch.cat((st0.arr_t_ring.to(device=dev, dtype=torch.long), arr_t_cur), dim=1)
        arr_y_all = torch.cat((st0.arr_y_ring.to(device=dev, dtype=torch.float32), arr_y_cur), dim=1)
        arr_frame_all = torch.cat((st0.arr_frame_ring.to(device=dev, dtype=torch.long), arr_frame_cur), dim=1)

        # Sliding window of strictly-prior H chronological steps: (B, T, ncv, H)
        arr_t_win = arr_t_all[:, :-1].unfold(1, H, 1)
        arr_y_win = arr_y_all[:, :-1].unfold(1, H, 1)
        arr_frame_win = arr_frame_all[:, :-1].unfold(1, H, 1)

        t_pos = torch.arange(T, device=dev, dtype=torch.long)[None, :, None]
        errs_exact: list[torch.Tensor] = []
        oks_exact: list[torch.Tensor] = []
        for h_idx, h_val in enumerate((1, 4, 16)):
            t_orig = t_samp_cand - h_val
            pred_off = d_lag + h_val
            in_ring = in_win_arr_b & val_ok & aligned & (pred_off >= 1) & (pred_off <= H)
            g_idx = (H + t_pos - pred_off.clamp(1, H)).clamp(0, H + T - 1)
            p_h = torch.gather(pred_all[..., h_idx], 1, g_idx)
            v_h = torch.gather(pvalid_all, 1, g_idx)
            b_h = torch.gather(pband_all, 1, g_idx).clamp_min(1e-9)
            pf_h = torch.gather(pframe_all, 1, g_idx)

            m_orig = arr_t_win == t_orig[..., None]
            has_orig = m_orig.sum(dim=-1, dtype=torch.int32) == 1
            m_orig = m_orig & has_orig.unsqueeze(-1)
            y_orig = torch.where(m_orig, arr_y_win, torch.zeros_like(arr_y_win)).sum(dim=-1)
            orig_frame = torch.where(m_orig, arr_frame_win, torch.zeros_like(arr_frame_win)).sum(dim=-1)

            same_frame_h = (orig_frame == frame_cur) & (pf_h == frame_cur)
            ok_h = in_ring & has_orig & (v_h > 0.5) & same_frame_h
            actual_h = symlog(((y_cur - y_orig) / b_h).clamp(-20.0, 20.0))
            err_h = torch.where(ok_h, symlog((actual_h - p_h).clamp(-50.0, 50.0)), torch.zeros_like(p_h))
            errs_exact.append(err_h)
            oks_exact.append(ok_h)

        e_1, e_4, e_16 = errs_exact
        any_exact_ok = oks_exact[0] | oks_exact[1] | oks_exact[2]

        # Sparse-interval exact telescoped verification for slow analyzers whose interval != {1, 4, 16}
        # (never misassigns a 7-step delta to a 4-step prediction; verifies exact sum_{tau=prev_t}^{t_samp-1} p1(tau))
        z_cv0 = torch.zeros((B, 1, ncv), device=dev, dtype=torch.float32)
        cs_p1 = torch.cat((z_cv0, p1lin_all.cumsum(dim=1)), dim=1)
        cs_pv = torch.cat((z_cv0, pvalid_all.cumsum(dim=1)), dim=1)
        f_tr = (pframe_all[:, 1:] != pframe_all[:, :-1]).float()  # f_tr[:, j] checks transition j -> j+1
        cs_ftr = torch.cat((z_cv0, f_tr.cumsum(dim=1)), dim=1)    # length H + T
        gap_prev = t_samp_cand - prev_last_samp_t
        prev_off = step_idx - prev_last_samp_t
        m_prev = arr_t_win == prev_last_samp_t[..., None]
        has_prev = m_prev.sum(dim=-1, dtype=torch.int32) == 1
        m_prev = m_prev & has_prev.unsqueeze(-1)
        y_prev = torch.where(m_prev, arr_y_win, torch.zeros_like(arr_y_win)).sum(dim=-1)
        prev_frame = torch.where(m_prev, arr_frame_win, torch.zeros_like(arr_frame_win)).sum(dim=-1)

        sparse_elig = (
            in_win_arr_b
            & val_ok
            & aligned
            & (~any_exact_ok)
            & has_prev
            & (prev_frame == frame_cur)
            & (gap_prev >= 1)
            & (gap_prev <= BELIEF_MAX_DELAY)
            & (prev_off >= 1)
            & (prev_off <= H)
        )
        idx_start = (H + t_pos - prev_off.clamp(1, H)).clamp(0, H + T)
        idx_end = (H + t_pos - d_lag.clamp(0, H)).clamp(0, H + T)
        b_prev = torch.gather(pband_all, 1, idx_start.clamp(0, H + T - 1)).clamp_min(1e-9)
        pf_start = torch.gather(pframe_all, 1, idx_start.clamp(0, H + T - 1))
        pred_sum_lin = torch.gather(cs_p1, 1, idx_end) - torch.gather(cs_p1, 1, idx_start)
        valid_cnt = torch.gather(cs_pv, 1, idx_end) - torch.gather(cs_pv, 1, idx_start)
        idx_tr_lo = idx_start.clamp(0, H + T - 1)
        idx_tr_hi = torch.maximum(idx_end - 1, idx_start).clamp(0, H + T - 1)
        frame_chgs = torch.gather(cs_ftr, 1, idx_tr_hi) - torch.gather(cs_ftr, 1, idx_tr_lo)
        ok_sparse = sparse_elig & (valid_cnt >= gap_prev.float() - 0.5) & (pf_start == frame_cur) & (frame_chgs < 0.5)

        actual_sp = symlog(((y_cur - y_prev) / b_prev).clamp(-20.0, 20.0))
        pred_sp = symlog((pred_sum_lin / b_prev).clamp(-20.0, 20.0))
        err_sp = torch.where(ok_sparse, symlog((actual_sp - pred_sp).clamp(-50.0, 50.0)), torch.zeros_like(pred_sp))

        e_1 = torch.where(ok_sparse & (gap_prev <= 2), err_sp, e_1)
        e_4 = torch.where(ok_sparse & (gap_prev > 2) & (gap_prev <= 8), err_sp, e_4)
        e_16 = torch.where(ok_sparse & (gap_prev > 8), err_sp, e_16)

        # Collection-time-aligned causal MV action windows (separate command & realized channels, #306)
        u_all = torch.cat((st0.mv_act_ring.to(device=dev, dtype=torch.float32), u_cmd_exc), dim=1)
        ur_all = torch.cat((st0.mv_real_ring.to(device=dev, dtype=torch.float32), u_real_exc), dim=1)
        urt_all = torch.cat((st0.mv_real_tot_ring.to(device=dev, dtype=torch.float32), u_real_tot), dim=1)
        urv_all = torch.cat((st0.mv_real_valid_ring.to(device=dev, dtype=torch.float32), has_real_delta_f), dim=1)
        z_u0 = torch.zeros((B, 1, nmv), device=dev, dtype=torch.float32)
        cs_u = torch.cat((z_u0, u_all.cumsum(dim=1)), dim=1)
        cs_ur = torch.cat((z_u0, ur_all.cumsum(dim=1)), dim=1)
        cs_urv = torch.cat((z_u0, urv_all.cumsum(dim=1)), dim=1)
        d_lag_c = d_lag.clamp(0, BELIEF_MAX_DELAY)
        u_end = H + t_pos - d_lag_c + 1
        b_ix = torch.arange(B, device=dev, dtype=torch.long)[:, None, None]
        cs_u_end = cs_u[b_ix, u_end]
        u_1_pair = cs_u_end - cs_u[b_ix, u_end - 1]
        u_4_pair = (cs_u_end - cs_u[b_ix, u_end - 4]) * 0.25
        u_16_pair = (cs_u_end - cs_u[b_ix, u_end - 16]) * 0.0625

        cs_ur_end = cs_ur[b_ix, u_end]
        ur_1_pair = symlog((cs_ur_end - cs_ur[b_ix, u_end - 1]).clamp(-50.0, 50.0))
        ur_4_pair = symlog(((cs_ur_end - cs_ur[b_ix, u_end - 4]) * 0.25).clamp(-50.0, 50.0))
        ur_16_pair = symlog(((cs_ur_end - cs_ur[b_ix, u_end - 16]) * 0.0625).clamp(-50.0, 50.0))

        cs_urv_end = cs_urv[b_ix, u_end]
        ur_valid_1 = (cs_urv_end - cs_urv[b_ix, u_end - 1]).clamp(0.0, 1.0)
        ur_valid_4 = ((cs_urv_end - cs_urv[b_ix, u_end - 4]) * 0.25).clamp(0.0, 1.0)
        ur_valid_pair = 0.5 * (ur_valid_1 + ur_valid_4)

        # 4. Causal actuator collinearity / co-movement confidence (exact 1x/2x & sign invariant!)
        if freeze_belief:
            dec_co = torch.ones((B, T, 1), device=dev, dtype=torch.float32)
            inp_scale_co = 0.0
        else:
            dec_co = torch.full((B, T, 1), 0.96, device=dev, dtype=torch.float32)
            inp_scale_co = 0.04
        u_co = torch.where(has_real_delta, u_real_exc.clamp(-4.0, 4.0), u_cmd_exc)
        u_sq = u_co * u_co
        u_outer = u_co[..., :, None] * u_co[..., None, :]
        mv_e_seq, mv_e_end = _causal_gated_scan(dec_co, inp_scale_co * u_sq, st0.mv_e_ema.to(dev))
        mv_co_seq, mv_co_end = _causal_gated_scan(dec_co[..., None], inp_scale_co * u_outer, st0.mv_coact_ema.to(dev))
        mv_sat_seq, mv_sat_end = _causal_gated_scan(dec_co, inp_scale_co * mv_sat_abs, st0.mv_sat_ema.to(dev))
        mv_conf_seq, mv_conf_end = _causal_gated_scan(dec_co, inp_scale_co * mv_conf, st0.mv_conf_ema.to(dev))

        total_corr = (mv_co_seq.abs() * w_m[..., None, :]).sum(dim=-1)
        other_corr = (total_corr - mv_e_seq).clamp_min(0.0)
        indep_exc = (mv_e_seq / (mv_e_seq + other_corr + 1e-4)).clamp(0.0, 1.0) * (mv_e_seq > 1e-6).float() * mm_f

        # 5. Fast & slow node/edge gated belief recurrences
        if freeze_belief:
            z_cv_f = st0.z_cv_fast.to(dev)[:, None].expand(B, T, ncv, self.d_node)
            z_cv_s = st0.z_cv_slow.to(dev)[:, None].expand(B, T, ncv, self.d_node)
            z_mv_f = st0.z_mv_fast.to(dev)[:, None].expand(B, T, nmv, self.d_node)
            z_mv_s = st0.z_mv_slow.to(dev)[:, None].expand(B, T, nmv, self.d_node)
            z_ed_f = st0.z_edge_fast.to(dev)[:, None].expand(B, T, ncv, nmv, self.d_edge)
            z_ed_s = st0.z_edge_slow.to(dev)[:, None].expand(B, T, ncv, nmv, self.d_edge)
            next_state = _snapshot_belief_cache(st0, dst_device=dev)
            assert next_state is not None
        else:
            cv_aux = torch.stack(
                (e_1, e_4, e_16, e_1.abs(), e_4.abs(), e_16.abs(), fresh_f, late_in_win, late_oow, torch.log1p(cv_age) * 0.25),
                dim=-1,
            ).to(dt)
            cv_p = (self.cv_h_proj(h_cv_n) + self.cv_ev_proj(cv_aux)).float()
            cv_vf, cv_gf_l, cv_vs, cv_gs_l = cv_p.chunk(4, dim=-1)
            cv_ev_sup = torch.tanh(4.0 * (e_1.abs() + e_4.abs() + e_16.abs()))
            cv_gf = (0.15 + 0.70 * torch.sigmoid(cv_gf_l)) * cm_f[..., None]
            cv_gs = (0.02 + 0.45 * torch.sigmoid(cv_gs_l)) * (in_win_arr_f * cv_ev_sup)[..., None]
            z_cv_f, z_cv_f_end = _causal_gated_scan(1.0 - cv_gf, cv_gf * torch.tanh(cv_vf), st0.z_cv_fast.to(dev))
            z_cv_s, z_cv_s_end = _causal_gated_scan(1.0 - cv_gs, cv_gs * torch.tanh(cv_vs), st0.z_cv_slow.to(dev))

            mv_aux = torch.stack(
                (
                    du_cmd,
                    act_slip,
                    u_ach_gap,
                    mv_sat_abs,
                    mv_conf,
                    torch.log1p(mv_e_seq),
                    indep_exc,
                    mv_sat_seq,
                    has_rb_f,
                    has_real_delta_f,
                    u_real_tot_sym,
                ),
                dim=-1,
            ).to(dt)
            mv_p = (self.mv_h_proj(h_mv_n) + self.mv_ev_proj(mv_aux)).float()
            mv_vf, mv_gf_l, mv_vs, mv_gs_l = mv_p.chunk(4, dim=-1)
            mv_ev_sup = torch.tanh(4.0 * (du_cmd.abs() + act_slip.abs() + u_ach_gap.abs() + mv_sat_abs + u_real_tot_sym.abs()))
            mv_gf = (0.15 + 0.70 * torch.sigmoid(mv_gf_l)) * mm_f[..., None]
            mv_gs = (0.02 + 0.45 * torch.sigmoid(mv_gs_l)) * (mv_conf * mv_ev_sup)[..., None]
            z_mv_f, z_mv_f_end = _causal_gated_scan(1.0 - mv_gf, mv_gf * torch.tanh(mv_vf), st0.z_mv_fast.to(dev))
            z_mv_s, z_mv_s_end = _causal_gated_scan(1.0 - mv_gs, mv_gs * torch.tanh(mv_vs), st0.z_mv_slow.to(dev))

            ev_gate_fresh = fresh_f[..., :, None] * mv_conf[..., None, :] * (1.0 - mv_sat_abs[..., None, :])
            ev_gate = torch.where(late_in_win_b[..., :, None], late_in_win[..., :, None].expand(B, T, ncv, nmv), ev_gate_fresh)
            act_sup_cmd = u_1_pair.abs() + u_4_pair.abs() + u_16_pair.abs()
            act_sup_real = ur_1_pair.abs() + ur_4_pair.abs() + ur_16_pair.abs()
            act_sup = torch.tanh(4.0 * (act_sup_cmd + act_sup_real))
            ed_aux = torch.stack(
                (
                    e_1[..., :, None] * u_1_pair,
                    e_4[..., :, None] * u_4_pair,
                    e_16[..., :, None] * u_16_pair,
                    e_1.abs()[..., :, None] * u_1_pair.abs(),
                    u_1_pair.abs(),
                    ev_gate,
                    indep_exc[..., None, :].expand(B, T, ncv, nmv),
                    late_in_win[..., :, None].expand(B, T, ncv, nmv),
                    e_1[..., :, None] * ur_1_pair,
                    e_4[..., :, None] * ur_4_pair,
                    e_16[..., :, None] * ur_16_pair,
                    ur_1_pair.abs(),
                    ur_valid_pair,
                ),
                dim=-1,
            ).to(dt)
            ed_p = (self.edge_z_proj(z_p_n) + self.edge_ev_proj(ed_aux)).float()
            ed_vf, ed_gf_l, ed_vs, ed_gs_l = ed_p.chunk(4, dim=-1)
            ed_gf = (0.12 + 0.65 * torch.sigmoid(ed_gf_l)) * pm_f[..., None]
            ed_gs = (0.02 + 0.48 * torch.sigmoid(ed_gs_l)) * (ev_gate * act_sup * pm_f)[..., None]
            z_ed_f, z_ed_f_end = _causal_gated_scan(1.0 - ed_gf, ed_gf * torch.tanh(ed_vf), st0.z_edge_fast.to(dev))
            z_ed_s, z_ed_s_end = _causal_gated_scan(1.0 - ed_gs, ed_gs * torch.tanh(ed_vs), st0.z_edge_slow.to(dev))

            next_state = BeliefCacheM3(
                z_cv_fast=z_cv_f_end.detach(),
                z_cv_slow=z_cv_s_end.detach(),
                z_mv_fast=z_mv_f_end.detach(),
                z_mv_slow=z_mv_s_end.detach(),
                z_edge_fast=z_ed_f_end.detach(),
                z_edge_slow=z_ed_s_end.detach(),
                pred_ring=pred_all[:, -H:].detach(),
                pred_valid_ring=pvalid_all[:, -H:].detach(),
                pred_band_ring=pband_all[:, -H:].detach(),
                pred_frame_ring=pframe_all[:, -H:].detach(),
                pred_step1_lin_ring=p1lin_all[:, -H:].detach(),
                arr_t_ring=arr_t_all[:, -H:].detach(),
                arr_y_ring=arr_y_all[:, -H:].detach(),
                arr_frame_ring=arr_frame_all[:, -H:].detach(),
                mv_act_ring=u_all[:, -H:].detach(),
                mv_real_ring=ur_all[:, -H:].detach(),
                mv_real_tot_ring=urt_all[:, -H:].detach(),
                mv_real_valid_ring=urv_all[:, -H:].detach(),
                prev_gap_slew=gap_slew_can[:, -1].detach(),
                prev_ach_known=has_rb_f[:, -1].detach(),
                prev_slew_norm=slew_norm_cur[:, -1].detach(),
                last_samp_t=cur_last_samp_t_end.detach(),
                last_samp_id=cur_last_id_end.detach(),
                y_rec_last=y_rec_end.detach(),
                mv_coact_ema=mv_co_end.detach(),
                mv_e_ema=mv_e_end.detach(),
                mv_sat_ema=mv_sat_end.detach(),
                mv_conf_ema=mv_conf_end.detach(),
                steps_seen=int(st0.steps_seen) + T,
            )

        # 6. Residual belief injection ahead of planner (inactive slots remain strictly zero)
        z_ed_cat = torch.cat((z_ed_f, z_ed_s), dim=-1)
        cv_den = cm_f.sum(dim=-1).clamp_min(1.0)[..., None, None]
        mv_den = w_m.sum(dim=-1).clamp_min(1.0)[..., None, None]
        ed_to_cv = (z_ed_cat * w_m[..., None, :, None]).sum(dim=-2) / mv_den
        ed_to_mv = (z_ed_cat * cm_f[..., :, None, None]).sum(dim=-3) / cv_den
        h_cv_out = h_cv + self.cv_out(torch.cat((z_cv_f, z_cv_s, ed_to_cv), dim=-1).to(dt)) * cv_mask[..., None]
        h_mv_out = h_mv + self.mv_out(torch.cat((z_mv_f, z_mv_s, ed_to_mv), dim=-1).to(dt)) * mv_mask[..., None]
        z_pair_out = z_pair + self.edge_out(z_ed_cat.to(dt)) * pm_f.to(dt)[..., None]
        return h_cv_out, h_mv_out, z_pair_out, pred_dy, indep_exc, next_state

    def forward_seq(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        state0: Optional[BeliefCacheM3] = None,
        mv_weight: Optional[torch.Tensor] = None,
        freeze_belief: bool = False,
        cv_value: Optional[torch.Tensor] = None,
        cv_band: Optional[torch.Tensor] = None,
        cv_sample_id: Optional[torch.Tensor] = None,
        cv_frame_id: Optional[torch.Tensor] = None,
        cv_age_steps: Optional[torch.Tensor] = None,
        mv_ach_known: Optional[torch.Tensor] = None,
        mv_du_real: Optional[torch.Tensor] = None,
        mv_du_real_valid: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, BeliefCacheM3]:
        return self._run_window(
            h_cv, h_mv, z_pair, cv_feat, mv_feat, cv_mask, mv_mask,
            state0=state0, mv_weight=mv_weight, freeze_belief=freeze_belief,
            cv_value=cv_value, cv_band=cv_band, cv_sample_id=cv_sample_id, cv_frame_id=cv_frame_id,
            cv_age_steps=cv_age_steps,
            mv_ach_known=mv_ach_known, mv_du_real=mv_du_real, mv_du_real_valid=mv_du_real_valid,
        )

    def forward_step(
        self,
        h_cv: torch.Tensor,
        h_mv: torch.Tensor,
        z_pair: torch.Tensor,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state0: Optional[BeliefCacheM3],
        *,
        mv_weight: Optional[torch.Tensor] = None,
        freeze_belief: bool = False,
        cv_value: Optional[torch.Tensor] = None,
        cv_band: Optional[torch.Tensor] = None,
        cv_sample_id: Optional[torch.Tensor] = None,
        cv_frame_id: Optional[torch.Tensor] = None,
        cv_age_steps: Optional[torch.Tensor] = None,
        mv_ach_known: Optional[torch.Tensor] = None,
        mv_du_real: Optional[torch.Tensor] = None,
        mv_du_real_valid: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, BeliefCacheM3]:
        return self._run_window(
            h_cv, h_mv, z_pair, cv_feat, mv_feat, cv_mask, mv_mask,
            state0=state0, mv_weight=mv_weight, freeze_belief=freeze_belief,
            cv_value=cv_value, cv_band=cv_band, cv_sample_id=cv_sample_id, cv_frame_id=cv_frame_id,
            cv_age_steps=cv_age_steps,
            mv_ach_known=mv_ach_known, mv_du_real=mv_du_real, mv_du_real_valid=mv_du_real_valid,
        )


# ==============================================================================
# 4. Exact Recurrent State & Snapshot / Clone-Expand (`PolicyStateM3`)
# ==============================================================================
@dataclass
class PolicyStateM3:
    gru_h: torch.Tensor
    ms_ema: CascadedEMACache
    pair0: Optional[GaplessPairCache]
    pair_mid: Optional[GaplessPairCache]
    pipe: Optional[PipeRingCache]
    gram_ema: Optional[torch.Tensor]
    surprise: Optional[SurpriseCacheM3]
    layers: list[LayerCacheV3]
    step: int
    slot_sign: Optional[torch.Tensor] = None
    last_on: Optional[torch.Tensor] = None
    belief: Optional[BeliefCacheM3] = None


def snapshot_policy_state_m3(
    state: Optional[PolicyStateM3],
    *,
    dst_device: Optional[torch.device] = None,
) -> Optional[PolicyStateM3]:
    if state is None:
        return None
    tgt_dev = state.gru_h.device if dst_device is None else dst_device
    cross_dev = state.gru_h.device != tgt_dev

    def _cp(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(device=tgt_dev).clone()

    def _cp_gp(gp: Optional[GaplessPairCache]) -> Optional[GaplessPairCache]:
        if gp is None:
            return None
        return GaplessPairCache(
            ema=_cp(gp.ema),
            km_ring=_cp(gp.km_ring),
            prev_cv=_cp(gp.prev_cv),
            prev_mv=_cp(gp.prev_mv),
            ptr=gp.ptr,
            filled=gp.filled,
        )

    layers_cp: list[LayerCacheV3] = []
    for lc in state.layers:
        layers_cp.append(
            LayerCacheV3(
                k_ring=_cp(lc.k_ring),
                v_ring=_cp(lc.v_ring),
                k_lag_ring=_cp(lc.k_lag_ring),
                v_lag_ring=_cp(lc.v_lag_ring),
                ptr=lc.ptr,
                filled=lc.filled,
                lag_ptr=lc.lag_ptr,
                w_lag_ring=_cp(lc.w_lag_ring) if lc.w_lag_ring is not None else None,
            )
        )
        if cross_dev and state.gru_h.device.type == "cuda":
            torch.cuda.current_stream(state.gru_h.device).synchronize()
    surp_cp = (
        SurpriseCacheM3(prev_hcv=_cp(state.surprise.prev_hcv), prev_zp=_cp(state.surprise.prev_zp), has_prev=state.surprise.has_prev)
        if state.surprise is not None
        else None
    )
    return PolicyStateM3(
        gru_h=_cp(state.gru_h),
        ms_ema=CascadedEMACache(e1=_cp(state.ms_ema.e1), e2=_cp(state.ms_ema.e2)),
        pair0=_cp_gp(state.pair0),
        pair_mid=_cp_gp(state.pair_mid),
        pipe=(
            PipeRingCache(mv_ring=_cp(state.pipe.mv_ring), ptr=state.pipe.ptr, filled=state.pipe.filled)
            if state.pipe is not None
            else None
        ),
        gram_ema=_cp(state.gram_ema) if state.gram_ema is not None else None,
        surprise=surp_cp,
        layers=layers_cp,
        step=state.step,
        slot_sign=_cp(state.slot_sign) if state.slot_sign is not None else None,
        last_on=_cp(state.last_on) if state.last_on is not None else None,
        belief=_snapshot_belief_cache(state.belief, dst_device=tgt_dev),
    )


def clone_expand_policy_state_m3(
    state: Optional[PolicyStateM3],
    idx_b: torch.Tensor,
    K: int,
    *,
    B_orig: int,
    N: int,
    dst_device: Optional[torch.device] = None,
) -> Optional[PolicyStateM3]:
    if state is None:
        return None
    src_dev = state.gru_h.device
    tgt_dev = src_dev if dst_device is None else dst_device
    cross_dev = src_dev != tgt_dev
    idx = idx_b.to(device=src_dev, dtype=torch.long)
    K_int = int(K)
    Bu = int(idx.numel())
    B_new = Bu * K_int

    def _mv(t: torch.Tensor, batch_dim: int = 0) -> torch.Tensor:
        t_dst = t.to(device=tgt_dev).contiguous()
        return t_dst.repeat_interleave(K_int, dim=batch_dim).contiguous() if K_int > 1 else t_dst.clone()

    def _clone_gp(gp: Optional[GaplessPairCache]) -> Optional[GaplessPairCache]:
        if gp is None:
            return None
        return GaplessPairCache(
            ema=_mv(gp.ema[idx]),
            km_ring=_mv(gp.km_ring[idx]),
            prev_cv=_mv(gp.prev_cv[idx]),
            prev_mv=_mv(gp.prev_mv[idx]),
            ptr=gp.ptr,
            filled=gp.filled,
        )

    N_st = int(state.ms_ema.e1.shape[1])
    nl, _, d = state.gru_h.shape
    gh = _mv(state.gru_h.reshape(nl, B_orig, N_st, d)[:, idx], batch_dim=1).reshape(nl, B_new * N_st, d).contiguous()
    ms = CascadedEMACache(e1=_mv(state.ms_ema.e1[idx]), e2=_mv(state.ms_ema.e2[idx]))
    p0 = _clone_gp(state.pair0)
    pmid = _clone_gp(state.pair_mid)
    pipe = (
        PipeRingCache(mv_ring=_mv(state.pipe.mv_ring[idx]), ptr=state.pipe.ptr, filled=state.pipe.filled)
        if state.pipe is not None
        else None
    )
    gram = _mv(state.gram_ema[idx]) if state.gram_ema is not None else None
    surp = (
        SurpriseCacheM3(prev_hcv=_mv(state.surprise.prev_hcv[idx]), prev_zp=_mv(state.surprise.prev_zp[idx]), has_prev=state.surprise.has_prev)
        if state.surprise is not None
        else None
    )

    layers_new: list[LayerCacheV3] = []
    for lc in state.layers:
        _, H, W, dh = lc.k_ring.shape
        kr = _mv(lc.k_ring.reshape(B_orig, N_st, H, W, dh)[idx]).reshape(B_new * N_st, H, W, dh).contiguous()
        vr = _mv(lc.v_ring.reshape(B_orig, N_st, H, W, dh)[idx]).reshape(B_new * N_st, H, W, dh).contiguous()
        klr = _mv(lc.k_lag_ring[idx])
        vlr = _mv(lc.v_lag_ring[idx])
        wlr = _mv(lc.w_lag_ring[idx]) if lc.w_lag_ring is not None else None
        if cross_dev:
            if tgt_dev.type == "cuda":
                torch.cuda.current_stream(tgt_dev).synchronize()
            elif src_dev.type == "cuda":
                torch.cuda.current_stream(src_dev).synchronize()
        layers_new.append(
            LayerCacheV3(
                k_ring=kr,
                v_ring=vr,
                k_lag_ring=klr,
                v_lag_ring=vlr,
                ptr=lc.ptr,
                filled=lc.filled,
                lag_ptr=lc.lag_ptr,
                w_lag_ring=wlr,
            )
        )

    return PolicyStateM3(
        gru_h=gh,
        ms_ema=ms,
        pair0=p0,
        pair_mid=pmid,
        pipe=pipe,
        gram_ema=gram,
        surprise=surp,
        layers=layers_new,
        step=state.step,
        slot_sign=_mv(state.slot_sign[idx]) if state.slot_sign is not None else None,
        last_on=_mv(state.last_on[idx]) if state.last_on is not None else None,
        belief=_clone_expand_belief_cache(state.belief, idx, K_int, tgt_dev),
    )


def _expand_policy_state_m3_to_dual(
    state: PolicyStateM3,
    B: int,
    ncv: int,
    nmv: int,
    *,
    slot_sign: Optional[torch.Tensor] = None,
    gru: Optional[nn.GRU] = None,
) -> PolicyStateM3:
    N_new = ncv + 2 * nmv
    if state.ms_ema.e1.shape[1] == N_new:
        return state
    ss = state.slot_sign if slot_sign is None else slot_sign
    gh = _expand_gru_h_to_dual(state.gru_h, B, ncv, nmv, slot_sign=ss, gru=gru, step=state.step)
    ms = CascadedEMACache(
        e1=torch.cat((state.ms_ema.e1[:, :ncv], _pad_and_place_mv_slots(state.ms_ema.e1[:, ncv:], nmv, 1, ss)), dim=1),
        e2=torch.cat((state.ms_ema.e2[:, :ncv], _pad_and_place_mv_slots(state.ms_ema.e2[:, ncv:], nmv, 1, ss)), dim=1),
    )
    pipe = (
        PipeRingCache(mv_ring=_pad_and_place_mv_slots(state.pipe.mv_ring, nmv, 1, ss), ptr=state.pipe.ptr, filled=state.pipe.filled)
        if state.pipe is not None
        else None
    )
    if state.gram_ema is not None:
        gram = _pad_and_place_mv_slots(_pad_and_place_mv_slots(state.gram_ema, nmv, 1, ss), nmv, 2, ss)
    else:
        gram = None
    surp = (
        SurpriseCacheM3(
            prev_hcv=state.surprise.prev_hcv,
            prev_zp=_pad_and_place_mv_slots(state.surprise.prev_zp, nmv, 2, ss),
            has_prev=state.surprise.has_prev,
        )
        if state.surprise is not None
        else None
    )
    layers_new = [
        _expand_layer_cache_to_dual(lc, B, ncv, nmv, slot_sign=ss, on_mask=state.last_on)
        for lc in state.layers
    ]
    return PolicyStateM3(
        gru_h=gh,
        ms_ema=ms,
        pair0=_expand_gapless_pair_to_dual(state.pair0, nmv, slot_sign=ss),
        pair_mid=_expand_gapless_pair_to_dual(state.pair_mid, nmv, slot_sign=ss),
        pipe=pipe,
        gram_ema=gram,
        surprise=surp,
        layers=[lc for lc in layers_new if lc is not None],
        step=state.step,
        slot_sign=None,
        last_on=None,
        belief=_expand_belief_cache_to_dual(state.belief, nmv, slot_sign=ss),
    )


# ==============================================================================
# 4c. Whole-Row Realized Physical Second-Moment & Directional Certificate (#349, #352, #354)
# ==============================================================================
_FP64_U: float = 0.5 * float(torch.finfo(torch.float64).eps)  # IEEE-754 unit roundoff u = 2^-53
_FP64_TINY: float = float(torch.finfo(torch.float64).tiny)     # IEEE-754 min positive normal 2^-1022


def _higham_gamma(n: int) -> float:
    """Higham forward-rounding constant gamma_n = n*u / (1 - n*u) for IEEE-754 FP64 (#354)."""
    k = max(0, int(n))
    if k == 0:
        return 0.0
    nu = float(k) * _FP64_U
    if nu >= 0.5:
        return 1.0
    return nu / (1.0 - nu)


def _is_signed_perm_batch(M: torch.Tensor) -> torch.Tensor:
    """Return `(B,)` bool True iff `M[b]` is an exact signed permutation (entries in {-1,0,+1}, 1 nonzero/row&col)."""
    a = M.abs()
    zero_or_one = (a == 0.0) | (a == 1.0)
    nz = a == 1.0
    return (
        zero_or_one.all(dim=(-2, -1))
        & (nz.sum(dim=-1) == 1).all(dim=-1)
        & (nz.sum(dim=-2) == 1).all(dim=-1)
    )


@dataclass
class PhysSecondMomentCache:
    """Whole-row unmasked realized physical second-moment state separated from authority/saturation (#349, #352, #354).

    Maintains strictly separated layers:
      1) Accumulated whole-row moments & running IEEE-754 forward-rounding error envelopes (FP64, identical epoch):
         - `C_x`, `R_C_x`: `(B, m*L, m*L)` realized input Gram matrix and entrywise error envelope `|C_x - C_x*| <= R_C_x`.
         - `C_xy`, `R_C_xy`: `(B, m*L, m*L)` paired complete-MV + fresh-CV Gram matrix & entrywise error envelope.
         - `B_xy`, `R_B_xy`: `(B, ncv, m*L)` paired cross-moment `sum w_t dy_t phi_t^T` & entrywise error envelope.
         - `D_xy`, `R_D_xy`: `(B, ncv, ncv)` paired output second moment `sum w_t dy_t dy_t^T` & entrywise error envelope
           on the EXACT same rows, weights, decay, and coordinate epoch as `(C_xy, B_xy)` (#349 comment 2).
         - `n_x_rows`, `n_xy_rows`: `(B,)` effective row counts.
      2) Continuous input lag queue & measurement difference endpoints (broken on freeze/scale/dt/mask boundaries):
         - `fir_ring`, `fir_valid`: `(B, L, m)` / `(B, L)` causal FIR lag buffer for lagged physical systems.
         - `prev_y`, `prev_y_valid`, `prev_frame`: `(B, ncv)` previous fresh CV observation & frame ID for `dy_t`.
         - `gap_open`: `(B,)` bool flag marking a freeze/discontinuity breakpoint awaiting re-anchor before resuming.
      3) Per-unit coordinate-epoch & contract certification trackers (changing one unit never drifts untouched units):
         - `active_cv_frame`, `active_mv_frame`: `(B, ncv)` / `(B, nmv)` int64 active coordinate frames (`-1` = unset).
         - `active_dt`: `(B,)` FP64 active sampling period (`<= 0` = unset).
         - `active_cv_mask`, `active_mv_mask`: `(B, ncv)` / `(B, nmv)` bool active channel identity masks.
         - `has_active_epoch`: `(B,)` bool indicating whether unit `b` has initialized an active coordinate epoch.
         - `coord_epoch`: `(B,)` int64 monotonically incremented on every per-unit coordinate/boundary reset.
         - `coord_contract_certified`: `(B,)` bool (`True` iff every step in the current epoch certifies BOTH MV and
           CV coordinates via physical units, explicit per-side fixed-scale pledges, or stamped frame IDs; #352 c2, #356).
         - `mv_coord_certified`, `cv_coord_certified`: `(B,)` bool independent per-side coordinate certification flags.
    """

    C_x: torch.Tensor
    C_xy: torch.Tensor
    B_xy: torch.Tensor
    D_xy: torch.Tensor
    R_C_x: torch.Tensor
    R_C_xy: torch.Tensor
    R_B_xy: torch.Tensor
    R_D_xy: torch.Tensor
    n_x_rows: torch.Tensor
    n_xy_rows: torch.Tensor
    n_x_updates: torch.Tensor
    n_xy_updates: torch.Tensor
    fir_ring: torch.Tensor
    r_fir_ring: torch.Tensor
    fir_valid: torch.Tensor
    prev_y: torch.Tensor
    r_prev_y: torch.Tensor
    prev_y_valid: torch.Tensor
    prev_frame: torch.Tensor
    gap_open: torch.Tensor
    active_cv_frame: torch.Tensor
    active_mv_frame: torch.Tensor
    has_active_cv_frame: torch.Tensor
    has_active_mv_frame: torch.Tensor
    active_dt: torch.Tensor
    active_cv_mask: torch.Tensor
    active_mv_mask: torch.Tensor
    has_active_epoch: torch.Tensor
    coord_epoch: torch.Tensor
    coord_contract_certified: torch.Tensor
    mv_coord_certified: torch.Tensor
    cv_coord_certified: torch.Tensor
    diagonal_bound_applicable: torch.Tensor
    fir_lags: int = 1
    decay: float = 1.0

    def clone(self, dst_device: Optional[torch.device] = None) -> "PhysSecondMomentCache":
        mv = lambda t: (t.detach().to(dst_device).clone() if dst_device is not None else t.detach().clone())  # noqa: E731
        return PhysSecondMomentCache(
            C_x=mv(self.C_x),
            C_xy=mv(self.C_xy),
            B_xy=mv(self.B_xy),
            D_xy=mv(self.D_xy),
            R_C_x=mv(self.R_C_x),
            R_C_xy=mv(self.R_C_xy),
            R_B_xy=mv(self.R_B_xy),
            R_D_xy=mv(self.R_D_xy),
            n_x_rows=mv(self.n_x_rows),
            n_xy_rows=mv(self.n_xy_rows),
            n_x_updates=mv(self.n_x_updates),
            n_xy_updates=mv(self.n_xy_updates),
            fir_ring=mv(self.fir_ring),
            r_fir_ring=mv(self.r_fir_ring),
            fir_valid=mv(self.fir_valid),
            prev_y=mv(self.prev_y),
            r_prev_y=mv(self.r_prev_y),
            prev_y_valid=mv(self.prev_y_valid),
            prev_frame=mv(self.prev_frame),
            gap_open=mv(self.gap_open),
            active_cv_frame=mv(self.active_cv_frame),
            active_mv_frame=mv(self.active_mv_frame),
            has_active_cv_frame=mv(self.has_active_cv_frame),
            has_active_mv_frame=mv(self.has_active_mv_frame),
            active_dt=mv(self.active_dt),
            active_cv_mask=mv(self.active_cv_mask),
            active_mv_mask=mv(self.active_mv_mask),
            has_active_epoch=mv(self.has_active_epoch),
            coord_epoch=mv(self.coord_epoch),
            coord_contract_certified=mv(self.coord_contract_certified),
            mv_coord_certified=mv(self.mv_coord_certified),
            cv_coord_certified=mv(self.cv_coord_certified),
            diagonal_bound_applicable=mv(self.diagonal_bound_applicable),
            fir_lags=int(self.fir_lags),
            decay=float(self.decay),
        )

    def zeros_like(self) -> "PhysSecondMomentCache":
        return PhysSecondMomentCache(
            C_x=torch.zeros_like(self.C_x),
            C_xy=torch.zeros_like(self.C_xy),
            B_xy=torch.zeros_like(self.B_xy),
            D_xy=torch.zeros_like(self.D_xy),
            R_C_x=torch.zeros_like(self.R_C_x),
            R_C_xy=torch.zeros_like(self.R_C_xy),
            R_B_xy=torch.zeros_like(self.R_B_xy),
            R_D_xy=torch.zeros_like(self.R_D_xy),
            n_x_rows=torch.zeros_like(self.n_x_rows),
            n_xy_rows=torch.zeros_like(self.n_xy_rows),
            n_x_updates=torch.zeros_like(self.n_x_updates),
            n_xy_updates=torch.zeros_like(self.n_xy_updates),
            fir_ring=torch.zeros_like(self.fir_ring),
            r_fir_ring=torch.zeros_like(self.r_fir_ring),
            fir_valid=torch.zeros_like(self.fir_valid),
            prev_y=torch.zeros_like(self.prev_y),
            r_prev_y=torch.zeros_like(self.r_prev_y),
            prev_y_valid=torch.zeros_like(self.prev_y_valid),
            prev_frame=torch.full_like(self.prev_frame, -1),
            gap_open=torch.zeros_like(self.gap_open),
            active_cv_frame=torch.zeros_like(self.active_cv_frame),
            active_mv_frame=torch.zeros_like(self.active_mv_frame),
            has_active_cv_frame=torch.zeros_like(self.has_active_cv_frame),
            has_active_mv_frame=torch.zeros_like(self.has_active_mv_frame),
            active_dt=torch.full_like(self.active_dt, -1.0),
            active_cv_mask=torch.zeros_like(self.active_cv_mask),
            active_mv_mask=torch.zeros_like(self.active_mv_mask),
            has_active_epoch=torch.zeros_like(self.has_active_epoch),
            coord_epoch=self.coord_epoch + 1,
            coord_contract_certified=torch.ones_like(self.coord_contract_certified),
            mv_coord_certified=torch.ones_like(self.mv_coord_certified),
            cv_coord_certified=torch.ones_like(self.cv_coord_certified),
            diagonal_bound_applicable=torch.ones_like(self.diagonal_bound_applicable),
            fir_lags=int(self.fir_lags),
            decay=float(self.decay),
        )


def init_phys_second_moment_cache(
    B: int,
    ncv: int,
    nmv: int,
    *,
    fir_lags: int = 1,
    decay: float = 1.0,
    device: torch.device | str = "cpu",
) -> PhysSecondMomentCache:
    """Initialize an empty whole-row realized physical second-moment cache (#349, #352, #354, #356, #358)."""
    L = max(1, int(fir_lags))
    dec = float(decay)
    if not (0.0 < dec <= 1.0):
        raise ValueError(f"decay must be in (0, 1], got {decay!r}")
    dev = torch.device(device)
    pdim = int(nmv) * L
    return PhysSecondMomentCache(
        C_x=torch.zeros((B, pdim, pdim), device=dev, dtype=torch.float64),
        C_xy=torch.zeros((B, pdim, pdim), device=dev, dtype=torch.float64),
        B_xy=torch.zeros((B, int(ncv), pdim), device=dev, dtype=torch.float64),
        D_xy=torch.zeros((B, int(ncv), int(ncv)), device=dev, dtype=torch.float64),
        R_C_x=torch.zeros((B, pdim, pdim), device=dev, dtype=torch.float64),
        R_C_xy=torch.zeros((B, pdim, pdim), device=dev, dtype=torch.float64),
        R_B_xy=torch.zeros((B, int(ncv), pdim), device=dev, dtype=torch.float64),
        R_D_xy=torch.zeros((B, int(ncv), int(ncv)), device=dev, dtype=torch.float64),
        n_x_rows=torch.zeros((B,), device=dev, dtype=torch.float64),
        n_xy_rows=torch.zeros((B,), device=dev, dtype=torch.float64),
        n_x_updates=torch.zeros((B,), device=dev, dtype=torch.long),
        n_xy_updates=torch.zeros((B,), device=dev, dtype=torch.long),
        fir_ring=torch.zeros((B, L, int(nmv)), device=dev, dtype=torch.float64),
        r_fir_ring=torch.zeros((B, L, int(nmv)), device=dev, dtype=torch.float64),
        fir_valid=torch.zeros((B, L), device=dev, dtype=torch.bool),
        prev_y=torch.zeros((B, int(ncv)), device=dev, dtype=torch.float64),
        r_prev_y=torch.zeros((B, int(ncv)), device=dev, dtype=torch.float64),
        prev_y_valid=torch.zeros((B, int(ncv)), device=dev, dtype=torch.bool),
        prev_frame=torch.full((B, int(ncv)), -1, device=dev, dtype=torch.long),
        gap_open=torch.zeros((B,), device=dev, dtype=torch.bool),
        active_cv_frame=torch.zeros((B, int(ncv)), device=dev, dtype=torch.long),
        active_mv_frame=torch.zeros((B, int(nmv)), device=dev, dtype=torch.long),
        has_active_cv_frame=torch.zeros((B, int(ncv)), device=dev, dtype=torch.bool),
        has_active_mv_frame=torch.zeros((B, int(nmv)), device=dev, dtype=torch.bool),
        active_dt=torch.full((B,), -1.0, device=dev, dtype=torch.float64),
        active_cv_mask=torch.zeros((B, int(ncv)), device=dev, dtype=torch.bool),
        active_mv_mask=torch.zeros((B, int(nmv)), device=dev, dtype=torch.bool),
        has_active_epoch=torch.zeros((B,), device=dev, dtype=torch.bool),
        coord_epoch=torch.zeros((B,), device=dev, dtype=torch.long),
        coord_contract_certified=torch.ones((B,), device=dev, dtype=torch.bool),
        mv_coord_certified=torch.ones((B,), device=dev, dtype=torch.bool),
        cv_coord_certified=torch.ones((B,), device=dev, dtype=torch.bool),
        diagonal_bound_applicable=torch.ones((B,), device=dev, dtype=torch.bool),
        fir_lags=L,
        decay=dec,
    )


@torch.no_grad()
def transform_phys_second_moments(
    cache: PhysSecondMomentCache,
    *,
    D_in: Optional[torch.Tensor] = None,
    E_out: Optional[torch.Tensor] = None,
    new_mv_frame_id: Optional[torch.Tensor] = None,
    new_cv_frame_id: Optional[torch.Tensor] = None,
    bump_epoch: bool = True,
) -> PhysSecondMomentCache:
    """Apply an exact verified linear coordinate basis change to `PhysSecondMomentCache` (#352, #354).

    Given verified new-coordinate transforms `x_new = D_in @ x_old` and `y_new = E_out @ y_old`,
    consistently transforms all accumulated moments, Higham entrywise error envelopes `(R_C, R_B, R_D)`,
    FIR lag history, and CV difference endpoints:
      - `C_x <- D_blk @ C_x @ D_blk^T`, `C_xy <- D_blk @ C_xy @ D_blk^T` (`D_blk = block_diag(D_in, ..., D_in)`)
      - `B_xy <- E_out @ B_xy @ D_blk^T`
      - `D_xy <- E_out @ D_xy @ E_out^T`
      - `fir_ring[:, lag, :] <- fir_ring[:, lag, :] @ D_in^T`
      - `prev_y <- prev_y @ E_out^T`
    Callers MUST also transform priors/queries/bounds consistently (`A_new = E_out A D_blk^{-1}`,
    `rho_new = ||E_out||_2 ||D_in^{-1}||_2 rho`, `sigma_new = ||E_out||_2 sigma`).
    """
    dev = cache.C_x.device
    B, ncv = int(cache.B_xy.shape[0]), int(cache.B_xy.shape[1])
    L, nmv = int(cache.fir_lags), int(cache.fir_ring.shape[2])
    pdim = L * nmv
    gp = _higham_gamma(pdim)
    gc = _higham_gamma(ncv)
    up_mul = 1.0 + 4.0 * _FP64_U

    gm = _higham_gamma(nmv)
    d_exact_perm = torch.ones((B,), device=dev, dtype=torch.bool)
    e_exact_perm = torch.ones((B,), device=dev, dtype=torch.bool)

    if D_in is not None:
        Dm = D_in.detach().to(device=dev, dtype=torch.float64)
        if Dm.ndim == 2 and Dm.shape == (nmv, nmv):
            Dm = Dm[None].expand(B, nmv, nmv)
        elif not (Dm.ndim == 3 and Dm.shape == (B, nmv, nmv)):
            raise ValueError(f"D_in must have shape ({nmv}, {nmv}) or ({B}, {nmv}, {nmv}), got {tuple(Dm.shape)}")
        d_exact_perm = _is_signed_perm_batch(Dm)
        gp_b = torch.where(d_exact_perm, torch.zeros((B,), device=dev, dtype=torch.float64), torch.full((B,), gp, device=dev, dtype=torch.float64))[:, None, None]
        gm_b = torch.where(d_exact_perm, torch.zeros((B,), device=dev, dtype=torch.float64), torch.full((B,), gm, device=dev, dtype=torch.float64))[:, None, None]
        if L == 1:
            D_blk = Dm
        else:
            D_blk = torch.zeros((B, pdim, pdim), device=dev, dtype=torch.float64)
            for lag in range(L):
                s0 = lag * nmv
                D_blk[:, s0 : s0 + nmv, s0 : s0 + nmv] = Dm
        D_abs = D_blk.abs()
        DT = D_blk.transpose(-1, -2)
        DT_abs = D_abs.transpose(-1, -2)

        T_cx = torch.matmul(D_blk, cache.C_x)
        R_T_cx = torch.matmul(D_abs, cache.R_C_x) + gp_b * torch.matmul(D_abs, cache.C_x.abs())
        new_C_x = torch.matmul(T_cx, DT)
        new_R_C_x = (torch.matmul(R_T_cx, DT_abs) + gp_b * torch.matmul(T_cx.abs(), DT_abs)) * up_mul

        T_cxy = torch.matmul(D_blk, cache.C_xy)
        R_T_cxy = torch.matmul(D_abs, cache.R_C_xy) + gp_b * torch.matmul(D_abs, cache.C_xy.abs())
        new_C_xy = torch.matmul(T_cxy, DT)
        new_R_C_xy = (torch.matmul(R_T_cxy, DT_abs) + gp_b * torch.matmul(T_cxy.abs(), DT_abs)) * up_mul

        DmT = Dm.transpose(-1, -2)
        DmT_abs = DmT.abs()
        new_fir = torch.matmul(cache.fir_ring, DmT)
        # Propagate FIR lag conversion rounding radius (#358 B)
        new_r_fir = torch.where(
            cache.fir_valid[:, :, None],
            (torch.matmul(cache.r_fir_ring, DmT_abs) + gm_b * torch.matmul(cache.fir_ring.abs(), DmT_abs)) * up_mul,
            torch.zeros_like(cache.r_fir_ring),
        )
    else:
        D_blk = None
        DT = None
        DT_abs = None
        gp_b = None
        new_C_x = cache.C_x.detach().clone()
        new_C_xy = cache.C_xy.detach().clone()
        new_R_C_x = cache.R_C_x.detach().clone()
        new_R_C_xy = cache.R_C_xy.detach().clone()
        new_fir = cache.fir_ring.detach().clone()
        new_r_fir = cache.r_fir_ring.detach().clone()

    if E_out is not None:
        Em = E_out.detach().to(device=dev, dtype=torch.float64)
        if Em.ndim == 2 and Em.shape == (ncv, ncv):
            Em = Em[None].expand(B, ncv, ncv)
        elif not (Em.ndim == 3 and Em.shape == (B, ncv, ncv)):
            raise ValueError(f"E_out must have shape ({ncv}, {ncv}) or ({B}, {ncv}, {ncv}), got {tuple(Em.shape)}")
        e_exact_perm = _is_signed_perm_batch(Em)
        gc_b = torch.where(e_exact_perm, torch.zeros((B,), device=dev, dtype=torch.float64), torch.full((B,), gc, device=dev, dtype=torch.float64))[:, None, None]
        E_abs = Em.abs()
        ET = Em.transpose(-1, -2)
        ET_abs = E_abs.transpose(-1, -2)

        T_d = torch.matmul(Em, cache.D_xy)
        R_T_d = torch.matmul(E_abs, cache.R_D_xy) + gc_b * torch.matmul(E_abs, cache.D_xy.abs())
        new_D_xy = torch.matmul(T_d, ET)
        new_R_D_xy = (torch.matmul(R_T_d, ET_abs) + gc_b * torch.matmul(T_d.abs(), ET_abs)) * up_mul

        new_prev_y = torch.where(
            cache.prev_y_valid,
            torch.matmul(cache.prev_y[:, None, :], ET)[:, 0, :],
            torch.zeros_like(cache.prev_y),
        )
        # Propagate retained measurement endpoint conversion rounding radius (#358 B)
        raw_r_prev_y = (
            torch.matmul(cache.r_prev_y[:, None, :], ET_abs)[:, 0, :]
            + gc_b[:, 0, :] * torch.matmul(cache.prev_y.abs()[:, None, :], ET_abs)[:, 0, :]
        ) * up_mul
        new_r_prev_y = torch.where(cache.prev_y_valid, raw_r_prev_y, torch.zeros_like(cache.r_prev_y))
    else:
        Em = None
        E_abs = None
        gc_b = None
        new_D_xy = cache.D_xy.detach().clone()
        new_R_D_xy = cache.R_D_xy.detach().clone()
        new_prev_y = cache.prev_y.detach().clone()
        new_r_prev_y = cache.r_prev_y.detach().clone()

    new_B_xy = cache.B_xy.detach().clone()
    new_R_B_xy = cache.R_B_xy.detach().clone()
    if Em is not None and E_abs is not None and gc_b is not None:
        T_b = torch.matmul(Em, new_B_xy)
        new_R_B_xy = (torch.matmul(E_abs, new_R_B_xy) + gc_b * torch.matmul(E_abs, new_B_xy.abs())) * up_mul
        new_B_xy = T_b
    if D_blk is not None and DT is not None and DT_abs is not None and gp_b is not None:
        T_b2 = torch.matmul(new_B_xy, DT)
        new_R_B_xy = (torch.matmul(new_R_B_xy, DT_abs) + gp_b * torch.matmul(new_B_xy.abs(), DT_abs)) * up_mul
        new_B_xy = T_b2

    # Diagonal-only Jeannerod-Rump bound is invalidated by any non-permutation linear basis change (#358 A)
    next_diag_ok = cache.diagonal_bound_applicable & d_exact_perm & e_exact_perm

    if new_mv_frame_id is not None:
        mfid = new_mv_frame_id.detach().to(device=dev, dtype=torch.long)
        if mfid.ndim == 1:
            mfid = mfid[:, None].expand(B, nmv)
        next_active_mv_frame = torch.where(cache.has_active_mv_frame, mfid, cache.active_mv_frame)
    else:
        next_active_mv_frame = cache.active_mv_frame.detach().clone()

    if new_cv_frame_id is not None:
        cfid = new_cv_frame_id.detach().to(device=dev, dtype=torch.long)
        if cfid.ndim == 1:
            cfid = cfid[:, None].expand(B, ncv)
        next_prev_frame = torch.where(cache.prev_y_valid, cfid, cache.prev_frame)
        next_active_cv_frame = torch.where(cache.has_active_cv_frame, cfid, cache.active_cv_frame)
    else:
        next_prev_frame = cache.prev_frame.detach().clone()
        next_active_cv_frame = cache.active_cv_frame.detach().clone()

    return PhysSecondMomentCache(
        C_x=new_C_x,
        C_xy=new_C_xy,
        B_xy=new_B_xy,
        D_xy=new_D_xy,
        R_C_x=new_R_C_x,
        R_C_xy=new_R_C_xy,
        R_B_xy=new_R_B_xy,
        R_D_xy=new_R_D_xy,
        n_x_rows=cache.n_x_rows.detach().clone(),
        n_xy_rows=cache.n_xy_rows.detach().clone(),
        n_x_updates=cache.n_x_updates.detach().clone(),
        n_xy_updates=cache.n_xy_updates.detach().clone(),
        fir_ring=new_fir,
        r_fir_ring=new_r_fir,
        fir_valid=cache.fir_valid.detach().clone(),
        prev_y=new_prev_y,
        r_prev_y=new_r_prev_y,
        prev_y_valid=cache.prev_y_valid.detach().clone(),
        prev_frame=next_prev_frame,
        gap_open=cache.gap_open.detach().clone(),
        active_cv_frame=next_active_cv_frame,
        active_mv_frame=next_active_mv_frame,
        has_active_cv_frame=cache.has_active_cv_frame.detach().clone(),
        has_active_mv_frame=cache.has_active_mv_frame.detach().clone(),
        active_dt=cache.active_dt.detach().clone(),
        active_cv_mask=cache.active_cv_mask.detach().clone(),
        active_mv_mask=cache.active_mv_mask.detach().clone(),
        has_active_epoch=cache.has_active_epoch.detach().clone(),
        coord_epoch=(cache.coord_epoch + 1) if bump_epoch else cache.coord_epoch.detach().clone(),
        coord_contract_certified=cache.coord_contract_certified.detach().clone(),
        mv_coord_certified=cache.mv_coord_certified.detach().clone(),
        cv_coord_certified=cache.cv_coord_certified.detach().clone(),
        diagonal_bound_applicable=next_diag_ok,
        fir_lags=L,
        decay=float(cache.decay),
    )


def _two_sum_fp64(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Knuth error-free transformation in IEEE-754 binary64: `a + b == s + e` exactly in R (no overflow)."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _sub_fp64_with_err(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `a - b` in FP64 with exact non-negative residual rounding radius (0.0 iff exact in binary64)."""
    s, e = _two_sum_fp64(a, -b)
    sub_mask = ((a != 0.0) & (a.abs() < 1e-290)) | ((b != 0.0) & (b.abs() < 1e-290))
    sub_guard = torch.where(sub_mask, torch.full_like(s, 4.0 * _FP64_TINY), torch.zeros_like(s))
    r = e.abs() * (1.0 + 4.0 * _FP64_U) + sub_guard
    r = torch.where(torch.isfinite(s) & torch.isfinite(r), r, torch.zeros_like(r))
    return s, r


def _compensated_3sum_fp64(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Magnitude-sorted Knuth compensated 3-sum `a + b + c` in FP64 + rigorous non-negative rounding bound (#362).

    Adds the two largest-magnitude terms first (cancelling equal/opposite target offsets before adding a small
    increment) and compensates with TwoSum (106-bit intermediate precision). Returns `(s_out, r_err)` where
    `r_err == 0.0` whenever the exact real sum is representable in binary64 without underflow.
    """
    stacked = torch.stack((a, b, c), dim=-1)
    order = torch.argsort(stacked.abs(), dim=-1, descending=True)
    sorted_t = torch.gather(stacked, -1, order)
    t0, t1, t2 = sorted_t[..., 0], sorted_t[..., 1], sorted_t[..., 2]
    s1, e1 = _two_sum_fp64(t0, t1)
    s2, e2 = _two_sum_fp64(s1, t2)
    e_tail, e_tail_err = _two_sum_fp64(e1, e2)
    s_out, e_fin = _two_sum_fp64(s2, e_tail)
    sub_mask = (
        ((a != 0.0) & (a.abs() < 1e-290))
        | ((b != 0.0) & (b.abs() < 1e-290))
        | ((c != 0.0) & (c.abs() < 1e-290))
    )
    sub_guard = torch.where(sub_mask, torch.full_like(s_out, 4.0 * _FP64_TINY), torch.zeros_like(s_out))
    r_err = (e_fin.abs() + e_tail_err.abs()) * (1.0 + 4.0 * _FP64_U) + sub_guard
    ok = torch.isfinite(s_out) & torch.isfinite(r_err)
    r_err = torch.where(ok, r_err, torch.zeros_like(r_err))
    return s_out, r_err


@torch.no_grad()
def update_phys_second_moment_step(
    cache: PhysSecondMomentCache,
    *,
    dx_real: torch.Tensor,
    dx_valid: torch.Tensor,
    mv_mask: torch.Tensor,
    y_meas: torch.Tensor,
    cv_known: torch.Tensor,
    cv_age_steps: torch.Tensor,
    cv_mask: torch.Tensor,
    y_target_step: Optional[torch.Tensor] = None,
    r_dx_in: Optional[torch.Tensor] = None,
    r_y_in: Optional[torch.Tensor] = None,
    cv_frame_id: Optional[torch.Tensor] = None,
    mv_frame_id: Optional[torch.Tensor] = None,
    dt_s: Optional[torch.Tensor] = None,
    boundary_reset: Optional[torch.Tensor] = None,
    coord_certified: Optional[torch.Tensor] = None,
    mv_coord_certified: Optional[torch.Tensor] = None,
    cv_coord_certified: Optional[torch.Tensor] = None,
    row_weight: Optional[torch.Tensor] = None,
    freeze: bool = False,
) -> PhysSecondMomentCache:
    """Strictly causal O(1) whole-row update of realized physical second moments & Higham error bounds (#349, #352, #354).

    Rules:
      - NEVER multiplies `dx_real` by `(1 - |mv_sat|)` or `mv_confirmed` (saturated actuators that physically
        moved stay intact in fixed physical coordinates, preventing rank inflation from coordinate masking).
      - Freeze discontinuity semantics (#352): when `freeze=True`, all accumulated moments, error envelopes, and
        active coordinate epochs stay bit-exact untouched, while `fir_valid`, `prev_y_valid`, `prev_frame` are
        invalidated and `gap_open=True` is latched so unfreezing re-anchors cleanly without cross-gap splicing.
      - Per-unit coordinate & boundary isolation (#352): changing `mv_frame_id`, `dt_s`, `mv_mask`, or triggering
        `boundary_reset` on unit `b` resets ONLY unit `b`'s moments, error envelopes & FIR lag buffer (and increments
        `coord_epoch[b]`); changing `cv_frame_id` or `cv_mask` on unit `b` resets ONLY unit `b`'s paired
        `(C_xy, B_xy, D_xy, R_*_xy, n_xy_rows)` and re-anchors `prev_y[b]`. Untouched units `j != b` have 0.0 drift.
      - Running IEEE-754 forward-rounding error envelopes `(R_C_x, R_C_xy, R_B_xy, R_D_xy)` (#354): track exact
        worst-case rounding from `dy = y - prev_y`, outer products, weights, exponential decay, and summation.
      - Coordinate contract certification (#352 comment 2): if `coord_certified` is `False` on any step in an epoch,
        `coord_contract_certified[b]` latches to `False` for that epoch (moments remain available for diagnostics
        while certified interval queries refuse cross-segment claims).
    """
    dev = cache.C_x.device
    B, ncv = int(cache.B_xy.shape[0]), int(cache.B_xy.shape[1])
    L, nmv = int(cache.fir_lags), int(cache.fir_ring.shape[2])

    if freeze:
        return PhysSecondMomentCache(
            C_x=cache.C_x.detach().clone(),
            C_xy=cache.C_xy.detach().clone(),
            B_xy=cache.B_xy.detach().clone(),
            D_xy=cache.D_xy.detach().clone(),
            R_C_x=cache.R_C_x.detach().clone(),
            R_C_xy=cache.R_C_xy.detach().clone(),
            R_B_xy=cache.R_B_xy.detach().clone(),
            R_D_xy=cache.R_D_xy.detach().clone(),
            n_x_rows=cache.n_x_rows.detach().clone(),
            n_xy_rows=cache.n_xy_rows.detach().clone(),
            n_x_updates=cache.n_x_updates.detach().clone(),
            n_xy_updates=cache.n_xy_updates.detach().clone(),
            fir_ring=torch.zeros_like(cache.fir_ring),
            r_fir_ring=torch.zeros_like(cache.r_fir_ring),
            fir_valid=torch.zeros_like(cache.fir_valid),
            prev_y=torch.zeros_like(cache.prev_y),
            r_prev_y=torch.zeros_like(cache.r_prev_y),
            prev_y_valid=torch.zeros_like(cache.prev_y_valid),
            prev_frame=torch.full_like(cache.prev_frame, -1),
            gap_open=torch.ones_like(cache.gap_open),
            active_cv_frame=cache.active_cv_frame.detach().clone(),
            active_mv_frame=cache.active_mv_frame.detach().clone(),
            has_active_cv_frame=cache.has_active_cv_frame.detach().clone(),
            has_active_mv_frame=cache.has_active_mv_frame.detach().clone(),
            active_dt=cache.active_dt.detach().clone(),
            active_cv_mask=cache.active_cv_mask.detach().clone(),
            active_mv_mask=cache.active_mv_mask.detach().clone(),
            has_active_epoch=cache.has_active_epoch.detach().clone(),
            coord_epoch=cache.coord_epoch.detach().clone(),
            coord_contract_certified=cache.coord_contract_certified.detach().clone(),
            mv_coord_certified=cache.mv_coord_certified.detach().clone(),
            cv_coord_certified=cache.cv_coord_certified.detach().clone(),
            diagonal_bound_applicable=cache.diagonal_bound_applicable.detach().clone(),
            fir_lags=L,
            decay=float(cache.decay),
        )

    dx = dx_real.detach().to(device=dev, dtype=torch.float64)
    dxv = dx_valid.detach().to(device=dev) > 0.5
    mm = mv_mask.detach().to(device=dev) > 0.5
    ym = y_meas.detach().to(device=dev, dtype=torch.float64)
    ck = cv_known.detach().to(device=dev) > 0.5
    cage = cv_age_steps.detach().to(device=dev, dtype=torch.float64)
    cm = cv_mask.detach().to(device=dev) > 0.5
    if cv_frame_id is not None:
        fid = cv_frame_id.detach().to(device=dev, dtype=torch.long)
        if fid.ndim == 1:
            fid = fid[:, None].expand(B, ncv)
    else:
        fid = torch.zeros((B, ncv), device=dev, dtype=torch.long)
    if mv_frame_id is not None:
        mfid = mv_frame_id.detach().to(device=dev, dtype=torch.long)
        if mfid.ndim == 1:
            mfid = mfid[:, None].expand(B, nmv)
    else:
        mfid = torch.zeros((B, nmv), device=dev, dtype=torch.long)

    # Per-unit coordinate / sampling-period / channel-identity boundary detection (#352)
    if boundary_reset is not None:
        br = boundary_reset.detach().to(device=dev)
        if br.ndim == 0:
            br = br.reshape(1).expand(B)
        else:
            br = br.reshape(B)
        explicit_reset = br > 0.5
    else:
        explicit_reset = torch.zeros((B,), device=dev, dtype=torch.bool)

    def _norm_bool_b(arg: Optional[torch.Tensor]) -> torch.Tensor:
        if arg is None:
            return torch.ones((B,), device=dev, dtype=torch.bool)
        t_b = arg.detach().to(device=dev)
        if t_b.ndim == 0:
            t_b = t_b.reshape(1).expand(B)
        else:
            t_b = t_b.reshape(B)
        return t_b > 0.5

    step_mv_cert = _norm_bool_b(mv_coord_certified)
    step_cv_cert = _norm_bool_b(cv_coord_certified)
    step_cert = _norm_bool_b(coord_certified) & step_mv_cert & step_cv_cert

    if dt_s is not None:
        dt_cur = dt_s.detach().to(device=dev, dtype=torch.float64).reshape(-1)
        if dt_cur.numel() == 1 and B > 1:
            dt_cur = dt_cur.expand(B)
        dt_cur = dt_cur.reshape(B)
        dt_valid = torch.isfinite(dt_cur) & (dt_cur > 0.0)
        dt_max = torch.maximum(dt_cur.abs(), cache.active_dt.abs()).clamp_min(1e-12)
        dt_switched = (cache.active_dt > 0.0) & ((~dt_valid) | ((dt_cur - cache.active_dt).abs() > 1e-4 * dt_max))
        next_active_dt = torch.where(dt_valid, dt_cur, torch.full_like(cache.active_dt, -1.0))
    else:
        dt_switched = torch.zeros((B,), device=dev, dtype=torch.bool)
        next_active_dt = cache.active_dt.detach().clone()

    # Full 64-bit signed int64 comparison using explicit `has_active_*_frame` masks (zero sentinel collision!)
    mv_frame_switched = (mm & cache.has_active_mv_frame & (mfid != cache.active_mv_frame)).any(dim=-1)
    cv_frame_switched = (cm & cache.has_active_cv_frame & (fid != cache.active_cv_frame)).any(dim=-1)
    mv_mask_switched = cache.has_active_epoch & (mm != cache.active_mv_mask).any(dim=-1)
    cv_mask_switched = cache.has_active_epoch & (cm != cache.active_cv_mask).any(dim=-1)

    full_reset = explicit_reset | mv_frame_switched | dt_switched | mv_mask_switched
    paired_reset = full_reset | cv_frame_switched | cv_mask_switched
    any_reset = paired_reset

    base_C_x = torch.where(full_reset[:, None, None], torch.zeros_like(cache.C_x), cache.C_x)
    base_R_C_x = torch.where(full_reset[:, None, None], torch.zeros_like(cache.R_C_x), cache.R_C_x)
    base_nx = torch.where(full_reset, torch.zeros_like(cache.n_x_rows), cache.n_x_rows)
    base_nx_upd = torch.where(full_reset, torch.zeros_like(cache.n_x_updates), cache.n_x_updates)
    base_fir = torch.where(full_reset[:, None, None], torch.zeros_like(cache.fir_ring), cache.fir_ring)
    base_r_fir = torch.where(full_reset[:, None, None], torch.zeros_like(cache.r_fir_ring), cache.r_fir_ring)
    base_fir_v = torch.where(full_reset[:, None], torch.zeros_like(cache.fir_valid), cache.fir_valid)

    base_C_xy = torch.where(paired_reset[:, None, None], torch.zeros_like(cache.C_xy), cache.C_xy)
    base_B_xy = torch.where(paired_reset[:, None, None], torch.zeros_like(cache.B_xy), cache.B_xy)
    base_D_xy = torch.where(paired_reset[:, None, None], torch.zeros_like(cache.D_xy), cache.D_xy)
    base_R_C_xy = torch.where(paired_reset[:, None, None], torch.zeros_like(cache.R_C_xy), cache.R_C_xy)
    base_R_B_xy = torch.where(paired_reset[:, None, None], torch.zeros_like(cache.R_B_xy), cache.R_B_xy)
    base_R_D_xy = torch.where(paired_reset[:, None, None], torch.zeros_like(cache.R_D_xy), cache.R_D_xy)
    base_nxy = torch.where(paired_reset, torch.zeros_like(cache.n_xy_rows), cache.n_xy_rows)
    base_nxy_upd = torch.where(paired_reset, torch.zeros_like(cache.n_xy_updates), cache.n_xy_updates)

    # On a freeze-unfreeze re-anchor tick (`gap_open`) or `full_reset` tick, `dx` may cross the discontinuity
    # boundary, so never ingest it into `fir_ring` or `C_x`; re-anchor cleanly and resume on the next step.
    dx_boundary_blocked = cache.gap_open | full_reset
    mv_ok = (dxv & torch.isfinite(dx)) | (~mm)
    x_step_complete = mv_ok.all(dim=-1) & mm.any(dim=-1) & (~dx_boundary_blocked)  # (B,)
    dx_clean = torch.where(
        mm & dxv & torch.isfinite(dx) & (~dx_boundary_blocked[:, None]),
        dx,
        torch.zeros_like(dx),
    )

    # Shift FIR ring & its conversion/input error radii: slot 0 holds fresh incoming `dx(t)` & `r_dx_in` (#362)
    if r_dx_in is not None:
        r_dx_t = r_dx_in.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
        z_r_dx = torch.where(
            mm & dxv & torch.isfinite(dx) & torch.isfinite(r_dx_t) & (~dx_boundary_blocked[:, None]),
            r_dx_t,
            torch.zeros_like(dx_clean),
        )
    else:
        z_r_dx = torch.zeros_like(dx_clean)
    if L == 1:
        new_fir = dx_clean[:, None, :]
        new_r_fir = z_r_dx[:, None, :]
        new_fir_v = x_step_complete[:, None]
    else:
        new_fir = torch.cat((dx_clean[:, None, :], base_fir[:, :-1, :]), dim=1)
        new_r_fir = torch.cat((z_r_dx[:, None, :], base_r_fir[:, :-1, :]), dim=1)
        new_fir_v = torch.cat((x_step_complete[:, None], base_fir_v[:, :-1]), dim=1)
    phi_complete = new_fir_v.all(dim=-1)  # (B,)
    phi = new_fir.reshape(B, L * nmv)     # (B, m*L)
    r_phi = new_r_fir.reshape(B, L * nmv) # (B, m*L)

    # Fresh synchronous CV check (never reads stale `age >= 0.5`, missing `known == 0`, or cross-boundary diffs!)
    r_y_cur = (
        r_y_in.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
        if r_y_in is not None
        else torch.zeros_like(ym)
    )
    cv_fresh = cm & ck & (cage < 0.5) & torch.isfinite(ym) & torch.isfinite(r_y_cur)
    same_frame = fid == cache.prev_frame
    if y_target_step is not None:
        dtgt = y_target_step.detach().to(device=dev, dtype=torch.float64)
        dtgt_safe = torch.where(torch.isfinite(dtgt), dtgt, torch.zeros_like(dtgt))
        dy_raw, r_dy_sub = _compensated_3sum_fp64(ym, -cache.prev_y, dtgt_safe)
        cv_pair_fresh = (
            cv_fresh & cache.prev_y_valid & same_frame & (~paired_reset[:, None])
            & torch.isfinite(dtgt) & torch.isfinite(dy_raw)
        )
    else:
        dy_raw, r_dy_sub = _sub_fp64_with_err(ym, cache.prev_y)
        cv_pair_fresh = cv_fresh & cache.prev_y_valid & same_frame & (~paired_reset[:, None]) & torch.isfinite(dy_raw)
    y_row_complete = (cv_pair_fresh | (~cm)).all(dim=-1) & cm.any(dim=-1) & (~paired_reset)
    dy_clean = torch.where(cv_pair_fresh, dy_raw, torch.zeros_like(ym))
    r_dy_in = torch.where(
        cv_pair_fresh,
        (cache.r_prev_y + r_y_cur + r_dy_sub) * (1.0 + 4.0 * _FP64_U),
        torch.zeros_like(cache.r_prev_y),
    )

    if row_weight is None:
        w_base = torch.ones((B,), device=dev, dtype=torch.float64)
    else:
        w_base = row_weight.detach().to(device=dev, dtype=torch.float64).reshape(B).clamp_min(0.0)
    w_x = torch.where(phi_complete, w_base, torch.zeros_like(w_base))
    xy_complete = phi_complete & y_row_complete
    w_xy = torch.where(xy_complete, w_base, torch.zeros_like(w_base))

    dec = float(cache.decay)
    xx_outer = phi[:, :, None] * phi[:, None, :]
    yx_outer = dy_clean[:, :, None] * phi[:, None, :]
    yy_outer = dy_clean[:, :, None] * dy_clean[:, None, :]

    t_C_x = w_x[:, None, None] * xx_outer
    t_C_xy = w_xy[:, None, None] * xx_outer
    t_B_xy = w_xy[:, None, None] * yx_outer
    t_D_xy = w_xy[:, None, None] * yy_outer

    dec_C_x = dec * base_C_x
    dec_C_xy = dec * base_C_xy
    dec_B_xy = dec * base_B_xy
    dec_D_xy = dec * base_D_xy

    new_C_x = dec_C_x + t_C_x
    new_C_xy = dec_C_xy + t_C_xy
    new_B_xy = dec_B_xy + t_B_xy
    new_D_xy = dec_D_xy + t_D_xy
    new_nx = dec * base_nx + w_x
    new_nxy = dec * base_nxy + w_xy

    # Exact running IEEE-754 forward-rounding error envelopes (#354, #358 B):
    #   - decay multiply rounding (0 when dec == 1.0, else u * |dec * M|)
    #   - retained endpoint/FIR conversion radii (`r_dy_in`, `r_phi`) + `dy = y - prev_y` subtraction + outer product
    #   - addition rounding (u * |M_new| strictly when BOTH addends are nonzero) + gradual-underflow floor
    #   - upward rounding multiplier (1 + 4u) so the error bound itself never under-bounds in FP64.
    u = _FP64_U
    w_is_unit = row_weight is None
    g_xx = _higham_gamma(1 if w_is_unit else 2)
    g_yx = _higham_gamma(2 if w_is_unit else 3)
    g_yy = _higham_gamma(3 if w_is_unit else 4)
    up_mul = 1.0 + 4.0 * u
    dec_err_u = 0.0 if dec == 1.0 else u

    phi_abs = phi.abs()
    dy_abs = dy_clean.abs()
    r_xx_in = r_phi[:, :, None] * phi_abs[:, None, :] + phi_abs[:, :, None] * r_phi[:, None, :] + r_phi[:, :, None] * r_phi[:, None, :]
    r_yx_in = r_dy_in[:, :, None] * phi_abs[:, None, :] + dy_abs[:, :, None] * r_phi[:, None, :] + r_dy_in[:, :, None] * r_phi[:, None, :]
    r_yy_in = r_dy_in[:, :, None] * dy_abs[:, None, :] + dy_abs[:, :, None] * r_dy_in[:, None, :] + r_dy_in[:, :, None] * r_dy_in[:, None, :]

    add_x_both = ((w_x > 0.0)[:, None, None] & (dec_C_x != 0.0) & (t_C_x != 0.0)).to(dtype=torch.float64)
    add_cxy_both = ((w_xy > 0.0)[:, None, None] & (dec_C_xy != 0.0) & (t_C_xy != 0.0)).to(dtype=torch.float64)
    add_bxy_both = ((w_xy > 0.0)[:, None, None] & (dec_B_xy != 0.0) & (t_B_xy != 0.0)).to(dtype=torch.float64)
    add_dxy_both = ((w_xy > 0.0)[:, None, None] & (dec_D_xy != 0.0) & (t_D_xy != 0.0)).to(dtype=torch.float64)

    # Count every step that updates or decays the moments (including zero-weight decay steps; #354 c1)
    x_step_touched = (w_x > 0.0) | ((dec != 1.0) & (base_nx_upd > 0))
    xy_step_touched = (w_xy > 0.0) | ((dec != 1.0) & (base_nxy_upd > 0))
    new_nx_upd = base_nx_upd + x_step_touched.long()
    new_nxy_upd = base_nxy_upd + xy_step_touched.long()
    tiny_x = (4.0 * _FP64_TINY) * x_step_touched[:, None, None].to(dtype=torch.float64)
    tiny_xy = (4.0 * _FP64_TINY) * xy_step_touched[:, None, None].to(dtype=torch.float64)

    new_R_C_x = (
        dec * base_R_C_x + dec_err_u * dec_C_x.abs()
        + w_x[:, None, None] * r_xx_in + g_xx * t_C_x.abs()
        + u * new_C_x.abs() * add_x_both + tiny_x
    ) * up_mul
    new_R_C_xy = (
        dec * base_R_C_xy + dec_err_u * dec_C_xy.abs()
        + w_xy[:, None, None] * r_xx_in + g_xx * t_C_xy.abs()
        + u * new_C_xy.abs() * add_cxy_both + tiny_xy
    ) * up_mul
    new_R_B_xy = (
        dec * base_R_B_xy + dec_err_u * dec_B_xy.abs()
        + w_xy[:, None, None] * r_yx_in + g_yx * t_B_xy.abs()
        + u * new_B_xy.abs() * add_bxy_both + tiny_xy
    ) * up_mul
    new_R_D_xy = (
        dec * base_R_D_xy + dec_err_u * dec_D_xy.abs()
        + w_xy[:, None, None] * r_yy_in + g_yy * t_D_xy.abs()
        + u * new_D_xy.abs() * add_dxy_both + tiny_xy
    ) * up_mul

    # Advance `prev_y` strictly ONLY on fresh samples (preserving any input radius); stale/missing steps invalidate it.
    next_prev_y = torch.where(cv_fresh, ym, torch.zeros_like(ym))
    next_r_prev_y = torch.where(cv_fresh, r_y_cur, torch.zeros_like(cache.r_prev_y))
    next_prev_y_valid = cv_fresh
    next_prev_frame = torch.where(cv_fresh, fid, torch.full_like(fid, -1))
    next_active_cv_frame = torch.where(cm, fid, torch.zeros_like(fid))
    next_active_mv_frame = torch.where(mm, mfid, torch.zeros_like(mfid))
    next_has_cv_frame = cm
    next_has_mv_frame = mm
    next_has_epoch = cache.has_active_epoch | mm.any(dim=-1) | cm.any(dim=-1)
    next_coord_epoch = cache.coord_epoch + any_reset.long()
    base_mv_cert = torch.where(full_reset | (~cache.has_active_epoch), torch.ones_like(step_mv_cert), cache.mv_coord_certified)
    base_cv_cert = torch.where(paired_reset | (~cache.has_active_epoch), torch.ones_like(step_cv_cert), cache.cv_coord_certified)
    next_mv_cert = base_mv_cert & step_mv_cert
    next_cv_cert = base_cv_cert & step_cv_cert
    base_cert = torch.where(any_reset | (~cache.has_active_epoch), torch.ones_like(step_cert), cache.coord_contract_certified)
    next_coord_cert = base_cert & step_cert & next_mv_cert & next_cv_cert
    # Restore `diagonal_bound_applicable` only after a clean paired reset with zero converted endpoint/FIR radii (#358)
    has_converted_in = (w_xy > 0.0) & ((r_dy_in > 0.0).any(dim=-1) | (r_phi > 0.0).any(dim=-1))
    can_restore_diag = paired_reset & (~(new_r_fir > 0.0).any(dim=(-2, -1)))
    base_diag_ok = torch.where(can_restore_diag, torch.ones_like(cache.diagonal_bound_applicable), cache.diagonal_bound_applicable)
    next_diag_ok = base_diag_ok & (~has_converted_in)

    return PhysSecondMomentCache(
        C_x=new_C_x,
        C_xy=new_C_xy,
        B_xy=new_B_xy,
        D_xy=new_D_xy,
        R_C_x=new_R_C_x,
        R_C_xy=new_R_C_xy,
        R_B_xy=new_R_B_xy,
        R_D_xy=new_R_D_xy,
        n_x_rows=new_nx,
        n_xy_rows=new_nxy,
        n_x_updates=new_nx_upd,
        n_xy_updates=new_nxy_upd,
        fir_ring=new_fir,
        r_fir_ring=new_r_fir,
        fir_valid=new_fir_v,
        prev_y=next_prev_y,
        r_prev_y=next_r_prev_y,
        prev_y_valid=next_prev_y_valid,
        prev_frame=next_prev_frame,
        gap_open=torch.zeros_like(cache.gap_open),
        active_cv_frame=next_active_cv_frame,
        active_mv_frame=next_active_mv_frame,
        has_active_cv_frame=next_has_cv_frame,
        has_active_mv_frame=next_has_mv_frame,
        active_dt=next_active_dt,
        active_cv_mask=cm,
        active_mv_mask=mm,
        has_active_epoch=next_has_epoch,
        coord_epoch=next_coord_epoch,
        coord_contract_certified=next_coord_cert,
        mv_coord_certified=next_mv_cert,
        cv_coord_certified=next_cv_cert,
        diagonal_bound_applicable=next_diag_ok,
        fir_lags=L,
        decay=dec,
    )


@torch.no_grad()
def evaluate_directional_certificate(
    C_xy: torch.Tensor,
    B_xy: torch.Tensor,
    A_prior: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    *,
    rho: float,
    sigma: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Zero-inversion bounded-error directional prediction & uncertainty certificate (#349).

    Given linear model `Y = X H^T + N` with `||H - A||_2 <= rho`, `||W^{1/2} N||_2 <= sigma`,
    unmasked whole-row moments `C_xy = X^T W X` and `B_xy = Y^T W X`, candidate direction `v`,
    and ANY witness vector `z` (neural forward pass or offline target, ZERO online inversion):
      - `B_res = B_xy - A_prior @ C_xy` (`= (Y - X A^T)^T W X`)
      - `Hv_hat = A_prior @ v + B_res @ z`
      - `err_bound = rho * ||v - C_xy @ z||_2 + sigma * sqrt(max(0, z^T C_xy z))`
      - `prior_bound = rho * ||v||_2`
      - `contraction_ratio = err_bound / prior_bound` (`< 1` iff evidence contracts uncertainty along `v`).
    Supports unbatched `(m, m)` or batched `(B, m, m)` tensors.
    """
    if float(rho) < 0.0 or float(sigma) < 0.0:
        raise ValueError(f"rho and sigma must be non-negative, got rho={rho!r}, sigma={sigma!r}")
    C64 = C_xy.to(dtype=torch.float64)
    B64 = B_xy.to(dtype=torch.float64)
    A64 = A_prior.to(device=C64.device, dtype=torch.float64)
    v64 = v.to(device=C64.device, dtype=torch.float64)
    z64 = z.to(device=C64.device, dtype=torch.float64)

    unbatched = C64.ndim == 2
    if unbatched:
        C64, B64 = C64[None], B64[None]
        A64 = A64[None] if A64.ndim == 2 else A64
        v64 = v64[None] if v64.ndim == 1 else v64
        z64 = z64[None] if z64.ndim == 1 else z64
    else:
        if A64.ndim == 2:
            A64 = A64[None].expand(C64.shape[0], -1, -1)
        if v64.ndim == 1:
            v64 = v64[None].expand(C64.shape[0], -1)
        if z64.ndim == 1:
            z64 = z64[None].expand(C64.shape[0], -1)

    B_res = B64 - torch.matmul(A64, C64)  # (B, ncv, p)
    Cz = torch.matmul(C64, z64[..., None])[..., 0]  # (B, p)
    Hv_hat = torch.matmul(A64, v64[..., None])[..., 0] + torch.matmul(B_res, z64[..., None])[..., 0]
    resid_norm = torch.linalg.vector_norm(v64 - Cz, dim=-1)
    quad = (z64 * Cz).sum(dim=-1).clamp_min(0.0)
    noise_term = float(sigma) * torch.sqrt(quad)
    err_bound = float(rho) * resid_norm + noise_term
    v_norm = torch.linalg.vector_norm(v64, dim=-1)
    prior_bound = float(rho) * v_norm
    ratio = torch.where(prior_bound > 1e-12, err_bound / prior_bound.clamp_min(1e-12), torch.ones_like(err_bound))
    can_contract = err_bound < (prior_bound - 1e-9)

    out = {
        "Hv_hat": Hv_hat,
        "err_bound": err_bound,
        "prior_bound": prior_bound,
        "contraction_ratio": ratio,
        "residual_norm": resid_norm,
        "noise_term": noise_term,
        "can_contract": can_contract,
    }
    if unbatched:
        return {k: val[0] for k, val in out.items()}
    return out


def _step_outward_fp64(lo: torch.Tensor, hi: torch.Tensor, ulps: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Round finite FP64 interval `[lo, hi]` strictly outward by `ulps` ULPs (#354)."""
    neg_inf = torch.full_like(lo, float("-inf"))
    pos_inf = torch.full_like(hi, float("inf"))
    lo_out = lo
    hi_out = hi
    for _ in range(max(1, int(ulps))):
        lo_out = torch.where(torch.isfinite(lo_out), torch.nextafter(lo_out, neg_inf), lo_out)
        hi_out = torch.where(torch.isfinite(hi_out), torch.nextafter(hi_out, pos_inf), hi_out)
    return lo_out, hi_out


@torch.no_grad()
def evaluate_scalar_directional_interval(
    C_xy: torch.Tensor,
    B_xy: torch.Tensor,
    D_xy: torch.Tensor,
    A_prior: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    a_hi: torch.Tensor,
    b_hi: torch.Tensor | float = 0.0,
    *,
    a_lo: Optional[torch.Tensor] = None,
    b_lo: Optional[torch.Tensor | float] = None,
    rho: float,
    sigma: float = 0.0,
    R_C: Optional[torch.Tensor] = None,
    R_B: Optional[torch.Tensor] = None,
    R_D: Optional[torch.Tensor] = None,
    n_updates: Optional[torch.Tensor | int] = None,
    coord_certified: Optional[torch.Tensor] = None,
    expected_epoch: Optional[torch.Tensor | int] = None,
    actual_epoch: Optional[torch.Tensor | int] = None,
    eps_num: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Zero-inversion audited dual-witness scalar directional interval using `(C_xy, B_xy, D_xy)` (#349 c2, #354).

    For `W^{1/2} Y = W^{1/2} X H^T + W^{1/2} N` with `||H - A||_2 <= rho`, `||W^{1/2} N||_2 <= sigma`,
    value direction `q`, candidate input direction `v`, and shared-row second moments
    `(C_xy = X^T W X, B_xy = Y^T W X, D_xy = Y^T W Y)`:
      - `d = (B_xy - A C_xy)^T q`
      - `f = q^T (D_xy - B_xy A^T - A B_xy^T + A C_xy A^T) q`
      - For any finite witness `(a, b)` representing `w = X a + b r`,
        `U(u; a, b) = d^T a + b f + rho ||q||_2 ||u - C_xy a - b d||_2 + sigma ||q||_2 sqrt(a^T C_xy a + 2 b d^T a + b^2 f)`
      - Certifies `q^T H v in [q^T A v - U(-v; a_lo, b_lo), q^T A v + U(+v; a_hi, b_hi)]`, clamped to the prior
        interval `q^T A v +/- rho ||q||_2 ||v||_2`.

    Numerical & coordinate soundness guarantees (#354, #352 c2):
      - Propagates entrywise error envelopes `(R_C, R_B, R_D)` (or conservative `4u |M|` storage envelopes when
        omitted) BEFORE projecting onto `q` (preserving cross-term errors for non-zero `A` and MIMO `q`), plus
        pre-cancellation Higham `gamma_n |M||c|` dot-product rounding, interval farthest-endpoint residual norms,
        quadratic upper endpoints, and outward ULP rounding (`torch.nextafter`).
      - Flags `numerically_unresolved=True` and safely falls back to the wide prior interval (`valid=False`,
        `can_contract=False`) whenever numerical rounding wipes out contraction or when un-audited rounding
        exceeds safe resolution margins.
      - Flags `coord_unverified=True` (`valid=False`, prior fallback) when `coord_certified` is `False`.
    """
    if float(rho) < 0.0 or float(sigma) < 0.0:
        raise ValueError(f"rho and sigma must be non-negative, got rho={rho!r}, sigma={sigma!r}")
    C64 = C_xy.to(dtype=torch.float64)
    dev = C64.device
    B64 = B_xy.to(device=dev, dtype=torch.float64)
    D64 = D_xy.to(device=dev, dtype=torch.float64)
    A64 = A_prior.to(device=dev, dtype=torch.float64)
    q64 = q.to(device=dev, dtype=torch.float64)
    v64 = v.to(device=dev, dtype=torch.float64)
    ah64 = a_hi.to(device=dev, dtype=torch.float64)
    al64 = (-ah64) if a_lo is None else a_lo.to(device=dev, dtype=torch.float64)
    bh64 = torch.as_tensor(b_hi, device=dev, dtype=torch.float64)
    bl64 = bh64.clone() if b_lo is None else torch.as_tensor(b_lo, device=dev, dtype=torch.float64)

    has_explicit_R = (R_C is not None) and (R_B is not None) and (R_D is not None)
    audited = has_explicit_R or (n_updates is not None)
    u = _FP64_U
    unbatched = C64.ndim == 2
    if unbatched:
        C64, B64, D64 = C64[None], B64[None], D64[None]
        A64 = A64[None] if A64.ndim == 2 else A64
        q64 = q64[None] if q64.ndim == 1 else q64
        v64 = v64[None] if v64.ndim == 1 else v64
        ah64 = ah64[None] if ah64.ndim == 1 else ah64
        al64 = al64[None] if al64.ndim == 1 else al64
        bh64 = bh64.reshape(1)
        bl64 = bl64.reshape(1)
    else:
        B_sz = int(C64.shape[0])
        if A64.ndim == 2:
            A64 = A64[None].expand(B_sz, -1, -1)
        if q64.ndim == 1:
            q64 = q64[None].expand(B_sz, -1)
        if v64.ndim == 1:
            v64 = v64[None].expand(B_sz, -1)
        if ah64.ndim == 1:
            ah64 = ah64[None].expand(B_sz, -1)
        if al64.ndim == 1:
            al64 = al64[None].expand(B_sz, -1)
        bh64 = bh64.reshape(-1)
        if bh64.numel() == 1 and B_sz > 1:
            bh64 = bh64.expand(B_sz)
        bl64 = bl64.reshape(-1)
        if bl64.numel() == 1 and B_sz > 1:
            bl64 = bl64.expand(B_sz)

    B_sz = int(C64.shape[0])
    ncv = int(B64.shape[1])
    pdim = int(C64.shape[2])

    jr_overflow = torch.zeros((B_sz,), device=dev, dtype=torch.bool)
    if has_explicit_R:
        assert R_C is not None and R_B is not None and R_D is not None
        RC64 = R_C.to(device=dev, dtype=torch.float64).clamp_min(0.0)
        RB64 = R_B.to(device=dev, dtype=torch.float64).clamp_min(0.0)
        RD64 = R_D.to(device=dev, dtype=torch.float64).clamp_min(0.0)
        if RC64.ndim == 2:
            RC64 = RC64[None].expand(B_sz, -1, -1)
        if RB64.ndim == 2:
            RB64 = RB64[None].expand(B_sz, -1, -1)
        if RD64.ndim == 2:
            RD64 = RD64[None].expand(B_sz, -1, -1)
    elif n_updates is not None:
        # Jeannerod-Rump diagonal-only error envelope (#354 comment 1): zero extra matrix storage!
        nu_t = torch.as_tensor(n_updates, device=dev, dtype=torch.float64).reshape(-1)
        if nu_t.numel() == 1 and B_sz > 1:
            nu_t = nu_t.expand(B_sz)
        p_aug = float(pdim + ncv)
        jr_overflow = (~torch.isfinite(nu_t)) | (nu_t < 0.0) | ((nu_t + p_aug) >= float(1 << 39))
        k_jr = 4.0 * (nu_t.clamp(0.0, float(1 << 38)) + p_aug + 2.0)
        gam_jr = (2.0 * k_jr * u).clamp(0.0, 0.5)
        tau_jr = 16.0 * k_jr * _FP64_TINY
        diag_c = torch.diagonal(C64, dim1=-2, dim2=-1)
        diag_d = torch.diagonal(D64, dim1=-2, dim2=-1)
        jr_overflow = jr_overflow | (diag_c < -tau_jr[:, None]).any(dim=-1) | (diag_d < -tau_jr[:, None]).any(dim=-1)
        denom_jr = (1.0 - gam_jr).clamp_min(0.5)
        sx = torch.sqrt((diag_c.clamp_min(0.0) + tau_jr[:, None]) / denom_jr[:, None])
        sy = torch.sqrt((diag_d.clamp_min(0.0) + tau_jr[:, None]) / denom_jr[:, None])
        RC64 = gam_jr[:, None, None] * (sx[:, :, None] * sx[:, None, :]) + tau_jr[:, None, None]
        RB64 = gam_jr[:, None, None] * (sy[:, :, None] * sx[:, None, :]) + tau_jr[:, None, None]
        RD64 = gam_jr[:, None, None] * (sy[:, :, None] * sy[:, None, :]) + tau_jr[:, None, None]
    else:
        RC64 = 4.0 * u * C64.abs()
        RB64 = 4.0 * u * B64.abs()
        RD64 = 4.0 * u * D64.abs()
    gp = _higham_gamma(pdim)
    gp1 = _higham_gamma(pdim + 1)
    gc = _higham_gamma(ncv)
    gc1 = _higham_gamma(ncv + 1)

    if expected_epoch is not None and actual_epoch is not None:
        ep_exp = torch.as_tensor(expected_epoch, device=dev, dtype=torch.long).reshape(-1)
        ep_act = torch.as_tensor(actual_epoch, device=dev, dtype=torch.long).reshape(-1)
        if ep_exp.numel() == 1 and B_sz > 1:
            ep_exp = ep_exp.expand(B_sz)
        if ep_act.numel() == 1 and B_sz > 1:
            ep_act = ep_act.expand(B_sz)
        epoch_mismatch = ep_exp != ep_act
    else:
        epoch_mismatch = torch.zeros((B_sz,), device=dev, dtype=torch.bool)

    if coord_certified is not None:
        cc = torch.as_tensor(coord_certified, device=dev).reshape(-1)
        if cc.numel() == 1 and B_sz > 1:
            cc = cc.expand(B_sz)
        coord_unverified = ~(cc > 0.5)
    else:
        coord_unverified = torch.zeros((B_sz,), device=dev, dtype=torch.bool)

    fin_ok = (
        (~jr_overflow)
        & torch.isfinite(C64).all(dim=(-2, -1))
        & torch.isfinite(B64).all(dim=(-2, -1))
        & torch.isfinite(D64).all(dim=(-2, -1))
        & torch.isfinite(RC64).all(dim=(-2, -1))
        & torch.isfinite(RB64).all(dim=(-2, -1))
        & torch.isfinite(RD64).all(dim=(-2, -1))
        & torch.isfinite(A64).all(dim=(-2, -1))
        & torch.isfinite(q64).all(dim=-1)
        & torch.isfinite(v64).all(dim=-1)
        & torch.isfinite(ah64).all(dim=-1)
        & torch.isfinite(al64).all(dim=-1)
        & torch.isfinite(bh64)
        & torch.isfinite(bl64)
    )

    C_abs = C64.abs()
    B_abs = B64.abs()
    D_abs = D64.abs()
    A_abs = A64.abs()
    q_abs = q64.abs()
    v_abs = v64.abs()

    # Pre-projection matrix error propagation (preserves cross-term errors when A != 0 or ncv > 1; #354)
    AC = torch.matmul(A64, C64)
    B_res = B64 - AC
    R_AC = torch.matmul(A_abs, RC64) + gp * torch.matmul(A_abs, C_abs)
    R_Bres = RB64 + R_AC + u * (B_abs + AC.abs())

    d = torch.matmul(B_res.transpose(-1, -2), q64[..., None])[..., 0]  # (B, p)
    r_d = (
        torch.matmul(R_Bres.transpose(-1, -2), q_abs[..., None])[..., 0]
        + gc * torch.matmul(B_res.abs().transpose(-1, -2), q_abs[..., None])[..., 0]
    )

    AT = A64.transpose(-1, -2)
    AT_abs = A_abs.transpose(-1, -2)
    BA_T = torch.matmul(B64, AT)
    AB_T = BA_T.transpose(-1, -2)
    CA_T = torch.matmul(C64, AT)
    ACA_T = torch.matmul(A64, CA_T)
    M_f = D64 - BA_T - AB_T + ACA_T

    R_BA_T = torch.matmul(RB64, AT_abs) + gp * torch.matmul(B_abs, AT_abs)
    R_AB_T = R_BA_T.transpose(-1, -2)
    R_CA_T = torch.matmul(RC64, AT_abs) + gp * torch.matmul(C_abs, AT_abs)
    R_ACA_T = torch.matmul(A_abs, R_CA_T) + gp * torch.matmul(A_abs, CA_T.abs())
    R_Mf = RD64 + R_BA_T + R_AB_T + R_ACA_T + 3.0 * u * (D_abs + BA_T.abs() + AB_T.abs() + ACA_T.abs())

    Mf_q = torch.matmul(M_f, q64[..., None])[..., 0]
    f = (q64 * Mf_q).sum(dim=-1)
    r_f = (
        (q_abs * torch.matmul(R_Mf, q_abs[..., None])[..., 0]).sum(dim=-1)
        + gc1 * (q_abs * torch.matmul(M_f.abs(), q_abs[..., None])[..., 0]).sum(dim=-1)
    )
    f_tol = torch.maximum(torch.full_like(r_f, float(eps_num)), r_f)
    f_bad = f < -f_tol

    Aq = torch.matmul(AT, q64[..., None])[..., 0]
    q_norm = torch.linalg.vector_norm(q64, dim=-1)
    v_norm = torch.linalg.vector_norm(v64, dim=-1)
    q_norm_hi = (1.0 + gc) * q_norm
    v_norm_hi = (1.0 + gp) * v_norm
    prior_center = (Aq * v64).sum(dim=-1)
    prior_center_err = (
        gc * (torch.matmul(AT_abs, q_abs[..., None])[..., 0] * v_abs).sum(dim=-1)
        + gp * (Aq.abs() * v_abs).sum(dim=-1)
    )
    prior_half = float(rho) * q_norm_hi * v_norm_hi + prior_center_err
    prior_lo, prior_hi = _step_outward_fp64(prior_center - prior_half, prior_center + prior_half, ulps=1)

    def _eval_upper(
        u_vec: torch.Tensor,
        a_vec: torch.Tensor,
        b_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a_abs = a_vec.abs()
        b_abs = b_val.abs()
        da = (d * a_vec).sum(dim=-1)
        da_abs_dot = (d.abs() * a_abs).sum(dim=-1)
        r_da = (r_d * a_abs).sum(dim=-1) + gp * da_abs_dot

        Ca = torch.matmul(C64, a_vec[..., None])[..., 0]
        r_Ca = torch.matmul(RC64, a_abs[..., None])[..., 0] + gp * torch.matmul(C_abs, a_abs[..., None])[..., 0]

        bd = b_val[..., None] * d
        r_bd = b_abs[..., None] * r_d + u * bd.abs()
        resid_vec = u_vec - Ca - bd
        r_resid = r_Ca + r_bd + 2.0 * u * (u_vec.abs() + Ca.abs() + bd.abs())
        # Farthest endpoint of interval [resid_vec - r_resid, resid_vec + r_resid] (#354)
        resid_norm_hi = (1.0 + gp) * torch.linalg.vector_norm(resid_vec.abs() + r_resid, dim=-1)
        resid_norm_nom = torch.linalg.vector_norm(resid_vec, dim=-1)

        aCa = (a_vec * Ca).sum(dim=-1)
        r_aCa = (
            (a_abs * torch.matmul(RC64, a_abs[..., None])[..., 0]).sum(dim=-1)
            + gp1 * (a_abs * torch.matmul(C_abs, a_abs[..., None])[..., 0]).sum(dim=-1)
        )
        Q_raw = aCa + 2.0 * b_val * da + (b_val * b_val) * f
        err_Q = (
            r_aCa
            + 2.0 * b_abs * r_da
            + (b_val * b_val) * r_f
            + 3.0 * u * (aCa.abs() + 2.0 * (b_val * da).abs() + (b_val * b_val) * f.abs())
        )
        Q_tol = torch.maximum(torch.full_like(err_Q, float(eps_num)), err_Q)
        Q_bad = Q_raw < -Q_tol
        Q_hi = (Q_raw + err_Q).clamp_min(0.0)
        sqrt_Q_hi = (1.0 + 2.0 * u) * torch.sqrt(Q_hi)
        sqrt_Q_nom = torch.sqrt(Q_raw.clamp_min(0.0))

        err_L = r_da + b_abs * r_f + 2.0 * u * (da.abs() + (b_val * f).abs()) + u * (da + b_val * f).abs()
        U_nom = da + b_val * f + float(rho) * q_norm * resid_norm_nom + float(sigma) * q_norm * sqrt_Q_nom
        U_aud = (
            da + b_val * f + err_L
            + float(rho) * q_norm_hi * resid_norm_hi
            + float(sigma) * q_norm_hi * sqrt_Q_hi
            + prior_center_err
        )
        num_margin = (U_aud - U_nom).clamp_min(0.0)
        return U_aud, U_nom, num_margin, Q_bad

    U_hi, U_hi_nom, margin_hi, Q_hi_bad = _eval_upper(v64, ah64, bh64)
    U_lo, U_lo_nom, margin_lo, Q_lo_bad = _eval_upper(-v64, al64, bl64)

    raw_lo, raw_hi = _step_outward_fp64(prior_center - U_lo, prior_center + U_hi, ulps=2)
    clamped_lo = torch.maximum(raw_lo, prior_lo)
    clamped_hi = torch.minimum(raw_hi, prior_hi)

    # Nominal interval (for detecting when numerical error alone destroyed contraction; #354)
    nom_lo = torch.maximum(prior_center - U_lo_nom, prior_lo)
    nom_hi = torch.minimum(prior_center + U_hi_nom, prior_hi)
    nom_contracts = (0.5 * (nom_hi - nom_lo)) < (prior_half - 1e-9)
    aud_at_prior = (clamped_lo <= prior_lo + 1e-12) & (clamped_hi >= prior_hi - 1e-12)
    max_margin = torch.maximum(margin_hi, margin_lo)

    empty_interval = (raw_lo > raw_hi + 1e-9) | (clamped_lo > clamped_hi + 1e-9)
    numerical_fallback = (~fin_ok) | f_bad | Q_hi_bad | Q_lo_bad | (~torch.isfinite(raw_lo)) | (~torch.isfinite(raw_hi))
    numerically_unresolved = (
        numerical_fallback
        | (max_margin >= prior_half - 1e-12) & (prior_half > 1e-12)
        | (nom_contracts & aud_at_prior)
    )
    valid = (~numerical_fallback) & (~empty_interval) & (~epoch_mismatch) & (~coord_unverified) & (~numerically_unresolved)

    lo_ok = torch.minimum(clamped_lo, clamped_hi)
    hi_ok = torch.maximum(clamped_lo, clamped_hi)
    lo = torch.where(valid, lo_ok, prior_lo)
    hi = torch.where(valid, hi_ok, prior_hi)
    center = 0.5 * (lo + hi)
    half_width = 0.5 * (hi - lo)
    ratio = torch.where(prior_half > 1e-12, half_width / prior_half.clamp_min(1e-12), torch.ones_like(half_width))
    can_contract = valid & (half_width < (prior_half - 1e-9))

    out = {
        "lo": lo,
        "hi": hi,
        "center": center,
        "half_width": half_width,
        "raw_lo": raw_lo,
        "raw_hi": raw_hi,
        "prior_lo": prior_lo,
        "prior_hi": prior_hi,
        "prior_half": prior_half,
        "contraction_ratio": ratio,
        "can_contract": can_contract,
        "d": d,
        "f": f,
        "num_err_margin": max_margin,
        "valid": valid,
        "numerically_unresolved": numerically_unresolved,
        "coord_unverified": coord_unverified,
        "error_envelope_audited": torch.full((B_sz,), audited, device=dev, dtype=torch.bool),
        "empty_interval": empty_interval,
        "epoch_mismatch": epoch_mismatch,
        "numerical_fallback": numerical_fallback,
    }
    if unbatched:
        return {k: val[0] for k, val in out.items()}
    return out


@torch.no_grad()
def evaluate_cache_directional_interval(
    cache: PhysSecondMomentCache,
    A_prior: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    a_hi: torch.Tensor,
    b_hi: torch.Tensor | float = 0.0,
    *,
    a_lo: Optional[torch.Tensor] = None,
    b_lo: Optional[torch.Tensor | float] = None,
    rho: float,
    sigma: float = 0.0,
    use_jeannerod_rump: bool = False,
    expected_epoch: Optional[torch.Tensor | int] = None,
    eps_num: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Audited wrapper querying `PhysSecondMomentCache` with running `(R_C, R_B, R_D)` or Jeannerod-Rump diagonal bound (#354, #352 c2, #358).

    When `use_jeannerod_rump=True`, units whose `diagonal_bound_applicable` is `False` (e.g. after a general
    non-permutation `transform_phys_second_moments()` call or converted endpoint/FIR update) automatically fall
    back per-unit to the preserved entrywise running `(R_C_xy, R_B_xy, R_D_xy)` envelope rather than reconstructing
    bounds from post-transform diagonals (#358 A).
    """
    if use_jeannerod_rump:
        jr_mask = cache.diagonal_bound_applicable.to(dtype=torch.bool)
        if bool(jr_mask.all().item()):
            rep = evaluate_scalar_directional_interval(
                cache.C_xy,
                cache.B_xy,
                cache.D_xy,
                A_prior,
                q,
                v,
                a_hi,
                b_hi,
                a_lo=a_lo,
                b_lo=b_lo,
                rho=rho,
                sigma=sigma,
                n_updates=cache.n_xy_updates,
                coord_certified=cache.coord_contract_certified,
                expected_epoch=expected_epoch,
                actual_epoch=(cache.coord_epoch if expected_epoch is not None else None),
                eps_num=eps_num,
            )
            rep["diagonal_bound_used"] = jr_mask.clone()
            return rep
        if not bool(jr_mask.any().item()):
            rep = evaluate_scalar_directional_interval(
                cache.C_xy,
                cache.B_xy,
                cache.D_xy,
                A_prior,
                q,
                v,
                a_hi,
                b_hi,
                a_lo=a_lo,
                b_lo=b_lo,
                rho=rho,
                sigma=sigma,
                R_C=cache.R_C_xy,
                R_B=cache.R_B_xy,
                R_D=cache.R_D_xy,
                coord_certified=cache.coord_contract_certified,
                expected_epoch=expected_epoch,
                actual_epoch=(cache.coord_epoch if expected_epoch is not None else None),
                eps_num=eps_num,
            )
            rep["diagonal_bound_used"] = jr_mask.clone()
            return rep
        # Mixed batch: combine per-unit JR diagonal bound (where applicable) and entrywise running R (where transformed)
        rep_jr = evaluate_scalar_directional_interval(
            cache.C_xy, cache.B_xy, cache.D_xy, A_prior, q, v, a_hi, b_hi,
            a_lo=a_lo, b_lo=b_lo, rho=rho, sigma=sigma, n_updates=cache.n_xy_updates,
            coord_certified=cache.coord_contract_certified,
            expected_epoch=expected_epoch,
            actual_epoch=(cache.coord_epoch if expected_epoch is not None else None),
            eps_num=eps_num,
        )
        rep_r = evaluate_scalar_directional_interval(
            cache.C_xy, cache.B_xy, cache.D_xy, A_prior, q, v, a_hi, b_hi,
            a_lo=a_lo, b_lo=b_lo, rho=rho, sigma=sigma,
            R_C=cache.R_C_xy, R_B=cache.R_B_xy, R_D=cache.R_D_xy,
            coord_certified=cache.coord_contract_certified,
            expected_epoch=expected_epoch,
            actual_epoch=(cache.coord_epoch if expected_epoch is not None else None),
            eps_num=eps_num,
        )
        out: dict[str, torch.Tensor] = {}
        for k, v_r in rep_r.items():
            v_jr = rep_jr[k]
            m_b = jr_mask
            while m_b.ndim < v_r.ndim:
                m_b = m_b.unsqueeze(-1)
            out[k] = torch.where(m_b, v_jr, v_r)
        out["diagonal_bound_used"] = jr_mask.clone()
        return out

    rep = evaluate_scalar_directional_interval(
        cache.C_xy,
        cache.B_xy,
        cache.D_xy,
        A_prior,
        q,
        v,
        a_hi,
        b_hi,
        a_lo=a_lo,
        b_lo=b_lo,
        rho=rho,
        sigma=sigma,
        R_C=cache.R_C_xy,
        R_B=cache.R_B_xy,
        R_D=cache.R_D_xy,
        coord_certified=cache.coord_contract_certified,
        expected_epoch=expected_epoch,
        actual_epoch=(cache.coord_epoch if expected_epoch is not None else None),
        eps_num=eps_num,
    )
    rep["diagonal_bound_used"] = torch.zeros_like(cache.diagonal_bound_applicable)
    return rep


@torch.no_grad()
def propose_optimal_witness_scale(
    C_xy: torch.Tensor,
    B_xy: torch.Tensor,
    D_xy: torch.Tensor,
    A_prior: torch.Tensor,
    q: torch.Tensor,
    u_target: torch.Tensor,
    a_dir: torch.Tensor,
    b_dir: torch.Tensor | float = 0.0,
    *,
    rho: float,
    sigma: float = 0.0,
    z_cap: float = 1.0 - 1e-7,
) -> dict[str, torch.Tensor]:
    """Closed-form 1D positive scale `alpha* >= 0` minimizing `U(u_target; alpha*a_dir, alpha*b_dir)` (#349 c4).

    Zero learnable parameters and zero matrix inversion: uses only `(C_xy, B_xy, D_xy)` matvecs to solve
    the concave 1D problem `max_{alpha >= 0} alpha * s - rho_q * ||u_target - alpha * d_w||_2`:
      - `d_w = C_xy a_dir + b_dir d`, `s = -(w^T r + sigma ||q||_2 ||w||_2)`, `rho_q = rho ||q||_2`
      - When `rho_q ||d_w||_2 > 0` and `|z| < 1` (`z = s / (rho_q ||d_w||_2)`):
        `e = d_w / ||d_w||_2`, `p_par = e^T u_target`, `p_perp = ||u_target - p_par e||_2`,
        `alpha* = max(0, p_par + p_perp * z / sqrt(1 - z^2)) / ||d_w||_2`.
    This is a CANDIDATE GENERATOR only (never a certificate by itself): always audit the actual finite
    `(alpha* a_dir, alpha* b_dir)` alongside `(0, 0)` and `(a_dir, b_dir)` through `#354` verification.
    """
    C64 = C_xy.to(dtype=torch.float64)
    dev = C64.device
    B64 = B_xy.to(device=dev, dtype=torch.float64)
    D64 = D_xy.to(device=dev, dtype=torch.float64)
    A64 = A_prior.to(device=dev, dtype=torch.float64)
    q64 = q.to(device=dev, dtype=torch.float64)
    u64 = u_target.to(device=dev, dtype=torch.float64)
    a64 = a_dir.to(device=dev, dtype=torch.float64)
    b64 = torch.as_tensor(b_dir, device=dev, dtype=torch.float64)

    unbatched = C64.ndim == 2
    if unbatched:
        C64, B64, D64 = C64[None], B64[None], D64[None]
        A64 = A64[None] if A64.ndim == 2 else A64
        q64 = q64[None] if q64.ndim == 1 else q64
        u64 = u64[None] if u64.ndim == 1 else u64
        a64 = a64[None] if a64.ndim == 1 else a64
        b64 = b64.reshape(1)
    else:
        B_sz = int(C64.shape[0])
        if A64.ndim == 2:
            A64 = A64[None].expand(B_sz, -1, -1)
        if q64.ndim == 1:
            q64 = q64[None].expand(B_sz, -1)
        if u64.ndim == 1:
            u64 = u64[None].expand(B_sz, -1)
        if a64.ndim == 1:
            a64 = a64[None].expand(B_sz, -1)
        b64 = b64.reshape(-1)
        if b64.numel() == 1 and B_sz > 1:
            b64 = b64.expand(B_sz)

    B_res = B64 - torch.matmul(A64, C64)
    d = torch.matmul(B_res.transpose(-1, -2), q64[..., None])[..., 0]
    AT = A64.transpose(-1, -2)
    M_f = D64 - torch.matmul(B64, AT) - torch.matmul(A64, B64.transpose(-1, -2)) + torch.matmul(A64, torch.matmul(C64, AT))
    f = (q64 * torch.matmul(M_f, q64[..., None])[..., 0]).sum(dim=-1)

    Ca = torch.matmul(C64, a64[..., None])[..., 0]
    d_w = Ca + b64[..., None] * d
    da = (d * a64).sum(dim=-1)
    wr = da + b64 * f
    w_norm_sq = ((a64 * Ca).sum(dim=-1) + 2.0 * b64 * da + (b64 * b64) * f).clamp_min(0.0)
    w_norm = torch.sqrt(w_norm_sq)

    q_norm = torch.linalg.vector_norm(q64, dim=-1)
    rho_q = float(rho) * q_norm
    s = -(wr + float(sigma) * q_norm * w_norm)
    norm_d = torch.linalg.vector_norm(d_w, dim=-1)
    denom = rho_q * norm_d

    ok = torch.isfinite(denom) & torch.isfinite(s) & (denom > 1e-12)
    z = torch.where(ok, s / denom.clamp_min(1e-12), torch.zeros_like(s))
    ok = ok & (z.abs() < float(z_cap))

    e = d_w / norm_d.clamp_min(1e-12)[..., None]
    p_par = (e * u64).sum(dim=-1)
    p_perp = torch.linalg.vector_norm(u64 - p_par[..., None] * e, dim=-1)
    z_safe = torch.where(ok, z, torch.zeros_like(z))
    rad_arg = (1.0 - z_safe * z_safe).clamp_min(1e-15)
    alpha_raw = (p_par + p_perp * z_safe / torch.sqrt(rad_arg)).clamp_min(0.0) / norm_d.clamp_min(1e-12)
    ok = ok & torch.isfinite(alpha_raw)
    alpha = torch.where(ok, alpha_raw, torch.ones_like(alpha_raw))
    a_scaled = a64 * alpha[..., None]
    b_scaled = b64 * alpha

    out = {"alpha": alpha, "a_scaled": a_scaled, "b_scaled": b_scaled, "solved": ok, "z": z}
    if unbatched:
        return {k: val[0] for k, val in out.items()}
    return out


@torch.no_grad()
def evaluate_rescaled_cache_interval(
    cache: PhysSecondMomentCache,
    A_prior: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    a_hi: torch.Tensor,
    b_hi: torch.Tensor | float = 0.0,
    *,
    a_lo: Optional[torch.Tensor] = None,
    b_lo: Optional[torch.Tensor | float] = None,
    rho: float,
    sigma: float = 0.0,
    use_jeannerod_rump: bool = False,
    expected_epoch: Optional[torch.Tensor | int] = None,
    eps_num: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Closed-form positive rescaling + `#354` audited selection over `{zero, original, rescaled}` witnesses (#349 c4).

    Never treats the rescaling formula as a certificate: evaluates BOTH the original finite candidate and
    the closed-form `alpha*`-rescaled finite candidate independently through `evaluate_cache_directional_interval`,
    then takes the tightest audited valid lower/upper endpoint (falling back to prior on invalid/unverified).
    """
    dev = cache.C_xy.device
    ah64 = a_hi.to(device=dev, dtype=torch.float64)
    al64 = (-ah64) if a_lo is None else a_lo.to(device=dev, dtype=torch.float64)
    bh64 = torch.as_tensor(b_hi, device=dev, dtype=torch.float64)
    bl64 = bh64.clone() if b_lo is None else torch.as_tensor(b_lo, device=dev, dtype=torch.float64)

    prop_hi = propose_optimal_witness_scale(
        cache.C_xy, cache.B_xy, cache.D_xy, A_prior, q, v, ah64, bh64, rho=rho, sigma=sigma,
    )
    prop_lo = propose_optimal_witness_scale(
        cache.C_xy, cache.B_xy, cache.D_xy, A_prior, q, -v, al64, bl64, rho=rho, sigma=sigma,
    )

    rep_orig = evaluate_cache_directional_interval(
        cache, A_prior, q, v, ah64, bh64, a_lo=al64, b_lo=bl64,
        rho=rho, sigma=sigma, use_jeannerod_rump=use_jeannerod_rump,
        expected_epoch=expected_epoch, eps_num=eps_num,
    )
    rep_opt = evaluate_cache_directional_interval(
        cache, A_prior, q, v, prop_hi["a_scaled"], prop_hi["b_scaled"],
        a_lo=prop_lo["a_scaled"], b_lo=prop_lo["b_scaled"],
        rho=rho, sigma=sigma, use_jeannerod_rump=use_jeannerod_rump,
        expected_epoch=expected_epoch, eps_num=eps_num,
    )

    prior_lo, prior_hi = rep_orig["prior_lo"], rep_orig["prior_hi"]
    prior_half = rep_orig["prior_half"]
    # Combine only audited valid endpoints (zero candidate == prior interval is always safe)
    lo_orig = torch.where(rep_orig["valid"], rep_orig["lo"], prior_lo)
    hi_orig = torch.where(rep_orig["valid"], rep_orig["hi"], prior_hi)
    lo_opt = torch.where(rep_opt["valid"], rep_opt["lo"], prior_lo)
    hi_opt = torch.where(rep_opt["valid"], rep_opt["hi"], prior_hi)

    lo_comb = torch.maximum(lo_orig, lo_opt)
    hi_comb = torch.minimum(hi_orig, hi_opt)
    any_valid = rep_orig["valid"] | rep_opt["valid"]
    empty = lo_comb > hi_comb + 1e-9
    valid = any_valid & (~empty)
    lo = torch.where(valid, torch.minimum(lo_comb, hi_comb), prior_lo)
    hi = torch.where(valid, torch.maximum(lo_comb, hi_comb), prior_hi)
    half_width = 0.5 * (hi - lo)
    ratio = torch.where(prior_half > 1e-12, half_width / prior_half.clamp_min(1e-12), torch.ones_like(half_width))
    return {
        "lo": lo,
        "hi": hi,
        "center": 0.5 * (lo + hi),
        "half_width": half_width,
        "prior_lo": prior_lo,
        "prior_hi": prior_hi,
        "prior_half": prior_half,
        "contraction_ratio": ratio,
        "can_contract": valid & (half_width < (prior_half - 1e-9)),
        "valid": valid,
        "alpha_hi": prop_hi["alpha"],
        "alpha_lo": prop_lo["alpha"],
        "orig_lo": rep_orig["lo"],
        "orig_hi": rep_orig["hi"],
        "opt_lo": rep_opt["lo"],
        "opt_hi": rep_opt["hi"],
    }


@torch.no_grad()
def _ray_score_candidates(
    M: torch.Tensor,
    cand: torch.Tensor,
    target: torch.Tensor,
    s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized closed-form nonnegative ray rescaling over candidate witnesses `(B, K, p+1)` (#349 c6)."""
    g = torch.matmul(cand, M)  # (B, K, p+1)
    w = torch.sqrt((cand * g).sum(dim=-1).clamp_min(0.0))  # (B, K)
    d = g[..., :-1]  # (B, K, p)
    a = (d * d).sum(dim=-1).clamp_min(0.0)
    b = (target[:, None, :] * d).sum(dim=-1)
    k = g[..., -1] + s[:, None] * w
    n = (target * target).sum(dim=-1, keepdim=True).clamp_min(1e-28)
    sqrt_n = torch.sqrt(n)
    xp = (a * n - b * b).clamp_min(0.0)
    good = (
        torch.isfinite(a)
        & torch.isfinite(b)
        & torch.isfinite(k)
        & (a > 1e-24)
        & (k < b / sqrt_n)
        & (k * k < a * (1.0 - 2e-9))
    )
    denom_k = (a - k * k).clamp_min(1e-26)
    alpha_raw = (b - k * torch.sqrt(xp / denom_k)) / a.clamp_min(1e-24)
    alpha = torch.where(good & torch.isfinite(alpha_raw), alpha_raw.clamp(0.0, 1e6), torch.ones_like(alpha_raw))

    def _cost(x: torch.Tensor) -> torch.Tensor:
        rem = target[:, None, :] - x[..., None] * d
        return x * k + torch.sqrt((rem * rem).sum(dim=-1).clamp_min(0.0))

    price_opt = _cost(alpha)
    price_one = _cost(torch.ones_like(alpha))
    use_opt = torch.isfinite(price_opt) & ((~torch.isfinite(price_one)) | (price_opt < price_one))
    best_alpha = torch.where(use_opt, alpha, torch.ones_like(alpha))
    best_price = torch.where(use_opt, price_opt, price_one)

    # Zero witness (`alpha=0`) achieves exact prior cost `||target||_2`
    price_zero = sqrt_n.expand_as(best_price)
    use_zero = (~torch.isfinite(best_price)) | (price_zero < best_price)
    best_alpha = torch.where(use_zero, torch.zeros_like(best_alpha), best_alpha)
    best_price = torch.where(use_zero, price_zero, best_price)

    cand_fin = torch.isfinite(cand).all(dim=-1)
    best_price = torch.where(cand_fin & torch.isfinite(best_price), best_price, torch.full_like(best_price, float("inf")))
    best_alpha = torch.where(cand_fin, best_alpha, torch.zeros_like(best_alpha))
    return best_price, cand * best_alpha[..., None]


@torch.no_grad()
def propose_budget_witness_candidates(
    C_xy: torch.Tensor,
    B_xy: torch.Tensor,
    D_xy: torch.Tensor,
    A_prior: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    *,
    rho: float,
    sigma: float = 0.0,
    n_doublings: int = 15,
    mode: str = "budget",
) -> dict[str, torch.Tensor]:
    """Zero-parameter, zero-inversion doubling-filter witness proposer capturing orthogonal-readout norm budgets (#349 c6).

    Normalizes `(C_xy, B_xy, D_xy, A_prior, q, v, rho, sigma)` to the unit prior ball and runs `n_doublings`
    powers of `P_t = sum_{j=0}^{t-1} (I - C_norm)^j` (pure matmuls; zero `solve`/`pinv`/SVD) while tracking
    `(g_t = P_t q_dir, h_t = P_t d_norm, p_t = P_t^2 d_norm)` by multiplying `p` by `(I + R)` twice per doubling.

    The exact noiseless budget witness `w = F (P_t target - gamma P_t^2 d)` with
    `gamma = ||target - C_norm P_t target||_2 / sqrt(max(1 - ||P_t d||_2^2, 1/1024))` captures how observed
    orthogonal readout rows consume part of the finite norm prior `||H - A|| <= rho`, tightening bounds on
    partially observed combination actions.

    This is a CANDIDATE GENERATOR only (never a certificate by itself): always price its outputs independently
    through `evaluate_cache_directional_interval()` (`#354/#358/#359/#360`).
    """
    if int(n_doublings) < 1:
        raise ValueError(f"n_doublings must be >= 1, got {n_doublings!r}")
    mode_s = str(mode).strip().lower()
    if mode_s not in ("budget", "union", "residual"):
        raise ValueError(f"mode must be one of 'budget', 'union', 'residual', got {mode!r}")
    if float(rho) < 0.0 or float(sigma) < 0.0:
        raise ValueError(f"rho and sigma must be non-negative, got rho={rho!r}, sigma={sigma!r}")

    C64 = C_xy.to(dtype=torch.float64)
    dev = C64.device
    B64 = B_xy.to(device=dev, dtype=torch.float64)
    D64 = D_xy.to(device=dev, dtype=torch.float64)
    A64 = A_prior.to(device=dev, dtype=torch.float64)
    q64 = q.to(device=dev, dtype=torch.float64)
    v64 = v.to(device=dev, dtype=torch.float64)

    unbatched = C64.ndim == 2
    if unbatched:
        C64, B64, D64 = C64[None], B64[None], D64[None]
        A64 = A64[None] if A64.ndim == 2 else A64
        q64 = q64[None] if q64.ndim == 1 else q64
        v64 = v64[None] if v64.ndim == 1 else v64
    B_sz, pdim = int(C64.shape[0]), int(C64.shape[-1])
    if not unbatched:
        if A64.ndim == 2:
            A64 = A64[None].expand(B_sz, -1, -1)
        if q64.ndim == 1:
            q64 = q64[None].expand(B_sz, -1)
        if v64.ndim == 1:
            v64 = v64[None].expand(B_sz, -1)

    # Reduced scalarized augmented Gram matrix for r = (Y - X A^T) q
    C_sym = 0.5 * (C64 + C64.transpose(-1, -2))
    B_res = B64 - torch.matmul(A64, C_sym)
    d_raw = torch.matmul(B_res.transpose(-1, -2), q64[..., None])[..., 0]
    AT = A64.transpose(-1, -2)
    M_f = D64 - torch.matmul(B64, AT) - torch.matmul(A64, B64.transpose(-1, -2)) + torch.matmul(A64, torch.matmul(C_sym, AT))
    f_raw = (q64 * torch.matmul(M_f, q64[..., None])[..., 0]).sum(dim=-1).clamp_min(0.0)

    q_norm = torch.linalg.vector_norm(q64, dim=-1)
    mass = torch.linalg.vector_norm(v64, dim=-1)
    rho_q = float(rho) * q_norm
    frob_sq = (C_sym * C_sym).sum(dim=(-2, -1))
    valid_prob = (
        torch.isfinite(frob_sq)
        & torch.isfinite(f_raw)
        & torch.isfinite(d_raw).all(dim=-1)
        & torch.isfinite(mass)
        & torch.isfinite(rho_q)
        & (rho_q > 1e-18)
        & (mass > 1e-12)
        & (frob_sq > 1e-56)
    )

    lam = frob_sq.clamp_min(1e-28).pow(0.25) * (1.0 + 1e-12)
    inv_lam = 1.0 / lam
    rho_q_safe = rho_q.clamp_min(1e-18)
    row = torch.ones((B_sz, pdim + 1), device=dev, dtype=torch.float64) * inv_lam[:, None]
    row[:, -1] = inv_lam / rho_q_safe

    G_red = torch.zeros((B_sz, pdim + 1, pdim + 1), device=dev, dtype=torch.float64)
    G_red[:, :pdim, :pdim] = C_sym
    G_red[:, :pdim, pdim] = d_raw
    G_red[:, pdim, :pdim] = d_raw
    G_red[:, pdim, pdim] = f_raw

    M = G_red * row[:, None, :] * row[:, :, None]
    C_n = M[:, :pdim, :pdim]
    d_n = M[:, :pdim, pdim]
    q_dir = v64 / mass.clamp_min(1e-12)[:, None]
    s = (float(sigma) * q_norm) / (rho_q_safe * lam)
    scale = row * (mass / lam)[:, None]  # maps normalized [a_n, b_n] -> physical [a, b]

    # Doubling Neumann filter: P_{2t} = (I + R_t) P_t, P_{2t}^2 d = (I + R_t)^2 (P_t^2 d)
    eye_p = torch.eye(pdim, device=dev, dtype=torch.float64)[None].expand(B_sz, -1, -1)
    R = eye_p - C_n
    seed = torch.stack((q_dir, d_n, d_n), dim=-1)  # (B, p, 3) -> (g, h, p)
    window = [seed]
    cnt = int(n_doublings)
    for j in range(cnt - 1):
        seed = seed + torch.matmul(R, seed)
        p_twice = seed[:, :, 2:] + torch.matmul(R, seed[:, :, 2:])
        seed = torch.cat((seed[:, :, :2], p_twice), dim=-1)
        window.append(seed)
        if j < cnt - 2:
            R = torch.matmul(R, R)
    win = torch.stack(window, dim=1)  # (B, cnt, p, 3)
    g_seq = win[..., 0]  # (B, cnt, p)
    h_seq = win[..., 1]  # (B, cnt, p)
    p_seq = win[..., 2]  # (B, cnt, p)

    ones = torch.ones((B_sz, cnt, 1), device=dev, dtype=torch.float64)
    zeros = torch.zeros((B_sz, cnt, 1), device=dev, dtype=torch.float64)
    e_cand = torch.cat((h_seq, -ones), dim=-1)  # (B, cnt, p+1)
    z_cand = torch.cat((g_seq, zeros), dim=-1)  # (B, cnt, p+1)

    gC = torch.matmul(g_seq, C_n)
    left = torch.sqrt(((q_dir[:, None, :] - gC) ** 2).sum(dim=-1).clamp_min(0.0))
    used = (h_seq * h_seq).sum(dim=-1)
    gamma = left / torch.sqrt((1.0 - used).clamp_min(1.0 / 1024.0))
    side = torch.cat((p_seq * gamma[..., None], zeros), dim=-1)

    def _mass_w(u_c: torch.Tensor) -> torch.Tensor:
        return (torch.matmul(u_c, M) * u_c).sum(dim=-1).clamp_min(0.0)

    s2 = (s * s)[:, None]
    rem = torch.sqrt((s2 - _mass_w(e_cand)).clamp_min(s2.clamp_min(1e-24) / 256.0))

    def _raised(t_c: torch.Tensor) -> torch.Tensor:
        return t_c + (torch.sqrt(_mass_w(t_c)) / rem)[..., None] * e_cand

    def _pick(tar: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        price, scaled = _ray_score_candidates(M, cands, tar, s)
        idx = price.argmin(dim=1)
        b_idx = torch.arange(B_sz, device=dev)
        chosen = scaled[b_idx, idx] * scale
        return torch.where(valid_prob[:, None], chosen, torch.zeros_like(chosen))

    measured = torch.cat((torch.zeros((B_sz, 1, pdim), device=dev, dtype=torch.float64), -ones[:, :1]), dim=-1)
    picks_main: list[torch.Tensor] = []
    picks_simple: list[torch.Tensor] = []
    n_cand_side = 0
    for sign in (1.0, -1.0):
        tar = q_dir * sign
        point = z_cand * sign
        adjust = point - side
        proj = _raised(point)
        both = _raised(adjust)
        first = point[:, :1]
        base = torch.cat((point, -point, proj), dim=1)
        if mode_s == "budget":
            cands = torch.cat((point, adjust, both), dim=1)
        elif mode_s == "union":
            cands = torch.cat((base, adjust, both, measured, first + measured), dim=1)
        else:  # "residual"
            cands = base
        n_cand_side = int(cands.shape[1])
        if mode_s == "residual":
            simple_cands = torch.cat((first, -first), dim=1)
        else:
            simple_cands = torch.cat((first, -first, measured, first + measured), dim=1)
        picks_main.append(_pick(tar, cands))
        picks_simple.append(_pick(tar, simple_cands))

    u_hi, u_lo = picks_main[0], picks_main[1]
    u_hi_s, u_lo_s = picks_simple[0], picks_simple[1]
    out: dict[str, torch.Tensor] = {
        "a_hi": u_hi[:, :pdim],
        "b_hi": u_hi[:, pdim],
        "a_lo": u_lo[:, :pdim],
        "b_lo": u_lo[:, pdim],
        "a_hi_simple": u_hi_s[:, :pdim],
        "b_hi_simple": u_hi_s[:, pdim],
        "a_lo_simple": u_lo_s[:, :pdim],
        "b_lo_simple": u_lo_s[:, pdim],
        "valid_problem": valid_prob,
        "n_candidates_per_side": torch.tensor(n_cand_side, device=dev, dtype=torch.long),
    }
    if unbatched:
        return {k: (val[0] if val.ndim >= 1 else val) for k, val in out.items()}
    return out


@torch.no_grad()
def evaluate_budget_cache_interval(
    cache: PhysSecondMomentCache,
    A_prior: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    *,
    rho: float,
    sigma: float = 0.0,
    n_doublings: int = 15,
    mode: str = "budget",
    extra_a_hi: Optional[torch.Tensor] = None,
    extra_b_hi: Optional[torch.Tensor | float] = None,
    extra_a_lo: Optional[torch.Tensor] = None,
    extra_b_lo: Optional[torch.Tensor | float] = None,
    use_jeannerod_rump: bool = False,
    expected_epoch: Optional[torch.Tensor | int] = None,
    prior_source: str = "unspecified",
    prior_stress_factors: Optional[Sequence[float]] = None,
    eps_num: float = 1e-12,
) -> dict[str, Any]:
    """Zero-inversion audited directional interval using doubling-filter budget witnesses (`#349 c6`) + `#354/#358/#359/#360` certification.

    Soundness contract:
      - Candidate generation (`propose_budget_witness_candidates` and/or optional caller/neural witnesses
        `extra_a_*`/`extra_b_*`) NEVER produces a bound on its own: every evaluated candidate is priced
        independently via `evaluate_cache_directional_interval()` under the full running/JR rounding
        envelopes, outward FP64 ULP rounding, and MV+CV coordinate certification.
      - Intersects ONLY `valid=True` audited intervals; enforces strict `lo <= hi` (inconsistent premises
        return `valid=False`, `inconsistent_premises=True`, falling back to prior).
      - Reports `prior_source`, `coord_contract_certified`, `coord_epoch`, `diagonal_bound_used`, and
        optional `prior_stress_factors` (re-certifying at `rho * factor` so prior-norm fragility is
        explicitly visible rather than masked by a single nominal radius).
    """
    mode_s = str(mode).strip().lower()
    if mode_s not in ("budget", "union", "residual", "none"):
        raise ValueError(f"mode must be 'budget', 'union', 'residual', or 'none', got {mode!r}")
    if mode_s == "none" and extra_a_hi is None:
        raise ValueError("mode='none' requires extra_a_hi")

    dev = cache.C_xy.device
    B_sz = int(cache.C_xy.shape[0])
    pdim = int(cache.C_xy.shape[-1])

    cand_list: list[tuple[torch.Tensor, torch.Tensor | float, torch.Tensor, torch.Tensor | float]] = []
    n_cand_side = 0
    if mode_s != "none":
        prop = propose_budget_witness_candidates(
            cache.C_xy,
            cache.B_xy,
            cache.D_xy,
            A_prior,
            q,
            v,
            rho=rho,
            sigma=sigma,
            n_doublings=n_doublings,
            mode=mode_s,
        )
        n_cand_side = int(prop["n_candidates_per_side"].item())
        cand_list.append((prop["a_hi"], prop["b_hi"], prop["a_lo"], prop["b_lo"]))
        cand_list.append((prop["a_hi_simple"], prop["b_hi_simple"], prop["a_lo_simple"], prop["b_lo_simple"]))

    if extra_a_hi is not None:
        eah = extra_a_hi.to(device=dev, dtype=torch.float64)
        eal = (-eah) if extra_a_lo is None else extra_a_lo.to(device=dev, dtype=torch.float64)
        ebh: torch.Tensor | float = 0.0 if extra_b_hi is None else torch.as_tensor(extra_b_hi, device=dev, dtype=torch.float64)
        ebl: torch.Tensor | float = (
            (ebh.clone() if isinstance(ebh, torch.Tensor) else ebh)
            if extra_b_lo is None
            else torch.as_tensor(extra_b_lo, device=dev, dtype=torch.float64)
        )
        cand_list.append((eah, ebh, eal, ebl))
        prop_eh = propose_optimal_witness_scale(
            cache.C_xy, cache.B_xy, cache.D_xy, A_prior, q, v, eah, ebh, rho=rho, sigma=sigma
        )
        prop_el = propose_optimal_witness_scale(
            cache.C_xy, cache.B_xy, cache.D_xy, A_prior, q, -v, eal, ebl, rho=rho, sigma=sigma
        )
        cand_list.append((prop_eh["a_scaled"], prop_eh["b_scaled"], prop_el["a_scaled"], prop_el["b_scaled"]))

    reps = [
        evaluate_cache_directional_interval(
            cache,
            A_prior,
            q,
            v,
            ah,
            bh,
            a_lo=al,
            b_lo=bl,
            rho=rho,
            sigma=sigma,
            use_jeannerod_rump=use_jeannerod_rump,
            expected_epoch=expected_epoch,
            eps_num=eps_num,
        )
        for (ah, bh, al, bl) in cand_list
    ]

    rep0 = reps[0]
    prior_lo = rep0["prior_lo"]
    prior_hi = rep0["prior_hi"]
    prior_half = rep0["prior_half"]
    coord_unv = rep0["coord_unverified"]
    epoch_mm = rep0["epoch_mismatch"]
    diag_used = rep0["diagonal_bound_used"]

    lo_best = prior_lo.clone()
    hi_best = prior_hi.clone()
    any_valid = torch.zeros_like(rep0["valid"])
    any_num_unres = torch.zeros_like(rep0["numerically_unresolved"])
    win_a_hi = torch.zeros((B_sz, pdim), device=dev, dtype=torch.float64)
    win_b_hi = torch.zeros((B_sz,), device=dev, dtype=torch.float64)
    win_a_lo = torch.zeros((B_sz, pdim), device=dev, dtype=torch.float64)
    win_b_lo = torch.zeros((B_sz,), device=dev, dtype=torch.float64)

    for (ah, bh, al, bl), rep in zip(cand_list, reps):
        v_i = rep["valid"]
        any_valid = any_valid | v_i
        any_num_unres = any_num_unres | rep["numerically_unresolved"]

        ah_b = ah.to(device=dev, dtype=torch.float64)
        al_b = al.to(device=dev, dtype=torch.float64)
        if ah_b.ndim == 1:
            ah_b = ah_b[None].expand(B_sz, -1)
        if al_b.ndim == 1:
            al_b = al_b[None].expand(B_sz, -1)
        bh_b = torch.as_tensor(bh, device=dev, dtype=torch.float64).reshape(-1)
        bl_b = torch.as_tensor(bl, device=dev, dtype=torch.float64).reshape(-1)
        if bh_b.numel() == 1 and B_sz > 1:
            bh_b = bh_b.expand(B_sz)
        if bl_b.numel() == 1 and B_sz > 1:
            bl_b = bl_b.expand(B_sz)

        better_lo = v_i & (rep["lo"] > lo_best)
        better_hi = v_i & (rep["hi"] < hi_best)
        lo_best = torch.where(better_lo, rep["lo"], lo_best)
        hi_best = torch.where(better_hi, rep["hi"], hi_best)
        win_a_lo = torch.where(better_lo[:, None], al_b, win_a_lo)
        win_b_lo = torch.where(better_lo, bl_b, win_b_lo)
        win_a_hi = torch.where(better_hi[:, None], ah_b, win_a_hi)
        win_b_hi = torch.where(better_hi, bh_b, win_b_hi)

    inconsistent = any_valid & (lo_best > hi_best)
    valid = any_valid & (~inconsistent)
    lo = torch.where(valid, lo_best, prior_lo)
    hi = torch.where(valid, hi_best, prior_hi)
    half_width = 0.5 * (hi - lo)
    ratio = torch.where(prior_half > 1e-12, half_width / prior_half.clamp_min(1e-12), torch.ones_like(half_width))
    num_unres = (~any_valid) & (~coord_unv) & (~epoch_mm) & any_num_unres

    out: dict[str, Any] = {
        "lo": lo,
        "hi": hi,
        "center": 0.5 * (lo + hi),
        "half_width": half_width,
        "prior_lo": prior_lo,
        "prior_hi": prior_hi,
        "prior_half": prior_half,
        "contraction_ratio": ratio,
        "can_contract": valid & (half_width < (prior_half - 1e-9)),
        "valid": valid,
        "coord_unverified": coord_unv,
        "epoch_mismatch": epoch_mm,
        "numerically_unresolved": num_unres,
        "inconsistent_premises": inconsistent,
        "diagonal_bound_used": diag_used,
        "coord_contract_certified": cache.coord_contract_certified.clone(),
        "coord_epoch": cache.coord_epoch.clone(),
        "prior_source": str(prior_source),
        "n_candidates_per_side": n_cand_side,
        "a_hi": torch.where(valid[:, None], win_a_hi, torch.zeros_like(win_a_hi)),
        "b_hi": torch.where(valid, win_b_hi, torch.zeros_like(win_b_hi)),
        "a_lo": torch.where(valid[:, None], win_a_lo, torch.zeros_like(win_a_lo)),
        "b_lo": torch.where(valid, win_b_lo, torch.zeros_like(win_b_lo)),
    }

    if prior_stress_factors is not None:
        stress: dict[float, dict[str, Any]] = {}
        for fac in prior_stress_factors:
            f_val = float(fac)
            if not (f_val > 0.0):
                raise ValueError(f"prior_stress_factors must be > 0, got {fac!r}")
            stress[f_val] = evaluate_budget_cache_interval(
                cache,
                A_prior,
                q,
                v,
                rho=float(rho) * f_val,
                sigma=sigma,
                n_doublings=n_doublings,
                mode=mode_s,
                extra_a_hi=extra_a_hi,
                extra_b_hi=extra_b_hi,
                extra_a_lo=extra_a_lo,
                extra_b_lo=extra_b_lo,
                use_jeannerod_rump=use_jeannerod_rump,
                expected_epoch=expected_epoch,
                prior_source=f"{prior_source}*stress({f_val:g})",
                prior_stress_factors=None,
                eps_num=eps_num,
            )
        out["stress_intervals"] = stress

    return out


@torch.no_grad()
def evaluate_exact_rows_directional_interval(
    X_rows: torch.Tensor,
    Y_rows: torch.Tensor,
    A_prior: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    a_hi: Optional[torch.Tensor] = None,
    b_hi: torch.Tensor | float = 0.0,
    *,
    a_lo: Optional[torch.Tensor] = None,
    b_lo: Optional[torch.Tensor | float] = None,
    w_hi: Optional[torch.Tensor] = None,
    w_lo: Optional[torch.Tensor] = None,
    use_qr_witness: bool = False,
    W_rows: Optional[torch.Tensor] = None,
    rho: float,
    sigma: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Direct raw-row / tall-skinny QR directional interval verifier avoiding normal-equation squaring (#354).

    Evaluates `w^T r`, `u - X_s^T w`, and `||w||_2` directly on retained weighted rows `(X_s, Y_s)` with
    rigorous Higham row-dot error bounds and outward FP64 rounding. Supports:
      - Explicit row-space witnesses `(w_hi, w_lo)` directly (norm `O(kappa(X))`, never `kappa(X)^2`),
      - `use_qr_witness=True`: tall-skinny QR square-root factor `X_s = Q R`, forming `w_hi = Q R^{-T} v`
        (`w_lo = -w_hi`) without forming `X^T X` (offline/audit baseline only; never used at deploy), or
      - Parameter-space witnesses `(a_hi, b_hi, a_lo, b_lo)` computing `w = X_s a + b r`.
    """
    if float(rho) < 0.0 or float(sigma) < 0.0:
        raise ValueError(f"rho and sigma must be non-negative, got rho={rho!r}, sigma={sigma!r}")
    X64 = X_rows.to(dtype=torch.float64)
    dev = X64.device
    Y64 = Y_rows.to(device=dev, dtype=torch.float64)
    A64 = A_prior.to(device=dev, dtype=torch.float64)
    q64 = q.to(device=dev, dtype=torch.float64)
    v64 = v.to(device=dev, dtype=torch.float64)

    unbatched = X64.ndim == 2
    if unbatched:
        X64, Y64 = X64[None], Y64[None]
        A64 = A64[None] if A64.ndim == 2 else A64
        q64 = q64[None] if q64.ndim == 1 else q64
        v64 = v64[None] if v64.ndim == 1 else v64
    B_sz, N_rows, pdim = int(X64.shape[0]), int(X64.shape[1]), int(X64.shape[2])
    ncv = int(Y64.shape[2])
    if not unbatched:
        if A64.ndim == 2:
            A64 = A64[None].expand(B_sz, -1, -1)
        if q64.ndim == 1:
            q64 = q64[None].expand(B_sz, -1)
        if v64.ndim == 1:
            v64 = v64[None].expand(B_sz, -1)

    u = _FP64_U
    gN = _higham_gamma(N_rows)
    gp = _higham_gamma(pdim)
    gc = _higham_gamma(ncv)

    if W_rows is None:
        sw = torch.ones((B_sz, N_rows), device=dev, dtype=torch.float64)
        sw_err_u = 0.0
    else:
        w64 = W_rows.to(device=dev, dtype=torch.float64)
        if w64.ndim == 1:
            w64 = w64[None].expand(B_sz, N_rows)
        sw = torch.sqrt(w64.clamp_min(0.0))
        sw_err_u = 2.0 * u

    Xs = sw[:, :, None] * X64
    Ys = sw[:, :, None] * Y64
    r_Xs = sw_err_u * Xs.abs()
    r_Ys = sw_err_u * Ys.abs()

    AT = A64.transpose(-1, -2)
    XAT = torch.matmul(Xs, AT)
    R_mat = Ys - XAT
    r_Rmat = r_Ys + torch.matmul(r_Xs, AT.abs()) + gp * torch.matmul(Xs.abs(), AT.abs()) + u * (Ys.abs() + XAT.abs())
    r_vec = torch.matmul(R_mat, q64[..., None])[..., 0]
    r_rvec = torch.matmul(r_Rmat, q64.abs()[..., None])[..., 0] + gc * torch.matmul(R_mat.abs(), q64.abs()[..., None])[..., 0]

    Aq = torch.matmul(AT, q64[..., None])[..., 0]
    q_norm_hi = (1.0 + gc) * torch.linalg.vector_norm(q64, dim=-1)
    v_norm_hi = (1.0 + gp) * torch.linalg.vector_norm(v64, dim=-1)
    prior_center = (Aq * v64).sum(dim=-1)
    prior_center_err = (
        gc * (torch.matmul(AT.abs(), q64.abs()[..., None])[..., 0] * v64.abs()).sum(dim=-1)
        + gp * (Aq.abs() * v64.abs()).sum(dim=-1)
    )
    prior_half = float(rho) * q_norm_hi * v_norm_hi + prior_center_err
    prior_lo, prior_hi = _step_outward_fp64(prior_center - prior_half, prior_center + prior_half, ulps=1)

    def _eval_from_w(u_vec: torch.Tensor, w_vec: torch.Tensor, r_w: torch.Tensor) -> torch.Tensor:
        wr = (w_vec * r_vec).sum(dim=-1)
        r_wr = (r_w * r_vec.abs() + w_vec.abs() * r_rvec + r_w * r_rvec).sum(dim=-1) + gN * (w_vec.abs() * r_vec.abs()).sum(dim=-1)
        XTw = torch.matmul(Xs.transpose(-1, -2), w_vec[..., None])[..., 0]
        r_XTw = (
            torch.matmul(r_Xs.transpose(-1, -2), w_vec.abs()[..., None])[..., 0]
            + torch.matmul(Xs.abs().transpose(-1, -2), r_w[..., None])[..., 0]
            + gN * torch.matmul(Xs.abs().transpose(-1, -2), w_vec.abs()[..., None])[..., 0]
        )
        resid = u_vec - XTw
        r_resid = r_XTw + u * (u_vec.abs() + XTw.abs())
        resid_norm_hi = (1.0 + gp) * torch.linalg.vector_norm(resid.abs() + r_resid, dim=-1)
        w_norm_hi = (1.0 + gN) * torch.linalg.vector_norm(w_vec.abs() + r_w, dim=-1)
        return wr + r_wr + float(rho) * q_norm_hi * resid_norm_hi + float(sigma) * q_norm_hi * w_norm_hi + prior_center_err

    if w_hi is not None:
        wh = w_hi.to(device=dev, dtype=torch.float64)
        if wh.ndim == 1:
            wh = wh[None].expand(B_sz, N_rows)
        wl = (-wh) if w_lo is None else w_lo.to(device=dev, dtype=torch.float64)
        if wl.ndim == 1:
            wl = wl[None].expand(B_sz, N_rows)
        z_rw = torch.zeros_like(wh)
        U_hi = _eval_from_w(v64, wh, z_rw)
        U_lo = _eval_from_w(-v64, wl, z_rw)
    elif use_qr_witness:
        # Tall-skinny QR square-root factorization X_s = Q R -> w = Q (R^{-T} v) (never squares kappa(X)!)
        Q_mat, R_mat_qr = torch.linalg.qr(Xs, mode="reduced")
        # Solve R^T z = v via lstsq (handles rank-deficient matrices gracefully without throwing)
        z_qr = torch.linalg.lstsq(R_mat_qr.transpose(-1, -2), v64[..., None]).solution[..., 0]
        wh = torch.matmul(Q_mat, z_qr[..., None])[..., 0]
        # Any finite witness vector `w` is an exact valid test vector in `h^T v = w^T r + h^T(v - X_s^T w) - w^T e`,
        # so `_eval_from_w` audits the ACTUAL finite `wh` with zero assumption on QR accuracy!
        z_rw = torch.zeros_like(wh)
        U_hi = _eval_from_w(v64, wh, z_rw)
        U_lo = _eval_from_w(-v64, -wh, z_rw)
    else:
        if a_hi is None:
            raise ValueError("Provide a_hi, w_hi, or use_qr_witness=True")
        ah64 = a_hi.to(device=dev, dtype=torch.float64)
        al64 = (-ah64) if a_lo is None else a_lo.to(device=dev, dtype=torch.float64)
        bh64 = torch.as_tensor(b_hi, device=dev, dtype=torch.float64)
        bl64 = bh64.clone() if b_lo is None else torch.as_tensor(b_lo, device=dev, dtype=torch.float64)
        if unbatched:
            ah64 = ah64[None] if ah64.ndim == 1 else ah64
            al64 = al64[None] if al64.ndim == 1 else al64
            bh64 = bh64.reshape(1)
            bl64 = bl64.reshape(1)
        else:
            if ah64.ndim == 1:
                ah64 = ah64[None].expand(B_sz, -1)
            if al64.ndim == 1:
                al64 = al64[None].expand(B_sz, -1)
            bh64 = bh64.reshape(-1)
            if bh64.numel() == 1 and B_sz > 1:
                bh64 = bh64.expand(B_sz)
            bl64 = bl64.reshape(-1)
            if bl64.numel() == 1 and B_sz > 1:
                bl64 = bl64.expand(B_sz)

        def _make_w(a_vec: torch.Tensor, b_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a_abs = a_vec.abs()
            b_abs = b_val.abs()
            Xa = torch.matmul(Xs, a_vec[..., None])[..., 0]
            r_Xa = torch.matmul(r_Xs, a_abs[..., None])[..., 0] + gp * torch.matmul(Xs.abs(), a_abs[..., None])[..., 0]
            br = b_val[:, None] * r_vec
            r_br = b_abs[:, None] * r_rvec + u * br.abs()
            w_vec = Xa + br
            r_w = r_Xa + r_br + u * w_vec.abs()
            return w_vec, r_w

        wh, r_wh = _make_w(ah64, bh64)
        wl, r_wl = _make_w(al64, bl64)
        U_hi = _eval_from_w(v64, wh, r_wh)
        U_lo = _eval_from_w(-v64, wl, r_wl)

    raw_lo, raw_hi = _step_outward_fp64(prior_center - U_lo, prior_center + U_hi, ulps=2)
    clamped_lo = torch.maximum(raw_lo, prior_lo)
    clamped_hi = torch.minimum(raw_hi, prior_hi)
    empty = (raw_lo > raw_hi + 1e-9) | (clamped_lo > clamped_hi + 1e-9)
    fin_ok = torch.isfinite(raw_lo) & torch.isfinite(raw_hi)
    valid = fin_ok & (~empty)
    lo = torch.where(valid, torch.minimum(clamped_lo, clamped_hi), prior_lo)
    hi = torch.where(valid, torch.maximum(clamped_lo, clamped_hi), prior_hi)
    half_width = 0.5 * (hi - lo)
    out = {
        "lo": lo,
        "hi": hi,
        "center": 0.5 * (lo + hi),
        "half_width": half_width,
        "prior_lo": prior_lo,
        "prior_hi": prior_hi,
        "valid": valid,
        "can_contract": valid & (half_width < (prior_half - 1e-9)),
    }
    if unbatched:
        return {k: val[0] for k, val in out.items()}
    return out


# ==============================================================================
# 5. Standalone Pure-Neural Universal APC Foundation Model (`AIOM3Net`)
# ==============================================================================
class ScheduleEncoderM3(nn.Module):
    """Optional pure-neural confirmed-schedule residual encoder per CV (#342).

    Consumes earliest `K` confirmed upcoming tracked-CV events:
      - `cv_sched_delta`: band-normalized displacement `(target_future - target_cur) / band`
      - `cv_sched_tau_steps`: remaining lead time in decision steps `tau_s / max(dt, 1e-6)`
      - `cv_sched_valid`: binary mask (`1` iff confirmed upcoming event present)

    Strict guarantees:
      - Zero-increment when absent or all-empty (`valid == 0`): EVERY event slot is multiplied
        by `valid` prior to projection and the residual is masked by `(any_valid & cv_mask)`,
        with zero bias on `out_proj`, guaranteeing bit-exact `0.0` output even after training.
      - Zero-residual initialization (`out_proj.weight = 0`) so fresh `use_schedule=True` starts
        identical to `use_schedule=False`.
      - Pure O(1) per-CV neural forward at deploy (zero table lookup, zero online solver).
    """

    def __init__(self, d: int, max_events: int = 2) -> None:
        super().__init__()
        self.d = int(d)
        self.max_events = int(max_events)
        d_hid = max(32, d // 4)
        self.slot_mlp = nn.Sequential(
            nn.Linear(4, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(d_hid, d, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        cv_sched_delta: Optional[torch.Tensor],
        cv_sched_tau_steps: Optional[torch.Tensor],
        cv_sched_valid: Optional[torch.Tensor],
        cv_mask: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if cv_sched_delta is None or cv_sched_tau_steps is None or cv_sched_valid is None:
            return None
        v = (cv_sched_valid.to(device=cv_mask.device, dtype=torch.float32) > 0.5).to(torch.float32)
        cm = (cv_mask.to(dtype=torch.float32) > 0.5).to(torch.float32)
        v = v * cm[..., None]
        if not bool((v > 0.5).any().item()):
            return None
        d_raw = cv_sched_delta.to(device=cv_mask.device, dtype=torch.float32) * v
        t_raw = cv_sched_tau_steps.to(device=cv_mask.device, dtype=torch.float32).clamp_min(0.0) * v
        k_use = min(self.max_events, int(v.shape[-1]))
        v_k = v[..., :k_use]
        d_sym = symlog(d_raw[..., :k_use].clamp(-100.0, 100.0)) * v_k
        d_abs = d_sym.abs() * v_k
        t_log = torch.log1p(t_raw[..., :k_use].clamp(0.0, 1e5)) * v_k
        feat = torch.stack((d_sym, d_abs, t_log, v_k), dim=-1).to(dtype)
        h_slot = self.slot_mlp(feat) * v_k.to(dtype)[..., None]
        any_v = (v_k.sum(dim=-1, keepdim=True) > 0.5).to(dtype) * cm.to(dtype)[..., None]
        return self.out_proj(h_slot.sum(dim=-2)) * any_v


class AIOM3Net(nn.Module):
    """AIO M.3 (`OmniFound`) standalone pure-neural Universal APC Foundation Model (zero formulas at deploy).

    Canonical named configurations (following `AIO M.<ver>.<params>.<feature>`):
      - `AIO M.3.32M.OmniFound`: `d=384, n_layers=8, n_heads=8, d_pair=48, n_plan_iters=3`
      - `AIO M.3.55M.OmniFound`: `d=448, n_layers=10, n_heads=8, d_pair=64, n_plan_iters=3`
    """

    def __init__(
        self,
        d: int = 448,
        n_layers: int = 10,
        n_heads: int = 8,
        d_pair: int = 64,
        n_plan_iters: int = 3,
        window: int = 256,
        lags: tuple[int, ...] = DEFAULT_LAGS_V3,
        lag_bins: Optional[tuple[tuple[int, int], ...]] = None,
        max_lag: Optional[int] = None,
        world_pred_units: str = WORLD_PRED_UNITS_BAND,
        d_mv_in: int = MF_M3,
        use_belief: bool = True,
        d_belief_node: int = 64,
        d_belief_edge: int = 16,
        slew_coord_version: str = SLEW_COORD_NOMINAL_V2,
        surprise_norm_version: str = SURPRISE_NORM_V2,
        use_schedule: bool = False,
        schedule_max_events: int = 2,
    ) -> None:
        super().__init__()
        wp_units = str(world_pred_units).strip().lower()
        if wp_units not in VALID_WORLD_PRED_UNITS:
            raise ValueError(
                f"Unsupported world_pred_units={world_pred_units!r}; expected one of {VALID_WORLD_PRED_UNITS}"
            )
        mv_in_i = int(d_mv_in)
        if mv_in_i not in (MF_M2, MF_M3):
            raise ValueError(f"Unsupported d_mv_in={d_mv_in!r}; expected {MF_M2} or {MF_M3}")
        scv = str(slew_coord_version).strip().lower()
        if scv not in VALID_SLEW_COORD_VERSIONS:
            raise ValueError(
                f"Unsupported slew_coord_version={slew_coord_version!r}; expected one of {VALID_SLEW_COORD_VERSIONS}"
            )
        snv = str(surprise_norm_version).strip().lower()
        if snv not in VALID_SURPRISE_NORM_VERSIONS:
            raise ValueError(
                f"Unsupported surprise_norm_version={surprise_norm_version!r}; expected one of {VALID_SURPRISE_NORM_VERSIONS}"
            )
        self.d = int(d)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_pair = int(d_pair)
        self.n_plan_iters = int(n_plan_iters)
        self.window = int(window)
        self.lags = tuple(int(x) for x in lags)
        eff_max_lag = int(max_lag) if max_lag is not None else max(self.lags)
        self.lag_bins = resolve_lag_bins(lag_bins, max_lag=eff_max_lag)
        self.max_lag = max(hi for _, hi in self.lag_bins)
        self.world_pred_units: str = wp_units
        self.d_mv_in: int = mv_in_i
        self.use_belief: bool = bool(use_belief)
        self.d_belief_node: int = int(d_belief_node)
        self.d_belief_edge: int = int(d_belief_edge)
        self.slew_coord_version: str = scv
        self.surprise_norm_version: str = snv
        self.use_schedule: bool = bool(use_schedule)
        self.schedule_max_events: int = int(schedule_max_events)
        self._last_belief_pred_dy: Optional[torch.Tensor] = None
        self._last_belief_indep_exc: Optional[torch.Tensor] = None

        self.stage1 = max(1, self.n_layers // 3)
        self.stage2 = max(self.stage1 + 1, (2 * self.n_layers) // 3) if self.n_layers >= 4 else -1

        self.cv_enc = nn.Sequential(nn.Linear(CF_M2, d), nn.SiLU(), nn.Linear(d, d))
        self.mv_enc = nn.Sequential(nn.Linear(self.d_mv_in, d), nn.SiLU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)

        self.gru_norm = RMSNorm(d)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True)
        self.gru_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.gru_out.weight, std=0.02)
        self.ms_mem = CascadedMultiScaleMemoryM2(d)

        self.pair_mem0 = GaplessLagPairMemoryM2(
            d=d, d_pair=d_pair, lag_bins=self.lag_bins, max_lag=self.max_lag, residual_mode=False, fast_gamma=0.88, slow_gamma=0.985
        )
        self.mv_gram = NeuralMVGramV3(d=d, d_gram=16, k_gram=8)
        self.pair_axial0 = AxialPairMixV3(d_pair=d_pair, d_gram=16)
        self.pipe_mem = NeuralPipelineMemoryM2(d=d, d_pair=d_pair, lag_bins=self.lag_bins, max_lag=self.max_lag, k_pipe=8)

        # Breakthrough #1: Deployable Layer-0 Causal Predictive-Coding Surprise Module (0 formulas!)
        self.surprise_mod = CausalSurpriseModuleM3(
            d=d, d_pair=d_pair, d_pipe=self.pipe_mem.d_pipe, norm_version=self.surprise_norm_version
        )

        self.pair_refiner0 = PairRefinerV3(d=d, d_pair=d_pair)
        self.pair_mem_mid = GaplessLagPairMemoryM2(
            d=d, d_pair=d_pair, lag_bins=self.lag_bins, max_lag=self.max_lag, residual_mode=True, fast_gamma=0.86, slow_gamma=0.975
        )
        self.pair_axial1 = AxialPairMixV3(d_pair=d_pair, d_gram=16)

        self.pair_refiner1 = PairRefinerV3(d=d, d_pair=d_pair) if self.stage2 > 0 else None
        self.pair_axial2 = AxialPairMixV3(d_pair=d_pair, d_gram=16) if self.stage2 > 0 else None

        self.blocks = nn.ModuleList(
            [SpatioTemporalBlockV3(d, n_heads, d_pair=d_pair, d_gram=16, window=window, lags=self.lags) for _ in range(self.n_layers)]
        )
        self.final_norm = RMSNorm(d)

        # Breakthrough #4 (#277): Clearable Pure-Neural Fast/Slow Online Belief State between encoder & planner
        self.belief_mod: Optional[OnlineBeliefModuleM3] = (
            OnlineBeliefModuleM3(d=d, d_pair=d_pair, d_node=self.d_belief_node, d_edge=self.d_belief_edge)
            if self.use_belief
            else None
        )

        # Optional Confirmed-Schedule Encoder (#342): opt-in zero-increment residual ahead of planner
        self.schedule_enc: Optional[ScheduleEncoderM3] = (
            ScheduleEncoderM3(d=d, max_events=self.schedule_max_events)
            if self.use_schedule
            else None
        )

        # Breakthrough #3: Scale-Aware Deployable Pure-Neural Latent MPC Planner
        self.planner = ScaleAwareLatentMPCPlannerM3(d=d, d_pair=d_pair, n_iters=self.n_plan_iters)

        # Breakthrough #2: Pre-Calibrated Deployable Multi-Horizon Public World Predictor (for step-0 field TTT!)
        self.world_pred = DeployableWorldHeadM3(d=d, d_pair=d_pair, output_units=self.world_pred_units)
        self._step_compiled_active: bool = False
        self._step_use_cudagraph: bool = False
        self._seq_planner_fn: Optional[Any] = None
        self._step_planner_fn: Optional[Any] = None

    def compile_modules(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        seq_mode: str = "default",
        step_mode: str = "reduce-overhead",
    ) -> None:
        """Attach `torch.compile` hooks to heavy submodules without altering `state_dict()` keys."""
        if seq or step:
            try:
                import torch._dynamo as _dynamo

                _dynamo.config.cache_size_limit = max(int(_dynamo.config.cache_size_limit), 64)
            except Exception:
                pass
            try:
                import torch.fx.experimental._config as _fx_cfg

                _fx_cfg.use_duck_shape = False
            except Exception:
                pass
        for blk in self.blocks:
            blk.set_compile_hooks(seq=seq, step=step, seq_mode=seq_mode, step_mode=step_mode)
        self._step_compiled_active = bool(step)
        self._step_use_cudagraph = bool(step) and (str(step_mode) in ("reduce-overhead", "max-autotune"))
        self._seq_planner_fn = (
            torch.compile(self.planner.forward, mode=str(seq_mode), dynamic=True) if seq else None
        )
        step_dyn = str(step_mode) == "default"
        self._step_planner_fn = (
            torch.compile(self.planner.forward, mode=str(step_mode), dynamic=step_dyn) if step else None
        )

    def clear_compiled_modules(self) -> None:
        self.compile_modules(seq=False, step=False)

    def warmup_compiled_modules(
        self,
        *,
        seq: bool = False,
        step: bool = False,
        device: Optional[torch.device] = None,
        amp: bool = True,
    ) -> float:
        """Synchronously pre-warm compiled `seq`/`step` graphs on the main thread with zero side effects.

        Covers both `(N % 4 != 0)` and `(N % 4 == 0)` Inductor alignment guards, `dual_mv` planner
        branches, and `off`/`half`/`full` checkpointing so concurrent `--async-rollout` never triggers
        multi-threaded Dynamo/Inductor compilation deadlocks.
        """
        import time as _time

        t0 = _time.perf_counter()
        dev = device if device is not None else next(self.parameters()).device
        use_amp = bool(amp) and dev.type == "cuda"
        was_training = self.training
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
        try:
            if step and self._step_compiled_active:
                self.eval()
                step_specs = (
                    (6, 12, 5, False),
                    (10, 8, 4, False),
                    (6, 8, 4, True),
                )
                with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                    for B_w, ncv_w, nmv_w, dual_w in step_specs:
                        cv = torch.zeros(B_w, ncv_w, CF_M2, device=dev)
                        mv = torch.zeros(B_w, nmv_w, self.d_mv_in, device=dev)
                        pr = torch.zeros(B_w, ncv_w, nmv_w, device=dev)
                        cm = torch.ones(B_w, ncv_w, device=dev)
                        mm = torch.ones(B_w, nmv_w, device=dev)
                        dl = torch.ones(B_w, nmv_w, dtype=torch.bool, device=dev) if dual_w else None
                        st = None
                        for _ in range(2):
                            _, _, _, _, _, st = self.forward_step(
                                cv, mv, pr, cm, mm, st, dual_mv=dl, known_no_dual=(not dual_w)
                            )
                        del cv, mv, pr, cm, mm, dl, st
            if seq and (self._seq_planner_fn is not None or any(b._seq_compiled is not None for b in self.blocks)):
                self.train()
                seq_specs = (
                    (3, 128, 12, 5, False, "half"),
                    (5, 128, 8, 4, False, "full"),
                    (8, 256, 12, 5, False, "off"),
                    (6, 256, 8, 4, False, "full"),
                    (3, 128, 8, 4, True, "half"),
                    (6, 256, 8, 4, True, "half"),
                )
                for B_w, T_w, ncv_w, nmv_w, dual_w, gc_w in seq_specs:
                    self.zero_grad(set_to_none=True)
                    cv = torch.zeros(B_w, T_w, ncv_w, CF_M2, device=dev)
                    mv = torch.zeros(B_w, T_w, nmv_w, self.d_mv_in, device=dev)
                    pr = torch.zeros(B_w, T_w, ncv_w, nmv_w, device=dev)
                    cm = torch.ones(B_w, T_w, ncv_w, device=dev)
                    mm = torch.ones(B_w, T_w, nmv_w, device=dev)
                    dl = torch.ones(B_w, T_w, nmv_w, dtype=torch.bool, device=dev) if dual_w else None
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        mu, ls, hcv, hmv, zp, mus, dy0 = self.forward_seq(
                            cv, mv, pr, cm, mm, t_offset=0, grad_ckpt=gc_w, dual_mv=dl, force_dual=dual_w
                        )
                        b_pred, _ = self.pop_belief_aux()
                        loss = (
                            mu.float().sum()
                            + ls.float().sum()
                            + hcv.float().sum()
                            + hmv.float().sum()
                            + zp.float().sum()
                            + sum(m.float().sum() for m in mus)
                        ) * 0.0
                        if dy0 is not None:
                            loss = loss + dy0.float().sum() * 0.0
                        if b_pred is not None:
                            loss = loss + b_pred.float().sum() * 0.0
                    loss.backward()
                    self.zero_grad(set_to_none=True)
                    del cv, mv, pr, cm, mm, dl, mu, ls, hcv, hmv, zp, mus, dy0, b_pred, loss
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()
        finally:
            self.zero_grad(set_to_none=True)
            self.train(was_training)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None and dev.type == "cuda":
                torch.cuda.set_rng_state(cuda_rng, dev)
        return _time.perf_counter() - t0

    @staticmethod
    def _build_pair_sym(pairing: torch.Tensor) -> torch.Tensor:
        lead = pairing.shape[:-2]
        ncv, nmv = pairing.shape[-2], pairing.shape[-1]
        N = ncv + nmv
        p_mag = pairing.abs()
        ps = pairing.new_zeros(*lead, N, N)
        ps[..., :ncv, ncv:] = p_mag
        ps[..., ncv:, :ncv] = p_mag.transpose(-1, -2)
        return ps

    def _align_mv_feat(self, mv_feat: torch.Tensor, mv_mask: torch.Tensor) -> torch.Tensor:
        cur_d = int(mv_feat.shape[-1])
        if cur_d == self.d_mv_in:
            return mv_feat
        if cur_d == MF_M2 and self.d_mv_in == MF_M3:
            z = torch.zeros((*mv_feat.shape[:-1], 3), device=mv_feat.device, dtype=mv_feat.dtype)
            conf = mv_mask.to(dtype=mv_feat.dtype).unsqueeze(-1)
            return torch.cat((mv_feat, z, conf), dim=-1)
        if cur_d == MF_M3 and self.d_mv_in == MF_M2:
            return mv_feat[..., :MF_M2]
        raise ValueError(f"AIOM3Net expected mv_feat dim {self.d_mv_in}, got {cur_d}")

    def _embed(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mv_in = self._align_mv_feat(mv_feat, mv_mask)
        hc = (self.cv_enc(cv_feat) + self.type_emb[0]) * cv_mask[..., None]
        hm = (self.mv_enc(mv_in) + self.type_emb[1]) * mv_mask[..., None]
        x = torch.cat((hc, hm), dim=-2)
        on = torch.cat((cv_mask, mv_mask), dim=-1)
        return x, on, hm

    def predict_public_world(
        self,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_can: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict `[dy_{+1}, dy_{+4}, dy_{+16}]` (band-normalized) from live neural representations."""
        return self.world_pred(h_cv, z_pair, a_can, cv_mask, mv_mask)

    def pop_belief_aux(self) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Consume & clear cached `(belief_pred_dy, belief_indep_exc)` from last `forward_seq` (zero VRAM retention)."""
        pred_dy = self._last_belief_pred_dy
        indep = self._last_belief_indep_exc
        self._last_belief_pred_dy = None
        self._last_belief_indep_exc = None
        return pred_dy, indep

    @torch.no_grad()
    def warmup_prefix_state(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        ms_ema0: Optional[CascadedEMACache] = None,
        pair0_state0: Optional[GaplessPairCache] = None,
        pipe_state0: Optional[PipeRingCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        chunk_len: int = 128,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        sync_chunks: bool = False,
    ) -> tuple[torch.Tensor, CascadedEMACache, GaplessPairCache, PipeRingCache, torch.Tensor, SurpriseCacheM3]:
        """Exact O(T) Layer-0 prefix state warmup including bit-exact `SurpriseCacheM3` (zero Transformer FLOPs)."""
        B, T, ncv, _ = cv_feat.shape
        nmv_phys = mv_feat.shape[2]
        if canonical_sign is not None and dual_mv is None:
            raise ValueError("pass dual_mv alongside canonical_sign")
        if dual_mv is None:
            use_dual = False
        elif bool(force_dual) or (pipe_state0 is not None and int(pipe_state0.mv_ring.shape[1]) == 2 * nmv_phys):
            use_dual = True
        elif bool(dual_mv.any().item()):
            use_dual = True
        else:
            use_dual = (
                canonical_sign is not None
                and T > 1
                and bool((canonical_sign[:, 1:] * canonical_sign[:, :-1] < 0).any().item())
            )
        if use_dual:
            assert dual_mv is not None
            mv_feat, pairing, mv_mask, mv_weight = expand_dual_mv_inputs(
                mv_feat, pairing, mv_mask, dual_mv, pair_is_signed=pair_is_signed
            )
            if canonical_sign is not None:
                mv_feat, pairing, mv_mask, mv_weight = _physical_slots(
                    canonical_sign, mv_feat, pairing, mv_mask, mv_weight
                )
        else:
            mv_weight = None
        nmv = mv_feat.shape[2]
        N = ncv + nmv
        assert T > 0
        gh = gru_h0
        ms = ms_ema0
        p0 = pair0_state0
        pp = pipe_state0
        gr = gram_ema0
        step_c = max(1, int(chunk_len))
        last_x: Optional[torch.Tensor] = None
        last_zp: Optional[torch.Tensor] = None

        for s0 in range(0, T, step_c):
            s1 = min(s0 + step_c, T)
            Lc = s1 - s0
            is_last = s1 == T
            x, on, hm_raw = self._embed(
                cv_feat[:, s0:s1], mv_feat[:, s0:s1], cv_mask[:, s0:s1], mv_mask[:, s0:s1]
            )
            _, pp = self.pipe_mem.encode_bins_seq(hm_raw, mv_mask[:, s0:s1], pipe_state0=pp, need_bins=False)
            xg = self.gru_norm(x).transpose(1, 2).reshape(B * N, Lc, self.d)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                g_out, gh = self.gru(xg.float(), gh.float() if gh is not None else None)
            g_out = g_out.to(x.dtype).reshape(B, N, Lc, self.d).transpose(1, 2)
            ms_delta, ms = self.ms_mem.forward_seq(x, on, state0=ms)
            assert ms_delta is not None
            x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]

            mw_c = mv_weight[:, s0:s1] if mv_weight is not None else None
            z_p, d_cv, d_mv, p0 = self.pair_mem0.forward_seq(
                x[:, :, :ncv], x[:, :, ncv:], pairing[:, s0:s1], cv_mask[:, s0:s1], mv_mask[:, s0:s1],
                pair_state0=p0, need_output=is_last, mv_weight=mw_c,
            )
            z_g, gr = self.mv_gram.forward_seq(x[:, :, ncv:], mv_mask[:, s0:s1], state0=gr, need_output=is_last)
            if is_last:
                assert z_p is not None and d_cv is not None and d_mv is not None and z_g is not None
                # Exact last-step Layer-0 post-axial representation for SurpriseCacheM3!
                zp_last = self.pair_axial0(
                    z_p[:, -1:], cv_mask[:, -1:], mv_mask[:, -1:], z_gram=z_g[:, -1:],
                    mv_weight=(mv_weight[:, -1:] if mv_weight is not None else None),
                )
                x_last = x[:, -1:] + torch.cat((d_cv[:, -1:], d_mv[:, -1:]), dim=2)
                last_x = x_last[:, 0, :ncv].detach()
                last_zp = zp_last[:, 0].detach()
            if sync_chunks and x.device.type == "cuda":
                torch.cuda.synchronize(x.device)

        assert gh is not None and ms is not None and p0 is not None and pp is not None and gr is not None
        assert last_x is not None and last_zp is not None
        surp_end = SurpriseCacheM3(prev_hcv=last_x, prev_zp=last_zp, has_prev=True)
        return gh, ms, p0, pp, gr, surp_end

    def forward_seq(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        gru_h0: Optional[torch.Tensor] = None,
        ms_ema0: Optional[CascadedEMACache] = None,
        pair0_state0: Optional[GaplessPairCache] = None,
        pair_mid_state0: Optional[GaplessPairCache] = None,
        pipe_state0: Optional[PipeRingCache] = None,
        gram_ema0: Optional[torch.Tensor] = None,
        surprise_state0: Optional[SurpriseCacheM3] = None,
        belief_state0: Optional[BeliefCacheM3] = None,
        freeze_belief: bool = False,
        t_offset: int = 0,
        grad_ckpt: bool | int | str = False,
        sync_layers: bool = False,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        cv_value: Optional[torch.Tensor] = None,
        cv_band: Optional[torch.Tensor] = None,
        cv_sample_id: Optional[torch.Tensor] = None,
        cv_frame_id: Optional[torch.Tensor] = None,
        cv_age_steps: Optional[torch.Tensor] = None,
        mv_ach_known: Optional[torch.Tensor] = None,
        mv_du_real: Optional[torch.Tensor] = None,
        mv_du_real_valid: Optional[torch.Tensor] = None,
        cv_sched_delta: Optional[torch.Tensor] = None,
        cv_sched_tau_steps: Optional[torch.Tensor] = None,
        cv_sched_valid: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Full parallel sequence forward -> `(mu, log_std, h_cv, h_mv, z_pair, mus_iter, dy_hat_0)`."""
        B, T, ncv, _ = cv_feat.shape
        nmv_phys = mv_feat.shape[2]
        mm_phys = mv_mask
        if canonical_sign is not None and dual_mv is None:
            raise ValueError("pass dual_mv alongside canonical_sign")
        if dual_mv is None:
            use_dual = False
        elif bool(force_dual) or (pipe_state0 is not None and int(pipe_state0.mv_ring.shape[1]) == 2 * nmv_phys):
            use_dual = True
        elif bool(dual_mv.any().item()):
            use_dual = True
        else:
            use_dual = (
                canonical_sign is not None
                and T > 1
                and bool((canonical_sign[:, 1:] * canonical_sign[:, :-1] < 0).any().item())
            )
        if use_dual:
            assert dual_mv is not None
            dual_b = dual_mv.to(device=mv_mask.device, dtype=torch.bool) & (mv_mask > 0.5)
            mv_feat, pairing, mv_mask, mv_weight = expand_dual_mv_inputs(
                mv_feat, pairing, mv_mask, dual_b, pair_is_signed=pair_is_signed
            )
            if canonical_sign is not None:
                mv_feat, pairing, mv_mask, mv_weight = _physical_slots(
                    canonical_sign, mv_feat, pairing, mv_mask, mv_weight
                )
            on_weight: Optional[torch.Tensor] = torch.cat((cv_mask, mv_weight), dim=-1)
        else:
            dual_b = None
            mv_weight = None
            on_weight = None
        nmv = mv_feat.shape[2]
        N = ncv + nmv
        x, on, hm_raw = self._embed(cv_feat, mv_feat, cv_mask, mv_mask)

        m_bins_flat, _ = self.pipe_mem.encode_bins_seq(hm_raw, mv_mask, pipe_state0=pipe_state0, need_bins=True)
        assert m_bins_flat is not None

        xg = self.gru_norm(x).transpose(1, 2).reshape(B * N, T, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, _ = self.gru(xg.float(), gru_h0.float() if gru_h0 is not None else None)
        g_out = g_out.to(x.dtype).reshape(B, N, T, self.d).transpose(1, 2)
        ms_delta, _ = self.ms_mem.forward_seq(x, on, state0=ms_ema0)
        assert ms_delta is not None
        x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]

        ckpt_stride, ckpt_mid = parse_grad_ckpt_mode(grad_ckpt) if torch.is_grad_enabled() else (0, False)

        def _state_has_grad(obj: Any) -> bool:
            if obj is None:
                return False
            if torch.is_tensor(obj):
                return bool(obj.requires_grad)
            if isinstance(obj, (tuple, list)):
                return any(_state_has_grad(v) for v in obj)
            if hasattr(obj, "__dict__"):
                return any(_state_has_grad(v) for v in obj.__dict__.values())
            return False

        if ckpt_mid and not _state_has_grad(pair0_state0):
            z_pair, d_cv, d_mv = torch.utils.checkpoint.checkpoint(
                lambda hc_, hm_, pr_, cm_, mm_, s0_=pair0_state0, mw_=mv_weight: self.pair_mem0.forward_seq(
                    hc_, hm_, pr_, cm_, mm_, pair_state0=s0_, mv_weight=mw_
                )[:3],
                x[:, :, :ncv], x[:, :, ncv:], pairing, cv_mask, mv_mask, use_reentrant=False,
            )
        else:
            z_pair, d_cv, d_mv, _ = self.pair_mem0.forward_seq(
                x[:, :, :ncv], x[:, :, ncv:], pairing, cv_mask, mv_mask,
                pair_state0=pair0_state0, mv_weight=mv_weight,
            )
        assert z_pair is not None and d_cv is not None and d_mv is not None
        z_gram, _ = self.mv_gram.forward_seq(x[:, :, ncv:], mv_mask, state0=gram_ema0)
        if ckpt_mid:
            z_pair = torch.utils.checkpoint.checkpoint(
                lambda zp_, cm_, mm_, zg_, mw_=mv_weight: self.pair_axial0(
                    zp_, cm_, mm_, z_gram=zg_, mv_weight=mw_
                ),
                z_pair, cv_mask, mv_mask, z_gram, use_reentrant=False,
            )
        else:
            z_pair = self.pair_axial0(z_pair, cv_mask, mv_mask, z_gram=z_gram, mv_weight=mv_weight)
        x = x + torch.cat((d_cv, d_mv), dim=2)

        # Breakthrough #1: Causal Layer-0 Predictive-Surprise injection (100% parallel over T!)
        du_slew_can = mv_feat[..., 8]
        dy_obs_pub = cv_feat[..., 1]
        if ckpt_mid and not _state_has_grad(surprise_state0):
            d_surp, dy_hat_0 = torch.utils.checkpoint.checkpoint(
                lambda hc_, zp_, mb_, du_, dy_, cm_, mm_, s0_=surprise_state0, mw_=mv_weight: self.surprise_mod.forward_seq(
                    hc_, zp_, mb_, du_, dy_, cm_, mm_, state0=s0_, mv_weight=mw_
                )[:2],
                x[:, :, :ncv], z_pair, m_bins_flat, du_slew_can, dy_obs_pub, cv_mask, mv_mask, use_reentrant=False,
            )
        else:
            d_surp, dy_hat_0, _, _ = self.surprise_mod.forward_seq(
                x[:, :, :ncv], z_pair, m_bins_flat, du_slew_can, dy_obs_pub, cv_mask, mv_mask,
                state0=surprise_state0, mv_weight=mv_weight,
            )
        x = torch.cat((x[:, :, :ncv] + d_surp, x[:, :, ncv:]), dim=2)
        if self.schedule_enc is not None:
            d_sched = self.schedule_enc(cv_sched_delta, cv_sched_tau_steps, cv_sched_valid, cv_mask, dtype=x.dtype)
            if d_sched is not None:
                x = torch.cat((x[:, :, :ncv] + d_sched, x[:, :, ncv:]), dim=2)

        pair_sym = self._build_pair_sym(pairing)
        for li, blk in enumerate(self.blocks):
            if li == self.stage1:
                if ckpt_mid:
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda hc_, hm_, zp_, cm_, mm_: self.pair_refiner0(hc_, hm_, zp_, cm_, mm_),
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    z_pair = self.pair_refiner0(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask)
                if ckpt_mid and not _state_has_grad(pair_mid_state0):
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda hc_, hm_, zp_, cm_, mm_, s0_=pair_mid_state0: self.pair_mem_mid.forward_seq(
                            hc_, hm_, zp_, cm_, mm_, pair_state0=s0_
                        )[0],
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    z_pair_m, _, _, _ = self.pair_mem_mid.forward_seq(
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, pair_state0=pair_mid_state0
                    )
                    assert z_pair_m is not None
                    z_pair = z_pair_m
                if ckpt_mid:
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda zp_, cm_, mm_, zg_, mw_=mv_weight: self.pair_axial1(
                            zp_, cm_, mm_, z_gram=zg_, mv_weight=mw_
                        ),
                        z_pair, cv_mask, mv_mask, z_gram, use_reentrant=False,
                    )
                else:
                    z_pair = self.pair_axial1(z_pair, cv_mask, mv_mask, z_gram=z_gram, mv_weight=mv_weight)
                if ckpt_mid:
                    d_pipe = torch.utils.checkpoint.checkpoint(
                        lambda zp_, mb_, cm_, mm_, mw_=mv_weight: self.pipe_mem.inject_cv(zp_, mb_, cm_, mm_, mv_weight=mw_),
                        z_pair, m_bins_flat, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    d_pipe = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask, mv_mask, mv_weight=mv_weight)
                x = torch.cat((x[:, :, :ncv] + d_pipe, x[:, :, ncv:]), dim=2)

            if li == self.stage2 and self.pair_refiner1 is not None and self.pair_axial2 is not None:
                if ckpt_mid:
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda hc_, hm_, zp_, cm_, mm_: self.pair_refiner1(hc_, hm_, zp_, cm_, mm_),
                        x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
                    )
                    z_pair = torch.utils.checkpoint.checkpoint(
                        lambda zp_, cm_, mm_, zg_, mw_=mv_weight: self.pair_axial2(
                            zp_, cm_, mm_, z_gram=zg_, mv_weight=mw_
                        ),
                        z_pair, cv_mask, mv_mask, z_gram, use_reentrant=False,
                    )
                else:
                    z_pair = self.pair_refiner1(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask)
                    z_pair = self.pair_axial2(z_pair, cv_mask, mv_mask, z_gram=z_gram, mv_weight=mv_weight)
                if ckpt_mid:
                    d_pipe2 = torch.utils.checkpoint.checkpoint(
                        lambda zp_, mb_, cm_, mm_, mw_=mv_weight: self.pipe_mem.inject_cv(zp_, mb_, cm_, mm_, mv_weight=mw_),
                        z_pair, m_bins_flat, cv_mask, mv_mask, use_reentrant=False,
                    )
                else:
                    d_pipe2 = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask, mv_mask, mv_weight=mv_weight)
                x = torch.cat((x[:, :, :ncv] + d_pipe2, x[:, :, ncv:]), dim=2)

            if ckpt_stride > 0 and (li % ckpt_stride == 0):
                x = torch.utils.checkpoint.checkpoint(
                    lambda x_, on_, ps_, zp_, zg_, b_=blk, ow_=on_weight: b_.forward_seq(
                        x_, on_, ps_, zp_, ncv, z_gram=zg_, t_offset=t_offset, on_weight=ow_
                    ),
                    x, on, pair_sym, z_pair, z_gram, use_reentrant=False,
                )
            else:
                x = blk.forward_seq(x, on, pair_sym, z_pair, ncv, z_gram=z_gram, t_offset=t_offset, on_weight=on_weight)
            if sync_layers and x.device.type == "cuda" and (li % 2 == 1):
                torch.cuda.synchronize(x.device)
                if x.requires_grad:
                    x.register_hook(lambda g: (torch.cuda.synchronize(g.device), g)[1])

        x = self.final_norm(x) * on[..., None]
        if self.belief_mod is not None:
            mv_feat_al = self._align_mv_feat(mv_feat, mv_mask)
            if mv_ach_known is not None:
                ak_in = mv_ach_known.to(device=mv_mask.device, dtype=torch.float32)
                if use_dual and int(ak_in.shape[-1]) == nmv_phys:
                    ak_in = torch.cat((ak_in, ak_in), dim=-1) * mv_mask.float()
            else:
                ak_in = None
            if mv_du_real is not None:
                dur_in = mv_du_real.to(device=mv_mask.device, dtype=torch.float32)
                if use_dual and int(dur_in.shape[-1]) == nmv_phys:
                    dur_in = torch.cat((dur_in, -dur_in), dim=-1)
                    if canonical_sign is not None:
                        dur_in = _swap_mv_slots(dur_in, canonical_sign, -1)
                    dur_in = dur_in * mv_mask.float()
            else:
                dur_in = None
            if mv_du_real_valid is not None:
                duv_in = mv_du_real_valid.to(device=mv_mask.device, dtype=torch.float32)
                if use_dual and int(duv_in.shape[-1]) == nmv_phys:
                    duv_in = torch.cat((duv_in, duv_in), dim=-1) * mv_mask.float()
            else:
                duv_in = None
            if ckpt_mid and not _state_has_grad(belief_state0):
                h_cv_b, h_mv_b, z_pair, b_pred_dy, b_indep = torch.utils.checkpoint.checkpoint(
                    lambda hc_, hm_, zp_, cf_, mf_, cm_, mm_, s0_=belief_state0, mw_=mv_weight: self.belief_mod.forward_seq(
                        hc_, hm_, zp_, cf_, mf_, cm_, mm_,
                        state0=s0_, mv_weight=mw_, freeze_belief=freeze_belief,
                        cv_value=cv_value, cv_band=cv_band, cv_sample_id=cv_sample_id, cv_frame_id=cv_frame_id,
                        cv_age_steps=cv_age_steps,
                        mv_ach_known=ak_in, mv_du_real=dur_in, mv_du_real_valid=duv_in,
                    )[:5],
                    x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_feat, mv_feat_al, cv_mask, mv_mask, use_reentrant=False,
                )
            else:
                h_cv_b, h_mv_b, z_pair, b_pred_dy, b_indep, _ = self.belief_mod.forward_seq(
                    x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_feat, mv_feat_al, cv_mask, mv_mask,
                    state0=belief_state0, mv_weight=mv_weight, freeze_belief=freeze_belief,
                    cv_value=cv_value, cv_band=cv_band, cv_sample_id=cv_sample_id, cv_frame_id=cv_frame_id,
                    cv_age_steps=cv_age_steps,
                    mv_ach_known=ak_in, mv_du_real=dur_in, mv_du_real_valid=duv_in,
                )
            x = torch.cat((h_cv_b, h_mv_b), dim=2)
            self._last_belief_pred_dy = b_pred_dy if torch.is_grad_enabled() else b_pred_dy.detach()
            self._last_belief_indep_exc = b_indep.detach()
        else:
            self._last_belief_pred_dy = None
            self._last_belief_indep_exc = None
        if use_dual and canonical_sign is not None:
            assert mv_weight is not None
            x, z_pair, mv_mask, mv_weight = _planner_slots(
                canonical_sign, x, ncv, z_pair, mv_mask, mv_weight
            )
        planner_fn = self._seq_planner_fn if self._seq_planner_fn is not None else self.planner
        if ckpt_mid:
            def _run_planner_ckpt(
                hc_: torch.Tensor, hm_: torch.Tensor, zp_: torch.Tensor, cm_: torch.Tensor, mm_: torch.Tensor
            ) -> tuple[torch.Tensor, ...]:
                mu_, ls_, hcv_, hmv_, mus_ = planner_fn(
                    hc_, hm_, zp_, cm_, mm_, mv_weight=mv_weight, dual_mv=dual_b
                )
                return (mu_, ls_, hcv_, hmv_, *mus_)

            plan_out = torch.utils.checkpoint.checkpoint(
                _run_planner_ckpt,
                x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask, use_reentrant=False,
            )
            mu, log_std, h_cv, h_mv = plan_out[0], plan_out[1], plan_out[2], plan_out[3]
            mus = list(plan_out[4:])
        else:
            mu, log_std, h_cv, h_mv, mus = planner_fn(
                x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask, mv_mask,
                mv_weight=mv_weight, dual_mv=dual_b,
            )
        z_pair_out = (
            z_pair[..., :nmv_phys, :] * (cv_mask[..., :, None] * mm_phys[..., None, :])[..., None]
            if dual_b is not None
            else z_pair
        )
        return mu, log_std, h_cv, h_mv, z_pair_out, mus, dy_hat_0

    def forward_step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state: Optional[PolicyStateM3] = None,
        *,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        known_no_dual: bool = False,
        freeze_belief: bool = False,
        cv_value: Optional[torch.Tensor] = None,
        cv_band: Optional[torch.Tensor] = None,
        cv_sample_id: Optional[torch.Tensor] = None,
        cv_frame_id: Optional[torch.Tensor] = None,
        cv_age_steps: Optional[torch.Tensor] = None,
        mv_ach_known: Optional[torch.Tensor] = None,
        mv_du_real: Optional[torch.Tensor] = None,
        mv_du_real_valid: Optional[torch.Tensor] = None,
        cv_sched_delta: Optional[torch.Tensor] = None,
        cv_sched_tau_steps: Optional[torch.Tensor] = None,
        cv_sched_valid: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PolicyStateM3]:
        """Exact O(W) single-step forward -> `(mu, log_std, h_cv, h_mv, z_pair, new_state)`."""
        B, ncv, _ = cv_feat.shape
        nmv_phys = mv_feat.shape[1]
        mm_phys = mv_mask
        state_is_dual = (
            state is not None
            and state.pipe is not None
            and int(state.pipe.mv_ring.shape[1]) == 2 * nmv_phys
        )
        if canonical_sign is not None and dual_mv is None:
            raise ValueError("pass dual_mv alongside canonical_sign")
        if bool(force_dual) or state_is_dual:
            want_dual = True
        elif bool(known_no_dual) or dual_mv is None:
            want_dual = False
        elif bool(dual_mv.any().item()):
            want_dual = True
        else:
            want_dual = (
                state is not None
                and state.slot_sign is not None
                and canonical_sign is not None
                and bool((canonical_sign * state.slot_sign.to(device=canonical_sign.device) < 0).any().item())
            )
        if want_dual:
            if dual_mv is None:
                dual_b = torch.zeros(B, nmv_phys, device=mv_mask.device, dtype=torch.bool)
            else:
                dual_b = dual_mv.to(device=mv_mask.device, dtype=torch.bool) & (mv_mask > 0.5)
            if state is not None and not state_is_dual:
                state = _expand_policy_state_m3_to_dual(
                    state, B, ncv, nmv_phys, slot_sign=state.slot_sign, gru=self.gru
                )
            mv_feat, pairing, mv_mask, mv_weight = expand_dual_mv_inputs(
                mv_feat, pairing, mv_mask, dual_b, pair_is_signed=pair_is_signed
            )
            if canonical_sign is not None:
                mv_feat, pairing, mv_mask, mv_weight = _physical_slots(
                    canonical_sign, mv_feat, pairing, mv_mask, mv_weight
                )
            on_weight: Optional[torch.Tensor] = torch.cat((cv_mask[:, None], mv_weight[:, None]), dim=-1)
            mw_step: Optional[torch.Tensor] = mv_weight[:, None]
        else:
            dual_b = None
            mv_weight = None
            on_weight = None
            mw_step = None
        nmv = mv_feat.shape[1]
        N = ncv + nmv
        x, on, hm_raw = self._embed(cv_feat[:, None], mv_feat[:, None], cv_mask[:, None], mv_mask[:, None])

        if state is None:
            gru_h0 = x.new_zeros(2, B * N, self.d, dtype=torch.float32)
            ms0: Optional[CascadedEMACache] = None
            p0_c: Optional[GaplessPairCache] = None
            pmid_c: Optional[GaplessPairCache] = None
            pipe_c: Optional[PipeRingCache] = None
            gram0: Optional[torch.Tensor] = None
            surp0: Optional[SurpriseCacheM3] = None
            belief0: Optional[BeliefCacheM3] = None
            layer_caches: list[Optional[LayerCacheV3]] = [None] * self.n_layers
            step = 0
        else:
            gru_h0 = state.gru_h
            ms0 = state.ms_ema
            p0_c = state.pair0
            pmid_c = state.pair_mid
            pipe_c = state.pipe
            gram0 = state.gram_ema
            surp0 = state.surprise
            belief0 = state.belief
            layer_caches = list(state.layers)
            step = state.step

        m_bins_flat, pipe_next = self.pipe_mem.encode_bins_step(hm_raw, mv_mask[:, None], pipe_c)

        xg = self.gru_norm(x).reshape(B * N, 1, self.d)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            g_out, gru_hn = self.gru(xg.float(), gru_h0.float())
        g_out = g_out.to(x.dtype).reshape(B, 1, N, self.d)
        ms_delta, ms_next = self.ms_mem.forward_step(x, on, ms0)
        x = x + (self.gru_out(g_out) + ms_delta) * on[..., None]

        z_pair, d_cv, d_mv, p0_next = self.pair_mem0.forward_step(
            x[:, :, :ncv], x[:, :, ncv:], pairing[:, None], cv_mask[:, None], mv_mask[:, None], p0_c,
            mv_weight=mw_step,
        )
        assert d_cv is not None and d_mv is not None
        z_gram, gram_next = self.mv_gram.forward_step(x[:, :, ncv:], mv_mask[:, None], gram0)
        z_pair = self.pair_axial0(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram, mv_weight=mw_step)
        x = x + torch.cat((d_cv, d_mv), dim=2)

        du_slew_can = mv_feat[:, None, :, 8]
        dy_obs_pub = cv_feat[:, None, :, 1]
        d_surp, _, _, surp_next = self.surprise_mod.forward_step(
            x[:, :, :ncv], z_pair, m_bins_flat, du_slew_can, dy_obs_pub, cv_mask[:, None], mv_mask[:, None], surp0,
            mv_weight=mw_step,
        )
        x = torch.cat((x[:, :, :ncv] + d_surp, x[:, :, ncv:]), dim=2)
        if self.schedule_enc is not None:
            sd_st = cv_sched_delta[:, None] if (cv_sched_delta is not None and cv_sched_delta.ndim == 3) else cv_sched_delta
            st_st = cv_sched_tau_steps[:, None] if (cv_sched_tau_steps is not None and cv_sched_tau_steps.ndim == 3) else cv_sched_tau_steps
            sv_st = cv_sched_valid[:, None] if (cv_sched_valid is not None and cv_sched_valid.ndim == 3) else cv_sched_valid
            d_sched = self.schedule_enc(sd_st, st_st, sv_st, cv_mask[:, None], dtype=x.dtype)
            if d_sched is not None:
                x = torch.cat((x[:, :, :ncv] + d_sched, x[:, :, ncv:]), dim=2)

        pair_sym = self._build_pair_sym(pairing[:, None])
        shared_step_meta: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if self._step_compiled_active:
            if self._step_use_cudagraph and x.device.type == "cuda" and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            lc0 = layer_caches[0]
            ptr0 = lc0.ptr if lc0 is not None else 0
            lptr0 = lc0.lag_ptr if lc0 is not None else 0
            W_lag0 = self.lags[-1] + 1
            filled0 = min((lc0.filled if lc0 is not None else 0) + 1, max(self.window, W_lag0))
            if all(
                (lc is None and lc0 is None)
                or (lc is not None and lc0 is not None and lc.ptr == ptr0 and lc.lag_ptr == lptr0 and lc.filled == lc0.filled)
                for lc in layer_caches
            ):
                s_cl = step if step < MAX_ROPE_POS else (step % MAX_ROPE_POS)
                m4 = torch.tensor([s_cl, ptr0, lptr0, filled0], device=x.device, dtype=torch.long)
                shared_step_meta = (m4[0:1], m4[1:2], m4[2:3], m4[3:4])
        new_caches: list[LayerCacheV3] = []
        pmid_next: Optional[GaplessPairCache] = pmid_c
        for li, (blk, lc) in enumerate(zip(self.blocks, layer_caches)):
            if li == self.stage1:
                z_pair = self.pair_refiner0(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None])
                z_pair, _, _, pmid_next = self.pair_mem_mid.forward_step(
                    x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None], pmid_c
                )
                z_pair = self.pair_axial1(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram, mv_weight=mw_step)
                d_pipe = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask[:, None], mv_mask[:, None], mv_weight=mw_step)
                x = torch.cat((x[:, :, :ncv] + d_pipe, x[:, :, ncv:]), dim=2)
            if li == self.stage2 and self.pair_refiner1 is not None and self.pair_axial2 is not None:
                z_pair = self.pair_refiner1(x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_mask[:, None], mv_mask[:, None])
                z_pair = self.pair_axial2(z_pair, cv_mask[:, None], mv_mask[:, None], z_gram=z_gram, mv_weight=mw_step)
                d_pipe2 = self.pipe_mem.inject_cv(z_pair, m_bins_flat, cv_mask[:, None], mv_mask[:, None], mv_weight=mw_step)
                x = torch.cat((x[:, :, :ncv] + d_pipe2, x[:, :, ncv:]), dim=2)
            x, nlc = blk.forward_step(
                x, on, pair_sym, z_pair, ncv, lc, step, z_gram=z_gram, on_weight=on_weight, step_meta=shared_step_meta
            )
            new_caches.append(nlc)

        x = self.final_norm(x) * on[..., None]
        if self.belief_mod is not None:
            mv_feat_al = self._align_mv_feat(mv_feat[:, None], mv_mask[:, None])
            if mv_ach_known is not None:
                ak_st = mv_ach_known.to(device=mv_mask.device, dtype=torch.float32)
                if ak_st.ndim == 2:
                    ak_st = ak_st[:, None]
                if want_dual and int(ak_st.shape[-1]) == nmv_phys:
                    ak_st = torch.cat((ak_st, ak_st), dim=-1) * mv_mask[:, None].float()
            else:
                ak_st = None
            if mv_du_real is not None:
                dur_st = mv_du_real.to(device=mv_mask.device, dtype=torch.float32)
                if dur_st.ndim == 2:
                    dur_st = dur_st[:, None]
                if want_dual and int(dur_st.shape[-1]) == nmv_phys:
                    dur_st = torch.cat((dur_st, -dur_st), dim=-1)
                    if canonical_sign is not None:
                        dur_st = _swap_mv_slots(dur_st, canonical_sign[:, None], -1)
                    dur_st = dur_st * mv_mask[:, None].float()
            else:
                dur_st = None
            if mv_du_real_valid is not None:
                duv_st = mv_du_real_valid.to(device=mv_mask.device, dtype=torch.float32)
                if duv_st.ndim == 2:
                    duv_st = duv_st[:, None]
                if want_dual and int(duv_st.shape[-1]) == nmv_phys:
                    duv_st = torch.cat((duv_st, duv_st), dim=-1) * mv_mask[:, None].float()
            else:
                duv_st = None
            h_cv_b, h_mv_b, z_pair, _, b_indep, belief_next = self.belief_mod.forward_step(
                x[:, :, :ncv], x[:, :, ncv:], z_pair, cv_feat[:, None], mv_feat_al, cv_mask[:, None], mv_mask[:, None],
                belief0, mv_weight=mw_step, freeze_belief=freeze_belief,
                cv_value=(cv_value[:, None] if (cv_value is not None and cv_value.ndim == 2) else cv_value),
                cv_band=(cv_band[:, None] if (cv_band is not None and cv_band.ndim == 2) else cv_band),
                cv_sample_id=(cv_sample_id[:, None] if (cv_sample_id is not None and cv_sample_id.ndim == 2) else cv_sample_id),
                cv_frame_id=(cv_frame_id[:, None] if (cv_frame_id is not None and cv_frame_id.ndim == 2) else cv_frame_id),
                cv_age_steps=(cv_age_steps[:, None] if (cv_age_steps is not None and cv_age_steps.ndim == 2) else cv_age_steps),
                mv_ach_known=ak_st, mv_du_real=dur_st, mv_du_real_valid=duv_st,
            )
            x = torch.cat((h_cv_b, h_mv_b), dim=2)
            self._last_belief_indep_exc = b_indep[:, 0].detach()
        else:
            belief_next = None
            self._last_belief_indep_exc = None
        if want_dual and canonical_sign is not None:
            assert mv_weight is not None
            x, z_pair, mv_mask, mv_weight = _planner_slots(
                canonical_sign, x, ncv, z_pair, mv_mask, mv_weight
            )
        planner_fn = self._step_planner_fn if self._step_planner_fn is not None else self.planner
        mu, log_std, h_cv, h_mv, _ = planner_fn(
            x[:, 0, :ncv], x[:, 0, ncv:], z_pair[:, 0], cv_mask, mv_mask,
            mv_weight=mv_weight, dual_mv=dual_b,
        )
        z_pair_out = (
            z_pair[:, 0, :, :nmv_phys, :] * (cv_mask[..., :, None] * mm_phys[..., None, :])[..., None]
            if dual_b is not None
            else z_pair[:, 0]
        )
        return (
            mu,
            log_std,
            h_cv,
            h_mv,
            z_pair_out,
            PolicyStateM3(
                gru_h=gru_hn,
                ms_ema=ms_next,
                pair0=p0_next,
                pair_mid=pmid_next,
                pipe=pipe_next,
                gram_ema=gram_next,
                surprise=surp_next,
                layers=new_caches,
                step=step + 1,
                slot_sign=(canonical_sign.detach().clone() if (not want_dual and canonical_sign is not None) else None),
                last_on=(on[:, 0].detach().clone() if not want_dual else None),
                belief=belief_next,
            ),
        )

    def config(self) -> dict[str, Any]:
        wp_units = validate_aio_m3_world_pred_units(self, label="AIOM3Net.config")
        cfg: dict[str, Any] = {
            "d": self.d,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_pair": self.d_pair,
            "n_plan_iters": self.n_plan_iters,
            "window": self.window,
            "lags": list(self.lags),
            "lag_bins": [list(b) for b in self.lag_bins],
            "max_lag": self.max_lag,
            "world_pred_units": wp_units,
            "d_mv_in": self.d_mv_in,
            "use_belief": self.use_belief,
        }
        if self.use_belief:
            cfg["d_belief_node"] = self.d_belief_node
            cfg["d_belief_edge"] = self.d_belief_edge
        cfg["slew_coord_version"] = self.slew_coord_version
        snv = validate_aio_m3_surprise_norm_version(self, label="AIOM3Net.config")
        if snv != SURPRISE_NORM_LEGACY_V1:
            cfg["surprise_norm_version"] = snv
        if self.use_schedule:
            cfg["use_schedule"] = True
            cfg["schedule_max_events"] = self.schedule_max_events
        return cfg


# ==============================================================================
# 6. Standalone Zero-Leakage Deployment Controller (`AIOM3Controller`)
# ==============================================================================
class AIOM3Controller:
    """Zero-leakage standalone pure-neural controller wrapper for `AIOM3Net` (zero formulas at deploy)."""

    def __init__(
        self,
        net: AIOM3Net,
        device: Optional[torch.device] = None,
        amp: bool = True,
        *,
        max_batch: Optional[int] = None,
        sync_every: int = 16,
        physical_slots: bool = False,
        track_phys_moments: bool = False,
        phys_fir_lags: int = 1,
        phys_decay: float = 1.0,
        norm_scale_fixed: bool = False,
        norm_mv_scale_fixed: Optional[bool] = None,
        norm_cv_scale_fixed: Optional[bool] = None,
        strict_finite: Optional[bool] = None,
        strict_output_finite: bool = False,
    ) -> None:
        self.net = net
        self.device = device if device is not None else next(net.parameters()).device
        self.amp = bool(amp) and self.device.type == "cuda"
        self.max_batch = max_batch
        self.sync_every = max(0, int(sync_every))
        self.physical_slots = bool(physical_slots)
        self.strict_finite: bool = (self.device.type != "cuda") if strict_finite is None else bool(strict_finite)
        self.strict_output_finite: bool = bool(strict_output_finite)
        self.track_phys_moments = bool(track_phys_moments)
        self.phys_fir_lags = max(1, int(phys_fir_lags))
        self.phys_decay = float(phys_decay)
        self.norm_scale_fixed = bool(norm_scale_fixed)
        self.norm_mv_scale_fixed = bool(norm_scale_fixed) if norm_mv_scale_fixed is None else bool(norm_mv_scale_fixed)
        self.norm_cv_scale_fixed = bool(norm_scale_fixed) if norm_cv_scale_fixed is None else bool(norm_cv_scale_fixed)
        self._state: Optional[PolicyStateM3] = None
        self._states: list[Optional[PolicyStateM3]] = []
        self._phys_moments: Optional[PhysSecondMomentCache] = None
        self._prev_act: Optional[torch.Tensor] = None
        self._step_cnt: int = 0
        self._units: Optional[str] = None
        self._freeze_belief: bool = False
        self._norm_target_acc: Optional[torch.Tensor] = None
        self._norm_prev_span: Optional[torch.Tensor] = None
        self._norm_prev_tol: Optional[torch.Tensor] = None
        self._norm_prev_mv_slew: Optional[torch.Tensor] = None
        self._norm_prev_mv_span: Optional[torch.Tensor] = None
        self._cv_mono_epoch: Optional[torch.Tensor] = None
        self._cv_prev_source: Optional[torch.Tensor] = None
        self._cv_prev_has_ext_frame: Optional[torch.Tensor] = None
        self._cv_prev_ext_frame: Optional[torch.Tensor] = None
        self._mv_mono_epoch: Optional[torch.Tensor] = None
        self._mv_prev_is_norm: Optional[torch.Tensor] = None
        self._mv_prev_has_ext_frame: Optional[torch.Tensor] = None
        self._mv_prev_ext_frame: Optional[torch.Tensor] = None

    def reset(self, spec: PublicSpec) -> None:
        self._state = None
        self._states = []
        self._phys_moments = None
        self._prev_act = None
        self._step_cnt = 0
        self._units = getattr(spec, "units", None)
        self._freeze_belief = False
        self._norm_target_acc = None
        self._norm_prev_span = None
        self._norm_prev_tol = None
        self._norm_prev_mv_slew = None
        self._norm_prev_mv_span = None
        self._cv_mono_epoch = None
        self._cv_prev_source = None
        self._cv_prev_has_ext_frame = None
        self._cv_prev_ext_frame = None
        self._mv_mono_epoch = None
        self._mv_prev_is_norm = None
        self._mv_prev_has_ext_frame = None
        self._mv_prev_ext_frame = None

    def clear_belief(self) -> None:
        """Clear ONLY the online belief state `z` while preserving encoder weights & control interface (#277)."""
        if self._state is not None and self._state.belief is not None:
            self._state.belief = self._state.belief.zeros_like()
        for st in self._states:
            if st is not None and st.belief is not None:
                st.belief = st.belief.zeros_like()

    def freeze_belief(self, flag: bool = True) -> None:
        """Freeze or unfreeze online belief updates while still conditioning planner on existing belief (#277)."""
        self._freeze_belief = bool(flag)

    def get_belief(self) -> Any:
        """Return a deep snapshot of current belief state(s) for counterfactual swap tests (#277)."""
        if self._state is not None:
            return ("single", _snapshot_belief_cache(self._state.belief))
        if self._states:
            return ("chunks", [_snapshot_belief_cache(st.belief) if st is not None else None for st in self._states])
        return ("none", None)

    def set_belief(self, payload: Any) -> None:
        """Inject a previously snapshotted belief state into active controller state(s) (#277)."""
        mode, data = payload
        if mode == "single" and self._state is not None:
            self._state.belief = _snapshot_belief_cache(data, dst_device=self.device)
        elif mode == "chunks" and self._states and isinstance(data, list) and len(data) == len(self._states):
            for st, bc in zip(self._states, data):
                if st is not None:
                    st.belief = _snapshot_belief_cache(bc, dst_device=self.device)

    def get_phys_moments(self) -> Optional[PhysSecondMomentCache]:
        """Return a detached copy of whole-row realized physical second moments (`track_phys_moments=True`, #349)."""
        return self._phys_moments.clone() if self._phys_moments is not None else None

    def clear_phys_moments(self) -> None:
        """Clear whole-row realized physical second moments independently of authority/belief caches (#349)."""
        if self._phys_moments is not None:
            self._phys_moments = self._phys_moments.zeros_like()

    def snapshot_state(self) -> dict[str, Any]:
        """Deep snapshot of full controller recurrent state (for full-history counterfactual swaps)."""
        return {
            "state": snapshot_policy_state_m3(self._state),
            "states": [snapshot_policy_state_m3(st) for st in self._states],
            "phys_moments": self._phys_moments.clone() if self._phys_moments is not None else None,
            "prev_act": self._prev_act.detach().clone() if self._prev_act is not None else None,
            "step_cnt": int(self._step_cnt),
            "units": self._units,
            "freeze_belief": bool(self._freeze_belief),
            "norm_target_acc": self._norm_target_acc.detach().clone() if self._norm_target_acc is not None else None,
            "norm_prev_span": self._norm_prev_span.detach().clone() if self._norm_prev_span is not None else None,
            "norm_prev_tol": self._norm_prev_tol.detach().clone() if self._norm_prev_tol is not None else None,
            "norm_prev_mv_slew": self._norm_prev_mv_slew.detach().clone() if self._norm_prev_mv_slew is not None else None,
            "norm_prev_mv_span": self._norm_prev_mv_span.detach().clone() if self._norm_prev_mv_span is not None else None,
            "cv_mono_epoch": self._cv_mono_epoch.detach().clone() if self._cv_mono_epoch is not None else None,
            "cv_prev_source": self._cv_prev_source.detach().clone() if self._cv_prev_source is not None else None,
            "cv_prev_has_ext_frame": self._cv_prev_has_ext_frame.detach().clone() if self._cv_prev_has_ext_frame is not None else None,
            "cv_prev_ext_frame": self._cv_prev_ext_frame.detach().clone() if self._cv_prev_ext_frame is not None else None,
            "mv_mono_epoch": self._mv_mono_epoch.detach().clone() if self._mv_mono_epoch is not None else None,
            "mv_prev_is_norm": self._mv_prev_is_norm.detach().clone() if self._mv_prev_is_norm is not None else None,
            "mv_prev_has_ext_frame": self._mv_prev_has_ext_frame.detach().clone() if self._mv_prev_has_ext_frame is not None else None,
            "mv_prev_ext_frame": self._mv_prev_ext_frame.detach().clone() if self._mv_prev_ext_frame is not None else None,
        }

    def restore_state(self, snap: Mapping[str, Any]) -> None:
        """Restore a full controller recurrent state snapshot."""
        self._state = snapshot_policy_state_m3(snap.get("state"), dst_device=self.device)
        self._states = [snapshot_policy_state_m3(st, dst_device=self.device) for st in (snap.get("states") or [])]
        pm_snap = snap.get("phys_moments")
        self._phys_moments = pm_snap.clone(dst_device=self.device) if isinstance(pm_snap, PhysSecondMomentCache) else None
        pa = snap.get("prev_act")
        self._prev_act = pa.detach().to(device=self.device).clone() if isinstance(pa, torch.Tensor) else None
        self._step_cnt = int(snap.get("step_cnt", 0))
        self._units = snap.get("units", self._units)
        self._freeze_belief = bool(snap.get("freeze_belief", False))
        for attr, key in (
            ("_norm_target_acc", "norm_target_acc"),
            ("_norm_prev_span", "norm_prev_span"),
            ("_norm_prev_tol", "norm_prev_tol"),
            ("_norm_prev_mv_slew", "norm_prev_mv_slew"),
            ("_norm_prev_mv_span", "norm_prev_mv_span"),
            ("_cv_mono_epoch", "cv_mono_epoch"),
            ("_cv_prev_source", "cv_prev_source"),
            ("_cv_prev_has_ext_frame", "cv_prev_has_ext_frame"),
            ("_cv_prev_ext_frame", "cv_prev_ext_frame"),
            ("_mv_mono_epoch", "mv_mono_epoch"),
            ("_mv_prev_is_norm", "mv_prev_is_norm"),
            ("_mv_prev_has_ext_frame", "mv_prev_has_ext_frame"),
            ("_mv_prev_ext_frame", "mv_prev_ext_frame"),
        ):
            v = snap.get(key)
            setattr(self, attr, v.detach().to(device=self.device).clone() if isinstance(v, torch.Tensor) else None)

    def belief_memory_bytes(self) -> int:
        """Total live byte footprint of the clearable belief state across active units (#277)."""
        if self._state is not None and self._state.belief is not None:
            return self._state.belief.memory_bytes()
        return int(sum(st.belief.memory_bytes() for st in self._states if st is not None and st.belief is not None))

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        ref = obs["cv_value"]
        out_dev = ref.device if isinstance(ref, torch.Tensor) else self.device
        eff_units = self._units
        if eff_units is None and isinstance(obs, Mapping) and obs.get("units") in ("physical", "normalized"):
            eff_units = str(obs["units"])
        use_nom = getattr(self.net, "slew_coord_version", SLEW_COORD_CAPPED_V1) == SLEW_COORD_NOMINAL_V2
        cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, pair_is_signed = encode_public_obs_m2_dual(
            obs, self._prev_act, device=self.device, dtype=torch.float32, units=eff_units,
            mv_dim=self.net.d_mv_in, use_nominal_slew=use_nom,
        )
        if self.strict_finite:
            _unb = cv_f.ndim == 2
            prev_bad = self._prev_act is not None and not bool(torch.isfinite(self._prev_act).all().item())
            check_encoded_obs_finite(
                obs,
                cv_f[None] if _unb else cv_f,
                mv_f[None] if _unb else mv_f,
                pair[None] if _unb else pair,
                cm[None] if _unb else cm,
                mm[None] if _unb else mm,
                s_sign[None] if _unb else s_sign,
                dual_mv[None] if _unb else dual_mv,
                ignore_prev_act_cols=prev_bad,
            )
        has_explicit_meas = obs.get("cv_meas") is not None
        cv_val_obs_t = torch.as_tensor(obs["cv_value"], device=self.device, dtype=torch.float32)
        cv_band_obs_t = torch.as_tensor(obs["cv_band"], device=self.device, dtype=torch.float32).clamp_min(1e-12)
        if has_explicit_meas:
            cv_meas_t = torch.as_tensor(obs["cv_meas"], device=self.device, dtype=torch.float32)
            cv_mband_raw = obs.get("cv_meas_band", obs["cv_band"])
            cv_mband_t = torch.as_tensor(cv_mband_raw, device=self.device, dtype=torch.float32).clamp_min(1e-12)
            cmv_raw = obs.get("cv_meas_valid")
            if cmv_raw is not None:
                cv_exp_mask_t = torch.as_tensor(cmv_raw, device=self.device, dtype=torch.float32) > 0.5
            else:
                cv_exp_mask_t = torch.ones_like(cv_meas_t, dtype=torch.bool)
        else:
            cv_meas_t = None
            cv_mband_t = None
            cv_exp_mask_t = torch.zeros_like(cv_val_obs_t, dtype=torch.bool)
        cv_fid_raw = obs.get("cv_frame_id")
        cv_frame_t: Optional[torch.Tensor] = (
            torch.as_tensor(cv_fid_raw, device=self.device, dtype=torch.long)
            if cv_fid_raw is not None
            else None
        )
        cv_sid_raw = obs.get("cv_sample_id")
        cv_sid_t = (
            torch.as_tensor(cv_sid_raw, device=self.device, dtype=torch.long)
            if cv_sid_raw is not None
            else None
        )
        cv_age_raw = obs.get("cv_age")
        if cv_age_raw is not None:
            age_t = torch.as_tensor(cv_age_raw, device=self.device, dtype=torch.float32)
            dt_raw = obs.get("dt")
            dt_t = (
                torch.as_tensor(dt_raw, device=self.device, dtype=torch.float32)
                if dt_raw is not None
                else torch.ones((), device=self.device, dtype=torch.float32)
            )
            if age_t.ndim == 1:
                age_t = age_t[None]
                dt_t = dt_t.reshape(1)
            dt_b = dt_t
            while dt_b.ndim < age_t.ndim - 1:
                dt_b = dt_b.unsqueeze(-1)
            if dt_b.ndim == age_t.ndim - 1:
                dt_b = dt_b.unsqueeze(-1)
            dt_cv = dt_b.expand_as(age_t).clamp_min(1e-6)
            if self._units is not None:
                u_mode = str(self._units).strip().lower()
                cv_age_t: Optional[torch.Tensor] = age_t if u_mode == "normalized" else (age_t / dt_cv)
            else:
                u_lo_t = torch.as_tensor(obs["mv_lo"], device=self.device, dtype=torch.float32)
                u_hi_t = torch.as_tensor(obs["mv_hi"], device=self.device, dtype=torch.float32)
                b_raw_t = torch.as_tensor(obs["cv_band"], device=self.device, dtype=torch.float32)
                cm_chk = cm[None] if cv_f.ndim == 2 else cm
                mm_chk = mm[None] if cv_f.ndim == 2 else mm
                if u_lo_t.ndim == 1:
                    u_lo_t = u_lo_t[None]
                if u_hi_t.ndim == 1:
                    u_hi_t = u_hi_t[None]
                if b_raw_t.ndim == 1:
                    b_raw_t = b_raw_t[None]
                mv_bad = (((u_lo_t + 1.0).abs() > 1e-3) | ((u_hi_t - 1.0).abs() > 1e-3)) & (mm_chk > 0.5)
                if obs.get("mv_slew_nom") is not None:
                    nom_chk_t = torch.as_tensor(obs["mv_slew_nom"], device=self.device, dtype=torch.float32)
                    if nom_chk_t.ndim == 1:
                        nom_chk_t = nom_chk_t[None]
                    scaled_t = (
                        ((u_hi_t + u_lo_t).abs() <= 1e-5)
                        & (u_hi_t >= -1e-6)
                        & (u_hi_t <= 1.0 + 1e-5)
                        & ((nom_chk_t - 128.0).abs() < 1e-3)
                    )
                    mv_bad = mv_bad & (~scaled_t)
                cv_bad = ((b_raw_t - 1.0).abs() > 1e-3) & (cm_chk > 0.5)
                is_norm_row = (~mv_bad.any(dim=-1)) & (~cv_bad.any(dim=-1))
                cv_age_t = torch.where(is_norm_row.unsqueeze(-1), age_t, age_t / dt_cv)
        else:
            cv_age_t = None
            is_norm_row = None
        mv_ak_raw = obs.get("mv_ach_known")
        if mv_ak_raw is not None:
            mv_ak_t = (torch.as_tensor(mv_ak_raw, device=self.device, dtype=torch.float32) > 0.5).to(torch.float32)
        elif obs.get("mv_achieved") is not None:
            mv_ak_t = torch.ones_like(mm, dtype=torch.float32)
        else:
            mv_ak_t = torch.zeros_like(mm, dtype=torch.float32)
        mv_dur_t: Optional[torch.Tensor] = None
        mv_duv_t: Optional[torch.Tensor] = None
        if obs.get("mv_du_real") is not None:
            mv_dur_t = torch.as_tensor(obs["mv_du_real"], device=self.device, dtype=torch.float32)
            dv_raw = obs.get("mv_du_real_valid")
            mv_duv_t = (
                (torch.as_tensor(dv_raw, device=self.device, dtype=torch.float32) > 0.5).to(torch.float32)
                if dv_raw is not None
                else mv_ak_t
            )
        elif obs.get("mv_achieved") is not None and obs.get("mv_prev_achieved") is not None:
            ach_t = torch.as_tensor(obs["mv_achieved"], device=self.device, dtype=torch.float32)
            pach_t = torch.as_tensor(obs["mv_prev_achieved"], device=self.device, dtype=torch.float32)
            slew_t, denom_ok_t = resolve_mv_unit_slew(
                obs, use_nominal_slew=use_nom, device=self.device, dtype=torch.float32
            )
            pak_raw = obs.get("mv_prev_ach_known")
            if pak_raw is not None:
                pak_t = (torch.as_tensor(pak_raw, device=self.device, dtype=torch.float32) > 0.5).to(torch.float32)
            else:
                pak_t = mv_ak_t
            pak_t = pak_t * denom_ok_t.to(dtype=torch.float32)
            mv_dur_t = torch.where(denom_ok_t, (ach_t - pach_t) / slew_t, torch.zeros_like(ach_t))
            mv_duv_t = pak_t
        cv_sd_t: Optional[torch.Tensor] = None
        cv_st_t: Optional[torch.Tensor] = None
        cv_sv_t: Optional[torch.Tensor] = None
        if (
            self.net.schedule_enc is not None
            and obs.get("cv_sched_delta") is not None
            and obs.get("cv_sched_tau_s") is not None
            and obs.get("cv_sched_valid") is not None
        ):
            cv_sd_t = torch.as_tensor(obs["cv_sched_delta"], device=self.device, dtype=torch.float32)
            cv_st_t = torch.as_tensor(obs["cv_sched_tau_s"], device=self.device, dtype=torch.float32)
            cv_sv_t = torch.as_tensor(obs["cv_sched_valid"], device=self.device, dtype=torch.float32)
            if cv_sd_t.ndim == 2:
                cv_sd_t = cv_sd_t[None]
                cv_st_t = cv_st_t[None]
                cv_sv_t = cv_sv_t[None]
            dt_sched_raw = obs.get("dt")
            dt_sched = (
                torch.as_tensor(dt_sched_raw, device=self.device, dtype=torch.float32)
                if dt_sched_raw is not None
                else torch.ones((cv_sd_t.shape[0],), device=self.device, dtype=torch.float32)
            )
            dt_sched = dt_sched.reshape(-1)
            if dt_sched.numel() == 1 and cv_sd_t.shape[0] > 1:
                dt_sched = dt_sched.expand(cv_sd_t.shape[0])
            dt_sched_b = dt_sched[:, None, None].clamp_min(1e-6)
            cv_st_t = cv_st_t.clamp_min(0.0) / dt_sched_b
            # Band-normalize physical schedule deltas identically to cv_value (supports explicit & auto units)
            sched_band = torch.as_tensor(obs["cv_band"], device=self.device, dtype=torch.float32).clamp_min(1e-12)
            if sched_band.ndim == 1:
                sched_band = sched_band[None]
            if self._units is not None:
                if str(self._units).strip().lower() == "physical":
                    cv_sd_t = cv_sd_t / sched_band[..., None]
            elif is_norm_row is not None:
                cv_sd_t = torch.where(is_norm_row[:, None, None], cv_sd_t, cv_sd_t / sched_band[..., None])
        unbatched = cv_f.ndim == 2
        if unbatched:
            cv_f, mv_f, pair, cm, mm, s_sign, dual_mv = (
                cv_f[None], mv_f[None], pair[None], cm[None], mm[None], s_sign[None], dual_mv[None]
            )
            cv_val_obs_t = cv_val_obs_t[None]
            cv_band_obs_t = cv_band_obs_t[None]
            if cv_meas_t is not None and cv_meas_t.ndim == 1:
                cv_meas_t = cv_meas_t[None]
            if cv_mband_t is not None and cv_mband_t.ndim == 1:
                cv_mband_t = cv_mband_t[None]
            if cv_exp_mask_t.ndim == 1:
                cv_exp_mask_t = cv_exp_mask_t[None]
            if cv_frame_t is not None and cv_frame_t.ndim == 1:
                cv_frame_t = cv_frame_t[None]
            if cv_sid_t is not None:
                cv_sid_t = cv_sid_t[None]
            if cv_age_t is not None and cv_age_t.ndim == 1:
                cv_age_t = cv_age_t[None]
            if mv_ak_t.ndim == 1:
                mv_ak_t = mv_ak_t[None]
            if mv_dur_t is not None and mv_dur_t.ndim == 1:
                mv_dur_t = mv_dur_t[None]
            if mv_duv_t is not None and mv_duv_t.ndim == 1:
                mv_duv_t = mv_duv_t[None]
        B_cv, ncv_cv = int(cm.shape[0]), int(cm.shape[1])
        if cv_exp_mask_t.ndim == 1:
            cv_exp_mask_t = cv_exp_mask_t[:, None].expand(B_cv, ncv_cv)
        elif cv_exp_mask_t.shape != (B_cv, ncv_cv):
            cv_exp_mask_t = cv_exp_mask_t.expand(B_cv, ncv_cv)
        if cv_meas_t is not None and cv_mband_t is not None:
            cv_val_t = torch.where(cv_exp_mask_t, cv_meas_t, cv_val_obs_t)
            cv_band_t = torch.where(cv_exp_mask_t, cv_mband_t, cv_band_obs_t)
        else:
            cv_val_t = cv_val_obs_t
            cv_band_t = cv_band_obs_t

        # Unified, bijection-invariant monotonic per-channel CV coordinate epoch (#313, #356, #367):
        # compare reading source (0=physical cv_value, 1=normalized target-relative cv_value, 2=explicit cv_meas),
        # presence of external cv_frame_id, raw 64-bit external cv_frame_id, and normalized scale/span/tol
        # independently per channel so switching cv_meas on/off or changing external frame numbering can NEVER
        # collide with an internal epoch counter across either fast state or PhysSecondMomentCache.
        cv_tgt_t = torch.as_tensor(obs["cv_target"], device=self.device, dtype=torch.float32)
        if unbatched and cv_tgt_t.ndim == 1:
            cv_tgt_t = cv_tgt_t[None]
        if self._units == "physical":
            is_norm_cv_row = torch.zeros((B_cv,), device=self.device, dtype=torch.bool)
        elif self._units == "normalized":
            is_norm_cv_row = torch.ones((B_cv,), device=self.device, dtype=torch.bool)
        else:
            is_norm_cv_row = (
                ((cv_tgt_t * cm).abs().amax(dim=-1) == 0.0)
                & (((cv_band_obs_t - cm) * cm).abs().amax(dim=-1) < 1e-6)
            )
        is_norm_rel_ch = (~cv_exp_mask_t) & is_norm_cv_row[:, None]
        cur_cv_source = torch.where(
            cv_exp_mask_t,
            torch.full((B_cv, ncv_cv), 2, device=self.device, dtype=torch.long),
            torch.where(
                is_norm_rel_ch,
                torch.ones((B_cv, ncv_cv), device=self.device, dtype=torch.long),
                torch.zeros((B_cv, ncv_cv), device=self.device, dtype=torch.long),
            ),
        )
        has_ext_cv_frame = torch.full(
            (B_cv, ncv_cv),
            cv_frame_t is not None,
            device=self.device,
            dtype=torch.bool,
        )
        if cv_frame_t is not None:
            ext_cv_cur = cv_frame_t
            if ext_cv_cur.ndim == 1:
                ext_cv_cur = ext_cv_cur[:, None].expand(B_cv, ncv_cv)
            elif ext_cv_cur.shape != (B_cv, ncv_cv):
                ext_cv_cur = ext_cv_cur.expand(B_cv, ncv_cv)
        else:
            ext_cv_cur = torch.zeros((B_cv, ncv_cv), device=self.device, dtype=torch.long)

        cm_active = cm > 0.5
        cv_hi_t = torch.as_tensor(obs["cv_hi"], device=self.device, dtype=torch.float32)
        cv_lo_t = torch.as_tensor(obs["cv_lo"], device=self.device, dtype=torch.float32)
        cv_ptgt_t = torch.as_tensor(obs["cv_prev_target"], device=self.device, dtype=torch.float32)
        cv_kn_t = torch.as_tensor(obs["cv_known"], device=self.device, dtype=torch.float32)
        cv_tol_raw = obs.get("cv_tol")
        cv_tol_t = (
            torch.as_tensor(cv_tol_raw, device=self.device, dtype=torch.float32)
            if cv_tol_raw is not None
            else torch.ones_like(cv_val_t)
        )
        if unbatched:
            if cv_hi_t.ndim == 1:
                cv_hi_t = cv_hi_t[None]
            if cv_lo_t.ndim == 1:
                cv_lo_t = cv_lo_t[None]
            if cv_ptgt_t.ndim == 1:
                cv_ptgt_t = cv_ptgt_t[None]
            if cv_kn_t.ndim == 1:
                cv_kn_t = cv_kn_t[None]
            if cv_tol_t.ndim == 1:
                cv_tol_t = cv_tol_t[None]
        cur_span = (cv_hi_t - cv_lo_t) * cm
        cur_tol = cv_tol_t * cm
        d_tgt = (-cv_ptgt_t) * cm

        if self._cv_mono_epoch is None or self._cv_mono_epoch.shape != (B_cv, ncv_cv):
            self._cv_mono_epoch = torch.zeros((B_cv, ncv_cv), device=self.device, dtype=torch.long)
            self._cv_prev_source = cur_cv_source.detach().clone()
            self._cv_prev_has_ext_frame = has_ext_cv_frame.detach().clone()
            self._cv_prev_ext_frame = ext_cv_cur.detach().clone()
            self._norm_target_acc = torch.zeros((B_cv, ncv_cv), device=self.device, dtype=torch.float32)
            self._norm_prev_span = cur_span.detach().clone()
            self._norm_prev_tol = cur_tol.detach().clone()
        else:
            assert (
                self._cv_prev_source is not None
                and self._cv_prev_has_ext_frame is not None
                and self._cv_prev_ext_frame is not None
                and self._norm_target_acc is not None
                and self._norm_prev_span is not None
                and self._norm_prev_tol is not None
            )
            src_chg = cur_cv_source != self._cv_prev_source
            ext_pres_chg = has_ext_cv_frame != self._cv_prev_has_ext_frame
            ext_val_chg = has_ext_cv_frame & self._cv_prev_has_ext_frame & (ext_cv_cur != self._cv_prev_ext_frame)
            same_norm_rel = is_norm_rel_ch & (self._cv_prev_source == 1)
            sp_max = torch.maximum(cur_span.abs(), self._norm_prev_span.abs()).clamp_min(1e-6)
            sp_chg = (cur_span - self._norm_prev_span).abs() > 1e-4 * sp_max
            tl_max = torch.maximum(cur_tol.abs(), self._norm_prev_tol.abs()).clamp_min(1e-6)
            tl_chg = (cur_tol - self._norm_prev_tol).abs() > 1e-4 * tl_max
            bad_dt = ~torch.isfinite(d_tgt)
            norm_scale_chg = same_norm_rel & (sp_chg | tl_chg | bad_dt)
            cv_ch_sw = (src_chg | ext_pres_chg | ext_val_chg | norm_scale_chg) & cm_active
            self._cv_mono_epoch = self._cv_mono_epoch + cv_ch_sw.long()
            reanchor_norm = (~same_norm_rel) | cv_ch_sw
            self._norm_target_acc = torch.where(
                reanchor_norm,
                torch.zeros_like(self._norm_target_acc),
                self._norm_target_acc + torch.where(torch.isfinite(d_tgt), d_tgt, torch.zeros_like(d_tgt)),
            )
            self._norm_prev_span = cur_span.detach().clone()
            self._norm_prev_tol = cur_tol.detach().clone()
            self._cv_prev_source = cur_cv_source.detach().clone()
            self._cv_prev_has_ext_frame = has_ext_cv_frame.detach().clone()
            self._cv_prev_ext_frame = ext_cv_cur.detach().clone()

        if bool(is_norm_rel_ch.any().item()):
            norm_aligned_cv = (
                torch.where(cv_kn_t > 0.5, cv_val_obs_t + self._norm_target_acc, torch.zeros_like(cv_val_obs_t)) * cm
            )
            cv_val_t = torch.where(is_norm_rel_ch, norm_aligned_cv, cv_val_t)
        cv_frame_t = self._cv_mono_epoch
        mv_ak_t = mv_ak_t.reshape_as(mm) * mm.float()
        if mv_dur_t is not None and mv_duv_t is not None:
            mv_duv_t = mv_duv_t.reshape_as(mm) * mv_ak_t
            mv_dur_t = (mv_dur_t.reshape_as(mm) * s_sign.to(device=self.device, dtype=torch.float32)) * mv_duv_t
        B, ncv = int(cv_f.shape[0]), int(cv_f.shape[1])
        if self.max_batch is not None:
            eff_max_b = max(1, int(self.max_batch))
        elif self.device.type == "cuda":
            eff_max_b = 16 if ncv >= 40 else (32 if ncv >= 20 else 64)
        else:
            eff_max_b = B

        next_state = self._state
        next_states = self._states
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            if B <= eff_max_b:
                mu, _, _, _, _, next_state = self.net.forward_step(
                    cv_f, mv_f, pair, cm, mm, self._state,
                    dual_mv=dual_mv, pair_is_signed=pair_is_signed,
                    canonical_sign=s_sign, force_dual=self.physical_slots,
                    freeze_belief=self._freeze_belief,
                    cv_value=cv_val_t, cv_band=cv_band_t, cv_sample_id=cv_sid_t, cv_frame_id=cv_frame_t,
                    cv_age_steps=cv_age_t,
                    mv_ach_known=mv_ak_t, mv_du_real=mv_dur_t, mv_du_real_valid=mv_duv_t,
                    cv_sched_delta=cv_sd_t, cv_sched_tau_steps=cv_st_t, cv_sched_valid=cv_sv_t,
                )
            else:
                n_chunks = (B + eff_max_b - 1) // eff_max_b
                cur_states = self._states if len(self._states) == n_chunks else [None] * n_chunks
                next_states = [None] * n_chunks
                mus = []
                for ci in range(n_chunks):
                    b0 = ci * eff_max_b
                    b1 = min(b0 + eff_max_b, B)
                    mu_c, _, _, _, _, st_c = self.net.forward_step(
                        cv_f[b0:b1], mv_f[b0:b1], pair[b0:b1], cm[b0:b1], mm[b0:b1], cur_states[ci],
                        dual_mv=dual_mv[b0:b1], pair_is_signed=pair_is_signed,
                        canonical_sign=s_sign[b0:b1], force_dual=self.physical_slots,
                        freeze_belief=self._freeze_belief,
                        cv_value=cv_val_t[b0:b1], cv_band=cv_band_t[b0:b1],
                        cv_sample_id=(cv_sid_t[b0:b1] if cv_sid_t is not None else None),
                        cv_frame_id=(cv_frame_t[b0:b1] if cv_frame_t is not None else None),
                        cv_age_steps=(cv_age_t[b0:b1] if cv_age_t is not None else None),
                        mv_ach_known=mv_ak_t[b0:b1],
                        mv_du_real=(mv_dur_t[b0:b1] if mv_dur_t is not None else None),
                        mv_du_real_valid=(mv_duv_t[b0:b1] if mv_duv_t is not None else None),
                        cv_sched_delta=(cv_sd_t[b0:b1] if cv_sd_t is not None else None),
                        cv_sched_tau_steps=(cv_st_t[b0:b1] if cv_st_t is not None else None),
                        cv_sched_valid=(cv_sv_t[b0:b1] if cv_sv_t is not None else None),
                    )
                    next_states[ci] = st_c
                    mus.append(mu_c)
                mu = torch.cat(mus, dim=0)

        a_can = torch.tanh(mu.float()) * mm
        a_pub = a_can * s_sign
        if self.strict_output_finite and not bool(torch.isfinite(a_pub).all().item()):
            raise NonFiniteObservationError(
                "Blocked non-finite controller output before committing session state or sending to actuator",
                offending_fields=("controller_output",),
            )
        if B <= eff_max_b:
            self._state = next_state
        else:
            self._states = next_states

        if self.track_phys_moments:
            B_pm, ncv_pm = int(cm.shape[0]), int(cm.shape[1])
            nmv_pm = int(mm.shape[1])
            if (
                self._phys_moments is None
                or int(self._phys_moments.B_xy.shape[0]) != B_pm
                or int(self._phys_moments.B_xy.shape[1]) != ncv_pm
                or int(self._phys_moments.fir_ring.shape[2]) != nmv_pm
            ):
                self._phys_moments = init_phys_second_moment_cache(
                    B_pm,
                    ncv_pm,
                    nmv_pm,
                    fir_lags=self.phys_fir_lags,
                    decay=self.phys_decay,
                    device=self.device,
                )
            # Fixed physical/public realized displacement in native FP64 with exact TwoSum subtraction bound (#362)
            # (NEVER multiplied by `1 - |mv_sat|` or `mv_confirmed`!)
            if obs.get("mv_achieved") is not None and obs.get("mv_prev_achieved") is not None:
                ach_pm = torch.as_tensor(obs["mv_achieved"], device=self.device, dtype=torch.float64)
                pach_pm = torch.as_tensor(obs["mv_prev_achieved"], device=self.device, dtype=torch.float64)
                if unbatched and ach_pm.ndim == 1:
                    ach_pm, pach_pm = ach_pm[None], pach_pm[None]
                dx_pm, r_dx_pm = _sub_fp64_with_err(ach_pm, pach_pm)
                ak_pm = mv_ak_t > 0.5
                pak_raw_pm = obs.get("mv_prev_ach_known")
                if pak_raw_pm is not None:
                    pak_pm = torch.as_tensor(pak_raw_pm, device=self.device, dtype=torch.float32) > 0.5
                    if unbatched and pak_pm.ndim == 1:
                        pak_pm = pak_pm[None]
                else:
                    pak_pm = ak_pm
                dxv_pm = (ak_pm & pak_pm).to(dtype=torch.float32)
            else:
                dx_pm = torch.zeros((B_pm, nmv_pm), device=self.device, dtype=torch.float64)
                r_dx_pm = torch.zeros_like(dx_pm)
                dxv_pm = torch.zeros((B_pm, nmv_pm), device=self.device, dtype=torch.float32)
            ck_pm = torch.as_tensor(obs["cv_known"], device=self.device, dtype=torch.float32)
            if unbatched and ck_pm.ndim == 1:
                ck_pm = ck_pm[None]
            age_pm = cv_age_t if cv_age_t is not None else torch.zeros_like(ck_pm)

            # Per-unit MV coordinate frame tracking (#352): honor explicit `mv_frame_id` in all modes,
            # and in normalized streams bump per-unit MV frame whenever normalized MV scale/span shifts
            # (never assuming two consecutive nominal slew ratios preserve identical physical units).
            mv_fid_raw = obs.get("mv_frame_id")
            mv_frame_pm: Optional[torch.Tensor] = (
                torch.as_tensor(mv_fid_raw, device=self.device, dtype=torch.long)
                if mv_fid_raw is not None
                else None
            )
            if mv_frame_pm is not None and unbatched and mv_frame_pm.ndim == 1:
                mv_frame_pm = mv_frame_pm[None]

            if self._units == "physical":
                is_norm_mv = torch.zeros((B_pm,), device=self.device, dtype=torch.bool)
            elif self._units == "normalized":
                is_norm_mv = torch.ones((B_pm,), device=self.device, dtype=torch.bool)
            elif is_norm_row is not None:
                is_norm_mv = is_norm_row.to(device=self.device, dtype=torch.bool).reshape(B_pm)
            else:
                mv_lo_chk = torch.as_tensor(obs["mv_lo"], device=self.device, dtype=torch.float32)
                mv_hi_chk = torch.as_tensor(obs["mv_hi"], device=self.device, dtype=torch.float32)
                b_chk = torch.as_tensor(obs["cv_band"], device=self.device, dtype=torch.float32)
                if unbatched and mv_lo_chk.ndim == 1:
                    mv_lo_chk, mv_hi_chk = mv_lo_chk[None], mv_hi_chk[None]
                if unbatched and b_chk.ndim == 1:
                    b_chk = b_chk[None]
                mv_bad_pm = (((mv_lo_chk + 1.0).abs() > 1e-3) | ((mv_hi_chk - 1.0).abs() > 1e-3)) & (mm > 0.5)
                cv_bad_pm = ((b_chk - 1.0).abs() > 1e-3) & (cm > 0.5)
                is_norm_mv = (~mv_bad_pm.any(dim=-1)) & (~cv_bad_pm.any(dim=-1))

            # Unified, bijection-invariant monotonic per-channel MV coordinate epoch (#352, #356, #367):
            # compare is_norm_mv, presence of external mv_frame_id, raw 64-bit external mv_frame_id,
            # and normalized MV span/slew shifts independently per channel.
            mv_lo_pm = torch.as_tensor(obs["mv_lo"], device=self.device, dtype=torch.float64)
            mv_hi_pm = torch.as_tensor(obs["mv_hi"], device=self.device, dtype=torch.float64)
            mv_slew_raw = obs.get("mv_slew_nom") if obs.get("mv_slew_nom") is not None else obs["mv_slew"]
            mv_slew_pm = torch.as_tensor(mv_slew_raw, device=self.device, dtype=torch.float64)
            if unbatched and mv_lo_pm.ndim == 1:
                mv_lo_pm, mv_hi_pm, mv_slew_pm = mv_lo_pm[None], mv_hi_pm[None], mv_slew_pm[None]
            cur_mv_span = (mv_hi_pm - mv_lo_pm) * mm.to(dtype=torch.float64)
            cur_mv_slew = mv_slew_pm * mm.to(dtype=torch.float64)
            cur_mv_is_norm = is_norm_mv[:, None].expand(B_pm, nmv_pm)
            has_ext_mv_frame = torch.full((B_pm, nmv_pm), mv_frame_pm is not None, device=self.device, dtype=torch.bool)
            if mv_frame_pm is not None:
                ext_mv_cur = mv_frame_pm
                if ext_mv_cur.ndim == 1:
                    ext_mv_cur = ext_mv_cur[:, None].expand(B_pm, nmv_pm)
                elif ext_mv_cur.shape != (B_pm, nmv_pm):
                    ext_mv_cur = ext_mv_cur.expand(B_pm, nmv_pm)
            else:
                ext_mv_cur = torch.zeros((B_pm, nmv_pm), device=self.device, dtype=torch.long)

            if self._mv_mono_epoch is None or self._mv_mono_epoch.shape != (B_pm, nmv_pm):
                self._mv_mono_epoch = torch.zeros((B_pm, nmv_pm), device=self.device, dtype=torch.long)
                self._mv_prev_is_norm = cur_mv_is_norm.detach().clone()
                self._mv_prev_has_ext_frame = has_ext_mv_frame.detach().clone()
                self._mv_prev_ext_frame = ext_mv_cur.detach().clone()
                self._norm_prev_mv_slew = cur_mv_slew.detach().clone()
                self._norm_prev_mv_span = cur_mv_span.detach().clone()
            else:
                assert (
                    self._mv_prev_is_norm is not None
                    and self._mv_prev_has_ext_frame is not None
                    and self._mv_prev_ext_frame is not None
                    and self._norm_prev_mv_slew is not None
                    and self._norm_prev_mv_span is not None
                )
                mv_mode_chg = cur_mv_is_norm != self._mv_prev_is_norm
                mv_ext_pres_chg = has_ext_mv_frame != self._mv_prev_has_ext_frame
                mv_ext_val_chg = (
                    has_ext_mv_frame & self._mv_prev_has_ext_frame & (ext_mv_cur != self._mv_prev_ext_frame)
                )
                same_mv_norm = cur_mv_is_norm & self._mv_prev_is_norm
                sl_max = torch.maximum(cur_mv_slew.abs(), self._norm_prev_mv_slew.abs()).clamp_min(1e-9)
                sl_chg = (cur_mv_slew - self._norm_prev_mv_slew).abs() > 1e-4 * sl_max
                sp_max = torch.maximum(cur_mv_span.abs(), self._norm_prev_mv_span.abs()).clamp_min(1e-9)
                sp_chg = (cur_mv_span - self._norm_prev_mv_span).abs() > 1e-4 * sp_max
                bad_mv = (~torch.isfinite(cur_mv_slew)) | (~torch.isfinite(cur_mv_span))
                mv_scale_chg = same_mv_norm & (sl_chg | sp_chg | bad_mv)
                mv_ch_sw = (mv_mode_chg | mv_ext_pres_chg | mv_ext_val_chg | mv_scale_chg) & (mm > 0.5)
                self._mv_mono_epoch = self._mv_mono_epoch + mv_ch_sw.long()
                self._mv_prev_is_norm = cur_mv_is_norm.detach().clone()
                self._mv_prev_has_ext_frame = has_ext_mv_frame.detach().clone()
                self._mv_prev_ext_frame = ext_mv_cur.detach().clone()
                self._norm_prev_mv_slew = cur_mv_slew.detach().clone()
                self._norm_prev_mv_span = cur_mv_span.detach().clone()
            mv_frame_pm = self._mv_mono_epoch

            dt_raw_pm = obs.get("dt")
            dt_pm: Optional[torch.Tensor] = (
                torch.as_tensor(dt_raw_pm, device=self.device, dtype=torch.float64)
                if dt_raw_pm is not None
                else None
            )
            br_raw_pm = obs.get("phys_boundary_reset")
            if br_raw_pm is None:
                br_raw_pm = obs.get("delay_reset")
            br_pm: Optional[torch.Tensor] = (
                torch.as_tensor(br_raw_pm, device=self.device)
                if br_raw_pm is not None
                else None
            )

            # Independent per-side MV & CV coordinate certification (#356):
            # joint I/O certification requires BOTH MV and CV to be certified via physical units,
            # explicit fixed-scale pledge, or explicit pre-normalization frame IDs.
            has_all_fixed = bool(obs.get("norm_scale_fixed", False))
            has_mv_fixed = bool(self.norm_mv_scale_fixed) or has_all_fixed or bool(obs.get("norm_mv_scale_fixed", False))
            has_cv_fixed = bool(self.norm_cv_scale_fixed) or has_all_fixed or bool(obs.get("norm_cv_scale_fixed", False))
            has_stamped_mv = mv_fid_raw is not None
            has_stamped_cv = cv_fid_raw is not None
            mv_cert_pm = (~is_norm_mv) | has_mv_fixed | has_stamped_mv
            cv_cert_pm = (~is_norm_mv) | has_cv_fixed | has_stamped_cv
            coord_cert_pm = mv_cert_pm & cv_cert_pm

            # Native FP64 CV evidence path decoupled from the neural network's FP32 input cast (#362, #367):
            # - Channels with explicit `cv_meas` (or physical `cv_value`): read raw measurements directly in FP64.
            # - Channels on target-relative `units="normalized"` without `cv_meas`: keep local target-relative
            #   readings `cv_value` in FP64 and pass single-step `y_target_step = -cv_prev_target` in FP64
            #   for compensated local 3-sum differencing (zero FP32 origin addition or long-run drift).
            cm_pm64 = cm.to(device=self.device, dtype=torch.float64)
            y_obs_pm = torch.as_tensor(obs["cv_value"], device=self.device, dtype=torch.float64)
            if unbatched and y_obs_pm.ndim == 1:
                y_obs_pm = y_obs_pm[None]
            if has_explicit_meas:
                y_meas_pm = torch.as_tensor(obs["cv_meas"], device=self.device, dtype=torch.float64)
                if unbatched and y_meas_pm.ndim == 1:
                    y_meas_pm = y_meas_pm[None]
                y_pm = torch.where(cv_exp_mask_t, y_meas_pm, y_obs_pm)
            else:
                y_pm = y_obs_pm
            if bool(is_norm_rel_ch.any().item()) and obs.get("cv_prev_target") is not None:
                ptgt_pm = torch.as_tensor(obs["cv_prev_target"], device=self.device, dtype=torch.float64)
                if unbatched and ptgt_pm.ndim == 1:
                    ptgt_pm = ptgt_pm[None]
                y_tgt_step_pm: Optional[torch.Tensor] = torch.where(
                    is_norm_rel_ch,
                    (-ptgt_pm) * cm_pm64,
                    torch.zeros_like(y_pm),
                )
            else:
                y_tgt_step_pm = None

            self._phys_moments = update_phys_second_moment_step(
                self._phys_moments,
                dx_real=dx_pm,
                dx_valid=dxv_pm,
                mv_mask=mm,
                y_meas=y_pm,
                cv_known=ck_pm,
                cv_age_steps=age_pm,
                cv_mask=cm,
                y_target_step=y_tgt_step_pm,
                r_dx_in=r_dx_pm,
                cv_frame_id=cv_frame_t,
                mv_frame_id=mv_frame_pm,
                dt_s=dt_pm,
                boundary_reset=br_pm,
                coord_certified=coord_cert_pm,
                mv_coord_certified=mv_cert_pm,
                cv_coord_certified=cv_cert_pm,
                freeze=self._freeze_belief,
            )

        self._step_cnt += 1
        if self.device.type == "cuda" and self.sync_every > 0 and (self._step_cnt % self.sync_every == 0):
            torch.cuda.synchronize(self.device)
        res = a_pub[0] if unbatched else a_pub
        self._prev_act = res.detach().clone()
        return res.to(out_dev) if res.device != out_dev else res.clone()


def save_aio_m3_ckpt(
    path: str,
    policy: AIOM3Net,
    aux: Optional[AuxWorldHeadsM2] = None,
    *,
    policy_ema: Optional[AIOM3Net] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    meta: Optional[dict[str, Any]] = None,
    resume_state: Optional[dict[str, Any]] = None,
) -> None:
    pol_units = validate_aio_m3_world_pred_units(policy, label="save_aio_m3_ckpt(policy)")
    pol_snv = validate_aio_m3_surprise_norm_version(policy, label="save_aio_m3_ckpt(policy)")
    if policy_ema is not None:
        ema_units = validate_aio_m3_world_pred_units(policy_ema, label="save_aio_m3_ckpt(policy_ema)")
        if ema_units != pol_units:
            raise ValueError(
                f"save_aio_m3_ckpt: policy world_pred_units ({pol_units!r}) != "
                f"policy_ema world_pred_units ({ema_units!r})"
            )
        ema_snv = validate_aio_m3_surprise_norm_version(policy_ema, label="save_aio_m3_ckpt(policy_ema)")
        if ema_snv != pol_snv:
            raise ValueError(
                f"save_aio_m3_ckpt: policy surprise_norm_version ({pol_snv!r}) != "
                f"policy_ema surprise_norm_version ({ema_snv!r})"
            )
    payload: dict[str, Any] = {
        "arch": "aio_m3_omnifound",
        "policy_cfg": policy.config(),
        "policy": _clean_state_dict_m2(policy.state_dict()),
        "meta": meta or {},
    }
    if policy_ema is not None:
        payload["policy_ema"] = _clean_state_dict_m2(policy_ema.state_dict())
    if aux is not None:
        payload["aux"] = _clean_state_dict_m2(aux.state_dict())
    if opt is not None:
        payload["opt"] = opt.state_dict()
    if resume_state is not None:
        payload["resume_state"] = resume_state
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_aio_m3_policy(
    path: str,
    device: torch.device | str = "cpu",
    *,
    use_ema: bool = False,
) -> tuple[AIOM3Net, dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = resolve_aio_m3_policy_cfg(ck["policy_cfg"], from_checkpoint=True, ckpt_arch=ck.get("arch"))
    net = AIOM3Net(**cfg).to(device)
    sd_raw = ck["policy_ema"] if (use_ema and ck.get("policy_ema") is not None) else ck["policy"]
    net.load_state_dict(_clean_state_dict_m2(sd_raw), strict=True)
    validate_aio_m3_world_pred_units(net, label="load_aio_m3_policy")
    net.eval()
    return net, ck


__all__ = [
    "AIOM3Controller",
    "AIOM3Net",
    "BELIEF_MAX_DELAY",
    "BELIEF_RING_H",
    "BeliefCacheM3",
    "CausalSurpriseModuleM3",
    "DeployableWorldHeadM3",
    "M3_POLICY_CFG_VERSION",
    "OnlineBeliefModuleM3",
    "PhysSecondMomentCache",
    "PolicyStateM3",
    "SLEW_COORD_CAPPED_V1",
    "SLEW_COORD_NOMINAL_V2",
    "SURPRISE_NORM_LEGACY_V1",
    "SURPRISE_NORM_V2",
    "ScaleAwareLatentMPCPlannerM3",
    "ScheduleEncoderM3",
    "SurpriseCacheM3",
    "VALID_SLEW_COORD_VERSIONS",
    "VALID_SURPRISE_NORM_VERSIONS",
    "VALID_WORLD_PRED_UNITS",
    "WORLD_PRED_UNITS_BAND",
    "WORLD_PRED_UNITS_TOL",
    "clone_expand_policy_state_m3",
    "evaluate_budget_cache_interval",
    "evaluate_cache_directional_interval",
    "evaluate_directional_certificate",
    "evaluate_exact_rows_directional_interval",
    "evaluate_rescaled_cache_interval",
    "evaluate_scalar_directional_interval",
    "init_phys_second_moment_cache",
    "load_aio_m3_policy",
    "migrate_aio_m3_surprise_norm_to_v2",
    "migrate_aio_m3_world_pred_to_band",
    "propose_budget_witness_candidates",
    "propose_optimal_witness_scale",
    "resolve_aio_m3_policy_cfg",
    "save_aio_m3_ckpt",
    "snapshot_policy_state_m3",
    "transform_phys_second_moments",
    "update_phys_second_moment_step",
    "validate_aio_m3_surprise_norm_version",
    "validate_aio_m3_world_pred_units",
]
