"""AIO Universal APC Field Online Self-Adaptation & Lab Flywheel Engine.

Implements the complete post-deployment lifecycle of a pure-neural Universal Pretrained APC:
  - Tier 0 (Plug-and-Play): Standalone `AIOM2Controller` deploys zero-shot with zero modeling,
    zero step-test, zero DMC/MPC formulas.
  - Tier 1 (Safe On-Site Online Self-Adaptation): `FieldLoRALinear` + `PublicWorldTTTHead` +
    `OnlineFieldLearner` adapt a lightweight (<2% params, <2 MB) pure-neural site adapter directly
    from live public plant telemetry `(obs_t, a_t)` with ZERO Oracle, ZERO simulator, and ZERO
    hardcoded control formulas, protected by trust-region KL anchoring and atomic rollback.
    After adaptation, `merge_field_lora` losslessly folds the adapter back into standard `nn.Linear`
    weights for 0.0 ms inference overhead.
  - Tier 2 (Lab Hard-Scenario Ingestion & Sim-Flywheel): `flywheel_finetune` ingests newly modeled
    H-Flash environments / field digital twins into the Universal Foundation Model using balanced
    anchor replay (`50%` new scenario + `50%` universal anchor) + frozen foundation KL anchoring
    so global universal performance never suffers catastrophic forgetting.
"""
from __future__ import annotations

import bisect
import copy
import hashlib
import io
import json
import math
import os
import struct
import threading
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aio.dense_apc import _to_tensor, symlog
from aio.m2_net import (
    AIOM2Controller,
    AIOM2Net,
    AuxWorldHeadsM2,
    CF_M2,
    MF_M2,
    encode_public_obs_m2,
)
from hflash.protocol.obs import Obs


# ==============================================================================
# 1. Pure-Neural Zero-Init Losslessly-Mergeable Site Adapter (`FieldLoRALinear`)
# ==============================================================================
class FieldLoRALinear(nn.Module):
    """Low-rank pure-neural residual adapter wrapping a frozen `nn.Linear`.

    - Zero-initialized `lora_b` -> bit-exact `0.0` delta prior to field adaptation.
    - 100% pure neural linear algebra (zero formulas, passes `_contains_forbidden_ref` cleanly).
    - Losslessly mergeable into a standard `nn.Linear` via `to_merged_linear()`.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"FieldLoRALinear expects nn.Linear, got {type(base).__name__}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        in_f = int(base.in_features)
        out_f = int(base.out_features)
        self.rank = max(1, min(int(rank), in_f, out_f))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(self.rank, in_f, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(out_f, self.rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)

    def reset_adapter(self) -> None:
        with torch.no_grad():
            self.lora_b.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + delta * self.scaling

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        dw = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
        merged.weight.copy_((self.base.weight.float() + dw).to(self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


_PLANNER_AND_MEMORY_PREFIXES: tuple[str, ...] = (
    "planner.",
    "pair_mem0.",
    "pair_mem_mid.",
    "pipe_mem.",
    "ms_mem.",
    "pair_refiner0.",
    "pair_refiner1.",
    "gru_out",
)


def _match_lora_scope(name: str, scope: str) -> bool:
    if scope == "all_linear":
        return True
    if scope == "planner_only":
        return name.startswith("planner.")
    if scope == "planner_and_memory":
        return name.startswith(_PLANNER_AND_MEMORY_PREFIXES)
    raise ValueError(f"Unknown FieldLoRA scope: {scope!r}")


def attach_field_lora(
    net: AIOM2Net,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    scope: str = "planner_and_memory",
) -> list[str]:
    """Freeze base foundation weights and wrap target `nn.Linear` modules with `FieldLoRALinear`."""
    for p in net.parameters():
        p.requires_grad_(False)

    attached: list[str] = []
    # Collect first so mutating submodules during traversal is safe
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in net.named_modules():
        if isinstance(mod, FieldLoRALinear):
            mod.lora_a.requires_grad_(True)
            mod.lora_b.requires_grad_(True)
            attached.append(full_name)
            continue
        if isinstance(mod, nn.Linear) and _match_lora_scope(full_name, scope):
            if "." in full_name:
                parent_name, attr = full_name.rsplit(".", 1)
                parent = net.get_submodule(parent_name)
            else:
                parent, attr = net, full_name
            if not isinstance(parent, FieldLoRALinear):
                targets.append((parent, attr, full_name, mod))

    for parent, attr, full_name, lin in targets:
        wrapped = FieldLoRALinear(lin, rank=rank, alpha=alpha)
        setattr(parent, attr, wrapped)
        attached.append(full_name)
    return attached


def field_lora_parameters(net: nn.Module, *, prefix: Optional[str] = None) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for name, mod in net.named_modules():
        if isinstance(mod, FieldLoRALinear):
            if prefix is None or name.startswith(prefix):
                params.append(mod.lora_a)
                params.append(mod.lora_b)
    return params


def extract_field_lora_state(net: nn.Module) -> dict[str, torch.Tensor]:
    """Extract compact portable site-adapter state dict (typically <2 MB for 50M foundation)."""
    state: dict[str, torch.Tensor] = {}
    for name, mod in net.named_modules():
        if isinstance(mod, FieldLoRALinear):
            state[f"{name}.lora_a"] = mod.lora_a.detach().cpu().clone()
            state[f"{name}.lora_b"] = mod.lora_b.detach().cpu().clone()
    return state


@torch.no_grad()
def load_field_lora_state(net: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    for name, mod in net.named_modules():
        if isinstance(mod, FieldLoRALinear):
            ka, kb = f"{name}.lora_a", f"{name}.lora_b"
            if ka in state:
                mod.lora_a.copy_(state[ka].to(device=mod.lora_a.device, dtype=mod.lora_a.dtype))
            if kb in state:
                mod.lora_b.copy_(state[kb].to(device=mod.lora_b.device, dtype=mod.lora_b.dtype))


@torch.no_grad()
def reset_field_lora(net: nn.Module) -> None:
    for mod in net.modules():
        if isinstance(mod, FieldLoRALinear):
            mod.reset_adapter()


@torch.no_grad()
def merge_field_lora(net: AIOM2Net, *, inplace: bool = False) -> AIOM2Net:
    """Losslessly fold every `FieldLoRALinear` back into a standard `nn.Linear` (0.0ms deploy overhead)."""
    out_net = net if inplace else copy.deepcopy(net)
    targets: list[tuple[nn.Module, str, FieldLoRALinear]] = []
    for full_name, mod in out_net.named_modules():
        if isinstance(mod, FieldLoRALinear):
            if "." in full_name:
                parent_name, attr = full_name.rsplit(".", 1)
                parent = out_net.get_submodule(parent_name)
            else:
                parent, attr = out_net, full_name
            targets.append((parent, attr, mod))
    for parent, attr, lora_mod in targets:
        setattr(parent, attr, lora_mod.to_merged_linear())
    return out_net


# ==============================================================================
# 2. 100% Public Zero-Oracle Industrial Control Cost
# ==============================================================================
def public_step_cost(
    obs: Mapping[str, Any],
    act_pub: torch.Tensor,
    *,
    zone_weight: float = 10.0,
    move_weight: float = 0.04,
    zone_weight_source: Optional[str] = None,
) -> torch.Tensor:
    """Compute unit- & offset-invariant industrial control cost strictly from public `Obs` + `act_pub`.

    Requires ZERO Oracle, ZERO simulator state, and ZERO privileged plant knowledge:
      - Tracked CVs: smooth Huber tracking error `|y - tgt| / tol` weighted by `cv_priority`.
      - Zone CVs: `zone_weight` soft linear + quadratic penalty on zone violation outside `[lo, hi]`,
        weighted by independent `cv_zone_weight` when provided (e.g. `hflash.observe()` or explicit
        external-site zone weights). When `cv_zone_weight` is absent, falls back to `cv_priority`
        unless `zone_weight_source='hflash_tracking_only'` is explicitly certified (never coerces
        external-site explicit zeros to 1).
      - MVs: mild `move_weight * mean(act_pub^2)` actuator smoothness penalty.
    Returns `(B,)` float32 tensor (or scalar tensor if unbatched).
    """
    ref = obs["cv_value"]
    dev = ref.device if isinstance(ref, torch.Tensor) else act_pub.device
    g = lambda k: _to_tensor(obs[k], dev, torch.float32)  # noqa: E731

    y = g("cv_value")
    tgt = g("cv_target")
    lo = g("cv_lo")
    hi = g("cv_hi")
    band = g("cv_band").clamp_min(1e-12)
    tol = (_to_tensor(obs["cv_tol"], dev, torch.float32) if "cv_tol" in obs else band).clamp_min(1e-12)
    cm = g("cv_mask")
    is_trk = g("cv_is_tracked")
    is_zon = g("cv_is_zone")
    is_dv = _to_tensor(obs["cv_is_dv"], dev, torch.float32) if "cv_is_dv" in obs else torch.zeros_like(cm)
    known = (g("cv_known") > 0.5).float()
    prio = g("cv_priority").clamp_min(0.0)
    if "cv_zone_weight" in obs and obs["cv_zone_weight"] is not None:
        zon_w = _to_tensor(obs["cv_zone_weight"], dev, torch.float32).clamp_min(0.0)
    elif zone_weight_source is not None and str(zone_weight_source).strip().lower() == "hflash_tracking_only":
        zon_w = torch.ones_like(prio)
    else:
        zon_w = prio
    mm = g("mv_mask")
    act = act_pub.to(device=dev, dtype=torch.float32)

    unbatched = y.ndim == 1
    if unbatched:
        y, tgt, lo, hi, tol = y[None], tgt[None], lo[None], hi[None], tol[None]
        cm, is_trk, is_zon, is_dv, known, prio, zon_w, mm = (
            cm[None],
            is_trk[None],
            is_zon[None],
            is_dv[None],
            known[None],
            prio[None],
            zon_w[None],
            mm[None],
        )
        act = act[None] if act.ndim == 1 else act

    not_dv = (1.0 - is_dv).clamp(0.0, 1.0)
    w_trk = cm * is_trk * not_dv * known * prio
    w_zon = cm * is_zon * not_dv * known * zon_w
    e_trk = ((y - tgt) / tol).clamp(-100.0, 100.0)
    c_trk = (F.smooth_l1_loss(e_trk, torch.zeros_like(e_trk), beta=0.25, reduction="none") * w_trk).sum(dim=-1)

    v_lo = F.relu(lo - y) / tol
    v_hi = F.relu(y - hi) / tol
    v_tot = (v_lo + v_hi).clamp(0.0, 100.0)
    c_zon = (float(zone_weight) * (v_tot + 0.5 * v_tot.square()) * w_zon).sum(dim=-1)

    cv_den = (w_trk + w_zon).sum(dim=-1).clamp_min(1.0)
    c_mv = float(move_weight) * (act.square() * mm).sum(dim=-1) / mm.sum(dim=-1).clamp_min(1.0)
    cost = (c_trk + c_zon) / cv_den + c_mv
    return cost[0] if unbatched else cost


# ==============================================================================
# 3. Adaptation-Side Pure-Neural Public World-TTT Dynamics Predictor
# ==============================================================================
_LEGACY_BOT_CLAMP_MIN: float = 1.0
_LEGACY_BOT_CLAMP_MAX: float = 200.0
_LEGACY_BOT_BOUNDARY_EPS: float = 1e-6


class UnverifiableWorldPredScaleError(ValueError):
    """Raised when a legacy `'tol'`-unit world head lacks unclipped `band / tol` evidence for conversion (#269)."""


def audit_world_pred_scale_evidence(
    head: nn.Module,
    ep: "FieldEpisode",
    t0: int = 0,
    t1: Optional[int] = None,
    *,
    active_mask: Optional[torch.Tensor] = None,
    controlled_only: bool = False,
) -> dict[str, Any]:
    """Shared unit-evidence audit for world-head predictions across snapshots and archived episodes (#269).

    Distinguishes:
      - `output_units == 'band'` (new M.3 `DeployableWorldHeadM3` & M.2 `PublicWorldTTTHead`):
        requires NO conversion (`needs_conversion=False`, `priceable=True`, `adaptable=True`).
      - `output_units == 'tol'` (legacy pre-#265 M.3 heads): requires unclipped `band / tol`.
        Uses `ep.raw_band_over_tol` when present; on legacy pre-#267 archives missing `raw_band_over_tol`,
        strictly interior `1 < band_over_tol < 200` is provably unclipped, whereas channels pinned at/beyond
        the `[1.0, 200.0]` clamp boundary cannot be disambiguated and MUST NOT treat clipped cost weights as
        conversion scales (`priceable=False` if controlled cost channels are ambiguous; `adaptable=False` if
        any required active channel is ambiguous).
    """
    head_units = str(getattr(head, "output_units", "band")).strip().lower()
    if head_units not in ("band", "tol"):
        raise ValueError(f"Unsupported world head output_units={head_units!r}; expected 'band' or 'tol'")
    T_ep = int(ep.cv_obs.shape[1])
    t0_i = max(0, int(t0))
    t1_i = T_ep if t1 is None else min(T_ep, int(t1))
    cm_sl = ep.cm[:, t0_i:t1_i]
    zon_w_sl, zon_ambig, zon_src = ep.resolve_zone_weights(t0_i, t1_i, device=cm_sl.device)
    if head_units == "band":
        return {
            "head_units": head_units,
            "needs_conversion": False,
            "scale_source": "identity",
            "verifiable": True,
            "priceable": True,
            "adaptable": True,
            "ambiguous_entries": 0,
            "ambiguous_cost_entries": 0,
            "zone_weight_source": zon_src,
            "zone_weights_ambiguous": zon_ambig,
            "reason": "ok",
            "scale": None,
        }

    trk_sl = ep.is_trk[:, t0_i:t1_i] > 0.5
    zon_sl = ep.is_zon[:, t0_i:t1_i] > 0.5
    known_sl = ep.known[:, t0_i:t1_i] > 0.5
    ctrl_sl = (cm_sl > 0.5) & (trk_sl | zon_sl)
    trk_cost_mask = (cm_sl > 0.5) & trk_sl & known_sl & (ep.prio[:, t0_i:t1_i] > 0.0)
    zon_cost_mask = (cm_sl > 0.5) & zon_sl & known_sl & (zon_w_sl > 0.0)
    if zon_ambig:
        # Conservative: legacy zero-prio zone rows with ambiguous provenance may belong to H-Flash
        zon_cost_mask = zon_cost_mask | ((cm_sl > 0.5) & zon_sl & known_sl & (ep.prio[:, t0_i:t1_i] <= 0.0))
    cost_mask = trk_cost_mask | zon_cost_mask
    if active_mask is not None:
        req_mask = active_mask.to(device=cm_sl.device, dtype=torch.bool)
    elif controlled_only:
        req_mask = ctrl_sl
    else:
        req_mask = cm_sl > 0.5

    if ep.raw_band_over_tol is not None:
        cand = ep.raw_band_over_tol[:, t0_i:t1_i].to(device=cm_sl.device)
        bad = (~torch.isfinite(cand)) | (cand <= 0.0)
        src_ok = "raw_band_over_tol"
        bad_reason = "invalid_raw_band_over_tol"
    else:
        cand = ep.band_over_tol[:, t0_i:t1_i].to(device=cm_sl.device)
        bad = (
            (~torch.isfinite(cand))
            | (cand <= (_LEGACY_BOT_CLAMP_MIN + _LEGACY_BOT_BOUNDARY_EPS))
            | (cand >= (_LEGACY_BOT_CLAMP_MAX - _LEGACY_BOT_BOUNDARY_EPS))
        )
        src_ok = "interior_band_over_tol"
        bad_reason = "missing_raw_band_over_tol_boundary_clamped"

    bad_cost = int((bad & cost_mask).sum().item())
    bad_req = int((bad & req_mask).sum().item())
    priceable = bad_cost == 0
    verifiable = bad_req == 0
    adaptable = priceable and verifiable
    if verifiable:
        safe_scale = torch.where(req_mask, cand, torch.ones_like(cand))
        return {
            "head_units": head_units,
            "needs_conversion": True,
            "scale_source": src_ok,
            "verifiable": True,
            "priceable": priceable,
            "adaptable": adaptable,
            "ambiguous_entries": 0,
            "ambiguous_cost_entries": bad_cost,
            "zone_weight_source": zon_src,
            "zone_weights_ambiguous": zon_ambig,
            "reason": "ok",
            "scale": safe_scale,
        }
    return {
        "head_units": head_units,
        "needs_conversion": True,
        "scale_source": "unverifiable",
        "verifiable": False,
        "priceable": priceable,
        "adaptable": False,
        "ambiguous_entries": bad_req,
        "ambiguous_cost_entries": bad_cost,
        "zone_weight_source": zon_src,
        "zone_weights_ambiguous": zon_ambig,
        "reason": bad_reason,
        "scale": None,
    }


class PublicWorldTTTHead(nn.Module):
    """Adaptation-side self-supervised public multi-horizon dynamics predictor (discarded at deploy).

    Predicts future public CV increments `[dy_{+1}, dy_{+4}, dy_{+16}]` (in band-normalized units)
    as a differentiable pure-neural function of `(h_cv, z_pair, a_can)`:
      `dy_hat = drift_mlp(h_cv) + sum_j edge_sens(z_pair[i, j]) * a_can[j]`
    Trained purely from observed public `(obs_t, a_t) -> (y_{t+h} - y_t)` with ZERO Oracle!
    """

    HORIZONS: tuple[int, ...] = (1, 4, 16)
    output_units: str = "band"

    def __init__(self, d: int, d_pair: int, max_delta: float = 8.0, *, output_units: str = "band") -> None:
        super().__init__()
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.n_h = len(self.HORIZONS)
        self.max_delta = float(max_delta)
        self.output_units = str(output_units).strip().lower()

        self.drift_mlp = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, self.n_h),
        )
        self.edge_sens = nn.Sequential(
            nn.Linear(d_pair, d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, self.n_h),
        )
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
        """Predict `(B, T, ncv, n_h)` band-normalized future CV deltas `[dy_{+1}, dy_{+4}, dy_{+16}]`."""
        drift = self.drift_mlp(h_cv)
        pm = (cm[..., :, None] * mm[..., None, :]).unsqueeze(-1)
        sens = self.edge_sens(z_pair) * pm  # (B, T, ncv, nmv, n_h)
        act_eff = torch.einsum("btijk,btj->btik", sens, a_can * mm)
        raw = (drift + act_eff) * cm[..., None]
        return self.max_delta * torch.tanh(raw / self.max_delta)


# ==============================================================================
# 4. Public Field Telemetry Buffer + Safe Online Self-Adaptation Engine
# ==============================================================================
VALID_PROVENANCE_ORIGINS: tuple[str, ...] = ("caller", "archive", "ephemeral", "unspecified")
VERIFIED_PROVENANCE_ORIGINS: frozenset[str] = frozenset(("caller", "archive"))
VALID_UNIT_ID_ORIGINS: tuple[str, ...] = ("caller", "auto", "unspecified")
VALID_ACTION_SOURCES: tuple[str, ...] = ("proposed_and_executed", "confirmed_command", "executed_only")
VALID_SCALE_MODES: tuple[str, ...] = ("physical", "normalized_segmented", "normalized_converted", "unknown")
VALID_ZONE_WEIGHT_SOURCES: tuple[str, ...] = (
    "explicit",
    "shared_priority",
    "hflash_tracking_only",
    "legacy_ambiguous",
)
_UNIT_KEY_SLOT_PREFIX: str = "__slot__:"
_UNIT_KEY_ID_PREFIX: str = "__id__:"
SEEN_VAL_SAMPLE_KEYS_VERSION: int = 2
FIELD_EPISODE_ARCHIVE_SCHEMA: str = "aio.field_episode.v1"
FIELD_EPISODES_ARCHIVE_SCHEMA: str = "aio.field_episodes.v1"
FIELD_EPISODE_ARCHIVE_VERSION: int = 1
FIELD_EPISODE_ARCHIVE_VERSION_SCALED: int = 2
FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT: int = 3
SUPPORTED_ARCHIVE_CAPABILITIES: frozenset[str] = frozenset(("coord_scale", "zone_weight"))
_FIELD_EPISODE_TENSOR_FIELDS: tuple[str, ...] = (
    "cv_obs",
    "mv_obs",
    "pair",
    "cm",
    "mm",
    "a_can",
    "y_band",
    "tgt_band",
    "lo_rel_b",
    "hi_rel_b",
    "band_over_tol",
    "is_trk",
    "is_zon",
    "known",
    "prio",
    "step_cost",
    "coord_offset",
    "seg_id",
    "a_prop_can",
    "cv_age_steps",
    "time_index",
)
_FIELD_EPISODE_OPTIONAL_EXT_TENSOR_FIELDS: tuple[str, ...] = (
    "coord_scale",
    "raw_band_over_tol",
    "zone_weight",
)


def _new_export_batch_id() -> str:
    return f"exp:{uuid.uuid4().hex}"


def _validate_non_empty_id(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _lora_state_is_nonzero(lora_state: Mapping[str, torch.Tensor]) -> bool:
    """Return True if any `lora_b` adapter parameter has departed from its zero-initialized baseline (#222)."""
    for k, v in lora_state.items():
        if k.endswith(".lora_b") and torch.is_tensor(v) and v.numel() > 0:
            if float(v.detach().abs().max().item()) > 0.0:
                return True
    return False


def _resolve_canonical_unit_keys(ep: "FieldEpisode") -> tuple[str, ...]:
    """Unified unit-key resolver shared across recording, archive I/O, grouping, and provenance checks (#223).

    Separates explicit caller-provided unit names (`__id__:<name>`) from auto-numbered positional slots
    (`__slot__:<i>`) so `FieldTelemetryRecorder` and direct `FieldEpisode(unit_ids=None)` always map to
    the exact same key without ever stripping prefixes from real caller unit names.
    """
    B_ep = int(ep.cv_obs.shape[0])
    if ep.unit_ids is not None and ep.unit_ids_origin == "caller":
        if len(ep.unit_ids) != B_ep:
            raise ValueError(f"Episode unit_ids length {len(ep.unit_ids)} != batch size {B_ep}")
        return tuple(f"{_UNIT_KEY_ID_PREFIX}{u}" for u in ep.unit_ids)
    return tuple(f"{_UNIT_KEY_SLOT_PREFIX}{i}" for i in range(B_ep))


_INT_TIME_INDEX_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _validate_time_index(ti: torch.Tensor, expected_len: int, *, ctx: str = "") -> list[int]:
    """Validate that `time_index` is a 1D strictly-increasing integer tensor of length `expected_len` (#242)."""
    pfx = f"{ctx}: " if ctx else ""
    if not torch.is_tensor(ti) or ti.ndim != 1 or ti.dtype not in _INT_TIME_INDEX_DTYPES:
        dt = getattr(ti, "dtype", type(ti).__name__)
        sh = tuple(ti.shape) if torch.is_tensor(ti) else None
        raise ValueError(f"{pfx}time_index must be a 1D integer tensor, got dtype={dt}, shape={sh}")
    if int(ti.shape[0]) != int(expected_len):
        raise ValueError(f"{pfx}time_index length mismatch {int(ti.shape[0])} != {int(expected_len)}")
    ti_list = [int(v) for v in ti.detach().cpu().tolist()]
    for i in range(len(ti_list) - 1):
        if ti_list[i + 1] <= ti_list[i]:
            raise ValueError(
                f"{pfx}time_index must be strictly increasing along the acquisition timeline "
                f"(index {i + 1}: {ti_list[i + 1]} <= {ti_list[i]})"
            )
    return ti_list


def _canonical_sample_time(abs_t: int, age_val: float) -> int | float:
    """Compute canonical sample timestamp directly from acquisition step `abs_t` and `age_val` (#224/#242).

    Quantizes fractional `age_val` before combining with `abs_t` so shifting `abs_t` by a large origin
    cannot alter rounding of the fractional component. Returns exact Python `int` when `age_val` is
    integer-valued (within `1e-4`), and a 4-decimal rounded `float` when fractional so sub-step ages
    never collapse via pre-shift local rounding.
    """
    age_f = float(age_val)
    if abs(age_f - round(age_f)) <= 1e-4:
        return int(abs_t) - int(round(age_f))
    age_ticks = round(age_f * 10000.0)
    q_int, q_frac = divmod(-age_ticks, 10000)
    whole = int(abs_t) + q_int
    if q_frac == 0:
        return int(whole)
    return round(whole + q_frac / 10000.0, 4)


def _parse_sample_time_key(val: Any) -> int | float:
    """Parse serialized sample timestamp preserving exact `int` or fractional `float` identity (#224)."""
    if isinstance(val, bool):
        raise ValueError(f"Invalid boolean sample timestamp key: {val!r}")
    if isinstance(val, int):
        return int(val)
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite sample timestamp key: {val!r}")
    r_int = round(f)
    return int(r_int) if abs(f - r_int) <= 1e-6 else round(f, 4)


@dataclass
class FieldEpisode:
    """Single closed-loop site trajectory recorded strictly from public `Obs` + `act_pub`."""

    cv_obs: torch.Tensor       # (B, T, ncv, CF_M2)
    mv_obs: torch.Tensor       # (B, T, nmv, MF_M2)
    pair: torch.Tensor         # (B, T, ncv, nmv)
    cm: torch.Tensor           # (B, T, ncv)
    mm: torch.Tensor           # (B, T, nmv)
    a_can: torch.Tensor        # (B, T, nmv) executed action in canonical direct-acting frame
    y_band: torch.Tensor       # (B, T, ncv) observed (y - tgt) / band
    tgt_band: torch.Tensor     # (B, T, ncv) observed tgt / band
    lo_rel_b: torch.Tensor     # (B, T, ncv) (lo - tgt) / band
    hi_rel_b: torch.Tensor     # (B, T, ncv) (hi - tgt) / band
    band_over_tol: torch.Tensor  # (B, T, ncv) band / tol
    is_trk: torch.Tensor       # (B, T, ncv)
    is_zon: torch.Tensor       # (B, T, ncv)
    known: torch.Tensor        # (B, T, ncv)
    prio: torch.Tensor         # (B, T, ncv)
    step_cost: torch.Tensor    # (B, T)
    units: str = "normalized"  # explicit observation unit convention ('normalized' or 'physical')
    coord_offset: Optional[torch.Tensor] = None  # (B, T, ncv) same-coordinate setpoint offset in band units
    seg_id: Optional[torch.Tensor] = None        # (B, T, ncv) int64 per-channel continuous-scale segment ID (2D (B, T) also supported)
    a_prop_can: Optional[torch.Tensor] = None    # (B, T, nmv) controller-proposed canonical action (if distinct)
    cv_age_steps: Optional[torch.Tensor] = None  # (B, T, ncv) measurement age in decision steps (t_obs - t_sample)
    source_id: Optional[str] = None              # stable acquisition stream provenance identifier (#190/#217)
    unit_ids: Optional[tuple[str, ...]] = None   # stable per-unit identifiers (len == B)
    time_index: Optional[torch.Tensor] = None    # (T,) int64 original stream step indices along acquisition timeline
    source_id_origin: str = "unspecified"        # 'caller' | 'archive' | 'ephemeral' | 'unspecified' (#217)
    export_batch_id: Optional[str] = None        # unique per-export/slice batch ID distinct from `source_id` (#217)
    action_source: str = "confirmed_command"     # 'proposed_and_executed' | 'confirmed_command' | 'executed_only' (#217)
    unit_ids_origin: str = "unspecified"         # 'caller' | 'auto' | 'unspecified' (#223)
    coord_scale: Optional[torch.Tensor] = None   # (B, T, ncv) relative scale s_t / s_0 for opt-in conversion (#232)
    raw_band_over_tol: Optional[torch.Tensor] = None  # (B, T, ncv) unclipped band / tol for exact unit conversion (#265)
    zone_weight: Optional[torch.Tensor] = None        # (B, T, ncv) independent per-CV zone violation weight (#345)
    zone_weight_source: Optional[str] = None          # 'explicit' | 'shared_priority' | 'hflash_tracking_only' | 'legacy_ambiguous' (#345)
    scale_mode: Optional[str] = None             # 'physical' | 'normalized_segmented' | 'normalized_converted' | 'unknown' (#236)
    scale_verifiable: Optional[bool] = None      # strict bool resolved by unit & scale_mode provenance (#232/#236)

    def __post_init__(self) -> None:
        u_mode = str(self.units).strip().lower()
        if u_mode not in ("normalized", "physical"):
            raise ValueError(f"Unsupported units={self.units!r}; expected 'normalized' or 'physical'")
        self.units = u_mode
        orig = str(self.source_id_origin).strip().lower()
        if orig not in VALID_PROVENANCE_ORIGINS:
            raise ValueError(
                f"Unsupported source_id_origin={self.source_id_origin!r}; expected one of {VALID_PROVENANCE_ORIGINS}"
            )
        self.source_id_origin = orig
        act_src = str(self.action_source).strip().lower()
        if act_src not in VALID_ACTION_SOURCES:
            raise ValueError(
                f"Unsupported action_source={self.action_source!r}; expected one of {VALID_ACTION_SOURCES}"
            )
        self.action_source = act_src
        u_orig = str(self.unit_ids_origin).strip().lower()
        if u_orig not in VALID_UNIT_ID_ORIGINS:
            raise ValueError(
                f"Unsupported unit_ids_origin={self.unit_ids_origin!r}; expected one of {VALID_UNIT_ID_ORIGINS}"
            )
        if self.unit_ids is not None:
            if not isinstance(self.unit_ids, tuple):
                self.unit_ids = tuple(str(u) for u in self.unit_ids)
            if u_orig == "unspecified":
                u_orig = "caller"
        elif u_orig == "caller":
            raise ValueError("unit_ids_origin='caller' requires non-None unit_ids")
        self.unit_ids_origin = u_orig

        # Resolve scale_mode & strict boolean scale_verifiable by units (#236):
        # direct normalized FieldEpisode without explicit scale_mode/coord_scale defaults to unknown/False!
        if self.scale_mode is None:
            if u_mode == "physical":
                s_mode = "physical"
            elif self.coord_scale is not None:
                s_mode = "normalized_converted"
            else:
                s_mode = "unknown"
        else:
            s_mode = str(self.scale_mode).strip().lower()
            if s_mode not in VALID_SCALE_MODES:
                raise ValueError(f"Unsupported scale_mode={self.scale_mode!r}; expected one of {VALID_SCALE_MODES}")
        if s_mode == "physical" and u_mode != "physical":
            raise ValueError("scale_mode='physical' requires units='physical'")
        if s_mode in ("normalized_segmented", "normalized_converted") and u_mode != "normalized":
            raise ValueError(f"scale_mode={s_mode!r} requires units='normalized'")

        def _coord_scale_is_valid(cs: Optional[torch.Tensor]) -> bool:
            if cs is None or not torch.is_tensor(cs):
                return False
            if tuple(cs.shape) != tuple(self.y_band.shape):
                return False
            act = self.cm.to(device=cs.device) > 0.5
            if bool(act.any()):
                vals = cs[act]
                return bool(torch.isfinite(vals).all().item() and (vals > 0.0).all().item())
            return bool(torch.isfinite(cs).all().item() and (cs > 0.0).all().item())

        if self.scale_verifiable is None:
            if s_mode in ("physical", "normalized_segmented"):
                s_ver = True
            elif s_mode == "normalized_converted":
                s_ver = _coord_scale_is_valid(self.coord_scale)
            else:
                s_ver = False
        else:
            if not isinstance(self.scale_verifiable, bool):
                raise ValueError(f"scale_verifiable must be bool, got {self.scale_verifiable!r}")
            s_ver = bool(self.scale_verifiable)
            if s_ver and s_mode == "unknown":
                raise ValueError("scale_mode='unknown' cannot set scale_verifiable=True")
            if s_ver and s_mode == "normalized_converted" and not _coord_scale_is_valid(self.coord_scale):
                raise ValueError("scale_mode='normalized_converted' with scale_verifiable=True requires valid positive coord_scale")
        self.scale_mode = s_mode
        self.scale_verifiable = s_ver

        # Resolve zone_weight & zone_weight_source provenance (#345):
        # distinguish explicit per-CV zone weights, certified H-Flash tracking-only legacy records,
        # certified shared-priority external sites, and legacy ambiguous zero-priority zone rows.
        if self.zone_weight is not None:
            if not torch.is_tensor(self.zone_weight) or tuple(self.zone_weight.shape) != tuple(self.prio.shape):
                raise ValueError(
                    f"zone_weight must be a tensor matching prio shape {tuple(self.prio.shape)}, "
                    f"got {type(self.zone_weight).__name__} {getattr(self.zone_weight, 'shape', None)}"
                )
            if not bool(torch.isfinite(self.zone_weight).all().item()) or bool((self.zone_weight < 0.0).any().item()):
                raise ValueError("zone_weight must be finite and >= 0.0")
            if self.zone_weight_source is None:
                zw_src = "explicit"
            else:
                zw_src = str(self.zone_weight_source).strip().lower()
                if zw_src not in VALID_ZONE_WEIGHT_SOURCES:
                    raise ValueError(
                        f"Unsupported zone_weight_source={self.zone_weight_source!r}; "
                        f"expected one of {VALID_ZONE_WEIGHT_SOURCES}"
                    )
                if zw_src == "legacy_ambiguous":
                    raise ValueError("zone_weight_source='legacy_ambiguous' cannot carry an explicit zone_weight tensor")
        else:
            if self.zone_weight_source is None:
                has_zero_prio_zon = bool(
                    ((self.cm > 0.5) & (self.is_zon > 0.5) & (self.prio <= 0.0)).any().item()
                )
                zw_src = "legacy_ambiguous" if has_zero_prio_zon else "shared_priority"
            else:
                zw_src = str(self.zone_weight_source).strip().lower()
                if zw_src not in VALID_ZONE_WEIGHT_SOURCES:
                    raise ValueError(
                        f"Unsupported zone_weight_source={self.zone_weight_source!r}; "
                        f"expected one of {VALID_ZONE_WEIGHT_SOURCES}"
                    )
                if zw_src == "explicit":
                    raise ValueError("zone_weight_source='explicit' requires a non-None zone_weight tensor")
        self.zone_weight_source = zw_src
        if self.time_index is not None and torch.is_tensor(self.cv_obs) and self.cv_obs.ndim >= 2:
            _validate_time_index(self.time_index, int(self.cv_obs.shape[1]), ctx="FieldEpisode")

    def resolve_zone_weights(
        self,
        t0: int = 0,
        t1: Optional[int] = None,
        *,
        device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, bool, str]:
        """Resolve per-CV zone weights on `[t0, t1)` without silently coercing unknown external zeros to 1 (#345).

        Returns `(zone_w, is_ambiguous, source)`:
          - `'explicit'`: uses `self.zone_weight` directly (`is_ambiguous=False`).
          - `'hflash_tracking_only'`: certified pre-#345 H-Flash tracking-only `prio`; active zone rows
            receive unit weight `1.0` (`is_ambiguous=False`).
          - `'shared_priority'`: uses `self.prio` directly, preserving explicit disabled `0`s (`is_ambiguous=False`).
          - `'legacy_ambiguous'`: uses `self.prio` (never coerces unknown zeros to 1) and flags
            `is_ambiguous=True` whenever `[t0, t1)` contains active zero-priority zone rows.
        """
        T_ep = int(self.prio.shape[1])
        t0_i = max(0, int(t0))
        t1_i = T_ep if t1 is None else min(T_ep, int(t1))
        dev = self.prio.device if device is None else device
        src = str(self.zone_weight_source or "shared_priority")
        cm_sl = self.cm[:, t0_i:t1_i].to(dev)
        zon_sl = self.is_zon[:, t0_i:t1_i].to(dev)
        if self.zone_weight is not None:
            zw = self.zone_weight[:, t0_i:t1_i].to(dev).clamp_min(0.0) * cm_sl * zon_sl
            return zw, False, src
        if src == "hflash_tracking_only":
            zw = ((cm_sl > 0.5) & (zon_sl > 0.5)).to(dtype=self.prio.dtype)
            return zw, False, src
        prio_sl = self.prio[:, t0_i:t1_i].to(dev).clamp_min(0.0)
        zw = prio_sl * cm_sl * zon_sl
        if src == "legacy_ambiguous":
            ambig = bool(((cm_sl > 0.5) & (zon_sl > 0.5) & (prio_sl <= 0.0)).any().item())
            return zw, ambig, src
        return zw, False, src

    def has_ambiguous_zone_weights(self, t0: int = 0, t1: Optional[int] = None) -> bool:
        _, ambig, _ = self.resolve_zone_weights(t0, t1)
        return bool(ambig)

    def with_zone_weights(
        self,
        *,
        zone_weight: Optional[torch.Tensor] = None,
        source: Optional[str] = None,
        recompute_step_cost: bool = True,
        zone_cost_weight: float = 10.0,
        move_cost_weight: float = 0.04,
    ) -> "FieldEpisode":
        """Explicitly disambiguate or attach zone weights on a legacy/recorded episode (#345).

        - `source='hflash_tracking_only'`: certifies pre-#345 H-Flash tracking-only `prio` origin and
          assigns unit zone weight `1.0` to active zone CVs (`(cm > 0.5) & (is_zon > 0.5)`).
        - `source='shared_priority'`: certifies external-site shared-priority semantics (keeps `prio` zeros as disabled).
        - `zone_weight=<tensor>`: attaches explicit per-CV zone weights (`source='explicit'`).
        Recomputes `step_cost` when `recompute_step_cost=True` using `raw_band_over_tol` when available.
        """
        ep = self.clone()
        if zone_weight is not None:
            zw_t = zone_weight.detach().to(device=ep.prio.device, dtype=ep.prio.dtype).clone()
            if tuple(zw_t.shape) != tuple(ep.prio.shape):
                raise ValueError(f"zone_weight shape {tuple(zw_t.shape)} != expected {tuple(ep.prio.shape)}")
            if not bool(torch.isfinite(zw_t).all().item()) or bool((zw_t < 0.0).any().item()):
                raise ValueError("zone_weight must be finite and >= 0.0")
            zw_masked = zw_t * ep.cm * ep.is_zon
            new_src = "explicit" if source is None else str(source).strip().lower()
            if new_src == "legacy_ambiguous":
                raise ValueError("Cannot pass zone_weight tensor with source='legacy_ambiguous'")
        else:
            if source is None:
                raise ValueError("with_zone_weights requires explicit `zone_weight` tensor or `source`")
            new_src = str(source).strip().lower()
            if new_src == "hflash_tracking_only":
                zw_masked = ((ep.cm > 0.5) & (ep.is_zon > 0.5)).to(dtype=ep.prio.dtype)
            elif new_src == "shared_priority":
                zw_masked = (ep.prio.clamp_min(0.0) * ep.cm * ep.is_zon).clone()
            else:
                raise ValueError(
                    f"with_zone_weights without tensor supports source='hflash_tracking_only' or "
                    f"'shared_priority', got {source!r}"
                )

        new_cost = ep.step_cost
        if recompute_step_cost:
            b_over_t = (
                ep.raw_band_over_tol.to(device=ep.y_band.device, dtype=torch.float32).clamp_min(1e-12)
                if ep.raw_band_over_tol is not None
                else ep.band_over_tol.to(device=ep.y_band.device, dtype=torch.float32).clamp_min(1e-12)
            )
            cm = ep.cm.float()
            known = (ep.known > 0.5).float()
            w_trk = cm * ep.is_trk.float() * known * ep.prio.float().clamp_min(0.0)
            w_zon = cm * ep.is_zon.float() * known * zw_masked.float().clamp_min(0.0)
            e_trk = (ep.y_band.float() * b_over_t).clamp(-100.0, 100.0)
            c_trk = (F.smooth_l1_loss(e_trk, torch.zeros_like(e_trk), beta=0.25, reduction="none") * w_trk).sum(dim=-1)
            v_lo = F.relu(ep.lo_rel_b.float() - ep.y_band.float()) * b_over_t
            v_hi = F.relu(ep.y_band.float() - ep.hi_rel_b.float()) * b_over_t
            v_tot = (v_lo + v_hi).clamp(0.0, 100.0)
            c_zon = (float(zone_cost_weight) * (v_tot + 0.5 * v_tot.square()) * w_zon).sum(dim=-1)
            cv_den = (w_trk + w_zon).sum(dim=-1).clamp_min(1.0)
            mm = ep.mm.float()
            c_mv = float(move_cost_weight) * (ep.a_can.float().square() * mm).sum(dim=-1) / mm.sum(dim=-1).clamp_min(1.0)
            new_cost = ((c_trk + c_zon) / cv_den + c_mv).to(dtype=ep.step_cost.dtype)

        return replace(
            ep,
            zone_weight=zw_masked,
            zone_weight_source=new_src,
            step_cost=new_cost,
        )

    def clone(self) -> "FieldEpisode":
        """Create an isolated private copy with detached cloned tensors and copied provenance metadata (#199/#217)."""
        return FieldEpisode(
            cv_obs=self.cv_obs.detach().clone(),
            mv_obs=self.mv_obs.detach().clone(),
            pair=self.pair.detach().clone(),
            cm=self.cm.detach().clone(),
            mm=self.mm.detach().clone(),
            a_can=self.a_can.detach().clone(),
            y_band=self.y_band.detach().clone(),
            tgt_band=self.tgt_band.detach().clone(),
            lo_rel_b=self.lo_rel_b.detach().clone(),
            hi_rel_b=self.hi_rel_b.detach().clone(),
            band_over_tol=self.band_over_tol.detach().clone(),
            is_trk=self.is_trk.detach().clone(),
            is_zon=self.is_zon.detach().clone(),
            known=self.known.detach().clone(),
            prio=self.prio.detach().clone(),
            step_cost=self.step_cost.detach().clone(),
            units=str(self.units),
            coord_offset=self.coord_offset.detach().clone() if self.coord_offset is not None else None,
            seg_id=self.seg_id.detach().clone() if self.seg_id is not None else None,
            a_prop_can=self.a_prop_can.detach().clone() if self.a_prop_can is not None else None,
            cv_age_steps=self.cv_age_steps.detach().clone() if self.cv_age_steps is not None else None,
            source_id=str(self.source_id) if self.source_id is not None else None,
            unit_ids=tuple(str(u) for u in self.unit_ids) if self.unit_ids is not None else None,
            time_index=self.time_index.detach().clone() if self.time_index is not None else None,
            source_id_origin=str(self.source_id_origin),
            export_batch_id=str(self.export_batch_id) if self.export_batch_id is not None else None,
            action_source=str(self.action_source),
            unit_ids_origin=str(self.unit_ids_origin),
            coord_scale=self.coord_scale.detach().clone() if self.coord_scale is not None else None,
            raw_band_over_tol=self.raw_band_over_tol.detach().clone() if self.raw_band_over_tol is not None else None,
            zone_weight=self.zone_weight.detach().clone() if self.zone_weight is not None else None,
            zone_weight_source=str(self.zone_weight_source) if self.zone_weight_source is not None else None,
            scale_mode=str(self.scale_mode),
            scale_verifiable=bool(self.scale_verifiable),
        )

    def slice_time(self, t0: int, t1: int, *, export_batch_id: Optional[str] = None) -> "FieldEpisode":
        """Physically slice `[t0, t1)` along time, preserving acquisition `source_id`/`time_index` and minting a fresh `export_batch_id` (#217)."""
        batch_id = (
            _validate_non_empty_id(export_batch_id, field_name="export_batch_id")
            if export_batch_id is not None
            else _new_export_batch_id()
        )
        return FieldEpisode(
            cv_obs=self.cv_obs[:, t0:t1].clone(),
            mv_obs=self.mv_obs[:, t0:t1].clone(),
            pair=self.pair[:, t0:t1].clone(),
            cm=self.cm[:, t0:t1].clone(),
            mm=self.mm[:, t0:t1].clone(),
            a_can=self.a_can[:, t0:t1].clone(),
            y_band=self.y_band[:, t0:t1].clone(),
            tgt_band=self.tgt_band[:, t0:t1].clone(),
            lo_rel_b=self.lo_rel_b[:, t0:t1].clone(),
            hi_rel_b=self.hi_rel_b[:, t0:t1].clone(),
            band_over_tol=self.band_over_tol[:, t0:t1].clone(),
            is_trk=self.is_trk[:, t0:t1].clone(),
            is_zon=self.is_zon[:, t0:t1].clone(),
            known=self.known[:, t0:t1].clone(),
            prio=self.prio[:, t0:t1].clone(),
            step_cost=self.step_cost[:, t0:t1].clone(),
            units=self.units,
            coord_offset=self.coord_offset[:, t0:t1].clone() if self.coord_offset is not None else None,
            seg_id=self.seg_id[:, t0:t1].clone() if self.seg_id is not None else None,
            a_prop_can=self.a_prop_can[:, t0:t1].clone() if self.a_prop_can is not None else None,
            cv_age_steps=self.cv_age_steps[:, t0:t1].clone() if self.cv_age_steps is not None else None,
            source_id=self.source_id,
            unit_ids=tuple(self.unit_ids) if self.unit_ids is not None else None,
            time_index=self.time_index[t0:t1].clone() if self.time_index is not None else None,
            source_id_origin=self.source_id_origin,
            export_batch_id=batch_id,
            action_source=self.action_source,
            unit_ids_origin=self.unit_ids_origin,
            coord_scale=self.coord_scale[:, t0:t1].clone() if self.coord_scale is not None else None,
            raw_band_over_tol=self.raw_band_over_tol[:, t0:t1].clone() if self.raw_band_over_tol is not None else None,
            zone_weight=self.zone_weight[:, t0:t1].clone() if self.zone_weight is not None else None,
            zone_weight_source=str(self.zone_weight_source) if self.zone_weight_source is not None else None,
            scale_mode=str(self.scale_mode),
            scale_verifiable=bool(self.scale_verifiable),
        )

    def select_units(self, indices: Sequence[int]) -> "FieldEpisode":
        """Slice specific unit indices along batch dim 0 while preserving timeline & provenance (#225)."""
        B_ep = int(self.cv_obs.shape[0])
        idx_list = [int(i) for i in indices]
        if not idx_list:
            raise ValueError("select_units requires at least one unit index")
        for i in idx_list:
            if i < 0 or i >= B_ep:
                raise IndexError(f"Unit index {i} out of range for batch size {B_ep}")
        idx_t = torch.tensor(idx_list, dtype=torch.long)

        def _sel(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            return t.index_select(0, idx_t.to(device=t.device)).clone()

        return FieldEpisode(
            cv_obs=self.cv_obs.index_select(0, idx_t.to(device=self.cv_obs.device)).clone(),
            mv_obs=self.mv_obs.index_select(0, idx_t.to(device=self.mv_obs.device)).clone(),
            pair=self.pair.index_select(0, idx_t.to(device=self.pair.device)).clone(),
            cm=self.cm.index_select(0, idx_t.to(device=self.cm.device)).clone(),
            mm=self.mm.index_select(0, idx_t.to(device=self.mm.device)).clone(),
            a_can=self.a_can.index_select(0, idx_t.to(device=self.a_can.device)).clone(),
            y_band=self.y_band.index_select(0, idx_t.to(device=self.y_band.device)).clone(),
            tgt_band=self.tgt_band.index_select(0, idx_t.to(device=self.tgt_band.device)).clone(),
            lo_rel_b=self.lo_rel_b.index_select(0, idx_t.to(device=self.lo_rel_b.device)).clone(),
            hi_rel_b=self.hi_rel_b.index_select(0, idx_t.to(device=self.hi_rel_b.device)).clone(),
            band_over_tol=self.band_over_tol.index_select(0, idx_t.to(device=self.band_over_tol.device)).clone(),
            is_trk=self.is_trk.index_select(0, idx_t.to(device=self.is_trk.device)).clone(),
            is_zon=self.is_zon.index_select(0, idx_t.to(device=self.is_zon.device)).clone(),
            known=self.known.index_select(0, idx_t.to(device=self.known.device)).clone(),
            prio=self.prio.index_select(0, idx_t.to(device=self.prio.device)).clone(),
            step_cost=self.step_cost.index_select(0, idx_t.to(device=self.step_cost.device)).clone(),
            units=self.units,
            coord_offset=_sel(self.coord_offset),
            seg_id=_sel(self.seg_id),
            a_prop_can=_sel(self.a_prop_can),
            cv_age_steps=_sel(self.cv_age_steps),
            source_id=self.source_id,
            unit_ids=tuple(self.unit_ids[i] for i in idx_list) if self.unit_ids is not None else None,
            time_index=self.time_index.clone() if self.time_index is not None else None,
            source_id_origin=self.source_id_origin,
            export_batch_id=self.export_batch_id,
            action_source=self.action_source,
            unit_ids_origin=self.unit_ids_origin,
            coord_scale=_sel(self.coord_scale),
            raw_band_over_tol=_sel(self.raw_band_over_tol),
            zone_weight=_sel(self.zone_weight),
            zone_weight_source=str(self.zone_weight_source) if self.zone_weight_source is not None else None,
            scale_mode=str(self.scale_mode),
            scale_verifiable=bool(self.scale_verifiable),
        )

    def with_synchronous_zero_age(self) -> "FieldEpisode":
        """Explicitly attach verified zero-delay (`cv_age_steps = 0`) metadata to a legacy synchronous episode."""
        if self.cv_age_steps is not None:
            return self.clone()
        return FieldEpisode(
            cv_obs=self.cv_obs.clone(),
            mv_obs=self.mv_obs.clone(),
            pair=self.pair.clone(),
            cm=self.cm.clone(),
            mm=self.mm.clone(),
            a_can=self.a_can.clone(),
            y_band=self.y_band.clone(),
            tgt_band=self.tgt_band.clone(),
            lo_rel_b=self.lo_rel_b.clone(),
            hi_rel_b=self.hi_rel_b.clone(),
            band_over_tol=self.band_over_tol.clone(),
            is_trk=self.is_trk.clone(),
            is_zon=self.is_zon.clone(),
            known=self.known.clone(),
            prio=self.prio.clone(),
            step_cost=self.step_cost.clone(),
            units=self.units,
            coord_offset=self.coord_offset.clone() if self.coord_offset is not None else None,
            seg_id=self.seg_id.clone() if self.seg_id is not None else None,
            a_prop_can=self.a_prop_can.clone() if self.a_prop_can is not None else None,
            cv_age_steps=torch.zeros_like(self.y_band),
            source_id=self.source_id,
            unit_ids=tuple(self.unit_ids) if self.unit_ids is not None else None,
            time_index=self.time_index.clone() if self.time_index is not None else None,
            source_id_origin=self.source_id_origin,
            export_batch_id=self.export_batch_id,
            action_source=self.action_source,
            unit_ids_origin=self.unit_ids_origin,
            coord_scale=self.coord_scale.clone() if self.coord_scale is not None else None,
            raw_band_over_tol=self.raw_band_over_tol.clone() if self.raw_band_over_tol is not None else None,
            zone_weight=self.zone_weight.clone() if self.zone_weight is not None else None,
            zone_weight_source=str(self.zone_weight_source) if self.zone_weight_source is not None else None,
            scale_mode=str(self.scale_mode),
            scale_verifiable=bool(self.scale_verifiable),
        )

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        export_batch_id: Optional[str] = None,
        certify_archive_source: bool = False,
    ) -> dict[str, Any]:
        """Write this episode into a versioned, checksummed, pickle-free `.npz` archive (#217)."""
        return save_field_episode(
            path,
            self,
            export_batch_id=export_batch_id,
            certify_archive_source=certify_archive_source,
        )

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        allow_executed_only: bool = False,
    ) -> "FieldEpisode":
        """Load and verify a single `FieldEpisode` from a versioned pickle-free `.npz` archive (#217)."""
        return load_field_episode(path, allow_executed_only=allow_executed_only)


def _archive_payload_sha256(meta_without_sha: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> str:
    """Compute canonical SHA-256 over versioned archive UTF-8 metadata and all numeric tensor payloads (#217)."""
    h = hashlib.sha256()
    h.update(b"aio.field_episode_archive.v1")
    meta_bytes = json.dumps(meta_without_sha, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h.update(struct.pack("<Q", len(meta_bytes)) + meta_bytes)
    tensor_keys = sorted(k for k in arrays.keys() if k != "__meta_utf8__")
    h.update(struct.pack("<Q", len(tensor_keys)))
    for k in tensor_keys:
        arr = np.ascontiguousarray(arrays[k])
        kb = k.encode("utf-8")
        dtb = str(arr.dtype).encode("utf-8")
        h.update(struct.pack("<Q", len(kb)) + kb)
        h.update(struct.pack("<Q", len(dtb)) + dtb)
        h.update(struct.pack("<Q", arr.ndim))
        for dim_sz in arr.shape:
            h.update(struct.pack("<Q", int(dim_sz)))
        raw = arr.tobytes(order="C")
        h.update(struct.pack("<Q", len(raw)) + raw)
    return h.hexdigest()


def _serialize_episode_entry(
    ep: FieldEpisode,
    *,
    ep_idx: int,
    prefix: str,
    export_batch_id: str,
    certify_archive_source: bool,
    arrays_out: dict[str, np.ndarray],
) -> dict[str, Any]:
    OnlineFieldLearner._validate_episode_shapes(ep, ep_idx=ep_idx)
    src_id = _validate_non_empty_id(ep.source_id, field_name=f"episodes[{ep_idx}].source_id")
    if ep.time_index is None:
        raise ValueError(
            f"Episode {ep_idx}: time_index is required for archiving (refusing to fabricate zero-based timestamps)"
        )
    ti_cpu = ep.time_index.detach().cpu().contiguous()
    if ti_cpu.ndim != 1 or ti_cpu.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"Episode {ep_idx}: time_index must be a 1D integer tensor, got dtype={ti_cpu.dtype}, shape={tuple(ti_cpu.shape)}")
    ti_i64 = ti_cpu.to(torch.int64)
    if int(ti_i64.shape[0]) != int(ep.cv_obs.shape[1]):
        raise ValueError(f"Episode {ep_idx}: time_index length mismatch {int(ti_i64.shape[0])} != {int(ep.cv_obs.shape[1])}")
    if int(ti_i64.shape[0]) >= 2 and not bool((ti_i64[1:] > ti_i64[:-1]).all().item()):
        raise ValueError(f"Episode {ep_idx}: time_index must be strictly increasing along the acquisition timeline")

    B_ep, T_ep = int(ep.cv_obs.shape[0]), int(ep.cv_obs.shape[1])
    u_ids_out: Optional[list[str]] = None
    if ep.unit_ids is not None:
        if len(ep.unit_ids) != B_ep:
            raise ValueError(f"Episode {ep_idx}: unit_ids length {len(ep.unit_ids)} != batch size {B_ep}")
        u_ids_out = [_validate_non_empty_id(u, field_name=f"episodes[{ep_idx}].unit_ids") for u in ep.unit_ids]

    if ep.action_source == "executed_only" and ep.a_prop_can is not None:
        raise ValueError(f"Episode {ep_idx}: action_source='executed_only' cannot store a_prop_can")

    tensors_meta: dict[str, Optional[dict[str, Any]]] = {}
    for fname in (*_FIELD_EPISODE_TENSOR_FIELDS, *_FIELD_EPISODE_OPTIONAL_EXT_TENSOR_FIELDS):
        ten = ti_i64 if fname == "time_index" else getattr(ep, fname)
        if ten is None:
            if fname in _FIELD_EPISODE_TENSOR_FIELDS:
                tensors_meta[fname] = None
            continue
        arr = np.ascontiguousarray(ten.detach().cpu().numpy())
        if arr.dtype == object:
            raise ValueError(f"Episode {ep_idx}: tensor {fname!r} has object dtype (pickle-free archive required)")
        akey = f"{prefix}{fname}"
        arrays_out[akey] = arr
        tensors_meta[fname] = {
            "key": akey,
            "dtype": str(arr.dtype),
            "shape": [int(d) for d in arr.shape],
        }

    certified = bool(certify_archive_source) or (ep.source_id_origin in VERIFIED_PROVENANCE_ORIGINS)
    return {
        "units": str(ep.units),
        "source_id": src_id,
        "archive_source_origin": str(ep.source_id_origin),
        "certified_archive_source": certified,
        "export_batch_id": str(export_batch_id),
        "unit_ids": u_ids_out,
        "unit_ids_origin": str(ep.unit_ids_origin),
        "action_source": str(ep.action_source),
        "scale_mode": str(ep.scale_mode),
        "scale_verifiable": bool(ep.scale_verifiable),
        "zone_weight_source": str(ep.zone_weight_source),
        "num_units": B_ep,
        "num_steps": T_ep,
        "tensors": tensors_meta,
    }


def _episode_needs_zone_weight_v3(ep: FieldEpisode) -> bool:
    """Return True when archiving `ep` requires v3 `'zone_weight'` capability so pre-#345 readers cannot drop zone weights."""
    if ep.zone_weight_source == "hflash_tracking_only":
        return True
    if ep.zone_weight is not None and bool(((ep.cm > 0.5) & (ep.is_zon > 0.5)).any().item()):
        return True
    return False


def _atomic_write_npz(path: str | os.PathLike[str], arrays: Mapping[str, np.ndarray]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def save_field_episode(
    path: str | os.PathLike[str],
    episode: FieldEpisode,
    *,
    export_batch_id: Optional[str] = None,
    certify_archive_source: bool = False,
) -> dict[str, Any]:
    """Atomically write one `FieldEpisode` to a single checksummed, pickle-free `.npz` archive (#217).

    Preserves all numeric tensors (including fractional `cv_age_steps` and exact original `time_index`),
    observation units, unit IDs, acquisition `source_id`, provenance trust metadata, `action_source`,
    and assigns an independent per-export `export_batch_id`. Refuses missing `source_id` or missing
    `time_index` (never fills unknown timestamps with zero).
    """
    batch_id = (
        _validate_non_empty_id(export_batch_id, field_name="export_batch_id")
        if export_batch_id is not None
        else _new_export_batch_id()
    )
    arrays: dict[str, np.ndarray] = {}
    ep_meta = _serialize_episode_entry(
        episode,
        ep_idx=0,
        prefix="t_",
        export_batch_id=batch_id,
        certify_archive_source=certify_archive_source,
        arrays_out=arrays,
    )
    needs_scaled_v2 = (episode.scale_mode == "normalized_converted") or (episode.coord_scale is not None)
    needs_zone_v3 = _episode_needs_zone_weight_v3(episode)
    req_caps: list[str] = []
    if needs_scaled_v2:
        req_caps.append("coord_scale")
    if needs_zone_v3:
        req_caps.append("zone_weight")
    sv_out = (
        FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT
        if needs_zone_v3
        else (FIELD_EPISODE_ARCHIVE_VERSION_SCALED if needs_scaled_v2 else FIELD_EPISODE_ARCHIVE_VERSION)
    )
    meta_body: dict[str, Any] = {
        "schema": FIELD_EPISODE_ARCHIVE_SCHEMA,
        "schema_version": sv_out,
        "export_batch_id": batch_id,
        "episode": ep_meta,
    }
    if req_caps:
        meta_body["required_capabilities"] = req_caps
    sha = _archive_payload_sha256(meta_body, arrays)
    meta_full = {**meta_body, "payload_sha256": sha}
    meta_bytes = json.dumps(meta_full, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    arrays["__meta_utf8__"] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()
    _atomic_write_npz(path, arrays)
    return copy.deepcopy(meta_full)


def save_field_episodes(
    path: str | os.PathLike[str],
    episodes: Sequence[FieldEpisode],
    *,
    export_batch_id: Optional[str] = None,
    certify_archive_source: bool = False,
) -> dict[str, Any]:
    """Atomically write a sequence of `FieldEpisode` segments into one checksummed pickle-free `.npz` archive (#217)."""
    eps = tuple(episodes)
    if not eps:
        raise ValueError("save_field_episodes requires at least 1 FieldEpisode")
    batch_id = (
        _validate_non_empty_id(export_batch_id, field_name="export_batch_id")
        if export_batch_id is not None
        else _new_export_batch_id()
    )
    arrays: dict[str, np.ndarray] = {}
    ep_metas: list[dict[str, Any]] = []
    for idx, ep in enumerate(eps):
        ep_metas.append(
            _serialize_episode_entry(
                ep,
                ep_idx=idx,
                prefix=f"ep{idx}_t_",
                export_batch_id=f"{batch_id}:ep{idx}",
                certify_archive_source=certify_archive_source,
                arrays_out=arrays,
            )
        )
    needs_scaled_v2 = any((ep.scale_mode == "normalized_converted") or (ep.coord_scale is not None) for ep in eps)
    needs_zone_v3 = any(_episode_needs_zone_weight_v3(ep) for ep in eps)
    req_caps: list[str] = []
    if needs_scaled_v2:
        req_caps.append("coord_scale")
    if needs_zone_v3:
        req_caps.append("zone_weight")
    sv_out = (
        FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT
        if needs_zone_v3
        else (FIELD_EPISODE_ARCHIVE_VERSION_SCALED if needs_scaled_v2 else FIELD_EPISODE_ARCHIVE_VERSION)
    )
    meta_body: dict[str, Any] = {
        "schema": FIELD_EPISODES_ARCHIVE_SCHEMA,
        "schema_version": sv_out,
        "export_batch_id": batch_id,
        "episodes": ep_metas,
    }
    if req_caps:
        meta_body["required_capabilities"] = req_caps
    sha = _archive_payload_sha256(meta_body, arrays)
    meta_full = {**meta_body, "payload_sha256": sha}
    meta_bytes = json.dumps(meta_full, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    arrays["__meta_utf8__"] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()
    _atomic_write_npz(path, arrays)
    return copy.deepcopy(meta_full)


def _deserialize_episode_entry(
    ep_meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    ep_idx: int,
    allow_executed_only: bool,
    schema_version: int = FIELD_EPISODE_ARCHIVE_VERSION,
) -> FieldEpisode:
    if not isinstance(ep_meta, Mapping):
        raise ValueError(f"Episode {ep_idx}: invalid archive metadata entry")
    units = str(ep_meta.get("units", "")).strip().lower()
    if units not in ("normalized", "physical"):
        raise ValueError(f"Episode {ep_idx}: unsupported archived units={ep_meta.get('units')!r}")
    src_id = _validate_non_empty_id(ep_meta.get("source_id"), field_name=f"episodes[{ep_idx}].source_id")
    exp_batch_id = _validate_non_empty_id(
        ep_meta.get("export_batch_id"), field_name=f"episodes[{ep_idx}].export_batch_id"
    )
    act_src = str(ep_meta.get("action_source", "")).strip().lower()
    if act_src not in VALID_ACTION_SOURCES:
        raise ValueError(f"Episode {ep_idx}: unsupported archived action_source={ep_meta.get('action_source')!r}")
    if act_src == "executed_only" and not allow_executed_only:
        raise ValueError(
            f"Episode {ep_idx}: archived trajectory has action_source='executed_only' (no proposed or confirmed "
            f"command source); pass allow_executed_only=True to explicitly opt in"
        )
    arch_origin = str(ep_meta.get("archive_source_origin", "unspecified")).strip().lower()
    if arch_origin not in VALID_PROVENANCE_ORIGINS:
        raise ValueError(f"Episode {ep_idx}: unsupported archive_source_origin={arch_origin!r}")
    certified = bool(ep_meta.get("certified_archive_source", False))
    restored_origin = "archive" if (certified or arch_origin in VERIFIED_PROVENANCE_ORIGINS) else arch_origin

    raw_u_ids = ep_meta.get("unit_ids")
    unit_ids: Optional[tuple[str, ...]] = None
    if raw_u_ids is not None:
        if not isinstance(raw_u_ids, list):
            raise ValueError(f"Episode {ep_idx}: unit_ids must be a list or null")
        unit_ids = tuple(_validate_non_empty_id(u, field_name=f"episodes[{ep_idx}].unit_ids") for u in raw_u_ids)

    tensors_meta = ep_meta.get("tensors")
    if not isinstance(tensors_meta, Mapping):
        raise ValueError(f"Episode {ep_idx}: missing tensors manifest")
    kwargs: dict[str, Any] = {}
    for fname in (*_FIELD_EPISODE_TENSOR_FIELDS, *_FIELD_EPISODE_OPTIONAL_EXT_TENSOR_FIELDS):
        if fname not in tensors_meta:
            if fname in _FIELD_EPISODE_OPTIONAL_EXT_TENSOR_FIELDS:
                kwargs[fname] = None
                continue
            raise ValueError(f"Episode {ep_idx}: missing tensor manifest entry {fname!r}")
        spec = tensors_meta[fname]
        if spec is None:
            kwargs[fname] = None
            continue
        if not isinstance(spec, Mapping):
            raise ValueError(f"Episode {ep_idx}: invalid tensor manifest entry for {fname!r}")
        akey = str(spec.get("key", ""))
        if akey not in arrays:
            raise ValueError(f"Episode {ep_idx}: archive missing tensor array {akey!r} for field {fname!r}")
        arr = arrays[akey]
        if str(arr.dtype) != str(spec.get("dtype")):
            raise ValueError(
                f"Episode {ep_idx}: dtype mismatch for {fname!r}: archive={arr.dtype} != manifest={spec.get('dtype')}"
            )
        if [int(d) for d in arr.shape] != [int(d) for d in spec.get("shape", [])]:
            raise ValueError(
                f"Episode {ep_idx}: shape mismatch for {fname!r}: archive={list(arr.shape)} != manifest={spec.get('shape')}"
            )
        kwargs[fname] = torch.from_numpy(np.ascontiguousarray(arr).copy())

    if kwargs["time_index"] is None:
        raise ValueError(
            f"Episode {ep_idx}: archive missing time_index (refusing to zero-fill unknown acquisition timestamps)"
        )
    ti = kwargs["time_index"]
    if ti.ndim != 1 or ti.dtype != torch.int64:
        raise ValueError(f"Episode {ep_idx}: archived time_index must be 1D int64, got {ti.dtype} {tuple(ti.shape)}")
    if int(ti.shape[0]) >= 2 and not bool((ti[1:] > ti[:-1]).all().item()):
        raise ValueError(f"Episode {ep_idx}: archived time_index is not strictly increasing")

    required_non_none = _FIELD_EPISODE_TENSOR_FIELDS[:16]
    for req_f in required_non_none:
        if kwargs[req_f] is None:
            raise ValueError(f"Episode {ep_idx}: required tensor field {req_f!r} is null in archive")
    if act_src == "executed_only" and kwargs["a_prop_can"] is not None:
        raise ValueError(f"Episode {ep_idx}: action_source='executed_only' archive unexpectedly contains a_prop_can")

    raw_u_orig = ep_meta.get("unit_ids_origin")
    if raw_u_orig is not None:
        unit_ids_origin = str(raw_u_orig).strip().lower()
        if unit_ids_origin not in VALID_UNIT_ID_ORIGINS:
            raise ValueError(f"Episode {ep_idx}: unsupported unit_ids_origin={raw_u_orig!r}")
    else:
        unit_ids_origin = "caller" if unit_ids is not None else "auto"

    # Strict scale-provenance resolution on load (#236):
    # - Legacy v1 `normalized` archives missing `scale_mode`/`scale_verifiable` remain readable for
    #   inspection but NEVER default to `scale_verifiable=True` (marked `scale_mode='unknown', False`).
    # - Non-bool `scale_verifiable`, missing/invalid `coord_scale` when conversion is declared, or
    #   `coord_scale` in a v1 archive lacking v2 schema semantics all fail safe to `unknown` / `False`.
    raw_sm = ep_meta.get("scale_mode")
    raw_sv = ep_meta.get("scale_verifiable")
    cs_ten = kwargs.get("coord_scale")
    cm_ten = kwargs["cm"]
    yb_ten = kwargs["y_band"]

    def _cs_valid(ten: Any) -> bool:
        if ten is None or not torch.is_tensor(ten) or tuple(ten.shape) != tuple(yb_ten.shape):
            return False
        act = cm_ten > 0.5
        vals = ten[act] if bool(act.any()) else ten
        return bool(torch.isfinite(vals).all().item() and (vals > 0.0).all().item())

    if units == "physical":
        if raw_sm is not None and str(raw_sm).strip().lower() != "physical":
            resolved_sm, resolved_sv = "unknown", False
        elif raw_sv is None:
            resolved_sm, resolved_sv = "physical", True
        elif isinstance(raw_sv, bool):
            resolved_sm, resolved_sv = "physical", bool(raw_sv)
        else:
            resolved_sm, resolved_sv = "unknown", False
    else:
        sm_str = str(raw_sm).strip().lower() if isinstance(raw_sm, str) else None
        sv_is_true = isinstance(raw_sv, bool) and (raw_sv is True)
        if sm_str == "normalized_segmented" and sv_is_true and cs_ten is None:
            resolved_sm, resolved_sv = "normalized_segmented", True
        elif (
            sm_str == "normalized_converted"
            and sv_is_true
            and int(schema_version) >= FIELD_EPISODE_ARCHIVE_VERSION_SCALED
            and _cs_valid(cs_ten)
        ):
            resolved_sm, resolved_sv = "normalized_converted", True
        else:
            resolved_sm, resolved_sv = "unknown", False
            kwargs["coord_scale"] = None

    # Strict zone-weight provenance resolution on load (#345):
    # - Legacy v1/v2 archives missing `zone_weight` with active zero-priority zone rows load as
    #   `'legacy_ambiguous'` (NEVER silently coerced to 1.0!).
    # - Active zone weights or `'hflash_tracking_only'` require `schema_version >= 3`; malformed v1/v2
    #   archives carrying active zone weights without v3 fail safe to `'legacy_ambiguous'`.
    raw_zws = ep_meta.get("zone_weight_source")
    zw_ten = kwargs.get("zone_weight")
    is_zon_ten = kwargs["is_zon"]
    prio_ten = kwargs["prio"]
    has_active_zon = bool(((cm_ten > 0.5) & (is_zon_ten > 0.5)).any().item())
    has_zero_prio_zon = bool(((cm_ten > 0.5) & (is_zon_ten > 0.5) & (prio_ten <= 0.0)).any().item())

    def _zw_valid(ten: Any) -> bool:
        if ten is None or not torch.is_tensor(ten) or tuple(ten.shape) != tuple(prio_ten.shape):
            return False
        return bool(torch.isfinite(ten).all().item() and (ten >= 0.0).all().item())

    zws_str = str(raw_zws).strip().lower() if isinstance(raw_zws, str) else None
    if zw_ten is not None:
        if (
            _zw_valid(zw_ten)
            and (
                (not has_active_zon)
                or int(schema_version) >= FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT
            )
            and (zws_str in (None, "explicit", "shared_priority", "hflash_tracking_only"))
        ):
            resolved_zws = zws_str if zws_str is not None else "explicit"
        else:
            kwargs["zone_weight"] = None
            resolved_zws = "legacy_ambiguous" if has_active_zon else "shared_priority"
    else:
        if zws_str == "hflash_tracking_only":
            if int(schema_version) >= FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT:
                resolved_zws = "hflash_tracking_only"
            else:
                resolved_zws = "legacy_ambiguous" if has_active_zon else "shared_priority"
        elif zws_str == "shared_priority":
            resolved_zws = "shared_priority"
        elif zws_str == "legacy_ambiguous":
            resolved_zws = "legacy_ambiguous"
        elif zws_str is None:
            resolved_zws = "legacy_ambiguous" if has_zero_prio_zon else "shared_priority"
        else:
            # e.g. zws_str == "explicit" with missing tensor or invalid value -> fail safe
            resolved_zws = "legacy_ambiguous" if has_active_zon else "shared_priority"

    ep = FieldEpisode(
        **kwargs,
        units=units,
        source_id=src_id,
        unit_ids=unit_ids,
        source_id_origin=restored_origin,
        export_batch_id=exp_batch_id,
        action_source=act_src,
        unit_ids_origin=unit_ids_origin,
        zone_weight_source=resolved_zws,
        scale_mode=resolved_sm,
        scale_verifiable=resolved_sv,
    )
    OnlineFieldLearner._validate_episode_shapes(ep, ep_idx=ep_idx)
    if ep.unit_ids is not None and len(ep.unit_ids) != int(ep.cv_obs.shape[0]):
        raise ValueError(f"Episode {ep_idx}: unit_ids length {len(ep.unit_ids)} != batch size {int(ep.cv_obs.shape[0])}")
    return ep


def _load_verified_archive(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as npz:
        file_names = list(npz.files)
        if "__meta_utf8__" not in file_names:
            raise ValueError(
                "Legacy or raw tensor archive missing versioned '__meta_utf8__' metadata; "
                "reconstruct FieldEpisode from the original acquisition record instead of re-indexing raw tensors"
            )
        meta_arr = npz["__meta_utf8__"]
        if meta_arr.dtype != np.uint8 or meta_arr.ndim != 1:
            raise ValueError("Archive '__meta_utf8__' must be a 1D uint8 UTF-8 JSON byte array")
        try:
            meta = json.loads(meta_arr.tobytes().decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Archive '__meta_utf8__' is not valid UTF-8 JSON: {exc}") from exc
        if not isinstance(meta, dict):
            raise ValueError("Archive '__meta_utf8__' JSON root must be an object")
        sv = meta.get("schema_version")
        if isinstance(sv, bool) or sv not in (
            FIELD_EPISODE_ARCHIVE_VERSION,
            FIELD_EPISODE_ARCHIVE_VERSION_SCALED,
            FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT,
        ):
            raise ValueError(
                f"Unsupported FieldEpisode archive schema_version={sv!r} "
                f"(supported: {FIELD_EPISODE_ARCHIVE_VERSION}, {FIELD_EPISODE_ARCHIVE_VERSION_SCALED}, "
                f"{FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT})"
            )
        req_caps = meta.get("required_capabilities", [])
        if not isinstance(req_caps, list) or any(not isinstance(c, str) for c in req_caps):
            raise ValueError("Archive 'required_capabilities' must be a list of strings")
        unsupported_caps = [c for c in req_caps if c not in SUPPORTED_ARCHIVE_CAPABILITIES]
        if unsupported_caps:
            raise ValueError(f"Unsupported FieldEpisode archive capabilities: {unsupported_caps}")
        stored_sha = meta.get("payload_sha256")
        if not isinstance(stored_sha, str) or not stored_sha:
            raise ValueError("Archive metadata missing 'payload_sha256'")
        arrays: dict[str, np.ndarray] = {}
        for name in file_names:
            if name == "__meta_utf8__":
                continue
            arrays[name] = np.ascontiguousarray(npz[name])

    meta_body = {k: v for k, v in meta.items() if k != "payload_sha256"}
    calc_sha = _archive_payload_sha256(meta_body, arrays)
    if stored_sha != calc_sha:
        raise ValueError("FieldEpisode archive integrity check failed (payload_sha256 mismatch)")

    schema = meta.get("schema")
    if schema == FIELD_EPISODE_ARCHIVE_SCHEMA:
        entries = [meta.get("episode")]
    elif schema == FIELD_EPISODES_ARCHIVE_SCHEMA:
        raw_eps = meta.get("episodes")
        if not isinstance(raw_eps, list) or not raw_eps:
            raise ValueError("Multi-episode archive missing non-empty 'episodes' list")
        entries = raw_eps
    else:
        raise ValueError(f"Unsupported FieldEpisode archive schema={schema!r}")

    declared_keys: set[str] = set()
    for ent in entries:
        if not isinstance(ent, Mapping) or not isinstance(ent.get("tensors"), Mapping):
            raise ValueError("Archive episode manifest missing 'tensors' mapping")
        for spec in ent["tensors"].values():
            if spec is not None:
                if not isinstance(spec, Mapping) or not isinstance(spec.get("key"), str):
                    raise ValueError("Archive tensor manifest entry missing string 'key'")
                declared_keys.add(spec["key"])
    actual_keys = set(arrays.keys())
    if actual_keys != declared_keys:
        missing = sorted(declared_keys - actual_keys)
        extra = sorted(actual_keys - declared_keys)
        raise ValueError(f"FieldEpisode archive array keys mismatch (missing={missing[:5]}, extra={extra[:5]})")
    return meta, arrays


def load_field_episode(
    path: str | os.PathLike[str],
    *,
    allow_executed_only: bool = False,
) -> FieldEpisode:
    """Load and verify a single `FieldEpisode` from a versioned, checksummed, pickle-free `.npz` archive (#217/#236)."""
    meta, arrays = _load_verified_archive(path)
    schema = meta.get("schema")
    sv = int(meta["schema_version"])
    if schema == FIELD_EPISODE_ARCHIVE_SCHEMA:
        return _deserialize_episode_entry(
            meta["episode"], arrays, ep_idx=0, allow_executed_only=allow_executed_only, schema_version=sv
        )
    if schema == FIELD_EPISODES_ARCHIVE_SCHEMA:
        ep_list = meta["episodes"]
        if len(ep_list) != 1:
            raise ValueError(
                f"Archive contains {len(ep_list)} episodes (schema={schema!r}); use load_field_episodes() instead"
            )
        return _deserialize_episode_entry(
            ep_list[0], arrays, ep_idx=0, allow_executed_only=allow_executed_only, schema_version=sv
        )
    raise ValueError(f"Unsupported FieldEpisode archive schema={schema!r}")


def load_field_episodes(
    path: str | os.PathLike[str],
    *,
    allow_executed_only: bool = False,
) -> list[FieldEpisode]:
    """Load and verify one or more `FieldEpisode` objects from a versioned, checksummed, pickle-free `.npz` archive (#217/#236)."""
    meta, arrays = _load_verified_archive(path)
    schema = meta.get("schema")
    sv = int(meta["schema_version"])
    if schema == FIELD_EPISODE_ARCHIVE_SCHEMA:
        return [
            _deserialize_episode_entry(
                meta["episode"], arrays, ep_idx=0, allow_executed_only=allow_executed_only, schema_version=sv
            )
        ]
    if schema == FIELD_EPISODES_ARCHIVE_SCHEMA:
        return [
            _deserialize_episode_entry(
                ent, arrays, ep_idx=idx, allow_executed_only=allow_executed_only, schema_version=sv
            )
            for idx, ent in enumerate(meta["episodes"])
        ]
    raise ValueError(f"Unsupported FieldEpisode archive schema={schema!r}")


def reconstruct_normalized_episode_scale(
    episode: FieldEpisode,
    *,
    cv_scale: Optional[torch.Tensor] = None,
    coord_version: Optional[torch.Tensor] = None,
    band_rtol: float = 1e-5,
) -> FieldEpisode:
    """Independently rebuild per-channel scale segmentation for a historical normalized `FieldEpisode` (#236).

    Requires explicit per-step `cv_scale` (`(B, T, ncv)`, finite and strictly positive on active channels)
    and/or `coord_version` (`(B, T, ncv)` integer). Preserves all existing segment breaks in `episode.seg_id`,
    inserts per-channel segment breaks whenever `cv_scale` deviates from its segment-start value by more than
    `band_rtol` or `coord_version` changes, and returns a cloned verified `FieldEpisode` with
    `scale_mode='normalized_segmented'` and `scale_verifiable=True`.
    """
    if episode.units != "normalized":
        raise ValueError(f"reconstruct_normalized_episode_scale expects units='normalized', got {episode.units!r}")
    if cv_scale is None and coord_version is None:
        raise ValueError("reconstruct_normalized_episode_scale requires explicit cv_scale and/or coord_version")
    rtol = float(band_rtol)
    if not math.isfinite(rtol) or rtol < 0.0:
        raise ValueError(f"band_rtol must be finite and >= 0.0, got {band_rtol!r}")

    ep = episode.clone()
    B_ep, T_ep, ncv = int(ep.y_band.shape[0]), int(ep.y_band.shape[1]), int(ep.y_band.shape[2])
    cpu = torch.device("cpu")
    cm_cpu = ep.cm.detach().to(cpu) > 0.5

    sc_cpu: Optional[torch.Tensor] = None
    if cv_scale is not None:
        sc_cpu = cv_scale.detach().to(device=cpu, dtype=torch.float32)
        if tuple(sc_cpu.shape) != (B_ep, T_ep, ncv):
            raise ValueError(f"cv_scale shape {tuple(sc_cpu.shape)} != expected {(B_ep, T_ep, ncv)}")
        if bool(cm_cpu.any()):
            act_vals = sc_cpu[cm_cpu]
            if not bool(torch.isfinite(act_vals).all().item() and (act_vals > 0.0).all().item()):
                raise ValueError("cv_scale must be finite and strictly positive on all active channels")

    ver_cpu: Optional[torch.Tensor] = None
    if coord_version is not None:
        ver_cpu = coord_version.detach().to(device=cpu, dtype=torch.int64)
        if tuple(ver_cpu.shape) != (B_ep, T_ep, ncv):
            raise ValueError(f"coord_version shape {tuple(ver_cpu.shape)} != expected {(B_ep, T_ep, ncv)}")

    if ep.seg_id is None:
        base_seg = torch.zeros((B_ep, T_ep, ncv), dtype=torch.long, device=cpu)
    elif ep.seg_id.ndim == 2:
        base_seg = ep.seg_id.detach().to(device=cpu, dtype=torch.long).unsqueeze(-1).expand(B_ep, T_ep, ncv).clone()
    else:
        base_seg = ep.seg_id.detach().to(device=cpu, dtype=torch.long).clone()

    new_seg = torch.zeros((B_ep, T_ep, ncv), dtype=torch.long, device=cpu)
    cur_seg = torch.zeros((B_ep, ncv), dtype=torch.long, device=cpu)
    seg_sc0: Optional[torch.Tensor] = None
    seg_sc_valid = torch.zeros((B_ep, ncv), dtype=torch.bool, device=cpu)
    seg_v0: Optional[torch.Tensor] = None
    seg_v_valid = torch.zeros((B_ep, ncv), dtype=torch.bool, device=cpu)

    for t in range(T_ep):
        act_t = cm_cpu[:, t]
        ext_break = (base_seg[:, t] != base_seg[:, t - 1]) if t > 0 else torch.zeros_like(act_t)
        sc_break = torch.zeros_like(act_t)
        if sc_cpu is not None:
            sc_t = sc_cpu[:, t]
            if seg_sc0 is None:
                seg_sc0 = sc_t.clone()
                seg_sc_valid = act_t.clone()
            else:
                tol_c = rtol * seg_sc0.clamp_min(1e-12)
                sc_break = act_t & seg_sc_valid & ((sc_t - seg_sc0).abs() > tol_c)
        v_break = torch.zeros_like(act_t)
        if ver_cpu is not None:
            v_t = ver_cpu[:, t]
            if seg_v0 is None:
                seg_v0 = v_t.clone()
                seg_v_valid = act_t.clone()
            else:
                v_break = act_t & seg_v_valid & (v_t != seg_v0)

        brk = ext_break | sc_break | v_break
        if t > 0 and bool(brk.any()):
            cur_seg = torch.where(brk, cur_seg + 1, cur_seg)
        if sc_cpu is not None and seg_sc0 is not None:
            sc_t = sc_cpu[:, t]
            reset_sc = brk | (act_t & (~seg_sc_valid))
            if bool(reset_sc.any()):
                seg_sc0 = torch.where(reset_sc, sc_t, seg_sc0)
                seg_sc_valid = torch.where(brk, act_t, seg_sc_valid | act_t)
        if ver_cpu is not None and seg_v0 is not None:
            v_t = ver_cpu[:, t]
            reset_v = brk | (act_t & (~seg_v_valid))
            if bool(reset_v.any()):
                seg_v0 = torch.where(reset_v, v_t, seg_v0)
                seg_v_valid = torch.where(brk, act_t, seg_v_valid | act_t)
        new_seg[:, t] = cur_seg

    return replace(
        ep,
        seg_id=new_seg,
        coord_scale=None,
        scale_mode="normalized_segmented",
        scale_verifiable=True,
    )


class FieldTelemetryRecorder:
    """Records live closed-loop trajectories strictly from public `Obs` + executed `act_pub`.

    Maintains:
      - Explicit `units` (`'normalized'` or `'physical'`) for observation encoding (#175).
      - Setpoint-invariant same-coordinate process offsets (`coord_offset`) and segment IDs (`seg_id`)
        so multi-step process-response labels never mix `-Δr/s` across setpoint changes or scale breaks (#163).
      - Optional separation between controller-proposed action (`proposed_act`, updating `_prev_act` for
        `pa_can`/`act_slip`) and actually executed `act_pub` (#173), plus explicit `action_source` tagging (#217).
      - Explicit distinction between stable upstream acquisition `source_id` (`source_id_origin='caller'`) vs
        per-buffer ephemeral UUID (`source_id_origin='ephemeral'`), independent per-export `export_batch_id`,
        and preserved original step indices via `time_offset` / per-step `step_index` (#217).
    """

    def __init__(
        self,
        *,
        units: str = "normalized",
        band_rtol: float = 1e-5,
        source_id: Optional[str] = None,
        unit_ids: Optional[Sequence[str]] = None,
        time_offset: int = 0,
        action_source: Optional[str] = None,
        constant_physical_tol: bool = False,
        zone_weight_source: Optional[str] = None,
    ) -> None:
        u_mode = str(units).strip().lower()
        if u_mode not in ("normalized", "physical"):
            raise ValueError(f"Unsupported units={units!r}; expected 'normalized' or 'physical'")
        rtol = float(band_rtol)
        if not math.isfinite(rtol) or rtol < 0.0:
            raise ValueError(f"band_rtol must be finite and >= 0.0, got {band_rtol!r}")
        if isinstance(time_offset, bool) or not isinstance(time_offset, int):
            raise ValueError(f"time_offset must be an integer, got {time_offset!r}")
        explicit_act_src: Optional[str] = None
        if action_source is not None:
            explicit_act_src = str(action_source).strip().lower()
            if explicit_act_src not in VALID_ACTION_SOURCES:
                raise ValueError(
                    f"Unsupported action_source={action_source!r}; expected one of {VALID_ACTION_SOURCES}"
                )
        explicit_zw_src: Optional[str] = None
        if zone_weight_source is not None:
            explicit_zw_src = str(zone_weight_source).strip().lower()
            if explicit_zw_src not in ("shared_priority", "hflash_tracking_only"):
                raise ValueError(
                    f"FieldTelemetryRecorder zone_weight_source must be 'shared_priority' or "
                    f"'hflash_tracking_only' (or None to read obs['cv_zone_weight']), got {zone_weight_source!r}"
                )
        self.units: str = u_mode
        self.band_rtol: float = rtol
        self.constant_physical_tol: bool = bool(constant_physical_tol)
        if source_id is not None:
            self._explicit_source_id: Optional[str] = _validate_non_empty_id(source_id, field_name="source_id")
            self.source_id: str = self._explicit_source_id
            self.source_id_origin: str = "caller"
        else:
            self._explicit_source_id = None
            self.source_id = uuid.uuid4().hex
            self.source_id_origin = "ephemeral"
        self.unit_ids: Optional[tuple[str, ...]] = tuple(str(u) for u in unit_ids) if unit_ids is not None else None
        self._time_offset: int = int(time_offset)
        self._time_indices: list[int] = []
        self._explicit_action_source: Optional[str] = explicit_act_src
        self._explicit_zone_weight_source: Optional[str] = explicit_zw_src
        self._any_explicit_zone_weight: bool = False
        self._all_explicit_zone_weight: bool = True
        self._any_proposed_supplied: bool = False
        self._all_proposed_supplied: bool = True
        self._steps: list[dict[str, torch.Tensor]] = []
        self._prev_act: Optional[torch.Tensor] = None
        self._coord_offset: Optional[torch.Tensor] = None
        self._seg_band0: Optional[torch.Tensor] = None
        self._seg_band_valid: Optional[torch.Tensor] = None
        self._seg_tol0: Optional[torch.Tensor] = None
        self._seg_tol_valid: Optional[torch.Tensor] = None
        self._seg_scale0: Optional[torch.Tensor] = None
        self._seg_scale_valid: Optional[torch.Tensor] = None
        self._seg_coord_ver0: Optional[torch.Tensor] = None
        self._seg_coord_ver_valid: Optional[torch.Tensor] = None
        self._scale_verifiable: bool = True
        self._has_coord_scale: bool = False
        self._chan_seg_id: Optional[torch.Tensor] = None
        self._global_seg_id: int = 0

    def reset(
        self,
        *,
        units: Optional[str] = None,
        source_id: Optional[str] = None,
        unit_ids: Optional[Sequence[str]] = None,
        time_offset: int = 0,
        action_source: Optional[str] = None,
        constant_physical_tol: Optional[bool] = None,
    ) -> None:
        if units is not None:
            u_mode = str(units).strip().lower()
            if u_mode not in ("normalized", "physical"):
                raise ValueError(f"Unsupported units={units!r}; expected 'normalized' or 'physical'")
            self.units = u_mode
        if constant_physical_tol is not None:
            self.constant_physical_tol = bool(constant_physical_tol)
        if isinstance(time_offset, bool) or not isinstance(time_offset, int):
            raise ValueError(f"time_offset must be an integer, got {time_offset!r}")
        if action_source is not None:
            act_src = str(action_source).strip().lower()
            if act_src not in VALID_ACTION_SOURCES:
                raise ValueError(
                    f"Unsupported action_source={action_source!r}; expected one of {VALID_ACTION_SOURCES}"
                )
            self._explicit_action_source = act_src
        if source_id is not None:
            self._explicit_source_id = _validate_non_empty_id(source_id, field_name="source_id")
            self.source_id = self._explicit_source_id
            self.source_id_origin = "caller"
        else:
            self._explicit_source_id = None
            self.source_id = uuid.uuid4().hex
            self.source_id_origin = "ephemeral"
        if unit_ids is not None:
            self.unit_ids = tuple(str(u) for u in unit_ids)
        self._time_offset = int(time_offset)
        self._time_indices.clear()
        self._any_explicit_zone_weight = False
        self._all_explicit_zone_weight = True
        self._any_proposed_supplied = False
        self._all_proposed_supplied = True
        self._steps.clear()
        self._prev_act = None
        self._coord_offset = None
        self._seg_band0 = None
        self._seg_band_valid = None
        self._seg_tol0 = None
        self._seg_tol_valid = None
        self._seg_scale0 = None
        self._seg_scale_valid = None
        self._seg_coord_ver0 = None
        self._seg_coord_ver_valid = None
        self._scale_verifiable = True
        self._has_coord_scale = False
        self._chan_seg_id = None
        self._global_seg_id = 0

    def new_segment(self, *, reset_prev_act: bool = False) -> None:
        """Start a new global continuous-scale telemetry segment across all plants & channels."""
        if self._chan_seg_id is not None:
            self._global_seg_id = int(self._chan_seg_id.max().item()) + 1
            self._chan_seg_id = None
        else:
            self._global_seg_id += 1
        self._coord_offset = None
        self._seg_band0 = None
        self._seg_band_valid = None
        self._seg_tol0 = None
        self._seg_tol_valid = None
        self._seg_scale0 = None
        self._seg_scale_valid = None
        self._seg_coord_ver0 = None
        self._seg_coord_ver_valid = None
        if reset_prev_act:
            self._prev_act = None

    @torch.no_grad()
    def record(
        self,
        obs: Obs,
        act_pub: torch.Tensor,
        *,
        proposed_act: Optional[torch.Tensor] = None,
        discontinuity: bool = False,
        step_index: Optional[int] = None,
        cv_scale: Optional[torch.Tensor] = None,
        coord_version: Optional[torch.Tensor] = None,
    ) -> float:
        if self._explicit_action_source == "executed_only" and proposed_act is not None:
            raise ValueError("FieldTelemetryRecorder(action_source='executed_only') cannot accept proposed_act")
        if self._explicit_action_source == "confirmed_command" and proposed_act is not None:
            raise ValueError("FieldTelemetryRecorder(action_source='confirmed_command') cannot accept proposed_act")
        if self._explicit_action_source == "proposed_and_executed" and proposed_act is None:
            raise ValueError("FieldTelemetryRecorder(action_source='proposed_and_executed') requires proposed_act")

        if step_index is None:
            cur_step = self._time_offset if not self._time_indices else (self._time_indices[-1] + 1)
            time_gap = False
        else:
            if isinstance(step_index, bool) or not isinstance(step_index, int):
                raise ValueError(f"step_index must be an integer, got {step_index!r}")
            cur_step = int(step_index)
            if self._time_indices and cur_step <= self._time_indices[-1]:
                raise ValueError(
                    f"step_index must be strictly increasing ({cur_step} <= previous {self._time_indices[-1]})"
                )
            time_gap = bool(self._time_indices and cur_step > self._time_indices[-1] + 1)

        cpu = torch.device("cpu")
        if discontinuity or time_gap:
            self.new_segment(reset_prev_act=False)
        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs_m2(
            obs, self._prev_act, device=cpu, dtype=torch.float32, units=self.units
        )
        act_t = act_pub.detach().to(device=cpu, dtype=torch.float32)
        prop_t = proposed_act.detach().to(device=cpu, dtype=torch.float32) if proposed_act is not None else act_t
        unbatched = cv_f.ndim == 2
        if unbatched:
            cv_f, mv_f, pair, cm, mm, s_sign = cv_f[None], mv_f[None], pair[None], cm[None], mm[None], s_sign[None]
            act_t = act_t[None] if act_t.ndim == 1 else act_t
            prop_t = prop_t[None] if prop_t.ndim == 1 else prop_t

        a_can = (act_t * s_sign * mm).clamp(-1.0, 1.0)
        a_prop_can = (prop_t * s_sign * mm).clamp(-1.0, 1.0)
        g = lambda k: _to_tensor(obs[k], cpu, torch.float32)  # noqa: E731
        y = g("cv_value")
        tgt = g("cv_target")
        prev_tgt = g("cv_prev_target")
        lo = g("cv_lo")
        hi = g("cv_hi")
        band_raw = g("cv_band")
        band = band_raw.clamp_min(1e-12)
        has_tol = "cv_tol" in obs
        tol_raw = _to_tensor(obs["cv_tol"], cpu, torch.float32) if has_tol else band_raw
        tol = tol_raw.clamp_min(1e-12)
        exp_scale_src = cv_scale if cv_scale is not None else obs.get("cv_scale")
        exp_scale_raw = _to_tensor(exp_scale_src, cpu, torch.float32) if exp_scale_src is not None else None
        coord_ver_src = coord_version if coord_version is not None else obs.get("cv_coord_version")
        coord_ver_raw = _to_tensor(coord_ver_src, cpu, torch.int64) if coord_ver_src is not None else None
        is_trk = g("cv_is_tracked")
        is_zon = g("cv_is_zone")
        is_dv = _to_tensor(obs["cv_is_dv"], cpu, torch.float32) if "cv_is_dv" in obs else torch.zeros_like(is_trk)
        known = (g("cv_known") > 0.5).float()
        prio = g("cv_priority").clamp_min(0.0)
        has_explicit_zw = ("cv_zone_weight" in obs) and (obs["cv_zone_weight"] is not None)
        zon_w_raw = _to_tensor(obs["cv_zone_weight"], cpu, torch.float32).clamp_min(0.0) if has_explicit_zw else None
        age_raw = _to_tensor(obs["cv_age"], cpu, torch.float32) if "cv_age" in obs else torch.zeros_like(y)
        dt_raw = _to_tensor(obs["dt"], cpu, torch.float32) if "dt" in obs else None
        if unbatched:
            y, tgt, prev_tgt, lo, hi, band_raw, band, tol_raw, tol = (
                y[None], tgt[None], prev_tgt[None], lo[None], hi[None], band_raw[None], band[None], tol_raw[None], tol[None]
            )
            is_trk, is_zon, is_dv, known, prio, age_raw = (
                is_trk[None], is_zon[None], is_dv[None], known[None], prio[None], age_raw[None]
            )
            if zon_w_raw is not None and zon_w_raw.ndim == 1:
                zon_w_raw = zon_w_raw[None]
            if exp_scale_raw is not None and exp_scale_raw.ndim == 1:
                exp_scale_raw = exp_scale_raw[None]
            if coord_ver_raw is not None and coord_ver_raw.ndim == 1:
                coord_ver_raw = coord_ver_raw[None]
        not_dv = (1.0 - is_dv).clamp(0.0, 1.0)
        if has_explicit_zw and zon_w_raw is not None:
            zon_w_t: Optional[torch.Tensor] = (zon_w_raw * cm * is_zon * not_dv).clamp_min(0.0)
            self._any_explicit_zone_weight = True
        else:
            zon_w_t = None
            self._all_explicit_zone_weight = False
        if self.units == "physical" and dt_raw is not None:
            if dt_raw.ndim == 0:
                dt_b = dt_raw.reshape(1, 1)
            elif dt_raw.ndim == 1:
                dt_b = dt_raw.reshape(-1, 1)
            else:
                dt_b = dt_raw
            age_steps = age_raw / dt_b.clamp_min(1e-12)
        else:
            age_steps = age_raw

        # Maintain strictly per-(plant, channel) segment IDs (#180/#232) so an engineering-unit
        # change, scale jump, slow cumulative scale drift, or coordinate-version change on one
        # channel/plant never corrupts labels or forces a whole-plant break on unchanged channels.
        if self._chan_seg_id is None or self._chan_seg_id.shape != band.shape:
            if self._chan_seg_id is not None:
                self._global_seg_id = int(self._chan_seg_id.max().item()) + 1
            self._chan_seg_id = torch.full(band.shape, int(self._global_seg_id), dtype=torch.long, device=cpu)
            self._seg_band0 = None
            self._seg_band_valid = None
            self._seg_tol0 = None
            self._seg_tol_valid = None
            self._seg_scale0 = None
            self._seg_scale_valid = None
            self._seg_coord_ver0 = None
            self._seg_coord_ver_valid = None

        active = cm > 0.5
        coord_scale_t: Optional[torch.Tensor] = None

        # Optional per-channel coordinate version check (both units modes, #232)
        ver_changed = torch.zeros_like(active)
        if coord_ver_raw is not None:
            if (
                self._seg_coord_ver0 is None
                or self._seg_coord_ver_valid is None
                or self._seg_coord_ver0.shape != coord_ver_raw.shape
            ):
                self._seg_coord_ver0 = coord_ver_raw.clone()
                self._seg_coord_ver_valid = active.clone()
            else:
                ver_changed = active & self._seg_coord_ver_valid & (coord_ver_raw != self._seg_coord_ver0)
                newly_v = active & (~self._seg_coord_ver_valid)
                if bool(newly_v.any()):
                    self._seg_coord_ver0 = torch.where(newly_v, coord_ver_raw, self._seg_coord_ver0)
                    self._seg_coord_ver_valid = self._seg_coord_ver_valid | newly_v

        # Per-channel band baseline check (physical `cv_band` or custom normalized `cv_band`)
        band_changed = torch.zeros_like(active)
        if self._seg_band0 is None or self._seg_band_valid is None or self._seg_band0.shape != band.shape:
            self._seg_band0 = band.clone()
            self._seg_band_valid = active.clone()
        else:
            tol_chan = float(self.band_rtol) * self._seg_band0.clamp_min(1e-12)
            band_changed = (
                active
                & self._seg_band_valid
                & (
                    ((band - self._seg_band0).abs() > tol_chan)
                    | (~torch.isfinite(band_raw))
                    | (band_raw <= 0.0)
                    | (~torch.isfinite(self._seg_band0))
                )
            )
            newly_active = active & (~self._seg_band_valid)
            if bool(newly_active.any()):
                self._seg_band0 = torch.where(newly_active, band, self._seg_band0)
                self._seg_band_valid = self._seg_band_valid | newly_active

        if self.units == "physical":
            changed = band_changed | ver_changed
            if bool(changed.any()):
                self._chan_seg_id = torch.where(changed, self._chan_seg_id + 1, self._chan_seg_id)
                self._seg_band0 = torch.where(changed, band, self._seg_band0)
                if coord_ver_raw is not None and self._seg_coord_ver0 is not None:
                    self._seg_coord_ver0 = torch.where(changed, coord_ver_raw, self._seg_coord_ver0)
            coord_off = (tgt / band) * cm
        else:
            # Normalized mode (#163/#232): observe unclamped `cv_tol` (and optional `cv_scale`/`coord_version`)
            # per channel against segment-start baselines so abrupt jumps & slow cumulative scale drift never
            # mix coordinates across scales. Refuse unverifiable normalized streams lacking any scale cue.
            if (not has_tol) and (exp_scale_raw is None) and (coord_ver_raw is None):
                if bool(active.any()):
                    self._scale_verifiable = False
            if self.constant_physical_tol and (not has_tol):
                if bool(active.any()):
                    self._scale_verifiable = False

            exp_scale_changed = torch.zeros_like(active)
            if exp_scale_raw is not None:
                exp_scale_clamped = exp_scale_raw.clamp_min(1e-12)
                if (
                    self._seg_scale0 is None
                    or self._seg_scale_valid is None
                    or self._seg_scale0.shape != exp_scale_clamped.shape
                ):
                    self._seg_scale0 = exp_scale_clamped.clone()
                    self._seg_scale_valid = active.clone()
                else:
                    sc_tol = float(self.band_rtol) * self._seg_scale0.clamp_min(1e-12)
                    exp_scale_changed = (
                        active
                        & self._seg_scale_valid
                        & (
                            ((exp_scale_clamped - self._seg_scale0).abs() > sc_tol)
                            | (~torch.isfinite(exp_scale_raw))
                            | (exp_scale_raw <= 0.0)
                            | (~torch.isfinite(self._seg_scale0))
                        )
                    )
                    newly_sc = active & (~self._seg_scale_valid)
                    if bool(newly_sc.any()):
                        self._seg_scale0 = torch.where(newly_sc, exp_scale_clamped, self._seg_scale0)
                        self._seg_scale_valid = self._seg_scale_valid | newly_sc

            tol_bad = active & ((~torch.isfinite(tol_raw)) | (tol_raw <= 0.0)) if has_tol else torch.zeros_like(active)
            tol_changed = torch.zeros_like(active)
            if has_tol:
                if self._seg_tol0 is None or self._seg_tol_valid is None or self._seg_tol0.shape != tol.shape:
                    self._seg_tol0 = tol.clone()
                    self._seg_tol_valid = active.clone()
                else:
                    t_rtol = float(self.band_rtol) * self._seg_tol0.clamp_min(1e-12)
                    tol_changed = (
                        active
                        & self._seg_tol_valid
                        & (
                            ((tol - self._seg_tol0).abs() > t_rtol)
                            | tol_bad
                            | (~torch.isfinite(self._seg_tol0))
                        )
                    )
                    newly_t = active & (~self._seg_tol_valid)
                    if bool(newly_t.any()):
                        self._seg_tol0 = torch.where(newly_t, tol, self._seg_tol0)
                        self._seg_tol_valid = self._seg_tol_valid | newly_t

            if self.constant_physical_tol and has_tol and self._seg_tol0 is not None:
                # Opt-in constant physical engineering tolerance: recover exact relative scale ratio
                # `r_t = s_t / s_0 = tol_0 / tol_t` from unclamped raw `cv_tol` without segmenting on
                # smooth/abrupt scale changes (still breaking on band/version/non-finite anomalies).
                hard_changed = band_changed | ver_changed | tol_bad
                if bool(hard_changed.any()):
                    self._chan_seg_id = torch.where(hard_changed, self._chan_seg_id + 1, self._chan_seg_id)
                    self._seg_band0 = torch.where(hard_changed, band, self._seg_band0)
                    self._seg_tol0 = torch.where(hard_changed, tol, self._seg_tol0)
                    if coord_ver_raw is not None and self._seg_coord_ver0 is not None:
                        self._seg_coord_ver0 = torch.where(hard_changed, coord_ver_raw, self._seg_coord_ver0)
                    if exp_scale_raw is not None and self._seg_scale0 is not None:
                        self._seg_scale0 = torch.where(hard_changed, exp_scale_raw.clamp_min(1e-12), self._seg_scale0)
                r_t = torch.where(active, self._seg_tol0 / tol.clamp_min(1e-12), torch.ones_like(tol))
                if self._coord_offset is None or self._coord_offset.shape != y.shape:
                    self._coord_offset = torch.zeros_like(y)
                else:
                    step_off = self._coord_offset + (((tgt - prev_tgt) / band) * r_t) * cm
                    self._coord_offset = torch.where(hard_changed, torch.zeros_like(y), step_off)
                coord_off = self._coord_offset.clone()
                coord_scale_t = r_t.clone()
                self._has_coord_scale = True
            else:
                # Conservative default: any per-channel change in `cv_tol`, `cv_band`, `cv_scale`, or
                # `coord_version` breaks ONLY that channel's segment so cross-scale pairs are excluded
                # identically to physical-unit recordings.
                changed = band_changed | tol_changed | exp_scale_changed | ver_changed
                if bool(changed.any()):
                    self._chan_seg_id = torch.where(changed, self._chan_seg_id + 1, self._chan_seg_id)
                    self._seg_band0 = torch.where(changed, band, self._seg_band0)
                    if has_tol and self._seg_tol0 is not None:
                        self._seg_tol0 = torch.where(changed, tol, self._seg_tol0)
                    if exp_scale_raw is not None and self._seg_scale0 is not None:
                        self._seg_scale0 = torch.where(changed, exp_scale_raw.clamp_min(1e-12), self._seg_scale0)
                    if coord_ver_raw is not None and self._seg_coord_ver0 is not None:
                        self._seg_coord_ver0 = torch.where(changed, coord_ver_raw, self._seg_coord_ver0)
                if self._coord_offset is None or self._coord_offset.shape != y.shape:
                    self._coord_offset = torch.zeros_like(y)
                else:
                    step_off = self._coord_offset + ((tgt - prev_tgt) / band) * cm
                    self._coord_offset = torch.where(changed, torch.zeros_like(y), step_off)
                coord_off = self._coord_offset.clone()

        seg_t = self._chan_seg_id.clone()
        cost = public_step_cost(
            obs,
            act_t[0] if unbatched else act_t,
            zone_weight_source=self._explicit_zone_weight_source,
        )
        cost_b = cost.reshape(1) if unbatched else cost.reshape(-1)
        # Clone every recorded tensor before returning so caller-reused input buffers can NEVER mutate
        # already-recorded telemetry history (#188).
        row = {
            "cv_obs": cv_f,
            "mv_obs": mv_f,
            "pair": pair,
            "cm": cm,
            "mm": mm,
            "a_can": a_can,
            "a_prop_can": a_prop_can,
            "y_band": (y - tgt) / band,
            "tgt_band": tgt / band,
            "coord_offset": coord_off,
            "seg_id": seg_t,
            "lo_rel_b": (lo - tgt) / band,
            "hi_rel_b": (hi - tgt) / band,
            "band_over_tol": (band / tol).clamp(1.0, 200.0),
            "raw_band_over_tol": (band / tol),
            "is_trk": is_trk,
            "is_zon": is_zon,
            "known": known,
            "prio": prio,
            "cv_age_steps": age_steps,
            "step_cost": cost_b.to(cpu),
        }
        if coord_scale_t is not None:
            row["coord_scale"] = coord_scale_t
        if zon_w_t is not None:
            row["zone_weight"] = zon_w_t
        self._steps.append({k: v.detach().clone() for k, v in row.items()})
        self._time_indices.append(cur_step)
        if proposed_act is not None:
            self._any_proposed_supplied = True
        else:
            self._all_proposed_supplied = False
        self._prev_act = (prop_t[0] if unbatched else prop_t).detach().clone()
        return float(cost_b.mean().item())

    def build_episode(self, *, export_batch_id: Optional[str] = None) -> FieldEpisode:
        if not self._steps:
            raise ValueError("FieldTelemetryRecorder has no recorded steps")
        keys = self._steps[0].keys()
        stacked: dict[str, Any] = {
            k: torch.stack([s[k] for s in self._steps], dim=1)
            for k in keys
            if k not in ("coord_scale", "zone_weight")
        }
        if self._has_coord_scale and all("coord_scale" in s for s in self._steps):
            stacked["coord_scale"] = torch.stack([s["coord_scale"] for s in self._steps], dim=1)
        else:
            stacked["coord_scale"] = None
        if self._any_explicit_zone_weight and self._all_explicit_zone_weight and all("zone_weight" in s for s in self._steps):
            stacked["zone_weight"] = torch.stack([s["zone_weight"] for s in self._steps], dim=1)
            ep_zw_src: Optional[str] = "explicit"
        elif self._explicit_zone_weight_source is not None:
            stacked["zone_weight"] = None
            ep_zw_src = self._explicit_zone_weight_source
        else:
            stacked["zone_weight"] = None
            ep_zw_src = None  # FieldEpisode.__post_init__ resolves 'shared_priority' vs 'legacy_ambiguous'
        B_ep = int(stacked["cv_obs"].shape[0])
        if self.unit_ids is not None:
            if len(self.unit_ids) != B_ep:
                raise ValueError(
                    f"FieldTelemetryRecorder unit_ids length {len(self.unit_ids)} != recorded batch size {B_ep}"
                )
            u_ids: Optional[tuple[str, ...]] = tuple(str(u) for u in self.unit_ids)
            u_ids_origin = "caller"
        else:
            u_ids = None
            u_ids_origin = "auto"
        if self._explicit_action_source is not None:
            act_src = self._explicit_action_source
        elif self._any_proposed_supplied and self._all_proposed_supplied:
            act_src = "proposed_and_executed"
        else:
            act_src = "confirmed_command"
        if act_src == "executed_only":
            stacked["a_prop_can"] = None
        batch_id = (
            _validate_non_empty_id(export_batch_id, field_name="export_batch_id")
            if export_batch_id is not None
            else _new_export_batch_id()
        )
        if self.units == "physical":
            ep_scale_mode = "physical"
            ep_scale_verifiable = bool(self._scale_verifiable)
        elif not self._scale_verifiable:
            ep_scale_mode = "unknown"
            ep_scale_verifiable = False
            stacked["coord_scale"] = None
        elif stacked["coord_scale"] is not None:
            ep_scale_mode = "normalized_converted"
            ep_scale_verifiable = True
        else:
            ep_scale_mode = "normalized_segmented"
            ep_scale_verifiable = True
        return FieldEpisode(
            **stacked,
            units=self.units,
            source_id=self.source_id,
            unit_ids=u_ids,
            time_index=torch.tensor(self._time_indices, dtype=torch.long),
            source_id_origin=self.source_id_origin,
            export_batch_id=batch_id,
            action_source=act_src,
            unit_ids_origin=u_ids_origin,
            zone_weight_source=ep_zw_src,
            scale_mode=ep_scale_mode,
            scale_verifiable=ep_scale_verifiable,
        )


@dataclass
class FieldAdaptReport:
    promoted: bool
    reason: str
    ttt_loss_before: float
    ttt_loss_after: float
    val_ttt_before: float
    val_ttt_after: float
    imag_cost_before: float
    imag_cost_after: float
    mean_delta_a: float
    n_episodes: int
    n_steps: int
    holdout_verified: bool = True
    val_steps: int = 0
    val_response_pairs: int = 0
    val_unique_samples: int = 0
    val_covered_channels: int = 0
    val_active_channels: int = 0
    val_covered_units: int = 0
    val_active_units: int = 0
    val_unit_coverage: list[dict[str, Any]] = field(default_factory=list)
    cross_episode_independence_verified: bool = True
    cross_call_provenance_verified: bool = True
    source_id_origins: list[str] = field(default_factory=list)
    val_reused_samples: int = 0
    val_reused_samples_verified: bool = True
    val_ancestor_trained_samples: int = 0
    val_conflicting_records: list[dict[str, Any]] = field(default_factory=list)
    action_evidence_verified: bool = True
    action_excitation_max: float = 0.0
    val_mean_delta_a: float = 0.0
    val_max_delta_a: float = 0.0
    policy_value_verified: bool = False
    adapter_version: int = 0
    commit_id: str = ""
    publish_id: str = ""
    request_key: Optional[str] = None


class IdempotencyConflictError(ValueError):
    """Raised when an existing caller `commit_id`/`idempotency_key` is reused with different inputs or settings (#197)."""


@dataclass(frozen=True)
class ExportedDeployController:
    """Deploy controller atomically bound to the exact snapshot version & server publish token it was built from (#197)."""

    controller: Any
    adapter_version: int
    publish_id: str
    commit_id: str
    request_key: Optional[str] = None


@dataclass(frozen=True)
class _IdempotencyRecord:
    """Committed caller retry key -> canonical request digest & immutable decision report (#197)."""

    user_key: str
    request_digest: str
    report: FieldAdaptReport


@dataclass(frozen=True)
class _PublishedAdapterSnapshot:
    """Immutable published adapter generation for single-reference atomic publish & rollback (#195/#197)."""

    version: int
    publish_id: str
    request_key: Optional[str]
    net: AIOM2Net
    ttt_head: nn.Module
    lora_state: dict[str, torch.Tensor]
    ttt_state: dict[str, torch.Tensor]
    last_candidate_lora: dict[str, torch.Tensor]
    trained_keys: frozenset[tuple[str, str, int | float]]
    seen_val_sample_keys: frozenset[tuple[str, str, int, int | float]]
    history: tuple[FieldAdaptReport, ...]
    trained_source_origins: tuple[tuple[str, str], ...] = ()
    has_untraceable_training: bool = False
    seen_val_keys_legacy: bool = False
    idempotency_records: tuple[_IdempotencyRecord, ...] = ()
    parent: Optional["_PublishedAdapterSnapshot"] = None
    report: Optional[FieldAdaptReport] = None

    @property
    def commit_id(self) -> str:
        """Server-generated non-reusable publish identifier (alias of `publish_id`)."""
        return self.publish_id

    def find_idempotency_record(self, user_key: str) -> Optional[_IdempotencyRecord]:
        for rec in reversed(self.idempotency_records):
            if rec.user_key == user_key:
                return rec
        return None


def _hash_canonical_value(h: "hashlib._Hash", obj: Any) -> None:
    """Deterministically hash Python primitives, containers, and torch.Tensors (including NaN floats, #201)."""
    if obj is None:
        h.update(b"N")
    elif isinstance(obj, bool):
        h.update(b"B1" if obj else b"B0")
    elif isinstance(obj, int):
        b_int = str(obj).encode("ascii")
        h.update(b"I" + struct.pack("<Q", len(b_int)) + b_int)
    elif isinstance(obj, float):
        h.update(b"F" + struct.pack("<d", obj))
    elif isinstance(obj, str):
        b_str = obj.encode("utf-8")
        h.update(b"S" + struct.pack("<Q", len(b_str)) + b_str)
    elif torch.is_tensor(obj):
        t_cpu = obj.detach().cpu().contiguous()
        dt_b = str(t_cpu.dtype).encode("utf-8")
        h.update(b"T" + struct.pack("<Q", len(dt_b)) + dt_b + struct.pack("<Q", t_cpu.ndim))
        for dim_sz in t_cpu.shape:
            h.update(struct.pack("<Q", int(dim_sz)))
        if t_cpu.numel() > 0:
            raw = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
            h.update(struct.pack("<Q", len(raw)) + raw)
        else:
            h.update(struct.pack("<Q", 0))
    elif isinstance(obj, (list, tuple)):
        h.update((b"L" if isinstance(obj, list) else b"P") + struct.pack("<Q", len(obj)))
        for item in obj:
            _hash_canonical_value(h, item)
    elif isinstance(obj, Mapping):
        keys = sorted(obj.keys(), key=lambda x: str(x))
        h.update(b"D" + struct.pack("<Q", len(keys)))
        for k in keys:
            _hash_canonical_value(h, str(k))
            _hash_canonical_value(h, obj[k])
    else:
        raise TypeError(f"Unsupported type in canonical resumable bundle digest: {type(obj).__name__}")


def _tensor_state_digest(sd: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    h.update(b"aio.field_adapt.tensor_state.v1")
    _hash_canonical_value(h, dict(sd))
    return h.hexdigest()


def _canonicalize_plain_config(obj: Any) -> Any:
    """Convert nested config dicts/tuples/lists into plain `weights_only=True`-safe Python primitives (#205)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_plain_config(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize_plain_config(obj[k]) for k in sorted(obj.keys(), key=lambda x: str(x))}
    raise TypeError(f"Unsupported value type in policy config: {type(obj).__name__}")


def _extract_base_model_spec(net: nn.Module, attached_layers: Sequence[str]) -> dict[str, Any]:
    """Extract canonical effective base-model identity (impl, obs protocol, policy config, LoRA topology, #205)."""
    raw = getattr(net, "_orig_mod", net)
    if not hasattr(raw, "config") or not callable(getattr(raw, "config")):
        raise TypeError(f"Base policy module {type(raw).__name__} must expose .config() for resumable identity")
    is_m3 = hasattr(raw, "surprise_mod") or type(raw).__name__ == "AIOM3Net"
    if is_m3 and hasattr(raw, "world_pred") and hasattr(raw, "world_pred_units"):
        from aio.m3_net import validate_aio_m3_world_pred_units

        validate_aio_m3_world_pred_units(raw, label="_extract_base_model_spec")
    lora_topo: list[list[Any]] = []
    for name, mod in raw.named_modules():
        if isinstance(mod, FieldLoRALinear):
            lora_topo.append([str(name), int(mod.in_features), int(mod.out_features), int(mod.rank), float(mod.alpha)])
    return {
        "model_impl": f"{type(raw).__module__}.{type(raw).__qualname__}",
        "arch_family": "m3" if is_m3 else "m2",
        "obs_protocol": {
            "cf": int(CF_M2),
            "mf": int(MF_M2),
            "encoder": "encode_public_obs_m2.v1",
        },
        "policy_config": _canonicalize_plain_config(raw.config()),
        "attached_layers": [str(x) for x in attached_layers],
        "lora_topology": lora_topo,
    }


def _diff_base_model_specs(bundle_spec: Mapping[str, Any], target_spec: Mapping[str, Any]) -> list[str]:
    """Return human-readable field-level differences between two canonical base-model specs (#205)."""
    diffs: list[str] = []
    top_keys = sorted(set(bundle_spec.keys()) | set(target_spec.keys()))
    for k in top_keys:
        if k not in bundle_spec:
            diffs.append(f"{k} (missing in bundle)")
            continue
        if k not in target_spec:
            diffs.append(f"{k} (unexpected in bundle)")
            continue
        bv, tv = bundle_spec[k], target_spec[k]
        if isinstance(bv, Mapping) and isinstance(tv, Mapping):
            sub_keys = sorted(set(bv.keys()) | set(tv.keys()))
            for sk in sub_keys:
                if sk not in bv:
                    diffs.append(f"{k}.{sk} (missing in bundle)")
                elif sk not in tv:
                    diffs.append(f"{k}.{sk} (unexpected in bundle)")
                elif bv[sk] != tv[sk]:
                    diffs.append(f"{k}.{sk} (bundle={bv[sk]!r} != target={tv[sk]!r})")
        elif bv != tv:
            diffs.append(f"{k} (bundle={bv!r} != target={tv!r})")
    return diffs


def _base_model_identity_digest(net: nn.Module, attached_layers: Sequence[str]) -> str:
    """Canonical SHA-256 of effective base config, model impl, obs protocol, LoRA topology, frozen weights,
    and ALL persistent + non-persistent buffers (e.g., `_lag_t`, `_bin_mat`, `_rope_cos`, #201/#205)."""
    raw = getattr(net, "_orig_mod", net)
    h = hashlib.sha256()
    h.update(b"aio.field_adapt.base_model.v2")
    _hash_canonical_value(h, _extract_base_model_spec(raw, attached_layers))
    sd = raw.state_dict()
    base_sd = {
        k: v
        for k, v in sd.items()
        if not (k.endswith(".lora_a") or k.endswith(".lora_b"))
    }
    _hash_canonical_value(h, base_sd)
    non_persistent_bufs = {
        k: v
        for k, v in raw.named_buffers()
        if k not in sd
    }
    _hash_canonical_value(h, non_persistent_bufs)
    return h.hexdigest()


def _report_to_dict(rep: FieldAdaptReport) -> dict[str, Any]:
    return {
        "promoted": bool(rep.promoted),
        "reason": str(rep.reason),
        "ttt_loss_before": float(rep.ttt_loss_before),
        "ttt_loss_after": float(rep.ttt_loss_after),
        "val_ttt_before": float(rep.val_ttt_before),
        "val_ttt_after": float(rep.val_ttt_after),
        "imag_cost_before": float(rep.imag_cost_before),
        "imag_cost_after": float(rep.imag_cost_after),
        "mean_delta_a": float(rep.mean_delta_a),
        "n_episodes": int(rep.n_episodes),
        "n_steps": int(rep.n_steps),
        "holdout_verified": bool(rep.holdout_verified),
        "val_steps": int(rep.val_steps),
        "val_response_pairs": int(rep.val_response_pairs),
        "val_unique_samples": int(rep.val_unique_samples),
        "val_covered_channels": int(rep.val_covered_channels),
        "val_active_channels": int(rep.val_active_channels),
        "val_covered_units": int(rep.val_covered_units),
        "val_active_units": int(rep.val_active_units),
        "val_unit_coverage": copy.deepcopy(list(rep.val_unit_coverage)),
        "cross_episode_independence_verified": bool(rep.cross_episode_independence_verified),
        "cross_call_provenance_verified": bool(rep.cross_call_provenance_verified),
        "source_id_origins": [str(x) for x in rep.source_id_origins],
        "val_reused_samples": int(rep.val_reused_samples),
        "val_reused_samples_verified": bool(rep.val_reused_samples_verified),
        "val_ancestor_trained_samples": int(rep.val_ancestor_trained_samples),
        "val_conflicting_records": copy.deepcopy(list(rep.val_conflicting_records)),
        "action_evidence_verified": bool(rep.action_evidence_verified),
        "action_excitation_max": float(rep.action_excitation_max),
        "val_mean_delta_a": float(rep.val_mean_delta_a),
        "val_max_delta_a": float(rep.val_max_delta_a),
        "policy_value_verified": bool(rep.policy_value_verified),
        "adapter_version": int(rep.adapter_version),
        "commit_id": str(rep.commit_id),
        "publish_id": str(rep.publish_id),
        "request_key": None if rep.request_key is None else str(rep.request_key),
    }


def _report_from_dict(d: Mapping[str, Any]) -> FieldAdaptReport:
    return FieldAdaptReport(
        promoted=bool(d["promoted"]),
        reason=str(d["reason"]),
        ttt_loss_before=float(d["ttt_loss_before"]),
        ttt_loss_after=float(d["ttt_loss_after"]),
        val_ttt_before=float(d["val_ttt_before"]),
        val_ttt_after=float(d["val_ttt_after"]),
        imag_cost_before=float(d["imag_cost_before"]),
        imag_cost_after=float(d["imag_cost_after"]),
        mean_delta_a=float(d["mean_delta_a"]),
        n_episodes=int(d["n_episodes"]),
        n_steps=int(d["n_steps"]),
        holdout_verified=bool(d["holdout_verified"]),
        val_steps=int(d["val_steps"]),
        val_response_pairs=int(d["val_response_pairs"]),
        val_unique_samples=int(d["val_unique_samples"]),
        val_covered_channels=int(d["val_covered_channels"]),
        val_active_channels=int(d["val_active_channels"]),
        val_covered_units=int(d["val_covered_units"]),
        val_active_units=int(d["val_active_units"]),
        val_unit_coverage=copy.deepcopy(list(d["val_unit_coverage"])),
        cross_episode_independence_verified=bool(d["cross_episode_independence_verified"]),
        cross_call_provenance_verified=bool(d.get("cross_call_provenance_verified", True)),
        source_id_origins=[str(x) for x in d.get("source_id_origins", ())],
        val_reused_samples=int(d["val_reused_samples"]),
        val_reused_samples_verified=bool(d.get("val_reused_samples_verified", True)),
        val_ancestor_trained_samples=int(d["val_ancestor_trained_samples"]),
        val_conflicting_records=copy.deepcopy(list(d.get("val_conflicting_records", ()))),
        action_evidence_verified=bool(d.get("action_evidence_verified", False)),
        action_excitation_max=float(d.get("action_excitation_max", 0.0)),
        val_mean_delta_a=float(d.get("val_mean_delta_a", 0.0)),
        val_max_delta_a=float(d.get("val_max_delta_a", 0.0)),
        policy_value_verified=bool(d.get("policy_value_verified", False)),
        adapter_version=int(d["adapter_version"]),
        commit_id=str(d["commit_id"]),
        publish_id=str(d["publish_id"]),
        request_key=None if d.get("request_key") is None else str(d["request_key"]),
    )


def _freeze_resumable_state_input(obj: Any) -> Any:
    """Snapshot caller-owned resumable state into a private copy (detached cloned CPU tensors + copied containers, #207)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, tuple):
        return tuple(_freeze_resumable_state_input(x) for x in obj)
    if isinstance(obj, list):
        return [_freeze_resumable_state_input(x) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _freeze_resumable_state_input(v) for k, v in obj.items()}
    return copy.deepcopy(obj)


def _resumable_bundle_digest(payload: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(b"aio.field_adapt.resumable_bundle.v1")
    body = {k: v for k, v in payload.items() if k != "bundle_digest"}
    _hash_canonical_value(h, body)
    return h.hexdigest()


class OnlineFieldLearner:
    """Safe zero-Oracle on-site online self-adaptation engine for `AIOM2Net`.

    Workflow on a real plant:
      1. Record normal closed-loop operation via `FieldTelemetryRecorder` (100% public `Obs` + `a`).
      2. Call `adapt_from_episodes(episodes, idempotency_key=...)`:
         - Stage A (World-TTT): jointly fits `PublicWorldTTTHead` + `FieldLoRA` on an isolated
           candidate clone to predict true site multi-horizon CV increments `[dy_{+1}, dy_{+4}, dy_{+16}]`.
         - Stage B (Safe Imagination + Public-AWR Policy Update): freezes `PublicWorldTTTHead`,
           optimizes `FieldLoRA` with `lambda_imag * L_imag_ctrl + lambda_awr * L_public_awr +
           lambda_kl * KL(pi_adapted || pi_base)` under a strict trust-region KL anchor.
         - Stage C (Shadow Safety Gate): verifies finite weights, bounded action shift
           (`mean_delta_a <= max_delta_a`), and non-degrading held-out TTT dynamics before atomically
           publishing the candidate snapshot (including its server-assigned non-reusable `publish_id`
           and caller idempotency record) via a single reference swap.
      3. Export a deploy controller atomically bound to its snapshot tags via `export_deploy_bundle(...)`
         (or `export_deploy_controller(...)`).
      4. Optionally call `verify_or_rollback(cost_before, cost_after, expected_version=..., expected_publish_id=...)`
         after live shadow rollout; stale receipts are rejected without rolling back, and valid regressions
         atomically switch the published reference back to the prior safe snapshot (monotonic version bump)
         without mutating any already-exported controller.
    """

    def __init__(
        self,
        net: AIOM2Net,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        scope: str = "planner_and_memory",
        lr_ttt: float = 1.5e-3,
        lr_policy: float = 5e-4,
        kl_coef: float = 0.35,
        awr_coef: float = 0.25,
        imag_coef: float = 1.0,
        max_delta_a: float = 0.35,
        device: Optional[torch.device] = None,
        amp: bool = False,
    ) -> None:
        self._write_lock = threading.RLock()
        self._commit_lock = threading.RLock()
        self.device = device if device is not None else next(net.parameters()).device
        self.amp = bool(amp) and self.device.type == "cuda"
        self.attached_layers = attach_field_lora(net, rank=rank, alpha=alpha, scope=scope)
        if hasattr(net, "world_pred") and isinstance(getattr(net, "world_pred"), nn.Module):
            if hasattr(net, "world_pred_units"):
                from aio.m3_net import validate_aio_m3_world_pred_units

                validate_aio_m3_world_pred_units(net, label="OnlineFieldLearner(net)")
            ttt_init: nn.Module = copy.deepcopy(getattr(net, "world_pred")).to(self.device)
            for p in ttt_init.parameters():
                p.requires_grad_(True)
        else:
            ttt_init = PublicWorldTTTHead(d=net.d, d_pair=net.d_pair).to(self.device)
        net.eval()
        ttt_init.eval()
        self.lr_ttt = float(lr_ttt)
        self.lr_policy = float(lr_policy)
        self.kl_coef = float(kl_coef)
        self.awr_coef = float(awr_coef)
        self.imag_coef = float(imag_coef)
        self.max_delta_a = float(max_delta_a)

        init_lora = extract_field_lora_state(net)
        init_ttt = {k: v.detach().cpu().clone() for k, v in ttt_init.state_dict().items()}
        self._current: _PublishedAdapterSnapshot = _PublishedAdapterSnapshot(
            version=0,
            publish_id=f"init:v0:{uuid.uuid4().hex[:12]}",
            request_key=None,
            net=net,
            ttt_head=ttt_init,
            lora_state=init_lora,
            ttt_state=init_ttt,
            last_candidate_lora=copy.deepcopy(init_lora),
            trained_keys=frozenset(),
            seen_val_sample_keys=frozenset(),
            history=(),
            trained_source_origins=(),
            has_untraceable_training=False,
            idempotency_records=(),
            parent=None,
            report=None,
        )
        self.last_verify_reason: Optional[str] = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "OnlineFieldLearner":
        cls = self.__class__
        dup = cls.__new__(cls)
        memo[id(self)] = dup
        with self._commit_lock:
            snap = self._current
            last_verify = self.last_verify_reason
        dup._write_lock = threading.RLock()
        dup._commit_lock = threading.RLock()
        dup.device = self.device
        dup.amp = self.amp
        dup.attached_layers = copy.deepcopy(self.attached_layers, memo)
        dup.lr_ttt = self.lr_ttt
        dup.lr_policy = self.lr_policy
        dup.kl_coef = self.kl_coef
        dup.awr_coef = self.awr_coef
        dup.imag_coef = self.imag_coef
        dup.max_delta_a = self.max_delta_a
        dup.last_verify_reason = last_verify
        dup._current = copy.deepcopy(snap, memo)
        return dup

    @property
    def net(self) -> AIOM2Net:
        """Currently published immutable approved network snapshot."""
        return self._current.net

    @property
    def ttt_head(self) -> nn.Module:
        """Currently published immutable approved World-TTT head snapshot."""
        return self._current.ttt_head

    @property
    def current_version(self) -> int:
        """Monotonic version number of the currently published adapter snapshot."""
        return self._current.version

    @property
    def current_publish_id(self) -> str:
        """Server-generated non-reusable publish identifier of the currently active snapshot."""
        return self._current.publish_id

    @property
    def current_commit_id(self) -> str:
        """Server-generated non-reusable publish identifier (alias of `current_publish_id`)."""
        return self._current.publish_id

    @property
    def current_request_key(self) -> Optional[str]:
        """Caller-supplied idempotency key associated with the currently active snapshot, if any."""
        return self._current.request_key

    @property
    def history(self) -> list[FieldAdaptReport]:
        """Deep-copied audit log of committed adaptation decisions (promotions & rejections, #199)."""
        with self._commit_lock:
            snap = self._current
        return [copy.deepcopy(r) for r in snap.history]

    @property
    def last_candidate_lora(self) -> dict[str, torch.Tensor]:
        """Cloned LoRA state from the most recent completed adaptation attempt."""
        with self._commit_lock:
            snap = self._current
        return {k: v.detach().clone() for k, v in snap.last_candidate_lora.items()}

    @property
    def _safe_lora(self) -> dict[str, torch.Tensor]:
        return self._current.lora_state

    @property
    def _prev_safe_lora(self) -> dict[str, torch.Tensor]:
        cur = self._current
        return cur.parent.lora_state if cur.parent is not None else cur.lora_state

    @property
    def _safe_ttt_head(self) -> dict[str, torch.Tensor]:
        return self._current.ttt_state

    @property
    def _prev_safe_ttt_head(self) -> dict[str, torch.Tensor]:
        cur = self._current
        return cur.parent.ttt_state if cur.parent is not None else cur.ttt_state

    @property
    def _safe_trained_keys(self) -> set[tuple[str, str, int]]:
        return set(self._current.trained_keys)

    @property
    def _prev_safe_trained_keys(self) -> set[tuple[str, str, int]]:
        cur = self._current
        return set(cur.parent.trained_keys) if cur.parent is not None else set(cur.trained_keys)

    @property
    def _seen_val_sample_keys(self) -> set[tuple[str, str, int, int]]:
        return set(self._current.seen_val_sample_keys)

    def lookup_request(self, request_key: str) -> Optional[FieldAdaptReport]:
        """Look up a deep-copied committed decision for a caller retry/idempotency key (#197/#199)."""
        ukey = str(request_key)
        with self._commit_lock:
            snap = self._current
        rec = snap.find_idempotency_record(ukey)
        return copy.deepcopy(rec.report) if rec is not None else None

    def lookup_commit(self, identifier: str) -> Optional[FieldAdaptReport]:
        """Look up a deep-copied committed decision by server `publish_id` or caller `request_key` (#195/#197/#199)."""
        ident = str(identifier)
        with self._commit_lock:
            snap = self._current
        for rep in reversed(snap.history):
            if rep.publish_id == ident or rep.commit_id == ident:
                return copy.deepcopy(rep)
        rec = snap.find_idempotency_record(ident)
        return copy.deepcopy(rec.report) if rec is not None else None

    def _compute_adapt_request_digest(
        self,
        episodes: Sequence[FieldEpisode],
        *,
        ttt_steps: int,
        policy_steps: int,
        max_seq_len: int,
        val_frac: float,
        allow_partial_batch_coverage: bool,
        require_provenance_for_multi_episode: bool,
        require_provenance_for_cross_call: bool = True,
        allow_executed_only: bool = False,
        require_action_evidence: bool = True,
    ) -> str:
        """Canonical SHA-256 over episode order, provenance, all tensor metadata/bytes, and adaptation config (#197/#217)."""
        h = hashlib.sha256()

        def _u_str(tag: str, val: Optional[str]) -> None:
            h.update(tag.encode("utf-8"))
            if val is None:
                h.update(b"\x00")
            else:
                b_val = str(val).encode("utf-8")
                h.update(b"\x01" + struct.pack("<Q", len(b_val)) + b_val)

        def _u_ten(name: str, ten: Optional[torch.Tensor]) -> None:
            h.update(name.encode("utf-8"))
            if ten is None:
                h.update(b"\x00")
                return
            t_cpu = ten.detach().cpu().contiguous()
            dt_b = str(t_cpu.dtype).encode("utf-8")
            h.update(b"\x01" + struct.pack("<Q", len(dt_b)) + dt_b)
            h.update(struct.pack("<Q", t_cpu.ndim))
            for dim_sz in t_cpu.shape:
                h.update(struct.pack("<Q", int(dim_sz)))
            if t_cpu.numel() > 0:
                raw = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
                h.update(struct.pack("<Q", len(raw)) + raw)
            else:
                h.update(struct.pack("<Q", 0))

        h.update(b"aio.field_adapt.request.v2")
        h.update(struct.pack("<qqq", int(ttt_steps), int(policy_steps), int(max_seq_len)))
        h.update(struct.pack("<d", float(val_frac)))
        h.update(b"\x01" if bool(allow_partial_batch_coverage) else b"\x00")
        h.update(b"\x01" if bool(require_provenance_for_multi_episode) else b"\x00")
        h.update(b"\x01" if bool(require_provenance_for_cross_call) else b"\x00")
        h.update(b"\x01" if bool(allow_executed_only) else b"\x00")
        h.update(b"\x01" if bool(require_action_evidence) else b"\x00")
        h.update(
            struct.pack(
                "<dddddd",
                float(self.lr_ttt),
                float(self.lr_policy),
                float(self.kl_coef),
                float(self.awr_coef),
                float(self.imag_coef),
                float(self.max_delta_a),
            )
        )
        h.update(struct.pack("<Q", len(episodes)))

        for ep_idx, ep in enumerate(episodes):
            h.update(struct.pack("<Q", ep_idx))
            _u_str("units", ep.units)
            _u_str("source_id", ep.source_id)
            _u_str("source_id_origin", ep.source_id_origin)
            _u_str("action_source", ep.action_source)
            _u_str("unit_ids_origin", ep.unit_ids_origin)
            _u_str("scale_mode", ep.scale_mode)
            h.update(b"scale_verifiable\x01" if bool(ep.scale_verifiable) else b"scale_verifiable\x00")
            if ep.unit_ids is None:
                h.update(b"unit_ids\x00")
            else:
                h.update(b"unit_ids\x01" + struct.pack("<Q", len(ep.unit_ids)))
                for uid in ep.unit_ids:
                    _u_str("u", str(uid))
            for fname in (*_FIELD_EPISODE_TENSOR_FIELDS, *_FIELD_EPISODE_OPTIONAL_EXT_TENSOR_FIELDS):
                _u_ten(fname, getattr(ep, fname))
        return h.hexdigest()

    def _publish_snapshot(
        self,
        expected_base: _PublishedAdapterSnapshot,
        new_snap: _PublishedAdapterSnapshot,
    ) -> None:
        """Atomically swap the active published snapshot reference under `_commit_lock` (#195/#197)."""
        with self._commit_lock:
            if self._current is not expected_base:
                raise RuntimeError(
                    f"Concurrent snapshot change during publish (expected version={expected_base.version}, "
                    f"current version={self._current.version})"
                )
            self._current = new_snap

    def extract_provenance_state(self) -> dict[str, Any]:
        """Serialize approved training & holdout provenance sets bound to the current LoRA digest (#193/#201).

        Note: for full resumable checkpointing (weights + TTT head + rollback parent + provenance +
        idempotency ledger + history from one single atomic snapshot), use `export_resumable_state()` /
        `load_resumable_state()`.
        """
        with self._commit_lock:
            snap = self._current
        prev_tk = snap.parent.trained_keys if snap.parent is not None else snap.trained_keys
        prev_origins = snap.parent.trained_source_origins if snap.parent is not None else snap.trained_source_origins
        prev_untraceable = (
            snap.parent.has_untraceable_training if snap.parent is not None else snap.has_untraceable_training
        )
        return {
            "safe_trained_keys": sorted(snap.trained_keys),
            "prev_safe_trained_keys": sorted(prev_tk),
            "safe_trained_source_origins": [[str(s), str(o)] for s, o in sorted(snap.trained_source_origins)],
            "prev_safe_trained_source_origins": [[str(s), str(o)] for s, o in sorted(prev_origins)],
            "has_untraceable_training": bool(snap.has_untraceable_training),
            "prev_has_untraceable_training": bool(prev_untraceable),
            "seen_val_sample_keys": sorted(snap.seen_val_sample_keys),
            "seen_val_sample_keys_version": 1 if snap.seen_val_keys_legacy else SEEN_VAL_SAMPLE_KEYS_VERSION,
            "lora_state_digest": _tensor_state_digest(snap.lora_state),
            "publish_id": snap.publish_id,
            "adapter_version": int(snap.version),
        }

    def load_provenance_state(self, state: Mapping[str, Any]) -> None:
        """Restore serialized training & holdout provenance sets, verifying same-generation LoRA digest (#193/#201/#217/#222/#224)."""
        safe_tk = frozenset((str(a), str(b), _parse_sample_time_key(c)) for a, b, c in state.get("safe_trained_keys", ()))
        prev_tk = frozenset((str(a), str(b), _parse_sample_time_key(c)) for a, b, c in state.get("prev_safe_trained_keys", ()))
        safe_origins = tuple(sorted((str(s), str(o)) for s, o in state.get("safe_trained_source_origins", ())))
        prev_origins = tuple(sorted((str(s), str(o)) for s, o in state.get("prev_safe_trained_source_origins", ())))
        has_untr_raw = state.get("has_untraceable_training")
        prev_untr_raw = state.get("prev_has_untraceable_training")
        seen_val = frozenset(
            (str(a), str(b), int(c), _parse_sample_time_key(d))
            for a, b, c, d in state.get("seen_val_sample_keys", ())
        )
        seen_val_ver = int(state.get("seen_val_sample_keys_version", 1))
        seen_val_legacy = (len(seen_val) > 0) and (seen_val_ver < SEEN_VAL_SAMPLE_KEYS_VERSION)
        exp_lora_dig = state.get("lora_state_digest")
        with self._write_lock:
            with self._commit_lock:
                cur = self._current
                lora_now = extract_field_lora_state(cur.net)
                if exp_lora_dig is not None:
                    live_dig = _tensor_state_digest(lora_now)
                    if str(exp_lora_dig) != live_dig:
                        raise ValueError(
                            "Provenance/LoRA generation mismatch: provenance state was captured from a "
                            "different adapter generation than the loaded LoRA weights; use "
                            "export_resumable_state()/load_resumable_state() for atomic checkpointing."
                        )
                if has_untr_raw is not None:
                    safe_untraceable = bool(has_untr_raw)
                else:
                    # Legacy provenance blob without explicit flag: non-zero LoRA with empty trained_keys
                    # indicates prior untraceable training (#222).
                    safe_untraceable = (len(safe_tk) == 0) and _lora_state_is_nonzero(lora_now)
                ttt_now = {k: v.detach().cpu().clone() for k, v in cur.ttt_head.state_dict().items()}
                new_parent = cur.parent
                if (prev_tk or prev_origins or prev_untr_raw is not None) and new_parent is not None:
                    new_parent = replace(
                        new_parent,
                        trained_keys=prev_tk if prev_tk else new_parent.trained_keys,
                        trained_source_origins=prev_origins if prev_origins else new_parent.trained_source_origins,
                        has_untraceable_training=(
                            bool(prev_untr_raw) if prev_untr_raw is not None else new_parent.has_untraceable_training
                        ),
                    )
                self._current = replace(
                    cur,
                    lora_state=lora_now,
                    ttt_state=ttt_now,
                    trained_keys=safe_tk,
                    trained_source_origins=safe_origins,
                    has_untraceable_training=safe_untraceable,
                    seen_val_sample_keys=seen_val,
                    seen_val_keys_legacy=seen_val_legacy,
                    parent=new_parent,
                )

    def _learner_config_dict(self) -> dict[str, float]:
        return {
            "lr_ttt": float(self.lr_ttt),
            "lr_policy": float(self.lr_policy),
            "kl_coef": float(self.kl_coef),
            "awr_coef": float(self.awr_coef),
            "imag_coef": float(self.imag_coef),
            "max_delta_a": float(self.max_delta_a),
        }

    def export_resumable_state(self) -> dict[str, Any]:
        """Atomically capture a self-verifying resumable learner checkpoint from ONE published snapshot (#201).

        Borrows `self._current` briefly under `_commit_lock`, then clones tensors and computes canonical
        SHA-256 integrity digests outside the lock (so concurrent promotions/rollbacks never tear the
        exported state). Includes frozen base-model & LoRA topology digest, learner hyperparameters,
        LoRA weights, World-TTT head, rollback parent snapshot, training & holdout provenance sets,
        idempotency ledger, and decision history — all stored as plain Python primitives + detached CPU
        tensors compatible with `torch.save` / `torch.load(..., weights_only=True)`.

        Scope: single-instance continuation assumes the prior publisher instance has stopped publishing;
        cross-instance distributed fencing is outside single-process memory semantics.
        """
        with self._commit_lock:
            snap = self._current
            last_verify = self.last_verify_reason

        parent_blob: Optional[dict[str, Any]] = None
        if snap.parent is not None:
            p = snap.parent
            parent_blob = {
                "version": int(p.version),
                "publish_id": str(p.publish_id),
                "request_key": p.request_key,
                "lora_state": {k: v.detach().cpu().clone() for k, v in p.lora_state.items()},
                "ttt_state": {k: v.detach().cpu().clone() for k, v in p.ttt_state.items()},
                "ttt_head_units": str(getattr(p.ttt_head, "output_units", "band")),
                "trained_keys": [tuple(k) for k in sorted(p.trained_keys)],
                "trained_source_origins": [[str(s), str(o)] for s, o in sorted(p.trained_source_origins)],
                "has_untraceable_training": bool(p.has_untraceable_training),
                "report": None if p.report is None else _report_to_dict(p.report),
            }

        base_spec = _extract_base_model_spec(snap.net, self.attached_layers)
        payload: dict[str, Any] = {
            "schema_version": 2,
            "base_model_spec": base_spec,
            "base_model_digest": _base_model_identity_digest(snap.net, self.attached_layers),
            "learner_config": self._learner_config_dict(),
            "version": int(snap.version),
            "publish_id": str(snap.publish_id),
            "request_key": snap.request_key,
            "last_verify_reason": last_verify,
            "lora_state": {k: v.detach().cpu().clone() for k, v in snap.lora_state.items()},
            "ttt_state": {k: v.detach().cpu().clone() for k, v in snap.ttt_state.items()},
            "ttt_head_units": str(getattr(snap.ttt_head, "output_units", "band")),
            "last_candidate_lora": {k: v.detach().cpu().clone() for k, v in snap.last_candidate_lora.items()},
            "trained_keys": [tuple(k) for k in sorted(snap.trained_keys)],
            "trained_source_origins": [[str(s), str(o)] for s, o in sorted(snap.trained_source_origins)],
            "has_untraceable_training": bool(snap.has_untraceable_training),
            "seen_val_sample_keys": [tuple(k) for k in sorted(snap.seen_val_sample_keys)],
            "seen_val_sample_keys_version": 1 if snap.seen_val_keys_legacy else SEEN_VAL_SAMPLE_KEYS_VERSION,
            "history": [_report_to_dict(r) for r in snap.history],
            "idempotency_records": [
                {
                    "user_key": str(rec.user_key),
                    "request_digest": str(rec.request_digest),
                    "report": _report_to_dict(rec.report),
                }
                for rec in snap.idempotency_records
            ],
            "parent": parent_blob,
        }
        payload["bundle_digest"] = _resumable_bundle_digest(payload)
        return payload

    @staticmethod
    def _validate_tensor_dict_exact(
        actual: Any,
        template: Mapping[str, torch.Tensor],
        *,
        label: str,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(actual, Mapping):
            raise ValueError(f"{label}: expected tensor mapping, got {type(actual).__name__}")
        actual_keys = set(actual.keys())
        expected_keys = set(template.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(f"{label}: key mismatch (missing={missing[:5]}, extra={extra[:5]})")
        out: dict[str, torch.Tensor] = {}
        for k in sorted(expected_keys):
            v = actual[k]
            ref = template[k]
            if not torch.is_tensor(v):
                raise ValueError(f"{label}[{k!r}]: expected Tensor, got {type(v).__name__}")
            if tuple(v.shape) != tuple(ref.shape):
                raise ValueError(f"{label}[{k!r}]: shape mismatch {tuple(v.shape)} != {tuple(ref.shape)}")
            if v.dtype != ref.dtype:
                raise ValueError(f"{label}[{k!r}]: dtype mismatch {v.dtype} != {ref.dtype}")
            out[k] = v.detach().cpu().clone()
        return out

    def export_resumable_bytes(self) -> bytes:
        """Atomically capture and serialize resumable learner state into immutable `bytes` (`weights_only=True`-safe, #207)."""
        buf = io.BytesIO()
        torch.save(self.export_resumable_state(), buf)
        return buf.getvalue()

    def load_resumable_state(
        self,
        state: Mapping[str, Any],
        *,
        expected_digest: Optional[str] = None,
        expected_publish_id: Optional[str] = None,
        expected_version: Optional[int] = None,
        allow_non_fresh_target: bool = False,
    ) -> None:
        """Strictly validate and atomically restore a resumable state bundle onto isolated candidate clones (#201/#205/#207).

        Snapshots caller-owned nested structures and tensors ONCE at entry into a private copy (callers
        should hand off a quiescent buffer or use `load_resumable_bytes`), so digest verification, pin
        checks, tensor validation, and candidate loading all read the exact same immutable copy. Checks
        fresh-template guard, schema version, explicit `base_model_spec`, canonical `bundle_digest`,
        caller-held pins, frozen weights + non-persistent buffers, learner hyperparameters, and exact
        tensor keys/shapes/dtypes BEFORE swapping `self._current`. Any failure leaves this learner untouched.
        """
        if not isinstance(state, Mapping):
            raise ValueError(f"Resumable state must be a mapping, got {type(state).__name__}")
        # Freeze caller-owned tensors & containers ONCE at boundary so concurrent reuse after digest
        # verification cannot substitute weights without changing the verified digest (#207).
        state = _freeze_resumable_state_input(state)
        sv = state.get("schema_version")
        if sv != 2:
            raise ValueError(
                f"Unsupported resumable state schema_version: {sv!r} "
                f"(expected 2 with explicit base_model_spec; legacy checkpoints without effective policy "
                f"config cannot inherit target constructor arguments silently)"
            )
        bundle_spec = state.get("base_model_spec")
        if not isinstance(bundle_spec, Mapping) or not isinstance(bundle_spec.get("policy_config"), Mapping):
            raise ValueError("Resumable state missing explicit base_model_spec / policy_config")
        stored_digest = state.get("bundle_digest")
        if not isinstance(stored_digest, str) or not stored_digest:
            raise ValueError("Resumable state missing bundle_digest")
        calc_digest = _resumable_bundle_digest(state)
        if stored_digest != calc_digest:
            raise ValueError("Resumable state integrity check failed (bundle_digest mismatch)")
        if expected_digest is not None and stored_digest != str(expected_digest):
            raise ValueError(f"Resumable state bundle_digest mismatch: expected={expected_digest}, got={stored_digest}")
        pub_id = str(state["publish_id"])
        ver = int(state["version"])
        if expected_publish_id is not None and pub_id != str(expected_publish_id):
            raise ValueError(f"Resumable state publish_id mismatch: expected={expected_publish_id}, got={pub_id}")
        if expected_version is not None:
            if isinstance(expected_version, bool) or ver != int(expected_version):
                raise ValueError(f"Resumable state version mismatch: expected={expected_version}, got={ver}")

        with self._write_lock:
            with self._commit_lock:
                cur = self._current
            if not allow_non_fresh_target:
                if (
                    cur.version != 0
                    or len(cur.history) > 0
                    or len(cur.trained_keys) > 0
                    or len(cur.idempotency_records) > 0
                    or len(cur.seen_val_sample_keys) > 0
                ):
                    raise ValueError(
                        "Cannot restore resumable state into an already-used OnlineFieldLearner; "
                        "instantiate a fresh template learner or pass allow_non_fresh_target=True"
                    )

            cur_base_spec = _extract_base_model_spec(cur.net, self.attached_layers)
            spec_diffs = _diff_base_model_specs(bundle_spec, cur_base_spec)
            if spec_diffs:
                raise ValueError(
                    "Resumable state base_model_spec mismatch: " + "; ".join(spec_diffs)
                )

            cur_base_dig = _base_model_identity_digest(cur.net, self.attached_layers)
            if str(state.get("base_model_digest", "")) != cur_base_dig:
                raise ValueError(
                    "Resumable state base_model_digest does not match target base weights / non-persistent buffers"
                )

            cfg_in = state.get("learner_config")
            cfg_cur = self._learner_config_dict()
            if not isinstance(cfg_in, Mapping) or set(cfg_in.keys()) != set(cfg_cur.keys()):
                raise ValueError("Resumable state learner_config keys mismatch")
            for ck, cv in cfg_cur.items():
                val_in = float(cfg_in[ck])
                if not (math.isfinite(val_in) and math.isclose(val_in, cv, rel_tol=0.0, abs_tol=1e-12)):
                    raise ValueError(f"Resumable state learner_config[{ck!r}] mismatch: {val_in} != {cv}")

            # Stage and strictly validate EVERY tensor on isolated clones before publishing
            lora_tmpl = extract_field_lora_state(cur.net)
            ttt_tmpl = {k: v.detach().cpu() for k, v in cur.ttt_head.state_dict().items()}
            lora_sd = self._validate_tensor_dict_exact(state.get("lora_state"), lora_tmpl, label="lora_state")
            ttt_sd = self._validate_tensor_dict_exact(state.get("ttt_state"), ttt_tmpl, label="ttt_state")
            last_cand_sd = self._validate_tensor_dict_exact(
                state.get("last_candidate_lora"), lora_tmpl, label="last_candidate_lora"
            )

            cand_net = copy.deepcopy(cur.net).to(self.device)
            cand_ttt = copy.deepcopy(cur.ttt_head).to(self.device)
            load_field_lora_state(cand_net, lora_sd)
            cand_ttt.load_state_dict({k: v.to(self.device) for k, v in ttt_sd.items()}, strict=True)
            for p in field_lora_parameters(cand_net):
                p.requires_grad_(True)
            for p in cand_ttt.parameters():
                p.requires_grad_(True)
            cand_net.eval()
            cand_ttt.eval()

            trained_keys = frozenset((str(a), str(b), _parse_sample_time_key(c)) for a, b, c in state["trained_keys"])

            def _resolve_ttt_units(
                blob: Mapping[str, Any],
                sd_in: Mapping[str, torch.Tensor],
                ver_in: int,
                tk_in: frozenset[Any],
                lora_in: Mapping[str, torch.Tensor],
            ) -> str:
                raw_u = blob.get("ttt_head_units")
                if raw_u is not None:
                    u_s = str(raw_u).strip().lower()
                    if u_s not in ("band", "tol"):
                        raise ValueError(f"Unsupported ttt_head_units={raw_u!r}; expected 'band' or 'tol'")
                    return u_s
                # Legacy pre-#265 resumable bundles lacking `ttt_head_units`: if already fine-tuned
                # on-site in band coordinates, keep 'band' so restored weights are NEVER double-scaled!
                cur_u = str(getattr(cur.ttt_head, "output_units", "band")).strip().lower()
                if cur_u == "band":
                    return "band"
                ttt_changed = any(not torch.equal(sd_in[k], ttt_tmpl[k]) for k in ttt_tmpl)
                if ver_in > 0 or len(tk_in) > 0 or _lora_state_is_nonzero(lora_in) or ttt_changed:
                    return "band"
                return cur_u

            cand_ttt.output_units = _resolve_ttt_units(state, ttt_sd, ver, trained_keys, lora_sd)
            trained_source_origins = tuple(
                sorted((str(s), str(o)) for s, o in state.get("trained_source_origins", ()))
            )
            if "has_untraceable_training" in state and state["has_untraceable_training"] is not None:
                has_untraceable = bool(state["has_untraceable_training"])
            else:
                has_untraceable = (len(trained_keys) == 0) and _lora_state_is_nonzero(lora_sd)
            seen_val_keys = frozenset(
                (str(a), str(b), int(c), _parse_sample_time_key(d))
                for a, b, c, d in state["seen_val_sample_keys"]
            )
            seen_val_ver = int(state.get("seen_val_sample_keys_version", 1))
            seen_val_legacy = (len(seen_val_keys) > 0) and (seen_val_ver < SEEN_VAL_SAMPLE_KEYS_VERSION)
            history = tuple(_report_from_dict(r) for r in state["history"])
            idem_records = tuple(
                _IdempotencyRecord(
                    user_key=str(rec["user_key"]),
                    request_digest=str(rec["request_digest"]),
                    report=_report_from_dict(rec["report"]),
                )
                for rec in state["idempotency_records"]
            )

            parent_snap: Optional[_PublishedAdapterSnapshot] = None
            p_raw = state.get("parent")
            if p_raw is not None:
                if not isinstance(p_raw, Mapping):
                    raise ValueError("Resumable state parent must be a mapping or None")
                p_lora_sd = self._validate_tensor_dict_exact(p_raw.get("lora_state"), lora_tmpl, label="parent.lora_state")
                p_ttt_sd = self._validate_tensor_dict_exact(p_raw.get("ttt_state"), ttt_tmpl, label="parent.ttt_state")
                p_net = copy.deepcopy(cur.net).to(self.device)
                p_ttt = copy.deepcopy(cur.ttt_head).to(self.device)
                load_field_lora_state(p_net, p_lora_sd)
                p_ttt.load_state_dict({k: v.to(self.device) for k, v in p_ttt_sd.items()}, strict=True)
                for p_par in field_lora_parameters(p_net):
                    p_par.requires_grad_(True)
                for p_par in p_ttt.parameters():
                    p_par.requires_grad_(True)
                p_net.eval()
                p_ttt.eval()
                p_rep = None if p_raw.get("report") is None else _report_from_dict(p_raw["report"])
                p_trained_keys = frozenset((str(a), str(b), _parse_sample_time_key(c)) for a, b, c in p_raw["trained_keys"])
                p_ttt.output_units = _resolve_ttt_units(p_raw, p_ttt_sd, int(p_raw["version"]), p_trained_keys, p_lora_sd)
                if "has_untraceable_training" in p_raw and p_raw["has_untraceable_training"] is not None:
                    p_has_untraceable = bool(p_raw["has_untraceable_training"])
                else:
                    p_has_untraceable = (len(p_trained_keys) == 0) and _lora_state_is_nonzero(p_lora_sd)
                parent_snap = _PublishedAdapterSnapshot(
                    version=int(p_raw["version"]),
                    publish_id=str(p_raw["publish_id"]),
                    request_key=None if p_raw.get("request_key") is None else str(p_raw["request_key"]),
                    net=p_net,
                    ttt_head=p_ttt,
                    lora_state=p_lora_sd,
                    ttt_state=p_ttt_sd,
                    last_candidate_lora=p_lora_sd,
                    trained_keys=p_trained_keys,
                    trained_source_origins=tuple(
                        sorted((str(s), str(o)) for s, o in p_raw.get("trained_source_origins", ()))
                    ),
                    has_untraceable_training=p_has_untraceable,
                    seen_val_sample_keys=seen_val_keys,
                    seen_val_keys_legacy=seen_val_legacy,
                    history=history,
                    idempotency_records=idem_records,
                    parent=None,
                    report=p_rep,
                )

            cur_report = next((r for r in reversed(history) if r.publish_id == pub_id), None)
            restored_snap = _PublishedAdapterSnapshot(
                version=ver,
                publish_id=pub_id,
                request_key=None if state.get("request_key") is None else str(state["request_key"]),
                net=cand_net,
                ttt_head=cand_ttt,
                lora_state=lora_sd,
                ttt_state=ttt_sd,
                last_candidate_lora=last_cand_sd,
                trained_keys=trained_keys,
                trained_source_origins=trained_source_origins,
                has_untraceable_training=has_untraceable,
                seen_val_sample_keys=seen_val_keys,
                seen_val_keys_legacy=seen_val_legacy,
                history=history,
                idempotency_records=idem_records,
                parent=parent_snap,
                report=cur_report,
            )
            self._publish_snapshot(cur, restored_snap)
            self.last_verify_reason = (
                None if state.get("last_verify_reason") is None else str(state["last_verify_reason"])
            )

    def load_resumable_bytes(
        self,
        payload: bytes,
        *,
        expected_digest: Optional[str] = None,
        expected_publish_id: Optional[str] = None,
        expected_version: Optional[int] = None,
        allow_non_fresh_target: bool = False,
    ) -> None:
        """Restore a resumable state checkpoint directly from immutable serialized `bytes` (`weights_only=True`, #207)."""
        raw = bytes(payload)
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        self.load_resumable_state(
            state,
            expected_digest=expected_digest,
            expected_publish_id=expected_publish_id,
            expected_version=expected_version,
            allow_non_fresh_target=allow_non_fresh_target,
        )

    @classmethod
    def from_resumable_state(
        cls,
        net: AIOM2Net,
        state: Mapping[str, Any],
        *,
        rank: int = 8,
        alpha: float = 16.0,
        scope: str = "planner_and_memory",
        device: Optional[torch.device] = None,
        amp: bool = False,
        expected_digest: Optional[str] = None,
        expected_publish_id: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> "OnlineFieldLearner":
        """Construct a fresh `OnlineFieldLearner` on `net` and strictly restore a verified resumable bundle (#201/#207)."""
        if not isinstance(state, Mapping):
            raise ValueError("Invalid resumable state bundle: expected mapping")
        frozen_state = _freeze_resumable_state_input(state)
        if not isinstance(frozen_state.get("learner_config"), Mapping):
            raise ValueError("Invalid resumable state bundle: missing learner_config")
        cfg = frozen_state["learner_config"]
        learner = cls(
            net,
            rank=rank,
            alpha=alpha,
            scope=scope,
            lr_ttt=float(cfg["lr_ttt"]),
            lr_policy=float(cfg["lr_policy"]),
            kl_coef=float(cfg["kl_coef"]),
            awr_coef=float(cfg["awr_coef"]),
            imag_coef=float(cfg["imag_coef"]),
            max_delta_a=float(cfg["max_delta_a"]),
            device=device,
            amp=amp,
        )
        learner.load_resumable_state(
            frozen_state,
            expected_digest=expected_digest,
            expected_publish_id=expected_publish_id,
            expected_version=expected_version,
        )
        return learner

    @classmethod
    def from_resumable_bytes(
        cls,
        net: AIOM2Net,
        payload: bytes,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        scope: str = "planner_and_memory",
        device: Optional[torch.device] = None,
        amp: bool = False,
        expected_digest: Optional[str] = None,
        expected_publish_id: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> "OnlineFieldLearner":
        """Construct a fresh `OnlineFieldLearner` on `net` directly from immutable serialized `bytes` (`weights_only=True`, #207)."""
        raw = bytes(payload)
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        return cls.from_resumable_state(
            net,
            state,
            rank=rank,
            alpha=alpha,
            scope=scope,
            device=device,
            amp=amp,
            expected_digest=expected_digest,
            expected_publish_id=expected_publish_id,
            expected_version=expected_version,
        )

    @staticmethod
    def _validate_episode_shapes(ep: FieldEpisode, ep_idx: int = 0) -> None:
        """Upfront full tensor shape check so malformed episodes fail cleanly before touching candidate state (#192)."""
        if ep.cv_obs.ndim != 4 or ep.mv_obs.ndim != 4 or ep.pair.ndim != 4:
            raise ValueError(
                f"Episode {ep_idx}: expected 4D cv_obs/mv_obs/pair, got "
                f"{tuple(ep.cv_obs.shape)}, {tuple(ep.mv_obs.shape)}, {tuple(ep.pair.shape)}"
            )
        B, T, ncv, _ = ep.cv_obs.shape
        nmv = int(ep.mv_obs.shape[2])
        if B <= 0 or T <= 0:
            raise ValueError(f"Episode {ep_idx}: empty batch/time shape ({B}, {T})")
        checks: list[tuple[str, torch.Tensor, tuple[int, ...]]] = [
            ("mv_obs", ep.mv_obs, (B, T, nmv, int(ep.mv_obs.shape[3]))),
            ("pair", ep.pair, (B, T, ncv, nmv)),
            ("cm", ep.cm, (B, T, ncv)),
            ("mm", ep.mm, (B, T, nmv)),
            ("a_can", ep.a_can, (B, T, nmv)),
            ("y_band", ep.y_band, (B, T, ncv)),
            ("tgt_band", ep.tgt_band, (B, T, ncv)),
            ("lo_rel_b", ep.lo_rel_b, (B, T, ncv)),
            ("hi_rel_b", ep.hi_rel_b, (B, T, ncv)),
            ("band_over_tol", ep.band_over_tol, (B, T, ncv)),
            ("is_trk", ep.is_trk, (B, T, ncv)),
            ("is_zon", ep.is_zon, (B, T, ncv)),
            ("known", ep.known, (B, T, ncv)),
            ("prio", ep.prio, (B, T, ncv)),
            ("step_cost", ep.step_cost, (B, T)),
        ]
        if ep.coord_offset is not None:
            checks.append(("coord_offset", ep.coord_offset, (B, T, ncv)))
        if ep.coord_scale is not None:
            checks.append(("coord_scale", ep.coord_scale, (B, T, ncv)))
        if ep.raw_band_over_tol is not None:
            checks.append(("raw_band_over_tol", ep.raw_band_over_tol, (B, T, ncv)))
        if ep.zone_weight is not None:
            checks.append(("zone_weight", ep.zone_weight, (B, T, ncv)))
        if ep.a_prop_can is not None:
            checks.append(("a_prop_can", ep.a_prop_can, (B, T, nmv)))
        if ep.cv_age_steps is not None:
            checks.append(("cv_age_steps", ep.cv_age_steps, (B, T, ncv)))
        if ep.time_index is not None:
            checks.append(("time_index", ep.time_index, (T,)))
        for name, ten, exp_shape in checks:
            if tuple(ten.shape) != exp_shape:
                raise ValueError(
                    f"Episode {ep_idx}: field {name!r} has shape {tuple(ten.shape)}, expected {exp_shape}"
                )
        if ep.seg_id is not None and tuple(ep.seg_id.shape) not in ((B, T), (B, T, ncv)):
            raise ValueError(
                f"Episode {ep_idx}: field 'seg_id' has shape {tuple(ep.seg_id.shape)}, expected {(B, T)} or {(B, T, ncv)}"
            )
        if ep.time_index is not None:
            _validate_time_index(ep.time_index, T, ctx=f"Episode {ep_idx}")

    def _compute_ttt_loss_audit(
        self,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_exec: torch.Tensor,
        t0: int,
        t1: int,
        *,
        require_fresh_response: bool = False,
        controlled_only: bool = False,
        ttt_head: Optional[nn.Module] = None,
        exclude_trained_keys: Optional[set[tuple[str, str, int]]] = None,
    ) -> dict[str, Any]:
        """Compute World-TTT loss strictly inside `[t0, t1)` with causal sample-age, controlled-CV, and ancestor-training auditing."""
        head = self.ttt_head if ttt_head is None else ttt_head
        t_end = min(int(t1), int(ep.cv_obs.shape[1]))
        dev = h_cv.device
        cm = ep.cm[:, t0:t_end].to(dev)
        mm = ep.mm[:, t0:t_end].to(dev)
        known = ep.known[:, t0:t_end].to(dev)
        B_cur = int(cm.shape[0])

        # Controlled (tracked or zone) CV mask in `[t0, t_end)` — never includes DV rows!
        ctrl_mask = (cm > 0.5) & (
            (ep.is_trk[:, t0:t_end].to(dev) > 0.5) | (ep.is_zon[:, t0:t_end].to(dev) > 0.5)
        )
        active_ch_mask = ctrl_mask.any(dim=1)  # (B, ncv)
        total_active_channels = int(active_ch_mask.sum().item())
        active_unit_mask = active_ch_mask.any(dim=1)  # (B,)
        total_active_units = int(active_unit_mask.sum().item())

        # Issue #185/#232/#236:
        # - Unverifiable normalized coordinate scale (`scale_verifiable=False`, `scale_mode='unknown'`, or
        #   missing `coord_scale` under `normalized_converted`) is ALWAYS filtered from BOTH Stage-A World-TTT
        #   training labels (`require_fresh_response=False`) AND Stage-C holdout verification!
        # - Missing `cv_age_steps` blocks Stage-C holdout verification (`require_fresh_response=True`).
        wp_ev = audit_world_pred_scale_evidence(
            head,
            ep,
            t0=t0,
            t1=t_end,
            controlled_only=controlled_only,
        )
        bad_wp_scale = not bool(wp_ev["verifiable"])
        bad_scale = (
            (not bool(ep.scale_verifiable))
            or (ep.scale_mode == "unknown")
            or (ep.scale_mode == "normalized_converted" and ep.coord_scale is None)
            or bad_wp_scale
        )
        miss_age = bool(require_fresh_response and ep.cv_age_steps is None)
        if bad_scale or miss_age:
            zero_loss = (h_cv.sum() * 0.0) if h_cv.requires_grad else torch.zeros((), device=dev)
            per_unit = [
                {
                    "unit_idx": b_i,
                    "response_pairs": 0,
                    "unique_samples": 0,
                    "covered_channels": 0,
                    "active_channels": int(active_ch_mask[b_i].sum().item()),
                    "missing_sample_age": ep.cv_age_steps is None,
                    "unverifiable_scale": bad_scale,
                    "unverifiable_world_pred_scale": bad_wp_scale,
                    "ancestor_trained_samples": 0,
                    "verified": False,
                }
                for b_i in range(B_cur)
            ]
            return {
                "loss": zero_loss,
                "horizon_loss_sum": [0.0] * len(head.HORIZONS),
                "horizon_valid_cnt": [0] * len(head.HORIZONS),
                "valid_pairs": 0,
                "unique_samples": 0,
                "covered_channels": 0,
                "active_channels": total_active_channels,
                "covered_units": 0,
                "active_units": total_active_units,
                "missing_sample_age": ep.cv_age_steps is None,
                "unverifiable_scale": bad_scale,
                "unverifiable_world_pred_scale": bad_wp_scale,
                "ancestor_trained_samples": 0,
                "sample_keys": set(),
                "per_unit": per_unit,
            }

        # Same-coordinate process level: `y_band * coord_scale + coord_offset` cancels setpoint shifts
        # under normalized telemetry (#163), converts across explicit constant-tol scale changes (#232),
        # and stays exact (`y / band`) under physical units.
        off = ep.coord_offset if ep.coord_offset is not None else ep.tgt_band
        sc_seg = ep.coord_scale[:, :t_end].to(dev) if ep.coord_scale is not None else None
        if sc_seg is not None:
            y_level_seg = ep.y_band[:, :t_end].to(dev) * sc_seg + off[:, :t_end].to(dev)
        else:
            y_level_seg = (ep.y_band[:, :t_end] + off[:, :t_end]).to(dev)
        kn_seg = ep.known[:, :t_end].to(dev)
        seg_seg = ep.seg_id[:, :t_end].to(dev) if ep.seg_id is not None else None
        age_seg = ep.cv_age_steps[:, :t_end].to(dev) if ep.cv_age_steps is not None else None

        ttt_scale_mask = ctrl_mask if controlled_only else (cm > 0.5)
        dy_pred = OnlineFieldLearner._predict_ttt_in_band(
            head, ep, h_cv, z_pair, a_exec, cm, mm, t0, t_end, scale_check_mask=ttt_scale_mask
        )  # (B, L, ncv, 3)
        t_idx = torch.arange(t0, t_end, device=dev)
        L_cur = max(0, int(t_end - t0))
        has_time_index = ep.time_index is not None
        ti_list: Optional[list[int]] = None
        if has_time_index and ep.time_index is not None:
            ti_all = _validate_time_index(ep.time_index, int(ep.cv_obs.shape[1]), ctx="_compute_ttt_loss_audit")
            ti_list = ti_all[:t_end]
        if ti_list is not None and L_cur > 0:
            t0_abs = ti_list[t0]
            d_from_t0_f = [float(ti_list[t0 + j] - t0_abs) for j in range(L_cur)]
        else:
            d_from_t0_f = [float(j) for j in range(L_cur)]
        d_from_t0_64 = torch.tensor(d_from_t0_f, device=dev, dtype=torch.float64)[None, :, None]

        check_anc = (
            require_fresh_response
            and bool(exclude_trained_keys)
            and ep.source_id is not None
            and ti_list is not None
        )
        src_id_str = str(ep.source_id) if check_anc else ""
        u_ids_list = list(_resolve_canonical_unit_keys(ep)) if check_anc else []

        losses: list[torch.Tensor] = []
        horizon_loss_sum: list[float] = [0.0] * len(head.HORIZONS)
        horizon_valid_cnt: list[int] = [0] * len(head.HORIZONS)
        valid_pairs = 0
        unique_samples: set[tuple[int, int, int | float]] = set()
        covered_channels: set[tuple[int, int]] = set()
        ancestor_trained: set[tuple[int, int, int | float]] = set()
        unit_pairs = [0] * B_cur
        unit_unique: list[set[tuple[int, int | float]]] = [set() for _ in range(B_cur)]
        unit_cov_ch: list[set[int]] = [set() for _ in range(B_cur)]
        unit_anc_trained: list[set[tuple[int, int | float]]] = [set() for _ in range(B_cur)]

        for hi, h_off in enumerate(head.HORIZONS):
            h_int = int(h_off)
            tf = (t_idx + h_int).clamp_max(max(0, t_end - 1))
            in_bounds = ((t_idx + h_int) < t_end).float()[None, :, None]
            valid = in_bounds * cm * known * kn_seg[:, tf]
            if controlled_only:
                valid = valid * ctrl_mask.float()
            if seg_seg is not None:
                same_seg = (seg_seg[:, tf] == seg_seg[:, t0:t_end]).float()
                if same_seg.ndim == 2:
                    same_seg = same_seg[..., None]
                valid = valid * same_seg
            if ti_list is not None:
                # Exact Python-int horizon difference check (guards against recording gaps without float32 ULP
                # precision loss or int64 subtraction overflow on large timestamps, #224/#242). Applies to both
                # training (`require_fresh_response=False`) and holdout verification (`require_fresh_response=True`).
                gap_ok_list = [
                    ((t0 + j + h_int) < t_end) and ((ti_list[t0 + j + h_int] - ti_list[t0 + j]) == h_int)
                    for j in range(L_cur)
                ]
                gap_ok = torch.tensor(gap_ok_list, device=dev, dtype=valid.dtype)[None, :, None]
                valid = valid * gap_ok
            if require_fresh_response:
                assert age_seg is not None
                age_t_64 = age_seg[:, t0:t_end].to(torch.float64)
                age_tf_64 = age_seg[:, tf].to(torch.float64)
                # Given exact `time[tf] - time[t] == h_int` (enforced above) and strictly increasing timestamps
                # (`d = time[t] - time[t0] >= 0`):
                #   - `t - age_t >= t0 - 1e-4`  <=>  `age_t <= d + 1e-4`
                #   - `tf - age_tf > t + 1e-4`  <=>  `age_tf < h_int - 1e-4`
                #   - `tf - age_tf >= t0 - 1e-4` is strictly implied since `h_int - 1e-4 < d + h_int + 1e-4`.
                # Relative differences in float64 avoid adding tiny tolerances onto large absolute timestamps (#242).
                fresh = (
                    torch.isfinite(age_t_64)
                    & torch.isfinite(age_tf_64)
                    & (age_t_64 >= -1e-4)
                    & (age_tf_64 >= -1e-4)
                    & (age_t_64 <= d_from_t0_64 + 1e-4)
                    & (age_tf_64 < float(h_int) - 1e-4)
                ).to(valid.dtype)
                valid = valid * fresh
            # Issue #193/#224: exclude holdout pairs whose action or sample timestamps were already seen during
            # prior promoted training of the current ancestor adapter (using exact acquisition `time_index[tf]`).
            if check_anc and exclude_trained_keys is not None and ti_list is not None and int(round(float(valid.sum().item()))) > 0:
                nz_pre = (valid > 0.5).nonzero(as_tuple=False).detach().cpu()
                age_t_cpu = age_seg[:, t0:t_end].detach().cpu() if age_seg is not None else None
                age_tf_cpu = age_seg[:, tf].detach().cpu() if age_seg is not None else None
                tf_cpu = tf.detach().cpu().tolist()
                blocked_coords: list[tuple[int, int, int]] = []
                for b_i, t_i, c_i in nz_pre.tolist():
                    abs_t = int(ti_list[t0 + t_i])
                    abs_tf = int(ti_list[tf_cpu[t_i]])
                    a_t_f = float(age_t_cpu[b_i, t_i, c_i].item()) if age_t_cpu is not None else 0.0
                    a_tf_f = float(age_tf_cpu[b_i, t_i, c_i].item()) if age_tf_cpu is not None else 0.0
                    abs_src_t = _canonical_sample_time(abs_t, a_t_f)
                    abs_src_tf = _canonical_sample_time(abs_tf, a_tf_f)
                    u_str = u_ids_list[b_i]
                    if (
                        (src_id_str, u_str, abs_t) in exclude_trained_keys
                        or (src_id_str, u_str, abs_src_t) in exclude_trained_keys
                        or (src_id_str, u_str, abs_src_tf) in exclude_trained_keys
                    ):
                        blocked_coords.append((b_i, t_i, c_i))
                        ancestor_trained.add((b_i, c_i, abs_src_tf))
                        unit_anc_trained[b_i].add((c_i, abs_src_tf))
                if blocked_coords:
                    valid = valid.clone()
                    for b_i, t_i, c_i in blocked_coords:
                        valid[b_i, t_i, c_i] = 0.0
            v_cnt = int(round(float(valid.sum().item())))
            valid_pairs += v_cnt
            if require_fresh_response and v_cnt > 0:
                assert age_seg is not None
                nz = (valid > 0.5).nonzero(as_tuple=False).detach().cpu()
                age_tf_cpu_u = age_seg[:, tf].detach().cpu()
                tf_cpu_u = tf.detach().cpu().tolist()
                for b_i, t_i, c_i in nz.tolist():
                    a_tf_val = float(age_tf_cpu_u[b_i, t_i, c_i].item())
                    t_row_base = int(ti_list[tf_cpu_u[t_i]]) if ti_list is not None else int(tf_cpu_u[t_i])
                    s_key = _canonical_sample_time(t_row_base, a_tf_val)
                    unique_samples.add((b_i, c_i, s_key))
                    unit_pairs[b_i] += 1
                    unit_unique[b_i].add((c_i, s_key))
                    if bool(active_ch_mask[b_i, c_i].item()):
                        covered_channels.add((b_i, c_i))
                        unit_cov_ch[b_i].add(c_i)
            raw_dy = y_level_seg[:, tf] - y_level_seg[:, t0:t_end]
            if sc_seg is not None:
                raw_dy = raw_dy / sc_seg[:, t0:t_end].clamp_min(1e-12)
            dy_true = raw_dy.clamp(-20.0, 20.0)
            if (not require_fresh_response) or v_cnt > 0:
                l_sum_t = (F.smooth_l1_loss(dy_pred[..., hi], dy_true, beta=0.20, reduction="none") * valid).sum()
                horizon_loss_sum[hi] = float(l_sum_t.detach().item())
                horizon_valid_cnt[hi] = v_cnt
                l_h = l_sum_t / valid.sum().clamp_min(1.0)
                losses.append(l_h)

        per_unit = []
        covered_units = 0
        for b_i in range(B_cur):
            act_c = int(active_ch_mask[b_i].sum().item())
            cov_c = len(unit_cov_ch[b_i])
            u_ok = act_c > 0 and cov_c > 0 and unit_pairs[b_i] > 0 and len(unit_unique[b_i]) > 0
            if u_ok:
                covered_units += 1
            per_unit.append(
                {
                    "unit_idx": b_i,
                    "response_pairs": unit_pairs[b_i],
                    "unique_samples": len(unit_unique[b_i]),
                    "covered_channels": cov_c,
                    "active_channels": act_c,
                    "missing_sample_age": False,
                    "unverifiable_scale": False,
                    "ancestor_trained_samples": len(unit_anc_trained[b_i]),
                    "verified": u_ok,
                }
            )
        loss_val = sum(losses) / float(len(losses)) if losses else torch.zeros((), device=dev)
        return {
            "loss": loss_val,
            "horizon_loss_sum": horizon_loss_sum,
            "horizon_valid_cnt": horizon_valid_cnt,
            "valid_pairs": valid_pairs,
            "unique_samples": len(unique_samples),
            "covered_channels": len(covered_channels),
            "active_channels": total_active_channels,
            "covered_units": covered_units,
            "active_units": total_active_units,
            "missing_sample_age": False,
            "unverifiable_scale": False,
            "unverifiable_world_pred_scale": False,
            "ancestor_trained_samples": len(ancestor_trained),
            "sample_keys": unique_samples,
            "per_unit": per_unit,
        }

    def _compute_ttt_loss_stats(
        self,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_exec: torch.Tensor,
        t0: int,
        t1: int,
        *,
        require_fresh_response: bool = False,
        controlled_only: bool = False,
        ttt_head: Optional[nn.Module] = None,
    ) -> tuple[torch.Tensor, int, int, int, int]:
        """Return `(loss, valid_pairs, unique_target_samples, covered_controlled_channels, active_controlled_channels)`."""
        st = self._compute_ttt_loss_audit(
            ep,
            h_cv,
            z_pair,
            a_exec,
            t0,
            t1,
            require_fresh_response=require_fresh_response,
            controlled_only=controlled_only,
            ttt_head=ttt_head,
        )
        return (
            st["loss"],
            st["valid_pairs"],
            st["unique_samples"],
            st["covered_channels"],
            st["active_channels"],
        )

    def _compute_ttt_loss_with_count(
        self,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_exec: torch.Tensor,
        t0: int,
        t1: int,
        *,
        require_fresh_response: bool = False,
        ttt_head: Optional[nn.Module] = None,
    ) -> tuple[torch.Tensor, int]:
        """Compute World-TTT loss strictly inside `[t0, t1)` (both origin & target endpoints inside segment)."""
        loss, valid_pairs, _, _, _ = self._compute_ttt_loss_stats(
            ep, h_cv, z_pair, a_exec, t0, t1, require_fresh_response=require_fresh_response, ttt_head=ttt_head
        )
        return loss, valid_pairs

    def _compute_ttt_loss(
        self,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_exec: torch.Tensor,
        t0: int,
        t1: int,
        *,
        ttt_head: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        loss, _ = self._compute_ttt_loss_with_count(ep, h_cv, z_pair, a_exec, t0, t1, ttt_head=ttt_head)
        return loss

    @staticmethod
    def _predict_ttt_in_band(
        head: nn.Module,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_in: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        t0: int,
        t1: int,
        *,
        scale_check_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Invoke `head` and express predictions in observation-bandwidth `(y_{t+h} - y_t) / band_t` units (#265/#269).

        Heads with `output_units == 'band'` (new M.3 `DeployableWorldHeadM3` and M.2 `PublicWorldTTTHead`)
        pass through untouched. Legacy pre-#265 M.3 heads with `output_units == 'tol'` are converted per
        channel at each origin step `t` via `audit_world_pred_scale_evidence`, refusing to substitute
        boundary-clamped `[1, 200]` cost weights (`band_over_tol`) as exact conversion scales on legacy
        archives missing `raw_band_over_tol`.
        """
        check_m = scale_check_mask if scale_check_mask is not None else (cm > 0.5)
        ev = audit_world_pred_scale_evidence(head, ep, t0=t0, t1=t1, active_mask=check_m)
        if not ev["needs_conversion"]:
            return head(h_cv, z_pair, a_in, cm, mm)
        if not ev["verifiable"] or ev["scale"] is None:
            raise UnverifiableWorldPredScaleError(
                f"Cannot convert legacy world head (output_units='tol') to band units ({ev['reason']}; "
                f"ambiguous_entries={ev['ambiguous_entries']}): legacy archive lacks unclipped "
                f"`raw_band_over_tol` on active channels at/beyond the [1.0, 200.0] `band_over_tol` clamp "
                f"boundary. Re-import telemetry with current FieldTelemetryRecorder or use a 'band'-unit head."
            )
        dy_hat = head(h_cv, z_pair, a_in, cm, mm)
        bot = ev["scale"].to(device=dy_hat.device, dtype=dy_hat.dtype)
        dy_hat = dy_hat / bot.clamp_min(1e-12)[..., None]
        if scale_check_mask is not None:
            dy_hat = dy_hat * scale_check_mask.to(device=dy_hat.device, dtype=dy_hat.dtype)[..., None]
        return dy_hat

    def _compute_imagined_cost(
        self,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_pol: torch.Tensor,
        t0: int,
        t1: int,
        *,
        ttt_head: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        head = self.ttt_head if ttt_head is None else ttt_head
        dev = h_cv.device
        cm = ep.cm[:, t0:t1].to(dev)
        mm = ep.mm[:, t0:t1].to(dev)
        y_b = ep.y_band[:, t0:t1].to(dev)
        lo_b = ep.lo_rel_b[:, t0:t1].to(dev)
        hi_b = ep.hi_rel_b[:, t0:t1].to(dev)
        b_over_t = ep.band_over_tol[:, t0:t1].to(dev)
        zon_w, _, _ = ep.resolve_zone_weights(t0, t1, device=dev)
        w_trk = cm * ep.is_trk[:, t0:t1].to(dev) * ep.known[:, t0:t1].to(dev) * ep.prio[:, t0:t1].to(dev)
        w_zon = cm * ep.is_zon[:, t0:t1].to(dev) * ep.known[:, t0:t1].to(dev) * zon_w

        cost_scale_mask = (w_trk + w_zon) > 0.0
        dy_hat = OnlineFieldLearner._predict_ttt_in_band(
            head, ep, h_cv, z_pair, a_pol, cm, mm, t0, t1, scale_check_mask=cost_scale_mask
        )  # (B, L, ncv, 3)
        h_weights = (0.20, 0.35, 0.45)
        tot_cost = torch.zeros((), device=dev)
        cv_den = (w_trk + w_zon).sum().clamp_min(1.0)
        for hi, hw in enumerate(h_weights):
            y_fut = y_b + dy_hat[..., hi]  # predicted (y_{t+h} - tgt_t) / band
            e_trk = (y_fut * b_over_t).clamp(-50.0, 50.0)
            c_trk = (F.smooth_l1_loss(e_trk, torch.zeros_like(e_trk), beta=0.25, reduction="none") * w_trk).sum()
            v_lo = F.relu(lo_b - y_fut) * b_over_t
            v_hi = F.relu(y_fut - hi_b) * b_over_t
            v_tot = (v_lo + v_hi).clamp(0.0, 50.0)
            c_zon = (10.0 * (v_tot + 0.5 * v_tot.square()) * w_zon).sum()
            tot_cost = tot_cost + hw * (c_trk + c_zon) / cv_den
        c_mv = 0.04 * (a_pol.square() * mm).sum() / mm.sum().clamp_min(1.0)
        return tot_cost + c_mv

    def _compute_public_awr(
        self,
        ep: FieldEpisode,
        a_pol: torch.Tensor,
        t0: int,
        t1: int,
        gamma: float = 0.96,
    ) -> torch.Tensor:
        """Compute discounted public AWR strictly inside `[t0, t1)` (returns truncated at `t1 - 1`, never reading past `t1`)."""
        dev = a_pol.device
        costs = ep.step_cost[:, t0:t1].to(dev)  # (B, L_seg)
        B, L_seg = costs.shape
        G_sl = torch.zeros_like(costs)
        acc = torch.zeros(B, device=dev)
        for t in range(L_seg - 1, -1, -1):
            acc = costs[:, t] + float(gamma) * acc
            G_sl[:, t] = acc
        g_mu = G_sl.mean(dim=1, keepdim=True)
        g_sd = G_sl.std(dim=1, keepdim=True).clamp_min(0.25)
        adv = ((g_mu - G_sl) / g_sd).clamp(0.0, 3.0)
        w = torch.exp(0.75 * adv) * (adv > 0.05).float()
        mm = ep.mm[:, t0:t1].to(dev)
        a_exec = ep.a_can[:, t0:t1].to(dev)
        w_m = w[:, :, None] * mm
        if float(w_m.sum().item()) <= 1e-6:
            return torch.zeros((), device=dev)
        return (F.smooth_l1_loss(a_pol, a_exec, beta=0.10, reduction="none") * w_m).sum() / w_m.sum().clamp_min(1.0)

    @staticmethod
    def _has_valid_provenance(ep: FieldEpisode) -> bool:
        if not isinstance(ep.source_id, str) or not ep.source_id.strip():
            return False
        if ep.time_index is None or ep.time_index.ndim != 1 or ep.time_index.dtype not in _INT_TIME_INDEX_DTYPES:
            return False
        T = int(ep.cv_obs.shape[1])
        if int(ep.time_index.shape[0]) != T:
            return False
        ti_vals = [int(v) for v in ep.time_index.detach().cpu().tolist()]
        if any(ti_vals[i + 1] <= ti_vals[i] for i in range(len(ti_vals) - 1)):
            return False
        return True

    def adapt_from_episodes(
        self,
        episodes: Sequence[FieldEpisode],
        *,
        ttt_steps: int = 12,
        policy_steps: int = 8,
        max_seq_len: int = 160,
        val_frac: float = 0.25,
        allow_partial_batch_coverage: bool = False,
        require_provenance_for_multi_episode: bool = False,
        require_provenance_for_cross_call: bool = True,
        allow_executed_only: bool = False,
        require_action_evidence: bool = True,
        commit_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> FieldAdaptReport:
        """Run transactional, idempotent zero-Oracle World-TTT + Imagination/AWR adaptation (#162/#189/#190/#192/#193/#195/#197/#199/#217).

        Ownership & concurrency guarantees:
          - Inputs are snapshotted into a private `tuple[FieldEpisode, ...]` with detached cloned tensors
            at call entry (callers should hand off finished/quiescent episodes) so shape checks, canonical
            idempotency fingerprinting, splitting, training, and Stage-C holdout verification all read the
            exact same immutable private copy.
          - Caller retry keys (`idempotency_key`, or legacy alias `commit_id`) are strictly separated from
            server-generated non-reusable `publish_id` tokens: retrying the same key with identical inputs
            returns a deep copy of the previously committed `FieldAdaptReport`; reusing a key with different
            inputs or config raises `IdempotencyConflictError` before training starts.
          - Cross-call provenance verification (#217): once an adapter has promoted training history, later
            calls from a distinct ephemeral recorder UUID (or missing provenance) are flagged
            `cross_call_provenance_verified=False` and blocked from promotion under default
            `require_provenance_for_cross_call=True` (candidate weights are still fitted and snapshotted).
            Independent verification across calls requires either a stable upstream/archive `source_id`
            (`source_id_origin in ('caller', 'archive')`) on both prior and current streams, or continuing
            on the exact same in-memory recorder stream.
          - Returned `FieldAdaptReport` objects (including nested `val_unit_coverage` lists) are deep-copied
            at every boundary so mutating caller-held reports cannot corrupt `history` or idempotency state.
          - All writers (`adapt_from_episodes`, `verify_or_rollback`) serialize on `_write_lock` while
            readers (`export_deploy_bundle`, `export_deploy_controller`) only acquire `_commit_lock` briefly.
        """
        raw_episodes = tuple(episodes)
        if not raw_episodes:
            raise ValueError("adapt_from_episodes requires at least 1 FieldEpisode")
        frozen_episodes = tuple(ep.clone() for ep in raw_episodes)
        for idx_v, ep_v in enumerate(frozen_episodes):
            self._validate_episode_shapes(ep_v, ep_idx=idx_v)
            if ep_v.action_source == "executed_only" and not allow_executed_only:
                raise ValueError(
                    f"Episode {idx_v}: action_source='executed_only' (no proposed or confirmed command origin); "
                    f"pass allow_executed_only=True to explicitly opt in"
                )
        if commit_id is not None and idempotency_key is not None and str(commit_id) != str(idempotency_key):
            raise ValueError("Conflicting commit_id and idempotency_key arguments")
        raw_key = idempotency_key if idempotency_key is not None else commit_id
        user_key: Optional[str] = None
        if raw_key is not None:
            user_key = str(raw_key)
            if not user_key.strip():
                raise ValueError("idempotency_key/commit_id must be a non-empty string when provided")
        req_digest = (
            self._compute_adapt_request_digest(
                frozen_episodes,
                ttt_steps=ttt_steps,
                policy_steps=policy_steps,
                max_seq_len=max_seq_len,
                val_frac=val_frac,
                allow_partial_batch_coverage=allow_partial_batch_coverage,
                require_provenance_for_multi_episode=require_provenance_for_multi_episode,
                require_provenance_for_cross_call=require_provenance_for_cross_call,
                allow_executed_only=allow_executed_only,
                require_action_evidence=require_action_evidence,
            )
            if user_key is not None
            else None
        )
        with self._write_lock:
            return self._adapt_from_episodes_locked(
                frozen_episodes,
                ttt_steps=ttt_steps,
                policy_steps=policy_steps,
                max_seq_len=max_seq_len,
                val_frac=val_frac,
                allow_partial_batch_coverage=allow_partial_batch_coverage,
                require_provenance_for_multi_episode=require_provenance_for_multi_episode,
                require_provenance_for_cross_call=require_provenance_for_cross_call,
                require_action_evidence=require_action_evidence,
                user_key=user_key,
                req_digest=req_digest,
            )

    def _adapt_from_episodes_locked(
        self,
        episodes: Sequence[FieldEpisode],
        *,
        ttt_steps: int,
        policy_steps: int,
        max_seq_len: int,
        val_frac: float,
        allow_partial_batch_coverage: bool,
        require_provenance_for_multi_episode: bool,
        require_provenance_for_cross_call: bool,
        require_action_evidence: bool,
        user_key: Optional[str],
        req_digest: Optional[str],
    ) -> FieldAdaptReport:
        dev = self.device
        with self._commit_lock:
            base_snap = self._current
        if user_key is not None:
            existing = base_snap.find_idempotency_record(user_key)
            if existing is not None:
                if existing.request_digest == req_digest:
                    return copy.deepcopy(existing.report)
                raise IdempotencyConflictError(
                    f"Idempotency key {user_key!r} already committed with different episodes or adaptation parameters"
                )
        min_val_len = max(base_snap.ttt_head.HORIZONS) + 1
        total_steps = sum(int(ep.cv_obs.shape[1]) for ep in episodes)
        all_have_prov = all(self._has_valid_provenance(ep) for ep in episodes)
        ep_origins_list = [str(ep.source_id_origin) for ep in episodes]
        unique_source_ids = {str(ep.source_id) for ep in episodes if ep.source_id is not None}
        all_verified_origins = all(ep.source_id_origin in VERIFIED_PROVENANCE_ORIGINS for ep in episodes)
        if len(episodes) <= 1:
            cross_ep_indep_verified = True
        elif not all_have_prov:
            cross_ep_indep_verified = False
        elif len(unique_source_ids) == 1:
            cross_ep_indep_verified = True
        else:
            cross_ep_indep_verified = all_verified_origins

        prior_sources = {k[0] for k in base_snap.trained_keys}
        prior_origins = dict(base_snap.trained_source_origins)
        if base_snap.has_untraceable_training:
            # Issue #222: once the active approved adapter has trained on untraceable episodes (missing
            # source_id or time_index), subsequent calls cannot claim cross-call holdout independence even
            # when the new batch carries valid provenance.
            cross_call_prov_verified = False
        elif not prior_sources:
            cross_call_prov_verified = True
        elif not all_have_prov:
            cross_call_prov_verified = False
        elif all_verified_origins and all(
            prior_origins.get(ps) in VERIFIED_PROVENANCE_ORIGINS for ps in prior_sources
        ):
            cross_call_prov_verified = True
        elif len(prior_sources) == 1 and all(str(ep.source_id) in prior_sources for ep in episodes):
            cross_call_prov_verified = True
        else:
            cross_call_prov_verified = False

        # Issue #223: verify unit-identity consistency across calls on shared sources:
        #   - reject legacy unprefixed/mixed unit-key snapshots as unverifiable across calls,
        #   - reject mixing auto-slot (`__slot__:`) and explicit caller IDs (`__id__:`) on the same source,
        #   - require explicit caller `unit_ids` for multi-unit (`B > 1`) cross-call matching on the same source.
        if cross_call_prov_verified and prior_sources:
            prior_units_by_src: dict[str, set[str]] = {}
            for s_k, u_k, _ in base_snap.trained_keys:
                prior_units_by_src.setdefault(s_k, set()).add(u_k)
            for ep in episodes:
                if ep.source_id is None:
                    continue
                s_id = str(ep.source_id)
                if s_id not in prior_units_by_src:
                    continue
                p_u = prior_units_by_src[s_id]
                cur_u = _resolve_canonical_unit_keys(ep)
                has_legacy_unprefixed = any(
                    not (uk.startswith(_UNIT_KEY_SLOT_PREFIX) or uk.startswith(_UNIT_KEY_ID_PREFIX))
                    for uk in p_u
                )
                if has_legacy_unprefixed:
                    cross_call_prov_verified = False
                    break
                p_slots = {uk for uk in p_u if uk.startswith(_UNIT_KEY_SLOT_PREFIX)}
                p_ids = {uk for uk in p_u if uk.startswith(_UNIT_KEY_ID_PREFIX)}
                c_slots = {uk for uk in cur_u if uk.startswith(_UNIT_KEY_SLOT_PREFIX)}
                c_ids = {uk for uk in cur_u if uk.startswith(_UNIT_KEY_ID_PREFIX)}
                if (p_slots and c_ids) or (p_ids and c_slots):
                    cross_call_prov_verified = False
                    break
                if p_slots and c_slots and (len(p_slots) > 1 or len(c_slots) > 1):
                    cross_call_prov_verified = False
                    break

        # Within-call shared-source unit-identity consistency (#223)
        if cross_ep_indep_verified and len(episodes) > 1:
            by_src_units: dict[str, list[tuple[str, ...]]] = {}
            for ep in episodes:
                if self._has_valid_provenance(ep):
                    by_src_units.setdefault(str(ep.source_id), []).append(_resolve_canonical_unit_keys(ep))
            for u_lists in by_src_units.values():
                if len(u_lists) <= 1:
                    continue
                all_u = {uk for ul in u_lists for uk in ul}
                has_slot = any(uk.startswith(_UNIT_KEY_SLOT_PREFIX) for uk in all_u)
                has_id = any(uk.startswith(_UNIT_KEY_ID_PREFIX) for uk in all_u)
                if has_slot and has_id:
                    cross_ep_indep_verified = False
                    break
                if has_slot and any(len(ul) > 1 for ul in u_lists):
                    cross_ep_indep_verified = False
                    break

        # Group episodes sharing a known `(source_id, time_index)` stream so train/val is cut ONCE on the
        # unified source timeline before windowing (preventing rolling-window holdout leakage, #190), while
        # registering EVERY participating episode including short episodes with `L_val = 0` (#189).
        source_groups: dict[tuple[str, Any], list[tuple[int, FieldEpisode]]] = {}
        group_order: list[tuple[str, Any]] = []
        for ep_idx, ep in enumerate(episodes):
            g_key: tuple[str, Any] = ("source", str(ep.source_id)) if self._has_valid_provenance(ep) else ("anon", ep_idx)
            if g_key not in source_groups:
                source_groups[g_key] = []
                group_order.append(g_key)
            source_groups[g_key].append((ep_idx, ep))

        train_eps: list[FieldEpisode] = []
        # Each val entry: (orig_ep_idx, orig_unit_indices, full_participating_window_ep, L_tr, L_val)
        val_entries: list[tuple[int, tuple[int, ...], FieldEpisode, int, int]] = []
        val_conflicts: list[dict[str, Any]] = []
        total_val_steps = 0

        def _detect_unit_holdout_conflicts(
            src_id_lbl: str,
            u_key_lbl: str,
            ref_cand: tuple[int, int, FieldEpisode, int, int, int, int],
            other_cand: tuple[int, int, FieldEpisode, int, int, int, int],
            t_cut_val: int,
        ) -> None:
            ref_ep_idx, ref_bi, ref_ep, _, _, _, _ = ref_cand
            oth_ep_idx, oth_bi, oth_ep, _, _, _, _ = other_cand
            if ref_ep.time_index is None or oth_ep.time_index is None:
                return
            ref_ti = ref_ep.time_index.detach().cpu().tolist()
            oth_ti = oth_ep.time_index.detach().cpu().tolist()
            ref_pos_by_t = {int(t): pos for pos, t in enumerate(ref_ti) if int(t) >= t_cut_val}
            if not ref_pos_by_t:
                return
            check_fields = ("cv_obs", "mv_obs", "a_can", "y_band", "known", "cm", "mm")
            for pos_o, t_o_raw in enumerate(oth_ti):
                t_o = int(t_o_raw)
                pos_r = ref_pos_by_t.get(t_o)
                if pos_r is None:
                    continue
                for fname in check_fields:
                    vr = getattr(ref_ep, fname)[ref_bi, pos_r].detach().cpu()
                    vo = getattr(oth_ep, fname)[oth_bi, pos_o].detach().cpu()
                    if tuple(vr.shape) != tuple(vo.shape) or not torch.allclose(vr, vo, atol=1e-5, rtol=1e-5, equal_nan=True):
                        val_conflicts.append(
                            {
                                "source_id": src_id_lbl,
                                "unit_key": u_key_lbl,
                                "timestamp": t_o,
                                "episodes": [ref_ep_idx, oth_ep_idx],
                                "units": [ref_bi, oth_bi],
                                "field": fname,
                            }
                        )
                        return
                ar = ref_ep.cv_age_steps
                ao = oth_ep.cv_age_steps
                if (ar is None) != (ao is None):
                    val_conflicts.append(
                        {
                            "source_id": src_id_lbl,
                            "unit_key": u_key_lbl,
                            "timestamp": t_o,
                            "episodes": [ref_ep_idx, oth_ep_idx],
                            "units": [ref_bi, oth_bi],
                            "field": "cv_age_steps",
                        }
                    )
                    return
                if ar is not None and ao is not None:
                    vr = ar[ref_bi, pos_r].detach().cpu()
                    vo = ao[oth_bi, pos_o].detach().cpu()
                    if tuple(vr.shape) != tuple(vo.shape) or not torch.allclose(vr, vo, atol=1e-5, rtol=1e-5, equal_nan=True):
                        val_conflicts.append(
                            {
                                "source_id": src_id_lbl,
                                "unit_key": u_key_lbl,
                                "timestamp": t_o,
                                "episodes": [ref_ep_idx, oth_ep_idx],
                                "units": [ref_bi, oth_bi],
                                "field": "cv_age_steps",
                            }
                        )
                        return

        for g_key in group_order:
            g_items = source_groups[g_key]
            single_has_dup_units = (
                len(g_items) == 1
                and g_key[0] == "source"
                and len(set(_resolve_canonical_unit_keys(g_items[0][1]))) < int(g_items[0][1].cv_obs.shape[0])
            )
            if len(g_items) == 1 and not single_has_dup_units:
                ep_idx, ep = g_items[0]
                T = int(ep.cv_obs.shape[1])
                B_ep = int(ep.cv_obs.shape[0])
                t_start = max(0, T - int(max_seq_len))
                L = T - t_start
                if float(val_frac) > 0.0 and L >= 48:
                    cand_tr = max(16, int(round(L * (1.0 - float(val_frac)))))
                    t_val = (t_start + cand_tr) if (L - cand_tr >= min_val_len) else T
                else:
                    t_val = T
                L_tr = t_val - t_start
                L_val = T - t_val
                if L_tr > 0:
                    train_eps.append(ep.slice_time(t_start, t_val))
                # Always register the participating window (even when L_val == 0) preserving original ep_idx (#189)
                val_entries.append(
                    (ep_idx, tuple(range(B_ep)), ep.slice_time(t_start, T), L_tr, L_val if L_val >= min_val_len else 0)
                )
                if L_val >= min_val_len:
                    total_val_steps += L_val
            else:
                # Shared-source rolling/overlapping/re-grouped windows (#190/#225):
                # compute ONE global source cutoff `t_cut_src`, then select ONE authoritative holdout
                # history per `(source_id, canonical_unit_key)` regardless of batch ordering or splitting.
                src_id_lbl = str(g_key[1])
                t_min_src = min(int(ep.time_index[0].item()) for _, ep in g_items if ep.time_index is not None)
                t_max_src = max(int(ep.time_index[-1].item()) + 1 for _, ep in g_items if ep.time_index is not None)
                L_span = t_max_src - t_min_src
                L_eff = min(L_span, int(max_seq_len))
                t_win_start_src = t_max_src - L_eff
                if float(val_frac) > 0.0 and L_eff >= 48:
                    cand_tr = max(16, int(round(L_eff * (1.0 - float(val_frac)))))
                    t_cut_src = (t_win_start_src + cand_tr) if (L_eff - cand_tr >= min_val_len) else t_max_src
                else:
                    t_cut_src = t_max_src

                by_unit: dict[str, list[tuple[int, int, FieldEpisode, int, int, int, int]]] = {}
                unit_order: list[str] = []
                for ep_idx, ep in g_items:
                    assert ep.time_index is not None
                    T = int(ep.cv_obs.shape[1])
                    u_keys = _resolve_canonical_unit_keys(ep)
                    ti_ep_list = [int(v) for v in ep.time_index.detach().cpu().tolist()]
                    k_cut = bisect.bisect_left(ti_ep_list, t_cut_src)
                    # Training slice STRICTLY before global `t_cut_src` (zero overlap with holdout!)
                    tr0 = max(0, k_cut - int(max_seq_len))
                    tr1 = k_cut
                    if tr1 > tr0:
                        train_eps.append(ep.slice_time(tr0, tr1))
                    # Per-unit candidate holdout window ending at T with read-only prefix inside `[v0, k_cut)`
                    L_val_cand = T - k_cut
                    v0 = max(0, min(k_cut, T - int(max_seq_len)))
                    L_tr_v = k_cut - v0
                    t_end_src = int(ep.time_index[-1].item()) + 1
                    for b_i, u_k in enumerate(u_keys):
                        if u_k not in by_unit:
                            by_unit[u_k] = []
                            unit_order.append(u_k)
                        by_unit[u_k].append((ep_idx, b_i, ep, v0, L_tr_v, L_val_cand, t_end_src))

                # Select single authoritative representative per logical unit, verify overlapping holdout
                # consistency across duplicates, then re-batch winning units sharing `(ep_idx, v0, L_tr, L_val)`.
                grouped_selected: dict[tuple[int, int, int, int], tuple[FieldEpisode, list[int]]] = {}
                grouped_order: list[tuple[int, int, int, int]] = []
                for u_k in unit_order:
                    cands = by_unit[u_k]
                    valid_cands = [c for c in cands if c[5] >= min_val_len]
                    if valid_cands:
                        best_c = max(valid_cands, key=lambda c: (c[5], c[6], c[4], -c[0], -c[1]))
                        L_val_eff = best_c[5]
                    else:
                        best_c = max(cands, key=lambda c: (c[6], c[4], -c[0], -c[1]))
                        L_val_eff = 0
                    for oth_c in cands:
                        if oth_c is not best_c:
                            _detect_unit_holdout_conflicts(src_id_lbl, u_k, best_c, oth_c, t_cut_src)
                    ep_idx, b_i, ep, v0, L_tr_v, _, _ = best_c
                    b_key = (ep_idx, v0, L_tr_v, L_val_eff)
                    if b_key not in grouped_selected:
                        grouped_selected[b_key] = (ep, [])
                        grouped_order.append(b_key)
                    grouped_selected[b_key][1].append(b_i)

                for b_key in grouped_order:
                    ep_idx, v0, L_tr_v, L_val_eff = b_key
                    ep_src, b_idxs = grouped_selected[b_key]
                    b_idxs_sorted = sorted(b_idxs)
                    ep_win = ep_src.select_units(b_idxs_sorted).slice_time(v0, int(ep_src.cv_obs.shape[1]))
                    val_entries.append((ep_idx, tuple(b_idxs_sorted), ep_win, L_tr_v, L_val_eff))
                    if L_val_eff >= min_val_len:
                        total_val_steps += L_val_eff

        # Preserve original input order for reporting
        val_entries.sort(key=lambda item: (item[0], item[1]))

        # Issue #192/#195: run Stage A, Stage B, and Stage C evaluation strictly on isolated candidate clones
        # (`cand_net`, `cand_ttt`) cloned from immutable `base_snap`. `base_snap.net` and `base_snap.ttt_head`
        # are NEVER mutated in place; on Stage C pass, `(cand_net, cand_ttt)` are published via ONE atomic
        # snapshot reference swap.
        cand_net = copy.deepcopy(base_snap.net).to(dev)
        cand_ttt = copy.deepcopy(base_snap.ttt_head).to(dev)
        for p in cand_ttt.parameters():
            p.requires_grad_(True)

        # Audit realized MV action excitation independently from predictive holdout (#244):
        # zero-variation / resting traces contain no interventional action evidence to support
        # altering deployed control actions.
        min_act_var = 1e-4
        tr_total_act_units = 0
        tr_excited_units = 0
        action_exc_max = 0.0
        for ep_tr in train_eps:
            B_tr = int(ep_tr.cv_obs.shape[0])
            nmv_tr = int(ep_tr.mm.shape[2])
            for b_i in range(B_tr):
                mm_u = ep_tr.mm[b_i] > 0.5  # (T, nmv)
                if not bool(mm_u.any().item()):
                    continue
                tr_total_act_units += 1
                u_exc = 0.0
                du_slew_vals = ep_tr.mv_obs[b_i, :, :, 8][mm_u]
                if du_slew_vals.numel() > 0:
                    u_exc = max(u_exc, float(du_slew_vals.abs().max().item()))
                for m_i in range(nmv_tr):
                    col_m = mm_u[:, m_i]
                    if not bool(col_m.any().item()):
                        continue
                    a_col = ep_tr.a_can[b_i, :, m_i][col_m]
                    if a_col.numel() > 1:
                        u_exc = max(u_exc, float((a_col.max() - a_col.min()).item()))
                action_exc_max = max(action_exc_max, u_exc)
                if u_exc > min_act_var:
                    tr_excited_units += 1
        action_evidence_verified = (tr_total_act_units > 0) and (
            tr_excited_units == tr_total_act_units if not allow_partial_batch_coverage else tr_excited_units > 0
        )

        # Compute base foundation anchor outputs (lora_b=0) strictly on `cand_net` & `train_eps` + holdout tails!
        reset_field_lora(cand_net)
        cand_net.eval()
        base_anchors_tr: list[torch.Tensor] = []
        base_anchors_val: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
        with torch.no_grad():
            for ep_tr in train_eps:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                    out_b = cand_net.forward_seq(
                        ep_tr.cv_obs.to(dev),
                        ep_tr.mv_obs.to(dev),
                        ep_tr.pair.to(dev),
                        ep_tr.cm.to(dev),
                        ep_tr.mm.to(dev),
                    )
                    mu_b = out_b[0]
                base_anchors_tr.append((torch.tanh(mu_b.float()) * ep_tr.mm.to(dev)).detach())
            for orig_ep_idx, orig_u_idxs, ep_full, L_tr, L_val in val_entries:
                if L_val < min_val_len:
                    continue
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                    out_vb = cand_net.forward_seq(
                        ep_full.cv_obs.to(dev),
                        ep_full.mv_obs.to(dev),
                        ep_full.pair.to(dev),
                        ep_full.cm.to(dev),
                        ep_full.mm.to(dev),
                    )
                    mu_vb = out_vb[0][:, L_tr:]
                mm_vt = ep_full.mm[:, L_tr:].to(dev)
                base_anchors_val[(orig_ep_idx, orig_u_idxs)] = (torch.tanh(mu_vb.float()) * mm_vt).detach()

        # Restore starting approved LoRA & TTT weights into the isolated candidate copy
        load_field_lora_state(cand_net, base_snap.lora_state)
        cand_ttt.load_state_dict({k: v.to(dev) for k, v in base_snap.ttt_state.items()})
        lora_params = field_lora_parameters(cand_net)
        for p in lora_params:
            p.requires_grad_(True)
        planner_lora_params = field_lora_parameters(cand_net, prefix="planner.") or lora_params

        def _eval_train_snapshot(
            fixed_world: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        ) -> tuple[float, float, float, list[tuple[torch.Tensor, torch.Tensor]]]:
            """Evaluate training-prefix TTT, imagined cost, and action shift using ONLY `cand_net` & `train_eps`."""
            cand_net.eval()
            cand_ttt.eval()
            tr_ttt, im_c, da_l = [], [], []
            world_feats: list[tuple[torch.Tensor, torch.Tensor]] = []
            with torch.no_grad():
                for idx_s, (ep_tr, a_base) in enumerate(zip(train_eps, base_anchors_tr)):
                    L_tr = int(ep_tr.cv_obs.shape[1])
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                        out_e = cand_net.forward_seq(
                            ep_tr.cv_obs.to(dev),
                            ep_tr.mv_obs.to(dev),
                            ep_tr.pair.to(dev),
                            ep_tr.cm.to(dev),
                            ep_tr.mm.to(dev),
                        )
                        mu, h_cv, zp = out_e[0], out_e[2], out_e[4]
                    mm_tr = ep_tr.mm.to(dev)
                    a_pol = torch.tanh(mu.float()) * mm_tr
                    hcv_f, zp_f = h_cv.float(), zp.float()
                    world_feats.append((hcv_f.detach(), zp_f.detach()))
                    da_l.append(float(((a_pol - a_base).abs() * mm_tr).sum().div(mm_tr.sum().clamp_min(1.0)).item()))
                    l_t, _ = self._compute_ttt_loss_with_count(
                        ep_tr, hcv_f, zp_f, ep_tr.a_can.to(dev), 0, L_tr, ttt_head=cand_ttt
                    )
                    tr_ttt.append(float(l_t.item()))
                    h_im, z_im = fixed_world[idx_s] if fixed_world is not None else (hcv_f, zp_f)
                    im_c.append(
                        float(self._compute_imagined_cost(ep_tr, h_im, z_im, a_pol, 0, L_tr, ttt_head=cand_ttt).item())
                    )
            return (
                float(np.mean(tr_ttt)) if tr_ttt else float("nan"),
                float(np.mean(im_c)) if im_c else float("nan"),
                float(np.mean(da_l)) if da_l else 0.0,
                world_feats,
            )

        def _eval_holdout_val() -> dict[str, Any]:
            """Read-only causal holdout evaluation on `cand_net` across ALL deduplicated units (#183-#193/#224/#225)."""
            cand_net.eval()
            cand_ttt.eval()
            n_horizons = len(cand_ttt.HORIZONS)
            tot_h_loss_sum: list[float] = [0.0] * n_horizons
            tot_h_valid_cnt: list[int] = [0] * n_horizons
            total_pairs = 0
            total_unique = 0
            total_cov = 0
            total_act = 0
            total_cov_u = 0
            total_act_u = 0
            total_anc_trained = 0
            any_missing_age = False
            any_unverifiable_scale = False
            any_unverifiable_wp_scale = False
            per_unit_all: list[dict[str, Any]] = []
            call_sample_keys: set[tuple[str, str, int, int | float]] = set()
            val_da_num = 0.0
            val_da_den = 0.0
            val_da_max = 0.0
            with torch.no_grad():
                for orig_ep_idx, orig_u_idxs, ep_full, L_tr, L_val in val_entries:
                    # Active controlled channels across the FULL participating window (even when L_val == 0, #189!)
                    full_ctrl = (ep_full.cm > 0.5) & ((ep_full.is_trk > 0.5) | (ep_full.is_zon > 0.5))
                    full_act_ch_mask = full_ctrl.any(dim=1)  # (B, ncv)
                    B_cur = int(ep_full.cv_obs.shape[0])
                    if L_val < min_val_len:
                        for b_i in range(B_cur):
                            act_c = int(full_act_ch_mask[b_i].sum().item())
                            total_act += act_c
                            if act_c > 0:
                                total_act_u += 1
                            per_unit_all.append(
                                {
                                    "episode_idx": orig_ep_idx,
                                    "unit_idx": int(orig_u_idxs[b_i]),
                                    "response_pairs": 0,
                                    "unique_samples": 0,
                                    "covered_channels": 0,
                                    "active_channels": act_c,
                                    "missing_sample_age": ep_full.cv_age_steps is None,
                                    "ancestor_trained_samples": 0,
                                    "reason": "insufficient_holdout",
                                    "verified": False,
                                }
                            )
                        continue

                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                        # Causal read-only prefix warms recurrent memory; targets strictly inside tail `[L_tr, T)`
                        out_v = cand_net.forward_seq(
                            ep_full.cv_obs.to(dev),
                            ep_full.mv_obs.to(dev),
                            ep_full.pair.to(dev),
                            ep_full.cm.to(dev),
                            ep_full.mm.to(dev),
                        )
                        mu_v = out_v[0].float()[:, L_tr:]
                        h_cv_v, zp_v = out_v[2].float()[:, L_tr:], out_v[4].float()[:, L_tr:]
                    ep_val_tail = ep_full.slice_time(L_tr, L_tr + L_val)
                    a_base_v = base_anchors_val.get((orig_ep_idx, orig_u_idxs))
                    if a_base_v is not None:
                        mm_vt = ep_val_tail.mm.to(dev)
                        a_pol_v = torch.tanh(mu_v) * mm_vt
                        diff_v = (a_pol_v - a_base_v).abs() * mm_vt
                        mm_sum_v = float(mm_vt.sum().item())
                        if mm_sum_v > 0.0:
                            val_da_num += float(diff_v.sum().item())
                            val_da_den += mm_sum_v
                            val_da_max = max(val_da_max, float(diff_v.max().item()))
                    st = self._compute_ttt_loss_audit(
                        ep_val_tail,
                        h_cv_v,
                        zp_v,
                        ep_val_tail.a_can.to(dev),
                        0,
                        L_val,
                        require_fresh_response=True,
                        controlled_only=True,
                        ttt_head=cand_ttt,
                        exclude_trained_keys=set(base_snap.trained_keys),
                    )
                    if st["missing_sample_age"]:
                        any_missing_age = True
                    if st.get("unverifiable_scale", False):
                        any_unverifiable_scale = True
                    if st.get("unverifiable_world_pred_scale", False):
                        any_unverifiable_wp_scale = True
                    total_anc_trained += int(st["ancestor_trained_samples"])
                    for b_i, urow in enumerate(st["per_unit"]):
                        act_c = max(int(urow["active_channels"]), int(full_act_ch_mask[b_i].sum().item()))
                        total_act += act_c
                        if act_c > 0:
                            total_act_u += 1
                        if urow["verified"]:
                            total_cov_u += 1
                        u_out = {
                            "episode_idx": orig_ep_idx,
                            **urow,
                            "unit_idx": int(orig_u_idxs[b_i]),
                            "active_channels": act_c,
                        }
                        if not urow["verified"]:
                            if urow.get("unverifiable_world_pred_scale", False):
                                u_out["reason"] = "unverifiable_world_pred_scale"
                            elif urow.get("unverifiable_scale", False):
                                u_out["reason"] = "unverifiable_coordinate_scale"
                            elif urow["missing_sample_age"]:
                                u_out["reason"] = "missing_sample_age"
                            elif act_c <= 0:
                                u_out["reason"] = "no_controlled_channels"
                            elif int(urow.get("ancestor_trained_samples", 0)) > 0:
                                u_out["reason"] = "holdout_seen_in_prior_training"
                            else:
                                u_out["reason"] = "no_fresh_holdout_response"
                        per_unit_all.append(u_out)
                    if st["valid_pairs"] > 0 and st["unique_samples"] > 0 and st["covered_channels"] > 0:
                        for hi in range(n_horizons):
                            tot_h_loss_sum[hi] += float(st["horizon_loss_sum"][hi])
                            tot_h_valid_cnt[hi] += int(st["horizon_valid_cnt"][hi])
                        total_pairs += int(st["valid_pairs"])
                        total_unique += int(st["unique_samples"])
                        total_cov += int(st["covered_channels"])
                        if ep_val_tail.source_id is not None and ep_val_tail.time_index is not None:
                            val_u_keys = _resolve_canonical_unit_keys(ep_val_tail)
                            for b_i, c_i, s_abs in st["sample_keys"]:
                                call_sample_keys.add(
                                    (str(ep_val_tail.source_id), val_u_keys[b_i], int(c_i), s_abs)
                                )
            h_means = [
                tot_h_loss_sum[hi] / float(tot_h_valid_cnt[hi])
                for hi in range(n_horizons)
                if tot_h_valid_cnt[hi] > 0
            ]
            val_loss = float(np.mean(h_means)) if (h_means and total_pairs > 0 and total_unique > 0 and total_cov > 0) else float("nan")
            return {
                "loss": val_loss,
                "pairs": total_pairs,
                "unique": total_unique,
                "cov_ch": total_cov,
                "act_ch": total_act,
                "cov_units": total_cov_u,
                "act_units": total_act_u,
                "missing_age": any_missing_age,
                "unverifiable_scale": any_unverifiable_scale,
                "unverifiable_world_pred_scale": any_unverifiable_wp_scale,
                "ancestor_trained": total_anc_trained,
                "per_unit": per_unit_all,
                "sample_keys": call_sample_keys,
                "val_mean_delta_a": (val_da_num / val_da_den) if val_da_den > 0.0 else 0.0,
                "val_max_delta_a": val_da_max,
            }

        # Shared world-head unit-evidence preflight (#269): refuse entering Stage-A/B adaptation on
        # legacy `'tol'` heads when any participating train/holdout episode lacks unclipped `raw_band_over_tol`
        # on boundary-clamped active channels (new `'band'` heads bypass conversion and run normally).
        wp_scale_adaptable = all(
            bool(audit_world_pred_scale_evidence(cand_ttt, ep_tr)["adaptable"]) for ep_tr in train_eps
        ) and all(
            bool(
                audit_world_pred_scale_evidence(
                    cand_ttt, ep_full, t0=L_tr, t1=L_tr + L_val, controlled_only=True
                )["verifiable"]
            )
            for _, _, ep_full, L_tr, L_val in val_entries
            if L_val >= min_val_len
        )

        ambiguous_zone_weight = any(ep_tr.has_ambiguous_zone_weights() for ep_tr in train_eps) or any(
            ep_full.has_ambiguous_zone_weights(t0=L_tr, t1=L_tr + L_val)
            for _, _, ep_full, L_tr, L_val in val_entries
            if L_val >= min_val_len
        )

        if (not wp_scale_adaptable) or ambiguous_zone_weight:
            ttt_before = float("nan")
            ttt_after = float("nan")
            imag_cal_before = float("nan")
            imag_after = float("nan")
            mean_da = 0.0
            vh_before = _eval_holdout_val()
            vh_after = vh_before
            val_before = vh_before["loss"]
            val_after = vh_after["loss"]
            cand_lora_state = copy.deepcopy(base_snap.lora_state)
            cand_ttt_state = copy.deepcopy(base_snap.ttt_state)
        else:
            ttt_before, _, _, _ = _eval_train_snapshot()
            vh_before = _eval_holdout_val()
            val_before = vh_before["loss"]

            # Stage A: Self-supervised World-TTT strictly on isolated `(cand_net, cand_ttt)` & `train_eps`!
            if ttt_steps > 0:
                opt_ttt = torch.optim.AdamW(
                    [
                        {"params": list(cand_ttt.parameters()), "lr": self.lr_ttt * 2.0, "weight_decay": 1e-4},
                        {"params": lora_params, "lr": self.lr_ttt * 0.5, "weight_decay": 1e-4},
                    ]
                )
                cand_net.train()
                cand_ttt.train()
                for _ in range(int(ttt_steps)):
                    opt_ttt.zero_grad(set_to_none=True)
                    loss_acc = torch.zeros((), device=dev)
                    for ep_tr, a_base in zip(train_eps, base_anchors_tr):
                        L_tr = int(ep_tr.cv_obs.shape[1])
                        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                            out_t = cand_net.forward_seq(
                                ep_tr.cv_obs.to(dev),
                                ep_tr.mv_obs.to(dev),
                                ep_tr.pair.to(dev),
                                ep_tr.cm.to(dev),
                                ep_tr.mm.to(dev),
                                grad_ckpt=(dev.type == "cuda"),
                            )
                            mu, h_cv, zp = out_t[0], out_t[2], out_t[4]
                        mm_tr = ep_tr.mm.to(dev)
                        a_pol = torch.tanh(mu.float()) * mm_tr
                        l_ttt = self._compute_ttt_loss(
                            ep_tr, h_cv.float(), zp.float(), ep_tr.a_can.to(dev), 0, L_tr, ttt_head=cand_ttt
                        )
                        l_kl = ((a_pol - a_base).square() * mm_tr).sum() / mm_tr.sum().clamp_min(1.0)
                        loss_acc = loss_acc + (l_ttt + 0.25 * self.kl_coef * l_kl) / float(len(train_eps))
                    loss_acc.backward()
                    nn.utils.clip_grad_norm_(list(cand_ttt.parameters()) + lora_params, 1.0)
                    opt_ttt.step()

            # Re-baseline imagined cost & freeze Stage-A calibrated world features strictly on `train_eps`!
            _, imag_cal_before, _, cal_world_feats = _eval_train_snapshot()

            # Stage B: Safe Trust-Region Policy Adaptation strictly on isolated `cand_net` & `train_eps`!
            if policy_steps > 0:
                for p in cand_ttt.parameters():
                    p.requires_grad_(False)
                planner_id_set = {id(p) for p in planner_lora_params}
                for p in lora_params:
                    if id(p) not in planner_id_set:
                        p.requires_grad_(False)

                opt_pol = torch.optim.AdamW(planner_lora_params, lr=self.lr_policy, weight_decay=1e-4)
                cand_net.train()
                cand_ttt.eval()
                for _ in range(int(policy_steps)):
                    opt_pol.zero_grad(set_to_none=True)
                    loss_acc = torch.zeros((), device=dev)
                    for idx_s, (ep_tr, a_base) in enumerate(zip(train_eps, base_anchors_tr)):
                        L_tr = int(ep_tr.cv_obs.shape[1])
                        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                            out_p = cand_net.forward_seq(
                                ep_tr.cv_obs.to(dev),
                                ep_tr.mv_obs.to(dev),
                                ep_tr.pair.to(dev),
                                ep_tr.cm.to(dev),
                                ep_tr.mm.to(dev),
                                grad_ckpt=(dev.type == "cuda"),
                            )
                            mu = out_p[0]
                        mm_tr = ep_tr.mm.to(dev)
                        a_pol = torch.tanh(mu.float()) * mm_tr
                        h_cal, z_cal = cal_world_feats[idx_s]
                        l_imag = self._compute_imagined_cost(ep_tr, h_cal, z_cal, a_pol, 0, L_tr, ttt_head=cand_ttt)
                        l_awr = self._compute_public_awr(ep_tr, a_pol, 0, L_tr)
                        l_kl = ((a_pol - a_base).square() * mm_tr).sum() / mm_tr.sum().clamp_min(1.0)
                        loss_acc = loss_acc + (self.imag_coef * l_imag + self.awr_coef * l_awr + self.kl_coef * l_kl) / float(len(train_eps))
                    loss_acc.backward()
                    nn.utils.clip_grad_norm_(planner_lora_params, 1.0)
                    opt_pol.step()

                for p in cand_ttt.parameters():
                    p.requires_grad_(True)
                for p in lora_params:
                    p.requires_grad_(True)

            # Snapshot fitted candidate LoRA BEFORE Stage-C holdout gate so tests/audits can inspect candidate weights
            cand_net.eval()
            cand_ttt.eval()
            cand_lora_state = extract_field_lora_state(cand_net)
            cand_ttt_state = {k: v.detach().cpu().clone() for k, v in cand_ttt.state_dict().items()}
            ttt_after, imag_after, mean_da, _ = _eval_train_snapshot(fixed_world=cal_world_feats)
            vh_after = _eval_holdout_val()
            val_after = vh_after["loss"]

        # Stage C: Independent Holdout Shadow-Mode Safety Gate & Single-Reference Atomic Publish (#195)
        val_sample_keys_now: frozenset[tuple[str, str, int, int | float]] = frozenset(vh_after["sample_keys"])
        val_reused_samples = len(val_sample_keys_now & base_snap.seen_val_sample_keys)
        val_reused_verified = not bool(base_snap.seen_val_keys_legacy)
        next_seen_val_keys = base_snap.seen_val_sample_keys | val_sample_keys_now

        missing_age = bool(vh_before["missing_age"] or vh_after["missing_age"])
        unverifiable_wp_scale = bool(
            (not wp_scale_adaptable)
            or vh_before.get("unverifiable_world_pred_scale", False)
            or vh_after.get("unverifiable_world_pred_scale", False)
        )
        unverifiable_scale = bool(
            vh_before.get("unverifiable_scale", False)
            or vh_after.get("unverifiable_scale", False)
            or unverifiable_wp_scale
        )
        anc_trained_cnt = max(int(vh_before["ancestor_trained"]), int(vh_after["ancestor_trained"]))
        act_ch = max(int(vh_before["act_ch"]), int(vh_after["act_ch"]))
        act_units = max(int(vh_before["act_units"]), int(vh_after["act_units"]))
        cov_units = int(vh_after["cov_units"])
        units_ok = (act_units > 0) and (
            cov_units == act_units if not allow_partial_batch_coverage else cov_units > 0
        )
        prov_ok = cross_ep_indep_verified or (not require_provenance_for_multi_episode)
        cross_call_ok = cross_call_prov_verified or (not require_provenance_for_cross_call)
        holdout_verified = (
            total_val_steps > 0
            and not val_conflicts
            and not ambiguous_zone_weight
            and not unverifiable_wp_scale
            and not unverifiable_scale
            and not missing_age
            and prov_ok
            and cross_call_ok
            and act_ch > 0
            and int(vh_before["pairs"]) > 0
            and int(vh_after["pairs"]) > 0
            and int(vh_before["unique"]) > 0
            and int(vh_after["unique"]) > 0
            and int(vh_before["cov_ch"]) > 0
            and int(vh_after["cov_ch"]) > 0
            and units_ok
            and math.isfinite(val_before)
            and math.isfinite(val_after)
        )
        finite_ok = all(math.isfinite(v) for v in (ttt_after, imag_after, mean_da))
        delta_ok = mean_da <= self.max_delta_a
        val_ok = holdout_verified and (val_after <= max(val_before * 1.15 + 0.05, 0.25))
        action_ok = action_evidence_verified or (not require_action_evidence)
        val_mean_da = float(vh_after.get("val_mean_delta_a", 0.0))
        val_max_da = float(vh_after.get("val_max_delta_a", 0.0))
        if holdout_verified and action_ok and finite_ok and delta_ok and val_ok:
            # Record ancestor training provenance keys, source origins, and untraceable-training flag (#193/#217/#222/#223/#224)
            trained_keys_now: set[tuple[str, str, int | float]] = set()
            trained_origins_map: dict[str, str] = dict(base_snap.trained_source_origins)
            call_has_untraceable = False
            for ep_tr in train_eps:
                if self._has_valid_provenance(ep_tr) and ep_tr.time_index is not None:
                    s_id = str(ep_tr.source_id)
                    trained_origins_map[s_id] = str(ep_tr.source_id_origin)
                    u_keys_tr = _resolve_canonical_unit_keys(ep_tr)
                    B_tr = int(ep_tr.cv_obs.shape[0])
                    ti_tr = ep_tr.time_index.detach().cpu().tolist()
                    age_tr_cpu = ep_tr.cv_age_steps.detach().cpu() if ep_tr.cv_age_steps is not None else None
                    cm_tr_cpu = ep_tr.cm.detach().cpu()
                    kn_tr_cpu = ep_tr.known.detach().cpu()
                    for b_i in range(B_tr):
                        u_key_str = u_keys_tr[b_i]
                        for t_pos, abs_t in enumerate(ti_tr):
                            abs_ti = int(abs_t)
                            trained_keys_now.add((s_id, u_key_str, abs_ti))
                            if age_tr_cpu is not None:
                                ncv_tr = int(age_tr_cpu.shape[2])
                                for c_i in range(ncv_tr):
                                    if float(cm_tr_cpu[b_i, t_pos, c_i].item()) > 0.5 and float(kn_tr_cpu[b_i, t_pos, c_i].item()) > 0.5:
                                        a_val = float(age_tr_cpu[b_i, t_pos, c_i].item())
                                        if math.isfinite(a_val) and a_val >= 0.0:
                                            trained_keys_now.add((s_id, u_key_str, _canonical_sample_time(abs_ti, a_val)))
                else:
                    call_has_untraceable = True

            cand_net.eval()
            cand_ttt.eval()
            next_version = base_snap.version + 1
            pub_id = f"pub:v{next_version}:{uuid.uuid4().hex[:12]}"
            warn_tags: list[str] = []
            if not cross_ep_indep_verified:
                warn_tags.append("cross_episode_independence_unverified")
            if not cross_call_prov_verified:
                warn_tags.append("cross_call_provenance_unverified")
            if not action_evidence_verified:
                warn_tags.append("action_evidence_unverified")
            pass_reason = "passed_shadow_gate" if not warn_tags else ("passed_shadow_gate:" + ",".join(warn_tags))
            report = FieldAdaptReport(
                promoted=True,
                reason=pass_reason,
                ttt_loss_before=round(ttt_before, 4),
                ttt_loss_after=round(ttt_after, 4),
                val_ttt_before=round(val_before, 4),
                val_ttt_after=round(val_after, 4),
                imag_cost_before=round(imag_cal_before, 4),
                imag_cost_after=round(imag_after, 4),
                mean_delta_a=round(mean_da, 4),
                n_episodes=len(episodes),
                n_steps=total_steps,
                holdout_verified=True,
                val_steps=total_val_steps,
                val_response_pairs=int(vh_after["pairs"]),
                val_unique_samples=int(vh_after["unique"]),
                val_covered_channels=int(vh_after["cov_ch"]),
                val_active_channels=act_ch,
                val_covered_units=cov_units,
                val_active_units=act_units,
                val_unit_coverage=list(vh_after["per_unit"]),
                cross_episode_independence_verified=cross_ep_indep_verified,
                cross_call_provenance_verified=cross_call_prov_verified,
                source_id_origins=list(ep_origins_list),
                val_reused_samples=val_reused_samples,
                val_reused_samples_verified=val_reused_verified,
                val_ancestor_trained_samples=anc_trained_cnt,
                val_conflicting_records=[],
                action_evidence_verified=action_evidence_verified,
                action_excitation_max=round(action_exc_max, 6),
                val_mean_delta_a=round(val_mean_da, 6),
                val_max_delta_a=round(val_max_da, 6),
                policy_value_verified=False,
                adapter_version=next_version,
                commit_id=pub_id,
                publish_id=pub_id,
                request_key=user_key,
            )
            next_idem = (
                base_snap.idempotency_records
                + (_IdempotencyRecord(user_key=user_key, request_digest=req_digest, report=report),)
                if (user_key is not None and req_digest is not None)
                else base_snap.idempotency_records
            )
            # Keep bounded O(1) snapshot history (current + immediate parent) for single-step atomic rollback
            parent_trimmed = replace(base_snap, parent=None)
            new_snap = _PublishedAdapterSnapshot(
                version=next_version,
                publish_id=pub_id,
                request_key=user_key,
                net=cand_net,
                ttt_head=cand_ttt,
                lora_state=cand_lora_state,
                ttt_state=cand_ttt_state,
                last_candidate_lora=cand_lora_state,
                trained_keys=base_snap.trained_keys | frozenset(trained_keys_now),
                trained_source_origins=tuple(sorted(trained_origins_map.items())),
                has_untraceable_training=bool(base_snap.has_untraceable_training or call_has_untraceable),
                seen_val_sample_keys=next_seen_val_keys,
                seen_val_keys_legacy=base_snap.seen_val_keys_legacy,
                history=base_snap.history + (report,),
                idempotency_records=next_idem,
                parent=parent_trimmed,
                report=report,
            )
        else:
            reasons = []
            if ambiguous_zone_weight:
                reasons.append("ambiguous_legacy_zone_weight")
                prefix = "unverifiable:"
            elif unverifiable_wp_scale:
                reasons.append("unverifiable_world_pred_scale")
                prefix = "unverifiable:"
            else:
                if not holdout_verified:
                    if total_val_steps <= 0:
                        reasons.append("unverifiable_insufficient_holdout")
                    elif val_conflicts:
                        reasons.append("conflicting_holdout_records")
                    elif unverifiable_scale:
                        reasons.append("unverifiable_coordinate_scale")
                    elif not cross_call_ok:
                        reasons.append("cross_call_provenance_unverified")
                    elif not prov_ok:
                        reasons.append("cross_episode_independence_unverified")
                    elif missing_age:
                        reasons.append("missing_sample_age")
                    elif act_ch <= 0 or act_units <= 0:
                        reasons.append("no_controlled_channels")
                    elif int(vh_after["pairs"]) <= 0 or int(vh_after["unique"]) <= 0 or int(vh_after["cov_ch"]) <= 0:
                        if anc_trained_cnt > 0:
                            reasons.append("holdout_seen_in_prior_training")
                        else:
                            reasons.append("no_fresh_holdout_response")
                    elif not units_ok:
                        reasons.append(f"partial_unit_holdout_coverage({cov_units}/{act_units})")
                    else:
                        reasons.append("unverifiable_insufficient_holdout")
                if holdout_verified and not action_ok:
                    reasons.append("zero_action_evidence")
                if not finite_ok:
                    reasons.append("non_finite")
                if not delta_ok:
                    reasons.append(f"delta_a={mean_da:.3f}>{self.max_delta_a:.3f}")
                if holdout_verified and not val_ok:
                    reasons.append(f"val_ttt={val_after:.3f}>{val_before:.3f}")
                prefix = "unverifiable:" if ((not holdout_verified or not action_ok) and finite_ok and delta_ok) else "rolled_back:"
            rej_id = f"rej:v{base_snap.version}:{uuid.uuid4().hex[:12]}"
            report = FieldAdaptReport(
                promoted=False,
                reason=prefix + ",".join(reasons),
                ttt_loss_before=round(ttt_before, 4) if math.isfinite(ttt_before) else float("nan"),
                ttt_loss_after=round(ttt_after, 4) if math.isfinite(ttt_after) else float("nan"),
                val_ttt_before=round(val_before, 4) if math.isfinite(val_before) else float("nan"),
                val_ttt_after=round(val_after, 4) if math.isfinite(val_after) else float("nan"),
                imag_cost_before=round(imag_cal_before, 4) if math.isfinite(imag_cal_before) else float("nan"),
                imag_cost_after=round(imag_after, 4) if math.isfinite(imag_after) else float("nan"),
                mean_delta_a=round(mean_da, 4) if math.isfinite(mean_da) else float("nan"),
                n_episodes=len(episodes),
                n_steps=total_steps,
                holdout_verified=holdout_verified,
                val_steps=total_val_steps,
                val_response_pairs=int(vh_after["pairs"]),
                val_unique_samples=int(vh_after["unique"]),
                val_covered_channels=int(vh_after["cov_ch"]),
                val_active_channels=act_ch,
                val_covered_units=cov_units,
                val_active_units=act_units,
                val_unit_coverage=list(vh_after["per_unit"]),
                cross_episode_independence_verified=cross_ep_indep_verified,
                cross_call_provenance_verified=cross_call_prov_verified,
                source_id_origins=list(ep_origins_list),
                val_reused_samples=val_reused_samples,
                val_reused_samples_verified=val_reused_verified,
                val_ancestor_trained_samples=anc_trained_cnt,
                val_conflicting_records=copy.deepcopy(val_conflicts),
                action_evidence_verified=action_evidence_verified,
                action_excitation_max=round(action_exc_max, 6),
                val_mean_delta_a=round(val_mean_da, 6),
                val_max_delta_a=round(val_max_da, 6),
                policy_value_verified=False,
                adapter_version=base_snap.version,
                commit_id=rej_id,
                publish_id=rej_id,
                request_key=user_key,
            )
            next_idem = (
                base_snap.idempotency_records
                + (_IdempotencyRecord(user_key=user_key, request_digest=req_digest, report=report),)
                if (user_key is not None and req_digest is not None)
                else base_snap.idempotency_records
            )
            # Live weights, provenance, publish_id, and adapter version remain untouched; atomically record audit & idempotency decision
            new_snap = replace(
                base_snap,
                last_candidate_lora=cand_lora_state,
                seen_val_sample_keys=next_seen_val_keys,
                history=base_snap.history + (report,),
                idempotency_records=next_idem,
            )

        # Single atomic reference swap: commits weights, provenance, history, and idempotency ledger together (#195/#197)!
        self._publish_snapshot(base_snap, new_snap)
        return copy.deepcopy(report)

    def _rollback_to_prev_safe(self) -> None:
        """Atomically swap published reference back to the prior safe snapshot (monotonic version & fresh server publish_id, #195/#197)."""
        with self._commit_lock:
            cur = self._current
            if cur.parent is None:
                return
            prev = cur.parent
            rb_snap = _PublishedAdapterSnapshot(
                version=cur.version + 1,
                publish_id=f"rollback:{cur.version}->{prev.version}:{uuid.uuid4().hex[:12]}",
                request_key=prev.request_key,
                net=prev.net,
                ttt_head=prev.ttt_head,
                lora_state=prev.lora_state,
                ttt_state=prev.ttt_state,
                last_candidate_lora=cur.last_candidate_lora,
                trained_keys=prev.trained_keys,
                trained_source_origins=prev.trained_source_origins,
                has_untraceable_training=prev.has_untraceable_training,
                seen_val_sample_keys=cur.seen_val_sample_keys,
                seen_val_keys_legacy=cur.seen_val_keys_legacy,
                history=cur.history,
                idempotency_records=cur.idempotency_records,
                parent=prev.parent,
                report=prev.report,
            )
            self._current = rb_snap

    def verify_or_rollback(
        self,
        cost_before: float,
        cost_after: float,
        *,
        max_ratio: float = 1.05,
        expected_version: Optional[int] = None,
        expected_publish_id: Optional[str] = None,
        expected_commit_id: Optional[str] = None,
    ) -> bool:
        """Live safety verifier: atomically switches published snapshot back to previous safe adapter on
        invalid evidence or cost regression (#181/#195/#197).

        Checks optional version / server-publish-id preconditions (`expected_version`, `expected_publish_id`,
        and alias `expected_commit_id`) first under `_write_lock` + `_commit_lock`. Only monotonic
        `version` and server-assigned non-reusable `publish_id` tokens match preconditions (caller
        idempotency keys are never accepted as preconditions). Stale receipts are rejected without rolling
        back the active adapter.

        Object scope: rollback atomically advances `self.current_version` with a fresh `rollback:*`
        `publish_id` and points `self.net` / `self.ttt_head` to the immutable prior safe snapshot without
        mutating any previously published network in place. Previously exported `merge=True` and
        `merge=False` controllers remain bound to their exported immutable generation — use
        `export_deploy_bundle(...)` so each exported controller carries its exact `(adapter_version, publish_id)`.
        """
        invalid: list[str] = []
        try:
            cb = float(cost_before)
        except (TypeError, ValueError):
            cb = float("nan")
        try:
            ca = float(cost_after)
        except (TypeError, ValueError):
            ca = float("nan")
        try:
            mr = float(max_ratio)
        except (TypeError, ValueError):
            mr = float("nan")

        if not math.isfinite(cb):
            invalid.append("cost_before_non_finite")
        if not math.isfinite(ca):
            invalid.append("cost_after_non_finite")
        if (not math.isfinite(mr)) or (mr <= 0.0):
            invalid.append("max_ratio_invalid")
        thresh = max(cb * mr, cb + 1e-4) if not invalid else float("nan")
        if (not invalid) and (not math.isfinite(thresh)):
            invalid.append("threshold_non_finite")

        with self._write_lock:
            with self._commit_lock:
                cur = self._current
                if expected_version is not None:
                    if isinstance(expected_version, bool) or cur.version != int(expected_version):
                        self.last_verify_reason = f"stale_version:expected={expected_version},current={cur.version}"
                        return False
                if expected_publish_id is not None and cur.publish_id != str(expected_publish_id):
                    self.last_verify_reason = f"stale_publish_id:expected={expected_publish_id},current={cur.publish_id}"
                    return False
                if expected_commit_id is not None and cur.publish_id != str(expected_commit_id):
                    self.last_verify_reason = f"stale_commit_id:expected={expected_commit_id},current={cur.publish_id}"
                    return False
                if invalid:
                    self.last_verify_reason = "invalid_evidence:" + ",".join(invalid)
                    self._rollback_to_prev_safe()
                    return False
                if ca > thresh:
                    self.last_verify_reason = f"regressed:cost_after={ca:.6g}>threshold={thresh:.6g}"
                    self._rollback_to_prev_safe()
                    return False
                self.last_verify_reason = "verified_ok"
                return True

    def export_deploy_bundle(self, *, merge: bool = True, amp: bool = True) -> ExportedDeployController:
        """Atomically borrow the current immutable snapshot once under `_commit_lock` and return BOTH
        an ownership-isolated deploy controller AND the exact `(adapter_version, publish_id, request_key)`
        from that same snapshot (#197/#199).

        Heavy cloning / `merge_field_lora` work executes outside the lock. Both `merge=True` (merged
        `nn.Linear` copy) and `merge=False` (deep-copied unmerged `FieldLoRALinear` copy) are fully
        isolated from the learner's published snapshot, so caller-side `.half()`, `.to(...)`, or `.train()`
        mutations on an exported controller can never alter the learner's fixed version weights.
        """
        with self._commit_lock:
            snap = self._current
        if merge:
            deploy_net = merge_field_lora(snap.net, inplace=False)
        else:
            deploy_net = copy.deepcopy(snap.net)
        deploy_net.eval()
        if hasattr(deploy_net, "surprise_mod"):
            from aio.m3_net import AIOM3Controller

            ctl: Any = AIOM3Controller(deploy_net, device=self.device, amp=amp)
        else:
            ctl = AIOM2Controller(deploy_net, device=self.device, amp=amp)
        return ExportedDeployController(
            controller=ctl,
            adapter_version=snap.version,
            publish_id=snap.publish_id,
            commit_id=snap.publish_id,
            request_key=snap.request_key,
        )

    def export_deploy_controller(self, *, merge: bool = True, amp: bool = True) -> Any:
        """Export a 100% standalone zero-formula deploy controller (`AIOM2Controller` or `AIOM3Controller`).

        Convenience wrapper over `export_deploy_bundle(merge=merge, amp=amp)`. Callers attributing live
        rollout costs back to `verify_or_rollback` should use `export_deploy_bundle(...)` so the
        controller and its `(adapter_version, publish_id)` come from the exact same atomic snapshot read.
        """
        return self.export_deploy_bundle(merge=merge, amp=amp).controller


# ==============================================================================
# 5. Tier 2: Lab Hard-Scenario Ingestion & Anti-Forgetting Flywheel (`flywheel_finetune`)
# ==============================================================================
def flywheel_finetune(
    policy: AIOM2Net,
    aux: AuxWorldHeadsM2,
    *,
    hard_factory: Any,
    anchor_factory: Any,
    iters: int = 8,
    hard_ratio: float = 0.50,
    steps: int = 192,
    chunk_len: int = 96,
    micro_batch: int = 4,
    base_steps: int = 4,
    lr: float = 6e-5,
    anchor_kl_coef: float = 0.30,
    oracle_coef: float = 1.0,
    world_coef: float = 0.50,
    opt_kind: str = "muon",
    device: Optional[torch.device] = None,
    amp: bool = True,
    seed: int = 20_269_901,
) -> dict[str, Any]:
    """Ingest newly discovered tough field / H-Flash scenarios into the Universal Foundation Model
    with ZERO catastrophic forgetting via balanced universal anchor replay + frozen foundation KL.

    Strictly training-side (never imported by `AIOM2Net` / `AIOM2Controller`).
    """
    from aio.m2_train import build_muon_adamw_m2, collect_base_and_tree_m2, train_base_step_m2

    dev = device if device is not None else next(policy.parameters()).device
    foundation_anchor = copy.deepcopy(policy).to(dev)
    foundation_anchor.eval()
    for p in foundation_anchor.parameters():
        p.requires_grad_(False)

    opt = build_muon_adamw_m2(policy, aux, lr=float(lr), opt_kind=opt_kind)
    rng = torch.Generator().manual_seed(int(seed))

    hard_scores: list[float] = []
    anchor_scores: list[float] = []
    orc_losses: list[float] = []
    world_losses: list[float] = []
    kl_losses: list[float] = []

    for it in range(int(iters)):
        use_hard = (it % 2 == 0) if abs(float(hard_ratio) - 0.5) < 1e-6 else (float(torch.rand(1, generator=rng).item()) < float(hard_ratio))
        ready = hard_factory.build_one() if use_hard else anchor_factory.build_one()
        mode = "oracle_noisy" if (it % 3 == 0) else "policy"
        ep = collect_base_and_tree_m2(
            ready,
            policy,
            steps=int(steps),
            device=dev,
            amp=amp,
            mode=mode,
            do_tree=False,
            rng=rng,
        )
        if use_hard:
            hard_scores.append(float(ep["ep_score_est"]))
        else:
            anchor_scores.append(float(ep["ep_score_est"]))

        for _ in range(max(1, int(base_steps))):
            st = train_base_step_m2(
                policy,
                foundation_anchor,
                aux,
                opt,
                ep,
                chunk_len=min(int(chunk_len), ep["T"]),
                micro_batch=max(1, min(int(micro_batch), ep["B"])),
                oracle_coef=float(oracle_coef),
                world_coef=float(world_coef),
                tr_coef=float(anchor_kl_coef),
                amp=amp,
                device=dev,
            )
            if math.isfinite(st["l_orc"]):
                orc_losses.append(st["l_orc"])
            if math.isfinite(st["l_world"]):
                world_losses.append(st["l_world"])
            if math.isfinite(st["l_tr"]):
                kl_losses.append(st["l_tr"])

    return {
        "iters": int(iters),
        "hard_score_mean": round(float(np.mean(hard_scores)), 2) if hard_scores else float("nan"),
        "anchor_score_mean": round(float(np.mean(anchor_scores)), 2) if anchor_scores else float("nan"),
        "l_orc": round(float(np.mean(orc_losses)), 4) if orc_losses else float("nan"),
        "l_world": round(float(np.mean(world_losses)), 4) if world_losses else float("nan"),
        "l_anchor_kl": round(float(np.mean(kl_losses)), 4) if kl_losses else float("nan"),
    }


__all__ = [
    "ExportedDeployController",
    "FIELD_EPISODES_ARCHIVE_SCHEMA",
    "FIELD_EPISODE_ARCHIVE_SCHEMA",
    "FIELD_EPISODE_ARCHIVE_VERSION",
    "FIELD_EPISODE_ARCHIVE_VERSION_SCALED",
    "FIELD_EPISODE_ARCHIVE_VERSION_ZONE_WEIGHT",
    "FieldAdaptReport",
    "FieldEpisode",
    "FieldLoRALinear",
    "FieldTelemetryRecorder",
    "IdempotencyConflictError",
    "OnlineFieldLearner",
    "PublicWorldTTTHead",
    "SUPPORTED_ARCHIVE_CAPABILITIES",
    "UnverifiableWorldPredScaleError",
    "VALID_ACTION_SOURCES",
    "VALID_PROVENANCE_ORIGINS",
    "VALID_SCALE_MODES",
    "VALID_UNIT_ID_ORIGINS",
    "VALID_ZONE_WEIGHT_SOURCES",
    "VERIFIED_PROVENANCE_ORIGINS",
    "attach_field_lora",
    "audit_world_pred_scale_evidence",
    "extract_field_lora_state",
    "field_lora_parameters",
    "flywheel_finetune",
    "load_field_episode",
    "load_field_episodes",
    "load_field_lora_state",
    "merge_field_lora",
    "public_step_cost",
    "reconstruct_normalized_episode_scale",
    "reset_field_lora",
    "save_field_episode",
    "save_field_episodes",
]
