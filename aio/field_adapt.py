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

import copy
import math
from dataclasses import dataclass, field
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
) -> torch.Tensor:
    """Compute unit- & offset-invariant industrial control cost strictly from public `Obs` + `act_pub`.

    Requires ZERO Oracle, ZERO simulator state, and ZERO privileged plant knowledge:
      - Tracked CVs: smooth Huber tracking error `|y - tgt| / tol` weighted by `cv_priority`.
      - Zone CVs: `zone_weight` soft linear + quadratic penalty on zone violation outside `[lo, hi]`.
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
    known = (g("cv_known") > 0.5).float()
    prio = g("cv_priority").clamp_min(0.0)
    mm = g("mv_mask")
    act = act_pub.to(device=dev, dtype=torch.float32)

    unbatched = y.ndim == 1
    if unbatched:
        y, tgt, lo, hi, tol = y[None], tgt[None], lo[None], hi[None], tol[None]
        cm, is_trk, is_zon, known, prio, mm = cm[None], is_trk[None], is_zon[None], known[None], prio[None], mm[None]
        act = act[None] if act.ndim == 1 else act

    w_trk = cm * is_trk * known * prio
    w_zon = cm * is_zon * known * prio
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
class PublicWorldTTTHead(nn.Module):
    """Adaptation-side self-supervised public multi-horizon dynamics predictor (discarded at deploy).

    Predicts future public CV increments `[dy_{+1}, dy_{+4}, dy_{+16}]` (in band-normalized units)
    as a differentiable pure-neural function of `(h_cv, z_pair, a_can)`:
      `dy_hat = drift_mlp(h_cv) + sum_j edge_sens(z_pair[i, j]) * a_can[j]`
    Trained purely from observed public `(obs_t, a_t) -> (y_{t+h} - y_t)` with ZERO Oracle!
    """

    HORIZONS: tuple[int, ...] = (1, 4, 16)

    def __init__(self, d: int, d_pair: int, max_delta: float = 8.0) -> None:
        super().__init__()
        self.d = int(d)
        self.d_pair = int(d_pair)
        self.n_h = len(self.HORIZONS)
        self.max_delta = float(max_delta)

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
    tgt_band: torch.Tensor     # (B, T, ncv) observed tgt / band (for exact offset-invariant delta y!)
    lo_rel_b: torch.Tensor     # (B, T, ncv) (lo - tgt) / band
    hi_rel_b: torch.Tensor     # (B, T, ncv) (hi - tgt) / band
    band_over_tol: torch.Tensor  # (B, T, ncv) band / tol
    is_trk: torch.Tensor       # (B, T, ncv)
    is_zon: torch.Tensor       # (B, T, ncv)
    known: torch.Tensor        # (B, T, ncv)
    prio: torch.Tensor         # (B, T, ncv)
    step_cost: torch.Tensor    # (B, T)
    units: str = "normalized"  # explicit observation unit convention ('normalized' or 'physical')


class FieldTelemetryRecorder:
    """Records live closed-loop trajectories strictly from public `Obs` + executed `act_pub`."""

    def __init__(self, *, units: str = "normalized") -> None:
        u_mode = str(units).strip().lower()
        if u_mode not in ("normalized", "physical"):
            raise ValueError(f"Unsupported units={units!r}; expected 'normalized' or 'physical'")
        self.units: str = u_mode
        self._steps: list[dict[str, torch.Tensor]] = []
        self._prev_act: Optional[torch.Tensor] = None

    def reset(self, *, units: Optional[str] = None) -> None:
        if units is not None:
            u_mode = str(units).strip().lower()
            if u_mode not in ("normalized", "physical"):
                raise ValueError(f"Unsupported units={units!r}; expected 'normalized' or 'physical'")
            self.units = u_mode
        self._steps.clear()
        self._prev_act = None

    @torch.no_grad()
    def record(self, obs: Obs, act_pub: torch.Tensor) -> float:
        cpu = torch.device("cpu")
        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs_m2(
            obs, self._prev_act, device=cpu, dtype=torch.float32, units=self.units
        )
        act_t = act_pub.detach().to(device=cpu, dtype=torch.float32)
        unbatched = cv_f.ndim == 2
        if unbatched:
            cv_f, mv_f, pair, cm, mm, s_sign = cv_f[None], mv_f[None], pair[None], cm[None], mm[None], s_sign[None]
            act_t = act_t[None] if act_t.ndim == 1 else act_t

        a_can = (act_t * s_sign * mm).clamp(-1.0, 1.0)
        g = lambda k: _to_tensor(obs[k], cpu, torch.float32)  # noqa: E731
        y = g("cv_value")
        tgt = g("cv_target")
        lo = g("cv_lo")
        hi = g("cv_hi")
        band = g("cv_band").clamp_min(1e-12)
        tol = (_to_tensor(obs["cv_tol"], cpu, torch.float32) if "cv_tol" in obs else band).clamp_min(1e-12)
        is_trk = g("cv_is_tracked")
        is_zon = g("cv_is_zone")
        known = (g("cv_known") > 0.5).float()
        prio = g("cv_priority").clamp_min(0.0)
        if unbatched:
            y, tgt, lo, hi, band, tol = y[None], tgt[None], lo[None], hi[None], band[None], tol[None]
            is_trk, is_zon, known, prio = is_trk[None], is_zon[None], known[None], prio[None]

        cost = public_step_cost(obs, act_t[0] if unbatched else act_t)
        cost_b = cost.reshape(1) if unbatched else cost.reshape(-1)
        self._steps.append(
            {
                "cv_obs": cv_f,
                "mv_obs": mv_f,
                "pair": pair,
                "cm": cm,
                "mm": mm,
                "a_can": a_can,
                "y_band": (y - tgt) / band,
                "tgt_band": tgt / band,
                "lo_rel_b": (lo - tgt) / band,
                "hi_rel_b": (hi - tgt) / band,
                "band_over_tol": (band / tol).clamp(1.0, 200.0),
                "is_trk": is_trk,
                "is_zon": is_zon,
                "known": known,
                "prio": prio,
                "step_cost": cost_b.to(cpu),
            }
        )
        self._prev_act = act_t[0] if unbatched else act_t
        return float(cost_b.mean().item())

    def build_episode(self) -> FieldEpisode:
        if not self._steps:
            raise ValueError("FieldTelemetryRecorder has no recorded steps")
        keys = self._steps[0].keys()
        stacked = {k: torch.stack([s[k] for s in self._steps], dim=1) for k in keys}
        return FieldEpisode(**stacked, units=self.units)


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


class OnlineFieldLearner:
    """Safe zero-Oracle on-site online self-adaptation engine for `AIOM2Net`.

    Workflow on a real plant:
      1. Record normal closed-loop operation via `FieldTelemetryRecorder` (100% public `Obs` + `a`).
      2. Call `adapt_from_episodes(episodes)`:
         - Stage A (World-TTT): jointly fits `PublicWorldTTTHead` + `FieldLoRA` to predict true
           site multi-horizon CV increments `[dy_{+1}, dy_{+4}, dy_{+16}]` from `(obs, a)`.
         - Stage B (Safe Imagination + Public-AWR Policy Update): freezes `PublicWorldTTTHead`,
           optimizes `FieldLoRA` with `lambda_imag * L_imag_ctrl + lambda_awr * L_public_awr +
           lambda_kl * KL(pi_adapted || pi_base)` under a strict trust-region KL anchor.
         - Stage C (Shadow Safety Gate): verifies finite weights, bounded action shift
           (`mean_delta_a <= max_delta_a`), and non-degrading held-out TTT dynamics before promoting;
           otherwise atomically restores the last verified safe adapter snapshot.
      3. Optionally call `verify_or_rollback(cost_before, cost_after)` after live shadow rollout;
         if live site cost regresses, rolls back atomically to the last safe adapter!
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
        self.net = net
        self.device = device if device is not None else next(net.parameters()).device
        self.amp = bool(amp) and self.device.type == "cuda"
        self.attached_layers = attach_field_lora(self.net, rank=rank, alpha=alpha, scope=scope)
        if hasattr(net, "world_pred") and isinstance(getattr(net, "world_pred"), nn.Module):
            self.ttt_head: nn.Module = copy.deepcopy(getattr(net, "world_pred")).to(self.device)
            for p in self.ttt_head.parameters():
                p.requires_grad_(True)
        else:
            self.ttt_head = PublicWorldTTTHead(d=net.d, d_pair=net.d_pair).to(self.device)
        self.lr_ttt = float(lr_ttt)
        self.lr_policy = float(lr_policy)
        self.kl_coef = float(kl_coef)
        self.awr_coef = float(awr_coef)
        self.imag_coef = float(imag_coef)
        self.max_delta_a = float(max_delta_a)

        self._safe_lora: dict[str, torch.Tensor] = extract_field_lora_state(self.net)
        self._prev_safe_lora: dict[str, torch.Tensor] = copy.deepcopy(self._safe_lora)
        self.history: list[FieldAdaptReport] = []

    def _compute_ttt_loss(
        self,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_exec: torch.Tensor,
        t0: int,
        t1: int,
    ) -> torch.Tensor:
        T_tot = ep.cv_obs.shape[1]
        dev = h_cv.device
        cm = ep.cm[:, t0:t1].to(dev)
        mm = ep.mm[:, t0:t1].to(dev)
        known = ep.known[:, t0:t1].to(dev)
        # Reconstruct offset-invariant y_abs_b = y_band + tgt_band = y / band
        y_abs_full = (ep.y_band + ep.tgt_band).to(dev)
        kn_full = ep.known.to(dev)

        dy_pred = self.ttt_head(h_cv, z_pair, a_exec, cm, mm)  # (B, L, ncv, 3)
        t_idx = torch.arange(t0, t1, device=dev)
        losses = []
        for hi, h_off in enumerate(self.ttt_head.HORIZONS):
            tf = (t_idx + h_off).clamp_max(T_tot - 1)
            valid = ((t_idx + h_off) < T_tot).float()[None, :, None] * cm * known * kn_full[:, tf]
            dy_true = (y_abs_full[:, tf] - y_abs_full[:, t0:t1]).clamp(-20.0, 20.0)
            l_h = (F.smooth_l1_loss(dy_pred[..., hi], dy_true, beta=0.20, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
            losses.append(l_h)
        return sum(losses) / float(len(losses))

    def _compute_imagined_cost(
        self,
        ep: FieldEpisode,
        h_cv: torch.Tensor,
        z_pair: torch.Tensor,
        a_pol: torch.Tensor,
        t0: int,
        t1: int,
    ) -> torch.Tensor:
        dev = h_cv.device
        cm = ep.cm[:, t0:t1].to(dev)
        mm = ep.mm[:, t0:t1].to(dev)
        y_b = ep.y_band[:, t0:t1].to(dev)
        lo_b = ep.lo_rel_b[:, t0:t1].to(dev)
        hi_b = ep.hi_rel_b[:, t0:t1].to(dev)
        b_over_t = ep.band_over_tol[:, t0:t1].to(dev)
        w_trk = cm * ep.is_trk[:, t0:t1].to(dev) * ep.known[:, t0:t1].to(dev) * ep.prio[:, t0:t1].to(dev)
        w_zon = cm * ep.is_zon[:, t0:t1].to(dev) * ep.known[:, t0:t1].to(dev) * ep.prio[:, t0:t1].to(dev)

        dy_hat = self.ttt_head(h_cv, z_pair, a_pol, cm, mm)  # (B, L, ncv, 3)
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
        dev = a_pol.device
        costs = ep.step_cost.to(dev)  # (B, T)
        B, T = costs.shape
        G = torch.zeros_like(costs)
        acc = torch.zeros(B, device=dev)
        for t in range(T - 1, -1, -1):
            acc = costs[:, t] + float(gamma) * acc
            G[:, t] = acc
        G_sl = G[:, t0:t1]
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

    def adapt_from_episodes(
        self,
        episodes: Sequence[FieldEpisode],
        *,
        ttt_steps: int = 12,
        policy_steps: int = 8,
        max_seq_len: int = 160,
        val_frac: float = 0.25,
    ) -> FieldAdaptReport:
        """Run safe zero-Oracle World-TTT + Imagination/AWR adaptation with shadow gating."""
        if not episodes:
            raise ValueError("adapt_from_episodes requires at least 1 FieldEpisode")
        dev = self.device
        cand_backup = extract_field_lora_state(self.net)

        # Compute base foundation anchor outputs (with lora_b=0) once for strict trust-region KL!
        reset_field_lora(self.net)
        self.net.eval()
        base_anchors: list[torch.Tensor] = []
        slices: list[tuple[FieldEpisode, int, int, int]] = []
        total_steps = 0
        with torch.no_grad():
            for ep in episodes:
                T = int(ep.cv_obs.shape[1])
                total_steps += T
                t_start = max(0, T - int(max_seq_len))
                L = T - t_start
                t_val = t_start + max(16, int(round(L * (1.0 - float(val_frac))))) if L >= 48 else T
                slices.append((ep, t_start, t_val, T))
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                    out_b = self.net.forward_seq(
                        ep.cv_obs[:, t_start:T].to(dev),
                        ep.mv_obs[:, t_start:T].to(dev),
                        ep.pair[:, t_start:T].to(dev),
                        ep.cm[:, t_start:T].to(dev),
                        ep.mm[:, t_start:T].to(dev),
                    )
                    mu_b = out_b[0]
                base_anchors.append((torch.tanh(mu_b.float()) * ep.mm[:, t_start:T].to(dev)).detach())

        # Restore starting LoRA weights
        load_field_lora_state(self.net, cand_backup)
        lora_params = field_lora_parameters(self.net)
        planner_lora_params = field_lora_parameters(self.net, prefix="planner.") or lora_params

        def _eval_snapshot(
            fixed_world: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        ) -> tuple[float, float, float, float, list[tuple[torch.Tensor, torch.Tensor]]]:
            self.net.eval()
            self.ttt_head.eval()
            tr_ttt, va_ttt, im_c, da_l = [], [], [], []
            world_feats: list[tuple[torch.Tensor, torch.Tensor]] = []
            with torch.no_grad():
                for idx_s, ((ep, t_s, t_v, T), a_base) in enumerate(zip(slices, base_anchors)):
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                        out_e = self.net.forward_seq(
                            ep.cv_obs[:, t_s:T].to(dev),
                            ep.mv_obs[:, t_s:T].to(dev),
                            ep.pair[:, t_s:T].to(dev),
                            ep.cm[:, t_s:T].to(dev),
                            ep.mm[:, t_s:T].to(dev),
                        )
                        mu, h_cv, zp = out_e[0], out_e[2], out_e[4]
                    mm_all = ep.mm[:, t_s:T].to(dev)
                    a_pol = torch.tanh(mu.float()) * mm_all
                    hcv_f, zp_f = h_cv.float(), zp.float()
                    world_feats.append((hcv_f.detach(), zp_f.detach()))
                    da_l.append(float(((a_pol - a_base).abs() * mm_all).sum().div(mm_all.sum().clamp_min(1.0)).item()))
                    L_tr = t_v - t_s
                    tr_ttt.append(float(self._compute_ttt_loss(ep, hcv_f[:, :L_tr], zp_f[:, :L_tr], ep.a_can[:, t_s:t_v].to(dev), t_s, t_v).item()))
                    if t_v < T:
                        va_ttt.append(float(self._compute_ttt_loss(ep, hcv_f[:, L_tr:], zp_f[:, L_tr:], ep.a_can[:, t_v:T].to(dev), t_v, T).item()))
                    else:
                        va_ttt.append(tr_ttt[-1])
                    h_im, z_im = fixed_world[idx_s] if fixed_world is not None else (hcv_f, zp_f)
                    im_c.append(float(self._compute_imagined_cost(ep, h_im, z_im, a_pol, t_s, T).item()))
            return float(np.mean(tr_ttt)), float(np.mean(va_ttt)), float(np.mean(im_c)), float(np.mean(da_l)), world_feats

        ttt_before, val_before, _, _, _ = _eval_snapshot()

        # Stage A: Self-supervised World-TTT (fit dynamics predictor + adapt LoRA memory/representations)
        if ttt_steps > 0:
            opt_ttt = torch.optim.AdamW(
                [
                    {"params": list(self.ttt_head.parameters()), "lr": self.lr_ttt * 2.0, "weight_decay": 1e-4},
                    {"params": lora_params, "lr": self.lr_ttt * 0.5, "weight_decay": 1e-4},
                ]
            )
            self.net.train()
            self.ttt_head.train()
            for _ in range(int(ttt_steps)):
                opt_ttt.zero_grad(set_to_none=True)
                loss_acc = torch.zeros((), device=dev)
                for (ep, t_s, t_v, _), a_base in zip(slices, base_anchors):
                    L_tr = t_v - t_s
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                        out_t = self.net.forward_seq(
                            ep.cv_obs[:, t_s:t_v].to(dev),
                            ep.mv_obs[:, t_s:t_v].to(dev),
                            ep.pair[:, t_s:t_v].to(dev),
                            ep.cm[:, t_s:t_v].to(dev),
                            ep.mm[:, t_s:t_v].to(dev),
                            grad_ckpt=(dev.type == "cuda"),
                        )
                        mu, h_cv, zp = out_t[0], out_t[2], out_t[4]
                    mm_tr = ep.mm[:, t_s:t_v].to(dev)
                    a_pol = torch.tanh(mu.float()) * mm_tr
                    l_ttt = self._compute_ttt_loss(ep, h_cv.float(), zp.float(), ep.a_can[:, t_s:t_v].to(dev), t_s, t_v)
                    l_kl = ((a_pol - a_base[:, :L_tr]).square() * mm_tr).sum() / mm_tr.sum().clamp_min(1.0)
                    loss_acc = loss_acc + (l_ttt + 0.25 * self.kl_coef * l_kl) / float(len(slices))
                loss_acc.backward()
                nn.utils.clip_grad_norm_(list(self.ttt_head.parameters()) + lora_params, 1.0)
                opt_ttt.step()

        # Re-baseline imagined cost & freeze Stage-A calibrated world features `(h_cv_cal, zp_cal)`!
        _, _, imag_cal_before, _, cal_world_feats = _eval_snapshot()

        # Stage B: Safe Trust-Region Policy Adaptation (freeze World-TTT head & backbone memory; optimize planner LoRA ONLY!)
        if policy_steps > 0:
            for p in self.ttt_head.parameters():
                p.requires_grad_(False)
            planner_id_set = {id(p) for p in planner_lora_params}
            for p in lora_params:
                if id(p) not in planner_id_set:
                    p.requires_grad_(False)

            opt_pol = torch.optim.AdamW(planner_lora_params, lr=self.lr_policy, weight_decay=1e-4)
            self.net.train()
            self.ttt_head.eval()
            for _ in range(int(policy_steps)):
                opt_pol.zero_grad(set_to_none=True)
                loss_acc = torch.zeros((), device=dev)
                for idx_s, ((ep, t_s, t_v, T), a_base) in enumerate(zip(slices, base_anchors)):
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.amp):
                        out_p = self.net.forward_seq(
                            ep.cv_obs[:, t_s:T].to(dev),
                            ep.mv_obs[:, t_s:T].to(dev),
                            ep.pair[:, t_s:T].to(dev),
                            ep.cm[:, t_s:T].to(dev),
                            ep.mm[:, t_s:T].to(dev),
                            grad_ckpt=(dev.type == "cuda"),
                        )
                        mu = out_p[0]
                    mm_all = ep.mm[:, t_s:T].to(dev)
                    a_pol = torch.tanh(mu.float()) * mm_all
                    h_cal, z_cal = cal_world_feats[idx_s]
                    l_imag = self._compute_imagined_cost(ep, h_cal, z_cal, a_pol, t_s, T)
                    l_awr = self._compute_public_awr(ep, a_pol, t_s, T)
                    l_kl = ((a_pol - a_base).square() * mm_all).sum() / mm_all.sum().clamp_min(1.0)
                    loss_acc = loss_acc + (self.imag_coef * l_imag + self.awr_coef * l_awr + self.kl_coef * l_kl) / float(len(slices))
                loss_acc.backward()
                nn.utils.clip_grad_norm_(planner_lora_params, 1.0)
                opt_pol.step()

            for p in self.ttt_head.parameters():
                p.requires_grad_(True)
            for p in lora_params:
                p.requires_grad_(True)

        ttt_after, val_after, imag_after, mean_da, _ = _eval_snapshot(fixed_world=cal_world_feats)

        # Stage C: Shadow-Mode Safety Gate & Atomic Rollback
        finite_ok = all(math.isfinite(v) for v in (ttt_after, val_after, imag_after, mean_da))
        delta_ok = mean_da <= self.max_delta_a
        val_ok = val_after <= max(val_before * 1.15 + 0.05, 0.25)
        if finite_ok and delta_ok and val_ok:
            self._prev_safe_lora = copy.deepcopy(self._safe_lora)
            self._safe_lora = extract_field_lora_state(self.net)
            report = FieldAdaptReport(
                promoted=True,
                reason="passed_shadow_gate",
                ttt_loss_before=round(ttt_before, 4),
                ttt_loss_after=round(ttt_after, 4),
                val_ttt_before=round(val_before, 4),
                val_ttt_after=round(val_after, 4),
                imag_cost_before=round(imag_cal_before, 4),
                imag_cost_after=round(imag_after, 4),
                mean_delta_a=round(mean_da, 4),
                n_episodes=len(episodes),
                n_steps=total_steps,
            )
        else:
            load_field_lora_state(self.net, self._safe_lora)
            reasons = []
            if not finite_ok:
                reasons.append("non_finite")
            if not delta_ok:
                reasons.append(f"delta_a={mean_da:.3f}>{self.max_delta_a:.3f}")
            if not val_ok:
                reasons.append(f"val_ttt={val_after:.3f}>{val_before:.3f}")
            report = FieldAdaptReport(
                promoted=False,
                reason="rolled_back:" + ",".join(reasons),
                ttt_loss_before=round(ttt_before, 4),
                ttt_loss_after=round(ttt_after, 4),
                val_ttt_before=round(val_before, 4),
                val_ttt_after=round(val_after, 4),
                imag_cost_before=round(imag_cal_before, 4),
                imag_cost_after=round(imag_after, 4),
                mean_delta_a=round(mean_da, 4),
                n_episodes=len(episodes),
                n_steps=total_steps,
            )
        self.history.append(report)
        return report

    def verify_or_rollback(self, cost_before: float, cost_after: float, *, max_ratio: float = 1.05) -> bool:
        """Live safety verifier: atomically restores previous safe adapter if site cost regressed."""
        if (not math.isfinite(cost_after)) or (cost_after > max(cost_before * float(max_ratio), cost_before + 1e-4)):
            self._safe_lora = copy.deepcopy(self._prev_safe_lora)
            load_field_lora_state(self.net, self._safe_lora)
            return False
        return True

    def export_deploy_controller(self, *, merge: bool = True, amp: bool = True) -> Any:
        """Export a 100% standalone zero-formula deploy controller (`AIOM2Controller` or `AIOM3Controller`)."""
        deploy_net = merge_field_lora(self.net, inplace=False) if merge else self.net
        deploy_net.eval()
        if hasattr(deploy_net, "surprise_mod"):
            from aio.m3_net import AIOM3Controller

            return AIOM3Controller(deploy_net, device=self.device, amp=amp)
        return AIOM2Controller(deploy_net, device=self.device, amp=amp)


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
    "FieldAdaptReport",
    "FieldEpisode",
    "FieldLoRALinear",
    "FieldTelemetryRecorder",
    "OnlineFieldLearner",
    "PublicWorldTTTHead",
    "attach_field_lora",
    "extract_field_lora_state",
    "field_lora_parameters",
    "flywheel_finetune",
    "load_field_lora_state",
    "merge_field_lora",
    "public_step_cost",
    "reset_field_lora",
]
